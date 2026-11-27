#include "Engine/Renderer/NeuralScope/NeuralScopePass.h"

#include "Engine/Assets/AssetManager.h"
#include "Engine/Renderer/Vulkan/PipelineCache.h"
#include "Engine/Renderer/shader_loader.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace Engine {
namespace {
// Mirrors NeuralScopeSettings in NeuralScopeCommon.slang (128 bytes).
struct Settings {
    std::uint32_t lowWidth, lowHeight, outWidth, outHeight;
    float projectionA, projectionB, exposure;
    std::uint32_t weightBytes;
    float jitterU, jitterV, jitterDeltaU, jitterDeltaV;
    float depthTolerance, historyMax, detailStrength, historyValid;
    std::uint32_t weightOffset[NeuralScope::MaxLayers];
    std::uint32_t biasOffset[NeuralScope::MaxLayers];
};
static_assert(sizeof(Settings) == 128, "push constants must stay within the guaranteed 128 bytes");

constexpr std::uint32_t TileSize = 8;
constexpr std::uint32_t BindingCount = 9;

NeuralScope::Tier tierFor(const std::uint32_t hidden, const std::uint32_t layers) {
    using NeuralScope::Tier;
    if (hidden == 16 && layers == 2)
        return Tier::Low;
    if (hidden == 32 && layers == 2)
        return Tier::Medium;
    if (hidden == 64 && layers == 2)
        return Tier::High;
    if (hidden == 64 && layers == 3)
        return Tier::Ultra;
    throw std::runtime_error("Neural scope: no shader variant for network " +
                             NeuralScope::variantName(hidden, layers) + " (see cmake/Shaders.cmake)");
}

std::size_t alignUp(const std::size_t value, const std::size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}
} // namespace

NeuralScopePass::~NeuralScopePass() {
    destroy();
}

void NeuralScopePass::loadWeights(const CreateInfo& info, Assets::AssetManager& assets) {
    tier_ = NeuralScope::Tier::Passthrough;
    useCoopVec_ = false;
    weightOffsets_.fill(0);
    biasOffsets_.fill(0);
    std::vector<std::byte> gpuBlob(64); // passthrough still binds a (dummy) buffer
    if (!info.weights.empty()) {
        const auto asset = assets.load_if_changed<Assets::BinaryAsset>(info.weights, Assets::AssetType::Binary);
        if (!asset || asset->bytes.empty())
            throw std::runtime_error("Neural scope: could not read " + info.weights.string());
        const NeuralScope::Weights weights = NeuralScope::parseWeights(asset->bytes);
        tier_ = tierFor(weights.hidden, weights.hiddenLayers);
        depthTolerance_ = weights.depthTolerance;
        historyMax_ = weights.historyMax;
        detailStrength_ = weights.detailStrength;

        const auto convert = info.cooperativeVectors
                                 ? reinterpret_cast<PFN_vkConvertCooperativeVectorMatrixNV>(
                                       vkGetDeviceProcAddr(info.device, "vkConvertCooperativeVectorMatrixNV"))
                                 : nullptr;
        useCoopVec_ = convert != nullptr;
        if (useCoopVec_) {
            // Re-pack: each matrix converted on the host to the driver's
            // InferencingOptimal layout (tiled/swizzled for tensor cores; size
            // and alignment are opaque, so ask the driver). Biases stay FP16
            // vectors. Matrix offsets must be 64-byte aligned, biases 16.
            gpuBlob.clear();
            for (std::size_t i = 0; i < weights.layers.size(); ++i) {
                const NeuralScope::Layer& layer = weights.layers[i];
                VkConvertCooperativeVectorMatrixInfoNV conversion{VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV};
                std::size_t optimalBytes = 0;
                conversion.srcSize = layer.weights.size_bytes();
                conversion.srcData.hostAddress = layer.weights.data();
                conversion.pDstSize = &optimalBytes;
                conversion.dstData.hostAddress = nullptr; // size query
                conversion.srcComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
                conversion.dstComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
                conversion.numRows = layer.rows;
                conversion.numColumns = layer.columns;
                conversion.srcLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV;
                conversion.srcStride = std::size_t{layer.columns} * 2;
                conversion.dstLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV;
                conversion.dstStride = 0;
                if (convert(info.device, &conversion) != VK_SUCCESS || optimalBytes == 0)
                    throw std::runtime_error("Neural scope: cooperative-vector matrix size query failed");
                const std::size_t weightOffset = alignUp(gpuBlob.size(), 64);
                gpuBlob.resize(weightOffset + optimalBytes);
                conversion.dstData.hostAddress = gpuBlob.data() + weightOffset;
                if (convert(info.device, &conversion) != VK_SUCCESS)
                    throw std::runtime_error("Neural scope: cooperative-vector matrix conversion failed");
                const std::size_t biasOffset = alignUp(gpuBlob.size(), 16);
                gpuBlob.resize(biasOffset + layer.bias.size_bytes());
                std::memcpy(gpuBlob.data() + biasOffset, layer.bias.data(), layer.bias.size_bytes());
                weightOffsets_[i] = static_cast<std::uint32_t>(weightOffset);
                biasOffsets_[i] = static_cast<std::uint32_t>(biasOffset);
            }
        } else {
            // Scalar fallback reads the exporter's row-major blob, staged in LDS.
            if (weights.rowMajorBlob.size() / 4 > NeuralScope::scalarWeightWords(weights.hidden, weights.hiddenLayers))
                throw std::runtime_error("Neural scope: weight blob exceeds the scalar shader's groupshared budget");
            gpuBlob.assign(weights.rowMajorBlob.begin(), weights.rowMajorBlob.end());
            std::ranges::copy(weights.rowMajorWeightOffsets, weightOffsets_.begin());
            std::ranges::copy(weights.rowMajorBiasOffsets, biasOffsets_.begin());
        }
    }
    gpuBlob.resize(alignUp(std::max<std::size_t>(gpuBlob.size(), 16), 16));
    weightBytes_ = static_cast<std::uint32_t>(gpuBlob.size());
    weightBuffer_.createDeviceLocal(info.physicalDevice, info.device, gpuBlob.data(), gpuBlob.size(),
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, info.commandPool, info.queue, info.allocator);
}

void NeuralScopePass::create(const CreateInfo& info, Assets::AssetManager& assets) {
    if (info.device == VK_NULL_HANDLE || info.lensExtent.width == 0 || info.lensExtent.height == 0 ||
        info.inputs.color == VK_NULL_HANDLE || info.inputs.depth == VK_NULL_HANDLE ||
        info.inputs.velocity == VK_NULL_HANDLE || info.inputs.pointSampler == VK_NULL_HANDLE ||
        info.inputs.exposure == VK_NULL_HANDLE || info.inputs.exposureSampler == VK_NULL_HANDLE)
        throw std::invalid_argument("Neural scope pass received incomplete resources");
    destroy();
    device_ = info.device;
    lensExtent_ = info.lensExtent;
    inputs_ = info.inputs;
    try {
        loadWeights(info, assets);

        VkDescriptorSetLayoutBinding bindings[BindingCount]{};
        for (std::uint32_t i = 0; i < BindingCount; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            bindings[i].descriptorType = i < 5 || i == 8 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                         : i < 7         ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                         : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
        VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        layoutInfo.bindingCount = BindingCount;
        layoutInfo.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(device_, &layoutInfo, nullptr, &setLayout_) != VK_SUCCESS)
            throw std::runtime_error("Could not create neural scope descriptor layout");

        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Settings)};
        VkPipelineLayoutCreateInfo pipelineLayoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &setLayout_;
        pipelineLayoutInfo.pushConstantRangeCount = 1;
        pipelineLayoutInfo.pPushConstantRanges = &push;
        if (vkCreatePipelineLayout(device_, &pipelineLayoutInfo, nullptr, &pipelineLayout_) != VK_SUCCESS)
            throw std::runtime_error("Could not create neural scope pipeline layout");

        std::string shaderName = "shaders/neural_scope_passthrough.spv";
        if (tier_ != NeuralScope::Tier::Passthrough) {
            const char* sizes[] = {"", "h16_l2", "h32_l2", "h64_l2", "h64_l3"};
            shaderName = std::string("shaders/neural_scope_") + sizes[static_cast<int>(tier_)] +
                         (useCoopVec_ ? "_coopvec.spv" : "_scalar.spv");
        }
        const auto shader = Vkutil::loadShaderModule(device_, assets, shaderName);
        VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipelineInfo.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                              nullptr,
                              0,
                              VK_SHADER_STAGE_COMPUTE_BIT,
                              shader.get(),
                              "main",
                              nullptr};
        pipelineInfo.layout = pipelineLayout_;
        if (vkCreateComputePipelines(device_, PipelineCache::get(device_), 1, &pipelineInfo, nullptr, &pipeline_) !=
            VK_SUCCESS)
            throw std::runtime_error("Could not create neural scope pipeline (" + shaderName + ")");

        for (HdrBuffer& image : color_)
            image.create(info.physicalDevice, device_, lensExtent_, info.allocator, VK_FILTER_LINEAR,
                         HdrBuffer::Format, true);
        for (HdrBuffer& image : depth_)
            image.create(info.physicalDevice, device_, lensExtent_, info.allocator, VK_FILTER_LINEAR,
                         VK_FORMAT_R16_SFLOAT, true);

        const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 12},
                                              {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4},
                                              {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}};
        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.maxSets = 2;
        poolInfo.poolSizeCount = static_cast<std::uint32_t>(std::size(sizes));
        poolInfo.pPoolSizes = sizes;
        if (vkCreateDescriptorPool(device_, &poolInfo, nullptr, &pool_) != VK_SUCCESS)
            throw std::runtime_error("Could not create neural scope descriptor pool");
        const VkDescriptorSetLayout layouts[2] = {setLayout_, setLayout_};
        VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocation.descriptorPool = pool_;
        allocation.descriptorSetCount = 2;
        allocation.pSetLayouts = layouts;
        if (vkAllocateDescriptorSets(device_, &allocation, sets_.data()) != VK_SUCCESS)
            throw std::runtime_error("Could not allocate neural scope descriptor sets");
        writeDescriptors();
    } catch (...) {
        destroy();
        throw;
    }
}

void NeuralScopePass::writeDescriptors() {
    for (std::uint32_t i = 0; i < 2; ++i) {
        const std::uint32_t output = 1U - i;
        const VkDescriptorImageInfo images[9] = {
            {inputs_.pointSampler, inputs_.color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {inputs_.pointSampler, inputs_.depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL},
            {inputs_.pointSampler, inputs_.velocity, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {color_[i].sampler(), color_[i].imageView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {depth_[i].sampler(), depth_[i].imageView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {VK_NULL_HANDLE, color_[output].imageView(), VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, depth_[output].imageView(), VK_IMAGE_LAYOUT_GENERAL},
            {},
            {inputs_.exposureSampler, inputs_.exposure, VK_IMAGE_LAYOUT_GENERAL},
        };
        const VkDescriptorBufferInfo buffer{weightBuffer_.handle(), 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet writes[BindingCount]{};
        for (std::uint32_t binding = 0; binding < BindingCount; ++binding) {
            writes[binding] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[binding].dstSet = sets_[i];
            writes[binding].dstBinding = binding;
            writes[binding].descriptorCount = 1;
            if (binding < 5 || binding == 8) {
                writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                writes[binding].pImageInfo = &images[binding];
            } else if (binding < 7) {
                writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                writes[binding].pImageInfo = &images[binding];
            } else {
                writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[binding].pBufferInfo = &buffer;
            }
        }
        vkUpdateDescriptorSets(device_, BindingCount, writes, 0, nullptr);
    }
}

void NeuralScopePass::setInputs(const Inputs& inputs) {
    if (device_ == VK_NULL_HANDLE)
        return;
    inputs_ = inputs;
    writeDescriptors();
    historyValid_ = false;
}

void NeuralScopePass::prepareHistory(const VkCommandBuffer commandBuffer) {
    if (initialized_)
        return;
    VkImageMemoryBarrier2 barriers[4]{};
    for (std::uint32_t i = 0; i < 4; ++i) {
        barriers[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        barriers[i].dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        barriers[i].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        barriers[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barriers[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barriers[i].image = i < 2 ? color_[i].image() : depth_[i - 2].image();
        barriers[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.imageMemoryBarrierCount = 4;
    dependency.pImageMemoryBarriers = barriers;
    vkCmdPipelineBarrier2(commandBuffer, &dependency);
    const VkClearColorValue clear{};
    for (const auto& barrier : barriers)
        vkCmdClearColorImage(commandBuffer, barrier.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1,
                             &barrier.subresourceRange);
    for (auto& barrier : barriers) {
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    vkCmdPipelineBarrier2(commandBuffer, &dependency);
    initialized_ = true;
    historyValid_ = false;
}

void NeuralScopePass::record(const VkCommandBuffer commandBuffer, const FrameSettings& frame) {
    if (pipeline_ == VK_NULL_HANDLE || !initialized_)
        return;
    const std::uint32_t output = 1U - historyIndex_;
    // The groupshared footprint assumes the cheap camera is at most lens resolution.
    const VkExtent2D low{std::clamp(frame.lowExtent.width, 1U, std::min(inputs_.allocatedExtent.width, lensExtent_.width)),
                         std::clamp(frame.lowExtent.height, 1U,
                                    std::min(inputs_.allocatedExtent.height, lensExtent_.height))};

    VkImageMemoryBarrier2 barriers[2]{};
    for (std::uint32_t i = 0; i < 2; ++i) {
        barriers[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        // Last read by the previous reconstruction or by the scope composite.
        barriers[i].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        barriers[i].srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        barriers[i].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barriers[i].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        barriers[i].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barriers[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barriers[i].image = i == 0 ? color_[output].image() : depth_[output].image();
        barriers[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.imageMemoryBarrierCount = 2;
    dependency.pImageMemoryBarriers = barriers;
    vkCmdPipelineBarrier2(commandBuffer, &dependency);
    if (frame.autoExposure && inputs_.exposureImage != VK_NULL_HANDLE) {
        // Written by the tonemapper's metering (compute) in an earlier frame.
        VkImageMemoryBarrier2 exposure{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        exposure.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        exposure.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        exposure.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        exposure.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        exposure.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        exposure.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        exposure.image = inputs_.exposureImage;
        exposure.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        const VkDependencyInfo exposureDependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                                  .imageMemoryBarrierCount = 1,
                                                  .pImageMemoryBarriers = &exposure};
        vkCmdPipelineBarrier2(commandBuffer, &exposureDependency);
    }

    Settings settings{};
    settings.lowWidth = low.width;
    settings.lowHeight = low.height;
    settings.outWidth = lensExtent_.width;
    settings.outHeight = lensExtent_.height;
    settings.projectionA = frame.projectionA;
    settings.projectionB = frame.projectionB;
    settings.exposure = frame.autoExposure ? -std::max(frame.exposure, 1e-6F) : std::max(frame.exposure, 1e-6F);
    settings.weightBytes = weightBytes_;
    settings.jitterU = frame.jitterU;
    settings.jitterV = frame.jitterV;
    settings.jitterDeltaU = frame.jitterDeltaU;
    settings.jitterDeltaV = frame.jitterDeltaV;
    settings.depthTolerance = depthTolerance_;
    settings.historyMax = historyMax_;
    settings.detailStrength = frame.detailStrength >= 0.0F ? frame.detailStrength : detailStrength_;
    settings.historyValid = historyValid_ && !frame.cameraCut ? 1.0F : 0.0F;
    std::ranges::copy(weightOffsets_, settings.weightOffset);
    std::ranges::copy(biasOffsets_, settings.biasOffset);

    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout_, 0, 1,
                            &sets_[historyIndex_], 0, nullptr);
    vkCmdPushConstants(commandBuffer, pipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(settings), &settings);
    vkCmdDispatch(commandBuffer, (lensExtent_.width + TileSize - 1) / TileSize,
                  (lensExtent_.height + TileSize - 1) / TileSize, 1);

    for (auto& barrier : barriers) {
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        // Next frame's reconstruction and this frame's scope composite read it.
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    vkCmdPipelineBarrier2(commandBuffer, &dependency);
    historyIndex_ = output;
    historyValid_ = true;
}

void NeuralScopePass::destroy() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (pipeline_)
            vkDestroyPipeline(device_, pipeline_, nullptr);
        if (pipelineLayout_)
            vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
        if (pool_)
            vkDestroyDescriptorPool(device_, pool_, nullptr);
        if (setLayout_)
            vkDestroyDescriptorSetLayout(device_, setLayout_, nullptr);
    }
    pipeline_ = VK_NULL_HANDLE;
    pipelineLayout_ = VK_NULL_HANDLE;
    pool_ = VK_NULL_HANDLE;
    setLayout_ = VK_NULL_HANDLE;
    sets_.fill(VK_NULL_HANDLE);
    for (HdrBuffer& image : color_)
        image.destroy();
    for (HdrBuffer& image : depth_)
        image.destroy();
    weightBuffer_.destroy();
    device_ = VK_NULL_HANDLE;
    initialized_ = false;
    historyValid_ = false;
    historyIndex_ = 0;
}
} // namespace Engine
