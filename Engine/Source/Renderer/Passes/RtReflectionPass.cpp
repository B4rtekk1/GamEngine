#include "Engine/Renderer/Passes/RtReflectionPass.h"

#include "Engine/Renderer/Vulkan/PipelineCache.h"
#include "Engine/Renderer/shader_loader.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace Engine {
namespace {
// Common/RayTracedReflectionQueue.slang: five words per request, and the
// queue header: a VkDispatchIndirectCommand, the count and the capacity.
constexpr VkDeviceSize RequestBytes = 5 * sizeof(std::uint32_t);
constexpr VkDeviceSize QueueWords = 5;
// Reflections need not cover the whole screen: half of it in requests keeps
// the queue at 20 MB for 1080p. Requests past it keep their fallback.
constexpr std::uint32_t CapacityDivisor = 2;

struct PushConstants final {
    float maxRoughness;
    float maxDistance;
};

VkMemoryBarrier2 memoryBarrier(const VkPipelineStageFlags2 srcStage, const VkAccessFlags2 srcAccess,
                               const VkPipelineStageFlags2 dstStage, const VkAccessFlags2 dstAccess) {
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;
    return barrier;
}

VkImageMemoryBarrier2 imageBarrier(const VkImage image, const VkPipelineStageFlags2 srcStage,
                                   const VkAccessFlags2 srcAccess, const VkImageLayout oldLayout,
                                   const VkPipelineStageFlags2 dstStage, const VkAccessFlags2 dstAccess,
                                   const VkImageLayout newLayout) {
    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return barrier;
}

void submit(const VkCommandBuffer cmd, const VkMemoryBarrier2* memory, const VkImageMemoryBarrier2* image) {
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = memory != nullptr ? 1U : 0U;
    dependency.pMemoryBarriers = memory;
    dependency.imageMemoryBarrierCount = image != nullptr ? 1U : 0U;
    dependency.pImageMemoryBarriers = image;
    vkCmdPipelineBarrier2(cmd, &dependency);
}
} // namespace

RtReflectionPass::~RtReflectionPass() {
    destroy();
}

void RtReflectionPass::create(const VkDevice device, const VkExtent2D extent, const VmaAllocator allocator,
                              const bool rayQueries) {
    if (!device || !extent.width || !extent.height)
        throw std::invalid_argument("The ray-traced reflection queue requires a device and an extent");
    destroy();
    device_ = device;
    extent_ = extent;
    rayQueries_ = rayQueries;
    try {
        const std::uint32_t pixels = extent.width * extent.height;
        // Without ray queries nothing is ever queued; the buffers only keep
        // the scene set's bindings valid.
        capacity_ = rayQueries ? std::max(pixels / CapacityDivisor, 1U) : 1U;
        requests_.createDeviceLocalEmpty(device_, RequestBytes * capacity_, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                         allocator);
        queue_.createDeviceLocalEmpty(device_, QueueWords * sizeof(std::uint32_t),
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                          VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                      allocator);
        claims_.createDeviceLocalEmpty(device_, sizeof(std::uint32_t) * (rayQueries ? pixels : 1U),
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       allocator);
        if (!rayQueries)
            return;

        // rt_reflections.slang set 1: HDR, TLAS, vertices, indices, geometry
        // first indices, instance material bases.
        constexpr VkDescriptorType Buffer = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        const std::array<VkDescriptorSetLayoutBinding, 6> bindings{{
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, Buffer, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, Buffer, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, Buffer, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, Buffer, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }};
        VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        layoutInfo.bindingCount = static_cast<std::uint32_t>(bindings.size());
        layoutInfo.pBindings = bindings.data();
        if (vkCreateDescriptorSetLayout(device_, &layoutInfo, nullptr, &setLayout_) != VK_SUCCESS)
            throw std::runtime_error("Could not create ray-traced reflection descriptor layout");
        const std::array<VkDescriptorPoolSize, 3> sizes{{
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, FramesInFlight},
            {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, FramesInFlight},
            {Buffer, FramesInFlight * 4},
        }};
        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.maxSets = FramesInFlight;
        poolInfo.poolSizeCount = static_cast<std::uint32_t>(sizes.size());
        poolInfo.pPoolSizes = sizes.data();
        if (vkCreateDescriptorPool(device_, &poolInfo, nullptr, &pool_) != VK_SUCCESS)
            throw std::runtime_error("Could not create ray-traced reflection descriptor pool");
        const std::array<VkDescriptorSetLayout, FramesInFlight> layouts{setLayout_, setLayout_};
        VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocation.descriptorPool = pool_;
        allocation.descriptorSetCount = FramesInFlight;
        allocation.pSetLayouts = layouts.data();
        if (vkAllocateDescriptorSets(device_, &allocation, sets_.data()) != VK_SUCCESS)
            throw std::runtime_error("Could not allocate ray-traced reflection descriptor sets");
    } catch (...) {
        destroy();
        throw;
    }
}

void RtReflectionPass::createPipeline(Assets::AssetManager& assets, const VkDescriptorSetLayout sceneLayout) {
    if (!rayQueries_ || !setLayout_ || !sceneLayout)
        return;
    destroyPipeline();
    const std::array setLayouts{sceneLayout, setLayout_};
    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants)};
    VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layoutInfo.setLayoutCount = static_cast<std::uint32_t>(setLayouts.size());
    layoutInfo.pSetLayouts = setLayouts.data();
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(device_, &layoutInfo, nullptr, &pipelineLayout_) != VK_SUCCESS)
        throw std::runtime_error("Could not create ray-traced reflection pipeline layout");
    const auto shader = Vkutil::loadShaderModule(device_, assets, "shaders/rt_reflections.spv");
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  nullptr,
                  0,
                  VK_SHADER_STAGE_COMPUTE_BIT,
                  shader.get(),
                  "main",
                  nullptr};
    info.layout = pipelineLayout_;
    if (vkCreateComputePipelines(device_, PipelineCache::get(device_), 1, &info, nullptr, &pipeline_) != VK_SUCCESS) {
        destroyPipeline();
        throw std::runtime_error("Could not create the ray-traced reflection pipeline");
    }
}

void RtReflectionPass::destroyPipeline() noexcept {
    if (device_) {
        if (pipeline_)
            vkDestroyPipeline(device_, pipeline_, nullptr);
        if (pipelineLayout_)
            vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
    }
    pipeline_ = VK_NULL_HANDLE;
    pipelineLayout_ = VK_NULL_HANDLE;
}

void RtReflectionPass::destroy() noexcept {
    destroyPipeline();
    if (device_) {
        if (pool_)
            vkDestroyDescriptorPool(device_, pool_, nullptr);
        if (setLayout_)
            vkDestroyDescriptorSetLayout(device_, setLayout_, nullptr);
    }
    requests_.destroy();
    queue_.destroy();
    claims_.destroy();
    pool_ = VK_NULL_HANDLE;
    setLayout_ = VK_NULL_HANDLE;
    sets_ = {};
    capacity_ = 0;
    rayQueries_ = false;
    extent_ = {};
    device_ = VK_NULL_HANDLE;
}

void RtReflectionPass::prepare(const VkCommandBuffer cmd) const {
    if (!created())
        return;
    constexpr VkPipelineStageFlags2 Shaders =
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    // The previous frame's appends and trace have finished with the header.
    const VkMemoryBarrier2 beforeReset =
        memoryBarrier(Shaders | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                          VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
                      VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    submit(cmd, &beforeReset, nullptr);
    const std::array<std::uint32_t, QueueWords> header{0, 1, 1, 0, capacity_};
    vkCmdUpdateBuffer(cmd, queue_.handle(), 0, sizeof(header), header.data());
    const VkMemoryBarrier2 afterReset =
        memoryBarrier(VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, Shaders,
                      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    submit(cmd, &afterReset, nullptr);
}

void RtReflectionPass::record(const VkCommandBuffer cmd, const std::uint32_t frame, const VkDescriptorSet sceneSet,
                              const VkImage hdr, const VkImageView hdrView, const Inputs& inputs) const {
    if (!pipelineReady() || frame >= FramesInFlight || !sceneSet || !hdr || !hdrView || !inputs.tlas ||
        !inputs.vertices || !inputs.indices || !inputs.geometryFirstIndices || !inputs.instanceMaterialBases)
        return;
    VkWriteDescriptorSetAccelerationStructureKHR structureInfo{
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    structureInfo.accelerationStructureCount = 1;
    structureInfo.pAccelerationStructures = &inputs.tlas;
    const VkDescriptorImageInfo hdrInfo{VK_NULL_HANDLE, hdrView, VK_IMAGE_LAYOUT_GENERAL};
    const std::array<VkDescriptorBufferInfo, 4> buffers{{
        {inputs.vertices, 0, VK_WHOLE_SIZE},
        {inputs.indices, 0, VK_WHOLE_SIZE},
        {inputs.geometryFirstIndices, 0, VK_WHOLE_SIZE},
        {inputs.instanceMaterialBases, 0, VK_WHOLE_SIZE},
    }};
    std::array<VkWriteDescriptorSet, 6> writes{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_[frame], 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &hdrInfo};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &structureInfo, sets_[frame], 1, 0, 1,
                 VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR};
    for (std::uint32_t binding = 2; binding < writes.size(); ++binding)
        writes[binding] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                           nullptr,
                           sets_[frame],
                           binding,
                           0,
                           1,
                           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                           nullptr,
                           &buffers[binding - 2]};
    vkUpdateDescriptorSets(device_, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);

    constexpr VkPipelineStageFlags2 Attachment = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    constexpr VkPipelineStageFlags2 Compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    constexpr VkAccessFlags2 StorageRead = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    constexpr VkAccessFlags2 StorageWrite = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    // The lit colour, the queue the forward programs (fragment) or the
    // visibility reflection pass (compute) appended to, and the frame's TLAS
    // build, recorded before the viewport graph.
    const VkMemoryBarrier2 queued = memoryBarrier(
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | Compute | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        StorageWrite | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR, Compute | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
        StorageRead | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    const VkImageMemoryBarrier2 toStorage = imageBarrier(
        hdr, Attachment | Compute, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | StorageWrite,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, Compute, StorageRead | StorageWrite, VK_IMAGE_LAYOUT_GENERAL);
    submit(cmd, &queued, &toStorage);

    const std::array sets{sceneSet, sets_[frame]};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout_, 0,
                            static_cast<std::uint32_t>(sets.size()), sets.data(), 0, nullptr);
    const PushConstants push{std::clamp(inputs.maxRoughness, 0.01F, 1.0F), std::max(inputs.maxDistance, 1.0F)};
    vkCmdPushConstants(cmd, pipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatchIndirect(cmd, queue_.handle(), 0);

    const VkImageMemoryBarrier2 back = imageBarrier(
        hdr, Compute, StorageWrite, VK_IMAGE_LAYOUT_GENERAL, Attachment | Compute,
        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | StorageRead | StorageWrite,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    submit(cmd, nullptr, &back);
}
} // namespace Engine
