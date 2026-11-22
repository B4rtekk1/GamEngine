#include "Engine/Renderer/Passes/RainOcclusionPass.h"

#include "Engine/Assets/AssetManager.h"
#include "Engine/Renderer/Vulkan/PipelineCache.h"
#include "Engine/Renderer/shader_loader.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace Engine {
namespace {
// Must match RainOcclusionParams in Weather/rain_occlusion.slang.
struct PushConstants {
    float originX;
    float originZ;
    float texelSize;
    std::uint32_t resolution;
    std::uint32_t instanceCount;
    std::uint32_t meshletCount;
    std::uint32_t padding[2];
};
static_assert(sizeof(PushConstants) == 32);

constexpr std::uint32_t InstanceRow = 32768; // rasterMain: groupId.y * 32768 + groupId.x
constexpr std::uint32_t RasterSlices = 32;   // rasterMain: meshlet slices in groupId.z
constexpr VkPipelineStageFlags2 ReaderStages = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                                               VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

VkImageMemoryBarrier2 imageBarrier(const VkImage image, const VkPipelineStageFlags2 srcStage,
                                   const VkAccessFlags2 srcAccess, const VkImageLayout oldLayout,
                                   const VkPipelineStageFlags2 dstStage, const VkAccessFlags2 dstAccess) {
    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return barrier;
}

void submit(const VkCommandBuffer commandBuffer, const VkImageMemoryBarrier2* barriers, const std::uint32_t count) {
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.imageMemoryBarrierCount = count;
    dependency.pImageMemoryBarriers = barriers;
    vkCmdPipelineBarrier2(commandBuffer, &dependency);
}

VkPipeline makePipeline(const VkDevice device, Assets::AssetManager& assets, const VkPipelineLayout layout,
                        const char* entry) {
    const auto shader = Vkutil::loadShaderModule(device, assets, "shaders/rain_occlusion.spv");
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  nullptr,
                  0,
                  VK_SHADER_STAGE_COMPUTE_BIT,
                  shader.get(),
                  entry,
                  nullptr};
    info.layout = layout;
    VkPipeline pipeline{};
    if (vkCreateComputePipelines(device, PipelineCache::get(device), 1, &info, nullptr, &pipeline) != VK_SUCCESS)
        throw std::runtime_error(std::string{"Could not create rain occlusion pipeline "} + entry);
    return pipeline;
}

// The instance and mesh records alternate per frame slot with identical
// contents; only the shared geometry heaps identify what the map was built from.
[[nodiscard]] bool sameSources(const RainOcclusionPass::Sources& a, const RainOcclusionPass::Sources& b) noexcept {
    return a.meshlets == b.meshlets &&
           a.meshletVertices == b.meshletVertices && a.meshletTriangles == b.meshletTriangles &&
           a.vertices == b.vertices && a.instanceCount == b.instanceCount && a.meshletCount == b.meshletCount;
}
} // namespace

RainOcclusionPass::~RainOcclusionPass() {
    destroy();
}

void RainOcclusionPass::create(const VkPhysicalDevice physicalDevice, const VkDevice device,
                               const VmaAllocator allocator, Assets::AssetManager& assets) {
    destroy();
    device_ = device;
    try {
        heights_.create(physicalDevice, device_, {Resolution, Resolution}, allocator, VK_FILTER_NEAREST,
                        VK_FORMAT_R32_UINT, true);
        eroded_.create(physicalDevice, device_, {Resolution, Resolution}, allocator, VK_FILTER_NEAREST,
                       VK_FORMAT_R32_UINT, true);

        std::array<VkDescriptorSetLayoutBinding, 8> bindings{};
        for (std::uint32_t binding = 0; binding < bindings.size(); ++binding)
            bindings[binding] = {binding,
                                 binding < 6 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                                 VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        layoutInfo.bindingCount = static_cast<std::uint32_t>(bindings.size());
        layoutInfo.pBindings = bindings.data();
        if (vkCreateDescriptorSetLayout(device_, &layoutInfo, nullptr, &setLayout_) != VK_SUCCESS)
            throw std::runtime_error("Could not create rain occlusion descriptor layout");

        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants)};
        VkPipelineLayoutCreateInfo pipelineLayoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &setLayout_;
        pipelineLayoutInfo.pushConstantRangeCount = 1;
        pipelineLayoutInfo.pPushConstantRanges = &push;
        if (vkCreatePipelineLayout(device_, &pipelineLayoutInfo, nullptr, &pipelineLayout_) != VK_SUCCESS)
            throw std::runtime_error("Could not create rain occlusion pipeline layout");

        const std::array<VkDescriptorPoolSize, 2> poolSizes{{
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 * FramesInFlight},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * FramesInFlight},
        }};
        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.maxSets = FramesInFlight;
        poolInfo.poolSizeCount = static_cast<std::uint32_t>(poolSizes.size());
        poolInfo.pPoolSizes = poolSizes.data();
        if (vkCreateDescriptorPool(device_, &poolInfo, nullptr, &pool_) != VK_SUCCESS)
            throw std::runtime_error("Could not create rain occlusion descriptor pool");
        const std::array<VkDescriptorSetLayout, FramesInFlight> layouts{setLayout_, setLayout_};
        VkDescriptorSetAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocateInfo.descriptorPool = pool_;
        allocateInfo.descriptorSetCount = FramesInFlight;
        allocateInfo.pSetLayouts = layouts.data();
        if (vkAllocateDescriptorSets(device_, &allocateInfo, sets_.data()) != VK_SUCCESS)
            throw std::runtime_error("Could not allocate rain occlusion descriptor sets");

        clearPipeline_ = makePipeline(device_, assets, pipelineLayout_, "clearMain");
        rasterPipeline_ = makePipeline(device_, assets, pipelineLayout_, "rasterMain");
        erodePipeline_ = makePipeline(device_, assets, pipelineLayout_, "erodeMain");
        dilatePipeline_ = makePipeline(device_, assets, pipelineLayout_, "dilateMain");
    } catch (...) {
        destroy();
        throw;
    }
}

void RainOcclusionPass::destroy() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        for (VkPipeline pipeline : {clearPipeline_, rasterPipeline_, erodePipeline_, dilatePipeline_})
            if (pipeline != VK_NULL_HANDLE)
                vkDestroyPipeline(device_, pipeline, nullptr);
        if (pipelineLayout_ != VK_NULL_HANDLE)
            vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
        if (pool_ != VK_NULL_HANDLE)
            vkDestroyDescriptorPool(device_, pool_, nullptr);
        if (setLayout_ != VK_NULL_HANDLE)
            vkDestroyDescriptorSetLayout(device_, setLayout_, nullptr);
    }
    heights_.destroy();
    eroded_.destroy();
    clearPipeline_ = rasterPipeline_ = erodePipeline_ = dilatePipeline_ = VK_NULL_HANDLE;
    pipelineLayout_ = VK_NULL_HANDLE;
    pool_ = VK_NULL_HANDLE;
    setLayout_ = VK_NULL_HANDLE;
    sets_ = {};
    device_ = VK_NULL_HANDLE;
    initialized_ = enabled_ = rebuild_ = built_ = false;
    builtRevision_ = ~std::uint64_t{0};
    builtSources_ = {};
}

glm::vec4 RainOcclusionPass::prepare(const glm::vec3& camera, const std::uint64_t sceneRevision,
                                     const bool enabled) {
    enabled_ = enabled && created();
    if (!enabled_)
        return glm::vec4{0.0F};
    const float half = 0.5F * static_cast<float>(Resolution) * TexelSize;
    originX_ = std::round(camera.x / SnapDistance) * SnapDistance - half;
    originZ_ = std::round(camera.z / SnapDistance) * SnapDistance - half;
    rebuild_ = !built_ || originX_ != builtOriginX_ || originZ_ != builtOriginZ_ || sceneRevision != builtRevision_;
    if (rebuild_)
        builtRevision_ = sceneRevision;
    // Until record() has run once the images are still UNDEFINED: report no
    // map, and readers treat everything as out in the rain.
    return {originX_, originZ_, TexelSize, initialized_ ? static_cast<float>(Resolution) : 0.0F};
}

void RainOcclusionPass::record(const VkCommandBuffer commandBuffer, const std::uint32_t frame,
                               const Sources& sources) {
    if (!created() || frame >= FramesInFlight)
        return;
    const bool sourcesValid = sources.instances != VK_NULL_HANDLE && sources.meshes != VK_NULL_HANDLE &&
                              sources.meshlets != VK_NULL_HANDLE && sources.meshletVertices != VK_NULL_HANDLE &&
                              sources.meshletTriangles != VK_NULL_HANDLE && sources.vertices != VK_NULL_HANDLE;
    // A grown geometry heap replaces the buffers the map was built from.
    const bool rebuild = enabled_ && (rebuild_ || (sourcesValid && !sameSources(sources, builtSources_)));
    if (initialized_ && !rebuild)
        return;

    // First use: both images leave UNDEFINED. Later: wait for the previous
    // frames' readers before overwriting the map.
    const VkImageLayout oldLayout = initialized_ ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED;
    const std::array<VkImageMemoryBarrier2, 2> toWrite{
        imageBarrier(heights_.image(), ReaderStages, VK_ACCESS_2_SHADER_READ_BIT, oldLayout,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT),
        imageBarrier(eroded_.image(), VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT, oldLayout,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT)};
    submit(commandBuffer, toWrite.data(), static_cast<std::uint32_t>(toWrite.size()));
    initialized_ = true;

    const bool raster = rebuild && sourcesValid && sources.instanceCount != 0;
    const VkDescriptorImageInfo heightsInfo{VK_NULL_HANDLE, heights_.imageView(), VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo erodedInfo{VK_NULL_HANDLE, eroded_.imageView(), VK_IMAGE_LAYOUT_GENERAL};
    // Without scene buffers the storage-buffer bindings keep their previous
    // contents; only the images are needed to clear.
    std::array<VkDescriptorBufferInfo, 6> bufferInfos{{
        {sources.instances, 0, VK_WHOLE_SIZE},
        {sources.meshes, 0, VK_WHOLE_SIZE},
        {sources.meshlets, 0, VK_WHOLE_SIZE},
        {sources.meshletVertices, 0, VK_WHOLE_SIZE},
        {sources.meshletTriangles, 0, VK_WHOLE_SIZE},
        {sources.vertices, 0, VK_WHOLE_SIZE},
    }};
    std::array<VkWriteDescriptorSet, 8> writes{};
    std::uint32_t writeCount = 0;
    if (raster)
        for (std::uint32_t binding = 0; binding < bufferInfos.size(); ++binding)
            writes[writeCount++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_[frame], binding, 0, 1,
                                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufferInfos[binding], nullptr};
    writes[writeCount++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_[frame], 6, 0, 1,
                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &heightsInfo, nullptr, nullptr};
    writes[writeCount++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_[frame], 7, 0, 1,
                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &erodedInfo, nullptr, nullptr};
    vkUpdateDescriptorSets(device_, writeCount, writes.data(), 0, nullptr);

    const PushConstants push{originX_,
                             originZ_,
                             TexelSize,
                             Resolution,
                             raster ? sources.instanceCount : 0U,
                             raster ? sources.meshletCount : 0U,
                             {}};
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout_, 0, 1, &sets_[frame], 0,
                            nullptr);
    vkCmdPushConstants(commandBuffer, pipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    const std::uint32_t tiles = (Resolution + 7U) / 8U;
    const auto computeToCompute = [&] {
        const std::array<VkImageMemoryBarrier2, 2> barriers{
            imageBarrier(heights_.image(), VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT),
            imageBarrier(eroded_.image(), VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT)};
        submit(commandBuffer, barriers.data(), static_cast<std::uint32_t>(barriers.size()));
    };

    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, clearPipeline_);
    vkCmdDispatch(commandBuffer, tiles, tiles, 1);
    if (raster) {
        computeToCompute();
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, rasterPipeline_);
        vkCmdDispatch(commandBuffer, std::min(sources.instanceCount, InstanceRow),
                      (sources.instanceCount + InstanceRow - 1U) / InstanceRow, RasterSlices);
        computeToCompute();
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, erodePipeline_);
        vkCmdDispatch(commandBuffer, tiles, tiles, 1);
        computeToCompute();
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, dilatePipeline_);
        vkCmdDispatch(commandBuffer, tiles, tiles, 1);
    }
    const VkImageMemoryBarrier2 toRead =
        imageBarrier(heights_.image(), VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                     VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL, ReaderStages,
                     VK_ACCESS_2_SHADER_READ_BIT);
    submit(commandBuffer, &toRead, 1);

    if (raster) {
        built_ = true;
        builtOriginX_ = originX_;
        builtOriginZ_ = originZ_;
        builtSources_ = sources;
    } else if (rebuild) {
        // No scene yet: the cleared map reads as open sky; try again next frame.
        built_ = false;
    }
    rebuild_ = false;
}
} // namespace Engine
