#include "Engine/Renderer/Passes/ShadowPass.h"

#include "Engine/Math/Mat4.h"
#include "Engine/Renderer/Culling/GPUCullingPass.h"
#include "Engine/Renderer/Culling/IndexedIndirectDrawCount.h"
#include "Engine/Renderer/Geometry/GpuVertex.h"
#include "Engine/Renderer/Lighting/ReflectionProbeManager.h"
#include "Engine/Renderer/Lighting/VsmPagePolicy.h"
#include "Engine/Renderer/Materials/MaterialBuffer.h"
#include "Engine/Core/Profiler.h"
#include "Engine/Renderer/Vulkan/GpuTimestampProfiler.h"
#include "Engine/Renderer/Vulkan/PipelineCache.h"
#include "Engine/Renderer/Vulkan/renderer_types.h"
#include "Engine/Renderer/shader_loader.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <glm/glm.hpp>
#include <limits>
#include <stdexcept>
#include <vector>

namespace Engine {
namespace {
// PushConstants of Shadow/shadow_meshlet_mesh.slang.
struct MeshletMeshPushConstants final {
    Mat4 lightSpace;
    std::uint32_t page{};
    std::uint32_t entriesPerPage{};
    float pageResolution{};
};
static_assert(sizeof(MeshletMeshPushConstants) == 76);
} // namespace
namespace {
// Receiver-side bias tracks the virtual-shadow texel footprint. Raster bias
// provides a second line of defense for caster rasterization; keep it
// moderate so it suppresses acne without visibly detaching shadows.
constexpr std::array<float, ShadowMap::ClipLevelCount> DepthBiasConstant{0.001F, 0.001F, 0.001F, 0.001F,
                                                                         0.001F, 0.001F, 0.001F};
constexpr std::array<float, ShadowMap::ClipLevelCount> DepthBiasSlope{0.5F, 0.5F, 0.5F, 0.5F, 0.5F, 0.5F, 0.5F};

bool sameMatrix(const Mat4& left, const Mat4& right) {
    return std::memcmp(&left.native(), &right.native(), sizeof(glm::mat4)) == 0;
}

bool clipPageShift(const Mat4& previous, const Mat4& current, std::int32_t& shiftX, std::int32_t& shiftY) {
    return vsmClipPageShift(previous.native(), current.native(), ShadowMap::VirtualPagesPerAxis, shiftX, shiftY);
}

glm::mat4 gpuMatrix(const Culling::GPUMat4& source) {
    glm::mat4 result{};
    std::memcpy(&result, source.data, sizeof(result));
    return result;
}
} // namespace

ShadowPass::~ShadowPass() {
    destroy();
}

void ShadowPass::create(
    VkPhysicalDevice physicalDevice, VkDevice device, ShadowMap& physicalPagePool,
    const std::vector<VkBuffer>& uniformBuffers, const std::vector<VkBuffer>& materialBuffers,
    const std::vector<VkBuffer>& instanceBuffers, const std::vector<VkBuffer>& previousTransformBuffers,
    const std::vector<VkBuffer>& instanceIndexBuffers, const std::vector<VkBuffer>& grassInstanceBuffers,
    const std::vector<VkBuffer>& grassClusterBuffers, const std::vector<VkBuffer>& grassDeformationBuffers,
    const std::vector<VkBuffer>& clusterRangeBuffers, const std::vector<VkBuffer>& clusterIndexBuffers,
    const std::vector<VkBuffer>& reflectionProbeBuffers, const std::vector<VkDescriptorImageInfo>& materialTextures,
    const std::array<VkDescriptorImageInfo, 3>& imageBasedLighting, const VkDeviceSize uniformBufferRange,
    const VmaAllocator allocator, Assets::AssetManager& assets) {
    destroy();
    device_ = device;

    try {
        if (physicalPagePool.image() == VK_NULL_HANDLE) {
            physicalPagePool.create(physicalDevice, device_, allocator);
        }
        shadowMap_ = &physicalPagePool;
        pageTable_.fill(ShadowMap::InvalidPage);
        pagesToRender_.reserve(ShadowMap::PhysicalPageCount);
        pendingPageCommits_.reserve(ShadowMap::PhysicalPageCount);

        if (materialBuffers.size() != uniformBuffers.size() || instanceBuffers.size() != uniformBuffers.size() ||
            previousTransformBuffers.size() != uniformBuffers.size() ||
            instanceIndexBuffers.size() != uniformBuffers.size() ||
            grassInstanceBuffers.size() != uniformBuffers.size() ||
            grassClusterBuffers.size() != uniformBuffers.size() ||
            grassDeformationBuffers.size() != uniformBuffers.size() ||
            clusterRangeBuffers.size() != uniformBuffers.size() ||
            clusterIndexBuffers.size() != uniformBuffers.size() ||
            reflectionProbeBuffers.size() != uniformBuffers.size() || materialTextures.size() != MaxMaterialTextures) {
            throw std::invalid_argument("Invalid material descriptor resources");
        }

        // This is a compact list, not an array indexed by binding number.
        VkDescriptorSetLayoutBinding bindings[36]{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                       nullptr};
        bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                       nullptr};
        bindings[3] = {GrassClusterBinding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                       nullptr};
        bindings[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        bindings[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                       nullptr};
        bindings[6] = {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
        bindings[7] = {GrassDeformationBinding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                       nullptr};
        bindings[8] = {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
        bindings[9] = {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        // Vertex: rain (Weather/rain.slang) lights its streaks per vertex.
        bindings[10] = {10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                        nullptr}; // diffuse irradiance
        bindings[11] = {11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                        VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // GGX prefilter
        bindings[12] = {12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
                        nullptr}; // BRDF integration LUT
        // This is fully populated with fallback descriptors, so it need not be
        // a variable-count binding. Keeping it fixed permits subsequent scene
        // resources (reflection probes) in this shared forward layout.
        bindings[13] = {13, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, MaxMaterialTextures,
                        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                        nullptr};
        bindings[14] = {14, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                        VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[15] = {15, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ReflectionProbeManager::TextureDescriptorCount,
                        VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[16] = {16, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
                        nullptr}; // full-res GTAO visibility
        bindings[17] = {17, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
                        nullptr}; // linear VSM comparison
        bindings[18] = {18, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
                        nullptr}; // RT contact visibility
        bindings[19] = {19, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
                        nullptr}; // resolved directional visibility
        bindings[20] = {20, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
                        nullptr}; // full-res screen-space GI
        bindings[21] = {21, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
                        nullptr}; // DDGI irradiance atlas
        bindings[22] = {22, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
                        nullptr}; // DDGI distance atlas
        bindings[23] = {23, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
                        nullptr}; // DDGI volume
        bindings[24] = {LocalLightBinding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                        nullptr}; // every local light (rain reads it per vertex); see setLocalLights()
        bindings[25] = {LocalShadowMaskBinding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                        VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}; // see setLocalShadowMask()
        bindings[26] = {TileLightBinding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
                        nullptr}; // depth-bounded tile light lists; see setTileLights()
        bindings[27] = {SsrDepthBinding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
                        nullptr}; // SSR closest-depth pyramid; see setSsrTextures()
        bindings[28] = {SsrRadianceBinding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                        VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}; // previous frame's lit colour mip chain
        bindings[29] = {RainOcclusionBinding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                        nullptr}; // rain occlusion height map; see setRainOcclusion()
        // Hybrid reflections: Forward and the visibility-buffer reflection
        // pass queue what SSR could not resolve; see setRtReflectionQueue().
        for (const std::uint32_t binding :
             {RtReflectionRequestBinding, RtReflectionQueueBinding, RtReflectionClaimBinding})
            bindings[binding] = {binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                 VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        // Projected decals, applied by Forward before lighting; see setDecals().
        bindings[DecalBinding] = {DecalBinding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                  VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[DecalTextureBinding] = {DecalTextureBinding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                         DecalTextureCount, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                                         nullptr};
        bindings[DecalGridBinding] = {DecalGridBinding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                      VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        // The DDGI ray generation shader binds this set directly to shade hits
        // with the frame data, materials, their textures and the sky.
        if (rayTracingStages_)
            for (const std::uint32_t binding : {1U, 2U, 11U, 13U})
                bindings[binding].stageFlags |= VK_SHADER_STAGE_RAYGEN_BIT_KHR;
        // Mesh-shader forward pipelines run the vertex programs in meshMain.
        // The visibility-buffer resolve (VisibilityBufferPass) runs both the
        // vertex and the fragment programs in one compute shader.
        if (meshShaderStages_)
            for (VkDescriptorSetLayoutBinding& binding : bindings) {
                if ((binding.stageFlags & VK_SHADER_STAGE_VERTEX_BIT) != 0)
                    binding.stageFlags |= VK_SHADER_STAGE_MESH_BIT_EXT;
                binding.stageFlags |= VK_SHADER_STAGE_COMPUTE_BIT;
            }
        // The volumetric fog kernels bind this set to read the frame data,
        // light clusters, local lights and the shadow map from compute.
        for (VkDescriptorSetLayoutBinding& binding : bindings)
            binding.stageFlags |= VK_SHADER_STAGE_COMPUTE_BIT;
        const VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                                         0, static_cast<std::uint32_t>(std::size(bindings)), bindings};
        if (vkCreateDescriptorSetLayout(device_, &layoutInfo, nullptr, &descriptorSetLayout_) != VK_SUCCESS) {
            throw std::runtime_error("Could not create shadow descriptor-set layout");
        }

        const std::uint32_t frameCount = static_cast<std::uint32_t>(uniformBuffers.size());
        // Six descriptor sets are allocated per frame. Each carries shadow,
        // IBL and material samplers, two UBOs and nine SSBOs.
        const VkDescriptorPoolSize poolSizes[] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
             frameCount * 6U *
                 (MaxMaterialTextures + 17U + ReflectionProbeManager::TextureDescriptorCount + DecalTextureCount)},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, frameCount * 6U * 2U},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, frameCount * 6U * 15U},
        };
        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.maxSets = frameCount * 6;
        poolInfo.poolSizeCount = std::size(poolSizes);
        poolInfo.pPoolSizes = poolSizes;
        if (vkCreateDescriptorPool(device_, &poolInfo, nullptr, &descriptorPool_) != VK_SUCCESS) {
            throw std::runtime_error("Could not create shadow descriptor pool");
        }

        std::vector<VkDescriptorSetLayout> layouts(frameCount * 6, descriptorSetLayout_);
        descriptorSets_.resize(frameCount);
        grassDescriptorSets_.resize(frameCount);
        grassVelocityDescriptorSets_.resize(frameCount);
        grassShadowDescriptorSets_.resize(frameCount);
        shadowDescriptorSets_.resize(frameCount);
        shadowTwoSidedDescriptorSets_.resize(frameCount);
        gtaoDescriptorCache_.resize(frameCount);
        gtaoDescriptorCacheValid_.assign(frameCount, false);
        grassVisibleDescriptorCache_.resize(frameCount);
        grassVelocityVisibleDescriptorCache_.resize(frameCount);
        grassShadowVisibleDescriptorCache_.resize(frameCount);
        grassVisibleDescriptorCacheValid_.assign(frameCount, false);
        grassVelocityVisibleDescriptorCacheValid_.assign(frameCount, false);
        grassShadowVisibleDescriptorCacheValid_.assign(frameCount, false);
        VkDescriptorSetAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocateInfo.descriptorPool = descriptorPool_;
        std::vector<VkDescriptorSet> allDescriptorSets(frameCount * 6);
        allocateInfo.descriptorSetCount = frameCount * 6;
        allocateInfo.pSetLayouts = layouts.data();
        if (vkAllocateDescriptorSets(device_, &allocateInfo, allDescriptorSets.data()) != VK_SUCCESS) {
            throw std::runtime_error("Could not allocate shadow descriptor sets");
        }
        std::copy_n(allDescriptorSets.begin(), frameCount, descriptorSets_.begin());
        std::copy_n(allDescriptorSets.begin() + frameCount, frameCount, grassDescriptorSets_.begin());
        std::copy_n(allDescriptorSets.begin() + frameCount * 2, frameCount, grassVelocityDescriptorSets_.begin());
        std::copy_n(allDescriptorSets.begin() + frameCount * 3, frameCount, grassShadowDescriptorSets_.begin());
        std::copy_n(allDescriptorSets.begin() + frameCount * 4, frameCount, shadowDescriptorSets_.begin());
        std::copy_n(allDescriptorSets.begin() + frameCount * 5, frameCount, shadowTwoSidedDescriptorSets_.begin());

        pageTableBuffers_.resize(frameCount);
        uploadedPageTables_.resize(frameCount);
        uploadedPageTablesValid_.assign(frameCount, false);
        for (std::unique_ptr<Buffer>& buffer : pageTableBuffers_) {
            buffer = std::make_unique<Buffer>();
            buffer->createDeviceLocalEmpty(device_, sizeof(std::uint32_t) * pageTable_.size(),
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                           allocator);
        }

        const VkDescriptorImageInfo imageInfo{shadowMap_->sampler(), shadowMap_->imageView(),
                                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo depthImageInfo{shadowMap_->depthSampler(), shadowMap_->imageView(),
                                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo linearImageInfo{shadowMap_->linearSampler(), shadowMap_->imageView(),
                                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        for (std::uint32_t frame = 0; frame < frameCount; ++frame) {
            const VkDescriptorBufferInfo bufferInfo{uniformBuffers[frame], 0, uniformBufferRange};
            const VkDescriptorBufferInfo materialInfo{materialBuffers[frame], 0, VK_WHOLE_SIZE};
            const VkDescriptorBufferInfo pageTableInfo{pageTableBuffers_[frame]->handle(), 0, VK_WHOLE_SIZE};
            const VkDescriptorBufferInfo instanceInfo{instanceBuffers[frame], 0, VK_WHOLE_SIZE};
            const VkDescriptorBufferInfo previousTransformInfo{previousTransformBuffers[frame], 0, VK_WHOLE_SIZE};
            const VkDescriptorBufferInfo instanceIndexInfo{instanceIndexBuffers[frame], 0, VK_WHOLE_SIZE};
            const VkDescriptorBufferInfo grassInstanceInfo{grassInstanceBuffers[frame], 0, VK_WHOLE_SIZE};
            const VkDescriptorBufferInfo grassClusterInfo{grassClusterBuffers[frame], 0, VK_WHOLE_SIZE};
            const VkDescriptorBufferInfo grassDeformationInfo{grassDeformationBuffers[frame], 0, VK_WHOLE_SIZE};
            const VkDescriptorBufferInfo clusterRangeInfo{clusterRangeBuffers[frame], 0, VK_WHOLE_SIZE};
            const VkDescriptorBufferInfo clusterIndexInfo{clusterIndexBuffers[frame], 0, VK_WHOLE_SIZE};
            const VkDescriptorBufferInfo reflectionProbeInfo{reflectionProbeBuffers[frame], 0, VK_WHOLE_SIZE};
            std::vector<VkDescriptorImageInfo> reflectionTextures(ReflectionProbeManager::TextureDescriptorCount,
                                                                  imageBasedLighting[1]);
            VkWriteDescriptorSet writes[24]{};
            writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                         nullptr,
                         descriptorSets_[frame],
                         0,
                         0,
                         1,
                         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                         &imageInfo,
                         nullptr,
                         nullptr};
            writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                         nullptr,
                         descriptorSets_[frame],
                         1,
                         0,
                         1,
                         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                         nullptr,
                         &bufferInfo,
                         nullptr};
            writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSets_[frame], 2,      0, 1,
                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &materialInfo,          nullptr};
            writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                         nullptr,
                         descriptorSets_[frame],
                         13,
                         0,
                         MaxMaterialTextures,
                         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                         materialTextures.data(),
                         nullptr};
            writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSets_[frame], 4,      0, 1,
                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &pageTableInfo,         nullptr};
            writes[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSets_[frame], 5,      0, 1,
                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &instanceInfo,          nullptr};
            writes[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSets_[frame], 6,      0, 1,
                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &instanceIndexInfo,     nullptr};
            writes[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                         nullptr,
                         descriptorSets_[frame],
                         GrassClusterBinding,
                         0,
                         1,
                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                         nullptr,
                         &grassClusterInfo,
                         nullptr};
            writes[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                         nullptr,
                         descriptorSets_[frame],
                         GrassDeformationBinding,
                         0,
                         1,
                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                         nullptr,
                         &grassDeformationInfo,
                         nullptr};
            writes[9] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                         nullptr,
                         descriptorSets_[frame],
                         9,
                         0,
                         1,
                         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                         &depthImageInfo,
                         nullptr,
                         nullptr};
            writes[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSets_[frame], 8,      0, 1,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &previousTransformInfo, nullptr};
            writes[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                          nullptr,
                          descriptorSets_[frame],
                          10,
                          0,
                          1,
                          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                          &imageBasedLighting[0],
                          nullptr,
                          nullptr};
            writes[12] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                          nullptr,
                          descriptorSets_[frame],
                          11,
                          0,
                          1,
                          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                          &imageBasedLighting[1],
                          nullptr,
                          nullptr};
            writes[13] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                          nullptr,
                          descriptorSets_[frame],
                          12,
                          0,
                          1,
                          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                          &imageBasedLighting[2],
                          nullptr,
                          nullptr};
            writes[14] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSets_[frame], 14,     0, 1,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &reflectionProbeInfo,   nullptr};
            writes[15] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                          nullptr,
                          descriptorSets_[frame],
                          15,
                          0,
                          ReflectionProbeManager::TextureDescriptorCount,
                          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                          reflectionTextures.data(),
                          nullptr,
                          nullptr};
            // Replaced with the GTAO output as soon as that pass is created.
            // A valid 2D fallback is required even while the first history is cleared.
            writes[16] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                          nullptr,
                          descriptorSets_[frame],
                          16,
                          0,
                          1,
                          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                          materialTextures.data(),
                          nullptr,
                          nullptr};
            writes[17] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                          nullptr,
                          descriptorSets_[frame],
                          17,
                          0,
                          1,
                          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                          &linearImageInfo,
                          nullptr,
                          nullptr};
            // Replaced with the SSGI result once that pass exists. Forward
            // samples it only while the frame flags SSGI as active.
            writes[18] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                          nullptr,
                          descriptorSets_[frame],
                          20,
                          0,
                          1,
                          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                          materialTextures.data(),
                          nullptr,
                          nullptr};
            // DDGI fallbacks until setDdgiResources(); the frame UBO is only a
            // placeholder of the right type and is never read as a volume.
            writes[19] = writes[18];
            writes[19].dstBinding = 21;
            writes[20] = writes[18];
            writes[20].dstBinding = 22;
            writes[21] = writes[1];
            writes[21].dstBinding = 23;
            // 2D fallbacks until the SSR pass binds its images.
            writes[22] = writes[18];
            writes[22].dstBinding = SsrDepthBinding;
            writes[23] = writes[18];
            writes[23].dstBinding = SsrRadianceBinding;
            // Standard forward consumes bindings 3/7 as the clustered range
            // headers and compact light-index list.  Grass descriptors below
            // retain their vertex-only cluster/deformation bindings.
            writes[7].pBufferInfo = &clusterRangeInfo;
            writes[8].pBufferInfo = &clusterIndexInfo;
            vkUpdateDescriptorSets(device_, std::size(writes), writes, 0, nullptr);
            writes[7].pBufferInfo = &grassClusterInfo;
            writes[8].pBufferInfo = &grassDeformationInfo;
            writes[0].dstSet = grassDescriptorSets_[frame];
            writes[1].dstSet = grassDescriptorSets_[frame];
            writes[2].dstSet = grassDescriptorSets_[frame];
            writes[3].dstSet = grassDescriptorSets_[frame];
            writes[4].dstSet = grassDescriptorSets_[frame];
            writes[5].dstSet = grassDescriptorSets_[frame];
            writes[5].pBufferInfo = &grassInstanceInfo;
            writes[6].dstSet = grassDescriptorSets_[frame];
            writes[7].dstSet = grassDescriptorSets_[frame];
            writes[8].dstSet = grassDescriptorSets_[frame];
            writes[9].dstSet = grassDescriptorSets_[frame];
            writes[10].dstSet = grassDescriptorSets_[frame];
            vkUpdateDescriptorSets(device_, std::size(writes), writes, 0, nullptr);
            for (VkWriteDescriptorSet& write : writes)
                write.dstSet = grassVelocityDescriptorSets_[frame];
            vkUpdateDescriptorSets(device_, std::size(writes), writes, 0, nullptr);
            for (VkWriteDescriptorSet& write : writes)
                write.dstSet = grassShadowDescriptorSets_[frame];
            vkUpdateDescriptorSets(device_, std::size(writes), writes, 0, nullptr);
            // Shadow bindings 3/7 retain source instances and indices for
            // overflow fallback; 5/6 are rebound to compact transforms and
            // material offsets immediately before the shadow draw.
            writes[5].pBufferInfo = &instanceInfo;
            writes[6].pBufferInfo = &instanceIndexInfo;
            writes[7].pBufferInfo = &instanceInfo;
            writes[8].pBufferInfo = &instanceIndexInfo;
            for (VkWriteDescriptorSet& write : writes)
                write.dstSet = shadowDescriptorSets_[frame];
            vkUpdateDescriptorSets(device_, std::size(writes), writes, 0, nullptr);
            for (VkWriteDescriptorSet& write : writes)
                write.dstSet = shadowTwoSidedDescriptorSets_[frame];
            vkUpdateDescriptorSets(device_, std::size(writes), writes, 0, nullptr);
        }

        const auto opaqueShader = Vkutil::loadShaderModule(device_, assets, "shaders/shadow_opaque.spv");
        const std::array opaqueStages{
            VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                            VK_SHADER_STAGE_VERTEX_BIT, opaqueShader.get(), "main", nullptr},
        };
        const auto shader = Vkutil::loadShaderModule(device_, assets, "shaders/shadow_map.spv");
        const std::array stages{
            VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                            VK_SHADER_STAGE_VERTEX_BIT, shader.get(), "vertexMain", nullptr},
            VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                            VK_SHADER_STAGE_FRAGMENT_BIT, shader.get(), "fragmentMain", nullptr},
        };
        const VkPushConstantRange pushConstantRange{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::mat4)};
        VkPipelineLayoutCreateInfo pipelineLayoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &descriptorSetLayout_;
        pipelineLayoutInfo.pushConstantRangeCount = 1;
        pipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;
        if (vkCreatePipelineLayout(device_, &pipelineLayoutInfo, nullptr, &pipelineLayout_) != VK_SUCCESS) {
            throw std::runtime_error("Could not create shadow pipeline layout");
        }

        const VkVertexInputBindingDescription vertexBindings[] = {
            {0, sizeof(GpuVertex), VK_VERTEX_INPUT_RATE_VERTEX},
        };
        const VkVertexInputAttributeDescription attributes[] = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(GpuVertex, px)},
            {2, 0, VK_FORMAT_R16G16_SFLOAT, offsetof(GpuVertex, texCoord)},
            {3, 0, VK_FORMAT_R32_UINT, offsetof(GpuVertex, tangentFrame)},
            {4, 0, VK_FORMAT_R16G16_SFLOAT, offsetof(GpuVertex, texCoord1)},
            {8, 0, VK_FORMAT_R32_UINT, offsetof(GpuVertex, materialIndex)},
        };
        VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        vertexInput.vertexBindingDescriptionCount = std::size(vertexBindings);
        vertexInput.pVertexBindingDescriptions = vertexBindings;
        vertexInput.vertexAttributeDescriptionCount = std::size(attributes);
        vertexInput.pVertexAttributeDescriptions = attributes;
        VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        viewport.viewportCount = 1;
        viewport.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rasterizer{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
        // The main pass renders glTF double-sided foliage. Its transparent
        // pixels are already discarded by shadow_map::fragmentMain, so it must also cast
        // a shadow when the light sees the back of a leaf card.
        rasterizer.cullMode = VK_CULL_MODE_BACK_BIT;
        rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rasterizer.lineWidth = 1.0F;
        rasterizer.depthBiasEnable = VK_TRUE;
        VkPipelineMultisampleStateCreateInfo multisampling{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        depth.depthTestEnable = VK_TRUE;
        depth.depthWriteEnable = VK_TRUE;
        depth.depthCompareOp = VK_COMPARE_OP_LESS;
        constexpr VkDynamicState dynamicStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                                    VK_DYNAMIC_STATE_DEPTH_BIAS};
        VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dynamic.dynamicStateCount = std::size(dynamicStates);
        dynamic.pDynamicStates = dynamicStates;
        VkGraphicsPipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pipelineInfo.stageCount = std::size(stages);
        pipelineInfo.pStages = stages.data();
        pipelineInfo.pVertexInputState = &vertexInput;
        pipelineInfo.pInputAssemblyState = &assembly;
        pipelineInfo.pViewportState = &viewport;
        pipelineInfo.pRasterizationState = &rasterizer;
        pipelineInfo.pMultisampleState = &multisampling;
        pipelineInfo.pDepthStencilState = &depth;
        pipelineInfo.pDynamicState = &dynamic;
        VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        rendering.depthAttachmentFormat = shadowMap_->format();
        pipelineInfo.pNext = &rendering;
        pipelineInfo.layout = pipelineLayout_;
        pipelineInfo.renderPass = VK_NULL_HANDLE;
        pipelineInfo.stageCount = std::size(opaqueStages);
        pipelineInfo.pStages = opaqueStages.data();
        if (vkCreateGraphicsPipelines(device_, PipelineCache::get(device_), 1, &pipelineInfo, nullptr,
                                      &opaquePipeline_) != VK_SUCCESS) {
            throw std::runtime_error("Could not create opaque shadow pipeline");
        }
        if (meshShaderStages_ && meshletDrawLayout_ != VK_NULL_HANDLE) {
            // Same state as the opaque pipeline; meshMain emits the primitives.
            const VkDescriptorSetLayout meshSetLayouts[] = {descriptorSetLayout_, meshletDrawLayout_};
            const VkPushConstantRange meshPushConstants{VK_SHADER_STAGE_MESH_BIT_EXT, 0,
                                                        sizeof(MeshletMeshPushConstants)};
            VkPipelineLayoutCreateInfo meshLayoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            meshLayoutInfo.setLayoutCount = std::size(meshSetLayouts);
            meshLayoutInfo.pSetLayouts = meshSetLayouts;
            meshLayoutInfo.pushConstantRangeCount = 1;
            meshLayoutInfo.pPushConstantRanges = &meshPushConstants;
            if (vkCreatePipelineLayout(device_, &meshLayoutInfo, nullptr, &meshletMeshPipelineLayout_) != VK_SUCCESS)
                throw std::runtime_error("Could not create mesh-shader shadow pipeline layout");
            const auto meshShader = Vkutil::loadShaderModule(device_, assets, "shaders/shadow_meshlet_mesh.spv");
            const VkPipelineShaderStageCreateInfo meshStage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                            nullptr,
                                                            0,
                                                            VK_SHADER_STAGE_MESH_BIT_EXT,
                                                            meshShader.get(),
                                                            "main",
                                                            nullptr};
            VkGraphicsPipelineCreateInfo meshPipelineInfo = pipelineInfo;
            meshPipelineInfo.stageCount = 1;
            meshPipelineInfo.pStages = &meshStage;
            meshPipelineInfo.pVertexInputState = nullptr;
            meshPipelineInfo.pInputAssemblyState = nullptr;
            meshPipelineInfo.layout = meshletMeshPipelineLayout_;
            if (vkCreateGraphicsPipelines(device_, PipelineCache::get(device_), 1, &meshPipelineInfo, nullptr,
                                          &meshletMeshPipeline_) != VK_SUCCESS)
                throw std::runtime_error("Could not create mesh-shader shadow pipeline");
            // Two-sided (foliage) casters: both faces, alpha-tested fragments.
            const auto alphaShader = Vkutil::loadShaderModule(device_, assets, "shaders/shadow_meshlet_mesh_alpha.spv");
            const std::array alphaStages{
                VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                                VK_SHADER_STAGE_MESH_BIT_EXT, alphaShader.get(), "meshMain", nullptr},
                VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                                VK_SHADER_STAGE_FRAGMENT_BIT, alphaShader.get(), "fragmentMain",
                                                nullptr},
            };
            VkPipelineRasterizationStateCreateInfo twoSidedRasterizer = rasterizer;
            twoSidedRasterizer.cullMode = VK_CULL_MODE_NONE;
            meshPipelineInfo.stageCount = static_cast<std::uint32_t>(alphaStages.size());
            meshPipelineInfo.pStages = alphaStages.data();
            meshPipelineInfo.pRasterizationState = &twoSidedRasterizer;
            if (vkCreateGraphicsPipelines(device_, PipelineCache::get(device_), 1, &meshPipelineInfo, nullptr,
                                          &meshletAlphaMeshPipeline_) != VK_SUCCESS)
                throw std::runtime_error("Could not create alpha-tested mesh-shader shadow pipeline");
            drawMeshTasksIndirect_ = reinterpret_cast<PFN_vkCmdDrawMeshTasksIndirectEXT>(
                vkGetDeviceProcAddr(device_, "vkCmdDrawMeshTasksIndirectEXT"));
        }
        pipelineInfo.stageCount = std::size(stages);
        pipelineInfo.pStages = stages.data();
        if (vkCreateGraphicsPipelines(device_, PipelineCache::get(device_), 1, &pipelineInfo, nullptr, &pipeline_) !=
            VK_SUCCESS) {
            throw std::runtime_error("Could not create shadow pipeline");
        }

        rasterizer.cullMode = VK_CULL_MODE_NONE;
        if (vkCreateGraphicsPipelines(device_, PipelineCache::get(device_), 1, &pipelineInfo, nullptr,
                                      &twoSidedPipeline_) != VK_SUCCESS) {
            throw std::runtime_error("Could not create two-sided shadow pipeline");
        }

        const auto grassShader = Vkutil::loadShaderModule(device_, assets, "shaders/grass_shadow.spv");
        const std::array grassStages{
            VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                            VK_SHADER_STAGE_VERTEX_BIT, grassShader.get(), "vertexMain", nullptr},
            VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                            VK_SHADER_STAGE_FRAGMENT_BIT, grassShader.get(), "fragmentMain", nullptr},
        };
        pipelineInfo.stageCount = std::size(grassStages);
        pipelineInfo.pStages = grassStages.data();
        // grass_shadow consumes position, UV0 and material index only.
        const VkVertexInputAttributeDescription grassAttributes[] = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(GpuVertex, px)},
            {2, 0, VK_FORMAT_R16G16_SFLOAT, offsetof(GpuVertex, texCoord)},
            {8, 0, VK_FORMAT_R32_UINT, offsetof(GpuVertex, materialIndex)},
        };
        vertexInput.vertexAttributeDescriptionCount = std::size(grassAttributes);
        vertexInput.pVertexAttributeDescriptions = grassAttributes;
        if (vkCreateGraphicsPipelines(device_, PipelineCache::get(device_), 1, &pipelineInfo, nullptr,
                                      &grassPipeline_) != VK_SUCCESS) {
            throw std::runtime_error("Could not create grass shadow pipeline");
        }
    } catch (...) {
        destroy();
        throw;
    }
}

void ShadowPass::setGtaoTexture(const std::uint32_t frameIndex, const VkDescriptorImageInfo& texture) const {
    const auto& cached = gtaoDescriptorCache_.at(frameIndex);
    if (gtaoDescriptorCacheValid_.at(frameIndex) && cached.sampler == texture.sampler &&
        cached.imageView == texture.imageView && cached.imageLayout == texture.imageLayout)
        return;
    const VkDescriptorSet set = descriptorSets_.at(frameIndex);
    const VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,    nullptr,  set,     16,     0, 1,
                                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &texture, nullptr, nullptr};
    vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
    gtaoDescriptorCache_[frameIndex] = texture;
    gtaoDescriptorCacheValid_[frameIndex] = true;
}

void ShadowPass::setLocalLights(const std::uint32_t frameIndex, const VkBuffer lights) const {
    const VkDescriptorBufferInfo info{lights, 0, VK_WHOLE_SIZE};
    // Only forward shading reads the lights, but every set shares the layout;
    // a valid buffer keeps any pipeline that statically declares it safe.
    for (const auto* sets : {&descriptorSets_, &grassDescriptorSets_, &grassVelocityDescriptorSets_,
                             &grassShadowDescriptorSets_, &shadowDescriptorSets_, &shadowTwoSidedDescriptorSets_}) {
        const VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                         nullptr,
                                         sets->at(frameIndex),
                                         LocalLightBinding,
                                         0,
                                         1,
                                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                         nullptr,
                                         &info,
                                         nullptr};
        vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
    }
}

void ShadowPass::setTileLights(const std::uint32_t frameIndex, const VkBuffer lists) const {
    const VkDescriptorBufferInfo info{lists, 0, VK_WHOLE_SIZE};
    for (const auto* sets : {&descriptorSets_, &grassDescriptorSets_, &grassVelocityDescriptorSets_,
                             &grassShadowDescriptorSets_, &shadowDescriptorSets_, &shadowTwoSidedDescriptorSets_}) {
        const VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                         nullptr,
                                         sets->at(frameIndex),
                                         TileLightBinding,
                                         0,
                                         1,
                                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                         nullptr,
                                         &info,
                                         nullptr};
        vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
    }
}

void ShadowPass::setRtReflectionQueue(const std::uint32_t frameIndex, const VkBuffer requests, const VkBuffer queue,
                                      const VkBuffer claims) const {
    const std::array<VkDescriptorBufferInfo, 3> infos{{
        {requests, 0, VK_WHOLE_SIZE},
        {queue, 0, VK_WHOLE_SIZE},
        {claims, 0, VK_WHOLE_SIZE},
    }};
    for (const auto* sets : {&descriptorSets_, &grassDescriptorSets_, &grassVelocityDescriptorSets_,
                             &grassShadowDescriptorSets_, &shadowDescriptorSets_, &shadowTwoSidedDescriptorSets_}) {
        std::array<VkWriteDescriptorSet, 3> writes{};
        for (std::uint32_t i = 0; i < writes.size(); ++i)
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                         nullptr,
                         sets->at(frameIndex),
                         RtReflectionRequestBinding + i,
                         0,
                         1,
                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                         nullptr,
                         &infos[i],
                         nullptr};
        vkUpdateDescriptorSets(device_, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }
}

void ShadowPass::setLocalShadowMask(const std::uint32_t frameIndex, const VkDescriptorImageInfo& mask) const {
    for (const auto* sets : {&descriptorSets_, &grassDescriptorSets_, &grassVelocityDescriptorSets_,
                             &grassShadowDescriptorSets_, &shadowDescriptorSets_, &shadowTwoSidedDescriptorSets_}) {
        const VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                         nullptr,
                                         sets->at(frameIndex),
                                         LocalShadowMaskBinding,
                                         0,
                                         1,
                                         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                         &mask,
                                         nullptr,
                                         nullptr};
        vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
    }
}

void ShadowPass::setRainOcclusion(const std::uint32_t frameIndex, const VkDescriptorImageInfo& map) const {
    // Every set shares the layout; a valid image keeps any pipeline that
    // statically declares the binding safe.
    for (const auto* sets : {&descriptorSets_, &grassDescriptorSets_, &grassVelocityDescriptorSets_,
                             &grassShadowDescriptorSets_, &shadowDescriptorSets_, &shadowTwoSidedDescriptorSets_}) {
        const VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                         nullptr,
                                         sets->at(frameIndex),
                                         RainOcclusionBinding,
                                         0,
                                         1,
                                         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                         &map,
                                         nullptr,
                                         nullptr};
        vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
    }
}

void ShadowPass::setDecals(const std::uint32_t frameIndex, const VkBuffer decals, const VkBuffer grid,
                           const std::span<const VkDescriptorImageInfo> textures) const {
    if (textures.size() != DecalTextureCount)
        throw std::invalid_argument("ShadowPass::setDecals expects DecalTextureCount images");
    const VkDescriptorBufferInfo decalInfo{decals, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo gridInfo{grid, 0, VK_WHOLE_SIZE};
    // Every set shares the layout; valid resources keep any pipeline that
    // statically declares the bindings safe.
    for (const auto* sets : {&descriptorSets_, &grassDescriptorSets_, &grassVelocityDescriptorSets_,
                             &grassShadowDescriptorSets_, &shadowDescriptorSets_, &shadowTwoSidedDescriptorSets_}) {
        const std::array<VkWriteDescriptorSet, 3> writes{{
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets->at(frameIndex), DecalBinding, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &decalInfo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets->at(frameIndex), DecalTextureBinding, 0,
             DecalTextureCount, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, textures.data(), nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets->at(frameIndex), DecalGridBinding, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &gridInfo, nullptr},
        }};
        vkUpdateDescriptorSets(device_, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }
}

void ShadowPass::setSsgiTexture(const std::uint32_t frameIndex, const VkDescriptorImageInfo& texture) const {
    const VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                     nullptr,
                                     descriptorSets_.at(frameIndex),
                                     20,
                                     0,
                                     1,
                                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                     &texture,
                                     nullptr,
                                     nullptr};
    vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
}

void ShadowPass::setSsrTextures(const std::uint32_t frameIndex, const VkDescriptorImageInfo& depthPyramid,
                                const VkDescriptorImageInfo& radiance) const {
    std::array<VkWriteDescriptorSet, 2> writes{};
    for (std::size_t i = 0; i < writes.size(); ++i)
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                     nullptr,
                     descriptorSets_.at(frameIndex),
                     i == 0 ? SsrDepthBinding : SsrRadianceBinding,
                     0,
                     1,
                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                     i == 0 ? &depthPyramid : &radiance,
                     nullptr,
                     nullptr};
    vkUpdateDescriptorSets(device_, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void ShadowPass::setDdgiResources(const std::uint32_t frameIndex, const VkDescriptorImageInfo& irradiance,
                                  const VkDescriptorImageInfo& distance, const VkBuffer volume,
                                  const VkDeviceSize volumeSize) const {
    const VkDescriptorBufferInfo volumeInfo{volume, 0, volumeSize};
    std::array<VkWriteDescriptorSet, 3> writes{};
    for (auto& write : writes) {
        write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = descriptorSets_.at(frameIndex);
        write.descriptorCount = 1;
    }
    writes[0].dstBinding = 21;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &irradiance;
    writes[1].dstBinding = 22;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].pImageInfo = &distance;
    writes[2].dstBinding = 23;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[2].pBufferInfo = &volumeInfo;
    vkUpdateDescriptorSets(device_, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void ShadowPass::setContactShadowTexture(const std::uint32_t frameIndex, const VkDescriptorImageInfo& texture) const {
    const std::array sets{descriptorSets_.at(frameIndex), grassDescriptorSets_.at(frameIndex),
                          grassVelocityDescriptorSets_.at(frameIndex)};
    std::array<VkWriteDescriptorSet, sets.size()> writes{};
    for (std::size_t index = 0; index < sets.size(); ++index) {
        writes[index] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,    nullptr,  sets[index], 18,     0, 1,
                         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &texture, nullptr,     nullptr};
    }
    vkUpdateDescriptorSets(device_, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void ShadowPass::setDirectionalVisibility(const std::uint32_t frameIndex, const VkDescriptorImageInfo& texture) const {
    const VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                     nullptr,
                                     descriptorSets_.at(frameIndex),
                                     19,
                                     0,
                                     1,
                                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                     &texture,
                                     nullptr,
                                     nullptr};
    vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
}

void ShadowPass::sharePageTables(const ShadowPass& owner) const {
    for (std::uint32_t frame = 0; frame < descriptorSets_.size(); ++frame) {
        const VkDescriptorBufferInfo pageTable{owner.pageTableBuffer(frame), 0, VK_WHOLE_SIZE};
        const VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                         nullptr,
                                         descriptorSets_[frame],
                                         4,
                                         0,
                                         1,
                                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                         nullptr,
                                         &pageTable,
                                         nullptr};
        vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
    }
}

void ShadowPass::setShadowInstanceTransforms(const std::uint32_t frameIndex, const VkBuffer transforms,
                                             const VkBuffer materialOffsets, const bool twoSided) const {
    if (frameIndex >= descriptorSets_.size() || transforms == VK_NULL_HANDLE || materialOffsets == VK_NULL_HANDLE) {
        throw std::out_of_range("Shadow transform descriptor resources are invalid");
    }
    const VkDescriptorBufferInfo transformInfo{transforms, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo materialInfo{materialOffsets, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet writes[2]{};
    const VkDescriptorSet target =
        twoSided ? shadowTwoSidedDescriptorSets_.at(frameIndex) : shadowDescriptorSets_.at(frameIndex);
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, target,         5,      0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &transformInfo, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, target,        6,      0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &materialInfo, nullptr};
    vkUpdateDescriptorSets(device_, std::size(writes), writes, 0, nullptr);
}

void ShadowPass::updateDescriptors(
    const std::vector<VkBuffer>& uniformBuffers, const std::vector<VkBuffer>& materialBuffers,
    const std::vector<VkBuffer>& instanceBuffers, const std::vector<VkBuffer>& previousTransformBuffers,
    const std::vector<VkBuffer>& instanceIndexBuffers, const std::vector<VkBuffer>& grassInstanceBuffers,
    const std::vector<VkBuffer>& grassClusterBuffers, const std::vector<VkBuffer>& grassDeformationBuffers,
    const std::vector<VkBuffer>& clusterRangeBuffers, const std::vector<VkBuffer>& clusterIndexBuffers,
    const std::vector<VkBuffer>& reflectionProbeBuffers, const std::vector<VkDescriptorImageInfo>& materialTextures,
    const std::array<VkDescriptorImageInfo, 3>& imageBasedLighting, const VkDeviceSize uniformBufferRange) const {
    const std::size_t frameCount = descriptorSets_.size();
    if (device_ == VK_NULL_HANDLE || descriptorPool_ == VK_NULL_HANDLE || materialBuffers.size() != frameCount ||
        uniformBuffers.size() != frameCount || instanceBuffers.size() != frameCount ||
        previousTransformBuffers.size() != frameCount || instanceIndexBuffers.size() != frameCount ||
        grassInstanceBuffers.size() != frameCount || grassClusterBuffers.size() != frameCount ||
        grassDeformationBuffers.size() != frameCount || clusterRangeBuffers.size() != frameCount ||
        clusterIndexBuffers.size() != frameCount || reflectionProbeBuffers.size() != frameCount ||
        materialTextures.size() != MaxMaterialTextures || grassDescriptorSets_.size() != frameCount ||
        grassVelocityDescriptorSets_.size() != frameCount || grassShadowDescriptorSets_.size() != frameCount ||
        shadowDescriptorSets_.size() != frameCount || shadowTwoSidedDescriptorSets_.size() != frameCount ||
        pageTableBuffers_.size() != frameCount) {
        throw std::invalid_argument("Invalid shadow descriptor update resources");
    }

    for (std::uint32_t frame = 0; frame < frameCount; ++frame) {
        // This bulk update overwrites the grass binding subsequently managed
        // by the record-time setters below.
        grassVisibleDescriptorCacheValid_[frame] = false;
        grassVelocityVisibleDescriptorCacheValid_[frame] = false;
        grassShadowVisibleDescriptorCacheValid_[frame] = false;
        const VkDescriptorBufferInfo uniform{uniformBuffers[frame], 0, uniformBufferRange};
        const VkDescriptorBufferInfo material{materialBuffers[frame], 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo pageTable{pageTableBuffers_[frame]->handle(), 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo instance{instanceBuffers[frame], 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo previousTransform{previousTransformBuffers[frame], 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo instanceIndex{instanceIndexBuffers[frame], 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo grassInstance{grassInstanceBuffers[frame], 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo grassCluster{grassClusterBuffers[frame], 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo grassDeformation{grassDeformationBuffers[frame], 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo clusterRanges{clusterRangeBuffers[frame], 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo clusterIndices{clusterIndexBuffers[frame], 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo reflectionProbes{reflectionProbeBuffers[frame], 0, VK_WHOLE_SIZE};
        std::vector<VkDescriptorImageInfo> reflectionTextures(ReflectionProbeManager::TextureDescriptorCount,
                                                              imageBasedLighting[1]);
        VkWriteDescriptorSet writes[14]{};
        writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                     nullptr,
                     descriptorSets_[frame],
                     1,
                     0,
                     1,
                     VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                     nullptr,
                     &uniform,
                     nullptr};
        writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                     nullptr,
                     descriptorSets_[frame],
                     2,
                     0,
                     1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     nullptr,
                     &material,
                     nullptr};
        writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                     nullptr,
                     descriptorSets_[frame],
                     4,
                     0,
                     1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     nullptr,
                     &pageTable,
                     nullptr};
        writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                     nullptr,
                     descriptorSets_[frame],
                     5,
                     0,
                     1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     nullptr,
                     &instance,
                     nullptr};
        writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSets_[frame], 6,      0, 1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &instanceIndex,         nullptr};
        writes[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                     nullptr,
                     descriptorSets_[frame],
                     GrassClusterBinding,
                     0,
                     1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     nullptr,
                     &clusterRanges,
                     nullptr};
        writes[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                     nullptr,
                     descriptorSets_[frame],
                     GrassDeformationBinding,
                     0,
                     1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     nullptr,
                     &clusterIndices,
                     nullptr};
        writes[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                     nullptr,
                     descriptorSets_[frame],
                     13,
                     0,
                     MaxMaterialTextures,
                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                     materialTextures.data(),
                     nullptr,
                     nullptr};
        writes[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSets_[frame], 8,      0, 1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &previousTransform,     nullptr};
        for (std::uint32_t index = 0; index < 3; ++index) {
            writes[9 + index] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                 nullptr,
                                 descriptorSets_[frame],
                                 10 + index,
                                 0,
                                 1,
                                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                 &imageBasedLighting[index],
                                 nullptr,
                                 nullptr};
        }
        writes[12] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSets_[frame], 14,     0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &reflectionProbes,      nullptr};
        writes[13] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                      nullptr,
                      descriptorSets_[frame],
                      15,
                      0,
                      ReflectionProbeManager::TextureDescriptorCount,
                      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                      reflectionTextures.data(),
                      nullptr,
                      nullptr};
        vkUpdateDescriptorSets(device_, std::size(writes), writes, 0, nullptr);

        for (VkDescriptorSet set :
             {grassDescriptorSets_[frame], grassVelocityDescriptorSets_[frame], grassShadowDescriptorSets_[frame]}) {
            for (VkWriteDescriptorSet& write : writes)
                write.dstSet = set;
            writes[3].pBufferInfo = &grassInstance;
            writes[5].pBufferInfo = &grassCluster;
            writes[6].pBufferInfo = &grassDeformation;
            vkUpdateDescriptorSets(device_, std::size(writes), writes, 0, nullptr);
        }
        // Keep the isolated shadow sets current without mutating the forward
        // descriptor set. Their bindings 5/6 are overwritten at record time.
        writes[3].pBufferInfo = &instance;
        writes[4].pBufferInfo = &instanceIndex;
        writes[5].pBufferInfo = &instance;
        writes[6].pBufferInfo = &instanceIndex;
        for (VkDescriptorSet set : {shadowDescriptorSets_[frame], shadowTwoSidedDescriptorSets_[frame]}) {
            for (VkWriteDescriptorSet& write : writes)
                write.dstSet = set;
            vkUpdateDescriptorSets(device_, std::size(writes), writes, 0, nullptr);
        }
    }
}

void ShadowPass::updateImageBasedLightingDescriptors(
    const std::array<VkDescriptorImageInfo, 3>& imageBasedLighting) const {
    if (device_ == VK_NULL_HANDLE || descriptorPool_ == VK_NULL_HANDLE) {
        throw std::logic_error("Cannot update IBL descriptors before creating the shadow pass");
    }
    for (std::uint32_t frame = 0; frame < descriptorSets_.size(); ++frame) {
        std::vector<VkDescriptorImageInfo> reflectionTextures(ReflectionProbeManager::TextureDescriptorCount,
                                                              imageBasedLighting[1]);
        VkWriteDescriptorSet writes[4]{};
        for (std::uint32_t index = 0; index < 3; ++index) {
            writes[index] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                             nullptr,
                             descriptorSets_[frame],
                             10 + index,
                             0,
                             1,
                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                             &imageBasedLighting[index],
                             nullptr,
                             nullptr};
        }
        writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                     nullptr,
                     descriptorSets_[frame],
                     15,
                     0,
                     ReflectionProbeManager::TextureDescriptorCount,
                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                     reflectionTextures.data(),
                     nullptr,
                     nullptr};
        for (const VkDescriptorSet set : {descriptorSets_[frame], grassDescriptorSets_[frame],
                                          grassVelocityDescriptorSets_[frame], grassShadowDescriptorSets_[frame]}) {
            for (VkWriteDescriptorSet& write : writes)
                write.dstSet = set;
            vkUpdateDescriptorSets(device_, std::size(writes), writes, 0, nullptr);
        }
    }
}

void ShadowPass::setReflectionProbeTexture(const std::uint32_t frameIndex, const std::uint32_t textureIndex,
                                           const VkDescriptorImageInfo& texture) const {
    if (device_ == VK_NULL_HANDLE || frameIndex >= descriptorSets_.size() ||
        textureIndex >= ReflectionProbeManager::TextureDescriptorCount) {
        throw std::out_of_range("Reflection-probe descriptor index is invalid");
    }
    for (const VkDescriptorSet set :
         {descriptorSets_[frameIndex], grassDescriptorSets_[frameIndex], grassVelocityDescriptorSets_[frameIndex],
          grassShadowDescriptorSets_[frameIndex]}) {
        const VkWriteDescriptorSet write{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,    nullptr,  set,     15,     textureIndex, 1,
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &texture, nullptr, nullptr};
        vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
    }
}

void ShadowPass::destroy() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (grassPipeline_ != VK_NULL_HANDLE)
            vkDestroyPipeline(device_, grassPipeline_, nullptr);
        if (twoSidedPipeline_ != VK_NULL_HANDLE)
            vkDestroyPipeline(device_, twoSidedPipeline_, nullptr);
        if (opaquePipeline_ != VK_NULL_HANDLE)
            vkDestroyPipeline(device_, opaquePipeline_, nullptr);
        if (meshletMeshPipeline_ != VK_NULL_HANDLE)
            vkDestroyPipeline(device_, meshletMeshPipeline_, nullptr);
        if (meshletAlphaMeshPipeline_ != VK_NULL_HANDLE)
            vkDestroyPipeline(device_, meshletAlphaMeshPipeline_, nullptr);
        if (meshletMeshPipelineLayout_ != VK_NULL_HANDLE)
            vkDestroyPipelineLayout(device_, meshletMeshPipelineLayout_, nullptr);
        if (pipeline_ != VK_NULL_HANDLE)
            vkDestroyPipeline(device_, pipeline_, nullptr);
        if (pipelineLayout_ != VK_NULL_HANDLE)
            vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
        if (descriptorPool_ != VK_NULL_HANDLE)
            vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
        if (descriptorSetLayout_ != VK_NULL_HANDLE)
            vkDestroyDescriptorSetLayout(device_, descriptorSetLayout_, nullptr);
    }
    pipeline_ = VK_NULL_HANDLE;
    opaquePipeline_ = VK_NULL_HANDLE;
    meshletMeshPipeline_ = VK_NULL_HANDLE;
    meshletAlphaMeshPipeline_ = VK_NULL_HANDLE;
    meshletMeshPipelineLayout_ = VK_NULL_HANDLE;
    drawMeshTasksIndirect_ = nullptr;
    twoSidedPipeline_ = VK_NULL_HANDLE;
    grassPipeline_ = VK_NULL_HANDLE;
    pipelineLayout_ = VK_NULL_HANDLE;
    descriptorPool_ = VK_NULL_HANDLE;
    descriptorSetLayout_ = VK_NULL_HANDLE;
    descriptorSets_.clear();
    grassDescriptorSets_.clear();
    grassVelocityDescriptorSets_.clear();
    grassShadowDescriptorSets_.clear();
    shadowDescriptorSets_.clear();
    shadowTwoSidedDescriptorSets_.clear();
    gtaoDescriptorCache_.clear();
    gtaoDescriptorCacheValid_.clear();
    grassVisibleDescriptorCache_.clear();
    grassVelocityVisibleDescriptorCache_.clear();
    grassShadowVisibleDescriptorCache_.clear();
    grassVisibleDescriptorCacheValid_.clear();
    grassVelocityVisibleDescriptorCacheValid_.clear();
    grassShadowVisibleDescriptorCacheValid_.clear();
    pageTableBuffers_.clear();
    uploadedPageTables_.clear();
    uploadedPageTablesValid_.clear();
    shadowMap_ = nullptr;
    atlasInitialized_ = false;
    atlasContentValid_ = false;
    invalidateCache();
    device_ = VK_NULL_HANDLE;
}

VkDescriptorSet ShadowPass::descriptorSet(const std::uint32_t frameIndex) const {
    return descriptorSets_.at(frameIndex);
}

VkDescriptorSet ShadowPass::grassDescriptorSet(const std::uint32_t frameIndex) const {
    return grassDescriptorSets_.at(frameIndex);
}

VkDescriptorSet ShadowPass::grassVelocityDescriptorSet(const std::uint32_t frameIndex) const {
    return grassVelocityDescriptorSets_.at(frameIndex);
}

VkDescriptorSet ShadowPass::grassShadowDescriptorSet(const std::uint32_t frameIndex) const {
    return grassShadowDescriptorSets_.at(frameIndex);
}

VkDescriptorSet ShadowPass::shadowDescriptorSet(const std::uint32_t frameIndex) const {
    return shadowDescriptorSets_.at(frameIndex);
}

VkDescriptorSet ShadowPass::shadowTwoSidedDescriptorSet(const std::uint32_t frameIndex) const {
    return shadowTwoSidedDescriptorSets_.at(frameIndex);
}

void ShadowPass::setGrassVisibleInstances(const std::uint32_t frameIndex, const VkBuffer visibleInstances) const {
    if (grassVisibleDescriptorCacheValid_.at(frameIndex) &&
        grassVisibleDescriptorCache_.at(frameIndex) == visibleInstances)
        return;
    const VkDescriptorBufferInfo info{visibleInstances, 0, VK_WHOLE_SIZE};
    const VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                     nullptr,
                                     grassDescriptorSets_.at(frameIndex),
                                     6,
                                     0,
                                     1,
                                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                     nullptr,
                                     &info,
                                     nullptr};
    vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
    grassVisibleDescriptorCache_[frameIndex] = visibleInstances;
    grassVisibleDescriptorCacheValid_[frameIndex] = true;
}

void ShadowPass::setGrassVelocityVisibleInstances(const std::uint32_t frameIndex,
                                                  const VkBuffer visibleInstances) const {
    if (grassVelocityVisibleDescriptorCacheValid_.at(frameIndex) &&
        grassVelocityVisibleDescriptorCache_.at(frameIndex) == visibleInstances)
        return;
    const VkDescriptorBufferInfo info{visibleInstances, 0, VK_WHOLE_SIZE};
    const VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                     nullptr,
                                     grassVelocityDescriptorSets_.at(frameIndex),
                                     6,
                                     0,
                                     1,
                                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                     nullptr,
                                     &info,
                                     nullptr};
    vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
    grassVelocityVisibleDescriptorCache_[frameIndex] = visibleInstances;
    grassVelocityVisibleDescriptorCacheValid_[frameIndex] = true;
}

void ShadowPass::setGrassShadowVisibleInstances(const std::uint32_t frameIndex, const VkBuffer visibleInstances) const {
    if (grassShadowVisibleDescriptorCacheValid_.at(frameIndex) &&
        grassShadowVisibleDescriptorCache_.at(frameIndex) == visibleInstances)
        return;
    const VkDescriptorBufferInfo info{visibleInstances, 0, VK_WHOLE_SIZE};
    const VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                     nullptr,
                                     grassShadowDescriptorSets_.at(frameIndex),
                                     6,
                                     0,
                                     1,
                                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                     nullptr,
                                     &info,
                                     nullptr};
    vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
    grassShadowVisibleDescriptorCache_[frameIndex] = visibleInstances;
    grassShadowVisibleDescriptorCacheValid_[frameIndex] = true;
}

std::uint32_t ShadowPass::virtualPageIndex(const std::uint32_t level, const std::uint32_t x,
                                           const std::uint32_t y) noexcept {
    constexpr std::uint32_t pagesPerLevel = ShadowMap::VirtualPagesPerAxis * ShadowMap::VirtualPagesPerAxis;
    return level * pagesPerLevel + y * ShadowMap::VirtualPagesPerAxis + x;
}

void ShadowPass::invalidateCache() noexcept {
    pageTable_.fill(ShadowMap::InvalidPage);
    physicalPages_.fill({});
    cachedClipMatricesValid_.fill(false);
    pagesToRender_.clear();
    deferredRequests_.clear();
    pendingPageCommits_.clear();
    atlasContentValid_ = false;
    pageUpdatesPending_ = false;
}

// gpu_culling.slang hard-codes the small-caster threshold in clip units.
static_assert(ShadowMap::VirtualResolution == 8192, "Update SMALL_CASTER_CLIP_EXTENT in gpu_culling.slang");
static_assert(ShadowPass::SmallCasterTexels == 2.0F, "Update SMALL_CASTER_CLIP_EXTENT in gpu_culling.slang");

void ShadowPass::preparePages(const std::array<Mat4, ShadowMap::ClipLevelCount>& clipMatrices,
                              const Mat4& cameraViewProjection, const std::span<const Culling::GPUObjectData> objects,
                              const std::span<const Culling::GPUObjectData> dirtyObjects,
                              const std::span<const std::uint32_t> receiverPageRequests, const bool feedbackValid,
                              const std::uint32_t frameIndex, const std::uint32_t pageUpdateBudget) {
    constexpr std::int32_t pageCount = static_cast<std::int32_t>(ShadowMap::VirtualPagesPerAxis);
    // preparePages may be called again after a frame was skipped. Pending
    // ownership changes have never reached the atlas; discard them safely.
    if (!pendingPageCommits_.empty())
        invalidateCache();
    ++cacheClock_;
    cacheStatistics_ = {};
    pagesToRender_.clear();
    pendingPageCommits_.clear();
    preparedFrameIndex_ = frameIndex;
    const std::uint32_t maxPageUpdates = std::min(pageUpdateBudget, ShadowMap::MaxPageUpdatesPerFrame);
    pageUpdatesPending_ = false;

    // A queued virtual coordinate is meaningful only for the clipmap layout
    // that produced it. Discard it if that layout changes; the current frame's
    // feedback (or bootstrap visibility pass) will repopulate it in the new
    // coordinate system.
    bool clipmapLayoutChanged = false;

    // Dynamic transforms used to invalidate the whole virtual atlas. In play
    // mode even a single rigid body therefore redrew every cached terrain and
    // grass page on every physics tick. Mark only pages touched by the old or
    // new batch bounds. Their previous contents remain sampleable until the
    // bounded refresh below has rendered the replacement.
    constexpr glm::vec3 unitCorners[8] = {
        {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}, {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1},
    };
    const auto invalidateDirtyPages = [&](const auto& matrices, const bool requireCachedMatrix) {
        for (const Culling::GPUObjectData& object : dirtyObjects) {
            const glm::vec3 minimum{object.localAabbMin.x, object.localAabbMin.y, object.localAabbMin.z};
            const glm::vec3 maximum{object.localAabbMax.x, object.localAabbMax.y, object.localAabbMax.z};
            const glm::mat4 model = gpuMatrix(object.model);
            const glm::vec3 extent = maximum - minimum;
            const bool animated = object.localAabbMin.w == AnimatedDirtyBoundsFlag;
            const bool smallCasterCullable = object.localAabbMax.w == SmallCasterCullableFlag;
            for (std::uint32_t level = 0; level < ShadowMap::ClipLevelCount; ++level) {
                if (requireCachedMatrix && !cachedClipMatricesValid_[level])
                    continue;
                if (animated && level > 0) {
                    // Stagger levels so their refreshes land on different frames.
                    const std::uint64_t period = std::uint64_t{1} << std::min(level, 3u);
                    if (((cacheClock_ + level) & (period - 1)) != 0)
                        continue;
                }
                // The projection is linear in homogeneous coordinates, so the
                // eight corners are the projected minimum corner plus sums of
                // the three projected box edges. This replaces a mat4*mat4 per
                // corner with one per level and four mat4*vec4 products.
                const glm::mat4 levelModel = matrices[level].native() * model;
                const glm::vec4 origin = levelModel * glm::vec4{minimum, 1.0F};
                const glm::vec4 edgeX = levelModel[0] * extent.x;
                const glm::vec4 edgeY = levelModel[1] * extent.y;
                const glm::vec4 edgeZ = levelModel[2] * extent.z;
                glm::vec2 minimumUv{std::numeric_limits<float>::max()};
                glm::vec2 maximumUv{-std::numeric_limits<float>::max()};
                for (const glm::vec3& corner : unitCorners) {
                    const glm::vec4 clip = origin + edgeX * corner.x + edgeY * corner.y + edgeZ * corner.z;
                    const glm::vec2 uv = glm::vec2{clip} / clip.w * 0.5F + 0.5F;
                    minimumUv = glm::min(minimumUv, uv);
                    maximumUv = glm::max(maximumUv, uv);
                }
                if (maximumUv.x <= 0.0F || maximumUv.y <= 0.0F || minimumUv.x >= 1.0F || minimumUv.y >= 1.0F)
                    continue;
                // The GPU skips such a caster on this level (same test on
                // its unpadded box, which this world box encloses; the 0.9
                // keeps rounding on the conservative side).
                if (smallCasterCullable &&
                    std::max(maximumUv.x - minimumUv.x, maximumUv.y - minimumUv.y) *
                            static_cast<float>(ShadowMap::VirtualResolution) <
                        SmallCasterTexels * 0.9F)
                    continue;
                // Only the pages the caster's footprint touches hold its
                // depth (pages are rasterized without a border and casters
                // are not offset in light space). One texel of margin covers
                // rounding; a whole page on each side used to make every
                // moving caster redraw 9+ pages per clip level.
                constexpr float margin = 1.0F / static_cast<float>(ShadowMap::VirtualResolution);
                std::int32_t minimumX{}, maximumX{}, minimumY{}, maximumY{};
                vsmDirtyPageSpan(minimumUv.x, maximumUv.x, pageCount, margin, minimumX, maximumX);
                vsmDirtyPageSpan(minimumUv.y, maximumUv.y, pageCount, margin, minimumY, maximumY);
                for (std::int32_t y = minimumY; y <= maximumY; ++y) {
                    for (std::int32_t x = minimumX; x <= maximumX; ++x) {
                        const std::uint32_t key =
                            virtualPageIndex(level, static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y));
                        const std::uint32_t physical = pageTable_[key];
                        if (physical == ShadowMap::InvalidPage)
                            continue;
                        if (!physicalPages_[physical].dirty)
                            ++cacheStatistics_.dirtyMarkedPages;
                        physicalPages_[physical].dirty = true;
                    }
                }
            }
        }
    };
    // Cached pages are still addressed in the previous clipmap coordinates.
    // Clear there first; after scrolling, clear the new coordinates as well.
    invalidateDirtyPages(cachedClipMatrices_, true);

    for (std::uint32_t level = 0; level < ShadowMap::ClipLevelCount; ++level) {
        if (cachedClipMatricesValid_[level] && sameMatrix(cachedClipMatrices_[level], clipMatrices[level]))
            continue;
        clipmapLayoutChanged = true;
        std::int32_t shiftX{};
        std::int32_t shiftY{};
        if (cachedClipMatricesValid_[level] &&
            clipPageShift(cachedClipMatrices_[level], clipMatrices[level], shiftX, shiftY)) {
            std::array<std::uint32_t, ShadowMap::VirtualPagesPerAxis * ShadowMap::VirtualPagesPerAxis> remapped{};
            remapped.fill(ShadowMap::InvalidPage);
            for (std::int32_t y = 0; y < pageCount; ++y) {
                for (std::int32_t x = 0; x < pageCount; ++x) {
                    const std::uint32_t oldIndex =
                        virtualPageIndex(level, static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y));
                    const std::uint32_t physical = pageTable_[oldIndex];
                    if (physical == ShadowMap::InvalidPage)
                        continue;
                    const std::int32_t newX = x + shiftX;
                    const std::int32_t newY = y + shiftY;
                    if (newX < 0 || newY < 0 || newX >= pageCount || newY >= pageCount) {
                        physicalPages_[physical] = {};
                        continue;
                    }
                    remapped[static_cast<std::size_t>(newY * pageCount + newX)] = physical;
                    physicalPages_[physical].virtualX = static_cast<std::uint16_t>(newX);
                    physicalPages_[physical].virtualY = static_cast<std::uint16_t>(newY);
                }
            }
            for (std::uint32_t y = 0; y < ShadowMap::VirtualPagesPerAxis; ++y)
                for (std::uint32_t x = 0; x < ShadowMap::VirtualPagesPerAxis; ++x)
                    pageTable_[virtualPageIndex(level, x, y)] = remapped[y * ShadowMap::VirtualPagesPerAxis + x];
            cachedClipMatrices_[level] = clipMatrices[level];
            ++cacheStatistics_.levelsScrolled;
            continue;
        }
        if (cachedClipMatricesValid_[level])
            ++cacheStatistics_.levelsInvalidated;
        for (std::uint32_t y = 0; y < ShadowMap::VirtualPagesPerAxis; ++y) {
            for (std::uint32_t x = 0; x < ShadowMap::VirtualPagesPerAxis; ++x) {
                const std::uint32_t index = virtualPageIndex(level, x, y);
                const std::uint32_t physical = pageTable_[index];
                if (physical != ShadowMap::InvalidPage)
                    physicalPages_[physical] = {};
                pageTable_[index] = ShadowMap::InvalidPage;
            }
        }
        cachedClipMatrices_[level] = clipMatrices[level];
        cachedClipMatricesValid_[level] = true;
    }
    invalidateDirtyPages(clipMatrices, false);

    if (clipmapLayoutChanged)
        deferredRequests_.clear();

    struct VisibleObject {
        std::array<glm::vec4, 8> worldCorners{};
        float nearestDepth{};
    };
    std::vector<VisibleObject> visibleObjects;
    if (!feedbackValid)
        visibleObjects.reserve(objects.size());
    const glm::mat4 cameraMatrix = cameraViewProjection.native();
    // This is only a bootstrap fallback until the first completed depth
    // request bitset is available for a frame slot. Steady-state VSM page
    // selection never scans GPU objects on the CPU.
    if (!feedbackValid)
        for (const Culling::GPUObjectData& object : objects) {
            const glm::vec3 minimum{object.localAabbMin.x, object.localAabbMin.y, object.localAabbMin.z};
            const glm::vec3 maximum{object.localAabbMax.x, object.localAabbMax.y, object.localAabbMax.z};
            const glm::mat4 model = gpuMatrix(object.model);
            VisibleObject candidate{};
            bool outsideLeft = true, outsideRight = true, outsideBottom = true;
            bool outsideTop = true, outsideNear = true, outsideFar = true;
            candidate.nearestDepth = std::numeric_limits<float>::max();
            for (std::uint32_t corner = 0; corner < 8; ++corner) {
                const glm::vec3 local = glm::mix(minimum, maximum, unitCorners[corner]);
                candidate.worldCorners[corner] = model * glm::vec4{local, 1.0F};
                const glm::vec4 clip = cameraMatrix * candidate.worldCorners[corner];
                outsideLeft &= clip.x < -clip.w;
                outsideRight &= clip.x > clip.w;
                outsideBottom &= clip.y < -clip.w;
                outsideTop &= clip.y > clip.w;
                outsideNear &= clip.z < 0.0F;
                outsideFar &= clip.z > clip.w;
                if (clip.w > 1.0e-5F)
                    candidate.nearestDepth = std::min(candidate.nearestDepth, clip.z / clip.w);
            }
            if (!(outsideLeft || outsideRight || outsideBottom || outsideTop || outsideNear || outsideFar))
                visibleObjects.push_back(candidate);
        }
    if (!feedbackValid)
        std::ranges::sort(visibleObjects, {}, &VisibleObject::nearestDepth);

    std::array<bool, ShadowMap::VirtualPageCount> requested{};
    std::array<bool, ShadowMap::VirtualPageCount> deferred{};
    for (const std::uint32_t key : deferredRequests_)
        if (key < deferred.size())
            deferred[key] = true;
    // Completed receiver feedback replaces the old view's pending work.
    // Keep age/fairness only for misses that are still requested.
    if (feedbackValid) {
        std::array<bool, ShadowMap::VirtualPageCount> currentRequests{};
        for (const std::uint32_t key : receiverPageRequests)
            if (key < currentRequests.size())
                currentRequests[key] = true;
        std::erase_if(deferredRequests_,
                      [&](const std::uint32_t key) { return key >= currentRequests.size() || !currentRequests[key]; });
        for (std::size_t key = 0; key < deferred.size(); ++key)
            deferred[key] = deferred[key] && currentRequests[key];
    }
    std::vector<std::uint32_t> requests;
    requests.reserve(ShadowMap::PhysicalPageCount);
    std::vector<std::uint32_t> overflowRequests;
    std::array<bool, ShadowMap::VirtualPageCount> overflowQueued{};
    const auto queueOverflow = [&](const std::uint32_t key) {
        if (overflowQueued[key])
            return;
        overflowQueued[key] = true;
        overflowRequests.push_back(key);
    };
    // Reserve atlas capacity for progressively coarser clip levels.  A page
    // missed at a detailed level can then fall through to a resident coarse
    // level instead of producing a fully lit, page-shaped hole.
    constexpr std::array<std::uint32_t, ShadowMap::ClipLevelCount> levelBudgets{
        256, 192, 144, 112, 112, 108, ShadowMap::FallbackPageCount};
    static_assert(256 + 192 + 144 + 112 + 112 + 108 + ShadowMap::FallbackPageCount == ShadowMap::PhysicalPageCount);
    std::array<std::uint32_t, ShadowMap::ClipLevelCount> levelCounts{};
    const auto requestRectangle = [&](const std::uint32_t level, const std::int32_t minimumX,
                                      const std::int32_t minimumY, const std::int32_t maximumX,
                                      const std::int32_t maximumY) {
        for (std::int32_t y = minimumY; y <= maximumY; ++y) {
            for (std::int32_t x = minimumX; x <= maximumX; ++x) {
                const std::uint32_t key =
                    virtualPageIndex(level, static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y));
                if (requested[key])
                    continue;
                if (levelCounts[level] >= levelBudgets[level] || requests.size() >= ShadowMap::PhysicalPageCount) {
                    queueOverflow(key);
                    continue;
                }
                requested[key] = true;
                requests.push_back(key);
                ++levelCounts[level];
            }
        }
    };
    // Keep complete coarse coverage independently of delayed GPU feedback,
    // camera direction, and fine-level oversubscription. These pages never
    // compete with fine-page requests for their reserved capacity.
    requestRectangle(ShadowMap::ClipLevelCount - 1, ShadowMap::FallbackFirstPage, ShadowMap::FallbackFirstPage,
                     ShadowMap::FallbackFirstPage + ShadowMap::FallbackPagesPerAxis - 1,
                     ShadowMap::FallbackFirstPage + ShadowMap::FallbackPagesPerAxis - 1);
    if (feedbackValid) {
        // The compute pass emits only set bits, so this is O(requested pages)
        // rather than O(all virtual pages). Atomic compaction makes its
        // output order unspecified; deduplicate before scheduling.
        constexpr std::uint32_t pagesPerLevelForRequests =
            ShadowMap::VirtualPagesPerAxis * ShadowMap::VirtualPagesPerAxis;
        std::vector<std::uint32_t> orderedRequests;
        orderedRequests.reserve(deferredRequests_.size() + receiverPageRequests.size());
        orderedRequests.insert(orderedRequests.end(), deferredRequests_.begin(), deferredRequests_.end());
        orderedRequests.insert(orderedRequests.end(), receiverPageRequests.begin(), receiverPageRequests.end());
        std::ranges::sort(orderedRequests);
        orderedRequests.erase(std::unique(orderedRequests.begin(), orderedRequests.end()), orderedRequests.end());
        std::ranges::sort(orderedRequests, [&](const std::uint32_t left, const std::uint32_t right) {
            return vsmRequestBefore(left, right, left < pageTable_.size() && pageTable_[left] != ShadowMap::InvalidPage,
                                    right < pageTable_.size() && pageTable_[right] != ShadowMap::InvalidPage,
                                    left < deferred.size() && deferred[left],
                                    right < deferred.size() && deferred[right], pagesPerLevelForRequests);
        });
        for (const std::uint32_t key : orderedRequests) {
            if (key >= ShadowMap::VirtualPageCount)
                continue;
            if (requested[key])
                continue;
            const std::uint32_t level = key / pagesPerLevelForRequests;
            // Protect only the admitted working set (at most the pool size).
            // Protecting every dilated GPU request can pin the entire
            // atlas and prevent a missing fallback from ever getting a tile.
            if (levelCounts[level] >= levelBudgets[level] || requests.size() >= ShadowMap::PhysicalPageCount) {
                deferred[key] = pageTable_[key] == ShadowMap::InvalidPage;
                queueOverflow(key);
                continue;
            }
            requested[key] = true;
            requests.push_back(key);
            ++levelCounts[level];
        }
    } else
        for (const VisibleObject& object : visibleObjects) {
            for (std::uint32_t level = 0; level < ShadowMap::ClipLevelCount; ++level) {
                glm::vec2 minimumUv{std::numeric_limits<float>::max()};
                glm::vec2 maximumUv{-std::numeric_limits<float>::max()};
                for (const glm::vec4& world : object.worldCorners) {
                    const glm::vec4 clip = clipMatrices[level].native() * world;
                    const glm::vec2 uv = glm::vec2{clip} / clip.w * 0.5F + 0.5F;
                    minimumUv = glm::min(minimumUv, uv);
                    maximumUv = glm::max(maximumUv, uv);
                }
                if (maximumUv.x <= 0.0F || maximumUv.y <= 0.0F || minimumUv.x >= 1.0F || minimumUv.y >= 1.0F)
                    continue;
                const std::int32_t minimumX = std::clamp(
                    static_cast<std::int32_t>(std::floor(std::clamp(minimumUv.x, 0.0F, 1.0F) * pageCount)) - 1, 0,
                    pageCount - 1);
                const std::int32_t minimumY = std::clamp(
                    static_cast<std::int32_t>(std::floor(std::clamp(minimumUv.y, 0.0F, 1.0F) * pageCount)) - 1, 0,
                    pageCount - 1);
                const std::int32_t maximumX = std::clamp(
                    static_cast<std::int32_t>(std::floor(std::clamp(maximumUv.x, 0.0F, 1.0F) * pageCount)) + 1, 0,
                    pageCount - 1);
                const std::int32_t maximumY = std::clamp(
                    static_cast<std::int32_t>(std::floor(std::clamp(maximumUv.y, 0.0F, 1.0F) * pageCount)) + 1, 0,
                    pageCount - 1);
                // Request the actual projected footprint even when a large
                // receiver (terrain, walls) spans many pages.  Per-level budgets
                // bound the work while avoiding arbitrary camera-centred holes.
                requestRectangle(level, minimumX, minimumY, maximumX, maximumY);
            }
        }

    // Quotas reserve coverage, but must not strand capacity when another
    // level has no demand. Borrow the unused slots after all reservations
    // are satisfied, retaining the same stable admission order as feedback.
    std::ranges::sort(overflowRequests);
    overflowRequests.erase(std::unique(overflowRequests.begin(), overflowRequests.end()), overflowRequests.end());
    std::ranges::sort(overflowRequests, [&](const auto left, const auto right) {
        return vsmRequestBefore(left, right, pageTable_[left] != ShadowMap::InvalidPage,
                                pageTable_[right] != ShadowMap::InvalidPage, deferred[left], deferred[right],
                                ShadowMap::VirtualPagesPerAxis * ShadowMap::VirtualPagesPerAxis);
    });
    for (const std::uint32_t key : overflowRequests) {
        if (requests.size() >= ShadowMap::PhysicalPageCount)
            break;
        if (requested[key])
            continue;
        requested[key] = true;
        requests.push_back(key);
    }

    constexpr std::uint32_t pagesPerLevel = ShadowMap::VirtualPagesPerAxis * ShadowMap::VirtualPagesPerAxis;
    // A per-level admission quota does not reserve any of the per-frame
    // render budget. Fill fallback levels first so continuous fine-level
    // misses cannot consume all updates before a fallback is rendered.
    std::stable_sort(requests.begin(), requests.end(), [&](const auto left, const auto right) {
        if (left / pagesPerLevel != right / pagesPerLevel)
            return left / pagesPerLevel > right / pagesPerLevel;
        // Even dirty resident fallback pages remain sampleable. Fill holes
        // before refreshing them so animation cannot stall initial coverage.
        return pageTable_[left] == ShadowMap::InvalidPage && pageTable_[right] != ShadowMap::InvalidPage;
    });
    std::array<bool, ShadowMap::PhysicalPageCount> scheduled{};
    for (const std::uint32_t key : requests) {
        std::uint32_t physical = pageTable_[key];
        // This request made it through the deterministic policy limits. It
        // ceases to be deferred if it is already resident or gets a tile
        // below; requests excluded by a per-level limit remain queued.
        deferred[key] = false;
        if (physical == ShadowMap::InvalidPage) {
            // Do not map a page until it can be rendered. Otherwise the
            // sampling shader could observe stale atlas contents.
            if (pagesToRender_.size() >= maxPageUpdates) {
                deferred[key] = true;
                pageUpdatesPending_ = true;
                continue;
            }
            physical = ShadowMap::InvalidPage;
            for (std::uint32_t slot = 0; slot < physicalPages_.size(); ++slot) {
                if (!physicalPages_[slot].allocated) {
                    physical = slot;
                    break;
                }
            }
            if (physical == ShadowMap::InvalidPage) {
                std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
                for (std::uint32_t slot = 0; slot < physicalPages_.size(); ++slot) {
                    const PhysicalPage& page = physicalPages_[slot];
                    const std::uint32_t owner = virtualPageIndex(page.level, page.virtualX, page.virtualY);
                    if (!scheduled[slot] && !requested[owner] && vsmPageEvictable(page.lastUsed, cacheClock_) &&
                        page.lastUsed < oldest) {
                        oldest = page.lastUsed;
                        physical = slot;
                    }
                }
            }
            if (physical == ShadowMap::InvalidPage) {
                deferred[key] = true;
                continue;
            }
            std::uint32_t evictedVirtualPage = ShadowMap::InvalidPage;
            if (physicalPages_[physical].allocated) {
                const PhysicalPage& evicted = physicalPages_[physical];
                evictedVirtualPage = virtualPageIndex(evicted.level, evicted.virtualX, evicted.virtualY);
            }
            const std::uint32_t level = key / pagesPerLevel;
            const std::uint32_t local = key % pagesPerLevel;
            physicalPages_[physical] = PhysicalPage{static_cast<std::uint16_t>(local % ShadowMap::VirtualPagesPerAxis),
                                                    static_cast<std::uint16_t>(local / ShadowMap::VirtualPagesPerAxis),
                                                    static_cast<std::uint8_t>(level),
                                                    true,
                                                    true,
                                                    cacheClock_};
            // Do not publish pageTable_[key] yet. The physical tile still
            // contains its previous depth until record() has cleared and
            // rasterized it. The explicit commit below runs after that pass.
            pendingPageCommits_.push_back({key, physical, evictedVirtualPage});
            pagesToRender_.push_back(physical);
            ++cacheStatistics_.newPages;
            scheduled[physical] = true;
        } else {
            physicalPages_[physical].lastUsed = cacheClock_;
        }
    }

    // Fill missing coverage before spending the remaining budget on
    // refreshes. Oldest rendered tiles go first, so continuous animation
    // cannot starve the same tiles or finer levels every frame.
    std::vector<std::uint32_t> dirtyPages;
    dirtyPages.reserve(ShadowMap::PhysicalPageCount);
    for (std::uint32_t physical = 0; physical < physicalPages_.size(); ++physical)
        if (physicalPages_[physical].allocated && physicalPages_[physical].dirty && !scheduled[physical])
            dirtyPages.push_back(physical);
    std::ranges::sort(dirtyPages, [&](const auto left, const auto right) {
        const auto& a = physicalPages_[left];
        const auto& b = physicalPages_[right];
        return vsmRefreshBefore(left, right, a.lastRendered, b.lastRendered, a.level, b.level);
    });
    for (const auto physical : dirtyPages) {
        if (pagesToRender_.size() >= maxPageUpdates)
            break;
        const PhysicalPage& page = physicalPages_[physical];
        if (vsmRefreshThrottled(page.level, FirstThrottledRefreshLevel, cacheClock_, page.lastRendered)) {
            pageUpdatesPending_ = true; // still dirty: refreshed a few frames later
            continue;
        }
        pagesToRender_.push_back(physical);
        scheduled[physical] = true;
        ++cacheStatistics_.refreshedPages;
    }

    deferredRequests_.clear();
    deferredRequests_.reserve(ShadowMap::PhysicalPageCount);
    for (std::uint32_t key = 0; key < ShadowMap::VirtualPageCount; ++key)
        if (deferred[key])
            deferredRequests_.push_back(key);
    cacheStatistics_.deferredRequests = static_cast<std::uint32_t>(deferredRequests_.size());
    for (const PhysicalPage& page : physicalPages_)
        cacheStatistics_.residentPages += page.allocated ? 1U : 0U;
    for (std::uint32_t physical = 0; physical < physicalPages_.size(); ++physical)
        if (physicalPages_[physical].allocated && physicalPages_[physical].dirty && !scheduled[physical])
            pageUpdatesPending_ = true;

    // Scroll/invalidation changes only remap already-rendered tiles and are
    // safe to publish now. Newly allocated entries are intentionally absent
    // from pageTable_ until the post-render commit in record().
    // The table is published by record(), on the queue that reads it.
}

void ShadowPass::recordPageTableUpdate(const VkCommandBuffer commandBuffer, const bool afterShaderReads) {
    const std::uint32_t frame = preparedFrameIndex_;
    if (uploadedPageTablesValid_.at(frame) && uploadedPageTables_[frame] == pageTable_)
        return;
    const VkBuffer buffer = pageTableBuffers_.at(frame)->handle();
    if (afterShaderReads) {
        const VkBufferMemoryBarrier2 before{
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = buffer,
            .offset = 0,
            .size = VK_WHOLE_SIZE};
        const VkDependencyInfo dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                          .bufferMemoryBarrierCount = 1,
                                          .pBufferMemoryBarriers = &before};
        vkCmdPipelineBarrier2(commandBuffer, &dependency);
    }
    vkCmdUpdateBuffer(commandBuffer, buffer, 0, sizeof(std::uint32_t) * pageTable_.size(), pageTable_.data());
    const VkBufferMemoryBarrier2 after{.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                                       .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                       .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                       .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                       .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                       .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                       .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                       .buffer = buffer,
                                       .offset = 0,
                                       .size = VK_WHOLE_SIZE};
    const VkDependencyInfo dependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .bufferMemoryBarrierCount = 1, .pBufferMemoryBarriers = &after};
    vkCmdPipelineBarrier2(commandBuffer, &dependency);
    uploadedPageTables_[frame] = pageTable_;
    uploadedPageTablesValid_[frame] = true;
}

void ShadowPass::record(
    const VkCommandBuffer commandBuffer, const std::array<Mat4, ShadowMap::ClipLevelCount>& clipMatrices,
    std::uint32_t updateMask, const VkBuffer vertexBuffer, const VkBuffer instanceBuffer, const VkBuffer indexBuffer,
    const VkDescriptorSet sceneDescriptorSet, const VkDescriptorSet twoSidedSceneDescriptorSet,
    const Culling::GPUCullingPass& cullingPass, const Culling::IndexedIndirectDrawCount& indirectDraw,
    const Culling::GPUCullingPass& twoSidedCullingPass, const Culling::IndexedIndirectDrawCount& twoSidedIndirectDraw,
    const std::uint32_t objectCount, const VkDescriptorSet grassDescriptorSet,
    const Culling::IndexedIndirectDrawCount* const grassIndirectDraw, const std::uint32_t grassCommandsPerPage,
    const MeshletStream* const meshletStream, const MeshletStream* const twoSidedMeshletStream) {
    (void)updateMask;
    const bool hasGrassCasters = grassDescriptorSet != VK_NULL_HANDLE && grassIndirectDraw != nullptr &&
                                 grassIndirectDraw->valid() && grassCommandsPerPage != 0;
    if (objectCount == 0 && !hasGrassCasters) {
        invalidateCache();
        atlasContentValid_ = false;
    }
    // Publish scroll/removal changes before any shader reads the table.
    recordPageTableUpdate(commandBuffer, false);
    // The atlas already stays in shader-read layout after a completed pass.
    // Avoid opening a 4096x4096 LOAD render pass when every requested page is
    // cached; this is the steady state for both editor and play mode.
    if (atlasInitialized_ && pagesToRender_.empty())
        return;
    const auto meshletsUsable = [&](const MeshletStream* const stream) {
        return objectCount != 0 && stream != nullptr && stream->refinePipeline != VK_NULL_HANDLE &&
               stream->refineSet != VK_NULL_HANDLE && stream->meshletIndexBuffer != VK_NULL_HANDLE &&
               stream->meshletCount != 0;
    };
    // Rasterize the listed meshlets with mesh tasks instead of indexed draws.
    const auto meshTasksUsable = [&](const MeshletStream* const stream, const VkPipeline pipeline) {
        return meshletsUsable(stream) && pipeline != VK_NULL_HANDLE && drawMeshTasksIndirect_ != nullptr &&
               stream->meshRefinePipeline != VK_NULL_HANDLE && stream->meshCommandPipeline != VK_NULL_HANDLE &&
               stream->meshTaskCommands != VK_NULL_HANDLE && stream->meshDrawSet != VK_NULL_HANDLE;
    };
    const bool useMeshlets = meshletsUsable(meshletStream);
    const bool useMeshShaders = meshTasksUsable(meshletStream, meshletMeshPipeline_);
    // The two-sided (foliage) stream keeps its alpha test in either path.
    const bool useTwoSidedMeshlets = meshletsUsable(twoSidedMeshletStream);
    const bool useTwoSidedMeshShaders = meshTasksUsable(twoSidedMeshletStream, meshletAlphaMeshPipeline_);
    // Streams refined this frame, with whether each draws mesh tasks.
    std::array<std::pair<const MeshletStream*, bool>, 2> refinedStreams{};
    std::size_t refinedStreamCount = 0;
    if (useMeshlets)
        refinedStreams[refinedStreamCount++] = {meshletStream, useMeshShaders};
    if (useTwoSidedMeshlets)
        refinedStreams[refinedStreamCount++] = {twoSidedMeshletStream, useTwoSidedMeshShaders};
    const bool anyMeshShaders = useMeshShaders || useTwoSidedMeshShaders;
    static const ProfileNameId cullZone = Profiler::registerName("Shadow.CasterCull");
    static const ProfileNameId refineZone = Profiler::registerName("Shadow.MeshletRefine");
    static const ProfileNameId rasterZone = Profiler::registerName("Shadow.Raster");
    const auto beginZone = [&](const ProfileNameId name) {
        if (profiler_ != nullptr)
            profiler_->beginZone(commandBuffer, profilerFrame_, name);
    };
    const auto endZone = [&] {
        if (profiler_ != nullptr)
            profiler_->endZone(commandBuffer, profilerFrame_);
    };
    // Compute all page-specific indirect lists before the render pass:
    // dispatches, fills and their barriers are invalid inside a render pass.
    if (objectCount != 0) {
        beginZone(cullZone);
        std::array<bool, ShadowMap::ClipLevelCount> activeLevels{};
        for (const std::uint32_t physical : pagesToRender_)
            activeLevels[physicalPages_[physical].level] = true;

        // The second dispatch dimension selects an active virtual page.  This
        // replaces the former one-dispatch-per-page pattern with a single
        // compute launch for each material-sidedness stream.
        std::vector<Culling::ShadowPageWork> pageWork;
        pageWork.reserve(pagesToRender_.size());
        for (std::size_t pageIndex = 0; pageIndex < pagesToRender_.size(); ++pageIndex) {
            const PhysicalPage& page = physicalPages_[pagesToRender_[pageIndex]];
            glm::mat4 pageTransform{1.0F};
            pageTransform[0][0] = static_cast<float>(ShadowMap::VirtualPagesPerAxis);
            pageTransform[1][1] = static_cast<float>(ShadowMap::VirtualPagesPerAxis);
            pageTransform[3][0] =
                static_cast<float>(ShadowMap::VirtualPagesPerAxis) - 2.0F * static_cast<float>(page.virtualX) - 1.0F;
            pageTransform[3][1] =
                static_cast<float>(ShadowMap::VirtualPagesPerAxis) - 2.0F * static_cast<float>(page.virtualY) - 1.0F;
            pageWork.push_back(
                Culling::ShadowPageWork{.viewProjection = pageTransform * clipMatrices[page.level].native(),
                                        .drawSlot = static_cast<std::uint32_t>(pageIndex),
                                        .clipLevel = page.level,
                                        .physicalPage = pagesToRender_[pageIndex],
                                        .virtualPage = virtualPageIndex(page.level, page.virtualX, page.virtualY)});
        }
        std::stable_sort(pageWork.begin(), pageWork.end(),
                         [](const Culling::ShadowPageWork& left, const Culling::ShadowPageWork& right) {
                             return left.clipLevel < right.clipLevel;
                         });

        // A few pages are rendered per frame, so these dispatches are tiny and
        // the cost is in the dependency chain between them. Both streams and
        // every active level therefore share one barrier per phase instead
        // of a fill/barrier/dispatch round trip per level and per stream.
        const auto computeBarrier = [&](const VkPipelineStageFlags2 srcStage, const VkAccessFlags2 srcAccess,
                                        const VkPipelineStageFlags2 dstStage, const VkAccessFlags2 dstAccess) {
            const VkMemoryBarrier2 barrier{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                                           .srcStageMask = srcStage,
                                           .srcAccessMask = srcAccess,
                                           .dstStageMask = dstStage,
                                           .dstAccessMask = dstAccess};
            const VkDependencyInfo dependency{
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
            vkCmdPipelineBarrier2(commandBuffer, &dependency);
        };
        // The level entries follow the page entries in the page-work buffer.
        std::vector<Culling::ShadowPageWork> levelWork;
        for (std::uint32_t level = 0; level < ShadowMap::ClipLevelCount; ++level)
            if (activeLevels[level])
                levelWork.push_back(
                    Culling::ShadowPageWork{.viewProjection = clipMatrices[level].native(), .clipLevel = level});
        cullingPass.clearCandidateCounts(commandBuffer);
        twoSidedCullingPass.clearCandidateCounts(commandBuffer);
        cullingPass.preparePageCull(commandBuffer, pageWork);
        twoSidedCullingPass.preparePageCull(commandBuffer, pageWork);
        for (std::size_t stream = 0; stream < refinedStreamCount; ++stream) {
            // gpu_culling appends to the per-page object lists below.
            const VkDeviceSize countBytes = sizeof(std::uint32_t) * pageWork.size();
            vkCmdFillBuffer(commandBuffer, refinedStreams[stream].first->objectCounts, 0, countBytes, 0);
            vkCmdFillBuffer(commandBuffer, refinedStreams[stream].first->commandCounts, 0, countBytes, 0);
        }
        computeBarrier(VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                       VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        // Cull the full caster set against every active clip level in one
        // pass per stream. Page culling below consumes only these compact
        // lists instead of scanning every caster.
        cullingPass.recordCandidateLevels(commandBuffer, objectCount, levelWork,
                                          static_cast<std::uint32_t>(pageWork.size()));
        twoSidedCullingPass.recordCandidateLevels(commandBuffer, objectCount, levelWork,
                                                  static_cast<std::uint32_t>(pageWork.size()));
        computeBarrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        cullingPass.recordPageDispatchArgs(commandBuffer, pageWork);
        twoSidedCullingPass.recordPageDispatchArgs(commandBuffer, pageWork);
        computeBarrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        cullingPass.recordPageCull(commandBuffer, objectCount, pageWork);
        twoSidedCullingPass.recordPageCull(commandBuffer, objectCount, pageWork);
        endZone();
        if (refinedStreamCount != 0) {
            beginZone(refineZone);
            // The page cull wrote the object lists, the transforms and the
            // emptied section commands the refinement may restore.
            const VkMemoryBarrier2 cullBarrier{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                                               .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                               .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                               .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                               .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                                                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
            const VkDependencyInfo cullDependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                                  .memoryBarrierCount = 1,
                                                  .pMemoryBarriers = &cullBarrier};
            vkCmdPipelineBarrier2(commandBuffer, &cullDependency);
            // Both streams share the refine layout; each binds its own set
            // and per-page object capacity. Their dispatches are independent.
            const auto pushRefineSettings = [&](const MeshletStream& stream) {
                const std::array<std::uint32_t, 4> refineSettings{static_cast<std::uint32_t>(pageWork.size()),
                                                                  stream.passCapacity, MeshletDrawsPerPage,
                                                                  stream.meshletCount};
                vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, stream.refineLayout, 0, 1,
                                        &stream.refineSet, 0, nullptr);
                vkCmdPushConstants(commandBuffer, stream.refineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   sizeof(refineSettings), refineSettings.data());
            };
            for (std::size_t index = 0; index < refinedStreamCount; ++index) {
                const auto& [stream, meshTasks] = refinedStreams[index];
                vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  meshTasks ? stream->meshRefinePipeline : stream->refinePipeline);
                pushRefineSettings(*stream);
                vkCmdDispatch(commandBuffer, static_cast<std::uint32_t>(pageWork.size()), MeshletRefineObjectSlices,
                              1);
            }
            if (anyMeshShaders) {
                // Entry counts are final: derive each page's mesh-task
                // command. Same layout, set and push constants as the refine.
                const VkMemoryBarrier2 countBarrier{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                                                    .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                                    .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                                    .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                                    .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT};
                const VkDependencyInfo countDependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                                       .memoryBarrierCount = 1,
                                                       .pMemoryBarriers = &countBarrier};
                vkCmdPipelineBarrier2(commandBuffer, &countDependency);
                for (std::size_t index = 0; index < refinedStreamCount; ++index) {
                    const auto& [stream, meshTasks] = refinedStreams[index];
                    if (!meshTasks)
                        continue;
                    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, stream->meshCommandPipeline);
                    pushRefineSettings(*stream);
                    vkCmdDispatch(commandBuffer, (static_cast<std::uint32_t>(pageWork.size()) + 63U) / 64U, 1, 1);
                }
            }
            // The mesh stage also reads the entries and their counts as storage.
            const VkMemoryBarrier2 drawBarrier{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                                (anyMeshShaders ? VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT : VK_PIPELINE_STAGE_2_NONE),
                .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                                 (anyMeshShaders ? VK_ACCESS_2_SHADER_STORAGE_READ_BIT : VK_ACCESS_2_NONE)};
            const VkDependencyInfo drawDependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                                  .memoryBarrierCount = 1,
                                                  .pMemoryBarriers = &drawBarrier};
            vkCmdPipelineBarrier2(commandBuffer, &drawDependency);
            endZone();
        }
    }
    beginZone(rasterZone);

    VkImageMemoryBarrier2 atlasBarrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    const bool physicalAtlasInitialized = shadowMap_->initialized();
    atlasBarrier.srcStageMask = physicalAtlasInitialized
                                    ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                                    : VK_PIPELINE_STAGE_2_NONE;
    atlasBarrier.srcAccessMask = physicalAtlasInitialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0;
    atlasBarrier.dstStageMask =
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    atlasBarrier.dstAccessMask =
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    atlasBarrier.oldLayout =
        physicalAtlasInitialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
    atlasBarrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    atlasBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    atlasBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    atlasBarrier.image = shadowMap_->image();
    atlasBarrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    VkDependencyInfo atlasDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    atlasDependency.imageMemoryBarrierCount = 1;
    atlasDependency.pImageMemoryBarriers = &atlasBarrier;
    vkCmdPipelineBarrier2(commandBuffer, &atlasDependency);

    VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    depth.imageView = shadowMap_->imageView();
    depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea.extent = {ShadowMap::Resolution, ShadowMap::Resolution};
    rendering.layerCount = 1;
    rendering.pDepthAttachment = &depth;
    vkCmdBeginRendering(commandBuffer, &rendering);
    // The one-sided stream is built from non-foliage batches and is therefore
    // opaque. Render it with a vertex-only depth pipeline.
    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, opaquePipeline_);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout_, 0, 1, &sceneDescriptorSet,
                            0, nullptr);
    const VkBuffer vertexBuffers[] = {vertexBuffer, instanceBuffer};
    constexpr VkDeviceSize offsets[] = {0, 0};
    vkCmdBindVertexBuffers(commandBuffer, 0, 2, vertexBuffers, offsets);
    vkCmdBindIndexBuffer(commandBuffer, indexBuffer, 0, VK_INDEX_TYPE_UINT32);
    // Page tiles are disjoint, so every depth clear can be recorded before the
    // draw loop instead of one call per page. vkCmdClearAttachments ignores the
    // bound viewport/scissor and clips each rect to the render area.
    {
        constexpr std::size_t clearBatchSize = 32;
        std::array<VkClearRect, clearBatchSize> clearRects{};
        std::size_t pendingClears = 0;
        const VkClearAttachment clear{VK_IMAGE_ASPECT_DEPTH_BIT, 0, {.depthStencil = {1.0F, 0}}};
        const auto flushClears = [&] {
            if (pendingClears == 0)
                return;
            vkCmdClearAttachments(commandBuffer, 1, &clear, static_cast<std::uint32_t>(pendingClears),
                                  clearRects.data());
            pendingClears = 0;
        };
        for (const std::uint32_t physical : pagesToRender_) {
            const std::int32_t x =
                static_cast<std::int32_t>((physical % ShadowMap::PhysicalPagesPerAxis) * ShadowMap::PageResolution);
            const std::int32_t y =
                static_cast<std::int32_t>((physical / ShadowMap::PhysicalPagesPerAxis) * ShadowMap::PageResolution);
            clearRects[pendingClears++] = {
                VkRect2D{{x, y}, {ShadowMap::PageResolution, ShadowMap::PageResolution}}, 0, 1};
            if (pendingClears == clearRects.size())
                flushClears();
        }
        flushClears();
    }
    // Per-page state is recorded once per pipeline group instead of switching
    // pipelines and descriptor sets for every page. Depth-only output is order
    // independent, so opaque, two-sided and grass streams can be drawn as
    // separate sweeps over the pages.
    const auto setPageState = [&](const std::size_t pageIndex, const bool meshStage = false) {
        const std::uint32_t physical = pagesToRender_[pageIndex];
        const PhysicalPage& page = physicalPages_[physical];
        vkCmdSetDepthBias(commandBuffer, DepthBiasConstant[page.level], 0.0F, DepthBiasSlope[page.level]);
        const std::int32_t x =
            static_cast<std::int32_t>((physical % ShadowMap::PhysicalPagesPerAxis) * ShadowMap::PageResolution);
        const std::int32_t y =
            static_cast<std::int32_t>((physical / ShadowMap::PhysicalPagesPerAxis) * ShadowMap::PageResolution);
        const VkRect2D tile{{x, y}, {ShadowMap::PageResolution, ShadowMap::PageResolution}};
        const VkViewport viewport{static_cast<float>(x),
                                  static_cast<float>(y),
                                  static_cast<float>(ShadowMap::PageResolution),
                                  static_cast<float>(ShadowMap::PageResolution),
                                  0.0F,
                                  1.0F};
        vkCmdSetViewport(commandBuffer, 0, 1, &viewport);
        vkCmdSetScissor(commandBuffer, 0, 1, &tile);
        glm::mat4 pageTransform{1.0F};
        pageTransform[0][0] = static_cast<float>(ShadowMap::VirtualPagesPerAxis);
        pageTransform[1][1] = static_cast<float>(ShadowMap::VirtualPagesPerAxis);
        pageTransform[3][0] =
            static_cast<float>(ShadowMap::VirtualPagesPerAxis) - 2.0F * static_cast<float>(page.virtualX) - 1.0F;
        pageTransform[3][1] =
            static_cast<float>(ShadowMap::VirtualPagesPerAxis) - 2.0F * static_cast<float>(page.virtualY) - 1.0F;
        const Mat4 pageMatrix{pageTransform * clipMatrices[page.level].native()};
        if (meshStage) {
            const MeshletMeshPushConstants constants{.lightSpace = pageMatrix,
                                                     .page = static_cast<std::uint32_t>(pageIndex),
                                                     .entriesPerPage = MeshletDrawsPerPage,
                                                     .pageResolution = static_cast<float>(ShadowMap::PageResolution)};
            vkCmdPushConstants(commandBuffer, meshletMeshPipelineLayout_, VK_SHADER_STAGE_MESH_BIT_EXT, 0,
                               sizeof(constants), &constants);
            return;
        }
        vkCmdPushConstants(commandBuffer, pipelineLayout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Mat4), &pageMatrix);
    };
    if (objectCount != 0 && indirectDraw.valid()) {
        for (std::size_t pageIndex = 0; pageIndex < pagesToRender_.size(); ++pageIndex) {
            setPageState(pageIndex);
            indirectDraw.record(commandBuffer,
                                sizeof(VkDrawIndexedIndirectCommand) * cullingPass.maxDrawCount() * pageIndex,
                                sizeof(std::uint32_t) * pageIndex);
        }
    }
    if (useMeshShaders) {
        // One workgroup per listed meshlet; the later sweeps rebind their
        // own pipeline, descriptor set and push constants.
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, meshletMeshPipeline_);
        const VkDescriptorSet meshSets[] = {sceneDescriptorSet, meshletStream->meshDrawSet};
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, meshletMeshPipelineLayout_, 0,
                                std::size(meshSets), meshSets, 0, nullptr);
        for (std::size_t pageIndex = 0; pageIndex < pagesToRender_.size(); ++pageIndex) {
            setPageState(pageIndex, true);
            drawMeshTasksIndirect_(commandBuffer, meshletStream->meshTaskCommands,
                                   sizeof(VkDrawMeshTasksIndirectCommandEXT) * pageIndex, 1,
                                   sizeof(VkDrawMeshTasksIndirectCommandEXT));
        }
    } else if (useMeshlets) {
        // Same pipeline and per-page state; only the index source differs.
        vkCmdBindIndexBuffer(commandBuffer, meshletStream->meshletIndexBuffer, 0, VK_INDEX_TYPE_UINT32);
        for (std::size_t pageIndex = 0; pageIndex < pagesToRender_.size(); ++pageIndex) {
            setPageState(pageIndex);
            vkCmdDrawIndexedIndirectCount(
                commandBuffer, meshletStream->commands,
                sizeof(VkDrawIndexedIndirectCommand) * MeshletDrawsPerPage * pageIndex, meshletStream->commandCounts,
                sizeof(std::uint32_t) * pageIndex, MeshletDrawsPerPage, sizeof(VkDrawIndexedIndirectCommand));
        }
        vkCmdBindIndexBuffer(commandBuffer, indexBuffer, 0, VK_INDEX_TYPE_UINT32);
    }
    if (objectCount != 0 && twoSidedIndirectDraw.valid()) {
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, twoSidedPipeline_);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout_, 0, 1,
                                &twoSidedSceneDescriptorSet, 0, nullptr);
        for (std::size_t pageIndex = 0; pageIndex < pagesToRender_.size(); ++pageIndex) {
            setPageState(pageIndex);
            twoSidedIndirectDraw.record(
                commandBuffer, sizeof(VkDrawIndexedIndirectCommand) * twoSidedCullingPass.maxDrawCount() * pageIndex,
                sizeof(std::uint32_t) * pageIndex);
        }
        if (useTwoSidedMeshShaders) {
            // Alpha-tested mesh casters over the two-sided transforms.
            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, meshletAlphaMeshPipeline_);
            const VkDescriptorSet meshSets[] = {twoSidedSceneDescriptorSet, twoSidedMeshletStream->meshDrawSet};
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, meshletMeshPipelineLayout_, 0,
                                    std::size(meshSets), meshSets, 0, nullptr);
            for (std::size_t pageIndex = 0; pageIndex < pagesToRender_.size(); ++pageIndex) {
                setPageState(pageIndex, true);
                drawMeshTasksIndirect_(commandBuffer, twoSidedMeshletStream->meshTaskCommands,
                                       sizeof(VkDrawMeshTasksIndirectCommandEXT) * pageIndex, 1,
                                       sizeof(VkDrawMeshTasksIndirectCommandEXT));
            }
        } else if (useTwoSidedMeshlets) {
            // Still bound: the two-sided pipeline and set; only the index
            // source differs.
            vkCmdBindIndexBuffer(commandBuffer, twoSidedMeshletStream->meshletIndexBuffer, 0, VK_INDEX_TYPE_UINT32);
            for (std::size_t pageIndex = 0; pageIndex < pagesToRender_.size(); ++pageIndex) {
                setPageState(pageIndex);
                vkCmdDrawIndexedIndirectCount(commandBuffer, twoSidedMeshletStream->commands,
                                              sizeof(VkDrawIndexedIndirectCommand) * MeshletDrawsPerPage * pageIndex,
                                              twoSidedMeshletStream->commandCounts, sizeof(std::uint32_t) * pageIndex,
                                              MeshletDrawsPerPage, sizeof(VkDrawIndexedIndirectCommand));
            }
            vkCmdBindIndexBuffer(commandBuffer, indexBuffer, 0, VK_INDEX_TYPE_UINT32);
        }
    }
    if (grassDescriptorSet != VK_NULL_HANDLE && grassIndirectDraw != nullptr && grassIndirectDraw->valid()) {
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, grassPipeline_);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout_, 0, 1,
                                &grassDescriptorSet, 0, nullptr);
        for (std::size_t pageIndex = 0; pageIndex < pagesToRender_.size(); ++pageIndex) {
            setPageState(pageIndex);
            // Unlike the camera-wide stream, this buffer is partitioned by
            // VSM page. A page may therefore draw only clusters whose bounds
            // overlap its exact virtual-page projection.
            grassIndirectDraw->record(commandBuffer,
                                      sizeof(VkDrawIndexedIndirectCommand) * grassCommandsPerPage * pageIndex,
                                      sizeof(std::uint32_t) * pageIndex);
        }
    }
    vkCmdEndRendering(commandBuffer);

    VkImageMemoryBarrier2 atlasToSampled{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    atlasToSampled.srcStageMask =
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    atlasToSampled.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    atlasToSampled.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    atlasToSampled.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    atlasToSampled.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    atlasToSampled.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    atlasToSampled.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    atlasToSampled.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    atlasToSampled.image = shadowMap_->image();
    atlasToSampled.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    VkDependencyInfo atlasToSampledDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    atlasToSampledDependency.imageMemoryBarrierCount = 1;
    atlasToSampledDependency.pImageMemoryBarriers = &atlasToSampled;
    vkCmdPipelineBarrier2(commandBuffer, &atlasToSampledDependency);
    endZone();

    // This is the sole publication point for new/recycled mappings. It is
    // deliberately after rendering ends: the depth attachment write is
    // ordered before the host-visible table update and the latter is made
    // visible to the following forward fragment sampling work.
    if (!pendingPageCommits_.empty()) {
        for (const PendingPageCommit& commit : pendingPageCommits_) {
            if (commit.evictedVirtualPage != ShadowMap::InvalidPage)
                pageTable_[commit.evictedVirtualPage] = ShadowMap::InvalidPage;
            pageTable_[commit.virtualPage] = commit.physicalPage;
        }
        recordPageTableUpdate(commandBuffer, true);
        pendingPageCommits_.clear();
    }
    atlasInitialized_ = true;
    shadowMap_->markInitialized();
    if (objectCount != 0 || hasGrassCasters)
        atlasContentValid_ = true;
    for (const std::uint32_t physical : pagesToRender_) {
        physicalPages_[physical].dirty = false;
        physicalPages_[physical].lastRendered = cacheClock_;
    }
    pagesToRender_.clear();
}

std::vector<Mat4> ShadowPass::grassPageMatrices(const std::array<Mat4, ShadowMap::ClipLevelCount>& clipMatrices) const {
    std::vector<Mat4> matrices;
    matrices.reserve(pagesToRender_.size());
    for (const std::uint32_t physical : pagesToRender_) {
        const PhysicalPage& page = physicalPages_[physical];
        glm::mat4 transform{1.0F};
        transform[0][0] = static_cast<float>(ShadowMap::VirtualPagesPerAxis);
        transform[1][1] = static_cast<float>(ShadowMap::VirtualPagesPerAxis);
        transform[3][0] =
            static_cast<float>(ShadowMap::VirtualPagesPerAxis) - 2.0F * static_cast<float>(page.virtualX) - 1.0F;
        transform[3][1] =
            static_cast<float>(ShadowMap::VirtualPagesPerAxis) - 2.0F * static_cast<float>(page.virtualY) - 1.0F;
        matrices.emplace_back(transform * clipMatrices[page.level].native());
    }
    return matrices;
}
} // namespace Engine
