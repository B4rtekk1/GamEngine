#include "Engine/Renderer/Particles/ParticleSystem.h"

#include "Engine/Renderer/Vulkan/upload_context.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace Engine::Particles {
namespace {
void makeBuffer(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer& buffer,
                VmaAllocation& allocation, void** mapped = nullptr, const bool deviceLocal = false) {
    VkBufferCreateInfo create{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    create.size = size;
    create.usage = usage;
    create.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = deviceLocal ? VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE : VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    if (mapped)
        allocationInfo.flags =
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo details{};
    if (vmaCreateBuffer(allocator, &create, &allocationInfo, &buffer, &allocation, mapped ? &details : nullptr) !=
        VK_SUCCESS) {
        throw std::runtime_error("ParticleSystem: buffer memory allocation failed");
    }
    if (mapped)
        *mapped = details.pMappedData;
}
} // namespace

ParticleSystem::ParticleSystem(VkDevice device, VmaAllocator allocator, VkQueue computeQueue, VkCommandPool commandPool,
                               uint32_t maxParticles)
    : device_(device), allocator_(allocator), computeQueue_(computeQueue), commandPool_(commandPool),
      maxParticles_(std::max(256u, (maxParticles + 255u) / 256u * 256u)) {
    if (!device_ || !allocator_ || !computeQueue_ || !commandPool_) {
        throw std::invalid_argument("ParticleSystem requires valid Vulkan handles");
    }
    try {
        createBuffers();
        createDescriptorResources();
        createQuadBuffer();
        uploadInitialParticles();
    } catch (...) {
        destroy();
        throw;
    }
}

ParticleSystem::~ParticleSystem() {
    destroy();
}

void ParticleSystem::update(float deltaTime) {
    const float dt = std::clamp(deltaTime, 0.0F, 0.1F);
    // Bursts take their ranges of the ring first; the emitter's spawn follows.
    // Never more than half the pool per frame, so a big blast cannot recycle
    // the particles it spawned a moment ago.
    burstSpawns_.clear();
    uint32_t burstBudget = maxParticles_ / 2;
    for (const ParticleBurst& burst : pendingBursts_) {
        const uint32_t count = std::min(burst.count, burstBudget);
        if (count == 0)
            break;
        burstBudget -= count;
        ParticleSimulationData spawn{};
        spawn.deltaTime = dt;
        spawn.spawnStart = nextSpawnIndex_;
        spawn.spawnCount = count;
        spawn.maxParticles = maxParticles_;
        spawn.spawnSeed = spawnSeed_;
        spawn.emitterPositionMinLife[0] = burst.position.x();
        spawn.emitterPositionMinLife[1] = burst.position.y();
        spawn.emitterPositionMinLife[2] = burst.position.z();
        spawn.emitterPositionMinLife[3] = burst.minLifeTime;
        spawn.minVelocityMinSize[0] = burst.minVelocity.x();
        spawn.minVelocityMinSize[1] = burst.minVelocity.y();
        spawn.minVelocityMinSize[2] = burst.minVelocity.z();
        spawn.minVelocityMinSize[3] = burst.minSize;
        spawn.maxVelocity[0] = burst.maxVelocity.x();
        spawn.maxVelocity[1] = burst.maxVelocity.y();
        spawn.maxVelocity[2] = burst.maxVelocity.z();
        spawn.maxVelocity[3] = 1.0F; // spawn only: particle_simulation leaves every other particle alone
        spawn.color[0] = burst.color.r();
        spawn.color[1] = burst.color.g();
        spawn.color[2] = burst.color.b();
        spawn.color[3] = burst.color.a();
        spawn.maxLifeMaxSize[0] = std::max(burst.maxLifeTime, burst.minLifeTime);
        spawn.maxLifeMaxSize[1] = std::max(burst.maxSize, burst.minSize);
        spawn.spawnRadius = std::max(burst.spawnRadius, 0.0F);
        spawn.flipbookFrames = (burst.firstFrame & 0xFFFFU) | (std::max(burst.firstFrame, burst.lastFrame) << 16U);
        burstSpawns_.push_back(spawn);
        nextSpawnIndex_ = (nextSpawnIndex_ + count) % maxParticles_;
        spawnSeed_ += count * 7919U + 1U;
    }
    pendingBursts_.clear();
    emitter_.accumulator += dt * std::max(0.0F, emitter_.spawnRate);
    const auto requested = static_cast<uint32_t>(emitter_.accumulator);
    emitter_.accumulator -= static_cast<float>(requested);
    const uint32_t spawnCount = std::min(requested, maxParticles_);

    simulation_ = {};
    simulation_.deltaTime = dt;
    simulation_.spawnStart = nextSpawnIndex_;
    simulation_.spawnCount = spawnCount;
    simulation_.maxParticles = maxParticles_;
    simulation_.spawnSeed = spawnSeed_;
    simulation_.flipbookFrames = (dynamics_.flipbook.firstFrame & 0xFFFFU) |
                                 (std::max(dynamics_.flipbook.firstFrame, dynamics_.flipbook.lastFrame) << 16U);
    simulation_.emitterPositionMinLife[0] = emitter_.position.x();
    simulation_.emitterPositionMinLife[1] = emitter_.position.y();
    simulation_.emitterPositionMinLife[2] = emitter_.position.z();
    simulation_.emitterPositionMinLife[3] = emitter_.minLifeTime;
    simulation_.minVelocityMinSize[0] = emitter_.minVelocity.x();
    simulation_.minVelocityMinSize[1] = emitter_.minVelocity.y();
    simulation_.minVelocityMinSize[2] = emitter_.minVelocity.z();
    simulation_.minVelocityMinSize[3] = emitter_.minSize;
    simulation_.maxVelocity[0] = emitter_.maxVelocity.x();
    simulation_.maxVelocity[1] = emitter_.maxVelocity.y();
    simulation_.maxVelocity[2] = emitter_.maxVelocity.z();
    simulation_.color[0] = emitter_.color.r();
    simulation_.color[1] = emitter_.color.g();
    simulation_.color[2] = emitter_.color.b();
    simulation_.color[3] = emitter_.color.a();
    simulation_.maxLifeMaxSize[0] = emitter_.maxLifeTime;
    simulation_.maxLifeMaxSize[1] = emitter_.maxSize;
    simulation_.smokeDynamics[0] = dynamics_.buoyancy;
    simulation_.smokeDynamics[1] = dynamics_.drag;
    simulation_.smokeDynamics[2] = dynamics_.turbulence;
    simulation_.smokeDynamics[3] = dynamics_.collisionRadius;
    // Keep the GPU list local to this emitter.  The radius is conservative:
    // it covers the furthest possible particle travel plus a small visual
    // margin, while avoiding an O(particles * all scene colliders) shader
    // workload for unrelated parts of the scene.
    const float maxVelocity = std::max(emitter_.minVelocity.length(), emitter_.maxVelocity.length());
    const float interactionRange = std::max(2.0F, emitter_.maxLifeTime * maxVelocity + emitter_.maxSize * 2.0F + 1.0F);
    const float interactionRangeSquared = interactionRange * interactionRange;
    activeColliders_.clear();
    activeColliders_.reserve(std::min<std::size_t>(colliders_.size(), MaxColliders));
    for (const ParticleCollider& collider : colliders_) {
        const Vec3 center{collider.center.x(), collider.center.y(), collider.center.z()};
        const Vec3 extents{std::abs(collider.halfExtents.x()), std::abs(collider.halfExtents.y()),
                           std::abs(collider.halfExtents.z())};
        const Vec3 delta{std::max(std::abs(emitter_.position.x() - center.x()) - extents.x(), 0.0F),
                         std::max(std::abs(emitter_.position.y() - center.y()) - extents.y(), 0.0F),
                         std::max(std::abs(emitter_.position.z() - center.z()) - extents.z(), 0.0F)};
        const float deltaSquared = delta.x() * delta.x() + delta.y() * delta.y() + delta.z() * delta.z();
        if (deltaSquared <= interactionRangeSquared) {
            activeColliders_.push_back(collider);
            if (activeColliders_.size() == MaxColliders)
                break;
        }
    }
    simulation_.colliderCount = static_cast<uint32_t>(activeColliders_.size());
    // Collider data is host visible. Avoid rewriting the complete fixed-size
    // GPU buffer when the emitter remains in the same local obstacle set.
    const bool colliderSetChanged =
        activeColliders_.size() != uploadedColliders_.size() ||
        (!activeColliders_.empty() && std::memcmp(activeColliders_.data(), uploadedColliders_.data(),
                                                  activeColliders_.size() * sizeof(ParticleCollider)) != 0);
    if (colliderSetChanged) {
        uploadColliders();
        uploadedColliders_ = activeColliders_;
    }
    nextSpawnIndex_ = (nextSpawnIndex_ + spawnCount) % maxParticles_;
    spawnSeed_ += spawnCount;
}

void ParticleSystem::recordCompute(VkCommandBuffer commandBuffer, VkPipeline pipeline, VkPipelineLayout pipelineLayout,
                                   uint32_t frameIndex) const {
    const uint32_t frame = frameIndex % FramesInFlight;
    vkCmdFillBuffer(commandBuffer, drawBuffers_[frame], drawOffsets_[frame] + sizeof(std::uint32_t),
                    sizeof(std::uint32_t), 0);
    VkBufferMemoryBarrier2 resetBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    resetBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    resetBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    resetBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    resetBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    resetBarrier.buffer = drawBuffers_[frame];
    resetBarrier.offset = sizeof(std::uint32_t);
    resetBarrier.size = sizeof(std::uint32_t);
    VkDependencyInfo resetDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    resetDependency.bufferMemoryBarrierCount = 1;
    resetDependency.pBufferMemoryBarriers = &resetBarrier;
    vkCmdPipelineBarrier2(commandBuffer, &resetDependency);
    // The previous frame may still be reading this shared buffer in its vertex
    // stage. Serialize that read before this frame overwrites particle state.
    VkBufferMemoryBarrier2 previousRender{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    previousRender.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
    previousRender.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    previousRender.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    previousRender.dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    previousRender.buffer = particleBuffer_;
    previousRender.size = VK_WHOLE_SIZE;
    VkDependencyInfo previousRenderDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    previousRenderDependency.bufferMemoryBarrierCount = 1;
    previousRenderDependency.pBufferMemoryBarriers = &previousRender;
    vkCmdPipelineBarrier2(commandBuffer, &previousRenderDependency);

    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1,
                            &descriptorSets_[0][frame], 0, nullptr);
    if (!burstSpawns_.empty()) {
        // Spawn-only dispatches touch disjoint ring ranges; the simulation
        // below then integrates and draws them in this same frame.
        for (const ParticleSimulationData& spawn : burstSpawns_) {
            vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               sizeof(ParticleSimulationData), &spawn);
            vkCmdDispatch(commandBuffer, (spawn.spawnCount + 255u) / 256u, 1, 1);
        }
        VkBufferMemoryBarrier2 spawned{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        spawned.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        spawned.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        spawned.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        spawned.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
        spawned.buffer = particleBuffer_;
        spawned.size = VK_WHOLE_SIZE;
        VkDependencyInfo spawnedDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        spawnedDependency.bufferMemoryBarrierCount = 1;
        spawnedDependency.pBufferMemoryBarriers = &spawned;
        vkCmdPipelineBarrier2(commandBuffer, &spawnedDependency);
    }
    vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ParticleSimulationData),
                       &simulation_);
    vkCmdDispatch(commandBuffer, (maxParticles_ + 255u) / 256u, 1, 1);

    VkBufferMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    barrier.buffer = particleBuffer_;
    barrier.size = VK_WHOLE_SIZE;
    VkBufferMemoryBarrier2 indirectBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    indirectBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    indirectBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    indirectBarrier.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    indirectBarrier.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
    indirectBarrier.buffer = drawBuffers_[frame];
    indirectBarrier.size = sizeof(VkDrawIndirectCommand);
    VkBufferMemoryBarrier2 activeIndexBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    activeIndexBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    activeIndexBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    activeIndexBarrier.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
    activeIndexBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    activeIndexBarrier.buffer = activeIndexBuffers_[frame];
    activeIndexBarrier.size = VK_WHOLE_SIZE;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    VkBufferMemoryBarrier2 barriers[] = {barrier, indirectBarrier, activeIndexBarrier};
    dependency.bufferMemoryBarrierCount = std::size(barriers);
    dependency.pBufferMemoryBarriers = barriers;
    vkCmdPipelineBarrier2(commandBuffer, &dependency);
}

void ParticleSystem::recordRender(VkCommandBuffer commandBuffer, const ParticleFrameData& frameData,
                                  VkPipeline pipeline, VkPipelineLayout pipelineLayout, uint32_t frameIndex,
                                  bool sceneView) const {
    const uint32_t frame = frameIndex % FramesInFlight;
    const uint32_t target = sceneView ? 1u : 0u;
    ParticleFrameData data = frameData;
    const FlipbookSettings& flipbook = dynamics_.flipbook;
    const std::uint32_t last = std::max(flipbook.firstFrame, flipbook.lastFrame);
    data.flipbookGrid = Vec4{static_cast<float>(std::max(flipbook.columns, 1U)),
                             static_cast<float>(std::max(flipbook.rows, 1U)), static_cast<float>(flipbook.firstFrame),
                             static_cast<float>(last)};
    data.flipbookStyle = Vec4{flipbook.brightness, flipbook.emission, flipbook.ambientInfluence,
                              flipbookBound_ ? 1.0F : 0.0F};
    std::memcpy(frameMapped_[target][frame], &data, sizeof(data));
    vmaFlushAllocation(allocator_, smallArenaAllocations_[frame], frameOffsets_[target][frame], sizeof(frameData));
    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 1,
                            &descriptorSets_[target][frame], 0, nullptr);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(commandBuffer, 0, 1, &quadBuffer_, &offset);
    vkCmdDrawIndirect(commandBuffer, drawBuffers_[frame], drawOffsets_[frame], 1, sizeof(VkDrawIndirectCommand));
}

void ParticleSystem::createBuffers() {
    makeBuffer(allocator_, sizeof(Particle) * maxParticles_,
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, particleBuffer_, particleMemory_,
               nullptr, true);
    makeBuffer(allocator_, sizeof(ParticleCollider) * MaxColliders, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, colliderBuffer_,
               colliderMemory_, &colliderMapped_);
    for (uint32_t target = 0; target < RenderTargets; ++target) {
        for (uint32_t frame = 0; frame < FramesInFlight; ++frame) {
            frameOffsets_[target][frame] = target * 512;
        }
    }
    for (uint32_t frame = 0; frame < FramesInFlight; ++frame) {
        makeBuffer(allocator_, sizeof(std::uint32_t) * maxParticles_, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                   activeIndexBuffers_[frame], activeIndexMemories_[frame], nullptr, true);
        // [0, 512): Game View frame data, [512, 1024): Scene View, [1024, ...): the draw.
        constexpr VkDeviceSize arenaSize = 2048;
        makeBuffer(allocator_, arenaSize,
                   VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                       VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                   smallArenaBuffers_[frame], smallArenaAllocations_[frame], &smallArenaMapped_[frame]);
        for (uint32_t target = 0; target < RenderTargets; ++target) {
            frameBuffers_[target][frame] = smallArenaBuffers_[frame];
            frameMapped_[target][frame] =
                static_cast<std::byte*>(smallArenaMapped_[frame]) + frameOffsets_[target][frame];
        }
        drawBuffers_[frame] = smallArenaBuffers_[frame];
        drawOffsets_[frame] = 1024;
        constexpr VkDrawIndirectCommand initialDraw{6, 0, 0, 0};
        std::memcpy(static_cast<std::byte*>(smallArenaMapped_[frame]) + drawOffsets_[frame], &initialDraw,
                    sizeof(initialDraw));
        vmaFlushAllocation(allocator_, smallArenaAllocations_[frame], drawOffsets_[frame], sizeof(initialDraw));
    }
}

void ParticleSystem::createDescriptorResources() {
    constexpr VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout.bindingCount = std::size(bindings);
    layout.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(device_, &layout, nullptr, &descriptorSetLayout_) != VK_SUCCESS) {
        throw std::runtime_error("ParticleSystem: descriptor layout creation failed");
    }
    constexpr VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, RenderTargets * FramesInFlight * 4},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, RenderTargets * FramesInFlight},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, RenderTargets * FramesInFlight},
    };
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = RenderTargets * FramesInFlight;
    pool.poolSizeCount = std::size(sizes);
    pool.pPoolSizes = sizes;
    if (vkCreateDescriptorPool(device_, &pool, nullptr, &descriptorPool_) != VK_SUCCESS) {
        throw std::runtime_error("ParticleSystem: descriptor pool creation failed");
    }
    std::array<VkDescriptorSetLayout, RenderTargets * FramesInFlight> layouts{};
    layouts.fill(descriptorSetLayout_);
    VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate.descriptorPool = descriptorPool_;
    allocate.descriptorSetCount = RenderTargets * FramesInFlight;
    allocate.pSetLayouts = layouts.data();
    std::array<VkDescriptorSet, RenderTargets * FramesInFlight> flatSets{};
    if (vkAllocateDescriptorSets(device_, &allocate, flatSets.data()) != VK_SUCCESS) {
        throw std::runtime_error("ParticleSystem: descriptor allocation failed");
    }
    for (uint32_t target = 0; target < RenderTargets; ++target) {
        for (uint32_t frame = 0; frame < FramesInFlight; ++frame) {
            descriptorSets_[target][frame] = flatSets[target * FramesInFlight + frame];
            VkDescriptorBufferInfo particles{particleBuffer_, 0, sizeof(Particle) * maxParticles_};
            VkDescriptorBufferInfo uniform{frameBuffers_[target][frame], frameOffsets_[target][frame],
                                           sizeof(ParticleFrameData)};
            VkDescriptorBufferInfo activeIndices{activeIndexBuffers_[frame], 0, sizeof(std::uint32_t) * maxParticles_};
            VkDescriptorBufferInfo drawCommand{drawBuffers_[frame], drawOffsets_[frame], sizeof(VkDrawIndirectCommand)};
            VkDescriptorBufferInfo colliders{colliderBuffer_, 0, sizeof(ParticleCollider) * MaxColliders};
            VkWriteDescriptorSet writes[] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSets_[target][frame], 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &particles, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSets_[target][frame], 1, 0, 1,
                 VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &uniform, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSets_[target][frame], 2, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &activeIndices, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSets_[target][frame], 3, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &drawCommand, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSets_[target][frame], 4, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &colliders, nullptr}};
            vkUpdateDescriptorSets(device_, std::size(writes), writes, 0, nullptr);
        }
    }
}

void ParticleSystem::setFlipbookTexture(VkImageView view, VkSampler sampler, const bool hasTexture) {
    flipbookBound_ = hasTexture;
    const VkDescriptorImageInfo image{sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    for (uint32_t target = 0; target < RenderTargets; ++target) {
        for (uint32_t frame = 0; frame < FramesInFlight; ++frame) {
            const VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
                                             descriptorSets_[target][frame], 5, 0, 1,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &image, nullptr, nullptr};
            vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
        }
    }
}

void ParticleSystem::uploadColliders() {
    if (!colliderMapped_)
        return;
    const auto count = std::min<std::size_t>(activeColliders_.size(), MaxColliders);
    std::memset(colliderMapped_, 0, sizeof(ParticleCollider) * MaxColliders);
    std::memcpy(colliderMapped_, activeColliders_.data(), sizeof(ParticleCollider) * count);
    vmaFlushAllocation(allocator_, colliderMemory_, 0, sizeof(ParticleCollider) * MaxColliders);
}

void ParticleSystem::createQuadBuffer() {
    constexpr float quad[] = {-1, -1, 0, 0, 1, -1, 1, 0, 1, 1, 1, 1, -1, -1, 0, 0, 1, 1, 1, 1, -1, 1, 0, 1};
    makeBuffer(allocator_, sizeof(quad), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, quadBuffer_, quadMemory_, &quadMapped_);
    std::memcpy(quadMapped_, quad, sizeof(quad));
    vmaFlushAllocation(allocator_, quadMemory_, 0, sizeof(quad));
}

void ParticleSystem::uploadInitialParticles() {
    const VkDeviceSize size = sizeof(Particle) * maxParticles_;
    UploadContext* const upload = UploadContext::current();
    if (upload == nullptr) {
        throw std::logic_error("ParticleSystem initial upload requires the central UploadContext");
    }
    const bool ownsBatch = !upload->recording();
    if (ownsBatch)
        upload->begin();
    std::vector<std::byte> initialData(static_cast<size_t>(size));
    upload->copyBuffer(particleBuffer_, initialData.data(), size);
    readyTimeline_ = upload->pendingTicket().timelineValue;
    if (ownsBatch)
        readyTimeline_ = upload->submit().timelineValue;
}

void ParticleSystem::destroy() {
    if (!device_)
        return;
    // Destruction is a resource-lifetime boundary, not an upload-path stall:
    // the transfer write must finish before its destination is released.
    if (readyTimeline_ != 0) {
        if (UploadContext* const upload = UploadContext::current();
            upload != nullptr && upload->isSubmitted(readyTimeline_)) {
            upload->wait(readyTimeline_);
        }
    }
    for (uint32_t target = 0; target < RenderTargets; ++target) {
        for (uint32_t frame = 0; frame < FramesInFlight; ++frame) {
            frameMapped_[target][frame] = nullptr;
        }
    }
    vmaDestroyBuffer(allocator_, colliderBuffer_, colliderMemory_);
    for (uint32_t frame = 0; frame < FramesInFlight; ++frame) {
        vmaDestroyBuffer(allocator_, activeIndexBuffers_[frame], activeIndexMemories_[frame]);
        vmaDestroyBuffer(allocator_, smallArenaBuffers_[frame], smallArenaAllocations_[frame]);
        activeIndexBuffers_[frame] = VK_NULL_HANDLE;
        drawBuffers_[frame] = VK_NULL_HANDLE;
    }
    vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
    vkDestroyDescriptorSetLayout(device_, descriptorSetLayout_, nullptr);
    vmaDestroyBuffer(allocator_, particleBuffer_, particleMemory_);
    readyTimeline_ = 0;
    vmaDestroyBuffer(allocator_, quadBuffer_, quadMemory_);
    device_ = VK_NULL_HANDLE;
}
} // namespace Engine::Particles
