#pragma once

#include "Engine/Math/Mat4.h"
#include "Engine/Math/Vec4.h"
#include "Engine/Renderer/Particles/ParticleTypes.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

namespace Engine::Particles {
struct Particle {
    Vec4 positionLife;
    Vec4 velocitySize;
    Color color;
    // initial size, final size, total lifetime, authored opacity
    Vec4 spawnData;
    // flipbook: first frame, last frame (played over the life), unused, unused
    Vec4 flipbookRange;
};

struct ParticleFrameData {
    Mat4 viewProjection;
    Mat4 previousViewProjection;
    Vec3 cameraRight{1.0F, 0.0F, 0.0F};
    float _pad0 = 0.0F;
    Vec3 cameraUp{0.0F, 1.0F, 0.0F};
    float _pad1 = 0.0F;
    Vec3 previousCameraRight{1.0F, 0.0F, 0.0F};
    float _pad2 = 0.0F;
    Vec3 previousCameraUp{0.0F, 1.0F, 0.0F};
    float _pad3 = 0.0F;
    float deltaTime = 0.0F;
    float _pad4[3]{};
    /** xyz: unit vector towards the sun, w: its intensity (0: no sun). */
    Vec4 toSunIntensity{0.0F, 1.0F, 0.0F, 0.0F};
    Vec4 sunColor{1.0F, 1.0F, 1.0F, 1.0F};
    /** rgb: ambient light on the particles, w: time in seconds (noise drift). */
    Vec4 ambientTime{0.2F, 0.2F, 0.2F, 0.0F};
    Vec4 cameraForward{0.0F, 0.0F, -1.0F, 0.0F};
    /** Flipbook atlas: columns, rows, first frame, last frame. Set by the ParticleSystem that draws. */
    Vec4 flipbookGrid{5.0F, 5.0F, 0.0F, 24.0F};
    /** brightness, emission, ambient influence, 1 when a texture is bound (0: a soft puff). */
    Vec4 flipbookStyle{1.0F, 4.0F, 0.35F, 0.0F};
};
static_assert(sizeof(ParticleFrameData) <= 512, "ParticleSystem gives each view 512 bytes of its arena");

/** World-space axis-aligned obstacle used by the smoke simulation. */
struct ParticleCollider {
    Vec4 center;
    Vec4 halfExtents;
};

/** Parameters consumed by particle_simulation::main. Keep this layout in sync
 * with the push-constant block in that shader. */
struct alignas(16) ParticleSimulationData {
    float deltaTime = 0.0F;
    uint32_t spawnStart = 0;
    uint32_t spawnCount = 0;
    uint32_t maxParticles = 0;
    uint32_t spawnSeed = 0;
    uint32_t colliderCount = 0;
    /** Spawn ball radius (0: the emitter's disc around its position). */
    float spawnRadius = 0.0F;
    /** Flipbook frames the spawned particles play: first | last << 16. */
    uint32_t flipbookFrames = 0;
    float emitterPositionMinLife[4]{};
    float minVelocityMinSize[4]{};
    float maxVelocity[4]{};
    float color[4]{};
    float maxLifeMaxSize[4]{};
    float smokeDynamics[4]{}; // buoyancy, drag, turbulence, collision radius (of the cloud dynamics)
};

static_assert(sizeof(ParticleSimulationData) == 128);
static_assert(offsetof(ParticleSimulationData, emitterPositionMinLife) == 32);

class ParticleSystem {
  public:
    static constexpr uint32_t FramesInFlight = 2;

    ParticleSystem(VkDevice device, VmaAllocator allocator, VkQueue computeQueue, VkCommandPool commandPool,
                   uint32_t maxParticles);

    ~ParticleSystem();

    void update(float deltaTime);

    void setEmitter(const ParticleEmitter& emitter) {
        emitter_ = emitter;
        dynamics_.flipbook = dustFlipbook(); // plain emitters draw the smoke part of the atlas
    }

    void setEmitter(const FlipbookEmitter& emitter) {
        emitter_ = static_cast<ParticleEmitter>(emitter);
        dynamics_ = emitter;
    }

    /** The flipbook this system draws (what the next frames play). */
    [[nodiscard]] const FlipbookSettings& flipbook() const noexcept {
        return dynamics_.flipbook;
    }

    /**
     * Binds the atlas that the billboards sample (a 1x1 white texture while the
     * flipbook has none). Rewrites every descriptor set: call it when no frame
     * in flight uses this system (after creation, or after a device wait).
     */
    void setFlipbookTexture(VkImageView view, VkSampler sampler, bool hasTexture);

    void setColliders(const std::vector<ParticleCollider>& colliders) {
        colliders_ = colliders;
    }

    /** One-off bursts spawned by the next update() (at most MaxBurstsPerFrame; extra ones are dropped). */
    void queueBurst(const ParticleBurst& burst) {
        if (pendingBursts_.size() < MaxBurstsPerFrame && burst.count != 0)
            pendingBursts_.push_back(burst);
    }
    static constexpr uint32_t MaxBurstsPerFrame = 64;

    /** Records the GPU simulation and makes its writes visible to rendering. */
    void recordCompute(VkCommandBuffer commandBuffer, VkPipeline pipeline, VkPipelineLayout pipelineLayout,
                       uint32_t frameIndex) const;

    void recordRender(VkCommandBuffer commandBuffer, const ParticleFrameData& frameData, VkPipeline pipeline,
                      VkPipelineLayout pipelineLayout, uint32_t frameIndex, bool sceneView = false) const;

    [[nodiscard]] VkDescriptorSetLayout descriptorSetLayout() const noexcept {
        return descriptorSetLayout_;
    }
    /// Upload dependency consumed by the first particle simulation pass.
    [[nodiscard]] VkBuffer particleBuffer() const noexcept {
        return particleBuffer_;
    }
    [[nodiscard]] VkDeviceSize particleBufferSize() const noexcept {
        return sizeof(Particle) * static_cast<VkDeviceSize>(maxParticles_);
    }
    [[nodiscard]] std::uint64_t readyTimeline() const noexcept {
        return readyTimeline_;
    }

  private:
    void createBuffers();

    void createDescriptorResources();

    void createQuadBuffer();

    void uploadInitialParticles();

    void uploadColliders();

    void destroy();

    VkDevice device_{};
    VmaAllocator allocator_{};
    VkQueue computeQueue_{};
    VkCommandPool commandPool_{};
    static constexpr uint32_t RenderTargets = 2;
    VkBuffer particleBuffer_{};
    VmaAllocation particleMemory_{};
    std::uint64_t readyTimeline_{};
    std::array<std::array<VkBuffer, FramesInFlight>, RenderTargets> frameBuffers_{};
    std::array<VkBuffer, FramesInFlight> activeIndexBuffers_{};
    std::array<VmaAllocation, FramesInFlight> activeIndexMemories_{};
    std::array<VkBuffer, FramesInFlight> drawBuffers_{};
    std::array<VmaAllocation, FramesInFlight> drawMemories_{};
    VkBuffer quadBuffer_{};
    VmaAllocation quadMemory_{};
    VkDescriptorSetLayout descriptorSetLayout_{};
    VkDescriptorPool descriptorPool_{};
    std::array<std::array<VkDescriptorSet, FramesInFlight>, RenderTargets> descriptorSets_{};
    uint32_t maxParticles_ = 0;
    ParticleEmitter emitter_{};
    /** Dynamics (buoyancy, drag, turbulence, collisions) and the flipbook of the emitter. */
    FlipbookEmitter dynamics_;
    bool flipbookBound_ = false;
    ParticleSimulationData simulation_{};
    std::vector<ParticleBurst> pendingBursts_;
    /** Spawn-only dispatches recorded before the simulation (one per burst). */
    std::vector<ParticleSimulationData> burstSpawns_;
    std::array<std::array<void*, FramesInFlight>, RenderTargets> frameMapped_{};
    std::array<VkBuffer, FramesInFlight> smallArenaBuffers_{};
    std::array<VmaAllocation, FramesInFlight> smallArenaAllocations_{};
    std::array<void*, FramesInFlight> smallArenaMapped_{};
    std::array<std::array<VkDeviceSize, FramesInFlight>, RenderTargets> frameOffsets_{};
    std::array<VkDeviceSize, FramesInFlight> drawOffsets_{};
    void* quadMapped_ = nullptr;
    uint32_t nextSpawnIndex_ = 0;
    uint32_t spawnSeed_ = 0;
    static constexpr uint32_t MaxColliders = 64;
    VkBuffer colliderBuffer_{};
    VmaAllocation colliderMemory_{};
    void* colliderMapped_ = nullptr;
    std::vector<ParticleCollider> colliders_;
    std::vector<ParticleCollider> activeColliders_;
    std::vector<ParticleCollider> uploadedColliders_;
};
// NOLINTEND(readability-magic-numbers)

} // namespace Engine::Particles
