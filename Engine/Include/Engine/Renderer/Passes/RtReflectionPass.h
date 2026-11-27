#pragma once

#include "Engine/Renderer/Vulkan/buffer.h"

#include <array>
#include <cstdint>
#include <vulkan/vulkan.h>

namespace Engine {
namespace Assets {
class AssetManager;
}

/**
 * Ray-traced half of the hybrid reflections.
 *
 * Screen-space reflections run first, inline in the raster forward programs
 * or in the visibility-buffer reflection pass. Whatever share of a pixel the
 * Hi-Z trace could not resolve (the reflected surface is off screen or
 * hidden, the ray faces the camera, the border fades it) is appended to this
 * pass's queue (Common/RayTracedReflectionQueue.slang), which lives in the
 * forward scene set. record() then traces one inline ray query per queued
 * pixel against the classic triangle TLAS (Forward/rt_reflections.slang) and
 * adds the hit in place of the probe/sky fallback.
 *
 * The queue exists at the view's extent on every device so the scene set's
 * bindings stay valid; the pipeline only where ray queries are available.
 */
class RtReflectionPass final {
  public:
    /** The TLAS and the tables that name a hit's triangle and material. */
    struct Inputs final {
        /** Classic triangle TLAS of this frame slot (AccelerationStructureManager). */
        VkAccelerationStructureKHR tlas{VK_NULL_HANDLE};
        /** Global geometry heap the BLASes were built from. */
        VkBuffer vertices{VK_NULL_HANDLE};
        VkBuffer indices{VK_NULL_HANDLE};
        /** First index of every BLAS geometry, indexed by instance SBT offset + geometry index. */
        VkBuffer geometryFirstIndices{VK_NULL_HANDLE};
        /** Material table base per GPU scene instance (the TLAS custom index). */
        VkBuffer instanceMaterialBases{VK_NULL_HANDLE};
        float maxRoughness{0.5F};
        float maxDistance{200.0F};
    };

    RtReflectionPass() = default;
    ~RtReflectionPass();
    RtReflectionPass(const RtReflectionPass&) = delete;
    RtReflectionPass& operator=(const RtReflectionPass&) = delete;

    /** Creates the queue at `extent`; `rayQueries` adds the pass's own descriptor sets. */
    void create(VkDevice device, VkExtent2D extent, VmaAllocator allocator, bool rayQueries);
    void destroy() noexcept;
    [[nodiscard]] bool created() const noexcept {
        return device_ != VK_NULL_HANDLE;
    }
    /**
     * Builds the trace pipeline against the forward scene set layout (set 0).
     * Recreated lazily: call destroyPipeline() whenever that layout dies.
     */
    void createPipeline(Assets::AssetManager& assets, VkDescriptorSetLayout sceneLayout);
    void destroyPipeline() noexcept;
    [[nodiscard]] bool pipelineReady() const noexcept {
        return pipeline_ != VK_NULL_HANDLE;
    }
    [[nodiscard]] bool tracing() const noexcept {
        return rayQueries_;
    }

    [[nodiscard]] VkBuffer requests() const noexcept {
        return requests_.handle();
    }
    [[nodiscard]] VkBuffer queue() const noexcept {
        return queue_.handle();
    }
    [[nodiscard]] VkBuffer claims() const noexcept {
        return claims_.handle();
    }

    /**
     * Before the lighting pass: empties the queue. The previous frame's trace
     * has read it; this frame's forward programs and reflection pass append.
     */
    void prepare(VkCommandBuffer commandBuffer) const;
    /**
     * After the opaque lighting (and the visibility-buffer reflections):
     * traces the queue into `hdr`, which arrives and leaves in
     * COLOR_ATTACHMENT_OPTIMAL.
     */
    void record(VkCommandBuffer commandBuffer, std::uint32_t frameSlot, VkDescriptorSet sceneSet, VkImage hdr,
                VkImageView hdrView, const Inputs& inputs) const;

  private:
    static constexpr std::uint32_t FramesInFlight = 2;

    VkDevice device_{VK_NULL_HANDLE};
    VkExtent2D extent_{};
    bool rayQueries_{false};
    std::uint32_t capacity_{0};
    Buffer requests_;
    Buffer queue_;
    Buffer claims_;
    VkDescriptorSetLayout setLayout_{VK_NULL_HANDLE};
    VkDescriptorPool pool_{VK_NULL_HANDLE};
    std::array<VkDescriptorSet, FramesInFlight> sets_{};
    VkPipelineLayout pipelineLayout_{VK_NULL_HANDLE};
    VkPipeline pipeline_{VK_NULL_HANDLE};
};
} // namespace Engine
