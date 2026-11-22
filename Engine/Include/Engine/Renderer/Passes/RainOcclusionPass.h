#pragma once

#include "Engine/Renderer/Vulkan/hdr_buffer.h"

#include <array>
#include <cstdint>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
#include <vulkan/vulkan.h>

namespace Engine {
namespace Assets {
class AssetManager;
}

/**
 * Rain occlusion map: a top-down height map around the camera holding, per
 * world-XZ texel, the height of the highest surface above it
 * (Weather/rain_occlusion.slang). Wet surfaces, puddles, raindrop ripples and
 * the falling rain read it to stay dry under roofs, awnings and balconies
 * (Weather/RainOcclusionCommon.slang).
 *
 * The map is rebuilt only when the camera leaves the snapped region or the
 * scene topology changes, by rasterising the full-detail meshlets of every
 * visible GPU-scene instance with atomics. No ray tracing is required.
 */
class RainOcclusionPass final {
  public:
    static constexpr std::uint32_t Resolution = 1024;
    static constexpr float TexelSize = 0.125F; // 128 m across
    /// The region recentres in steps of this many metres.
    static constexpr float SnapDistance = 16.0F;

    /** Per-frame GPU scene and meshlet payload the map is built from. */
    struct Sources {
        VkBuffer instances{VK_NULL_HANDLE};
        VkBuffer meshes{VK_NULL_HANDLE};
        VkBuffer meshlets{VK_NULL_HANDLE};
        VkBuffer meshletVertices{VK_NULL_HANDLE};
        VkBuffer meshletTriangles{VK_NULL_HANDLE};
        VkBuffer vertices{VK_NULL_HANDLE};
        std::uint32_t instanceCount{};
        std::uint32_t meshletCount{};
    };

    RainOcclusionPass() = default;
    ~RainOcclusionPass();
    RainOcclusionPass(const RainOcclusionPass&) = delete;
    RainOcclusionPass& operator=(const RainOcclusionPass&) = delete;

    void create(VkPhysicalDevice physicalDevice, VkDevice device, VmaAllocator allocator,
                Assets::AssetManager& assets);
    void destroy() noexcept;
    [[nodiscard]] bool created() const noexcept {
        return device_ != VK_NULL_HANDLE;
    }

    /**
     * Chooses this frame's region and whether it must be rebuilt. Returns
     * RendererFrameData.rainOcclusion: xy world XZ of texel (0, 0), z texel
     * size, w resolution, or w = 0 while the map is disabled.
     */
    [[nodiscard]] glm::vec4 prepare(const glm::vec3& camera, std::uint64_t sceneRevision, bool enabled);

    /**
     * Initialises the map on first use and rebuilds it when prepare() asked
     * for it. Leaves the map in GENERAL, readable by vertex, fragment and
     * compute shaders.
     */
    void record(VkCommandBuffer commandBuffer, std::uint32_t frame, const Sources& sources);

    /** The final map (R32_UINT, GENERAL) for Sampler2D<uint> bindings. */
    [[nodiscard]] VkDescriptorImageInfo descriptor() const noexcept {
        return {heights_.sampler(), heights_.imageView(), VK_IMAGE_LAYOUT_GENERAL};
    }

  private:
    static constexpr std::uint32_t FramesInFlight = 2;

    VkDevice device_{VK_NULL_HANDLE};
    HdrBuffer heights_;
    HdrBuffer eroded_;
    VkDescriptorSetLayout setLayout_{VK_NULL_HANDLE};
    VkPipelineLayout pipelineLayout_{VK_NULL_HANDLE};
    VkDescriptorPool pool_{VK_NULL_HANDLE};
    std::array<VkDescriptorSet, FramesInFlight> sets_{};
    VkPipeline clearPipeline_{VK_NULL_HANDLE};
    VkPipeline rasterPipeline_{VK_NULL_HANDLE};
    VkPipeline erodePipeline_{VK_NULL_HANDLE};
    VkPipeline dilatePipeline_{VK_NULL_HANDLE};

    bool initialized_{false};
    bool enabled_{false};
    bool rebuild_{false};
    bool built_{false};
    float originX_{};
    float originZ_{};
    float builtOriginX_{};
    float builtOriginZ_{};
    std::uint64_t builtRevision_{~std::uint64_t{0}};
    Sources builtSources_{};
};
} // namespace Engine
