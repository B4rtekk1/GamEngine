#pragma once

/**
 * @file DecalRenderer.h
 * GPU half of the decal renderer: the per-frame decal and grid buffers the
 * forward shading reads (ShadowPass::DecalBinding, DecalGridBinding) and a
 * small cache of decal images (DecalTextureBinding).
 */

#include "Engine/Renderer/Decals/DecalFrame.h"
#include "Engine/Renderer/Textures/Texture2D.h"
#include "Engine/Renderer/Vulkan/buffer.h"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

namespace Engine {
class Registry;
class ShadowPass;
namespace Assets {
class AssetManager;
}

class DecalRenderer final {
  public:
    DecalRenderer() = default;
    ~DecalRenderer();
    DecalRenderer(const DecalRenderer&) = delete;
    DecalRenderer& operator=(const DecalRenderer&) = delete;

    void create(VkPhysicalDevice physicalDevice, VkDevice device, VmaAllocator allocator, VkCommandPool commandPool,
                VkQueue queue, std::uint32_t frameCount);
    void destroy() noexcept;
    [[nodiscard]] bool created() const noexcept {
        return device_ != VK_NULL_HANDLE;
    }

    /**
     * Gathers the scene's decals around @p centre, resolves their images and
     * uploads frame slot @p frame. Call it after that slot's fence, before
     * any command buffer of the frame is recorded: a new or evicted image
     * idles the device first. Returns true when the image table changed and
     * every ShadowPass must be rebound (bind()).
     */
    bool update(const Registry& registry, Assets::AssetManager& assets, std::uint32_t frame, const glm::vec3& centre);

    /** Writes the buffers and images of every frame slot into @p descriptors. */
    void bind(const ShadowPass& descriptors) const;

    /** RendererFrameData.decalGrid for frame slot @p frame. */
    [[nodiscard]] glm::vec4 gridParams(std::uint32_t frame) const noexcept {
        return frame < gridParams_.size() ? gridParams_[frame] : glm::vec4{0.0F};
    }
    /** Decals uploaded by the last update(). */
    [[nodiscard]] std::uint32_t decalCount() const noexcept {
        return lastDecalCount_;
    }

  private:
    std::int32_t resolveTexture(const std::string& path, bool srgb, Assets::AssetManager& assets);

    VkPhysicalDevice physicalDevice_{VK_NULL_HANDLE};
    VkDevice device_{VK_NULL_HANDLE};
    VmaAllocator allocator_{VK_NULL_HANDLE};
    VkCommandPool commandPool_{VK_NULL_HANDLE};
    VkQueue queue_{VK_NULL_HANDLE};
    std::vector<Buffer> decalBuffers_;
    std::vector<Buffer> gridBuffers_;
    std::vector<glm::vec4> gridParams_;

    Texture2D fallback_;
    struct Slot {
        Texture2D texture;
        std::string key;
        std::uint64_t lastUsed{};
    };
    std::array<Slot, Decals::MaxDecalTextures> slots_{};
    std::unordered_map<std::string, std::uint32_t> slotByKey_;
    // Images that failed to load are not retried every frame.
    std::unordered_set<std::string> failedKeys_;
    bool texturesChanged_{false};
    std::uint64_t updateSerial_{};

    std::vector<Decals::DecalInstance> instances_;
    Decals::DecalFrame frame_;
    std::uint32_t lastDecalCount_{};
};
} // namespace Engine
