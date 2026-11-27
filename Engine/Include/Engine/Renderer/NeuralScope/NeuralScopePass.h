#pragma once

/**
 * @file NeuralScopePass.h
 * @brief Reconstructs the sniper-scope (picture-in-picture) image from a cheap
 *        low-resolution scope camera with an in-shader MLP (RXNS-style).
 *
 * Inputs (rendered by the caller with the scope camera's own view/projection,
 * so motion vectors are already in the lens' FOV):
 *   - HDR colour without shadows / volumetrics / post-processing,
 *   - device depth, - TAA-convention velocity (UV).
 * The input images may be allocated at the maximum scale and rendered into
 * the top-left `lowExtent` viewport; the pass follows `lowExtent` per frame,
 * so dynamic resolution never reallocates anything.
 *
 * Output: linear HDR lens image (R16G16B16A16F, SHADER_READ_ONLY_OPTIMAL after
 * record()), ready to be exposed/tonemapped and composited into the scope.
 */

#include "Engine/Renderer/NeuralScope/NeuralScopeWeights.h"
#include "Engine/Renderer/Vulkan/buffer.h"
#include "Engine/Renderer/Vulkan/hdr_buffer.h"

#include <array>
#include <filesystem>
#include <vulkan/vulkan.h>

namespace Engine {
namespace Assets {
class AssetManager;
}

class NeuralScopePass final {
  public:
    struct Inputs {
        VkImageView color = VK_NULL_HANDLE;    ///< SHADER_READ_ONLY_OPTIMAL
        VkImageView depth = VK_NULL_HANDLE;    ///< DEPTH_STENCIL_READ_ONLY_OPTIMAL
        VkImageView velocity = VK_NULL_HANDLE; ///< SHADER_READ_ONLY_OPTIMAL
        VkSampler pointSampler = VK_NULL_HANDLE;
        VkExtent2D allocatedExtent{};          ///< size of the input images
        /** Tonemapper's 1x1 adapted luminance (GENERAL); read when FrameSettings::autoExposure. */
        VkImageView exposure = VK_NULL_HANDLE;
        VkImage exposureImage = VK_NULL_HANDLE;
        VkSampler exposureSampler = VK_NULL_HANDLE;
    };
    struct CreateInfo {
        VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
        VkDevice device = VK_NULL_HANDLE;
        VmaAllocator allocator = VK_NULL_HANDLE;
        VkCommandPool commandPool = VK_NULL_HANDLE; ///< for the one-time weight upload
        VkQueue queue = VK_NULL_HANDLE;
        bool cooperativeVectors = false;            ///< VulkanDevice::supportsCooperativeVectors()
        VkExtent2D lensExtent{};                    ///< output resolution of the scope lens
        Inputs inputs{};
        /** .nsw file; empty selects the network-free upsample. */
        std::filesystem::path weights;
    };
    struct FrameSettings {
        VkExtent2D lowExtent{};          ///< rendered region of the inputs this frame (<= lens)
        float projectionA = 0.0F;        ///< scope camera projection (see temporal_aa.slang)
        float projectionB = 0.0F;
        /** Fixed exposure, or with autoExposure the compensation factor exp2(EV) applied to the
         *  tonemapper's metered exposure (0.18 / adapted luminance), exactly as the tonemap does. */
        float exposure = 1.0F;
        bool autoExposure = false;
        float jitterU = 0.0F, jitterV = 0.0F;
        float jitterDeltaU = 0.0F, jitterDeltaV = 0.0F;
        bool cameraCut = false;          ///< scope raised, teleport, zoom-level switch
        float detailStrength = -1.0F;    ///< < 0: use the weight file's default
    };

    NeuralScopePass() = default;
    ~NeuralScopePass();
    NeuralScopePass(const NeuralScopePass&) = delete;
    NeuralScopePass& operator=(const NeuralScopePass&) = delete;

    void create(const CreateInfo& info, Assets::AssetManager& assets);
    void destroy() noexcept;
    /** Rebinds the cheap-camera inputs after they were recreated (frame must be idle). */
    void setInputs(const Inputs& inputs);
    /** Clears newly created histories; call once before the first record(). */
    void prepareHistory(VkCommandBuffer commandBuffer);
    void record(VkCommandBuffer commandBuffer, const FrameSettings& frame);

    [[nodiscard]] VkImageView outputView() const noexcept {
        return color_[historyIndex_].imageView();
    }
    [[nodiscard]] VkImage outputImage() const noexcept {
        return color_[historyIndex_].image();
    }
    [[nodiscard]] VkExtent2D lensExtent() const noexcept {
        return lensExtent_;
    }
    [[nodiscard]] const Inputs& inputs() const noexcept {
        return inputs_;
    }
    [[nodiscard]] bool created() const noexcept {
        return pipeline_ != VK_NULL_HANDLE;
    }
    [[nodiscard]] bool usesCooperativeVectors() const noexcept {
        return useCoopVec_;
    }
    [[nodiscard]] NeuralScope::Tier tier() const noexcept {
        return tier_;
    }

  private:
    void loadWeights(const CreateInfo& info, Assets::AssetManager& assets);
    void writeDescriptors();

    VkDevice device_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> sets_{};
    std::array<HdrBuffer, 2> color_;
    std::array<HdrBuffer, 2> depth_;
    Buffer weightBuffer_;
    VkExtent2D lensExtent_{};
    Inputs inputs_{};
    std::array<std::uint32_t, NeuralScope::MaxLayers> weightOffsets_{};
    std::array<std::uint32_t, NeuralScope::MaxLayers> biasOffsets_{};
    std::uint32_t weightBytes_ = 0;
    float depthTolerance_ = 0.02F;
    float historyMax_ = 0.95F;
    float detailStrength_ = 1.0F;
    NeuralScope::Tier tier_ = NeuralScope::Tier::Passthrough;
    std::uint32_t historyIndex_ = 0;
    bool useCoopVec_ = false;
    bool initialized_ = false;
    bool historyValid_ = false;
};
} // namespace Engine
