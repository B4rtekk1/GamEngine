#pragma once

/**
 * @file NeuralScopeWeights.h
 * @brief Dependency-free parts of the neural scope: the .nsw weight-file
 *        reader and the frame-budget controller.
 *
 * The .nsw format is produced by Tools/NeuralScope/export_weights.py (the
 * layout is documented there). Matrices are row-major FP16; the renderer
 * converts them to the driver's cooperative-vector layout at load time.
 */

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace Engine::NeuralScope {

/** Must equal NS_FEATURE_VERSION in NeuralScopeCommon.slang and FEATURE_VERSION in config.py. */
inline constexpr std::uint32_t FeatureVersion = 3;
inline constexpr std::uint32_t InputDim = 64;
inline constexpr std::uint32_t OutputDim = 15;
inline constexpr std::uint32_t OutputPadded = 16;
inline constexpr std::uint32_t MaxLayers = 8;

struct Layer {
    std::uint32_t rows = 0;    ///< outputs
    std::uint32_t columns = 0; ///< inputs
    bool relu = false;
    /** Row-major FP16 bits, rows * columns entries. */
    std::span<const std::uint16_t> weights;
    /** FP16 bits, rows entries. */
    std::span<const std::uint16_t> bias;
};

/** A parsed .nsw file. Spans point into the byte buffer passed to parse(). */
struct Weights {
    std::uint32_t hidden = 0;
    std::uint32_t hiddenLayers = 0;
    float depthTolerance = 0.02F;
    float historyMax = 0.95F;
    float detailStrength = 1.0F;
    std::vector<Layer> layers;
    /** The original row-major data blob (scalar fallback uploads it as is). */
    std::span<const std::byte> rowMajorBlob;
    std::vector<std::uint32_t> rowMajorWeightOffsets;
    std::vector<std::uint32_t> rowMajorBiasOffsets;
};

/** Parses and validates a .nsw file; throws std::runtime_error with a reason. */
[[nodiscard]] Weights parseWeights(std::span<const std::byte> file);

/** Shader variant suffix ("h32_l2") of a network shape, matching cmake/Shaders.cmake. */
[[nodiscard]] std::string variantName(std::uint32_t hidden, std::uint32_t hiddenLayers);

/** Groupshared words the scalar shader reserves for a network shape (NS_WEIGHT_WORDS). */
[[nodiscard]] std::uint32_t scalarWeightWords(std::uint32_t hidden, std::uint32_t hiddenLayers) noexcept;

enum class Tier : std::uint8_t {
    Passthrough, ///< no network: TAA-style upsample
    Low,
    Medium,
    High,
    Ultra,
};

/**
 * Adapts the cheap scope camera's resolution scale and the network tier to a
 * GPU time budget (measured with GPU timestamps around the cheap camera and
 * the reconstruction dispatch).
 *
 * Policy: when over budget, first lower the input scale (cost ~ scale^2),
 * then the network tier; when comfortably under budget, first restore the
 * tier (the network is what recovers lighting detail), then the scale.
 * Changes are rate-limited so the history is not invalidated every frame.
 */
class BudgetController final {
  public:
    struct Config {
        float budgetMs = 1.0F;   ///< cheap camera + reconstruction
        float minScale = 0.25F;  ///< cheap camera width / lens width
        float maxScale = 0.6F;
        float scaleStep = 0.05F;
        Tier maxTier = Tier::High; ///< highest tier with a loaded weight file
        std::uint32_t cooldownFrames = 20;
    };
    struct Decision {
        float scale = 0.5F;
        Tier tier = Tier::Medium;
        bool changed = false;
    };

    void configure(const Config& config) noexcept;
    /** Feed one frame of GPU timings; returns the setting for the next frame. */
    Decision update(float cheapCameraMs, float reconstructMs) noexcept;
    [[nodiscard]] Decision current() const noexcept {
        return {scale_, tier_, false};
    }

  private:
    Config config_{};
    float scale_ = 0.5F;
    Tier tier_ = Tier::Medium;
    float smoothedMs_ = 0.0F;
    bool hasSample_ = false;
    std::uint32_t cooldown_ = 0;
};

} // namespace Engine::NeuralScope
