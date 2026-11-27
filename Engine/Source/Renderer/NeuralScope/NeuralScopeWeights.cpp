#include "Engine/Renderer/NeuralScope/NeuralScopeWeights.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace Engine::NeuralScope {
namespace {
constexpr std::size_t HeaderBytes = 64;
constexpr std::size_t LayerBytes = 32;

std::uint32_t readU32(std::span<const std::byte> data, std::size_t offset) {
    std::uint32_t value = 0;
    std::memcpy(&value, data.data() + offset, sizeof(value));
    return value;
}

float readF32(std::span<const std::byte> data, std::size_t offset) {
    float value = 0;
    std::memcpy(&value, data.data() + offset, sizeof(value));
    return value;
}

[[noreturn]] void fail(const std::string& reason) {
    throw std::runtime_error("Invalid neural scope weights: " + reason);
}
} // namespace

Weights parseWeights(const std::span<const std::byte> file) {
    if (file.size() < HeaderBytes || std::memcmp(file.data(), "NSW1", 4) != 0)
        fail("missing NSW1 header");
    if (readU32(file, 4) != 1)
        fail("unsupported file version");
    if (readU32(file, 8) != FeatureVersion)
        fail("feature layout version does not match the shader (retrain/re-export)");
    if (readU32(file, 12) != InputDim || readU32(file, 24) != OutputDim || readU32(file, 28) != OutputPadded)
        fail("unexpected input/output dimensions");
    Weights result;
    result.hidden = readU32(file, 16);
    result.hiddenLayers = readU32(file, 20);
    const std::uint32_t layerCount = readU32(file, 32);
    if (result.hidden == 0 || result.hidden % 16 != 0 || result.hiddenLayers == 0 ||
        layerCount != result.hiddenLayers + 1 || layerCount > MaxLayers)
        fail("unsupported network shape");
    if (readU32(file, 36) != 0)
        fail("only FP16 weights are supported");
    const std::uint32_t dataOffset = readU32(file, 40);
    const std::uint32_t dataBytes = readU32(file, 44);
    if (dataOffset % 64 != 0 || dataOffset < HeaderBytes + LayerBytes * layerCount ||
        std::size_t{dataOffset} + dataBytes > file.size())
        fail("data blob out of range");
    result.depthTolerance = readF32(file, 48);
    result.historyMax = readF32(file, 52);
    result.detailStrength = readF32(file, 56);
    result.rowMajorBlob = file.subspan(dataOffset, dataBytes);

    for (std::uint32_t i = 0; i < layerCount; ++i) {
        const std::size_t at = HeaderBytes + LayerBytes * i;
        Layer layer;
        layer.rows = readU32(file, at);
        layer.columns = readU32(file, at + 4);
        const std::uint32_t weightOffset = readU32(file, at + 8);
        const std::uint32_t weightBytes = readU32(file, at + 12);
        const std::uint32_t biasOffset = readU32(file, at + 16);
        const std::uint32_t biasBytes = readU32(file, at + 20);
        layer.relu = readU32(file, at + 24) == 1;
        const bool last = i + 1 == layerCount;
        const std::uint32_t expectedRows = last ? OutputPadded : result.hidden;
        const std::uint32_t expectedColumns = i == 0 ? InputDim : result.hidden;
        if (layer.rows != expectedRows || layer.columns != expectedColumns || layer.relu == last)
            fail("layer " + std::to_string(i) + " has an unexpected shape or activation");
        if (weightOffset % 64 != 0 || biasOffset % 16 != 0 || weightBytes != layer.rows * layer.columns * 2 ||
            biasBytes != layer.rows * 2 || std::size_t{weightOffset} + weightBytes > dataBytes ||
            std::size_t{biasOffset} + biasBytes > dataBytes)
            fail("layer " + std::to_string(i) + " data out of range");
        // The blob is 64-byte aligned inside the file; FP16 reads are 2-byte aligned.
        const auto* base = reinterpret_cast<const std::uint16_t*>(result.rowMajorBlob.data());
        layer.weights = {base + weightOffset / 2, std::size_t{layer.rows} * layer.columns};
        layer.bias = {base + biasOffset / 2, layer.rows};
        result.rowMajorWeightOffsets.push_back(weightOffset);
        result.rowMajorBiasOffsets.push_back(biasOffset);
        result.layers.push_back(layer);
    }
    return result;
}

std::string variantName(const std::uint32_t hidden, const std::uint32_t hiddenLayers) {
    return "h" + std::to_string(hidden) + "_l" + std::to_string(hiddenLayers);
}

std::uint32_t scalarWeightWords(const std::uint32_t hidden, const std::uint32_t hiddenLayers) noexcept {
    // Keep identical to NS_WEIGHT_WORDS in neural_scope_reconstruct.slang.
    const std::uint32_t layers = hiddenLayers + 1;
    const std::uint32_t halves = InputDim * hidden + (hiddenLayers - 1) * hidden * hidden + hidden * OutputPadded +
                                 hidden * hiddenLayers + OutputPadded;
    return halves / 2 + layers * 24 + 16;
}

void BudgetController::configure(const Config& config) noexcept {
    config_ = config;
    config_.minScale = std::clamp(config_.minScale, 0.05F, 1.0F);
    config_.maxScale = std::clamp(config_.maxScale, config_.minScale, 1.0F);
    scale_ = std::clamp(scale_, config_.minScale, config_.maxScale);
    tier_ = std::min(tier_, config_.maxTier);
    hasSample_ = false;
    cooldown_ = 0;
}

BudgetController::Decision BudgetController::update(const float cheapCameraMs, const float reconstructMs) noexcept {
    const float total = std::max(cheapCameraMs, 0.0F) + std::max(reconstructMs, 0.0F);
    // GPU timings are noisy (clock boosts, other passes overlapping); smooth over ~10 frames.
    smoothedMs_ = hasSample_ ? smoothedMs_ + (total - smoothedMs_) * 0.1F : total;
    hasSample_ = true;
    if (cooldown_ > 0) {
        --cooldown_;
        return {scale_, tier_, false};
    }
    const float previousScale = scale_;
    const Tier previousTier = tier_;
    if (smoothedMs_ > config_.budgetMs * 1.05F) {
        if (scale_ > config_.minScale + 1e-4F)
            scale_ = std::max(config_.minScale, scale_ - config_.scaleStep);
        else if (tier_ != Tier::Passthrough)
            tier_ = static_cast<Tier>(static_cast<int>(tier_) - 1);
    } else if (smoothedMs_ < config_.budgetMs * 0.75F) {
        if (tier_ < config_.maxTier)
            tier_ = static_cast<Tier>(static_cast<int>(tier_) + 1);
        else if (scale_ < config_.maxScale - 1e-4F)
            scale_ = std::min(config_.maxScale, scale_ + config_.scaleStep);
    }
    const bool changed = scale_ != previousScale || tier_ != previousTier;
    if (changed)
        cooldown_ = config_.cooldownFrames;
    return {scale_, tier_, changed};
}

} // namespace Engine::NeuralScope
