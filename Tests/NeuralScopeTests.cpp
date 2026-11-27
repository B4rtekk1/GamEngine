#include "Engine/Renderer/NeuralScope/NeuralScopeWeights.h"

#include <gtest/gtest.h>

#include <cstring>
#include <stdexcept>
#include <vector>

using namespace Engine::NeuralScope;

namespace {
// Writes a file in the layout of Tools/NeuralScope/export_weights.py.
std::vector<std::byte> makeFile(std::uint32_t hidden, std::uint32_t hiddenLayers,
                                std::uint32_t featureVersion = FeatureVersion) {
    const std::uint32_t layerCount = hiddenLayers + 1;
    std::vector<std::uint32_t> table;
    std::vector<std::byte> blob;
    const auto align = [&blob](std::size_t a) { blob.resize((blob.size() + a - 1) / a * a); };
    for (std::uint32_t i = 0; i < layerCount; ++i) {
        const bool last = i + 1 == layerCount;
        const std::uint32_t rows = last ? OutputPadded : hidden;
        const std::uint32_t cols = i == 0 ? InputDim : hidden;
        align(64);
        const auto w = static_cast<std::uint32_t>(blob.size());
        blob.resize(blob.size() + rows * cols * 2, std::byte{0x3c}); // arbitrary FP16 bits
        align(16);
        const auto b = static_cast<std::uint32_t>(blob.size());
        blob.resize(blob.size() + rows * 2);
        table.insert(table.end(), {rows, cols, w, rows * cols * 2, b, rows * 2, last ? 0U : 1U, 0U});
    }
    const std::uint32_t dataOffset = (64 + 32 * layerCount + 63) / 64 * 64;
    std::vector<std::byte> file(dataOffset + blob.size());
    std::memcpy(file.data(), "NSW1", 4);
    const std::uint32_t header[11] = {1, featureVersion, InputDim, hidden, hiddenLayers, OutputDim,
                                      OutputPadded, layerCount, 0, dataOffset,
                                      static_cast<std::uint32_t>(blob.size())};
    std::memcpy(file.data() + 4, header, sizeof(header));
    const float defaults[3] = {0.03F, 0.9F, 0.8F};
    std::memcpy(file.data() + 48, defaults, sizeof(defaults));
    std::memcpy(file.data() + 64, table.data(), table.size() * 4);
    std::memcpy(file.data() + dataOffset, blob.data(), blob.size());
    return file;
}
} // namespace

TEST(NeuralScopeWeights, ParsesExporterLayout) {
    const auto file = makeFile(32, 2);
    const Weights weights = parseWeights(file);
    EXPECT_EQ(weights.hidden, 32U);
    EXPECT_EQ(weights.hiddenLayers, 2U);
    ASSERT_EQ(weights.layers.size(), 3U);
    EXPECT_EQ(weights.layers[0].columns, InputDim);
    EXPECT_EQ(weights.layers[2].rows, OutputPadded);
    EXPECT_TRUE(weights.layers[0].relu);
    EXPECT_FALSE(weights.layers[2].relu);
    EXPECT_FLOAT_EQ(weights.historyMax, 0.9F);
    for (const std::uint32_t offset : weights.rowMajorWeightOffsets)
        EXPECT_EQ(offset % 64, 0U);
    EXPECT_LE(weights.rowMajorBlob.size() / 4, scalarWeightWords(32, 2));
    EXPECT_EQ(variantName(32, 2), "h32_l2");
}

TEST(NeuralScopeWeights, ScalarGroupsharedBudgetFitsEveryTier) {
    for (const auto [hidden, layers] : {std::pair{16U, 2U}, {32U, 2U}, {64U, 2U}, {64U, 3U}}) {
        const auto file = makeFile(hidden, layers);
        EXPECT_LE(parseWeights(file).rowMajorBlob.size() / 4, scalarWeightWords(hidden, layers));
        // 48 KiB is the common maxComputeSharedMemorySize; leave room for the 2.3 KiB colour tile.
        EXPECT_LT(scalarWeightWords(hidden, layers) * 4, 45U * 1024U);
    }
}

TEST(NeuralScopeWeights, RejectsMismatchedFeatureVersion) {
    const auto file = makeFile(32, 2, FeatureVersion + 1);
    EXPECT_THROW((void)parseWeights(file), std::runtime_error);
}

TEST(NeuralScopeWeights, RejectsTruncatedFile) {
    auto file = makeFile(32, 2);
    file.resize(file.size() - 8);
    EXPECT_THROW((void)parseWeights(file), std::runtime_error);
}

TEST(NeuralScopeBudget, LowersScaleBeforeTier) {
    BudgetController budget;
    budget.configure({.budgetMs = 1.0F, .minScale = 0.25F, .maxScale = 0.5F, .scaleStep = 0.05F,
                      .maxTier = Tier::High, .cooldownFrames = 0});
    const auto first = budget.update(1.5F, 0.5F);
    EXPECT_LT(first.scale, 0.5F);
    EXPECT_EQ(first.tier, Tier::Medium);
    BudgetController::Decision d{};
    for (int i = 0; i < 50; ++i)
        d = budget.update(1.5F, 0.5F);
    EXPECT_FLOAT_EQ(d.scale, 0.25F);
    EXPECT_EQ(d.tier, Tier::Passthrough);
}

TEST(NeuralScopeBudget, RaisesTierBeforeScaleAndRespectsCooldown) {
    BudgetController budget;
    budget.configure({.budgetMs = 2.0F, .minScale = 0.25F, .maxScale = 0.6F, .scaleStep = 0.05F,
                      .maxTier = Tier::Ultra, .cooldownFrames = 3});
    const auto up = budget.update(0.2F, 0.2F);
    EXPECT_TRUE(up.changed);
    EXPECT_EQ(up.tier, Tier::High);
    EXPECT_FLOAT_EQ(up.scale, 0.5F);
    for (int i = 0; i < 3; ++i)
        EXPECT_FALSE(budget.update(0.2F, 0.2F).changed);
    EXPECT_EQ(budget.update(0.2F, 0.2F).tier, Tier::Ultra);
}
