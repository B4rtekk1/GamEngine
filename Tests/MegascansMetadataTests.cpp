#include "Engine/Renderer/Materials/PBRMaterial.h"
#include "MegascansMetadata.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

namespace {
namespace fs = std::filesystem;

class MegascansMetadataTests : public ::testing::Test {
protected:
    void SetUp() override {
        root = fs::temp_directory_path() / "megascans_metadata_tests";
        fs::remove_all(root);
        fs::create_directories(root);
    }
    void TearDown() override { fs::remove_all(root); }

    fs::path write(const std::string& name, const std::string& text) {
        const fs::path file = root / name;
        std::ofstream{file} << text;
        return file;
    }

    fs::path root;
};

TEST_F(MegascansMetadataTests, FindsMetadataByWholeIdToken) {
    const fs::path json = write("xjijdiz.json", "{}");
    write("other.json", "{}");
    const auto found = Engine::Assets::megascans_metadata_file(root / "Rock_Small_xjijdiz_High.fbx");
    ASSERT_TRUE(found.has_value());
    EXPECT_EQ(*found, json);
}

TEST_F(MegascansMetadataTests, IgnoresMetadataWhoseIdIsNotATokenOfTheModel) {
    write("abc.json", "{}");
    EXPECT_FALSE(Engine::Assets::megascans_metadata_file(root / "Rock_xabcx_High.fbx").has_value());
}

TEST_F(MegascansMetadataTests, ReadsTierOneScaleAsMetresAndBiasAsOffset) {
    const fs::path json = write("xjijdiz.json", R"({"displacement_bias_tier1": 0.39058,
        "displacement_scale_tier1": 6.69323})");
    const auto settings = Engine::Assets::megascans_displacement(json);
    ASSERT_TRUE(settings.has_value());
    EXPECT_NEAR(settings->scale, 0.0669323F, 1e-6F);
    EXPECT_NEAR(settings->offset, -0.39058F * 0.0669323F, 1e-6F);
}

TEST_F(MegascansMetadataTests, MissingTierOneFieldsYieldNothing) {
    const fs::path json = write("x.json", R"({"displacement_scale_tier2": 3.0})");
    EXPECT_FALSE(Engine::Assets::megascans_displacement(json).has_value());
}

TEST_F(MegascansMetadataTests, AppliesOnlyToDisplacedMaterialWithoutAuthoredValues) {
    Engine::PBRMaterial displaced{};
    displaced.displacementTexture = 3;
    Engine::PBRMaterial plain{};
    const Engine::Assets::MegascansDisplacement settings{0.05F, -0.02F};

    Engine::Assets::apply_megascans_displacement(displaced, settings);
    EXPECT_FLOAT_EQ(displaced.displacementScale, 0.05F);
    EXPECT_FLOAT_EQ(displaced.displacementOffset, -0.02F);

    Engine::PBRMaterial authored{};
    authored.displacementTexture = 3;
    authored.displacementScale = 0.2F;
    Engine::Assets::apply_megascans_displacement(authored, settings);
    EXPECT_FLOAT_EQ(authored.displacementScale, 0.2F);

    Engine::Assets::apply_megascans_displacement(plain, settings);
    EXPECT_FLOAT_EQ(plain.displacementScale, 0.0F);
}
} // namespace
