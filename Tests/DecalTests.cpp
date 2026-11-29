#include "Engine/ECS/Components/DecalComponent.h"
#include "Engine/ECS/Components/ThermalSignatureComponent.h"
#include "Engine/Renderer/Decals/DecalFrame.h"

#include <cmath>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>
#include <vector>

namespace {
// TransformComponent::matrix() rotation: Rx * Ry * Rz (degrees).
glm::mat3 eulerMatrix(const Engine::Vec3& degrees) {
    glm::mat4 m{1.0F};
    m = glm::rotate(m, glm::radians(degrees.x()), glm::vec3{1, 0, 0});
    m = glm::rotate(m, glm::radians(degrees.y()), glm::vec3{0, 1, 0});
    m = glm::rotate(m, glm::radians(degrees.z()), glm::vec3{0, 0, 1});
    return glm::mat3{m};
}

Engine::Decals::DecalInstance instanceAt(const glm::vec3& position, const glm::vec3& size,
                                         const Engine::DecalComponent& decal) {
    Engine::Decals::DecalInstance instance;
    instance.world = glm::scale(glm::translate(glm::mat4{1.0F}, position), size);
    instance.decal = &decal;
    return instance;
}

// Decal indices the grid lists for the cell containing world XZ `point`.
std::vector<std::uint32_t> cellDecals(const Engine::Decals::DecalFrame& frame, const glm::vec2& point) {
    const glm::vec2 cell = glm::floor((point - glm::vec2{frame.gridParams}) / frame.gridParams.z);
    const auto axis = static_cast<std::uint32_t>(frame.gridParams.w);
    const std::uint32_t index = static_cast<std::uint32_t>(cell.y) * axis + static_cast<std::uint32_t>(cell.x);
    const std::uint32_t offset = frame.grid[index * 2U];
    const std::uint32_t count = frame.grid[index * 2U + 1U];
    return {frame.grid.begin() + axis * axis * 2U + offset, frame.grid.begin() + axis * axis * 2U + offset + count};
}
} // namespace

TEST(DecalComponent, RotationFromNormalPointsLocalYAlongNormal) {
    for (const glm::vec3 normal : {glm::vec3{0, 1, 0}, glm::vec3{0, -1, 0}, glm::vec3{1, 0, 0}, glm::vec3{0, 0, -1},
                                   glm::normalize(glm::vec3{0.3F, -0.4F, 0.8F}), glm::vec3{1, 0, 0}}) {
        for (const float spin : {0.0F, 37.0F, 90.0F}) {
            const glm::mat3 rotation = eulerMatrix(Engine::decalRotationFromNormal(Engine::Vec3{normal}, spin));
            const glm::vec3 y = rotation[1];
            EXPECT_NEAR(glm::dot(y, normal), 1.0F, 1.0e-4F) << normal.x << ' ' << normal.y << ' ' << normal.z;
        }
    }
}

TEST(DecalFrame, PacksInverseTransformAndChannels) {
    Engine::DecalComponent decal;
    decal.shape = Engine::DecalShape::Scorch;
    decal.channels = Engine::DecalChannelAlbedo;
    const auto instance = instanceAt({10.0F, 0.0F, -4.0F}, {2.0F, 1.0F, 4.0F}, decal);
    Engine::Decals::GpuDecal record;
    ASSERT_TRUE(Engine::Decals::packDecal(instance, record));
    // The box corner (+0.5, 0, +0.5) in local space.
    const glm::vec4 world{11.0F, 0.0F, -2.0F, 1.0F};
    EXPECT_NEAR(glm::dot(record.worldToDecal[0], world), 0.5F, 1.0e-5F);
    EXPECT_NEAR(glm::dot(record.worldToDecal[1], world), 0.0F, 1.0e-5F);
    EXPECT_NEAR(glm::dot(record.worldToDecal[2], world), 0.5F, 1.0e-5F);
    EXPECT_EQ(record.textures.z, static_cast<int>(Engine::DecalShape::Scorch));
    EXPECT_EQ(record.textures.w, static_cast<int>(Engine::DecalChannelAlbedo));
    EXPECT_NEAR(record.projection.y, 1.0F, 1.0e-6F);

    auto flat = instance;
    flat.world = glm::scale(glm::mat4{1.0F}, glm::vec3{1.0F, 0.0F, 1.0F});
    EXPECT_FALSE(Engine::Decals::packDecal(flat, record));
}

TEST(DecalFrame, BinsDecalsIntoTheCellsTheyOverlapInPaintOrder) {
    Engine::DecalComponent under;
    under.sortOrder = 5;
    Engine::DecalComponent over;
    over.sortOrder = -1;
    Engine::DecalComponent hidden;
    hidden.enabled = false;
    const std::vector<Engine::Decals::DecalInstance> instances{
        instanceAt({1.0F, 0.0F, 1.0F}, {1.0F, 1.0F, 1.0F}, under),
        instanceAt({1.2F, 0.0F, 1.1F}, {1.0F, 1.0F, 1.0F}, over),
        instanceAt({1.0F, 0.0F, 1.0F}, {1.0F, 1.0F, 1.0F}, hidden),
        // Far outside the 256 m grid.
        instanceAt({5000.0F, 0.0F, 0.0F}, {1.0F, 1.0F, 1.0F}, under),
    };
    Engine::Decals::DecalFrame frame;
    Engine::Decals::buildDecalFrame(instances, glm::vec3{0.0F}, frame);
    ASSERT_EQ(frame.decals.size(), 2U);
    EXPECT_EQ(frame.culledDecals, 1U);
    EXPECT_EQ(frame.gridParams.w, static_cast<float>(Engine::Decals::GridCellsPerAxis));
    // Lower sortOrder first: `over` (-1) is index 0, painted before `under`.
    EXPECT_NEAR(frame.decals[0].worldToDecal[0].w, -1.2F, 1.0e-5F);
    const auto listed = cellDecals(frame, {1.0F, 1.0F});
    ASSERT_EQ(listed.size(), 2U);
    EXPECT_EQ(listed[0], 0U);
    EXPECT_EQ(listed[1], 1U);
    EXPECT_TRUE(cellDecals(frame, {60.0F, 60.0F}).empty());
}

TEST(DecalFrame, LargeDecalCoversEveryCellItOverlaps) {
    Engine::DecalComponent decal;
    const std::vector<Engine::Decals::DecalInstance> instances{
        instanceAt({0.0F, 0.0F, 0.0F}, {20.0F, 2.0F, 20.0F}, decal)};
    Engine::Decals::DecalFrame frame;
    Engine::Decals::buildDecalFrame(instances, glm::vec3{0.0F}, frame);
    ASSERT_EQ(frame.decals.size(), 1U);
    for (const glm::vec2 point : {glm::vec2{-9.5F, -9.5F}, glm::vec2{9.5F, 9.5F}, glm::vec2{0.0F, 0.0F}})
        EXPECT_EQ(cellDecals(frame, point).size(), 1U);
    EXPECT_TRUE(cellDecals(frame, {14.0F, 0.0F}).empty());
}

TEST(DecalFrame, EmptySceneDisablesTheGrid) {
    Engine::Decals::DecalFrame frame;
    Engine::Decals::buildDecalFrame({}, glm::vec3{0.0F}, frame);
    EXPECT_TRUE(frame.decals.empty());
    EXPECT_EQ(frame.gridParams.w, 0.0F);
}

TEST(ThermalSignatureComponent, EncodesKelvinAndWeight) {
    Engine::ThermalSignatureComponent thermal;
    thermal.temperature = 37.0F;
    thermal.intensity = 0.5F;
    const float encoded = thermal.encoded();
    const float thousands = std::floor(encoded / 1000.0F);
    EXPECT_NEAR(encoded - thousands * 1000.0F - 273.15F, 37.0F, 0.1F);
    EXPECT_NEAR(thousands / 1000.0F, 0.5F, 1.0e-3F);
    thermal.enabled = false;
    EXPECT_EQ(thermal.encoded(), 0.0F);
}
