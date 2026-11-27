#include "Engine/Destruction/MeshCarve.h"

#include <gtest/gtest.h>

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <span>

namespace {
using Engine::Mesh;
using Engine::Vertex;

/** Unit cube [-0.5, 0.5]^3, 24 vertices, outward counter-clockwise faces. */
Mesh makeCube() {
    Mesh mesh;
    const glm::vec3 normals[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (const glm::vec3& n : normals) {
        const glm::vec3 u = std::abs(n.y) > 0.5F ? glm::vec3{1, 0, 0} : glm::vec3{0, 1, 0};
        const glm::vec3 v = glm::cross(n, u);
        const auto base = static_cast<std::uint32_t>(mesh.vertices.size());
        const glm::vec2 corners[4] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
        for (const glm::vec2& c : corners) {
            Vertex vertex{};
            vertex.position = Engine::Vec3{n * 0.5F + u * (c.x * 0.5F) + v * (c.y * 0.5F)};
            vertex.normal = Engine::Vec3{n};
            vertex.color = Engine::Vec3{1.0F, 1.0F, 1.0F};
            vertex.texCoord = Engine::Vec2{c.x * 0.5F + 0.5F, c.y * 0.5F + 0.5F};
            mesh.vertices.push_back(vertex);
        }
        // u x v = n, so (0,1,2) is counter-clockwise seen from outside.
        for (const std::uint32_t i : {0U, 1U, 2U, 0U, 2U, 3U})
            mesh.indices.push_back(base + i);
    }
    mesh.recalculateLocalBounds();
    return mesh;
}

double volume(const Mesh& mesh, const glm::mat4& world = glm::mat4{1.0F}) {
    double sum = 0.0;
    for (std::size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
        const glm::vec3 a{world * glm::vec4{mesh.vertices[mesh.indices[t]].position.native(), 1.0F}};
        const glm::vec3 b{world * glm::vec4{mesh.vertices[mesh.indices[t + 1]].position.native(), 1.0F}};
        const glm::vec3 c{world * glm::vec4{mesh.vertices[mesh.indices[t + 2]].position.native(), 1.0F}};
        sum += glm::dot(a, glm::cross(b, c));
    }
    return sum / 6.0;
}
} // namespace

TEST(MeshCarve, CubeVolumeIsOne) {
    EXPECT_NEAR(volume(makeCube()), 1.0, 1.0e-5);
}

TEST(MeshCarve, MissingCutterLeavesTheMeshAlone) {
    const auto cutter = Engine::Destruction::makeRockCutter({5, 5, 5}, {0, 0, 1}, glm::vec3{0.1F}, 0, 0.0F, 1);
    EXPECT_FALSE(Engine::Destruction::carveMesh(makeCube(), glm::mat4{1.0F}, cutter, false).has_value());
}

TEST(MeshCarve, CornerChunkIsRemovedAndExtracted) {
    const Mesh cube = makeCube();
    // A rock centred on the (+,+,+) corner takes roughly an eighth of itself.
    const auto cutter = Engine::Destruction::makeRockCutter({0.5F, 0.5F, 0.5F}, {-1, -1, -1}, glm::vec3{0.3F}, 1,
                                                            0.2F, 7);
    const auto result = Engine::Destruction::carveMesh(cube, glm::mat4{1.0F}, cutter, true);
    ASSERT_TRUE(result.has_value());
    ASSERT_TRUE(result->remaining);
    ASSERT_TRUE(result->removed);
    const double left = volume(*result->remaining);
    const double piece = volume(*result->removed);
    EXPECT_LT(left, 0.999);
    EXPECT_GT(piece, 0.001);
    // Closed results: what is left plus the piece is the whole cube.
    EXPECT_NEAR(left + piece, 1.0, 1.0e-3);
    // The piece sits around the corner.
    EXPECT_GT(result->removedOrigin.x, 0.3F);
    EXPECT_GT(result->removedOrigin.y, 0.3F);
    EXPECT_GT(result->removedOrigin.z, 0.3F);
    for (const Vertex& vertex : result->remaining->vertices)
        EXPECT_NEAR(glm::length(vertex.normal.native()), 1.0F, 1.0e-3F);
}

TEST(MeshCarve, BulletHoleInAScaledWallStaysClosed) {
    // A 4 x 3 x 0.3 m wall: carving happens in world space despite the scale.
    const glm::mat4 world = glm::scale(glm::translate(glm::mat4{1.0F}, {2, 1.5F, 0}), {4.0F, 3.0F, 0.3F});
    const Mesh wall = makeCube();
    Mesh current = wall;
    for (int shot = 0; shot < 12; ++shot) {
        const glm::vec3 hit{1.6F + 0.07F * static_cast<float>(shot), 1.5F, 0.15F};
        const auto cutter = Engine::Destruction::makeRockCutter(hit + glm::vec3{0, 0, -0.015F}, {0, 0, -1},
                                                                {0.02F, 0.02F, 0.045F}, 0, 0.3F,
                                                                static_cast<std::uint32_t>(shot));
        const auto result = Engine::Destruction::carveMesh(current, world, cutter, false);
        ASSERT_TRUE(result.has_value()) << "shot " << shot;
        current = *result->remaining;
    }
    const double before = volume(wall, world);
    const double after = volume(current, world);
    EXPECT_LT(after, before);
    // Twelve craters of a few cm^3 each.
    EXPECT_GT(after, before - 12.0 * 4.0e-4);
    EXPECT_LT(current.indices.size(), 12U * 3U * 400U);
}

TEST(MeshCarve, CraterCutterIsClosedAndOutward) {
    const auto crater = Engine::Destruction::makeCraterCutter({0, 0, 0}, {0, 0, -1}, 0.03F, 0.015F, 0.005F, 0.05F,
                                                             0.01F, 11, 0.45F, 1.1F, 0.9F, 0.2F, 3);
    ASSERT_EQ(crater.positions.size() % 3, 0U);
    EXPECT_EQ(crater.shade.size(), crater.positions.size() / 3);
    double volume = 0.0;
    for (std::size_t i = 0; i + 2 < crater.positions.size(); i += 3)
        volume += glm::dot(crater.positions[i], glm::cross(crater.positions[i + 1], crater.positions[i + 2]));
    // Positive: counter-clockwise from outside, as the CSG requires.
    EXPECT_GT(volume / 6.0, 0.0);
}

TEST(MeshCarve, DeltaReplacesOnlyTheNeighbourhood) {
    // A 4 x 3 x 0.3 m wall, hit on its +z face.
    const glm::mat4 world = glm::scale(glm::mat4{1.0F}, {4.0F, 3.0F, 0.3F});
    const Mesh wall = makeCube();
    const Engine::Destruction::CarveStep step{
        Engine::Destruction::makeCraterCutter({0.3F, 0.2F, 0.15F}, {0, 0, -1}, 0.03F, 0.015F, 0.005F, 0.05F, 0.01F,
                                              11, 0.45F, 1.1F, 0.9F, 0.2F, 5),
        {}, glm::vec3{0, 0, 1}, glm::vec3{0.3F, 0.2F, 0.15F}};
    const auto delta =
        Engine::Destruction::carveTriangles(wall, world, std::span<const Engine::Destruction::CarveStep>{&step, 1}, false);
    ASSERT_TRUE(delta.has_value());
    // Only the +z face (two triangles) is near the crater.
    EXPECT_LE(delta->removedTriangles.size(), 2U);
    EXPECT_EQ(delta->addedTriangles.size() % 3, 0U);
    // The face is rebuilt around a crater: bounded, not the whole wall.
    EXPECT_LT(delta->addedTriangles.size() / 3, 600U);
    // The crater's inside is shaded darker towards the channel.
    float darkest = 1.0F;
    for (const Vertex& vertex : delta->addedTriangles)
        darkest = std::min(darkest, vertex.color.x());
    EXPECT_LT(darkest, 0.5F);
}
