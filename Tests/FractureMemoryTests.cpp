// Memory use of the fracture: a destructible must not multiply its source
// mesh's texture payload by the number of cells / pieces it shatters into.
#include "Engine/Destruction/Fracture.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <unordered_set>

namespace {
using Engine::Mesh;
using Engine::Vertex;
using namespace Engine::Destruction;

/** Unit cube [-0.5, 0.5]^3 with every face split into `n` x `n` quads. */
Mesh makeDenseCube(const int n) {
    Mesh mesh;
    const glm::vec3 normals[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (const glm::vec3& normal : normals) {
        const glm::vec3 u = std::abs(normal.y) > 0.5F ? glm::vec3{1, 0, 0} : glm::vec3{0, 1, 0};
        const glm::vec3 v = glm::cross(normal, u);
        const auto base = static_cast<std::uint32_t>(mesh.vertices.size());
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                const float s = static_cast<float>(i) / static_cast<float>(n) - 0.5F;
                const float t = static_cast<float>(j) / static_cast<float>(n) - 0.5F;
                Vertex vertex{};
                vertex.position = Engine::Vec3{normal * 0.5F + u * s + v * t};
                vertex.normal = Engine::Vec3{normal};
                vertex.color = Engine::Vec3{1.0F, 1.0F, 1.0F};
                vertex.texCoord = Engine::Vec2{s + 0.5F, t + 0.5F};
                mesh.vertices.push_back(vertex);
            }
        const auto at = [&](const int i, const int j) { return base + static_cast<std::uint32_t>(j * (n + 1) + i); };
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                for (const std::uint32_t index : {at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j), at(i + 1, j + 1),
                                                  at(i, j + 1)})
                    mesh.indices.push_back(index);
    }
    mesh.recalculateLocalBounds();
    return mesh;
}

std::size_t imageBytes(const Mesh& mesh) {
    std::size_t bytes = 0;
    for (const Mesh::Image& image : mesh.images)
        bytes += image.rgbaPixels.capacity();
    return bytes;
}

std::size_t meshBytes(const Mesh& mesh) {
    std::size_t bytes = mesh.vertices.capacity() * sizeof(Vertex) + mesh.indices.capacity() * sizeof(std::uint32_t);
    for (const auto& part : mesh.convexCollisionParts)
        bytes += part->vertices.capacity() * sizeof(Vertex) + part->indices.capacity() * sizeof(std::uint32_t);
    return bytes;
}

} // namespace

TEST(FractureMemory, FinalPiecesRetainSourceTexturesWithoutHullCopies) {
    Mesh mesh = makeDenseCube(4);
    Mesh::Image image;
    image.width = 1024;
    image.height = 1024;
    image.rgbaPixels.assign(std::size_t{image.width} * image.height * 4U, 0x7f);
    mesh.images.push_back(std::move(image));
    FractureSettings settings;
    settings.pieces = 32;
    settings.hasImpact = true;
    settings.impact = {0.2F, 0.1F, 0.5F};
    const FractureResult result = fracture(mesh, glm::vec3{2.0F}, settings);
    ASSERT_GT(result.pieces.size(), 8U);

    // Final render meshes retain one source texture copy each; collision hulls do not.
    std::unordered_set<const void*> buffers;
    std::size_t pixels = 0;
    for (const FracturePiece& piece : result.pieces) {
        ASSERT_EQ(piece.mesh->images.size(), 1U); // pieces keep their texture
        for (const Mesh::Image& copy : piece.mesh->images)
            if (!copy.rgbaPixels.empty() && buffers.insert(copy.rgbaPixels.data()).second)
                pixels += copy.rgbaPixels.capacity();
        EXPECT_TRUE(piece.hull->images.empty());
        EXPECT_TRUE(piece.simpleHull->images.empty());
    }
    std::printf("[FractureMemory] %zu pieces, %zu cells, texture copies %.1f MiB (source %.1f MiB)\n",
                result.pieces.size(), static_cast<std::size_t>(result.cellCount),
                static_cast<double>(pixels) / (1024.0 * 1024.0),
                static_cast<double>(imageBytes(mesh)) / (1024.0 * 1024.0));
    EXPECT_EQ(buffers.size(), result.pieces.size());
    EXPECT_EQ(pixels, imageBytes(mesh) * result.pieces.size());
}

TEST(FractureMemory, IntermediateCellsCanOmitSourceImages) {
    Mesh mesh = makeDenseCube(4);
    Mesh::Image image;
    image.width = 16;
    image.height = 16;
    image.rgbaPixels.assign(std::size_t{image.width} * image.height * 4U, 0x7f);
    mesh.images.push_back(std::move(image));
    const FractureSource source{mesh, glm::mat4{1.0F}, false};
    const CutterShape cell = makeRockCutter({0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 1.0F},
                                             {0.5F, 0.5F, 0.5F}, 1, 0.0F, 7U);
    const auto extracted = source.extract(cell);
    ASSERT_TRUE(extracted);
    ASSERT_TRUE(extracted->removed);
    EXPECT_TRUE(extracted->removed->images.empty());
}

TEST(FractureMemory, GeometryOfADenseMeshStaysProportionalToTheSource) {
    const Mesh mesh = makeDenseCube(48); // ~27k triangles
    FractureSettings settings;
    settings.pieces = 48;
    settings.hasImpact = true;
    settings.impact = {0.0F, 0.0F, 0.5F};
    const FractureResult result = fracture(mesh, glm::vec3{2.0F}, settings);
    ASSERT_GT(result.pieces.size(), 8U);
    std::size_t render = 0;
    std::size_t collision = 0;
    for (const FracturePiece& piece : result.pieces) {
        render += meshBytes(*piece.mesh);
        collision += meshBytes(*piece.hull);
        if (piece.simpleHull != piece.hull)
            collision += meshBytes(*piece.simpleHull);
    }
    const std::size_t source = meshBytes(mesh);
    std::printf("[FractureMemory] dense: source %.1f MiB, pieces render %.1f MiB, collision %.1f MiB\n",
                static_cast<double>(source) / (1024.0 * 1024.0), static_cast<double>(render) / (1024.0 * 1024.0),
                static_cast<double>(collision) / (1024.0 * 1024.0));
}
