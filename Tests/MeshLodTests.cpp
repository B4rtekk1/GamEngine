#include "Engine/Assets/Gmesh.h"
#include "Engine/Renderer/Culling/MeshletCulling.h"
#include "Engine/Renderer/Geometry/GpuVertex.h"
#include "Engine/Renderer/Geometry/Mesh.h"
#include "Engine/Renderer/Geometry/MeshLod.h"
#include "Engine/Renderer/Geometry/Meshlet.h"

#include <bit>
#include <cmath>
#include <filesystem>
#include <gtest/gtest.h>
#include <cstring>
#include <map>
#include <tuple>
#include <set>
#include <utility>

namespace {
/** Gently curved grid split into several spatial sections. */
Engine::Mesh curvedGrid(const std::uint32_t cells) {
    Engine::Mesh mesh;
    for (std::uint32_t z = 0; z <= cells; ++z)
        for (std::uint32_t x = 0; x <= cells; ++x) {
            const float fx = static_cast<float>(x) / static_cast<float>(cells);
            const float fz = static_cast<float>(z) / static_cast<float>(cells);
            const float height = 0.05F * std::sin(fx * 6.0F) * std::cos(fz * 5.0F);
            mesh.vertices.push_back({.position = {fx * 10.0F, height, fz * 10.0F},
                                     .texCoord = {fx, fz},
                                     .normal = {0.0F, 1.0F, 0.0F}});
        }
    const auto vertex = [cells](const std::uint32_t x, const std::uint32_t z) { return z * (cells + 1U) + x; };
    for (std::uint32_t z = 0; z < cells; ++z)
        for (std::uint32_t x = 0; x < cells; ++x)
            mesh.indices.insert(mesh.indices.end(), {vertex(x, z), vertex(x, z + 1U), vertex(x + 1U, z),
                                                     vertex(x + 1U, z), vertex(x, z + 1U), vertex(x + 1U, z + 1U)});
    mesh.renderSections.push_back({.firstIndex = 0, .indexCount = static_cast<std::uint32_t>(mesh.indices.size())});
    mesh.materials.resize(1);
    mesh.recalculateLocalBounds();
    return mesh;
}

using Edge = std::pair<std::uint32_t, std::uint32_t>;

std::set<Edge> boundaryEdges(const std::vector<std::uint32_t>& indices, const std::uint32_t first,
                             const std::uint32_t count) {
    std::map<Edge, std::uint32_t> uses;
    for (std::uint32_t triangle = first; triangle < first + count; triangle += 3U)
        for (std::uint32_t corner = 0; corner < 3U; ++corner) {
            const std::uint32_t a = indices[triangle + corner];
            const std::uint32_t b = indices[triangle + (corner + 1U) % 3U];
            ++uses[{std::min(a, b), std::max(a, b)}];
        }
    std::set<Edge> result;
    for (const auto& [edge, count] : uses)
        if (count == 1U)
            result.insert(edge);
    return result;
}

Engine::Mesh cookedGrid() {
    Engine::Mesh mesh = curvedGrid(96);
    Engine::subdivide_render_sections(mesh, 8U);
    EXPECT_TRUE(Engine::build_meshlets(mesh));
    return mesh;
}
/** The renderer's upload invariant: meshlet corners mirror the index streams exactly. */
void expectMeshletsMirrorIndices(const Engine::Mesh& mesh, const std::vector<Engine::Mesh::RenderSection>& sections) {
    const auto walk = [&](const std::vector<std::uint32_t>& indices, std::uint32_t firstMeshlet,
                          std::uint32_t meshletCount, std::uint32_t cursor) {
        for (std::uint32_t m = firstMeshlet; m < firstMeshlet + meshletCount; ++m) {
            const Engine::Meshlet& meshlet = mesh.meshlets[m];
            for (std::uint32_t triangle = 0; triangle < meshlet.triangleCount; ++triangle) {
                const std::uint32_t packed = mesh.meshletTriangles[meshlet.triangleOffset + triangle];
                for (std::uint32_t corner = 0; corner < 3U; ++corner)
                    ASSERT_EQ(mesh.meshletVertices[meshlet.vertexOffset + ((packed >> (8U * corner)) & 0xffU)],
                              indices[cursor++]);
            }
        }
    };
    for (const auto& section : sections)
        walk(mesh.indices, section.firstMeshlet, section.meshletCount, section.firstIndex);
    for (const auto& node : mesh.meshletClusters)
        if (Engine::is_meshlet_lod_node(node))
            walk(mesh.lodIndices, node.firstMeshlet, node.meshletCount, node.reserved[1]);
}
} // namespace

TEST(MeshLod, BuildsMonotonicChainsPerSection) {
    Engine::Mesh mesh = cookedGrid();
    ASSERT_GT(mesh.renderSections.size(), 1U);
    const auto baseMeshlets = static_cast<std::uint32_t>(mesh.meshlets.size());
    Engine::MeshLodStats stats;
    ASSERT_TRUE(Engine::build_mesh_lods(mesh, {}, &stats));
    EXPECT_EQ(stats.sections, mesh.renderSections.size());
    EXPECT_EQ(stats.sectionsWithLods, stats.sections);
    EXPECT_GT(stats.levels, stats.sections);
    EXPECT_FALSE(mesh.lodIndices.empty());
    EXPECT_EQ(Engine::lod0_meshlet_count(mesh), baseMeshlets);
    EXPECT_TRUE(Engine::valid_mesh_lods(mesh));

    for (const auto& section : mesh.renderSections) {
        const Engine::MeshletClusterNode& root = mesh.meshletClusters[section.meshletClusterRoot];
        ASSERT_NE(root.reserved[0], 0U);
        std::uint32_t previousIndices = section.indexCount;
        float previousError = 0.0F;
        for (std::uint32_t level = 0; level < root.reserved[1]; ++level) {
            const auto& node = mesh.meshletClusters[root.reserved[0] - 1U + level];
            ASSERT_TRUE(Engine::is_meshlet_lod_node(node));
            EXPECT_EQ(node.reserved[0] & ~Engine::MeshletLodNodeFlag, level + 1U);
            EXPECT_LT(node.reserved[2], previousIndices);
            EXPECT_GT(node.geometricError, previousError);
            previousIndices = node.reserved[2];
            previousError = node.geometricError;
        }
    }
}

TEST(MeshLod, KeepsSectionBordersWatertightAtEveryLevel) {
    Engine::Mesh mesh = cookedGrid();
    ASSERT_TRUE(Engine::build_mesh_lods(mesh));
    for (const auto& section : mesh.renderSections) {
        const auto border = boundaryEdges(mesh.indices, section.firstIndex, section.indexCount);
        const Engine::MeshletClusterNode& root = mesh.meshletClusters[section.meshletClusterRoot];
        for (std::uint32_t level = 0; level < root.reserved[1]; ++level) {
            const auto& node = mesh.meshletClusters[root.reserved[0] - 1U + level];
            EXPECT_EQ(boundaryEdges(mesh.lodIndices, node.reserved[1], node.reserved[2]), border);
        }
    }
}

TEST(MeshLod, LodMeshletsMatchTheirIndexRun) {
    Engine::Mesh mesh = cookedGrid();
    ASSERT_TRUE(Engine::build_mesh_lods(mesh));
    for (const auto& node : mesh.meshletClusters) {
        if (!Engine::is_meshlet_lod_node(node))
            continue;
        std::uint32_t cursor = node.reserved[1];
        for (std::uint32_t m = node.firstMeshlet; m < node.firstMeshlet + node.meshletCount; ++m) {
            const Engine::Meshlet& meshlet = mesh.meshlets[m];
            for (std::uint32_t triangle = 0; triangle < meshlet.triangleCount; ++triangle) {
                const std::uint32_t packed = mesh.meshletTriangles[meshlet.triangleOffset + triangle];
                for (std::uint32_t corner = 0; corner < 3U; ++corner)
                    ASSERT_EQ(mesh.meshletVertices[meshlet.vertexOffset + ((packed >> (8U * corner)) & 0xffU)],
                              mesh.lodIndices[cursor++]);
            }
        }
        EXPECT_EQ(cursor, node.reserved[1] + node.reserved[2]);
    }
}

TEST(MeshLod, GpuPayloadCarriesErrorAndChainLength) {
    Engine::Mesh mesh = cookedGrid();
    ASSERT_TRUE(Engine::build_mesh_lods(mesh));
    std::vector<Engine::Culling::GpuMeshletCluster> clusters;
    ASSERT_TRUE(Engine::Culling::appendMeshletClusterPayload(mesh, 100U, clusters));
    ASSERT_EQ(clusters.size(), mesh.meshletClusters.size());
    const auto& section = mesh.renderSections.front();
    const auto& root = mesh.meshletClusters[section.meshletClusterRoot];
    const std::uint32_t first = root.reserved[0] - 1U;
    EXPECT_EQ(std::bit_cast<std::uint32_t>(clusters[first].cone.z), root.reserved[1]);
    for (std::uint32_t level = 0; level < root.reserved[1]; ++level) {
        const auto& node = mesh.meshletClusters[first + level];
        EXPECT_FLOAT_EQ(clusters[first + level].cone.x, node.geometricError);
        EXPECT_EQ(clusters[first + level].range.y, 0U);
        EXPECT_EQ(clusters[first + level].range.z, 100U + node.firstMeshlet);
        EXPECT_EQ(clusters[first + level].range.w, node.meshletCount);
    }
}

TEST(MeshLod, SurvivesGmeshRoundTrip) {
    const Engine::Mesh source = curvedGrid(96);
    const auto path = std::filesystem::temp_directory_path() / "gamengine_meshlod_roundtrip.gmesh";
    ASSERT_TRUE(Engine::Assets::save_gmesh(path, source));
    const auto loaded = Engine::Assets::load_gmesh(path);
    ASSERT_NE(loaded, nullptr);
    EXPECT_FALSE(loaded->lodIndices.empty());
    EXPECT_TRUE(Engine::valid_mesh_lods(*loaded));
    EXPECT_LT(Engine::lod0_meshlet_count(*loaded), loaded->meshlets.size());
    const auto geometry = Engine::Assets::load_gmesh_geometry(path);
    ASSERT_NE(geometry, nullptr);
    EXPECT_EQ(geometry->lodIndices, loaded->lodIndices);
    EXPECT_EQ(geometry->meshletClusters.size(), loaded->meshletClusters.size());
    std::filesystem::remove(path);
}

TEST(Gmesh, CompressedContainerIsExactForTheGpu) {
    Engine::Mesh source = curvedGrid(96);
    // Non-trivial attributes: tangents, colours and a second UV set.
    for (std::size_t index = 0; index < source.vertices.size(); ++index) {
        auto& vertex = source.vertices[index];
        vertex.tangent = {1.0F, 0.0F, 0.0F, index % 2U == 0U ? 1.0F : -1.0F};
        vertex.color = {0.25F, 0.5F, 1.0F};
        vertex.texCoord1 = {vertex.texCoord.y(), vertex.texCoord.x()};
    }
    const auto path = std::filesystem::temp_directory_path() / "gamengine_v10_roundtrip.gmesh";
    ASSERT_TRUE(Engine::Assets::save_gmesh(path, source));
    const auto loaded = Engine::Assets::load_gmesh(path);
    ASSERT_NE(loaded, nullptr);
    EXPECT_EQ(loaded->vertices.size(), source.vertices.size());

    std::map<std::tuple<float, float, float>, const Engine::Vertex*> byPosition;
    for (const auto& vertex : source.vertices)
        byPosition[{vertex.position.x(), vertex.position.y(), vertex.position.z()}] = &vertex;
    for (const auto& vertex : loaded->vertices) {
        const auto found = byPosition.find({vertex.position.x(), vertex.position.y(), vertex.position.z()});
        ASSERT_NE(found, byPosition.end());
        const Engine::GpuVertex expected = Engine::GpuVertex::pack(*found->second);
        const Engine::GpuVertex actual = Engine::GpuVertex::pack(vertex);
        EXPECT_EQ(std::memcmp(&expected, &actual, sizeof expected), 0);
    }
    expectMeshletsMirrorIndices(*loaded, loaded->renderSections);
    const auto geometry = Engine::Assets::load_gmesh_geometry(path);
    ASSERT_NE(geometry, nullptr);
    expectMeshletsMirrorIndices(*geometry, loaded->renderSections);
    const auto rawBytes = loaded->vertices.size() * sizeof(Engine::Vertex) +
                          (loaded->indices.size() + loaded->lodIndices.size() + loaded->meshletVertices.size() +
                           loaded->meshletTriangles.size()) * sizeof(std::uint32_t);
    EXPECT_LT(std::filesystem::file_size(path) * 2U, rawBytes);
    std::filesystem::remove(path);
}
