#include "Engine/Renderer/Geometry/MeshLod.h"

#include "Engine/Renderer/Geometry/Mesh.h"
#include "Engine/Renderer/Geometry/Meshlet.h"

#include <meshoptimizer.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace Engine {
namespace {
constexpr std::size_t AttributeCount = 5; // normal xyz, uv xy
// Matches the level loop bound in meshlet_culling.slang.
constexpr std::uint32_t MaxLodLevels = 16U;

/** Bounding sphere around a meshlet range, the same rule as hierarchy leaves. */
[[nodiscard]] MeshletClusterNode lod_node_bounds(const Mesh& mesh, const std::uint32_t first,
                                                 const std::uint32_t count) {
    Vec3 minimum{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                 std::numeric_limits<float>::max()};
    Vec3 maximum{std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                 std::numeric_limits<float>::lowest()};
    for (std::uint32_t index = 0; index < count; ++index) {
        const Meshlet& meshlet = mesh.meshlets[first + index];
        minimum.setX(std::min(minimum.x(), meshlet.center.x() - meshlet.radius));
        minimum.setY(std::min(minimum.y(), meshlet.center.y() - meshlet.radius));
        minimum.setZ(std::min(minimum.z(), meshlet.center.z() - meshlet.radius));
        maximum.setX(std::max(maximum.x(), meshlet.center.x() + meshlet.radius));
        maximum.setY(std::max(maximum.y(), meshlet.center.y() + meshlet.radius));
        maximum.setZ(std::max(maximum.z(), meshlet.center.z() + meshlet.radius));
    }
    MeshletClusterNode node{};
    node.center = (minimum + maximum) * 0.5F;
    for (std::uint32_t index = 0; index < count; ++index) {
        const Meshlet& meshlet = mesh.meshlets[first + index];
        node.radius = std::max(node.radius, (meshlet.center - node.center).length() + meshlet.radius);
    }
    node.firstMeshlet = first;
    node.meshletCount = count;
    return node;
}

[[nodiscard]] bool single_material(const Mesh& mesh, const std::uint32_t firstIndex, const std::uint32_t indexCount) {
    const std::uint32_t material = mesh.vertices[mesh.indices[firstIndex]].materialIndex;
    for (std::uint32_t offset = 1; offset < indexCount; ++offset)
        if (mesh.vertices[mesh.indices[firstIndex + offset]].materialIndex != material)
            return false;
    return true;
}
} // namespace

bool build_mesh_lods(Mesh& mesh, const MeshLodOptions& options, MeshLodStats* const stats) {
    if (mesh.vertices.empty() || mesh.indices.empty() || mesh.meshlets.empty() || mesh.meshletClusters.empty() ||
        !mesh.lodIndices.empty() || options.reductionPerLevel <= 0.0F || options.reductionPerLevel >= 1.0F)
        return false;
    for (const MeshletClusterNode& node : mesh.meshletClusters)
        if (is_meshlet_lod_node(node))
            return false;
    if (mesh.renderSections.empty())
        return true; // Procedural single-range meshes keep full detail.

    // De-interleaved streams for the simplifier, shared by every section.
    // Sparse mode keeps the per-section cost proportional to the section.
    std::vector<float> positions(mesh.vertices.size() * 3U);
    std::vector<float> attributes(mesh.vertices.size() * AttributeCount);
    for (std::size_t vertex = 0; vertex < mesh.vertices.size(); ++vertex) {
        const Vertex& source = mesh.vertices[vertex];
        positions[vertex * 3U + 0U] = source.position.x();
        positions[vertex * 3U + 1U] = source.position.y();
        positions[vertex * 3U + 2U] = source.position.z();
        const glm::vec3 normal = source.normal.native();
        const float length = glm::length(normal);
        const glm::vec3 unit = length > 1.0e-8F ? normal / length : glm::vec3{0.0F};
        attributes[vertex * AttributeCount + 0U] = unit.x;
        attributes[vertex * AttributeCount + 1U] = unit.y;
        attributes[vertex * AttributeCount + 2U] = unit.z;
        attributes[vertex * AttributeCount + 3U] = source.texCoord.x();
        attributes[vertex * AttributeCount + 4U] = source.texCoord.y();
    }
    const float weights[AttributeCount]{options.normalWeight, options.normalWeight, options.normalWeight,
                                        options.uvWeight, options.uvWeight};
    // Locked borders make neighbouring sections stitch at any level mix.
    // Absolute errors let the GPU project them without per-section scale.
    constexpr unsigned SimplifyOptions =
        meshopt_SimplifyLockBorder | meshopt_SimplifySparse | meshopt_SimplifyErrorAbsolute;

    MeshLodStats local{};
    std::vector<MeshletClusterNode> lodNodes;
    struct SectionChain {
        std::uint32_t root{};
        std::uint32_t firstNode{};
        std::uint32_t count{};
    };
    std::vector<SectionChain> chains;
    std::vector<std::uint32_t> current;
    std::vector<std::uint32_t> simplified;

    for (const Mesh::RenderSection& section : mesh.renderSections) {
        ++local.sections;
        local.baseTriangles += section.indexCount / 3U;
        if (section.indexCount < 3U || section.indexCount % 3U != 0U ||
            section.firstIndex > mesh.indices.size() || section.indexCount > mesh.indices.size() - section.firstIndex ||
            section.meshletClusterRoot >= mesh.meshletClusters.size())
            return false;
        if (section.indexCount / 3U <= options.minimumTriangles ||
            !single_material(mesh, section.firstIndex, section.indexCount))
            continue;

        const float sectionRadius = mesh.meshletClusters[section.meshletClusterRoot].radius;
        if (!(sectionRadius > 0.0F))
            continue;
        current.assign(mesh.indices.begin() + section.firstIndex,
                       mesh.indices.begin() + section.firstIndex + section.indexCount);
        float accumulatedError = 0.0F;
        const auto firstNode = static_cast<std::uint32_t>(lodNodes.size());
        std::uint32_t levels = 0;
        const std::uint32_t maxLevels = std::min(options.maxLevels, MaxLodLevels);
        for (std::uint32_t level = 1; level <= maxLevels; ++level) {
            const std::size_t triangles = current.size() / 3U;
            if (triangles <= options.minimumTriangles)
                break;
            const std::size_t targetTriangles =
                std::max<std::size_t>(options.minimumTriangles,
                                      static_cast<std::size_t>(static_cast<float>(triangles) *
                                                               options.reductionPerLevel));
            simplified.resize(current.size());
            float stepError = 0.0F;
            const std::size_t indexCount = meshopt_simplifyWithAttributes(
                simplified.data(), current.data(), current.size(), positions.data(), mesh.vertices.size(),
                sizeof(float) * 3U, attributes.data(), sizeof(float) * AttributeCount, weights, AttributeCount,
                nullptr, targetTriangles * 3U, sectionRadius * options.maxRelativeError, SimplifyOptions,
                &stepError);
            if (indexCount < 3U ||
                static_cast<float>(indexCount) > static_cast<float>(current.size()) * (1.0F - options.minimumReduction))
                break;
            simplified.resize(indexCount);
            // Errors of successive steps add up conservatively; keep the chain
            // strictly increasing so the GPU can stop at the first rejection.
            accumulatedError += std::max(stepError, 0.0F);
            const float previous = lodNodes.size() > firstNode ? lodNodes.back().geometricError : 0.0F;
            accumulatedError = std::max(accumulatedError, std::nextafter(previous, std::numeric_limits<float>::max()));

            if (mesh.lodIndices.size() + indexCount > std::numeric_limits<std::uint32_t>::max() ||
                mesh.meshlets.size() >= std::numeric_limits<std::uint32_t>::max())
                return false;
            const auto firstLodIndex = static_cast<std::uint32_t>(mesh.lodIndices.size());
            const auto firstMeshlet = static_cast<std::uint32_t>(mesh.meshlets.size());
            mesh.lodIndices.insert(mesh.lodIndices.end(), simplified.begin(), simplified.end());
            if (!append_meshlets(mesh, mesh.lodIndices, firstLodIndex, static_cast<std::uint32_t>(indexCount)))
                return false;
            MeshletClusterNode node =
                lod_node_bounds(mesh, firstMeshlet, static_cast<std::uint32_t>(mesh.meshlets.size()) - firstMeshlet);
            node.geometricError = accumulatedError;
            node.reserved[0] = MeshletLodNodeFlag | level;
            node.reserved[1] = firstLodIndex;
            node.reserved[2] = static_cast<std::uint32_t>(indexCount);
            lodNodes.push_back(node);
            ++levels;
            local.lodTriangles += indexCount / 3U;
            // append_meshlets reordered the range; the next step starts from it.
            current.assign(mesh.lodIndices.begin() + firstLodIndex, mesh.lodIndices.end());
        }
        if (levels != 0U) {
            chains.push_back({section.meshletClusterRoot, firstNode, levels});
            ++local.sectionsWithLods;
            local.levels += levels;
        }
    }

    const auto nodeBase = static_cast<std::uint32_t>(mesh.meshletClusters.size());
    if (static_cast<std::uint64_t>(nodeBase) + lodNodes.size() >= MeshletLodNodeFlag)
        return false;
    mesh.meshletClusters.insert(mesh.meshletClusters.end(), lodNodes.begin(), lodNodes.end());
    for (const SectionChain& chain : chains) {
        MeshletClusterNode& root = mesh.meshletClusters[chain.root];
        root.reserved[0] = nodeBase + chain.firstNode + 1U;
        root.reserved[1] = chain.count;
    }
    if (stats != nullptr)
        *stats = local;
    return valid_mesh_lods(mesh);
}

std::uint32_t lod0_meshlet_count(const Mesh& mesh) noexcept {
    auto count = static_cast<std::uint32_t>(mesh.meshlets.size());
    for (const MeshletClusterNode& node : mesh.meshletClusters)
        if (is_meshlet_lod_node(node))
            count = std::min(count, node.firstMeshlet);
    return count;
}

bool valid_mesh_lods(const Mesh& mesh) noexcept {
    const std::uint32_t baseMeshlets = lod0_meshlet_count(mesh);
    for (const MeshletClusterNode& node : mesh.meshletClusters) {
        if (is_meshlet_lod_node(node)) {
            if (node.childCount != 0U || node.meshletCount == 0U || node.firstMeshlet < baseMeshlets ||
                node.firstMeshlet > mesh.meshlets.size() || node.meshletCount > mesh.meshlets.size() - node.firstMeshlet ||
                node.reserved[2] == 0U || node.reserved[2] % 3U != 0U || node.reserved[1] > mesh.lodIndices.size() ||
                node.reserved[2] > mesh.lodIndices.size() - node.reserved[1] || !(node.geometricError >= 0.0F))
                return false;
            continue;
        }
        if (node.reserved[0] == 0U)
            continue;
        const std::uint64_t first = node.reserved[0] - 1U;
        const std::uint32_t count = node.reserved[1];
        if (count == 0U || count > MaxLodLevels || first + count > mesh.meshletClusters.size())
            return false;
        float previous = -1.0F;
        for (std::uint32_t level = 0; level < count; ++level) {
            const MeshletClusterNode& lod = mesh.meshletClusters[static_cast<std::size_t>(first) + level];
            if (!is_meshlet_lod_node(lod) || !(lod.geometricError > previous))
                return false;
            previous = lod.geometricError;
        }
    }
    for (const std::uint32_t index : mesh.lodIndices)
        if (index >= mesh.vertices.size())
            return false;
    return true;
}
} // namespace Engine
