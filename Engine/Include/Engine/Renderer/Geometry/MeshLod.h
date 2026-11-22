#pragma once

#include <cstdint>

/**
 * @file MeshLod.h
 * @brief Automatic, crack-free LOD chains for cooked meshes.
 *
 * Every render section (imported sections are split into spatially local
 * chunks of ~32 meshlets by subdivide_render_sections) receives its own chain
 * of progressively simplified levels. Section boundaries are locked during
 * simplification, therefore any mix of levels across neighbouring sections
 * stays watertight and the GPU can pick a level per instance and per section
 * without any CPU involvement.
 *
 * Level selection runs in meshlet_culling.slang, the compute stage that feeds
 * both the mesh-shader and the indexed meshlet path: a section draws the
 * coarsest level whose projected geometric error stays below
 * RenderFeatures::meshLodErrorPixels. Coarse levels are ordinary meshlets in
 * the shared payload, so culling, the visibility buffer and both raster paths
 * consume them unchanged.
 */

namespace Engine {
class Mesh;

struct MeshLodOptions final {
    /// Target triangle ratio of each level relative to the previous one.
    float reductionPerLevel{0.5F};
    /// A level that removes less than this fraction of its input is not stored
    /// (the chain stops; usually the locked section border dominates then).
    float minimumReduction{0.15F};
    /// Upper bound for the number of coarser levels per section.
    std::uint32_t maxLevels{8U};
    /// Sections at or below this triangle count stop simplifying.
    std::uint32_t minimumTriangles{32U};
    /// Largest permitted per-step error relative to the section radius.
    float maxRelativeError{0.25F};
    /// Simplifier weight of the vertex normal relative to position.
    float normalWeight{0.5F};
    /// Simplifier weight of the primary texture coordinate.
    float uvWeight{0.5F};
};

struct MeshLodStats final {
    std::uint32_t sections{};
    std::uint32_t sectionsWithLods{};
    std::uint32_t levels{};
    std::uint64_t baseTriangles{};
    std::uint64_t lodTriangles{};
};

/**
 * Appends LOD levels for every render section of a mesh whose base meshlets
 * and cluster hierarchy were just built (build_meshlets). Existing LOD data
 * must not be present. Sections the simplifier cannot reduce keep no chain.
 * Returns false only for inconsistent input.
 */
[[nodiscard]] bool build_mesh_lods(Mesh& mesh, const MeshLodOptions& options = {}, MeshLodStats* stats = nullptr);

/** Number of leading meshlets that belong to the full-detail level. */
[[nodiscard]] std::uint32_t lod0_meshlet_count(const Mesh& mesh) noexcept;

/** Validates LOD nodes, root links and their meshlet / lodIndices ranges. */
[[nodiscard]] bool valid_mesh_lods(const Mesh& mesh) noexcept;
} // namespace Engine
