#pragma once

#include "Engine/Renderer/Geometry/Mesh.h"

#include <glm/glm.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace Engine::Destruction {

/**
 * Closed triangle soup in world space used as a cutting tool. Triangles are
 * counter-clockwise when seen from outside, three positions per triangle.
 */
struct CutterShape final {
    std::vector<glm::vec3> positions;
    /** Optional brightness per triangle of the faces it exposes (1 when empty). */
    std::vector<float> shade;
};

/**
 * Irregular rock: an icosphere (0..2 subdivisions) whose vertices are pushed
 * in or out at random by up to `jitter` (fraction of the radius), then
 * stretched by `radii` along a basis whose z axis is `axisZ`. It stays closed,
 * so it cuts cleanly.
 */
[[nodiscard]] CutterShape makeRockCutter(glm::vec3 centre, glm::vec3 axisZ, glm::vec3 radii, int subdivisions,
                                         float jitter, std::uint32_t seed);

/**
 * Bullet impact: a wide, shallow, ragged spall cone (what a round knocks out
 * of concrete) narrowing into the channel the round drilled. `axis` points
 * into the material; `rimLift` of the shape sits outside the surface so the
 * rim cuts cleanly. Faces are shaded rim -> inner -> core from the outside in.
 */
[[nodiscard]] CutterShape makeCraterCutter(glm::vec3 surfacePoint, glm::vec3 axis, float radius, float spallDepth,
                                           float channelRadius, float channelDepth, float rimLift, int sides,
                                           float jitter, float rimShade, float innerShade, float coreShade,
                                           std::uint32_t seed);

/** How the freshly exposed inside of the material looks. */
struct InteriorStyle final {
    /** Multiplies the surface vertex colour (times the cutter's per-face shade). */
    float tint = 1.0F;
    /** Random per-vertex brightness variation (fraction), reads as grain and aggregate. */
    float grain = 0.22F;
    /** Baked cavity occlusion: exposed faces darken with depth below the original surface. */
    float occlusionDepth = 0.025F;
    float occlusionStrength = 0.6F;
};

struct CarveOutput final {
    /** The target with the cutter removed, in the target's local space. */
    std::shared_ptr<Mesh> remaining;
    /** The removed material (target ∩ cutter) around `removedOrigin`, world-aligned; may be null. */
    std::shared_ptr<Mesh> removed;
    glm::vec3 removedOrigin{};
};

/** One cutter of a multi-cutter carve, with the look of the faces it exposes. */
struct CarveStep final {
    CutterShape cutter;
    InteriorStyle style{};
    /** Optional original surface; cavity occlusion is measured from this plane. */
    std::optional<glm::vec3> surfaceNormal;
    glm::vec3 surfacePoint{};
};

/**
 * Result of carveTriangles(): which triangles of the source were replaced and
 * the triangles (three local-space vertices each) that replace them,
 * including the source surface around the craters.
 */
struct CarveDelta final {
    std::vector<std::uint32_t> removedTriangles;
    std::vector<Vertex> addedTriangles;
    std::shared_ptr<Mesh> removed;
    glm::vec3 removedOrigin{};
};

/**
 * Subtracts every step's cutter from `source` in one pass and returns only
 * the change, so the cost depends on the neighbourhood, not on the mesh.
 * Degenerate triangles of the source are ignored (free soup slots).
 * With `extractRemoved` the piece the first cutter takes is returned too.
 */
[[nodiscard]] std::optional<CarveDelta> carveTriangles(const Mesh& source, const glm::mat4& world,
                                                       std::span<const CarveStep> steps, bool extractRemoved);

/** Rejects carves whose neighbourhood is larger than this many triangles. */
inline constexpr std::size_t MaxLocalCarveTriangles = 4000;

/**
 * Subtracts `cutter` from `source`, whose local-to-world transform is `world`.
 * Only triangles near the cutter take part (BSP CSG on that neighbourhood),
 * so the cost does not depend on the size of the whole mesh. Returns nothing
 * when the cutter misses the surface or the neighbourhood is too dense.
 * With `extractRemoved` the cut-out piece is returned as well.
 */
[[nodiscard]] std::optional<CarveOutput> carveMesh(const Mesh& source, const glm::mat4& world,
                                                   const CutterShape& cutter, bool extractRemoved,
                                                   const InteriorStyle& style = {});

/**
 * The material of `source` (local-to-world `world`) inside the closed convex
 * `cell` (world space): a fracture piece. Its faces on the cell boundary are
 * fresh material styled by `style`. The mesh is world-aligned around
 * `removedOrigin` (CarveOutput::removed); `remaining` stays null. A cell that
 * lies wholly inside the material (no surface crosses it) comes back as the
 * full cell. Returns nothing when the cell holds no material.
 */
[[nodiscard]] std::optional<CarveOutput> extractConvexPiece(const Mesh& source, const glm::mat4& world,
                                                            const CutterShape& cell, const InteriorStyle& style = {});

/** Groups triangles by material into render sections and refreshes bounds (after editing a piece mesh). */
void finalizePieceMesh(Mesh& mesh, bool needsSections);

/**
 * A mesh prepared once for cutting into many convex cells (a fracture):
 * triangles in world space with their bounds, and whether the mesh is
 * convex. Convex meshes (walls, slabs, pillars) take a fast path, plane
 * clipping with caps, instead of BSP CSG. Thread-safe for concurrent reads.
 */
class FractureSource final {
  public:
    FractureSource(const Mesh& source, const glm::mat4& world, bool keepImages = true);
    ~FractureSource();
    FractureSource(const FractureSource&) = delete;
    FractureSource& operator=(const FractureSource&) = delete;

    [[nodiscard]] bool convex() const noexcept;
    /** Is the point inside the material (ray parity; exact for convex meshes)? */
    [[nodiscard]] bool contains(const glm::vec3& point) const;
    /** Same as extractConvexPiece() for this mesh. */
    [[nodiscard]] std::optional<CarveOutput> extract(const CutterShape& cell, const InteriorStyle& style = {}) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace Engine::Destruction
