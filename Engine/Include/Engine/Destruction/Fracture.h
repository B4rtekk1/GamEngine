#pragma once

#include "Engine/Destruction/MaterialModel.h"
#include "Engine/Destruction/MeshCarve.h"
#include "Engine/Renderer/Geometry/Mesh.h"

#include <glm/glm.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace Engine::Destruction {

/**
 * Settings of a fracture; together with the mesh and its scale they define
 * the pieces exactly (same input, same pieces: saves rely on it).
 *
 * Every pattern partitions the object's bounds into convex cells, cuts the
 * material out of each cell (closed pieces with capped fracture faces that
 * keep the surface's UVs and material) and bonds cells that share a face.
 *
 * Voronoi: `pieces * cellsPerPiece` cells measured with a stretched metric
 * (slabs and wedges, not round blobs). With an impact, a share of the cells
 * crowds around it. Cells then merge into fragments: single small shards at
 * the impact, clusters of `cellsPerPiece` cells (jagged, non-convex) farther away.
 *
 * Radial: wedges between cracks radiating from the impact, cut by rings that
 * grow geometrically outwards (tiny shards at the impact, long blades at the
 * rim); cells beyond the first ring may split along a secondary branching
 * crack. The crack axis is `impactDirection` (default: the thinnest axis,
 * the normal of a pane).
 *
 * Planar: columns along the grain (parallel slab planes across it, denser
 * near the impact), each broken by its own slanted cross-grain cuts:
 * elongated pieces with splintered ends.
 */
struct FractureSettings final {
    FracturePattern pattern = FracturePattern::Voronoi;
    std::uint32_t pieces = 32;
    std::uint32_t seed = 1;
    /** Look of the faces the fracture exposes. */
    InteriorStyle interior{};
    /** Fracture-space point the damage started at; rounded to 5 cm. */
    bool hasImpact = false;
    glm::vec3 impact{};
    /** Radius (m) of the dense, finely shattered zone around the impact. */
    float impactRadius = 0.8F;
    /** Share of the piece budget spent on small shards around the impact. */
    float impactShare = 0.4F;
    /** Cells merged into one fragment away from the impact (1 = convex cells). */
    std::uint32_t cellsPerPiece = 3;
    /** Smallest axis of the cell metric (1 = round cells, 0.4 = flat slabs). */
    float stretch = 0.55F;
    /** Radial: crack axis (fracture space). Zero: the thinnest axis of the bounds. */
    glm::vec3 impactDirection{0.0F};
    std::uint32_t radialRings = 4;
    float branchProbability = 0.45F;
    /** Planar: grain direction (fracture space). Zero: the longest axis of the bounds. */
    glm::vec3 grainAxis{0.0F};
    float splinterTilt = 0.35F;
    float grainElongation = 4.0F;
    /** Per-piece brightness variation of the fracture faces (fraction). */
    float pieceVariation = 0.0F;
};

/** Fills the pattern parameters of `settings` from a material model. */
void applyMaterial(FractureSettings& settings, const MaterialDestructionModel& model);

/** One chunk of a fractured object, in fracture space (the object's local space with its scale applied). */
struct FracturePiece final {
    /** Stable index saves refer to. */
    std::uint32_t index{};
    /** Geometry around `centre`. */
    std::shared_ptr<Mesh> mesh;
    /** Slightly shrunken collision shape; convexCollisionParts holds one convex part per cell. */
    std::shared_ptr<Mesh> hull;
    /** One convex hull around the whole piece: the cheap collision of medium debris. */
    std::shared_ptr<Mesh> simpleHull;
    glm::vec3 centre{};
    /** Centre of mass (fracture space) and volume (m^3). */
    glm::vec3 centreOfMass{};
    float volume{};
    glm::vec3 boundsMin{};
    glm::vec3 boundsMax{};
    /** Voronoi cells merged into this piece. */
    std::uint32_t cells{1};
};

/** Two chunks share a face of `area` m^2. Indices are positions in FractureResult::pieces. */
struct FractureBond final {
    std::uint32_t a{};
    std::uint32_t b{};
    float area{};
};

struct FractureResult final {
    std::vector<FracturePiece> pieces;
    std::vector<FractureBond> bonds;
    /** Identifies mesh + scale + settings: a save made for another fracture must not be applied. */
    std::uint64_t hash{};
    /** The impact actually used (rounded), fracture space. */
    bool hasImpact{};
    glm::vec3 impact{};
    /** Diagnostics. */
    std::uint32_t cellCount{};
    bool convexSource{};
    double milliseconds{};
};

/** Hash of what a fracture depends on. Cheap compared with fracturing. */
[[nodiscard]] std::uint64_t fractureHash(const Mesh& mesh, glm::vec3 scale, const FractureSettings& settings);

/** Splits `mesh` (scaled by `scale`) into pieces with settings.pattern; see FractureSettings. Deterministic. */
[[nodiscard]] FractureResult fracture(const Mesh& mesh, glm::vec3 scale, const FractureSettings& settings);

/** fracture() with the Voronoi pattern whatever settings.pattern says. */
[[nodiscard]] FractureResult fractureVoronoi(const Mesh& mesh, glm::vec3 scale, const FractureSettings& settings);
/** fracture() with the radial pattern. */
[[nodiscard]] FractureResult fractureRadial(const Mesh& mesh, glm::vec3 scale, const FractureSettings& settings);
/** fracture() with the planar pattern. */
[[nodiscard]] FractureResult fracturePlanar(const Mesh& mesh, glm::vec3 scale, const FractureSettings& settings);

/** Axis-aligned box of an authored chunk (Children mode), world space. */
struct ChunkBox final {
    glm::vec3 min{};
    glm::vec3 max{};
};

/**
 * Bonds between authored chunks: boxes that touch (within `tolerance`) along
 * one axis and overlap along the other two; area is that overlap.
 */
[[nodiscard]] std::vector<FractureBond> bondsFromBoxes(std::span<const ChunkBox> boxes, float tolerance = 0.02F);

/** Volume and centre of mass of a closed mesh. */
struct MassProperties final {
    float volume{};
    glm::vec3 centre{};
};
[[nodiscard]] MassProperties massProperties(const Mesh& mesh);

} // namespace Engine::Destruction
