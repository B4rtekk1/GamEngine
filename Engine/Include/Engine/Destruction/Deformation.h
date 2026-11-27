#pragma once

/**
 * @file Deformation.h
 * @brief Plastic deformation of meshes: dents, bends and creases (metal).
 *
 * A dent pushes the surface along `direction` with a smooth, compact
 * falloff around `point`; a dent wider than the object bends it as a whole.
 * Dents are pure functions of position, so applying a list of dents to a
 * mesh and fracturing it afterwards gives (up to the flat fracture caps) the
 * same result as fracturing first and denting every piece; the destruction
 * system relies on that to fracture from the undeformed source mesh (stable
 * save hashes) and deform the pieces.
 */

#include "Engine/Renderer/Geometry/Mesh.h"

#include <glm/glm.hpp>

#include <cstdint>
#include <span>

namespace Engine::Destruction {

/** One plastic deformation, in the space the vertices are measured in (fracture space). */
struct Dent final {
    glm::vec3 point{};
    /** Unit direction the material moves. */
    glm::vec3 direction{0.0F, 0.0F, -1.0F};
    /** Radius of influence, metres. */
    float radius{0.1F};
    /** Displacement at the centre, metres. */
    float depth{};

    [[nodiscard]] bool operator==(const Dent&) const = default;
};

/** Displacement of a point by the dents (falloff (1 - (d/r)^2)^2, smooth at the rim). */
[[nodiscard]] glm::vec3 dentDisplacement(const glm::vec3& point, std::span<const Dent> dents);

/**
 * Subdivides triangles (1 -> 4, watertight, attributes interpolated) until
 * no edge is longer than `maxEdge` (measured with `scale` applied) or the
 * next level would exceed `maxTriangles`. A dent needs vertices to move:
 * flat walls and boxes have only their corners. Returns the levels applied.
 */
int tessellate(Mesh& mesh, glm::vec3 scale, float maxEdge, std::size_t maxTriangles);

/**
 * Moves every vertex v to ((v * scale + offset) + displacement - offset) / scale
 * and recomputes the normals of the vertices that moved (area-weighted over
 * the triangles that use them; split vertices keep hard edges). Returns the
 * range of vertices that moved (count 0: none), for partial GPU uploads.
 */
struct DeformedRange final {
    std::uint32_t firstVertex{};
    std::uint32_t vertexCount{};
    float maxDisplacement{};
};
DeformedRange deform(Mesh& mesh, glm::vec3 scale, glm::vec3 offset, std::span<const Dent> dents);

} // namespace Engine::Destruction
