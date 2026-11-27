#pragma once

/**
 * @file DestructibleComponent.h
 * @brief Marks a static object as a structure built from breakable chunks.
 *
 * When the scene starts simulating, the destruction system splits the
 * object into chunks: either a Voronoi fracture of its own mesh, or its child
 * mesh objects (a wall built from blocks in the editor). Chunks are joined by
 * bonds whose strength follows the material; a chunk breaks off once its
 * health is gone, and anything left without a load path to the ground (or
 * hanging on overloaded bonds) collapses. Broken chunks fall as physics
 * bodies; once they come to rest they stay where they landed, and the
 * structure's damage plus every resting piece is saved with the world state.
 * Material behaviour (densities, fracture patterns, damage propagation,
 * plasticity, debris tiers) lives in Engine/Destruction/MaterialModel.h.
 */

#include <array>
#include <cstdint>

namespace Engine {
// NOLINTBEGIN(readability-magic-numbers)

enum class FractureMode : std::uint8_t {
    /** Split this object's mesh into `pieces` Voronoi cells. */
    Voronoi = 0,
    /** Every child object with a mesh is one chunk (authored building blocks). */
    Children = 1,
};

enum class DestructibleMaterial : std::uint8_t {
    Concrete = 0,
    Brick = 1,
    Wood = 2,
    Metal = 3,
    Glass = 4,
    /** Use the density / toughness / bond strength stored on the component. */
    Custom = 5,
};

/**
 * How the object breaks. Auto lets the material decide (concrete and brick:
 * Voronoi, glass: radial cracks around the impact, wood: planar splinters
 * along the grain, metal: plastic deformation first, then planar tearing).
 */
enum class FracturePatternOverride : std::uint8_t {
    Auto = 0,
    Voronoi = 1,
    Radial = 2,
    Planar = 3,
};

/** Authored settings, serialized with the scene (DESTRUCTIBLE + DESTRUCTIBLE_PATTERN). */
struct DestructibleComponent final {
    FractureMode mode = FractureMode::Voronoi;
    DestructibleMaterial material = DestructibleMaterial::Concrete;
    /** Voronoi cells (Voronoi mode). */
    std::uint32_t pieces = 32;
    /** Fracture pattern; together with the mesh it defines the chunks a save refers to. */
    std::uint32_t seed = 1;
    /** Custom material: kg/m^3. */
    float density = 2400.0F;
    /** Custom material: chunk health per cubic metre (a 0.1 m^3 chunk at 3000 has 300). */
    float toughness = 3000.0F;
    /** Custom material: load a bond carries per square metre of contact, Pa. */
    float bondStrength = 250000.0F;
    /** Chunks touching the bottom of the object rest on the ground and hold the rest up. */
    bool anchorToGround = true;
    /** How close to the bottom (metres) a chunk must reach to count as grounded. */
    float anchorTolerance = 0.05F;
    /** Resting pieces smaller than this (metres, edge of an equal-volume cube) crumble away. */
    float minDebrisSize = 0.08F;
    /** Save damage and resting debris with the world state. */
    bool persistent = true;
    /** Fracture pattern (Voronoi mode); Auto follows the material. */
    FracturePatternOverride pattern = FracturePatternOverride::Auto;
    /**
     * Grain / layer direction in the object's local space (planar fracture:
     * wood splits along it). All zero: the object's longest axis.
     */
    std::array<float, 3> grainAxis{0.0F, 0.0F, 0.0F};
    /**
     * Times a broken-off piece can itself fracture again (hierarchical
     * fracture) before it only crumbles. 0: debris crumbles when destroyed.
     */
    std::uint8_t hierarchyLevels = 1;

    [[nodiscard]] bool operator==(const DestructibleComponent&) const = default;
};

// NOLINTEND(readability-magic-numbers)
} // namespace Engine
