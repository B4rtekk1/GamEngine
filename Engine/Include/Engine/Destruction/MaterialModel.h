#pragma once

/**
 * @file MaterialModel.h
 * @brief Material-specific destruction behaviour as data.
 *
 * Every behaviour difference between concrete, wood, glass and metal is a
 * parameter here: the fracture pattern and its density, how far damage
 * spreads through the bonds, whether the material deforms plastically
 * before it tears, how its debris is simulated, and how fresh fracture
 * surfaces look. The destruction code never branches on the material enum;
 * it reads the model. DestructibleMaterial::Custom takes the bulk values
 * (density, toughness, bond strength) from the component.
 *
 * Units: health and damage energy are "absorbed energy" units (J for
 * gameplay purposes); toughness is health per cubic metre of material.
 */

#include "Engine/ECS/Components/DestructibleComponent.h"

#include <cstdint>

namespace Engine::Destruction {

enum class FracturePattern : std::uint8_t {
    /** Irregular cells (stretched metric) clustered into jagged chunks: concrete, brick, stone. */
    Voronoi = 0,
    /** Wedges and rings around the impact with branching cracks: glass, ceramics, ice. */
    Radial = 1,
    /** Slabs and splinters split along a grain or layer direction: wood, laminates, sheet metal tears. */
    Planar = 2,
};

/** Shape family of purely visual impact fragments (DebrisManager). */
enum class DebrisShape : std::uint8_t {
    Rock = 0,
    Shard = 1,
    Splinter = 2,
    Flake = 3,
};

// NOLINTBEGIN(readability-magic-numbers)
struct MaterialDestructionModel final {
    // --- Bulk -------------------------------------------------------------
    float density = 2400.0F;      ///< kg/m^3
    float toughness = 3000.0F;    ///< health per m^3
    float bondStrength = 250000.0F; ///< Pa: load a bond carries per m^2 of contact

    // --- Fracture ---------------------------------------------------------
    FracturePattern pattern = FracturePattern::Voronoi;
    /** Radius (m) of the finely broken zone around the first impact. */
    float impactRadius = 0.8F;
    /** Share of the piece budget spent in that zone. */
    float impactShare = 0.4F;
    /** Voronoi: cells merged into one chunk away from the impact (jagged, non-convex chunks). */
    std::uint32_t cellsPerPiece = 3;
    /** Voronoi: smallest axis of the cell metric (1 round cells, 0.4 slabs). */
    float stretch = 0.55F;
    /** Radial: rings of cracks around the impact. */
    std::uint32_t radialRings = 4;
    /** Radial: chance a cell beyond the first ring is split by a secondary, branching crack. */
    float branchProbability = 0.45F;
    /** Planar: largest tilt (radians) of cross-grain breaks: angled, splintered ends. */
    float splinterTilt = 0.35F;
    /** Planar: how much longer pieces are along the grain than across it. */
    float grainElongation = 4.0F;

    // --- Damage -------------------------------------------------------------
    /** Share of the damage a chunk takes that spreads to each bonded neighbour per hop. */
    float propagation = 0.25F;
    /** Bond hops damage spreads over. */
    int propagationDepth = 2;
    /** Damage spreads preferentially along the grain (0 isotropic, 1 only along it). */
    float grainPropagation = 0.0F;
    /** Multipliers per damage type (projectile, explosion, melee, continuous). */
    float projectileFactor = 1.0F;
    float explosionFactor = 1.0F;
    float meleeFactor = 1.0F;
    float continuousFactor = 1.0F;

    // --- Plasticity -----------------------------------------------------------
    /** Deforms (dents, bends) under damage instead of fracturing at once. */
    bool plastic = false;
    /** Dent depth (m) per unit of damage energy on a 1 m^2 footprint. */
    float plasticity = 0.0F;
    /** Deepest dent a single event can make (m). */
    float maxDentDepth = 0.0F;
    /** Accumulated dent depth, relative to the object's thickness, at which it tears. */
    float tearStrain = 0.0F;

    // --- Hierarchy ------------------------------------------------------------
    /** Pieces a broken-off chunk splits into when it is destroyed again. */
    std::uint32_t subPieces = 6;
    /** Chunks smaller than this (m^3) only crumble. */
    float minSubFractureVolume = 0.004F;

    // --- Debris simulation tiers -------------------------------------------
    /** At least this big (m^3): full rigid body with compound convex collision. */
    float largeDebrisVolume = 0.05F;
    /**
     * Smaller than this: no physics body; a lightweight particle simulation
     * moves it. In between: a rigid body with one simplified convex hull.
     */
    float smallDebrisVolume = 0.0015F;

    // --- Look ---------------------------------------------------------------
    float interiorTint = 1.12F;   ///< fresh fracture faces relative to the surface
    float interiorGrain = 0.22F;  ///< per-vertex brightness noise on fresh faces
    /** Per-piece brightness variation (fraction): pieces do not all look alike. */
    float pieceVariation = 0.06F;
    DebrisShape debrisShape = DebrisShape::Rock;
    /** Visual fragments thrown out of every hit. */
    int fragmentsPerHit = 6;
    float fragmentSizeMin = 0.004F;
    float fragmentSizeMax = 0.02F;
};

/** The preset of a material (Custom: the concrete preset). */
[[nodiscard]] constexpr MaterialDestructionModel materialPreset(const DestructibleMaterial material) noexcept {
    MaterialDestructionModel m;
    switch (material) {
    case DestructibleMaterial::Concrete:
    case DestructibleMaterial::Custom:
        break;
    case DestructibleMaterial::Brick:
        m.density = 1900.0F;
        m.toughness = 2200.0F;
        m.bondStrength = 160000.0F;
        m.cellsPerPiece = 2;
        m.stretch = 0.45F;
        m.interiorTint = 1.05F;
        m.interiorGrain = 0.3F;
        m.propagation = 0.3F;
        break;
    case DestructibleMaterial::Wood:
        m.density = 650.0F;
        m.toughness = 1600.0F;
        m.bondStrength = 120000.0F;
        m.pattern = FracturePattern::Planar;
        m.impactRadius = 0.35F;
        m.impactShare = 0.35F;
        m.propagation = 0.18F;
        m.propagationDepth = 2;
        m.grainPropagation = 0.85F;
        m.explosionFactor = 0.8F;
        m.meleeFactor = 1.4F;
        m.interiorTint = 1.25F;
        m.interiorGrain = 0.12F;
        m.pieceVariation = 0.1F;
        m.debrisShape = DebrisShape::Splinter;
        m.fragmentsPerHit = 5;
        m.fragmentSizeMin = 0.01F;
        m.fragmentSizeMax = 0.06F;
        m.subPieces = 4;
        break;
    case DestructibleMaterial::Metal:
        m.density = 7800.0F;
        m.toughness = 12000.0F;
        m.bondStrength = 900000.0F;
        m.pattern = FracturePattern::Planar;
        m.impactRadius = 0.25F;
        m.impactShare = 0.2F;
        m.splinterTilt = 0.6F;
        m.grainElongation = 2.0F;
        m.propagation = 0.05F;
        m.propagationDepth = 1;
        m.projectileFactor = 0.5F;
        m.plastic = true;
        m.plasticity = 4.0e-4F;
        m.maxDentDepth = 0.08F;
        m.tearStrain = 0.9F;
        m.interiorTint = 1.0F;
        m.interiorGrain = 0.05F;
        m.pieceVariation = 0.02F;
        m.debrisShape = DebrisShape::Flake;
        m.fragmentsPerHit = 3;
        m.fragmentSizeMin = 0.003F;
        m.fragmentSizeMax = 0.012F;
        m.subPieces = 3;
        m.minSubFractureVolume = 0.01F;
        break;
    case DestructibleMaterial::Glass:
        m.density = 2500.0F;
        m.toughness = 150.0F;
        m.bondStrength = 40000.0F;
        m.pattern = FracturePattern::Radial;
        m.impactRadius = 0.25F;
        m.radialRings = 5;
        m.branchProbability = 0.55F;
        m.propagation = 0.6F;
        m.propagationDepth = 3;
        m.interiorTint = 1.0F;
        m.interiorGrain = 0.02F;
        m.pieceVariation = 0.0F;
        m.debrisShape = DebrisShape::Shard;
        m.fragmentsPerHit = 10;
        m.fragmentSizeMin = 0.004F;
        m.fragmentSizeMax = 0.025F;
        m.subPieces = 5;
        m.minSubFractureVolume = 0.0002F;
        m.largeDebrisVolume = 0.004F;
        m.smallDebrisVolume = 0.0002F;
        break;
    }
    return m;
}

/** The model a destructible uses: its material's preset, with the component's Custom values and overrides. */
[[nodiscard]] constexpr MaterialDestructionModel materialModel(const DestructibleComponent& component) noexcept {
    MaterialDestructionModel m = materialPreset(component.material);
    if (component.material == DestructibleMaterial::Custom) {
        m.density = component.density;
        m.toughness = component.toughness;
        m.bondStrength = component.bondStrength;
    }
    switch (component.pattern) {
    case FracturePatternOverride::Auto:
        break;
    case FracturePatternOverride::Voronoi:
        m.pattern = FracturePattern::Voronoi;
        break;
    case FracturePatternOverride::Radial:
        m.pattern = FracturePattern::Radial;
        break;
    case FracturePatternOverride::Planar:
        m.pattern = FracturePattern::Planar;
        break;
    }
    return m;
}
// NOLINTEND(readability-magic-numbers)

} // namespace Engine::Destruction
