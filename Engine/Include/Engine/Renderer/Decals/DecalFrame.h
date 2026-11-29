#pragma once

/**
 * @file DecalFrame.h
 * CPU half of the decal renderer: packs DecalComponents into the GPU records
 * Common/Decals.slang reads and bins them into a camera-centred world grid.
 *
 * The grid lets every shaded pixel test only the few decals whose box
 * overlaps its column of space instead of every decal in the scene. It is
 * world space and view independent, so the Game View, the optical sight
 * and the Scene View all read the same per-frame data.
 */

#include "Engine/ECS/Components/DecalComponent.h"

#include <cstdint>
#include <glm/glm.hpp>
#include <span>
#include <vector>

namespace Engine::Decals {
/** Decals uploaded per frame (the nearest to the grid centre win). */
inline constexpr std::uint32_t MaxDecals = 1024;
/** Distinct decal images resident at once (Common/Decals.slang MaxDecalTextures). */
inline constexpr std::uint32_t MaxDecalTextures = 64;
/** Grid cells per horizontal axis; the grid covers CellsPerAxis * CellSize metres. */
inline constexpr std::uint32_t GridCellsPerAxis = 64;
inline constexpr float GridCellSize = 4.0F;
inline constexpr std::uint32_t GridCellCount = GridCellsPerAxis * GridCellsPerAxis;
/** Decal indices per cell; the rest of a crowded cell is not drawn there. */
inline constexpr std::uint32_t MaxDecalsPerCell = 48;
/** Total cell references of one frame. */
inline constexpr std::uint32_t MaxGridReferences = 16384;
/** Grid buffer words: (offset, count) per cell, then the references. */
inline constexpr std::uint32_t GridBufferWords = GridCellCount * 2U + MaxGridReferences;

/** Mirrors DecalData in Common/Decals.slang (std430). */
struct alignas(16) GpuDecal {
    /** Rows of the affine world-to-decal transform; the decal box is [-0.5, 0.5]^3. */
    glm::vec4 worldToDecal[3]{};
    /** rgb linear tint, a opacity. */
    glm::vec4 colorOpacity{};
    /** x roughness, y metallic, z normal strength, w angle-fade cosine. */
    glm::vec4 surface{};
    /** xyz world-space decal +Y (the direction it faces), w edge fade. */
    glm::vec4 projection{};
    /** x albedo texture slot, y normal texture slot (-1: none), z DecalShape, w DecalChannel mask. */
    glm::ivec4 textures{-1, -1, 0, 0};
    /** rgb emission (colour * intensity), w procedural seed. */
    glm::vec4 emissiveSeed{};
};
static_assert(sizeof(GpuDecal) == 128);

/** One decal of the scene, resolved for packing. */
struct DecalInstance {
    glm::mat4 world{1.0F};
    const DecalComponent* decal{nullptr};
    std::int32_t albedoSlot{-1};
    std::int32_t normalSlot{-1};
};

struct DecalFrame {
    std::vector<GpuDecal> decals;
    /** GridBufferWords words once built; empty when no decal is in range. */
    std::vector<std::uint32_t> grid;
    /** xy world XZ of the grid's (0, 0) corner, z cell size, w cells per axis (0: no decals). */
    glm::vec4 gridParams{0.0F};
    /** Visible decals that were outside the grid or beyond MaxDecals. */
    std::uint32_t culledDecals{};
    /** Cell references dropped by MaxDecalsPerCell / MaxGridReferences. */
    std::uint32_t droppedReferences{};
};

/** Packs one decal; false when its transform is degenerate (zero scale). */
[[nodiscard]] bool packDecal(const DecalInstance& instance, GpuDecal& out) noexcept;

/**
 * Builds this frame's decal records and grid around @p centre (usually the
 * camera). Instances keep their relative order among equal sortOrder, so
 * the caller's order is the stable tie-break of the paint order.
 */
void buildDecalFrame(std::span<const DecalInstance> instances, const glm::vec3& centre, DecalFrame& frame);
} // namespace Engine::Decals
