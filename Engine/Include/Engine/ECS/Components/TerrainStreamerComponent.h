#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>

namespace Engine {

namespace TerrainStreaming {
struct Runtime;
}

/**
 * Streams a tiled terrain world (see TerrainWorld.h) around the camera.
 *
 * Put one on an entity. While the scene runs, Terrain tiles near the focus are
 * created as ordinary static mesh entities with a collider, farther tiles as
 * coarser meshes without one, and tiles beyond `loadRadius` are removed.
 * Everything it creates is runtime-only (TerrainTileComponent) and is never
 * saved with the scene.
 */
struct TerrainStreamerComponent final {
    /** World directory (containing world.terrain), relative to the project root. */
    std::filesystem::path world;
    /** Tiles whose nearest edge is closer than this exist (metres). */
    float loadRadius{3000.0F};
    /** Hysteresis: loaded tiles are only dropped past loadRadius + this. */
    float unloadMargin{128.0F};
    /** Tiles within this distance get a collider (metres). */
    float colliderRadius{192.0F};
    /** Distance (to the nearest tile edge) up to which each mesh step is used: 1, 2, 4, 8, 16 samples. */
    std::array<float, 5> lodDistances{160.0F, 400.0F, 900.0F, 1800.0F, 3200.0F};
    /** Collision mesh sample step (2 = every second sample: 2 m on a 1 m world). */
    std::uint32_t colliderStep{2};
    /** Skirt depth hiding LOD cracks, metres. */
    float skirtDepth{6.0F};
    /** At most this many finished tiles are turned into entities per frame. */
    std::uint32_t tilesPerFrame{2};
    /** Props (buildings) of tiles closer than this exist (metres); 0 disables props. */
    float propRadius{1500.0F};
    /** At most this many prop entities are created per frame. */
    std::uint32_t propsPerFrame{48};
    /**
     * Tiles cast shadows only from this LOD index on (0 = all tiles; 2 = tiles beyond lodDistances[1]).
     * The dense near tiles make every virtual-shadow page expensive, which throttles the page budget and
     * makes shadows appear late; coarse far tiles are cheap and still give ridge shadows.
     */
    std::uint32_t shadowMinLod{2};
    /** At most this many tile builds run on workers at once. */
    std::uint32_t maxJobs{8};
    bool enabled{true};

    /** Runtime state, never serialized. Shared on copy on purpose: it belongs to the world, not the component. */
    std::shared_ptr<TerrainStreaming::Runtime> runtime;
};

/** Marks an entity created by the streamer. Such entities are not saved. */
struct TerrainTileComponent final {
    std::uint32_t tileX{};
    std::uint32_t tileZ{};
    std::uint32_t step{1};
    bool hasCollider{};
    /** A prop (building) of a tile rather than the tile mesh itself. */
    bool prop{};
};

} // namespace Engine
