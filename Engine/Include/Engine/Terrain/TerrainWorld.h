#pragma once

#include "Engine/Renderer/Geometry/Mesh.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <vector>

/**
 * Tiled terrain data for worlds too large to keep as one heightmap.
 *
 * A world is a grid of square tiles stored on disk (`<root>/world.terrain`
 * plus `<root>/tiles/tile_<x>_<z>.getile`). Tiles share their border samples
 * (a tile of N samples spans N-1 cells), so neighbours meet exactly, and each
 * file also carries a one-sample apron of its neighbours so normals are
 * continuous across tile borders. The world is centred on the origin: tile
 * (0, 0) is the north-west (-X, -Z) corner.
 *
 * The runtime side (loading around the camera, LOD, colliders) lives in
 * TerrainStreaming.h; this file only knows the data and how to turn a tile
 * into a mesh, so it is usable from tools and worker threads.
 */
namespace Engine::TerrainWorld {

struct Manifest final {
    /** Directory the manifest was read from; tile files live below it. */
    std::filesystem::path root;
    std::uint32_t tilesX{1};
    std::uint32_t tilesZ{1};
    /** Edge length of a tile in metres. */
    float tileSize{256.0F};
    /** Samples per tile side (cells + 1). The spacing is tileSize / (tileResolution - 1). */
    std::uint32_t tileResolution{257};
    float minimumHeight{-50.0F};
    float maximumHeight{450.0F};
    /** Tint tiles by checkerboard and darken tile borders: makes streaming and LOD visible. */
    bool debugTint{false};

    [[nodiscard]] float worldWidth() const noexcept {
        return static_cast<float>(tilesX) * tileSize;
    }
    [[nodiscard]] float worldDepth() const noexcept {
        return static_cast<float>(tilesZ) * tileSize;
    }
    [[nodiscard]] float spacing() const noexcept {
        return tileSize / static_cast<float>(tileResolution - 1);
    }
    /** World-space centre of a tile (Y is 0). */
    [[nodiscard]] Vec3 tileCentre(std::uint32_t x, std::uint32_t z) const noexcept {
        return {(static_cast<float>(x) + 0.5F) * tileSize - worldWidth() * 0.5F, 0.0F,
                (static_cast<float>(z) + 0.5F) * tileSize - worldDepth() * 0.5F};
    }
    [[nodiscard]] bool valid() const noexcept;
};

/** Heights of one tile including a one-sample apron: (tileResolution + 2)^2 values. */
struct TileData final {
    std::uint32_t resolution{};
    std::vector<float> padded;

    [[nodiscard]] std::uint32_t paddedResolution() const noexcept {
        return resolution + 2;
    }
    /** Height at tile sample (x, z); -1 and `resolution` address the apron. */
    [[nodiscard]] float at(int x, int z) const noexcept {
        const auto stride = static_cast<std::size_t>(paddedResolution());
        return padded[static_cast<std::size_t>(z + 1) * stride + static_cast<std::size_t>(x + 1)];
    }
};

[[nodiscard]] std::filesystem::path manifestPath(const std::filesystem::path& root);
[[nodiscard]] std::filesystem::path tilePath(const Manifest& manifest, std::uint32_t x, std::uint32_t z);

/** Reads `<root>/world.terrain` (or the manifest file itself). */
[[nodiscard]] std::optional<Manifest> loadManifest(const std::filesystem::path& rootOrManifest);
void saveManifest(const Manifest& manifest);

/** Thread-safe. nullopt when the file is missing or does not match the manifest. */
[[nodiscard]] std::optional<TileData> readTile(const Manifest& manifest, std::uint32_t x, std::uint32_t z);
void writeTile(const Manifest& manifest, std::uint32_t x, std::uint32_t z, const TileData& tile);

/**
 * Writes every tile of a world from a height function (world metres -> height).
 * The function is evaluated at the true sample positions, so tile borders and
 * aprons agree without any stitching.
 */
void writeWorld(const Manifest& manifest, const std::function<float(float worldX, float worldZ)>& height);

/** Interpolated height inside one tile, local metres from the tile centre (clamped to the tile). */
[[nodiscard]] float sampleTileHeight(const Manifest& manifest, const TileData& tile, float localX, float localZ);

struct TileMeshOptions final {
    /** Sample stride: 1 uses every sample, 2 every second one... must divide tileResolution - 1. */
    std::uint32_t step{1};
    /** Hang a vertical skirt below the tile border so LOD neighbours leave no visible crack. */
    float skirtDepth{0.0F};
};

/**
 * Builds the mesh of one tile, centred on the tile (local space), with global
 * UVs (the whole world maps to 0..1) and a vertex-colour tint.
 */
[[nodiscard]] Mesh buildTileMesh(const Manifest& manifest, const TileData& tile, std::uint32_t tileX,
                                 std::uint32_t tileZ, const TileMeshOptions& options);

/** A box placed on the terrain (buildings, in the test world). Position is the world-space centre. */
struct Prop final {
    Vec3 position;
    Vec3 size{1.0F, 1.0F, 1.0F};
    float yaw{};
    Vec3 colour{0.7F, 0.7F, 0.7F};
};

/** `<root>/props/props_<x>_<z>.geprop`: the props whose centre lies inside the tile. */
[[nodiscard]] std::filesystem::path propsPath(const Manifest& manifest, std::uint32_t x, std::uint32_t z);
/** Empty when the tile has no props file or it is damaged. Thread-safe. */
[[nodiscard]] std::vector<Prop> readProps(const Manifest& manifest, std::uint32_t x, std::uint32_t z);
void writeProps(const Manifest& manifest, std::uint32_t x, std::uint32_t z, const std::vector<Prop>& props);

/** Largest step usable for tiles of this resolution (the tile edge must still be a vertex). */
[[nodiscard]] std::uint32_t maximumStep(const Manifest& manifest) noexcept;

} // namespace Engine::TerrainWorld
