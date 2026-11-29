#pragma once

#include "Engine/Terrain/TerrainWorld.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace Engine::TerrainWorld {

/** A single-channel heightmap read from a Gaea export (normalized 0..1). */
struct GaeaHeightmap final {
    std::uint32_t width{};
    std::uint32_t height{};
    std::vector<float> samples; // row-major, width * height

    [[nodiscard]] bool valid() const noexcept {
        return width >= 2 && height >= 2 && samples.size() == static_cast<std::size_t>(width) * height;
    }
    /** Bilinear sample, u/v in 0..1 (clamped). */
    [[nodiscard]] float sample(float u, float v) const noexcept;
};

struct GaeaImportOptions final {
    /** Edge length of the whole (square) terrain in metres. */
    float worldSize{1024.0F};
    /** Height in metres of a sample value of 1.0 (Gaea exports 0..1). */
    float heightScale{300.0F};
    /** Height in metres of a sample value of 0.0. */
    float heightOffset{0.0F};
    /** Samples per tile side (cells + 1). Tiles are chosen so each has about this many cells. */
    std::uint32_t tileResolution{257};
};

/** Reads an .exr (first channel) from Gaea. Returns nullopt and fills `error` on failure. */
[[nodiscard]] std::optional<GaeaHeightmap> loadGaeaHeightmap(const std::filesystem::path& file, std::string& error);

/**
 * Converts a Gaea heightmap into a tiled world at `outputRoot` (world.terrain + tiles/).
 * The world is centred on the origin like every other terrain world.
 */
[[nodiscard]] std::optional<Manifest> importGaeaHeightmap(const GaeaHeightmap& map, const std::filesystem::path& outputRoot,
                                                          const GaeaImportOptions& options, std::string& error);

/** loadGaeaHeightmap + importGaeaHeightmap. */
[[nodiscard]] std::optional<Manifest> importGaeaTerrain(const std::filesystem::path& file,
                                                        const std::filesystem::path& outputRoot,
                                                        const GaeaImportOptions& options, std::string& error);

} // namespace Engine::TerrainWorld
