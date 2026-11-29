#include "Engine/Terrain/GaeaImporter.h"

#include <tinyexr.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>

namespace Engine::TerrainWorld {

float GaeaHeightmap::sample(const float u, const float v) const noexcept {
    if (!valid())
        return 0.0F;
    const float x = std::clamp(u, 0.0F, 1.0F) * static_cast<float>(width - 1);
    const float z = std::clamp(v, 0.0F, 1.0F) * static_cast<float>(height - 1);
    const std::uint32_t x0 = std::min(static_cast<std::uint32_t>(x), width - 2);
    const std::uint32_t z0 = std::min(static_cast<std::uint32_t>(z), height - 2);
    const float tx = x - static_cast<float>(x0);
    const float tz = z - static_cast<float>(z0);
    const auto at = [&](const std::uint32_t px, const std::uint32_t pz) {
        return samples[static_cast<std::size_t>(pz) * width + px];
    };
    const float near = std::lerp(at(x0, z0), at(x0 + 1, z0), tx);
    const float far = std::lerp(at(x0, z0 + 1), at(x0 + 1, z0 + 1), tx);
    return std::lerp(near, far, tz);
}

std::optional<GaeaHeightmap> loadGaeaHeightmap(const std::filesystem::path& file, std::string& error) {
    if (!std::filesystem::is_regular_file(file)) {
        error = "File not found: " + file.string();
        return std::nullopt;
    }
    float* decoded = nullptr;
    int width = 0;
    int height = 0;
    const char* message = nullptr;
    const std::string native = file.string();
    if (LoadEXR(&decoded, &width, &height, native.c_str(), &message) != TINYEXR_SUCCESS || decoded == nullptr ||
        width < 2 || height < 2) {
        error = std::string{"Could not read EXR: "} + (message != nullptr ? message : "invalid file");
        if (message != nullptr)
            FreeEXRErrorMessage(message);
        if (decoded != nullptr)
            std::free(decoded);
        return std::nullopt;
    }
    GaeaHeightmap map;
    map.width = static_cast<std::uint32_t>(width);
    map.height = static_cast<std::uint32_t>(height);
    map.samples.resize(static_cast<std::size_t>(width) * height);
    for (std::size_t i = 0; i < map.samples.size(); ++i)
        map.samples[i] = decoded[i * 4]; // R channel; Gaea heightmaps are grayscale
    std::free(decoded);
    return map;
}

std::optional<Manifest> importGaeaHeightmap(const GaeaHeightmap& map, const std::filesystem::path& outputRoot,
                                            const GaeaImportOptions& options, std::string& error) {
    if (!map.valid()) {
        error = "Heightmap is empty";
        return std::nullopt;
    }
    if (options.tileResolution < 3 || !(options.worldSize > 0.0F) || !(options.heightScale > 0.0F)) {
        error = "Invalid import options";
        return std::nullopt;
    }
    // The map is square-ish; use its larger side to pick the tile count so tiles keep ~tileResolution samples.
    const std::uint32_t cellsPerTile = options.tileResolution - 1;
    const std::uint32_t tiles = std::max<std::uint32_t>(
        1, static_cast<std::uint32_t>(std::lround(static_cast<double>(std::max(map.width, map.height) - 1) / cellsPerTile)));

    Manifest manifest;
    manifest.root = outputRoot;
    manifest.tilesX = tiles;
    manifest.tilesZ = tiles;
    manifest.tileSize = options.worldSize / static_cast<float>(tiles);
    manifest.tileResolution = options.tileResolution;
    manifest.minimumHeight = options.heightOffset;
    manifest.maximumHeight = options.heightOffset + options.heightScale;
    manifest.debugTint = false;

    const float world = options.worldSize;
    try {
        writeWorld(manifest, [&](const float worldX, const float worldZ) {
            const float height = map.sample(worldX / world + 0.5F, worldZ / world + 0.5F);
            return options.heightOffset + height * options.heightScale;
        });
    } catch (const std::exception& exception) {
        error = exception.what();
        return std::nullopt;
    }
    return manifest;
}

std::optional<Manifest> importGaeaTerrain(const std::filesystem::path& file, const std::filesystem::path& outputRoot,
                                          const GaeaImportOptions& options, std::string& error) {
    const auto map = loadGaeaHeightmap(file, error);
    if (!map)
        return std::nullopt;
    return importGaeaHeightmap(*map, outputRoot, options, error);
}

} // namespace Engine::TerrainWorld
