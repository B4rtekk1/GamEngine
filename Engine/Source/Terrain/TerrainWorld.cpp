#include "Engine/Terrain/TerrainWorld.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace Engine::TerrainWorld {
namespace {

constexpr std::array<char, 8> TileMagic{'G', 'E', 'T', 'I', 'L', 'E', '1', '\0'};
constexpr std::array<char, 8> PropMagic{'G', 'E', 'P', 'R', 'O', 'P', '1', '\0'};
constexpr const char* ManifestHeader = "GAMENGINE_TERRAIN_WORLD 1";

template <typename T> void writeRaw(std::ostream& stream, const T& value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T> bool readRaw(std::istream& stream, T& value) {
    stream.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(stream);
}

[[nodiscard]] std::uint16_t quantize(const float height, const Manifest& manifest) {
    const float range = std::max(manifest.maximumHeight - manifest.minimumHeight, 1.0e-6F);
    const float normalized = std::clamp((height - manifest.minimumHeight) / range, 0.0F, 1.0F);
    return static_cast<std::uint16_t>(std::lround(normalized * 65535.0F));
}

[[nodiscard]] float dequantize(const std::uint16_t value, const Manifest& manifest) {
    return manifest.minimumHeight + (static_cast<float>(value) / 65535.0F) * (manifest.maximumHeight - manifest.minimumHeight);
}

[[nodiscard]] Vec3 shade(const Manifest& manifest, const float height, const float slope, const std::uint32_t tileX,
                         const std::uint32_t tileZ, const bool onBorder) {
    // Meadow at the bottom, dry ground on steep ground, rock and snow-ish
    // towards the top of the height range: readable without any textures.
    const float range = std::max(manifest.maximumHeight - manifest.minimumHeight, 1.0F);
    const float altitude = std::clamp((height - manifest.minimumHeight) / range, 0.0F, 1.0F);
    const Vec3 meadow{0.30F, 0.42F, 0.20F};
    const Vec3 dirt{0.43F, 0.36F, 0.26F};
    const Vec3 rock{0.52F, 0.50F, 0.47F};
    Vec3 colour = meadow * (1.0F - std::clamp(altitude * 2.0F, 0.0F, 1.0F)) + dirt * std::clamp(altitude * 2.0F, 0.0F, 1.0F);
    colour = colour * (1.0F - std::clamp((altitude - 0.55F) * 3.0F, 0.0F, 1.0F)) +
             rock * std::clamp((altitude - 0.55F) * 3.0F, 0.0F, 1.0F);
    const float steep = std::clamp((slope - 0.35F) * 2.5F, 0.0F, 1.0F);
    colour = colour * (1.0F - steep) + rock * steep;
    if (manifest.debugTint) {
        const float checker = ((tileX + tileZ) & 1U) != 0U ? 0.88F : 1.08F;
        colour = colour * checker;
        if (onBorder)
            colour = colour * 0.45F;
    }
    return {std::clamp(colour.x(), 0.0F, 1.0F), std::clamp(colour.y(), 0.0F, 1.0F), std::clamp(colour.z(), 0.0F, 1.0F)};
}

} // namespace

bool Manifest::valid() const noexcept {
    return tilesX > 0 && tilesZ > 0 && tilesX <= 1024 && tilesZ <= 1024 && tileSize > 0.0F &&
           std::isfinite(tileSize) && tileResolution >= 3 && tileResolution <= 1025 &&
           ((tileResolution - 1) & (tileResolution - 2)) == 0 && minimumHeight < maximumHeight &&
           std::isfinite(minimumHeight) && std::isfinite(maximumHeight);
}

std::filesystem::path manifestPath(const std::filesystem::path& root) {
    return root / "world.terrain";
}

std::filesystem::path tilePath(const Manifest& manifest, const std::uint32_t x, const std::uint32_t z) {
    return manifest.root / "tiles" / ("tile_" + std::to_string(x) + "_" + std::to_string(z) + ".getile");
}

std::optional<Manifest> loadManifest(const std::filesystem::path& rootOrManifest) {
    std::filesystem::path file = rootOrManifest;
    std::error_code error;
    if (std::filesystem::is_directory(file, error))
        file = manifestPath(file);
    std::ifstream input{file};
    if (!input)
        return std::nullopt;
    std::string line;
    std::getline(input, line);
    if (line != ManifestHeader)
        return std::nullopt;
    Manifest manifest;
    manifest.root = file.parent_path();
    std::string key;
    while (input >> key) {
        if (key == "tiles")
            input >> manifest.tilesX >> manifest.tilesZ;
        else if (key == "tile_size")
            input >> manifest.tileSize;
        else if (key == "tile_resolution")
            input >> manifest.tileResolution;
        else if (key == "height_range")
            input >> manifest.minimumHeight >> manifest.maximumHeight;
        else if (key == "debug_tint") {
            int value = 0;
            input >> value;
            manifest.debugTint = value != 0;
        } else {
            std::string ignored;
            std::getline(input, ignored);
        }
    }
    if (!manifest.valid())
        return std::nullopt;
    return manifest;
}

void saveManifest(const Manifest& manifest) {
    if (!manifest.valid())
        throw std::invalid_argument("Terrain world manifest is invalid");
    std::filesystem::create_directories(manifest.root);
    std::ofstream output{manifestPath(manifest.root), std::ios::trunc};
    if (!output)
        throw std::runtime_error("Could not write the terrain world manifest");
    output.precision(9);
    output << ManifestHeader << '\n'
           << "tiles " << manifest.tilesX << ' ' << manifest.tilesZ << '\n'
           << "tile_size " << manifest.tileSize << '\n'
           << "tile_resolution " << manifest.tileResolution << '\n'
           << "height_range " << manifest.minimumHeight << ' ' << manifest.maximumHeight << '\n'
           << "debug_tint " << (manifest.debugTint ? 1 : 0) << '\n';
}

std::optional<TileData> readTile(const Manifest& manifest, const std::uint32_t x, const std::uint32_t z) {
    if (x >= manifest.tilesX || z >= manifest.tilesZ)
        return std::nullopt;
    std::ifstream input{tilePath(manifest, x, z), std::ios::binary};
    if (!input)
        return std::nullopt;
    std::array<char, 8> magic{};
    input.read(magic.data(), magic.size());
    std::uint32_t resolution = 0;
    if (!input || magic != TileMagic || !readRaw(input, resolution) || resolution != manifest.tileResolution)
        return std::nullopt;
    TileData tile;
    tile.resolution = resolution;
    const std::size_t count = static_cast<std::size_t>(tile.paddedResolution()) * tile.paddedResolution();
    std::vector<std::uint16_t> raw(count);
    input.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(count * sizeof(std::uint16_t)));
    if (!input)
        return std::nullopt;
    tile.padded.resize(count);
    for (std::size_t i = 0; i < count; ++i)
        tile.padded[i] = dequantize(raw[i], manifest);
    return tile;
}

void writeTile(const Manifest& manifest, const std::uint32_t x, const std::uint32_t z, const TileData& tile) {
    const std::size_t count = static_cast<std::size_t>(tile.paddedResolution()) * tile.paddedResolution();
    if (tile.resolution != manifest.tileResolution || tile.padded.size() != count)
        throw std::invalid_argument("Terrain tile does not match its world");
    const auto path = tilePath(manifest, x, z);
    std::filesystem::create_directories(path.parent_path());
    std::ofstream output{path, std::ios::binary | std::ios::trunc};
    if (!output)
        throw std::runtime_error("Could not write a terrain tile");
    output.write(TileMagic.data(), TileMagic.size());
    writeRaw(output, tile.resolution);
    std::vector<std::uint16_t> raw(count);
    for (std::size_t i = 0; i < count; ++i)
        raw[i] = quantize(tile.padded[i], manifest);
    output.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(count * sizeof(std::uint16_t)));
    if (!output)
        throw std::runtime_error("Could not write a terrain tile");
}

void writeWorld(const Manifest& manifest, const std::function<float(float, float)>& height) {
    saveManifest(manifest);
    const float spacing = manifest.spacing();
    const std::uint32_t resolution = manifest.tileResolution;
    for (std::uint32_t tileZ = 0; tileZ < manifest.tilesZ; ++tileZ) {
        for (std::uint32_t tileX = 0; tileX < manifest.tilesX; ++tileX) {
            TileData tile;
            tile.resolution = resolution;
            tile.padded.resize(static_cast<std::size_t>(tile.paddedResolution()) * tile.paddedResolution());
            const Vec3 centre = manifest.tileCentre(tileX, tileZ);
            const float originX = centre.x() - manifest.tileSize * 0.5F;
            const float originZ = centre.z() - manifest.tileSize * 0.5F;
            for (int z = -1; z <= static_cast<int>(resolution); ++z) {
                for (int x = -1; x <= static_cast<int>(resolution); ++x) {
                    tile.padded[static_cast<std::size_t>(z + 1) * tile.paddedResolution() + static_cast<std::size_t>(x + 1)] =
                        std::clamp(height(originX + static_cast<float>(x) * spacing, originZ + static_cast<float>(z) * spacing),
                                   manifest.minimumHeight, manifest.maximumHeight);
                }
            }
            writeTile(manifest, tileX, tileZ, tile);
        }
    }
}

float sampleTileHeight(const Manifest& manifest, const TileData& tile, const float localX, const float localZ) {
    if (tile.padded.empty())
        return 0.0F;
    const float cells = static_cast<float>(tile.resolution - 1);
    const float gridX = std::clamp((localX / manifest.tileSize + 0.5F) * cells, 0.0F, cells);
    const float gridZ = std::clamp((localZ / manifest.tileSize + 0.5F) * cells, 0.0F, cells);
    const int x0 = std::min(static_cast<int>(std::floor(gridX)), static_cast<int>(tile.resolution) - 2);
    const int z0 = std::min(static_cast<int>(std::floor(gridZ)), static_cast<int>(tile.resolution) - 2);
    const float tx = gridX - static_cast<float>(x0);
    const float tz = gridZ - static_cast<float>(z0);
    const float near = std::lerp(tile.at(x0, z0), tile.at(x0 + 1, z0), tx);
    const float far = std::lerp(tile.at(x0, z0 + 1), tile.at(x0 + 1, z0 + 1), tx);
    return std::lerp(near, far, tz);
}

std::filesystem::path propsPath(const Manifest& manifest, const std::uint32_t x, const std::uint32_t z) {
    return manifest.root / "props" / ("props_" + std::to_string(x) + "_" + std::to_string(z) + ".geprop");
}

std::vector<Prop> readProps(const Manifest& manifest, const std::uint32_t x, const std::uint32_t z) {
    std::ifstream input{propsPath(manifest, x, z), std::ios::binary};
    if (!input)
        return {};
    std::array<char, 8> magic{};
    input.read(magic.data(), magic.size());
    std::uint32_t count = 0;
    if (!input || magic != PropMagic || !readRaw(input, count) || count > 1'000'000)
        return {};
    std::vector<float> raw(static_cast<std::size_t>(count) * 10);
    input.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * sizeof(float)));
    if (!input)
        return {};
    std::vector<Prop> props(count);
    for (std::size_t i = 0; i < count; ++i) {
        const float* r = &raw[i * 10];
        props[i] = {Vec3{r[0], r[1], r[2]}, Vec3{r[3], r[4], r[5]}, r[6], Vec3{r[7], r[8], r[9]}};
    }
    return props;
}

void writeProps(const Manifest& manifest, const std::uint32_t x, const std::uint32_t z, const std::vector<Prop>& props) {
    const auto path = propsPath(manifest, x, z);
    std::filesystem::create_directories(path.parent_path());
    std::ofstream output{path, std::ios::binary | std::ios::trunc};
    if (!output)
        throw std::runtime_error("Could not write terrain props");
    output.write(PropMagic.data(), PropMagic.size());
    writeRaw(output, static_cast<std::uint32_t>(props.size()));
    for (const Prop& prop : props) {
        for (const float value : {prop.position.x(), prop.position.y(), prop.position.z(), prop.size.x(), prop.size.y(),
                                  prop.size.z(), prop.yaw, prop.colour.x(), prop.colour.y(), prop.colour.z()})
            writeRaw(output, value);
    }
}

std::uint32_t maximumStep(const Manifest& manifest) noexcept {
    return manifest.tileResolution - 1;
}

Mesh buildTileMesh(const Manifest& manifest, const TileData& tile, const std::uint32_t tileX, const std::uint32_t tileZ,
                   const TileMeshOptions& options) {
    const std::uint32_t cells = tile.resolution - 1;
    std::uint32_t step = std::max<std::uint32_t>(options.step, 1);
    while (step > 1 && cells % step != 0)
        step /= 2;
    const std::uint32_t side = cells / step + 1;
    const float spacing = manifest.spacing();
    const float half = manifest.tileSize * 0.5F;
    const bool skirt = options.skirtDepth > 0.0F;

    Mesh mesh;
    mesh.vertices.reserve(static_cast<std::size_t>(side) * side + (skirt ? static_cast<std::size_t>(side) * 4 : 0));
    mesh.indices.reserve(static_cast<std::size_t>(side - 1) * (side - 1) * 6 + (skirt ? (side - 1) * 4 * 6 : 0));

    const float worldWidth = manifest.worldWidth();
    const float worldDepth = manifest.worldDepth();
    const Vec3 centre = manifest.tileCentre(tileX, tileZ);
    const auto vertexAt = [&](const std::uint32_t gx, const std::uint32_t gz) {
        const int x = static_cast<int>(gx * step);
        const int z = static_cast<int>(gz * step);
        // Central differences over the full-resolution samples (and the apron
        // at the border) so lighting does not change with the LOD step much
        // and stays continuous across tiles.
        const int s = static_cast<int>(step);
        const int left = std::max(x - s, -1);
        const int right = std::min(x + s, static_cast<int>(tile.resolution));
        const int near = std::max(z - s, -1);
        const int far = std::min(z + s, static_cast<int>(tile.resolution));
        const float slopeX = (tile.at(right, z) - tile.at(left, z)) / (static_cast<float>(right - left) * spacing);
        const float slopeZ = (tile.at(x, far) - tile.at(x, near)) / (static_cast<float>(far - near) * spacing);
        const float px = -half + static_cast<float>(x) * spacing;
        const float pz = -half + static_cast<float>(z) * spacing;
        const float height = tile.at(x, z);
        const bool onBorder = gx == 0 || gz == 0 || gx == side - 1 || gz == side - 1;
        Vertex vertex;
        vertex.position = {px, height, pz};
        vertex.color = shade(manifest, height, std::sqrt(slopeX * slopeX + slopeZ * slopeZ), tileX, tileZ, onBorder);
        vertex.texCoord = {(centre.x() + px) / worldWidth + 0.5F, (centre.z() + pz) / worldDepth + 0.5F};
        vertex.normal = Vec3{-slopeX, 1.0F, -slopeZ}.normalized();
        vertex.tangent = {1.0F, 0.0F, 0.0F, 1.0F};
        return vertex;
    };

    for (std::uint32_t gz = 0; gz < side; ++gz)
        for (std::uint32_t gx = 0; gx < side; ++gx)
            mesh.vertices.push_back(vertexAt(gx, gz));
    for (std::uint32_t gz = 0; gz + 1 < side; ++gz) {
        for (std::uint32_t gx = 0; gx + 1 < side; ++gx) {
            const std::uint32_t first = gz * side + gx;
            mesh.indices.insert(mesh.indices.end(),
                                {first, first + side + 1, first + 1, first, first + side, first + side + 1});
        }
    }

    if (skirt) {
        // One duplicated vertex row per edge, pushed down. The quads face
        // outwards; terrain is single-sided, and the skirt is seen from
        // outside the tile only where a coarser neighbour leaves a gap.
        const auto addSkirt = [&](const auto edgeIndex) {
            const auto base = static_cast<std::uint32_t>(mesh.vertices.size());
            for (std::uint32_t i = 0; i < side; ++i) {
                Vertex lower = mesh.vertices[edgeIndex(i)];
                lower.position.setY(lower.position.y() - options.skirtDepth);
                mesh.vertices.push_back(lower);
            }
            for (std::uint32_t i = 0; i + 1 < side; ++i) {
                const std::uint32_t a = edgeIndex(i);
                const std::uint32_t b = edgeIndex(i + 1);
                const std::uint32_t c = base + i;
                const std::uint32_t d = base + i + 1;
                // Both windings: a skirt must be visible from either side of the seam.
                mesh.indices.insert(mesh.indices.end(), {a, b, d, a, d, c, a, d, b, a, c, d});
            }
        };
        addSkirt([&](const std::uint32_t i) { return i; });
        addSkirt([&](const std::uint32_t i) { return (side - 1) * side + i; });
        addSkirt([&](const std::uint32_t i) { return i * side; });
        addSkirt([&](const std::uint32_t i) { return i * side + side - 1; });
    }
    mesh.recalculateLocalBounds();
    return mesh;
}

} // namespace Engine::TerrainWorld
