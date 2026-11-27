#pragma once

#include <filesystem>
#include <optional>

namespace Engine {
struct PBRMaterial;
}

namespace Engine::Assets {
/** Displacement settings in engine units (metres) with the material's height -> offset convention. */
struct MegascansDisplacement final {
    float scale{0.0F};
    float offset{0.0F};
};

/**
 * Finds the Megascans metadata json beside a model. Fab downloads ship
 * "<id>.json" next to "<name>_<id>_<tier>.fbx"; the file applies when its stem
 * appears as a whole "_"-delimited token of the model's stem.
 */
[[nodiscard]] std::optional<std::filesystem::path> megascans_metadata_file(const std::filesystem::path& model);

/**
 * Reads the tier-1 displacement scale and bias (centimetres) from a Megascans
 * metadata json and converts them to metres: height = (sample - bias) * scale.
 */
[[nodiscard]] std::optional<MegascansDisplacement> megascans_displacement(const std::filesystem::path& metadata);

/** Sets scale and offset on a material that has a displacement map and no authored displacement. */
void apply_megascans_displacement(PBRMaterial& material, const MegascansDisplacement& displacement);
} // namespace Engine::Assets
