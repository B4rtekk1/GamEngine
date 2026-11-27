#include "MegascansMetadata.h"

#include "Engine/Renderer/Materials/PBRMaterial.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace Engine::Assets {
namespace {
[[nodiscard]] std::string lowercase(std::string value) {
    std::ranges::transform(value, value.begin(), [](const unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

/** Reads the number following `"key":`; nullopt when the key is absent or malformed. */
[[nodiscard]] std::optional<float> number_for_key(const std::string& text, const std::string_view key) {
    const std::string quoted = "\"" + std::string{key} + "\"";
    const auto keyAt = text.find(quoted);
    if (keyAt == std::string::npos)
        return std::nullopt;
    const auto colon = text.find(':', keyAt + quoted.size());
    if (colon == std::string::npos)
        return std::nullopt;
    const char* start = text.c_str() + colon + 1;
    char* end = nullptr;
    const double value = std::strtod(start, &end);
    if (end == start || !std::isfinite(value))
        return std::nullopt;
    return static_cast<float>(value);
}
} // namespace

std::optional<std::filesystem::path> megascans_metadata_file(const std::filesystem::path& model) {
    const std::string modelStem = lowercase(model.stem().string());
    std::error_code error;
    std::vector<std::filesystem::path> candidates;
    for (std::filesystem::directory_iterator it(model.parent_path().empty() ? std::filesystem::path{"."}
                                                                             : model.parent_path(),
                                                error),
         end;
         !error && it != end; it.increment(error)) {
        if (!it->is_regular_file(error) || lowercase(it->path().extension().string()) != ".json")
            continue;
        const std::string id = lowercase(it->path().stem().string());
        if (id.empty())
            continue;
        // Whole-token match: "_<id>_" inside the stem, or "_<id>" at its end.
        const std::string inner = "_" + id + "_";
        const std::string tail = "_" + id;
        if (modelStem.find(inner) != std::string::npos ||
            (modelStem.size() >= tail.size() && modelStem.compare(modelStem.size() - tail.size(), tail.size(), tail) == 0))
            candidates.push_back(it->path());
    }
    if (error || candidates.empty())
        return std::nullopt;
    std::ranges::sort(candidates);
    return candidates.front();
}

std::optional<MegascansDisplacement> megascans_displacement(const std::filesystem::path& metadata) {
    std::ifstream file{metadata};
    if (!file)
        return std::nullopt;
    std::stringstream buffer;
    buffer << file.rdbuf();
    const std::string text = buffer.str();
    const auto scaleCentimetres = number_for_key(text, "displacement_scale_tier1");
    const auto bias = number_for_key(text, "displacement_bias_tier1");
    if (!scaleCentimetres || !bias)
        return std::nullopt;
    // Megascans publishes its displacement scale in centimetres. The engine
    // works in metres, the unit of the imported meshes.
    const float scale = *scaleCentimetres * 0.01F;
    // Height is sampled as (value - bias) * scale; the material stores
    // height * scale + offset, so the offset is -bias * scale.
    return MegascansDisplacement{scale, -*bias * scale};
}

void apply_megascans_displacement(PBRMaterial& material, const MegascansDisplacement& displacement) {
    // Authored values (non-zero scale or offset) win over the metadata.
    if (material.displacementTexture < 0 || material.displacementScale != 0.0F || material.displacementOffset != 0.0F)
        return;
    material.displacementScale = displacement.scale;
    material.displacementOffset = displacement.offset;
}
} // namespace Engine::Assets
