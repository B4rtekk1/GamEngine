#pragma once

#include "Engine/Destruction/Deformation.h"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace Engine::Destruction {

/** Damage of one destructible: which of its chunks are no longer in place. */
struct StructureRecord final {
    /** Scene UUID of the destructible object. */
    std::uint64_t uuid{};
    /** Fracture the chunk indices refer to; a mismatch (asset changed) discards the record. */
    std::uint64_t fractureHash{};
    /** Size of the chunk index space. */
    std::uint32_t chunkCount{};
    /** Sorted chunk indices that broke off (resting as debris, or destroyed). */
    std::vector<std::uint32_t> removed;
    /** Where the fracture started (fracture space): recreates the same pieces on load. */
    bool hasImpact{};
    glm::vec3 impact{};
    /** Plastic deformation (fracture space), oldest first: a dented object comes back dented. */
    std::vector<Dent> dents;

    [[nodiscard]] bool operator==(const StructureRecord&) const = default;
};

/** A broken-off chunk that came to rest somewhere in the world. */
struct DebrisRecord final {
    /** UUID of the structure it came from (its geometry is that chunk's). */
    std::uint64_t structure{};
    std::uint32_t chunk{};
    glm::vec3 position{};
    glm::quat rotation{1.0F, 0.0F, 0.0F, 0.0F};
    /** At rest (static). False: it was still falling when saved and keeps falling on load. */
    bool resting{true};
};

/**
 * Everything destruction changes in a world, stored as a delta against the
 * authored scene: untouched structures are not stored at all. Debris is
 * grouped in 64 m world cells (ready for streaming) and quantized to a
 * millimetre and ~0.1 degree: 16 bytes a piece.
 */
struct WorldState final {
    std::vector<StructureRecord> structures;
    std::vector<DebrisRecord> debris;
};

inline constexpr float DebrisCellSize = 64.0F;
/** Dents kept per structure; older ones merge into the newest when there are more. */
inline constexpr std::size_t MaxSavedDents = 256;

[[nodiscard]] std::vector<std::uint8_t> encodeWorldState(const WorldState& state);
/** Nothing when the data is not a world state or is damaged. */
[[nodiscard]] std::optional<WorldState> decodeWorldState(std::span<const std::uint8_t> data);

/** Smallest-three quaternion packing used by the format (2 + 3 x 10 bits). */
[[nodiscard]] std::uint32_t packRotation(glm::quat rotation);
[[nodiscard]] glm::quat unpackRotation(std::uint32_t packed);

} // namespace Engine::Destruction
