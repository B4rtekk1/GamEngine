#include "Engine/Destruction/WorldState.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <unordered_map>

namespace Engine::Destruction {
namespace {

constexpr std::uint32_t Magic = 0x53574547U; // "GEWS"
constexpr std::uint32_t Version = 3;
constexpr float Millimetre = 1000.0F;

class Writer final {
  public:
    template <typename T> void put(const T value) {
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(&value);
        data.insert(data.end(), bytes, bytes + sizeof(T));
    }
    std::vector<std::uint8_t> data;
};

class Reader final {
  public:
    explicit Reader(const std::span<const std::uint8_t> bytes) : bytes_(bytes) {}
    template <typename T> bool get(T& value) {
        if (offset_ + sizeof(T) > bytes_.size())
            return false;
        std::memcpy(&value, bytes_.data() + offset_, sizeof(T));
        offset_ += sizeof(T);
        return true;
    }
    [[nodiscard]] std::size_t remaining() const noexcept {
        return bytes_.size() - offset_;
    }

  private:
    std::span<const std::uint8_t> bytes_;
    std::size_t offset_{};
};

} // namespace

std::uint32_t packRotation(glm::quat rotation) {
    const float length = std::sqrt(rotation.w * rotation.w + rotation.x * rotation.x + rotation.y * rotation.y +
                                   rotation.z * rotation.z);
    if (length < 1.0e-8F)
        rotation = glm::quat{1.0F, 0.0F, 0.0F, 0.0F};
    else
        rotation = glm::quat{rotation.w / length, rotation.x / length, rotation.y / length, rotation.z / length};
    const float components[4] = {rotation.x, rotation.y, rotation.z, rotation.w};
    std::uint32_t largest = 0;
    for (std::uint32_t i = 1; i < 4; ++i)
        if (std::abs(components[i]) > std::abs(components[largest]))
            largest = i;
    // q and -q are the same rotation: make the dropped component positive.
    const float sign = components[largest] < 0.0F ? -1.0F : 1.0F;
    constexpr float Range = 0.70710678F;
    std::uint32_t packed = largest << 30U;
    std::uint32_t shift = 20;
    for (std::uint32_t i = 0; i < 4; ++i) {
        if (i == largest)
            continue;
        const float normalized = std::clamp((components[i] * sign / Range + 1.0F) * 0.5F, 0.0F, 1.0F);
        packed |= static_cast<std::uint32_t>(std::lround(normalized * 1023.0F)) << shift;
        shift -= 10;
    }
    return packed;
}

glm::quat unpackRotation(const std::uint32_t packed) {
    constexpr float Range = 0.70710678F;
    const std::uint32_t largest = packed >> 30U;
    float components[4]{};
    float sum = 0.0F;
    std::uint32_t shift = 20;
    for (std::uint32_t i = 0; i < 4; ++i) {
        if (i == largest)
            continue;
        const float normalized = static_cast<float>((packed >> shift) & 1023U) / 1023.0F;
        components[i] = (normalized * 2.0F - 1.0F) * Range;
        sum += components[i] * components[i];
        shift -= 10;
    }
    components[largest] = std::sqrt(std::max(0.0F, 1.0F - sum));
    return glm::normalize(glm::quat{components[3], components[0], components[1], components[2]});
}

std::vector<std::uint8_t> encodeWorldState(const WorldState& state) {
    // Debris names its structure by position in the structure table; a
    // structure with debris but no recorded damage still needs an entry.
    std::vector<StructureRecord> structures = state.structures;
    std::unordered_map<std::uint64_t, std::uint16_t> indexOf;
    for (std::size_t i = 0; i < structures.size(); ++i)
        indexOf.emplace(structures[i].uuid, static_cast<std::uint16_t>(i));
    for (const DebrisRecord& debris : state.debris) {
        if (!indexOf.contains(debris.structure)) {
            indexOf.emplace(debris.structure, static_cast<std::uint16_t>(structures.size()));
            structures.push_back({.uuid = debris.structure});
        }
    }

    Writer writer;
    writer.put(Magic);
    writer.put(Version);
    writer.put(static_cast<std::uint32_t>(structures.size()));
    for (const StructureRecord& structure : structures) {
        writer.put(structure.uuid);
        writer.put(structure.fractureHash);
        writer.put(static_cast<std::uint8_t>(structure.hasImpact ? 1 : 0));
        if (structure.hasImpact) {
            writer.put(structure.impact.x);
            writer.put(structure.impact.y);
            writer.put(structure.impact.z);
        }
        std::uint32_t count = structure.chunkCount;
        for (const std::uint32_t chunk : structure.removed)
            count = std::max(count, chunk + 1);
        writer.put(count);
        std::vector<std::uint64_t> words((count + 63U) / 64U, 0);
        for (const std::uint32_t chunk : structure.removed)
            words[chunk / 64U] |= std::uint64_t{1} << (chunk % 64U);
        for (const std::uint64_t word : words)
            writer.put(word);
        const std::size_t dents = std::min(structure.dents.size(), MaxSavedDents);
        writer.put(static_cast<std::uint16_t>(dents));
        // The newest dents matter most (later ones deform the result of earlier ones).
        for (std::size_t i = structure.dents.size() - dents; i < structure.dents.size(); ++i) {
            const Dent& dent = structure.dents[i];
            for (const float value : {dent.point.x, dent.point.y, dent.point.z, dent.direction.x, dent.direction.y,
                                      dent.direction.z, dent.radius, dent.depth})
                writer.put(value);
        }
    }

    std::map<std::pair<std::int32_t, std::int32_t>, std::vector<const DebrisRecord*>> cells;
    for (const DebrisRecord& debris : state.debris) {
        const auto cx = static_cast<std::int32_t>(std::floor(debris.position.x / DebrisCellSize));
        const auto cz = static_cast<std::int32_t>(std::floor(debris.position.z / DebrisCellSize));
        cells[{cx, cz}].push_back(&debris);
    }
    writer.put(static_cast<std::uint32_t>(cells.size()));
    for (const auto& [cell, pieces] : cells) {
        writer.put(cell.first);
        writer.put(cell.second);
        writer.put(static_cast<std::uint32_t>(pieces.size()));
        const float centreX = (static_cast<float>(cell.first) + 0.5F) * DebrisCellSize;
        const float centreZ = (static_cast<float>(cell.second) + 0.5F) * DebrisCellSize;
        for (const DebrisRecord* debris : pieces) {
            writer.put(indexOf.at(debris->structure));
            // Top bit: still falling.
            writer.put(static_cast<std::uint16_t>(std::min<std::uint32_t>(debris->chunk, 0x7fffU) |
                                                  (debris->resting ? 0U : 0x8000U)));
            writer.put(static_cast<std::int16_t>(
                std::clamp(std::lround((debris->position.x - centreX) * Millimetre), -32767L, 32767L)));
            writer.put(static_cast<std::int16_t>(
                std::clamp(std::lround((debris->position.z - centreZ) * Millimetre), -32767L, 32767L)));
            writer.put(static_cast<std::int32_t>(std::lround(static_cast<double>(debris->position.y) * Millimetre)));
            writer.put(packRotation(debris->rotation));
        }
    }
    return std::move(writer.data);
}

std::optional<WorldState> decodeWorldState(const std::span<const std::uint8_t> data) {
    Reader reader{data};
    std::uint32_t magic = 0;
    std::uint32_t version = 0;
    if (!reader.get(magic) || magic != Magic || !reader.get(version) || version < 1 || version > Version)
        return std::nullopt;
    WorldState state;
    std::uint32_t structureCount = 0;
    if (!reader.get(structureCount) || structureCount > reader.remaining() / 20)
        return std::nullopt;
    state.structures.resize(structureCount);
    for (StructureRecord& structure : state.structures) {
        if (!reader.get(structure.uuid) || !reader.get(structure.fractureHash))
            return std::nullopt;
        if (version >= 2) {
            std::uint8_t impact = 0;
            if (!reader.get(impact))
                return std::nullopt;
            structure.hasImpact = impact != 0;
            if (structure.hasImpact &&
                (!reader.get(structure.impact.x) || !reader.get(structure.impact.y) || !reader.get(structure.impact.z)))
                return std::nullopt;
        }
        if (!reader.get(structure.chunkCount))
            return std::nullopt;
        const std::uint32_t words = (structure.chunkCount + 63U) / 64U;
        if (words > reader.remaining() / 8)
            return std::nullopt;
        for (std::uint32_t w = 0; w < words; ++w) {
            std::uint64_t word = 0;
            if (!reader.get(word))
                return std::nullopt;
            for (std::uint32_t bit = 0; bit < 64; ++bit)
                if ((word >> bit) & 1U)
                    structure.removed.push_back(w * 64U + bit);
        }
        if (version >= 3) {
            std::uint16_t dents = 0;
            if (!reader.get(dents) || dents > MaxSavedDents || dents > reader.remaining() / 32)
                return std::nullopt;
            structure.dents.resize(dents);
            for (Dent& dent : structure.dents) {
                if (!reader.get(dent.point.x) || !reader.get(dent.point.y) || !reader.get(dent.point.z) ||
                    !reader.get(dent.direction.x) || !reader.get(dent.direction.y) || !reader.get(dent.direction.z) ||
                    !reader.get(dent.radius) || !reader.get(dent.depth))
                    return std::nullopt;
                if (!std::isfinite(dent.depth) || !std::isfinite(dent.radius) || dent.radius <= 0.0F)
                    return std::nullopt;
            }
        }
    }
    std::uint32_t cellCount = 0;
    if (!reader.get(cellCount) || cellCount > reader.remaining() / 12)
        return std::nullopt;
    for (std::uint32_t c = 0; c < cellCount; ++c) {
        std::int32_t cx = 0;
        std::int32_t cz = 0;
        std::uint32_t count = 0;
        if (!reader.get(cx) || !reader.get(cz) || !reader.get(count) || count > reader.remaining() / 16)
            return std::nullopt;
        const float centreX = (static_cast<float>(cx) + 0.5F) * DebrisCellSize;
        const float centreZ = (static_cast<float>(cz) + 0.5F) * DebrisCellSize;
        for (std::uint32_t i = 0; i < count; ++i) {
            std::uint16_t structure = 0;
            std::uint16_t chunk = 0;
            std::int16_t dx = 0;
            std::int16_t dz = 0;
            std::int32_t y = 0;
            std::uint32_t rotation = 0;
            if (!reader.get(structure) || !reader.get(chunk) || !reader.get(dx) || !reader.get(dz) || !reader.get(y) ||
                !reader.get(rotation) || structure >= state.structures.size())
                return std::nullopt;
            DebrisRecord debris;
            debris.structure = state.structures[structure].uuid;
            debris.chunk = chunk & 0x7fffU;
            debris.resting = (chunk & 0x8000U) == 0;
            debris.position = {centreX + static_cast<float>(dx) / Millimetre,
                               static_cast<float>(static_cast<double>(y) / Millimetre),
                               centreZ + static_cast<float>(dz) / Millimetre};
            debris.rotation = unpackRotation(rotation);
            state.debris.push_back(debris);
        }
    }
    if (reader.remaining() != 0)
        return std::nullopt;
    return state;
}

} // namespace Engine::Destruction
