#pragma once

#include <glm/glm.hpp>

#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace Engine::Destruction {

struct StructuralChunk final {
    /** kg */
    float mass{};
    /** Centre of mass, world space (only the vertical order matters). */
    glm::vec3 centre{};
    /** Rests on the ground (or on something that is not part of the structure). */
    bool anchor{};
};

struct StructuralBond final {
    std::uint32_t a{};
    std::uint32_t b{};
    /** Contact area, m^2. */
    float area{};
};

/**
 * Load paths of a structure made of chunks. Every chunk's weight flows
 * towards the anchors along intact bonds (preferring bonds that lead down);
 * a bond whose force exceeds its capacity breaks, and chunks that no longer
 * reach an anchor collapse.
 *
 * A bond's capacity is `area * strength`, but never less than
 * `designMargin` times the load it carries in the undamaged structure: what
 * was authored stands, and only damage that reroutes the load brings it down.
 * A structure without anchors never collapses on its own.
 */
class StructuralGraph final {
  public:
    static constexpr std::uint32_t Unsupported = std::numeric_limits<std::uint32_t>::max();

    StructuralGraph() = default;
    StructuralGraph(std::vector<StructuralChunk> chunks, std::vector<StructuralBond> bonds, float strength,
                    float gravity = 9.81F, float designMargin = 1.5F);

    [[nodiscard]] std::size_t chunkCount() const noexcept {
        return chunks_.size();
    }
    [[nodiscard]] std::size_t bondCount() const noexcept {
        return bonds_.size();
    }
    [[nodiscard]] bool alive(std::uint32_t chunk) const noexcept {
        return chunk < alive_.size() && alive_[chunk];
    }
    [[nodiscard]] bool bondIntact(std::size_t bond) const noexcept {
        return bond < intact_.size() && intact_[bond];
    }
    [[nodiscard]] float bondCapacity(std::size_t bond) const noexcept {
        return capacity_[bond];
    }
    [[nodiscard]] const StructuralBond& bond(std::size_t index) const noexcept {
        return bonds_[index];
    }
    [[nodiscard]] bool anchored() const noexcept {
        return anchored_;
    }
    /** Indices of the bonds of `chunk` (intact or not). */
    [[nodiscard]] std::span<const std::uint32_t> bondsOf(std::uint32_t chunk) const noexcept {
        return chunk < bondsOfChunk_.size() ? std::span<const std::uint32_t>{bondsOfChunk_[chunk]}
                                            : std::span<const std::uint32_t>{};
    }

    /** The chunk is gone (broken off, destroyed). Its bonds go with it. */
    void remove(std::uint32_t chunk);

    /**
     * Breaks overloaded bonds one at a time (worst first) and returns the
     * live chunks that are left without a path to an anchor. The caller
     * detaches them and remove()s them.
     */
    [[nodiscard]] std::vector<std::uint32_t> collapse(int maxBreaks = 64);

    /** Force (N) on every bond under the current damage; 0 for broken bonds. */
    [[nodiscard]] std::vector<float> bondForces() const;

    /** Hops from the nearest anchor along intact bonds, or Unsupported. */
    [[nodiscard]] std::vector<std::uint32_t> supportDepth() const;

  private:
    std::vector<StructuralChunk> chunks_;
    std::vector<StructuralBond> bonds_;
    std::vector<std::vector<std::uint32_t>> bondsOfChunk_;
    std::vector<float> capacity_;
    std::vector<bool> alive_;
    std::vector<bool> intact_;
    float gravity_{9.81F};
    bool anchored_{};
};

} // namespace Engine::Destruction
