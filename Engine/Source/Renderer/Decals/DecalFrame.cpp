#include "Engine/Renderer/Decals/DecalFrame.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>

namespace Engine::Decals {
namespace {
struct Candidate {
    GpuDecal record;
    glm::vec3 boundsMin;
    glm::vec3 boundsMax;
    float distance;
    std::int32_t sortOrder;
    std::uint32_t sequence;
};

void worldBounds(const glm::mat4& world, glm::vec3& minimum, glm::vec3& maximum) noexcept {
    minimum = glm::vec3{std::numeric_limits<float>::max()};
    maximum = glm::vec3{std::numeric_limits<float>::lowest()};
    for (std::uint32_t corner = 0; corner < 8U; ++corner) {
        const glm::vec4 local{(corner & 1U) != 0U ? 0.5F : -0.5F, (corner & 2U) != 0U ? 0.5F : -0.5F,
                              (corner & 4U) != 0U ? 0.5F : -0.5F, 1.0F};
        const glm::vec3 point{world * local};
        minimum = glm::min(minimum, point);
        maximum = glm::max(maximum, point);
    }
}
} // namespace

bool packDecal(const DecalInstance& instance, GpuDecal& out) noexcept {
    if (instance.decal == nullptr)
        return false;
    const glm::mat4& world = instance.world;
    const glm::vec3 axisX{world[0]};
    const glm::vec3 axisY{world[1]};
    const glm::vec3 axisZ{world[2]};
    const float determinant = glm::dot(axisX, glm::cross(axisY, axisZ));
    if (!std::isfinite(determinant) || std::abs(determinant) < 1.0e-9F)
        return false;
    const glm::mat4 inverse = glm::inverse(world);
    for (int row = 0; row < 3; ++row)
        out.worldToDecal[row] = glm::vec4{inverse[0][row], inverse[1][row], inverse[2][row], inverse[3][row]};

    const DecalComponent& decal = *instance.decal;
    out.colorOpacity = glm::vec4{glm::max(decal.color.native(), glm::vec3{0.0F}), std::clamp(decal.opacity, 0.0F, 1.0F)};
    out.surface = glm::vec4{std::clamp(decal.roughness, 0.045F, 1.0F), std::clamp(decal.metallic, 0.0F, 1.0F),
                            std::max(decal.normalStrength, 0.0F), std::clamp(decal.angleFade, -1.0F, 0.99F)};
    out.projection = glm::vec4{glm::normalize(axisY), std::clamp(decal.edgeFade, 0.0F, 1.0F)};
    out.textures = glm::ivec4{instance.albedoSlot, instance.normalSlot, static_cast<std::int32_t>(decal.shape),
                              static_cast<std::int32_t>(decal.channels)};
    out.emissiveSeed =
        glm::vec4{glm::max(decal.emissiveColor.native(), glm::vec3{0.0F}) * std::max(decal.emissiveIntensity, 0.0F),
                  static_cast<float>(decal.seed % 65521U)};
    return true;
}

void buildDecalFrame(const std::span<const DecalInstance> instances, const glm::vec3& centre, DecalFrame& frame) {
    frame.decals.clear();
    frame.grid.clear();
    frame.gridParams = glm::vec4{0.0F};
    frame.culledDecals = 0;
    frame.droppedReferences = 0;

    constexpr float GridExtent = GridCellSize * static_cast<float>(GridCellsPerAxis);
    // Snap to whole cells so a moving camera does not make decals pop
    // between cells every frame.
    const glm::vec2 origin{std::floor(centre.x / GridCellSize) * GridCellSize - GridExtent * 0.5F,
                           std::floor(centre.z / GridCellSize) * GridCellSize - GridExtent * 0.5F};

    std::vector<Candidate> candidates;
    candidates.reserve(instances.size());
    for (std::uint32_t index = 0; index < instances.size(); ++index) {
        const DecalInstance& instance = instances[index];
        if (instance.decal == nullptr || !instance.decal->visible())
            continue;
        Candidate candidate{};
        if (!packDecal(instance, candidate.record))
            continue;
        worldBounds(instance.world, candidate.boundsMin, candidate.boundsMax);
        if (candidate.boundsMax.x < origin.x || candidate.boundsMax.z < origin.y ||
            candidate.boundsMin.x >= origin.x + GridExtent || candidate.boundsMin.z >= origin.y + GridExtent) {
            ++frame.culledDecals;
            continue;
        }
        const glm::vec3 nearest = glm::clamp(centre, candidate.boundsMin, candidate.boundsMax);
        candidate.distance = glm::length(nearest - centre);
        candidate.sortOrder = instance.decal->sortOrder;
        candidate.sequence = index;
        candidates.push_back(candidate);
    }
    if (candidates.empty())
        return;
    if (candidates.size() > MaxDecals) {
        std::nth_element(candidates.begin(), candidates.begin() + MaxDecals, candidates.end(),
                         [](const Candidate& a, const Candidate& b) {
                             return a.distance < b.distance || (a.distance == b.distance && a.sequence < b.sequence);
                         });
        frame.culledDecals += static_cast<std::uint32_t>(candidates.size() - MaxDecals);
        candidates.resize(MaxDecals);
    }
    // Paint order: ascending sortOrder, then the scene's own order.
    std::ranges::sort(candidates, [](const Candidate& a, const Candidate& b) {
        return a.sortOrder < b.sortOrder || (a.sortOrder == b.sortOrder && a.sequence < b.sequence);
    });

    struct CellRange {
        std::uint32_t x0, x1, z0, z1;
    };
    std::vector<CellRange> ranges(candidates.size());
    const auto cellOf = [&](const float value, const float base) {
        const float cell = std::floor((value - base) / GridCellSize);
        return static_cast<std::uint32_t>(std::clamp(cell, 0.0F, static_cast<float>(GridCellsPerAxis - 1U)));
    };
    std::array<std::uint32_t, GridCellCount> counts{};
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const Candidate& candidate = candidates[i];
        ranges[i] = {cellOf(candidate.boundsMin.x, origin.x), cellOf(candidate.boundsMax.x, origin.x),
                     cellOf(candidate.boundsMin.z, origin.y), cellOf(candidate.boundsMax.z, origin.y)};
    }
    // First pass: how many references each cell keeps.
    std::uint32_t totalReferences = 0;
    std::vector<bool> keepReference;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const CellRange& range = ranges[i];
        for (std::uint32_t z = range.z0; z <= range.z1; ++z)
            for (std::uint32_t x = range.x0; x <= range.x1; ++x) {
                std::uint32_t& count = counts[z * GridCellsPerAxis + x];
                const bool keep = count < MaxDecalsPerCell && totalReferences < MaxGridReferences;
                keepReference.push_back(keep);
                if (keep) {
                    ++count;
                    ++totalReferences;
                } else {
                    ++frame.droppedReferences;
                }
            }
    }

    frame.decals.reserve(candidates.size());
    for (const Candidate& candidate : candidates)
        frame.decals.push_back(candidate.record);

    frame.grid.assign(GridCellCount * 2U + totalReferences, 0U);
    std::uint32_t offset = 0;
    for (std::uint32_t cell = 0; cell < GridCellCount; ++cell) {
        frame.grid[cell * 2U] = offset;
        offset += counts[cell];
    }
    // Second pass: write the references in paint order.
    std::size_t reference = 0;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const CellRange& range = ranges[i];
        for (std::uint32_t z = range.z0; z <= range.z1; ++z)
            for (std::uint32_t x = range.x0; x <= range.x1; ++x) {
                if (!keepReference[reference++])
                    continue;
                const std::uint32_t cell = z * GridCellsPerAxis + x;
                std::uint32_t& count = frame.grid[cell * 2U + 1U];
                frame.grid[GridCellCount * 2U + frame.grid[cell * 2U] + count] = static_cast<std::uint32_t>(i);
                ++count;
            }
    }
    frame.gridParams = glm::vec4{origin.x, origin.y, GridCellSize, static_cast<float>(GridCellsPerAxis)};
}
} // namespace Engine::Decals
