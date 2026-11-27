#include "Engine/Destruction/StructuralGraph.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <numeric>

namespace Engine::Destruction {

StructuralGraph::StructuralGraph(std::vector<StructuralChunk> chunks, std::vector<StructuralBond> bonds,
                                 const float strength, const float gravity, const float designMargin)
    : chunks_(std::move(chunks)), bonds_(std::move(bonds)), gravity_(gravity) {
    alive_.assign(chunks_.size(), true);
    intact_.assign(bonds_.size(), true);
    bondsOfChunk_.resize(chunks_.size());
    for (std::uint32_t k = 0; k < bonds_.size(); ++k) {
        const StructuralBond& bond = bonds_[k];
        if (bond.a >= chunks_.size() || bond.b >= chunks_.size() || bond.a == bond.b) {
            intact_[k] = false;
            continue;
        }
        bondsOfChunk_[bond.a].push_back(k);
        bondsOfChunk_[bond.b].push_back(k);
    }
    anchored_ = std::ranges::any_of(chunks_, &StructuralChunk::anchor);
    capacity_.resize(bonds_.size());
    const std::vector<float> pristine = bondForces();
    for (std::size_t k = 0; k < bonds_.size(); ++k)
        capacity_[k] = std::max(bonds_[k].area * std::max(strength, 0.0F), pristine[k] * std::max(designMargin, 1.0F));
}

void StructuralGraph::remove(const std::uint32_t chunk) {
    if (chunk >= alive_.size() || !alive_[chunk])
        return;
    alive_[chunk] = false;
    for (const std::uint32_t k : bondsOfChunk_[chunk])
        intact_[k] = false;
}

std::vector<std::uint32_t> StructuralGraph::supportDepth() const {
    std::vector<std::uint32_t> depth(chunks_.size(), Unsupported);
    std::deque<std::uint32_t> queue;
    for (std::uint32_t c = 0; c < chunks_.size(); ++c) {
        if (alive_[c] && chunks_[c].anchor) {
            depth[c] = 0;
            queue.push_back(c);
        }
    }
    while (!queue.empty()) {
        const std::uint32_t c = queue.front();
        queue.pop_front();
        for (const std::uint32_t k : bondsOfChunk_[c]) {
            if (!intact_[k])
                continue;
            const std::uint32_t other = bonds_[k].a == c ? bonds_[k].b : bonds_[k].a;
            if (!alive_[other] || depth[other] != Unsupported)
                continue;
            depth[other] = depth[c] + 1;
            queue.push_back(other);
        }
    }
    return depth;
}

std::vector<float> StructuralGraph::bondForces() const {
    std::vector<float> force(bonds_.size(), 0.0F);
    const std::vector<std::uint32_t> depth = supportDepth();
    std::vector<std::uint32_t> order;
    order.reserve(chunks_.size());
    for (std::uint32_t c = 0; c < chunks_.size(); ++c)
        if (alive_[c] && depth[c] != Unsupported && depth[c] > 0)
            order.push_back(c);
    // Farthest from the ground first: a chunk passes on its own weight plus
    // everything resting on it.
    std::ranges::sort(order, std::greater<>{}, [&](const std::uint32_t c) { return depth[c]; });
    std::vector<float> load(chunks_.size(), 0.0F);
    for (std::uint32_t c = 0; c < chunks_.size(); ++c)
        load[c] = alive_[c] ? chunks_[c].mass : 0.0F;
    std::vector<std::pair<std::uint32_t, float>> carriers;
    for (const std::uint32_t c : order) {
        carriers.clear();
        float total = 0.0F;
        for (const std::uint32_t k : bondsOfChunk_[c]) {
            if (!intact_[k])
                continue;
            const std::uint32_t other = bonds_[k].a == c ? bonds_[k].b : bonds_[k].a;
            if (!alive_[other] || depth[other] >= depth[c])
                continue;
            // Weight flows mostly downward: a bond to a chunk below takes
            // more than one to the side, in proportion to its area.
            const glm::vec3 delta = chunks_[c].centre - chunks_[other].centre;
            const float length = glm::length(delta);
            const float down = length > 1.0e-6F ? std::clamp(delta.y / length, -1.0F, 1.0F) : 0.0F;
            const float weight = std::max(bonds_[k].area, 1.0e-6F) * (1.25F + down);
            carriers.emplace_back(k, weight);
            total += weight;
        }
        if (total <= 0.0F)
            continue;
        for (const auto& [k, weight] : carriers) {
            const float share = load[c] * weight / total;
            force[k] += share * gravity_;
            const std::uint32_t other = bonds_[k].a == c ? bonds_[k].b : bonds_[k].a;
            load[other] += share;
        }
    }
    return force;
}

std::vector<std::uint32_t> StructuralGraph::collapse(const int maxBreaks) {
    std::vector<std::uint32_t> falling;
    if (!anchored_)
        return falling;
    for (int pass = 0; pass < maxBreaks; ++pass) {
        const std::vector<float> force = bondForces();
        std::size_t worst = bonds_.size();
        float worstRatio = 1.0F;
        for (std::size_t k = 0; k < bonds_.size(); ++k) {
            if (!intact_[k] || capacity_[k] <= 0.0F)
                continue;
            const float ratio = force[k] / capacity_[k];
            if (ratio > worstRatio) {
                worstRatio = ratio;
                worst = k;
            }
        }
        if (worst == bonds_.size())
            break;
        intact_[worst] = false;
    }
    const std::vector<std::uint32_t> depth = supportDepth();
    for (std::uint32_t c = 0; c < chunks_.size(); ++c)
        if (alive_[c] && depth[c] == Unsupported)
            falling.push_back(c);
    return falling;
}

} // namespace Engine::Destruction
