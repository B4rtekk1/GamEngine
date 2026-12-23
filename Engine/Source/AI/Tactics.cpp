#include "Engine/AI/Tactics.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace Engine::AI {

// ---------------------------------------------------------------------------------------------
// CoverMap
// ---------------------------------------------------------------------------------------------

std::int64_t CoverMap::key(const int cx, const int cz) const noexcept {
    return (static_cast<std::int64_t>(cx) << 32) ^ static_cast<std::int64_t>(static_cast<std::uint32_t>(cz));
}

void CoverMap::clear() {
    cells_.clear();
    points_.clear();
    occupied_.clear();
    count_ = 0;
}

void CoverMap::removeIn(const glm::vec3& min, const glm::vec3& max) {
    const int x0 = static_cast<int>(std::floor(min.x / cell_));
    const int x1 = static_cast<int>(std::floor(max.x / cell_));
    const int z0 = static_cast<int>(std::floor(min.z / cell_));
    const int z1 = static_cast<int>(std::floor(max.z / cell_));
    for (int z = z0; z <= z1; ++z) {
        for (int x = x0; x <= x1; ++x) {
            const auto it = cells_.find(key(x, z));
            if (it == cells_.end())
                continue;
            std::erase_if(it->second, [&](const std::uint32_t id) {
                const auto point = points_.find(id);
                if (point == points_.end())
                    return true;
                const glm::vec3& p = point->second.position;
                if (p.x < min.x || p.x > max.x || p.z < min.z || p.z > max.z)
                    return false;
                points_.erase(point);
                --count_;
                return true;
            });
        }
    }
}

std::size_t CoverMap::generate(const NavMesh& mesh, const glm::vec3& min, const glm::vec3& max, const Probe& probe,
                               const float spacing) {
    std::vector<BoundarySegment> segments;
    mesh.boundarySegments(min, max, segments, 0.9F);
    std::size_t created = 0;
    for (const BoundarySegment& segment : segments) {
        const glm::vec3 along = segment.b - segment.a;
        const float length = glm::length(along);
        if (length < 0.5F)
            continue;
        const glm::vec3 direction = along / length;
        const int count = std::max(1, static_cast<int>(std::floor(length / spacing)));
        for (int i = 0; i < count; ++i) {
            const float t = (static_cast<float>(i) + 0.5F) / static_cast<float>(count) * length;
            glm::vec3 position = segment.a + direction * t;
            // Stay inside the tile that was asked for; neighbours generate their own.
            if (position.x < min.x || position.x >= max.x || position.z < min.z || position.z >= max.z)
                continue;
            const glm::vec3 toWall = segment.normal;
            // Probe from the standing position towards the wall at knee and chest height.
            const glm::vec3 lowFrom = position + glm::vec3(0, 0.55F, 0);
            const glm::vec3 highFrom = position + glm::vec3(0, 1.55F, 0);
            const bool lowBlocked = probe(lowFrom, lowFrom + toWall * 1.1F);
            const bool highBlocked = probe(highFrom, highFrom + toWall * 1.1F);
            if (!lowBlocked)
                continue; // a ledge or an invisible wall, nothing to hide behind
            CoverPoint point;
            point.id = nextId_++;
            point.position = position;
            point.normal = toWall;
            point.height = highBlocked ? CoverHeight::High : CoverHeight::Low;
            const NavPoint located = mesh.locate(position, 0.8F);
            point.poly = located.poly;
            // Peek positions: slide along the wall past the cover's edge.
            const glm::vec3 side{-toWall.z, 0.0F, toWall.x};
            for (int sign = -1; sign <= 1; sign += 2) {
                const glm::vec3 peek = position + side * (static_cast<float>(sign) * 1.0F);
                const NavPoint peekPoint = mesh.locate(peek, 0.8F);
                if (!peekPoint.valid())
                    continue;
                if (sign < 0) {
                    point.peekLeft = peekPoint.pos;
                    point.hasPeekLeft = true;
                } else {
                    point.peekRight = peekPoint.pos;
                    point.hasPeekRight = true;
                }
            }
            const int cx = static_cast<int>(std::floor(position.x / cell_));
            const int cz = static_cast<int>(std::floor(position.z / cell_));
            cells_[key(cx, cz)].push_back(point.id);
            points_.emplace(point.id, point);
            ++count_;
            ++created;
        }
    }
    return created;
}

void CoverMap::query(const glm::vec3& center, const float radius, std::vector<CoverPoint*>& out) {
    const int x0 = static_cast<int>(std::floor((center.x - radius) / cell_));
    const int x1 = static_cast<int>(std::floor((center.x + radius) / cell_));
    const int z0 = static_cast<int>(std::floor((center.z - radius) / cell_));
    const int z1 = static_cast<int>(std::floor((center.z + radius) / cell_));
    for (int z = z0; z <= z1; ++z) {
        for (int x = x0; x <= x1; ++x) {
            const auto it = cells_.find(key(x, z));
            if (it == cells_.end())
                continue;
            for (const std::uint32_t id : it->second) {
                const auto point = points_.find(id);
                if (point == points_.end())
                    continue;
                const glm::vec3 d = point->second.position - center;
                if (d.x * d.x + d.z * d.z <= radius * radius)
                    out.push_back(&point->second);
            }
        }
    }
}

CoverPoint* CoverMap::get(const std::uint32_t id) {
    const auto it = points_.find(id);
    return it == points_.end() ? nullptr : &it->second;
}

float CoverMap::protection(const CoverPoint& point, const glm::vec3& threat) noexcept {
    glm::vec3 toThreat = threat - point.position;
    toThreat.y = 0.0F;
    const float length = glm::length(toThreat);
    if (length < 1e-3F)
        return 0.0F;
    // The wall is between us and the threat when the direction to the wall roughly points at the threat.
    return glm::dot(point.normal, toThreat / length);
}

CoverPoint* CoverMap::findBest(const CoverQuery& query) {
    std::vector<CoverPoint*> nearby;
    this->query(query.agentPosition, query.searchRadius, nearby);
    CoverPoint* best = nullptr;
    float bestScore = -std::numeric_limits<float>::max();
    for (CoverPoint* point : nearby) {
        if (point->occupant != 0 && point->occupant != query.requester && point->reservedUntil > query.now)
            continue;
        const float shield = protection(*point, query.threatPosition);
        if (shield < query.minProtection)
            continue;
        const float threatDistance = glm::distance(point->position, query.threatPosition);
        if (threatDistance < query.minThreatDistance || threatDistance > query.maxThreatDistance)
            continue;
        if (query.accept && !query.accept(*point))
            continue;
        const float walk = glm::distance(point->position, query.agentPosition);
        float score = shield * 3.0F;
        score += (1.0F - std::clamp(walk / query.searchRadius, 0.0F, 1.0F)) * 2.5F;
        // Prefer a comfortable fighting distance, not the very edge of the weapon's reach.
        const float ideal = 0.5F * (query.minThreatDistance + query.maxThreatDistance);
        score += (1.0F - std::clamp(std::abs(threatDistance - ideal) / ideal, 0.0F, 1.0F)) * 1.0F;
        if (point->height == CoverHeight::High)
            score += 0.4F;
        if (point->hasPeekLeft || point->hasPeekRight)
            score += 0.4F;
        // Never run towards the enemy to reach cover.
        const float closing = glm::distance(point->position, query.threatPosition) -
                              glm::distance(query.agentPosition, query.threatPosition);
        if (closing < -6.0F)
            score -= 1.5F;
        if (score > bestScore) {
            bestScore = score;
            best = point;
        }
    }
    return best;
}

bool CoverMap::reserve(const std::uint32_t id, const std::uint64_t occupant, const float now, const float seconds) {
    CoverPoint* point = get(id);
    if (point == nullptr)
        return false;
    if (point->occupant != 0 && point->occupant != occupant && point->reservedUntil > now)
        return false;
    if (const auto previous = occupied_.find(occupant); previous != occupied_.end() && previous->second != id)
        if (CoverPoint* old = get(previous->second); old != nullptr && old->occupant == occupant) {
            old->occupant = 0;
            old->reservedUntil = 0.0F;
        }
    point->occupant = occupant;
    point->reservedUntil = now + seconds;
    occupied_[occupant] = id;
    return true;
}

void CoverMap::release(const std::uint64_t occupant) {
    const auto it = occupied_.find(occupant);
    if (it == occupied_.end())
        return;
    if (CoverPoint* point = get(it->second); point != nullptr && point->occupant == occupant) {
        point->occupant = 0;
        point->reservedUntil = 0.0F;
    }
    occupied_.erase(it);
}

// ---------------------------------------------------------------------------------------------
// AttackTokens
// ---------------------------------------------------------------------------------------------

bool AttackTokens::request(const std::uint64_t target, const std::uint64_t agent, const float now,
                           const int maxHolders, const float duration) {
    auto& holders = byTarget_[target];
    std::erase_if(holders, [&](const Holder& h) { return h.expires <= now; });
    for (Holder& h : holders)
        if (h.agent == agent) {
            h.expires = now + duration;
            return true;
        }
    if (static_cast<int>(holders.size()) >= maxHolders)
        return false;
    holders.push_back({agent, now + duration});
    return true;
}

void AttackTokens::release(const std::uint64_t agent) {
    for (auto& [target, holders] : byTarget_)
        std::erase_if(holders, [&](const Holder& h) { return h.agent == agent; });
}

bool AttackTokens::holds(const std::uint64_t target, const std::uint64_t agent, const float now) const {
    const auto it = byTarget_.find(target);
    if (it == byTarget_.end())
        return false;
    for (const Holder& h : it->second)
        if (h.agent == agent && h.expires > now)
            return true;
    return false;
}

int AttackTokens::holders(const std::uint64_t target, const float now) const {
    const auto it = byTarget_.find(target);
    if (it == byTarget_.end())
        return 0;
    int count = 0;
    for (const Holder& h : it->second)
        count += h.expires > now ? 1 : 0;
    return count;
}

void AttackTokens::prune(const float now) {
    for (auto it = byTarget_.begin(); it != byTarget_.end();) {
        std::erase_if(it->second, [&](const Holder& h) { return h.expires <= now; });
        it = it->second.empty() ? byTarget_.erase(it) : std::next(it);
    }
}

// ---------------------------------------------------------------------------------------------
// SquadRegistry
// ---------------------------------------------------------------------------------------------

SquadInfo& SquadRegistry::get(const std::uint32_t id) {
    SquadInfo& squad = squads_[id];
    squad.id = id;
    return squad;
}

const SquadInfo* SquadRegistry::find(const std::uint32_t id) const {
    const auto it = squads_.find(id);
    return it == squads_.end() ? nullptr : &it->second;
}

void SquadRegistry::join(const std::uint32_t squad, const std::uint64_t agent) {
    if (squad == 0)
        return;
    SquadInfo& info = get(squad);
    if (std::find(info.members.begin(), info.members.end(), agent) == info.members.end())
        info.members.push_back(agent);
    if (info.leader == 0)
        info.leader = agent;
}

void SquadRegistry::leave(const std::uint32_t squad, const std::uint64_t agent) {
    const auto it = squads_.find(squad);
    if (it == squads_.end())
        return;
    SquadInfo& info = it->second;
    std::erase(info.members, agent);
    if (info.leader == agent)
        info.leader = info.members.empty() ? 0 : info.members.front();
    if (info.members.empty())
        squads_.erase(it);
}

void SquadRegistry::shareTarget(const std::uint32_t squad, const std::uint64_t target, const glm::vec3& position,
                                const float now) {
    if (squad == 0)
        return;
    SquadInfo& info = get(squad);
    if (now >= info.targetTime) {
        info.target = target;
        info.targetPosition = position;
        info.targetTime = now;
    }
}

// ---------------------------------------------------------------------------------------------
// Position queries
// ---------------------------------------------------------------------------------------------

void samplePositions(const NavMesh& mesh, const NavPoint& origin, const float maxPathCost, const float spacing,
                     const std::size_t maxCandidates, const NavFilter& filter, std::vector<PositionCandidate>& out) {
    out.clear();
    std::vector<FloodNode> nodes;
    mesh.findPolysAround(origin, maxPathCost, filter, nodes);
    for (const FloodNode& node : nodes) {
        const NavPoly* poly = mesh.poly(node.poly);
        if (poly == nullptr)
            continue;
        const float width = poly->x1 - poly->x0;
        const float depth = poly->z1 - poly->z0;
        const int nx = std::max(1, static_cast<int>(std::floor(width / spacing)));
        const int nz = std::max(1, static_cast<int>(std::floor(depth / spacing)));
        for (int j = 0; j < nz; ++j) {
            for (int i = 0; i < nx; ++i) {
                if (out.size() >= maxCandidates)
                    return;
                const float x = poly->x0 + width * (static_cast<float>(i) + 0.5F) / static_cast<float>(nx);
                const float z = poly->z0 + depth * (static_cast<float>(j) + 0.5F) / static_cast<float>(nz);
                PositionCandidate candidate;
                candidate.point = {node.poly, {x, poly->heightAt(x, z), z}};
                candidate.pathCost = node.cost + glm::distance(glm::vec2(x, z), glm::vec2(node.pos.x, node.pos.z)) *
                                                     filter.areaCost[poly->area];
                out.push_back(candidate);
            }
        }
    }
}

std::size_t pickBest(std::vector<PositionCandidate>& candidates,
                     const std::function<float(const PositionCandidate&)>& scorer) {
    std::size_t best = static_cast<std::size_t>(-1);
    float bestScore = 0.0F;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        candidates[i].score = scorer(candidates[i]);
        if (candidates[i].score >= 0.0F && (best == static_cast<std::size_t>(-1) || candidates[i].score > bestScore)) {
            best = i;
            bestScore = candidates[i].score;
        }
    }
    return best;
}

} // namespace Engine::AI
