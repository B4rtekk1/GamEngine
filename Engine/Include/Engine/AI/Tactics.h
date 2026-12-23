#pragma once

/**
 * @file Tactics.h
 * @brief Tactical layer: cover points, attack tokens, squads and navmesh position queries.
 *
 *  - CoverMap: cover points generated from navmesh boundary segments (walls the agents can stand next
 *    to) and classified Low / High by ray probes; reservation so two soldiers never share a spot.
 *  - AttackTokens: caps how many squad members shoot at one target at once (the Halo / F.E.A.R. trick:
 *    the others flank, suppress or hold cover, which reads as coordinated and keeps fights fair).
 *  - SquadRegistry: shared knowledge (target last known position, alert level) + roles.
 *  - PositionQuery: EQS-style "find me a good place": candidates are navmesh points reachable within a
 *    path cost budget; the caller scores them (flank angle, distance band, hidden from X, ...).
 */

#include "Engine/AI/NavMesh.h"

#include <functional>
#include <optional>
#include <unordered_map>
#include <vector>

namespace Engine::AI {

enum class CoverHeight : std::uint8_t { Low, High };

struct CoverPoint final {
    std::uint32_t id = 0;
    glm::vec3 position{};
    /** Horizontal unit vector pointing from the position towards the wall that gives the cover. */
    glm::vec3 normal{};
    /** Where to stand to shoot around the left / right edge (invalid when blocked). */
    glm::vec3 peekLeft{};
    glm::vec3 peekRight{};
    bool hasPeekLeft = false;
    bool hasPeekRight = false;
    CoverHeight height = CoverHeight::High;
    PolyRef poly = InvalidPoly;
    std::uint64_t occupant = 0;
    float reservedUntil = 0.0F;
};

struct CoverQuery final {
    glm::vec3 agentPosition{};
    /** Where the danger is (the target, or the shooter's last known position). */
    glm::vec3 threatPosition{};
    float searchRadius = 30.0F;
    /** Cover closer to the threat than this is not "cover", it is suicide. */
    float minThreatDistance = 5.0F;
    /** Beyond this the agent could not shoot back from the spot. */
    float maxThreatDistance = 60.0F;
    /** How well the wall must face the threat (cosine); 0.35 = about 70 degrees. */
    float minProtection = 0.35F;
    std::uint64_t requester = 0;
    float now = 0.0F;
    /** Optional veto (e.g. unreachable, already visible to a second threat). */
    std::function<bool(const CoverPoint&)> accept;
};

class CoverMap final {
  public:
    explicit CoverMap(float cellSize = 8.0F) : cell_(cellSize) {}

    /** Ray probe: returns true when the segment hits solid geometry. */
    using Probe = std::function<bool(const glm::vec3& from, const glm::vec3& to)>;

    /**
     * Rebuilds cover inside [min,max] from the navmesh boundary. `spacing` metres between points along a
     * wall; points need a wall at chest height (High) or at knee height only (Low).
     */
    std::size_t generate(const NavMesh& mesh, const glm::vec3& min, const glm::vec3& max, const Probe& probe,
                         float spacing = 1.6F);
    void removeIn(const glm::vec3& min, const glm::vec3& max);
    void clear();

    [[nodiscard]] std::size_t size() const noexcept {
        return count_;
    }
    void query(const glm::vec3& center, float radius, std::vector<CoverPoint*>& out);
    [[nodiscard]] CoverPoint* get(std::uint32_t id);

    /** Best free cover against `query.threatPosition`, or null. Does not reserve it. */
    [[nodiscard]] CoverPoint* findBest(const CoverQuery& query);
    bool reserve(std::uint32_t id, std::uint64_t occupant, float now, float seconds);
    void release(std::uint64_t occupant);
    /** True when standing at `point` the wall shields from `threat`. */
    [[nodiscard]] static float protection(const CoverPoint& point, const glm::vec3& threat) noexcept;

  private:
    [[nodiscard]] std::int64_t key(int cx, int cz) const noexcept;
    std::unordered_map<std::int64_t, std::vector<std::uint32_t>> cells_;
    std::unordered_map<std::uint32_t, CoverPoint> points_;
    /** occupant -> cover id it reserved (release without scanning every point). */
    std::unordered_map<std::uint64_t, std::uint32_t> occupied_;
    float cell_;
    std::uint32_t nextId_ = 1;
    std::size_t count_ = 0;
};

/** At most `maxHolders` agents may attack one target at once; tokens expire so nobody hoards one. */
class AttackTokens final {
  public:
    /** Returns true when `agent` holds (or just got) a token on `target`. */
    bool request(std::uint64_t target, std::uint64_t agent, float now, int maxHolders, float duration);
    void release(std::uint64_t agent);
    [[nodiscard]] bool holds(std::uint64_t target, std::uint64_t agent, float now) const;
    [[nodiscard]] int holders(std::uint64_t target, float now) const;
    void prune(float now);

  private:
    struct Holder {
        std::uint64_t agent;
        float expires;
    };
    std::unordered_map<std::uint64_t, std::vector<Holder>> byTarget_;
};

enum class SquadRole : std::uint8_t { Rifleman, Assault, Support, Flanker, Marksman, Leader };

struct SquadInfo final {
    std::uint32_t id = 0;
    std::vector<std::uint64_t> members;
    std::uint64_t leader = 0;
    std::uint64_t target = 0;
    glm::vec3 targetPosition{};
    float targetTime = -1e9F;
    /** 0 calm .. 1 full combat; shared by every member. */
    float alert = 0.0F;
    float nextRoleUpdate = 0.0F;
};

class SquadRegistry final {
  public:
    SquadInfo& get(std::uint32_t id);
    [[nodiscard]] const SquadInfo* find(std::uint32_t id) const;
    void join(std::uint32_t squad, std::uint64_t agent);
    void leave(std::uint32_t squad, std::uint64_t agent);
    [[nodiscard]] std::unordered_map<std::uint32_t, SquadInfo>& all() noexcept {
        return squads_;
    }
    /** Shares a sighting: every member learns it (comms delay is applied by the caller). */
    void shareTarget(std::uint32_t squad, std::uint64_t target, const glm::vec3& position, float now);

  private:
    std::unordered_map<std::uint32_t, SquadInfo> squads_;
};

struct PositionCandidate final {
    NavPoint point;
    /** Path cost from the query origin along the navmesh (metres, weighted by area cost). */
    float pathCost = 0.0F;
    float score = 0.0F;
};

/**
 * Samples navmesh points reachable from `origin` within `maxPathCost`. Large polygons contribute several
 * samples (`spacing` metres apart) so open fields are covered evenly. At most `maxCandidates` are returned.
 */
void samplePositions(const NavMesh& mesh, const NavPoint& origin, float maxPathCost, float spacing,
                     std::size_t maxCandidates, const NavFilter& filter, std::vector<PositionCandidate>& out);

/** Index of the candidate with the highest score (score filled by `scorer`), or npos. Negative scores are vetoes. */
std::size_t pickBest(std::vector<PositionCandidate>& candidates,
                     const std::function<float(const PositionCandidate&)>& scorer);

} // namespace Engine::AI
