#include "AIWorld.h"

#include "Engine/ECS/Components/CharacterControllerComponent.h"

#include <algorithm>
#include <cmath>
#include <string_view>

namespace Engine::AI {

namespace {

using Ctx = AgentCtx;
using BT::Status;

glm::vec3 toGlm(const Vec3& v) {
    return {v.x(), v.y(), v.z()};
}

float flatDistance(const glm::vec3& a, const glm::vec3& b) {
    return glm::length(glm::vec2(a.x - b.x, a.z - b.z));
}

float rnd(AIWorld& w, const float lo, const float hi) {
    return std::uniform_real_distribution<float>(lo, hi)(w.rng);
}

glm::vec3 directionOfYaw(const float yawDegrees) {
    const float r = glm::radians(yawDegrees);
    return {-std::sin(r), 0.0F, -std::cos(r)};
}

/** Slowly scans left and right (used while waiting, watching or searching). */
void glance(Ctx& c, const float dt, const float spanDegrees = 70.0F, const float pace = 1.0F) {
    Agent& a = c.agent;
    a.idleLookTimer -= dt * pace;
    if (a.idleLookTimer <= 0.0F) {
        a.idleLookYaw = a.yaw + rnd(c.world, -spanDegrees, spanDegrees);
        a.idleLookTimer = rnd(c.world, 1.3F, 2.8F);
    }
    ops::look(c, a.pos + directionOfYaw(a.idleLookYaw) * 6.0F);
}

NavPoint locateOnMesh(AIWorld& w, const glm::vec3& position) {
    if (w.nav == nullptr)
        return {};
    NavPoint p = w.nav->locate(position, 1.5F);
    if (!p.valid())
        p = w.nav->findNearestPoly(position, {2.0F, 3.0F, 2.0F});
    return p;
}

const AIPatrolRouteComponent* routeOf(Ctx& c) {
    if (c.cfg.patrolRoute.empty())
        return nullptr;
    AIWorld& w = c.world;
    AIWorld::RouteCacheEntry& entry = w.routeCache[c.cfg.patrolRoute];
    if (w.now - entry.resolvedAt > 2.0F || !w.registry.valid(entry.entity)) {
        entry.resolvedAt = w.now;
        const Actor actor = w.scene.findActor(c.cfg.patrolRoute);
        entry.entity = actor.valid() ? w.scene.findEntity(actor.id()) : NullEntity;
    }
    if (entry.entity == NullEntity || !w.registry.valid(entry.entity))
        return nullptr;
    return w.registry.tryGet<AIPatrolRouteComponent>(entry.entity);
}

/** Morale thresholds: a steady (high courage) soldier holds much longer than a conscript. */
float fallBackMorale(const Ctx& c) {
    return 0.45F - 0.3F * std::clamp(c.cfg.courage, 0.0F, 1.0F);
}
float breakMorale(const Ctx& c) {
    return 0.22F - 0.2F * std::clamp(c.cfg.courage, 0.0F, 1.0F);
}

bool isDangerous(Ctx& c) {
    return c.agent.targetId != 0 || c.agent.suspicion > 0.3F;
}

// ---------------------------------------------------------------------------------------------
// Idle layers
// ---------------------------------------------------------------------------------------------

Status patrol(Ctx& c, const float dt) {
    Agent& a = c.agent;
    AIWorld& w = c.world;
    w.setMode(a, AgentMode::Patrol);
    a.action = "patrol";
    const AIPatrolRouteComponent* route = routeOf(c);
    const bool stationary = c.cfg.archetype == AIArchetype::Sentry || c.cfg.archetype == AIArchetype::Sniper;
    if (route == nullptr || route->points.empty() || stationary) {
        w.setMode(a, AgentMode::Idle);
        a.action = stationary ? "guard post" : "idle";
        // Walk back to the post when something pulled us away from it.
        if (a.homeSet && flatDistance(a.pos, a.home) > 1.2F && a.targetId == 0) {
            ops::moveTo(c, a.home, c.cfg.walkSpeed);
            return Status::Running;
        }
        ops::stop(c);
        glance(c, dt, stationary ? 90.0F : 60.0F, stationary ? 1.0F : 0.5F);
        return Status::Running;
    }
    const std::size_t count = route->points.size();
    if (a.patrolIndex >= count)
        a.patrolIndex = 0;
    if (a.patrolWait >= 0.0F) {
        a.action = "waiting at waypoint";
        a.patrolWait -= dt;
        ops::stop(c);
        glance(c, dt, 80.0F);
        if (a.patrolWait < 0.0F) {
            if (route->pingPong) {
                if (a.patrolDir > 0 && a.patrolIndex + 1 >= count)
                    a.patrolDir = -1;
                else if (a.patrolDir < 0 && a.patrolIndex == 0)
                    a.patrolDir = 1;
                a.patrolIndex = static_cast<std::size_t>(static_cast<int>(a.patrolIndex) + a.patrolDir);
            } else if (route->loop) {
                a.patrolIndex = (a.patrolIndex + 1) % count;
            } else if (a.patrolIndex + 1 < count) {
                ++a.patrolIndex;
            }
        }
        return Status::Running;
    }
    const glm::vec3 goal = toGlm(route->points[a.patrolIndex]);
    const float speed = route->run ? c.cfg.runSpeed * 0.65F : c.cfg.walkSpeed;
    const Status status = ops::moveTo(c, goal, speed);
    if (status == Status::Success)
        a.patrolWait = route->waitSeconds;
    else if (status == Status::Failure)
        a.patrolWait = 0.4F; // unreachable waypoint: skip it
    return Status::Running;
}

bool isSuspicious(Ctx& c) {
    const Agent& a = c.agent;
    return a.targetId == 0 && a.suspicion > 0.18F;
}

Status watch(Ctx& c, const float dt) {
    Agent& a = c.agent;
    c.world.setMode(a, AgentMode::Investigate);
    a.action = "suspicious";
    ops::stop(c);
    (void)dt;
    ops::look(c, a.suspectPos);
    return Status::Running;
}

Status investigate(Ctx& c, const float dt) {
    Agent& a = c.agent;
    AIWorld& w = c.world;
    if (!a.hasInvestigate)
        return Status::Failure;
    w.setMode(a, AgentMode::Investigate);
    a.action = "investigate";
    if (w.now - a.investigateSince > 30.0F) {
        a.hasInvestigate = false;
        return Status::Failure;
    }
    // Posts do not leave their leash: they look in the direction of the noise instead.
    if (c.cfg.archetype == AIArchetype::Sentry || c.cfg.archetype == AIArchetype::Sniper) {
        ops::stop(c);
        ops::look(c, a.investigatePos);
        if (w.now - a.investigateSince > 5.0F)
            a.hasInvestigate = false;
        return Status::Running;
    }
    if (a.investigateWait > 0.0F) {
        a.investigateWait -= dt;
        ops::stop(c);
        glance(c, dt, 100.0F, 1.4F);
        if (a.investigateWait <= 0.0F) {
            a.hasInvestigate = false;
            a.investigateWait = 0.0F;
            return Status::Success;
        }
        return Status::Running;
    }
    const float speed = a.investigateUrgent ? c.cfg.runSpeed * 0.8F : c.cfg.walkSpeed * 1.15F;
    a.action = a.investigatingTrace ? (a.investigateTrace == TraceType::Blood ? "follow blood" : "check trace") : "investigate";
    const Status status = ops::moveTo(c, a.investigatePos, speed);
    if (status != Status::Running) {
        // Following a blood trail: the next drop leads on.
        if (a.investigatingTrace && a.investigateTrace == TraceType::Blood && a.trailOwner != 0) {
            if (const Trace* next = w.traces.nextInTrail(a.trailOwner, TraceType::Blood, a.pos, 9.0F, a.trailTrace)) {
                a.trailTrace = next->id;
                a.investigatePos = next->position;
                a.investigateSince = w.now;
                a.seenTraces.push_back(next->id);
                return Status::Running;
            }
        }
        a.investigateWait = 3.2F;
        a.investigatingTrace = false;
        w.intel[c.cfg.faction].searched(a.investigatePos, 10.0F, 0.6F, w.now);
    }
    return Status::Running;
}

bool inSearch(Ctx& c) {
    const Agent& a = c.agent;
    return a.targetId != 0 && !a.targetVisible && c.world.now - a.lastSawTarget >= 3.0F;
}

/**
 * Plans a search around `center`: the spot itself first (nudged along `heading`), then places someone could
 * hide (next to walls / cover), spreading outward. Squad mates share the spots they took so they split
 * the area instead of all checking the same corner.
 */
void beginSearch(Ctx& c, const glm::vec3& center, const glm::vec3& heading, const float radius) {
    Agent& a = c.agent;
    AIWorld& w = c.world;
    a.searching = true;
    a.searchCenter = center;
    a.searchStarted = w.now;
    a.searchIndex = 0;
    a.searchWait = 0.0F;
    a.searchPoints.clear();
    AIWorld::SquadState* squad = c.cfg.squad != 0 ? &w.squadStates[c.cfg.squad] : nullptr;
    const auto takenBySquad = [&](const glm::vec3& p) {
        if (squad == nullptr)
            return false;
        for (const auto& [spot, time] : squad->searched)
            if (flatDistance(spot, p) < 6.0F)
                return true;
        return false;
    };
    glm::vec3 first = center + glm::vec3(heading.x, 0.0F, heading.z) * 1.5F;
    if (w.nav != nullptr) {
        const NavPoint p = locateOnMesh(w, first);
        first = p.valid() ? p.pos : center;
        const bool firstTaken = takenBySquad(first);
        if (!firstTaken)
            a.searchPoints.push_back(first);
        if (const NavPoint origin = locateOnMesh(w, center); origin.valid()) {
            std::vector<PositionCandidate> candidates;
            samplePositions(*w.nav, origin, radius + 4.0F, 4.0F, 160, {}, candidates);
            std::vector<CoverPoint*> hide;
            for (int n = 0; n < 5 && !candidates.empty(); ++n) {
                const std::size_t pick = pickBest(candidates, [&](const PositionCandidate& cand) {
                    float nearest = 1e9F;
                    for (const glm::vec3& existing : a.searchPoints)
                        nearest = std::min(nearest, flatDistance(existing, cand.point.pos));
                    if (nearest < 6.0F || flatDistance(cand.point.pos, center) > radius || takenBySquad(cand.point.pos))
                        return -1.0F;
                    hide.clear();
                    w.cover.query(cand.point.pos, 2.5F, hide);
                    const float hidingSpot = hide.empty() ? 0.0F : 0.6F + 0.1F * static_cast<float>(std::min<std::size_t>(hide.size(), 4));
                    return 1.0F + hidingSpot + rnd(w, 0.0F, 0.6F) + std::min(nearest, 20.0F) * 0.03F;
                });
                if (pick == static_cast<std::size_t>(-1))
                    break;
                a.searchPoints.push_back(candidates[pick].point.pos);
                candidates.erase(candidates.begin() + static_cast<std::ptrdiff_t>(pick));
            }
            // Outward from the centre.
            if (a.searchPoints.size() > 2)
                std::sort(a.searchPoints.begin() + 1, a.searchPoints.end(), [&](const glm::vec3& x, const glm::vec3& y) {
                    return flatDistance(x, center) < flatDistance(y, center);
                });
        }
    }
    if (a.searchPoints.empty())
        a.searchPoints.push_back(first);
    if (squad != nullptr)
        for (const glm::vec3& p : a.searchPoints)
            squad->searched.emplace_back(p, w.now);
}

/** Walks the planned search points; Success when all were checked (or the time ran out). */
Status runSearch(Ctx& c, const float dt) {
    Agent& a = c.agent;
    AIWorld& w = c.world;
    const bool timedOut = w.now - a.searchStarted > std::max(c.cfg.memorySeconds, 20.0F);
    if (a.searchIndex >= a.searchPoints.size() || timedOut) {
        a.searching = false;
        // Nothing here: the place is less likely now.
        w.intel[c.cfg.faction].searched(a.searchCenter, 24.0F, 0.25F, w.now);
        return Status::Success;
    }
    if (a.searchWait > 0.0F) {
        a.searchWait -= dt;
        ops::stop(c);
        glance(c, dt, 120.0F, 1.6F);
        if (a.searchWait <= 0.0F) {
            ++a.searchIndex;
            a.searchWait = 0.0F;
        }
        return Status::Running;
    }
    const glm::vec3 point = a.searchPoints[a.searchIndex];
    const float speed = a.searchIndex == 0 ? c.cfg.runSpeed * 0.8F : c.cfg.walkSpeed * 1.2F;
    if (ops::moveTo(c, point, speed) != Status::Running)
        a.searchWait = 2.2F;
    return Status::Running;
}

Status search(Ctx& c, const float dt) {
    Agent& a = c.agent;
    AIWorld& w = c.world;
    w.setMode(a, AgentMode::Search);
    a.action = "search";
    if (a.hunting) {
        a.hunting = false;
        a.searching = false;
    }
    if (!a.searching) {
        if (!w.takeQuery()) {
            ops::stop(c);
            ops::look(c, a.targetPos);
            return Status::Running;
        }
        beginSearch(c, a.targetPos, a.targetVel, 20.0F);
    }
    if (runSearch(c, dt) == Status::Success) {
        // Nothing found: forget the target; the alert floor and the intel map keep them hunting a while.
        a.memory.forget(a.targetId);
        a.targetId = 0;
        a.hasInvestigate = false;
        a.suspicion = 0.0F;
        w.raiseAlert(a, AlertLevel::Searching, 60.0F);
        return Status::Success;
    }
    return Status::Running;
}

/** Searching level, nothing concrete to chase: hunt where the evidence points (never omniscient). */
bool shouldHunt(Ctx& c) {
    Agent& a = c.agent;
    AIWorld& w = c.world;
    if (c.cfg.archetype != AIArchetype::Soldier || a.alert < AlertLevel::Searching || a.targetId != 0 ||
        a.hasInvestigate)
        return false;
    if (a.hunting)
        return true;
    if (w.now < a.nextHuntQuery)
        return false;
    a.nextHuntQuery = w.now + 2.0F;
    const auto it = w.intel.find(c.cfg.faction);
    if (it == w.intel.end())
        return false;
    glm::vec3 hot;
    if (!it->second.hottest(a.pos, 260.0F, 0.6F, w.now, hot))
        return false;
    a.searchCenter = hot;
    a.hunting = true;
    a.searching = false;
    return true;
}

Status hunt(Ctx& c, const float dt) {
    Agent& a = c.agent;
    AIWorld& w = c.world;
    w.setMode(a, AgentMode::Search);
    a.action = "hunt";
    if (!a.searching) {
        if (!w.takeQuery()) {
            ops::stop(c);
            glance(c, dt, 90.0F);
            return Status::Running;
        }
        beginSearch(c, a.searchCenter, glm::vec3(0.0F), 24.0F);
    }
    if (runSearch(c, dt) == Status::Success) {
        a.hunting = false;
        a.nextHuntQuery = w.now + 1.0F;
        return Status::Success;
    }
    return Status::Running;
}

// ---------------------------------------------------------------------------------------------
// Fleeing
// ---------------------------------------------------------------------------------------------

bool shouldFlee(Ctx& c) {
    if (c.cfg.archetype == AIArchetype::Civilian)
        return isDangerous(c);
    const Agent& a = c.agent;
    if (a.targetId == 0)
        return false;
    // Badly hurt and not brave, or morale broken (a conscript breaks long before a veteran).
    return (ops::healthFraction(c) < 0.22F && c.cfg.courage < 0.7F) ||
           (a.morale < breakMorale(c) && (ops::healthFraction(c) < 0.6F || a.squadSize <= 1));
}

/** Shaken but not broken: fall back towards the squad instead of running alone. */
bool shouldFallBack(Ctx& c) {
    const Agent& a = c.agent;
    if (c.cfg.archetype != AIArchetype::Soldier || a.targetId == 0 || a.squadSize < 2)
        return false;
    if (a.action == std::string_view("fall back") && a.morale < fallBackMorale(c) + 0.15F)
        return true; // keep going until steadier (hysteresis)
    return a.morale < fallBackMorale(c);
}

Status fallBack(Ctx& c, const float dt) {
    Agent& a = c.agent;
    AIWorld& w = c.world;
    (void)dt;
    w.setMode(a, AgentMode::Combat);
    a.action = "fall back";
    glm::vec3 centroid(0.0F);
    int n = 0;
    if (const SquadInfo* squad = w.squads.find(c.cfg.squad))
        for (const std::uint64_t id : squad->members)
            if (const Agent* m = w.findAgent(id); m != nullptr && m != &a && !m->dead && !m->downed) {
                centroid += m->pos;
                ++n;
            }
    if (n == 0)
        return Status::Failure;
    centroid /= static_cast<float>(n);
    glm::vec3 away = centroid - a.targetPos;
    away.y = 0.0F;
    away = glm::dot(away, away) > 1e-4F ? glm::normalize(away) : glm::vec3(0.0F, 0.0F, 1.0F);
    // Behind the mates (seen from the threat), so they cover the retreat.
    const NavPoint goal = locateOnMesh(w, centroid + away * 5.0F);
    const glm::vec3 target = goal.valid() ? goal.pos : centroid;
    const Status status = ops::moveTo(c, target, a.legWound ? c.cfg.crouchSpeed : c.cfg.runSpeed);
    if (a.targetVisible) {
        ops::look(c, ops::targetAimPoint(c));
        ops::fire(c, ops::targetAimPoint(c), true);
    }
    if (status != Status::Running) {
        // Regrouped: the mates around steady it.
        a.morale = std::min(1.0F, a.morale + 0.2F);
        return Status::Success;
    }
    return Status::Running;
}

/** Bleeding and nobody shooting at it right now: bandage the wound. */
bool shouldBandage(Ctx& c) {
    const Agent& a = c.agent;
    AIWorld& w = c.world;
    if (a.bleedRate <= 0.0F || c.cfg.archetype == AIArchetype::Civilian || a.targetVisible || w.now - a.lastDamageAt < 2.5F)
        return false;
    return a.targetId == 0 || a.coverPhase == CoverPhase::Hidden || w.now - a.lastSawTarget > 4.0F;
}

Status bandage(Ctx& c, const float dt) {
    Agent& a = c.agent;
    AIWorld& w = c.world;
    a.action = "bandage";
    ops::stop(c, true);
    if (a.targetId != 0)
        ops::look(c, a.targetPos);
    a.bandageProgress += dt;
    const float needed = std::max(c.cfg.bandageSeconds, 0.5F) * (a.weaponArmWound || a.supportArmWound ? 1.5F : 1.0F);
    if (a.bandageProgress < needed)
        return Status::Running;
    a.bandageProgress = 0.0F;
    a.bleedRate = 0.0F;
    a.health = std::min(c.cfg.health, a.health + 0.08F * c.cfg.health);
    (void)w;
    return Status::Success;
}

Status flee(Ctx& c, const float dt) {
    Agent& a = c.agent;
    AIWorld& w = c.world;
    w.setMode(a, AgentMode::Flee);
    a.action = "flee";
    const glm::vec3 threat = a.targetId != 0 ? a.targetPos : a.suspectPos;
    if (c.cfg.archetype == AIArchetype::Civilian && !a.fledAlarm) {
        a.fledAlarm = true;
        Stimulus shout;
        shout.type = StimulusType::Alert;
        shout.position = a.pos;
        shout.loudness = 45.0F;
        shout.source = a.id;
        shout.sourceFaction = c.cfg.faction;
        w.emitStimulus(shout);
    }
    if (w.nav != nullptr && (!a.hasTacticalGoal || w.now >= a.nextTacticalQuery || a.arrived) && w.takeQuery()) {
        a.nextTacticalQuery = w.now + 2.5F;
        if (const NavPoint origin = locateOnMesh(w, a.pos); origin.valid()) {
            std::vector<PositionCandidate> candidates;
            samplePositions(*w.nav, origin, 55.0F, 5.0F, 160, {}, candidates);
            glm::vec3 away = a.pos - threat;
            away.y = 0.0F;
            away = glm::dot(away, away) > 1e-4F ? glm::normalize(away) : glm::vec3(1, 0, 0);
            const std::size_t pick = pickBest(candidates, [&](const PositionCandidate& cand) {
                const float d = flatDistance(cand.point.pos, threat);
                if (d < 14.0F)
                    return -1.0F;
                glm::vec3 direction = cand.point.pos - a.pos;
                direction.y = 0.0F;
                const float length = glm::length(direction);
                const float heading = length > 0.1F ? glm::dot(direction / length, away) : 0.0F;
                return 1.0F + std::min(d, 55.0F) / 55.0F + heading * 0.8F - cand.pathCost * 0.006F;
            });
            if (pick != static_cast<std::size_t>(-1)) {
                a.tacticalGoal = candidates[pick].point.pos;
                a.hasTacticalGoal = true;
            }
        }
    }
    if (a.hasTacticalGoal) {
        const Status status = ops::moveTo(c, a.tacticalGoal, c.cfg.runSpeed);
        if (status != Status::Running) {
            ops::stop(c, true);
            ops::look(c, threat);
            a.hasTacticalGoal = false;
            a.nextTacticalQuery = w.now + 3.0F;
        }
    } else {
        ops::stop(c, true);
        glance(c, dt);
    }
    return Status::Running;
}

// ---------------------------------------------------------------------------------------------
// Combat
// ---------------------------------------------------------------------------------------------

bool inCombat(Ctx& c) {
    const Agent& a = c.agent;
    return a.targetId != 0 && (a.targetVisible || c.world.now - a.lastSawTarget < 3.0F);
}

bool underFire(const Ctx& c) {
    return c.world.now < c.agent.underFireUntil;
}

bool tokenLikely(const Ctx& c) {
    return c.agent.hasToken || c.world.now >= c.agent.tokenRetryAt;
}

/** Picks a point from `candidates` that sees the target (a ray per candidate, best first). */
bool pickWithSight(Ctx& c, std::vector<PositionCandidate>& candidates,
                   const std::function<float(const PositionCandidate&)>& scorer, glm::vec3& out) {
    AIWorld& w = c.world;
    const glm::vec3 aim = ops::targetAimPoint(c);
    for (int attempt = 0; attempt < 4; ++attempt) {
        const std::size_t pick = pickBest(candidates, scorer);
        if (pick == static_cast<std::size_t>(-1))
            return false;
        const glm::vec3 spot = candidates[pick].point.pos;
        if (!w.rayBlocked(spot + glm::vec3(0, 1.5F, 0), aim, c.agent.id, c.agent.targetId)) {
            out = spot;
            return true;
        }
        candidates.erase(candidates.begin() + static_cast<std::ptrdiff_t>(pick));
    }
    return false;
}

float coverScore(Ctx& c) {
    const Agent& a = c.agent;
    if (c.cfg.archetype == AIArchetype::Sniper)
        return 0.15F;
    if (a.coverPhase == CoverPhase::None && c.world.now < a.nextCoverSearch)
        return 0.0F;
    float s = 0.30F;
    s += 0.45F * (underFire(c) ? 1.0F : 0.0F) + 0.35F * (1.0F - ops::healthFraction(c)) +
         0.25F * (1.0F - c.cfg.aggression);
    s += tokenLikely(c) ? 0.0F : 0.12F;
    if (a.coverPhase != CoverPhase::None)
        s += 0.18F;
    // A leg wound means crawl to cover; reloads happen behind it; incoming rounds push heads down.
    s += (a.legWound ? 0.5F : 0.0F) + (c.world.now < a.reloadUntil && underFire(c) ? 0.3F : 0.0F) + 0.4F * a.suppression;
    return std::clamp(s, 0.0F, 1.0F);
}

Status coverFight(Ctx& c, const float dt) {
    Agent& a = c.agent;
    AIWorld& w = c.world;
    CoverMap& covers = w.cover;
    w.setMode(a, AgentMode::Combat);
    const glm::vec3 threat = a.targetPos;
    CoverPoint* cp = a.coverId != 0 ? covers.get(a.coverId) : nullptr;
    if (a.coverPhase == CoverPhase::None || cp == nullptr) {
        if (w.now < a.nextCoverSearch)
            return Status::Failure;
        if (!w.takeQuery()) {
            a.action = "assess";
            ops::stop(c, true);
            ops::look(c, threat);
            return Status::Running;
        }
        a.nextCoverSearch = w.now + 1.2F;
        CoverQuery query;
        query.agentPosition = a.pos;
        query.threatPosition = threat;
        query.searchRadius = a.legWound ? 10.0F : 24.0F;
        query.minThreatDistance = 6.0F;
        query.maxThreatDistance = c.cfg.weaponRange * 0.95F;
        query.requester = a.id;
        query.now = w.now;
        cp = covers.findBest(query);
        if (cp == nullptr) {
            a.coverPhase = CoverPhase::None;
            a.nextCoverSearch = w.now + 3.0F;
            return Status::Failure;
        }
        covers.reserve(cp->id, a.id, w.now, 10.0F);
        a.coverId = cp->id;
        a.coverPhase = CoverPhase::Moving;
        a.coverTimer = 0.0F;
    }
    covers.reserve(a.coverId, a.id, w.now, 6.0F);
    if (a.coverPhase != CoverPhase::Moving && CoverMap::protection(*cp, threat) < 0.1F) {
        // The enemy moved around the wall: this spot no longer protects.
        covers.release(a.id);
        a.coverPhase = CoverPhase::None;
        a.coverId = 0;
        a.nextCoverSearch = 0.0F;
        return Status::Running;
    }
    switch (a.coverPhase) {
    case CoverPhase::Moving: {
        a.action = "take cover";
        a.action = a.legWound ? "crawl to cover" : "take cover";
        const Status status = ops::moveTo(c, cp->position, c.cfg.runSpeed);
        if (status == Status::Success) {
            a.coverPhase = CoverPhase::Hidden;
            a.coverTimer = rnd(w, 0.7F, 1.8F) * (1.3F - c.cfg.aggression);
        } else if (status == Status::Failure) {
            covers.release(a.id);
            a.coverPhase = CoverPhase::None;
            a.coverId = 0;
            a.nextCoverSearch = w.now + 2.0F;
            return Status::Failure;
        }
        return Status::Running;
    }
    case CoverPhase::Hidden: {
        a.action = "in cover";
        ops::stop(c, true);
        ops::look(c, threat);
        a.coverTimer -= dt * (1.0F - 0.6F * a.suppression); // pinned down: peeks less often
        if (w.now < a.reloadUntil)
            a.action = "reload";
        if (a.coverTimer <= 0.0F && w.now >= a.reloadUntil) {
            // Top up the magazine while safe rather than running dry while peeking.
            if (c.cfg.magazineSize > 0 && a.ammo < c.cfg.magazineSize / 3) {
                a.reloadUntil = w.now + c.cfg.reloadSeconds * (a.weaponArmWound ? 1.6F : a.supportArmWound ? 1.3F : 1.0F);
                a.ammo = c.cfg.magazineSize;
                a.coverTimer = 0.2F;
                return Status::Running;
            }
            if (ops::requestToken(c)) {
                // Lean out on the side that faces the enemy (or stand up behind low cover).
                glm::vec3 toThreat = threat - cp->position;
                toThreat.y = 0.0F;
                const glm::vec3 right = glm::cross(glm::vec3(0, 1, 0), cp->normal);
                const bool rightIsBetter = glm::dot(right, toThreat) > 0.0F;
                a.peekPos = cp->position;
                if (cp->height == CoverHeight::High) {
                    if (rightIsBetter && cp->hasPeekRight)
                        a.peekPos = cp->peekRight;
                    else if (!rightIsBetter && cp->hasPeekLeft)
                        a.peekPos = cp->peekLeft;
                    else if (cp->hasPeekRight)
                        a.peekPos = cp->peekRight;
                    else if (cp->hasPeekLeft)
                        a.peekPos = cp->peekLeft;
                }
                a.coverPhase = CoverPhase::Peeking;
                a.coverTimer = rnd(w, 1.1F, 2.3F);
                a.burstLeft = 0;
            } else {
                a.coverTimer = rnd(w, 0.4F, 0.9F);
            }
        }
        return Status::Running;
    }
    case CoverPhase::Peeking: {
        a.action = "peek and shoot";
        if (flatDistance(a.pos, a.peekPos) > 0.35F)
            ops::moveTo(c, a.peekPos, c.cfg.walkSpeed);
        else
            ops::stop(c, false);
        if (a.targetVisible && ops::inWeaponRange(c))
            ops::fire(c, ops::targetAimPoint(c), false);
        else if (w.now - a.lastSawTarget < 6.0F)
            ops::fire(c, a.targetPos + glm::vec3(0, 1.0F, 0), true);
        a.coverTimer -= dt;
        if (a.coverTimer <= 0.0F || (underFire(c) && ops::healthFraction(c) < 0.4F && a.coverTimer < 1.0F))
            a.coverPhase = CoverPhase::Returning;
        return Status::Running;
    }
    case CoverPhase::Returning: {
        a.action = "back to cover";
        ops::look(c, threat);
        const Status status = ops::moveTo(c, cp->position, c.cfg.runSpeed * 0.6F);
        if (status != Status::Running) {
            a.coverPhase = CoverPhase::Hidden;
            a.coverTimer = rnd(w, 0.8F, 2.2F) * (1.3F - c.cfg.aggression) + (underFire(c) ? 0.8F : 0.0F);
        }
        return Status::Running;
    }
    default: break;
    }
    return Status::Running;
}

float engageScore(Ctx& c) {
    const Agent& a = c.agent;
    if (!a.targetVisible || !ops::inWeaponRange(c))
        return 0.0F;
    if (c.cfg.archetype == AIArchetype::Sniper)
        return 0.8F;
    return tokenLikely(c) ? 0.55F + 0.25F * c.cfg.aggression : 0.18F;
}

Status engage(Ctx& c, const float dt) {
    Agent& a = c.agent;
    AIWorld& w = c.world;
    w.setMode(a, AgentMode::Combat);
    a.action = "engage";
    if (!a.targetVisible)
        return Status::Failure;
    if (!ops::requestToken(c))
        return Status::Failure;
    const glm::vec3 aim = ops::targetAimPoint(c);
    ops::look(c, aim);
    // Strafe a little so a standing soldier does not look like a target dummy.
    const bool mobile = c.cfg.archetype == AIArchetype::Soldier && w.nav != nullptr && !a.legWound;
    if (mobile && w.now >= a.strafeUntil) {
        a.strafeUntil = w.now + rnd(w, 2.2F, 4.0F);
        glm::vec3 toTarget = a.targetPos - a.pos;
        toTarget.y = 0.0F;
        if (glm::dot(toTarget, toTarget) > 1.0F) {
            const glm::vec3 side = glm::normalize(glm::cross(glm::vec3(0, 1, 0), toTarget)) * rnd(w, -2.8F, 2.8F);
            const NavPoint p = locateOnMesh(w, a.pos + side);
            a.strafeGoal = p.valid() && flatDistance(p.pos, a.pos + side) < 0.8F ? p.pos : a.pos;
        }
    }
    if (mobile && flatDistance(a.pos, a.strafeGoal) > 0.5F && a.strafeGoal != glm::vec3(0.0F))
        ops::moveTo(c, a.strafeGoal, c.cfg.walkSpeed * 0.8F);
    else
        ops::stop(c);
    ops::fire(c, aim, false);
    (void)dt;
    return Status::Running;
}

float advanceScore(Ctx& c) {
    const Agent& a = c.agent;
    if (c.cfg.archetype != AIArchetype::Soldier || a.role == SquadRole::Marksman || a.legWound)
        return 0.0F;
    if (a.targetVisible && ops::inWeaponRange(c) && tokenLikely(c))
        return 0.0F;
    float s = 0.30F + 0.35F * c.cfg.aggression;
    if (a.targetDist > c.cfg.weaponRange * 0.8F)
        s += 0.2F;
    if (a.role == SquadRole::Support)
        s *= 0.5F;
    return std::clamp(s, 0.0F, 0.9F);
}

Status advance(Ctx& c, const float dt) {
    Agent& a = c.agent;
    AIWorld& w = c.world;
    w.setMode(a, AgentMode::Combat);
    a.action = "advance";
    (void)dt;
    if (w.nav == nullptr)
        return Status::Failure;
    if ((!a.hasTacticalGoal || w.now >= a.nextTacticalQuery || a.arrived) && w.takeQuery()) {
        a.nextTacticalQuery = w.now + 2.5F;
        const NavPoint origin = locateOnMesh(w, a.pos);
        if (!origin.valid())
            return Status::Failure;
        std::vector<PositionCandidate> candidates;
        samplePositions(*w.nav, origin, 45.0F, 4.0F, 200, {}, candidates);
        // Where the others are going (computed once, not per candidate).
        std::vector<glm::vec3> mates;
        for (const auto& [entity, other] : w.agents)
            if (other.get() != &a && !other->dead && flatDistance(other->pos, a.pos) < 60.0F)
                mates.push_back(other->hasTacticalGoal ? other->tacticalGoal : other->pos);
        std::vector<CoverPoint*> near;
        const float minDistance = 8.0F;
        const float maxDistance = std::max(14.0F, c.cfg.weaponRange * 0.65F);
        const float ideal = glm::mix(maxDistance, minDistance + 4.0F, c.cfg.aggression);
        glm::vec3 goal;
        const bool found = pickWithSight(c, candidates,
                                         [&](const PositionCandidate& cand) {
                                             const float d = flatDistance(cand.point.pos, a.targetPos);
                                             if (d < minDistance || d > maxDistance)
                                                 return -1.0F;
                                             float s = 2.0F + (1.0F - std::abs(d - ideal) / ideal) - 0.012F * cand.pathCost;
                                             near.clear();
                                             w.cover.query(cand.point.pos, 2.5F, near);
                                             if (!near.empty())
                                                 s += 0.35F;
                                             for (const glm::vec3& mate : mates)
                                                 if (flatDistance(mate, cand.point.pos) < 3.0F)
                                                     s -= 0.4F;
                                             return s;
                                         },
                                         goal);
        if (found) {
            a.tacticalGoal = goal;
            a.hasTacticalGoal = true;
            a.arrived = false;
        } else {
            // Nothing with a view: walk straight towards the last known position.
            a.tacticalGoal = a.targetPos;
            a.hasTacticalGoal = true;
        }
    }
    if (!a.hasTacticalGoal) {
        a.action = "assess";
        ops::stop(c);
        ops::look(c, a.targetPos);
        return Status::Running;
    }
    const float speed = a.targetDist > 25.0F ? c.cfg.runSpeed : c.cfg.walkSpeed * 1.25F;
    if (ops::moveTo(c, a.tacticalGoal, speed) != Status::Running)
        a.hasTacticalGoal = false;
    if (a.targetVisible)
        ops::look(c, ops::targetAimPoint(c));
    // Running and shooting is allowed once the token says so, but accuracy suffers (see ops::fire).
    if (a.targetVisible && ops::inWeaponRange(c) && a.targetDist < c.cfg.weaponRange * 0.6F && ops::requestToken(c))
        ops::fire(c, ops::targetAimPoint(c), false);
    return Status::Running;
}

float flankScore(Ctx& c) {
    const Agent& a = c.agent;
    if (c.cfg.archetype != AIArchetype::Soldier || a.squadSize < 2 || a.targetDist < 12.0F || a.legWound)
        return 0.0F;
    if (a.role == SquadRole::Flanker)
        return 0.62F;
    if (a.role == SquadRole::Assault)
        return 0.32F;
    if (a.tokenDeniedSince >= 0.0F && c.world.now - a.tokenDeniedSince > 3.0F && c.cfg.aggression > 0.4F)
        return 0.4F;
    return 0.0F;
}

Status flank(Ctx& c, const float dt) {
    Agent& a = c.agent;
    AIWorld& w = c.world;
    w.setMode(a, AgentMode::Combat);
    a.action = "flank";
    (void)dt;
    if (w.nav == nullptr)
        return Status::Failure;
    if (!a.hasTacticalGoal && !w.takeQuery()) {
        a.action = "assess";
        ops::stop(c);
        ops::look(c, a.targetPos);
        return Status::Running;
    }
    if (!a.hasTacticalGoal || w.now >= a.nextTacticalQuery) {
        a.nextTacticalQuery = w.now + 6.0F;
        const NavPoint origin = locateOnMesh(w, a.pos);
        if (!origin.valid())
            return Status::Failure;
        // Direction the squad is attacking from.
        glm::vec3 centroid(0.0F);
        int n = 0;
        if (const SquadInfo* squad = w.squads.find(c.cfg.squad)) {
            for (const std::uint64_t id : squad->members)
                if (Agent* m = w.findAgent(id); m != nullptr && !m->dead && m != &a) {
                    centroid += m->pos;
                    ++n;
                }
        }
        centroid = n > 0 ? centroid / static_cast<float>(n) : a.pos;
        glm::vec3 approach = a.targetPos - centroid;
        approach.y = 0.0F;
        approach = glm::dot(approach, approach) > 1e-4F ? glm::normalize(approach) : glm::vec3(0, 0, -1);
        std::vector<PositionCandidate> candidates;
        samplePositions(*w.nav, origin, 70.0F, 5.0F, 220, {}, candidates);
        const float maxDistance = std::max(16.0F, c.cfg.weaponRange * 0.6F);
        glm::vec3 goal;
        const bool found = pickWithSight(c, candidates,
                                         [&](const PositionCandidate& cand) {
                                             glm::vec3 fromTarget = cand.point.pos - a.targetPos;
                                             fromTarget.y = 0.0F;
                                             const float d = glm::length(fromTarget);
                                             if (d < 10.0F || d > maxDistance)
                                                 return -1.0F;
                                             const float lateral = 1.0F - std::abs(glm::dot(fromTarget / d, approach));
                                             if (lateral < 0.5F)
                                                 return -1.0F;
                                             return 2.0F + lateral * 1.2F - 0.01F * cand.pathCost -
                                                    std::abs(d - 0.5F * maxDistance) / maxDistance * 0.4F;
                                         },
                                         goal);
        if (!found)
            return Status::Failure;
        a.tacticalGoal = goal;
        a.hasTacticalGoal = true;
        a.arrived = false;
    }
    const Status status = ops::moveTo(c, a.tacticalGoal, c.cfg.runSpeed);
    if (a.targetVisible)
        ops::look(c, ops::targetAimPoint(c));
    if (status != Status::Running) {
        a.hasTacticalGoal = false;
        a.nextTacticalQuery = 0.0F;
        return Status::Failure; // arrived (or blocked): let engage take over
    }
    return Status::Running;
}

float suppressScore(Ctx& c) {
    const Agent& a = c.agent;
    if (a.targetVisible || a.targetId == 0)
        return 0.0F;
    const float unseen = c.world.now - a.lastSawTarget;
    if (unseen < 0.3F || unseen > 10.0F || a.targetDist > c.cfg.weaponRange)
        return 0.0F;
    if (a.role == SquadRole::Support)
        return 0.62F;
    return (c.cfg.aggression > 0.6F || a.hasToken) ? 0.42F : 0.0F;
}

Status suppress(Ctx& c, const float dt) {
    Agent& a = c.agent;
    c.world.setMode(a, AgentMode::Combat);
    a.action = "suppress";
    (void)dt;
    ops::stop(c, a.coverPhase != CoverPhase::None);
    const glm::vec3 aim = a.targetPos + glm::vec3(0.0F, 1.0F, 0.0F);
    ops::look(c, aim);
    if (!ops::requestToken(c))
        return Status::Failure;
    ops::fire(c, aim, true);
    return Status::Running;
}

Status hold(Ctx& c, const float dt) {
    Agent& a = c.agent;
    c.world.setMode(a, AgentMode::Combat);
    a.action = "hold";
    ops::stop(c);
    (void)dt;
    ops::look(c, a.targetPos);
    return Status::Running;
}


// ---------------------------------------------------------------------------------------------
// Teamwork: downed agents, medics and guards
// ---------------------------------------------------------------------------------------------

bool isDowned(Ctx& c) {
    return c.agent.downed;
}

Status downedAction(Ctx& c, const float dt) {
    Agent& a = c.agent;
    AIWorld& w = c.world;
    (void)dt;
    w.setMode(a, AgentMode::Downed);
    a.action = "downed";
    ops::stop(c, true);
    if (a.lastAttacker != 0)
        if (const TargetInfo* shooter = w.findTarget(a.lastAttacker))
            ops::look(c, shooter->position);
    return Status::Running;
}

Agent* woundedOf(Ctx& c) {
    Agent& a = c.agent;
    if (a.rescueTarget == 0)
        return nullptr;
    Agent* wounded = c.world.findAgent(a.rescueTarget);
    return wounded != nullptr && wounded->downed && !wounded->dead ? wounded : nullptr;
}

void publishRescue(Ctx& c, const Agent& wounded, const RescuePhase phase) {
    AIRescueEvent event;
    event.wounded = c.world.scene.findActor(wounded.id);
    event.helper = c.world.scene.findActor(c.agent.id);
    event.phase = phase;
    EventBus::global().publish(event);
}

void abandonRescue(Ctx& c, Agent& wounded) {
    Agent& a = c.agent;
    wounded.reviveProgress = 0.0F;
    publishRescue(c, wounded, RescuePhase::Abandoned);
    a.rescueCooldownUntil = c.world.now + 10.0F;
    a.rescueTarget = 0;
    a.rescueRole = RescueRole::None;
    a.hasGuardGoal = false;
    a.reviveProgress = 0.0F;
}

bool hasRescueJob(Ctx& c) {
    return c.agent.rescueRole != RescueRole::None && woundedOf(c) != nullptr;
}

/** The medic runs to the downed squad mate and revives it; being shot pauses the work. */
Status rescueMedic(Ctx& c, const float dt) {
    Agent& a = c.agent;
    AIWorld& w = c.world;
    Agent* wounded = woundedOf(c);
    if (wounded == nullptr)
        return Status::Failure;
    const auto& woundedCfg = w.registry.get<AIAgentComponent>(wounded->entity);
    w.setMode(a, a.targetId != 0 ? AgentMode::Combat : AgentMode::Investigate);
    const float distance = flatDistance(a.pos, wounded->pos);
    // Give the guards a moment to start shooting before running into the open.
    if (w.now - a.rescueAssignedAt < 0.7F && distance > 3.0F) {
        a.action = "call for cover";
        ops::stop(c);
        return Status::Running;
    }
    if (distance > 1.7F) {
        a.action = "run to wounded";
        a.reviveProgress = 0.0F;
        glm::vec3 side = a.pos - wounded->pos;
        side.y = 0.0F;
        side = glm::dot(side, side) > 1e-4F ? glm::normalize(side) : glm::vec3(1.0F, 0.0F, 0.0F);
        const Status status = ops::moveTo(c, wounded->pos + side * 1.1F, c.cfg.runSpeed);
        if (a.targetVisible)
            ops::look(c, ops::targetAimPoint(c));
        if (status == Status::Failure) {
            abandonRescue(c, *wounded);
            return Status::Failure;
        }
        return Status::Running;
    }
    a.action = "revive";
    ops::stop(c, true);
    ops::look(c, a.targetVisible ? ops::targetAimPoint(c) : wounded->pos);
    if (a.reviveProgress <= 0.0F)
        publishRescue(c, *wounded, RescuePhase::Reviving);
    if (w.now - a.lastDamageAt < 0.6F) {
        // Hit while working: stop, and give up when badly hurt.
        if (ops::healthFraction(c) < 0.3F) {
            abandonRescue(c, *wounded);
            return Status::Failure;
        }
    } else {
        a.reviveProgress += dt;
    }
    wounded->reviveProgress = a.reviveProgress;
    if (a.reviveProgress >= std::max(woundedCfg.reviveSeconds, 0.5F)) {
        const ObjectId helper = a.id;
        a.rescueTarget = 0;
        a.rescueRole = RescueRole::None;
        a.reviveProgress = 0.0F;
        w.reviveAgent(*wounded, helper);
        return Status::Success;
    }
    return Status::Running;
}

/** Guards take positions between the wounded and the threat, ahead of cover, and keep the enemy's head down. */
Status guardWounded(Ctx& c, const float dt) {
    Agent& a = c.agent;
    AIWorld& w = c.world;
    Agent* wounded = woundedOf(c);
    if (wounded == nullptr)
        return Status::Failure;
    glm::vec3 threat{};
    bool haveThreat = false;
    if (a.targetId != 0) {
        threat = a.targetPos;
        haveThreat = true;
    } else if (wounded->lastAttacker != 0) {
        if (const TargetInfo* shooter = w.findTarget(wounded->lastAttacker)) {
            threat = shooter->position;
            haveThreat = true;
        }
    }
    a.action = "guard wounded";
    if (haveThreat)
        w.setMode(a, a.targetId != 0 ? AgentMode::Combat : AgentMode::Investigate);
    const float distance = flatDistance(a.pos, wounded->pos);
    if (!haveThreat) {
        // Nothing to shoot at: stay close and watch around.
        if (distance > 5.0F)
            ops::moveTo(c, wounded->pos, c.cfg.walkSpeed);
        else {
            ops::stop(c);
            glance(c, dt, 90.0F);
        }
        return Status::Running;
    }
    if ((!a.hasGuardGoal || w.now >= a.nextGuardQuery) && w.nav != nullptr && w.takeQuery()) {
        a.nextGuardQuery = w.now + 4.0F;
        const NavPoint origin = locateOnMesh(w, wounded->pos);
        if (origin.valid()) {
            glm::vec3 toThreat = threat - wounded->pos;
            toThreat.y = 0.0F;
            toThreat = glm::dot(toThreat, toThreat) > 1e-4F ? glm::normalize(toThreat) : glm::vec3(0.0F, 0.0F, -1.0F);
            std::vector<glm::vec3> taken;
            for (auto& [entity, other] : w.agents)
                if (other.get() != &a && other->rescueTarget == a.rescueTarget && other->rescueRole == RescueRole::Guard &&
                    other->hasGuardGoal)
                    taken.push_back(other->guardGoal);
            std::vector<PositionCandidate> candidates;
            samplePositions(*w.nav, origin, 18.0F, 2.0F, 160, {}, candidates);
            std::vector<CoverPoint*> nearCover;
            const std::size_t pick = pickBest(candidates, [&](const PositionCandidate& cand) {
                glm::vec3 d = cand.point.pos - wounded->pos;
                d.y = 0.0F;
                const float length = glm::length(d);
                if (length < 2.5F || length > 9.0F)
                    return -1.0F;
                const float between = glm::dot(d / length, toThreat);
                if (between < 0.0F || flatDistance(cand.point.pos, threat) < 7.0F)
                    return -1.0F; // never behind the wounded, never charging the enemy
                float protection = 0.0F;
                nearCover.clear();
                w.cover.query(cand.point.pos, 1.6F, nearCover);
                for (const CoverPoint* point : nearCover)
                    protection = std::max(protection, CoverMap::protection(*point, threat));
                float spread = 0.0F;
                for (const glm::vec3& other : taken)
                    if (flatDistance(other, cand.point.pos) < 3.0F)
                        spread = 0.8F;
                return std::max(0.05F, 1.0F + between + 1.5F * protection - 0.03F * cand.pathCost - spread);
            });
            if (pick != static_cast<std::size_t>(-1)) {
                a.guardGoal = candidates[pick].point.pos;
                a.hasGuardGoal = true;
                a.arrived = false;
            }
        }
    }
    bool inPlace = !a.hasGuardGoal;
    if (a.hasGuardGoal) {
        const Status status = ops::moveTo(c, a.guardGoal, c.cfg.runSpeed);
        inPlace = status != Status::Running;
        if (status == Status::Failure)
            a.hasGuardGoal = false;
    }
    if (a.targetVisible)
        ops::look(c, ops::targetAimPoint(c));
    else
        ops::look(c, threat + glm::vec3(0.0F, 1.0F, 0.0F));
    if (!inPlace)
        return Status::Running;
    // In position: cover fire needs no attack token - this is the squad protecting a mate.
    ops::stop(c, true);
    if (a.targetVisible && ops::inWeaponRange(c))
        ops::fire(c, ops::targetAimPoint(c), false);
    else if (a.targetId != 0 && w.now - a.lastSawTarget < 8.0F && a.targetDist <= c.cfg.weaponRange)
        ops::fire(c, a.targetPos + glm::vec3(0.0F, 1.0F, 0.0F), true);
    return Status::Running;
}

Status rescueAction(Ctx& c, const float dt) {
    return c.agent.rescueRole == RescueRole::Medic ? rescueMedic(c, dt) : guardWounded(c, dt);
}

BT::NodePtr<Ctx> combatTree() {
    auto selector = std::make_unique<BT::UtilitySelectorNode<Ctx>>("combat", 0.15F);
    selector->add(coverScore, BT::action<Ctx>("take cover", coverFight));
    selector->add(engageScore, BT::action<Ctx>("engage", engage));
    selector->add(advanceScore, BT::action<Ctx>("advance", advance));
    selector->add(flankScore, BT::action<Ctx>("flank", flank));
    selector->add(suppressScore, BT::action<Ctx>("suppress", suppress));
    selector->add([](Ctx&) { return 0.08F; }, BT::action<Ctx>("hold", hold));
    return selector;
}

} // namespace

BT::Tree<AgentCtx> buildBehavior(const AIArchetype archetype) {
    using namespace BT;
    if (archetype == AIArchetype::Civilian) {
        return makeTree<Ctx>(reactiveSelector<Ctx>(
            "civilian", guard<Ctx>("in danger?", shouldFlee, action<Ctx>("flee", flee)),
            guard<Ctx>("suspicious?", isSuspicious, action<Ctx>("watch", watch)), action<Ctx>("patrol", patrol)));
    }
    return makeTree<Ctx>(reactiveSelector<Ctx>(
        "soldier", guard<Ctx>("downed?", isDowned, action<Ctx>("downed", downedAction)),
        guard<Ctx>("flee?", shouldFlee, action<Ctx>("flee", flee)),
        guard<Ctx>("rescue?", hasRescueJob, action<Ctx>("rescue", rescueAction)),
        guard<Ctx>("fall back?", shouldFallBack, action<Ctx>("fall back", fallBack)),
        guard<Ctx>("bandage?", shouldBandage, action<Ctx>("bandage", bandage)),
        guard<Ctx>("combat?", inCombat, combatTree()),
        guard<Ctx>("suspicious?", isSuspicious, action<Ctx>("watch", watch)),
        guard<Ctx>("search?", inSearch, action<Ctx>("search", search)),
        guard<Ctx>("investigate?", [](Ctx& c) { return c.agent.hasInvestigate; }, action<Ctx>("investigate", investigate)),
        guard<Ctx>("hunt?", shouldHunt, action<Ctx>("hunt", hunt)),
        action<Ctx>("patrol", patrol)));
}

} // namespace Engine::AI
