#include "AIWorld.h"

#include "Engine/ECS/Components/CharacterControllerComponent.h"
#include "Engine/Scripting/ScriptEvents.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace Engine::AI {

namespace {

constexpr float Pi = 3.14159265F;

glm::vec3 toGlm(const Vec3& v) {
    return {v.x(), v.y(), v.z()};
}
Vec3 toVec3(const glm::vec3& v) {
    return Vec3{v.x, v.y, v.z};
}

float flatDistance(const glm::vec3& a, const glm::vec3& b) {
    return glm::length(glm::vec2(a.x - b.x, a.z - b.z));
}

float randomFloat(std::mt19937& rng, const float lo, const float hi) {
    return std::uniform_real_distribution<float>(lo, hi)(rng);
}

float wrapDegrees(float a) {
    while (a > 180.0F)
        a -= 360.0F;
    while (a < -180.0F)
        a += 360.0F;
    return a;
}

float yawOf(const glm::vec3& direction) {
    return glm::degrees(std::atan2(-direction.x, -direction.z));
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------------------------

namespace {
/** A squad mate fell: the others' morale takes a hit (more when they saw it close by). */
void squadLoss(AIWorld& w, const Agent& victim, const float severity) {
    const auto* cfg = w.registry.tryGet<AIAgentComponent>(victim.entity);
    if (cfg == nullptr || cfg->squad == 0)
        return;
    if (const SquadInfo* squad = w.squads.find(cfg->squad))
        for (const std::uint64_t memberId : squad->members) {
            Agent* member = w.findAgent(memberId);
            if (member == nullptr || member == &victim || member->dead)
                continue;
            const float near = glm::distance(member->pos, victim.pos) < 30.0F ? 1.0F : 0.5F;
            member->morale = std::max(0.0F, member->morale - severity * near);
        }
}
} // namespace

Relation AIWorld::relationOf(const std::uint8_t a, const std::uint8_t b) const {
    if (a == b)
        return Relation::Friendly;
    if (const auto it = customRelations.find(static_cast<std::uint16_t>((a << 8U) | b)); it != customRelations.end())
        return it->second;
    if (a < 8 && b < 8)
        return relations[a][b];
    return Relation::Neutral;
}

glm::vec3 AIWorld::worldPosition(const Entity entity) const {
    const auto* transform = registry.tryGet<Transform>(entity);
    return transform != nullptr ? toGlm(transform->worldPosition()) : glm::vec3(0.0F);
}

Agent* AIWorld::findAgent(const ObjectId id) {
    const auto it = agentById.find(id);
    return it == agentById.end() ? nullptr : it->second;
}

const TargetInfo* AIWorld::findTarget(const ObjectId id) const {
    const auto it = targetIndex.find(id);
    return it == targetIndex.end() ? nullptr : &targets[it->second];
}

void AIWorld::nearbyTargets(const glm::vec3& center, const float radius, std::vector<const TargetInfo*>& out) const {
    const int x0 = static_cast<int>(std::floor((center.x - radius) / TargetCell));
    const int x1 = static_cast<int>(std::floor((center.x + radius) / TargetCell));
    const int z0 = static_cast<int>(std::floor((center.z - radius) / TargetCell));
    const int z1 = static_cast<int>(std::floor((center.z + radius) / TargetCell));
    const float r2 = radius * radius;
    for (int z = z0; z <= z1; ++z)
        for (int x = x0; x <= x1; ++x) {
            const auto it = targetGrid.find((static_cast<std::int64_t>(x) << 32) ^ static_cast<std::uint32_t>(z));
            if (it == targetGrid.end())
                continue;
            for (const std::uint32_t index : it->second) {
                const TargetInfo& t = targets[index];
                const float dx = t.position.x - center.x;
                const float dz = t.position.z - center.z;
                if (dx * dx + dz * dz <= r2)
                    out.push_back(&t);
            }
        }
}

void AIWorld::emitStimulus(const Stimulus& stimulus) {
    Stimulus copy = stimulus;
    copy.time = now;
    stimuli.push_back(copy);
}

RayResult AIWorld::rayTest(const glm::vec3& from, const glm::vec3& to, const ObjectId ignore, const ObjectId allowed) {
    const glm::vec3 delta = to - from;
    const float length = glm::length(delta);
    if (length < 1e-3F)
        return RayResult::Clear;
    if (raysLeft <= 0)
        return RayResult::Unknown;
    --raysLeft;
    const auto hit = scene.physics().raycast(toVec3(from), toVec3(delta / length), length, ignore);
    if (!hit || hit->distance >= length - 0.25F)
        return RayResult::Clear;
    return hit->actor.id() != allowed ? RayResult::Blocked : RayResult::Clear;
}

bool AIWorld::rayBlocked(const glm::vec3& from, const glm::vec3& to, const ObjectId ignore, const ObjectId allowed) {
    // Out of budget counts as clear here: callers are move-goal heuristics that re-check later anyway.
    return rayTest(from, to, ignore, allowed) == RayResult::Blocked;
}

void AIWorld::setMode(Agent& agent, const AgentMode mode) {
    if (agent.mode == mode)
        return;
    const AgentMode previous = agent.mode;
    agent.mode = mode;
    if (previous == AgentMode::Combat) {
        cover.release(agent.id);
        tokens.release(agent.id);
        agent.coverPhase = CoverPhase::None;
        agent.coverId = 0;
        agent.burstLeft = 0;
        agent.hasToken = false;
    }
    AIModeChangedEvent event;
    event.agent = scene.findActor(agent.id);
    event.from = previous;
    event.to = mode;
    event.target = scene.findActor(agent.targetId);
    EventBus::global().publish(event);
}

void AIWorld::damageAgent(Agent& victim, const float amount, const ObjectId attacker, const glm::vec3& point) {
    damageAgent(victim, amount, attacker, point, HitZone::Unknown);
}

void AIWorld::damageAgent(Agent& victim, float amount, const ObjectId attacker, const glm::vec3& point, HitZone zone) {
    if (victim.dead || amount <= 0.0F)
        return;
    const auto* cfgPtr = registry.tryGet<AIAgentComponent>(victim.entity);
    if (zone == HitZone::Unknown) {
        const bool onBody = point != glm::vec3(0.0F) && flatDistance(point, victim.pos) < 1.5F;
        zone = onBody && cfgPtr != nullptr ? classifyHit(victim.pos, victim.yaw, cfgPtr->eyeHeight, victim.crouched, point)
                                           : HitZone::Torso;
    }
    if (settings.hitZones)
        amount *= zoneDamageMultiplier(zone);
    // Blood where the round struck (on the ground below it): a trace others can find later.
    if (settings.traces) {
        const glm::vec3 drop = point != glm::vec3(0.0F) ? glm::vec3(point.x, victim.pos.y, point.z) : victim.pos;
        if (glm::distance(drop, victim.lastBloodPos) > 0.75F) {
            traces.add(TraceType::Blood, drop, now, victim.id, cfgPtr != nullptr ? cfgPtr->faction : 0);
            victim.lastBloodPos = drop;
        }
    }
    if (victim.downed) {
        // Stray rounds still hurt a downed agent; empty means dead.
        victim.downedHealth -= amount;
        victim.lastDamageAt = now;
        victim.lastAttacker = attacker;
        if (victim.downedHealth <= 0.0F)
            killAgent(victim, attacker);
        return;
    }
    victim.health -= amount;
    victim.lastDamageAt = now;
    victim.underFireUntil = now + 4.0F;
    victim.lastAttacker = attacker;
    victim.suppression = std::min(1.0F, victim.suppression + 0.5F);
    victim.morale = std::max(0.0F, victim.morale - 0.12F);
    victim.bandageProgress = 0.0F;
    if (settings.hitZones && victim.health > 0.0F) {
        // How the wound changes the soldier ("NPC injuries and survival").
        switch (zone) {
        case HitZone::Legs:
            victim.legWound = true;
            victim.bleedRate += 0.5F;
            break;
        case HitZone::WeaponArm:
            victim.weaponArmWound = true;
            victim.bleedRate += 0.3F;
            victim.staggerUntil = std::max(victim.staggerUntil, now + 0.25F);
            break;
        case HitZone::SupportArm:
            victim.supportArmWound = true;
            victim.bleedRate += 0.25F;
            break;
        case HitZone::Head: victim.staggerUntil = std::max(victim.staggerUntil, now + 1.0F); break;
        default:
            victim.bleedRate += 0.4F;
            victim.staggerUntil = std::max(victim.staggerUntil, now + 0.3F + 0.4F * std::min(amount / 30.0F, 1.0F));
            break;
        }
        // The shock throws the aim off a little (not a full reset: that made every hit a free miss streak).
        victim.acquiredAt = std::max(victim.acquiredAt, now - 1.0F);
        AIWoundEvent wound;
        wound.agent = scene.findActor(victim.id);
        wound.attacker = scene.findActor(attacker);
        wound.zone = zone;
        wound.amount = amount;
        EventBus::global().publish(wound);
        // Call for help: comrades hear it (and a radio carries it further).
        Stimulus shout;
        shout.type = StimulusType::Voice;
        shout.position = victim.pos;
        shout.loudness = 30.0F;
        shout.source = victim.id;
        shout.sourceFaction = cfgPtr != nullptr ? cfgPtr->faction : 0;
        emitStimulus(shout);
    }
    // Being shot is the best sighting there is: the agent knows who and roughly where.
    if (attacker != 0) {
        if (const TargetInfo* shooter = findTarget(attacker)) {
            TargetRecord& record = victim.memory.touch(attacker, shooter->faction);
            record.awareness = 1.0F;
            record.confirmed = true;
            record.lastKnownPosition = shooter->position;
            record.lastSeenTime = now;
            record.threat += 3.0F;
            if (cfgPtr != nullptr)
                reportIntel(cfgPtr->faction, shooter->position, 2.0F);
        }
    }
    raiseAlert(victim, AlertLevel::Searching, 90.0F);
    if (victim.health <= 0.0F) {
        if (canBeDowned(victim))
            downAgent(victim, attacker);
        else
            killAgent(victim, attacker);
    }
}

bool AIWorld::canBeDowned(const Agent& victim) const {
    const auto* cfg = registry.tryGet<AIAgentComponent>(victim.entity);
    if (cfg == nullptr || cfg->bleedOutSeconds <= 0.0F || cfg->squad == 0 || victim.timesDowned >= 2)
        return false;
    const SquadInfo* squad = squads.find(cfg->squad);
    if (squad == nullptr)
        return false;
    // Somebody must be left to help it.
    for (const std::uint64_t memberId : squad->members) {
        if (memberId == victim.id)
            continue;
        const auto it = agentById.find(memberId);
        if (it == agentById.end())
            continue;
        const Agent* member = it->second;
        if (!member->dead && !member->downed)
            return true;
    }
    return false;
}

void AIWorld::downAgent(Agent& victim, const ObjectId attacker) {
    const auto& cfg = registry.get<AIAgentComponent>(victim.entity);
    victim.downed = true;
    ++victim.timesDowned;
    victim.health = 0.0F;
    victim.downedHealth = std::max(cfg.downedHealth, 1.0F);
    victim.downedUntil = now + cfg.bleedOutSeconds;
    victim.reviveProgress = 0.0F;
    victim.rescueTarget = 0;
    victim.rescueRole = RescueRole::None;
    victim.hasGuardGoal = false;
    victim.lastAttacker = attacker;
    cover.release(victim.id);
    tokens.release(victim.id);
    victim.nav.stop();
    victim.move.active = false;
    victim.targetId = 0;
    victim.targetVisible = false;
    setMode(victim, AgentMode::Downed);
    victim.bleedRate = 0.0F;
    squadLoss(*this, victim, 0.15F);
    if (auto* input = registry.tryGet<CharacterControllerInput>(victim.entity)) {
        input->desiredVelocity = Vec3{};
        input->crouch = true;
    }
    AIDownedEvent event;
    event.agent = scene.findActor(victim.id);
    event.attacker = scene.findActor(attacker);
    EventBus::global().publish(event);
}

void AIWorld::reviveAgent(Agent& wounded, const ObjectId helper) {
    if (!wounded.downed || wounded.dead)
        return;
    const auto& cfg = registry.get<AIAgentComponent>(wounded.entity);
    wounded.downed = false;
    wounded.health = std::max(cfg.health * std::clamp(cfg.revivedHealthFraction, 0.05F, 1.0F), 1.0F);
    wounded.reviveProgress = 0.0F;
    wounded.underFireUntil = -1e9F;
    wounded.lastDamageAt = now;
    wounded.targetId = 0;
    wounded.nextSense = now;
    setMode(wounded, AgentMode::Idle);
    // Whoever worked on it is free again.
    for (auto& [entity, other] : agents)
        if (other->rescueTarget == wounded.id) {
            other->rescueTarget = 0;
            other->rescueRole = RescueRole::None;
            other->hasGuardGoal = false;
            other->reviveProgress = 0.0F;
        }
    AIRescueEvent event;
    event.wounded = scene.findActor(wounded.id);
    event.helper = scene.findActor(helper);
    event.phase = RescuePhase::Revived;
    EventBus::global().publish(event);
}

void AIWorld::killAgent(Agent& victim, const ObjectId killer) {
    if (victim.dead)
        return;
    victim.dead = true;
    victim.downed = false;
    victim.health = 0.0F;
    // Anyone on their way to help it stands down.
    for (auto& [entity, other] : agents)
        if (other->rescueTarget == victim.id) {
            other->rescueTarget = 0;
            other->rescueRole = RescueRole::None;
            other->hasGuardGoal = false;
        }
    cover.release(victim.id);
    tokens.release(victim.id);
    if (const auto* cfg = registry.tryGet<AIAgentComponent>(victim.entity))
        squads.leave(cfg->squad, victim.id);
    victim.nav.stop();
    victim.move.active = false;
    setMode(victim, AgentMode::Dead);
    victim.bleedRate = 0.0F;
    if (settings.traces) {
        traces.removeOwned(victim.id, TraceType::Body);
        traces.add(TraceType::Body, victim.pos, now, victim.id, registry.tryGet<AIAgentComponent>(victim.entity) != nullptr
                                                                    ? registry.get<AIAgentComponent>(victim.entity).faction
                                                                    : 0);
    }
    squadLoss(*this, victim, 0.25F);
    if (auto* input = registry.tryGet<CharacterControllerInput>(victim.entity)) {
        input->desiredVelocity = Vec3{};
        input->crouch = false;
    }
    AIDeathEvent event;
    event.agent = scene.findActor(victim.id);
    event.killer = scene.findActor(killer);
    EventBus::global().publish(event);
}

// ---------------------------------------------------------------------------------------------
// Agent operations
// ---------------------------------------------------------------------------------------------

namespace ops {

BT::Status moveTo(AgentCtx& c, const glm::vec3& goal, const float speed, const bool crouch) {
    Agent& a = c.agent;
    const bool continuing = a.move.active && a.moveFrame + 1 >= c.world.frame;
    if (!continuing || flatDistance(a.move.goal, goal) > 0.5F) {
        a.arrived = false;
        a.pathFailed = false;
    }
    a.move.active = true;
    a.moveFrame = c.world.frame;
    a.move.goal = goal;
    a.move.speed = speed;
    a.move.crouch = crouch;
    if (a.arrived)
        return BT::Status::Success;
    if (a.pathFailed)
        return BT::Status::Failure;
    return BT::Status::Running;
}

void stop(AgentCtx& c, const bool crouch) {
    c.agent.move.active = false;
    c.agent.move.crouch = crouch;
}

void look(AgentCtx& c, const glm::vec3& point) {
    c.agent.hasLook = true;
    c.agent.lookTarget = point;
}

bool requestToken(AgentCtx& c) {
    Agent& a = c.agent;
    const int squadSize = a.squadSize;
    // Tokens keep fights fair for the player (only a few shoot at you at once, the rest flank/suppress).
    // Against other AI there is nobody to be fair to: everyone with a shot takes it.
    const TargetInfo* target = c.world.findTarget(a.targetId);
    const int maxHolders = target != nullptr && target->agent ? std::max(squadSize, 1) : squadSize >= 4 ? 3 : 2;
    const bool granted = c.world.tokens.request(a.targetId, a.id, c.world.now, maxHolders, 2.5F);
    a.hasToken = granted;
    if (granted) {
        a.tokenDeniedSince = -1.0F;
    } else {
        if (a.tokenDeniedSince < 0.0F)
            a.tokenDeniedSince = c.world.now;
        a.tokenRetryAt = c.world.now + 0.8F;
    }
    return granted;
}

float healthFraction(const AgentCtx& c) {
    return std::clamp(c.agent.health / std::max(c.cfg.health, 1.0F), 0.0F, 1.0F);
}

bool inWeaponRange(const AgentCtx& c) {
    return c.agent.targetDist <= c.cfg.weaponRange;
}

glm::vec3 targetAimPoint(const AgentCtx& c) {
    const Agent& a = c.agent;
    float height = 1.2F;
    if (const TargetInfo* t = c.world.findTarget(a.targetId))
        height = t->aimHeight;
    return a.targetPos + glm::vec3(0.0F, height, 0.0F);
}

void fire(AgentCtx& c, const glm::vec3& aimPoint, const bool suppress) {
    Agent& a = c.agent;
    AIWorld& w = c.world;
    look(c, aimPoint);
    // Only shoot once the body is turned towards the target.
    const glm::vec3 toAim = aimPoint - a.pos;
    const float yawError = std::abs(wrapDegrees(yawOf(toAim) - a.yaw));
    if (yawError > 25.0F || w.now < a.staggerUntil || w.now < a.reloadUntil)
        return;
    if (c.cfg.magazineSize > 0 && a.ammo <= 0) {
        // Empty: reload (slower with a wounded arm). The game hears the magazine change as a trace chance.
        const float slow = a.weaponArmWound ? 1.6F : a.supportArmWound ? 1.3F : 1.0F;
        a.reloadUntil = w.now + c.cfg.reloadSeconds * slow;
        a.ammo = c.cfg.magazineSize;
        a.burstLeft = 0;
        return;
    }
    if (a.burstLeft <= 0) {
        if (a.burstPause > 0.0F)
            return;
        a.burstLeft = std::max(1, c.cfg.burstSize + static_cast<int>(randomFloat(w.rng, -1.0F, 1.5F)));
    }
    if (a.fireCooldown > 0.0F)
        return;
    a.fireCooldown = 1.0F / (std::max(c.cfg.fireRate, 0.5F) * (a.weaponArmWound ? 0.7F : 1.0F));
    --a.burstLeft;
    if (c.cfg.magazineSize > 0)
        --a.ammo;
    if (a.burstLeft <= 0)
        a.burstPause = randomFloat(w.rng, 0.35F, 1.1F) * (1.4F - 0.8F * c.cfg.aggression);
    a.lastFiredAt = w.now;

    const glm::vec3 origin = a.pos + glm::vec3(0.0F, c.cfg.eyeHeight * 0.92F, 0.0F) + a.forward() * 0.35F;
    glm::vec3 direction = aimPoint - origin;
    const float distance = std::max(glm::length(direction), 0.1F);
    direction /= distance;

    // Aim error: the first shots of an engagement miss on purpose (reaction time), tight afterwards.
    const float warmup = 1.2F + 2.0F * c.cfg.accuracy;
    const float aimError = std::clamp(1.0F - (w.now - a.acquiredAt) / warmup, 0.0F, 1.0F);
    const bool moving = glm::length(glm::vec2(a.vel.x, a.vel.z)) > 0.6F;
    // The cone is an angle, so the spread on the target already grows with distance. Accuracy 0.5 gives
    // ~1.2 degrees: about a metre of spread at 40 m, a fair share of hits on a man standing in the open.
    // (The old 4-7.5 degrees times a distance factor meant ~5 m of spread at 40 m: AI fights were 2.5% hits.)
    float coneDegrees = glm::mix(2.2F, 0.15F, std::clamp(c.cfg.accuracy, 0.0F, 1.0F));
    coneDegrees *= (1.0F + distance / 150.0F) * (1.0F + 2.0F * aimError) * (moving ? 1.5F : 1.0F);
    // The player gets a little more slack than other AI (the first rounds of a contact still miss).
    if (const TargetInfo* target = w.findTarget(a.targetId); target != nullptr && !target->agent)
        coneDegrees *= 1.35F;
    // Wounds and incoming fire: more recoil and sway, a flinching aim.
    coneDegrees *= (a.weaponArmWound ? 1.9F : 1.0F) * (a.supportArmWound ? 1.4F : 1.0F) * (1.0F + 0.8F * a.suppression);
    if (suppress)
        coneDegrees = std::max(coneDegrees, 1.5F) * 2.5F;
    // Uniform direction inside the cone.
    const float angle = glm::radians(coneDegrees) * std::sqrt(randomFloat(w.rng, 0.0F, 1.0F));
    const float around = randomFloat(w.rng, 0.0F, 2.0F * Pi);
    glm::vec3 up{0.0F, 1.0F, 0.0F};
    glm::vec3 right = glm::cross(direction, up);
    if (glm::dot(right, right) < 1e-6F)
        right = glm::vec3(1.0F, 0.0F, 0.0F);
    right = glm::normalize(right);
    up = glm::normalize(glm::cross(right, direction));
    const glm::vec3 shotDirection =
        glm::normalize(direction * std::cos(angle) + (right * std::cos(around) + up * std::sin(around)) * std::sin(angle));

    const float range = c.cfg.weaponRange * 1.15F;
    const auto hit = w.scene.physics().raycast(toVec3(origin), toVec3(shotDirection), range, a.id);
    const glm::vec3 end = hit ? toGlm(hit->point) : origin + shotDirection * range;

    AIShotEvent shot;
    shot.shooter = w.scene.findActor(a.id);
    shot.origin = toVec3(origin);
    shot.end = toVec3(end);
    shot.damage = c.cfg.damage;
    if (hit) {
        shot.hit = hit->actor;
        shot.normal = hit->normal;
    }
    EventBus::global().publish(shot);

    Stimulus bang;
    bang.type = StimulusType::Gunshot;
    bang.position = origin;
    bang.loudness = 140.0F;
    bang.source = a.id;
    bang.sourceFaction = c.cfg.faction;
    w.emitStimulus(bang);

    // Rounds cracking past hostile agents suppress them (near misses within 2.5 m of the line).
    {
        const glm::vec3 seg = end - origin;
        const float segLen2 = std::max(glm::dot(seg, seg), 1e-4F);
        for (auto& [entity, other] : w.agents) {
            Agent& o = *other;
            if (&o == &a || o.dead || o.downed)
                continue;
            const glm::vec3 chest = o.pos + glm::vec3(0.0F, 1.1F, 0.0F);
            const float t = std::clamp(glm::dot(chest - origin, seg) / segLen2, 0.0F, 1.0F);
            const float d = glm::distance(origin + seg * t, chest);
            if (d > 2.5F)
                continue;
            const auto* oc = w.registry.tryGet<AIAgentComponent>(entity);
            if (oc == nullptr || !w.hostile(c.cfg.faction, oc->faction))
                continue;
            o.suppression = std::min(1.0F, o.suppression + 0.22F * (1.0F - d / 2.5F));
            o.underFireUntil = std::max(o.underFireUntil, w.now + 1.5F);
        }
    }

    if (!hit)
        return;
    const ObjectId victimId = hit->actor.id();
    // Damage falls off past two thirds of the weapon range.
    const float falloff = 1.0F - 0.5F * std::clamp((hit->distance / c.cfg.weaponRange - 0.66F) / 0.34F, 0.0F, 1.0F);
    if (Agent* victim = w.findAgent(victimId)) {
        const auto* victimCfg = w.registry.tryGet<AIAgentComponent>(victim->entity);
        if (victimCfg != nullptr && w.hostile(c.cfg.faction, victimCfg->faction))
            w.damageAgent(*victim, c.cfg.damage * falloff, a.id, toGlm(hit->point), HitZone::Unknown);
        return;
    }
    if (const TargetInfo* target = w.findTarget(victimId)) {
        if (w.hostile(c.cfg.faction, target->faction)) {
            AIDamageEvent event;
            event.victim = hit->actor;
            event.attacker = shot.shooter;
            event.amount = c.cfg.damage * falloff;
            event.point = hit->point;
            EventBus::global().publish(event);
        }
    }
}

} // namespace ops

// ---------------------------------------------------------------------------------------------
// Frame update
// ---------------------------------------------------------------------------------------------

namespace {

/** Creates, refreshes and retires agents so that `agents` mirrors the enabled AIAgentComponents. */
void syncAgents(AIWorld& w) {
    static thread_local std::vector<Entity> present;
    present.clear();
    std::size_t known = 0;
    w.registry.view<AIAgentComponent, Transform>([&](const Entity entity, AIAgentComponent& cfg, Transform&) {
        if (!cfg.enabled)
            return;
        present.push_back(entity);
        if (w.agents.contains(entity))
            ++known;
    });
    // Nothing appeared or vanished: the common case costs one view.
    if (known == present.size() && known == w.agents.size())
        return;
    std::unordered_set<Entity> presentSet(present.begin(), present.end());
    for (auto it = w.agents.begin(); it != w.agents.end();) {
        const bool alive = presentSet.contains(it->first);
        if (!alive) {
            Agent& gone = *it->second;
            // A body carried away / despawned takes its trace along; a radio that vanished stays silent.
            w.traces.removeOwned(gone.id, TraceType::Body);
            if (const auto radio = w.radioUnits.find(gone.id); radio != w.radioUnits.end())
                radio->second.gone = true;
            w.agentById.erase(gone.id);
            w.cover.release(gone.id);
            w.tokens.release(gone.id);
            if (const auto* cfg = w.registry.tryGet<AIAgentComponent>(it->first))
                w.squads.leave(cfg->squad, gone.id);
            it = w.agents.erase(it);
        } else {
            ++it;
        }
    }
    for (const Entity entity : present) {
        if (w.agents.contains(entity))
            continue;
        const GameObject* object = w.scene.findByEntity(entity);
        if (object == nullptr)
            continue;
        auto& cfg = w.registry.get<AIAgentComponent>(entity);
        auto agent = std::make_unique<Agent>();
        agent->entity = entity;
        agent->id = SceneAccess::objectId(*object);
        agent->health = cfg.health;
        agent->ammo = std::max(cfg.magazineSize, 0);
        agent->pos = w.worldPosition(entity);
        agent->home = agent->pos;
        agent->homeSet = true;
        agent->yaw = w.registry.get<Transform>(entity).rotation.y();
        agent->tree = buildBehavior(cfg.archetype);
        agent->nextSense = w.now + randomFloat(w.rng, 0.0F, 0.12F);
        agent->lastSenseTime = w.now;
        agent->nav.configure(NavAgentConfig{
            .radius = w.registry.has<CharacterControllerComponent>(entity)
                          ? w.registry.get<CharacterControllerComponent>(entity).radius
                          : w.navSettings.agentRadius});
        agent->seenStimulus = w.stimulusBase + w.stimuli.size();
        w.squads.join(cfg.squad, agent->id);
        w.agentById[agent->id] = agent.get();
        w.agents.emplace(entity, std::move(agent));
    }
}

void snapshotTargets(AIWorld& w) {
    w.targets.clear();
    w.targetIndex.clear();
    for (auto& [cell, list] : w.targetGrid)
        list.clear();
    const auto describe = [&](const Entity entity, const std::uint8_t faction, const float aimHeight,
                              const float headHeight, const float visibility, const float noise,
                              const float priority, const bool isAgent) {
        const GameObject* object = w.scene.findByEntity(entity);
        if (object == nullptr)
            return;
        TargetInfo t;
        t.entity = entity;
        t.id = SceneAccess::objectId(*object);
        t.faction = faction;
        t.position = w.worldPosition(entity);
        t.aimHeight = aimHeight;
        t.headHeight = headHeight;
        t.priority = priority;
        t.agent = isAgent;
        const auto previous = w.lastPositions.find(entity);
        if (previous != w.lastPositions.end() && w.dt > 1e-5F)
            t.velocity = (t.position - previous->second) / w.dt;
        if (const auto* state = w.registry.tryGet<CharacterControllerState>(entity)) {
            t.velocity = toGlm(state->velocity);
            t.crouched = state->crouched;
        }
        t.speed = glm::length(glm::vec2(t.velocity.x, t.velocity.z));
        // Stealth: crouching, standing still and camouflage shorten the distance at which it is noticed.
        float stealth = visibility;
        if (t.crouched)
            stealth *= 0.6F;
        if (t.speed < 0.3F)
            stealth *= 0.8F;
        else if (t.speed > 4.0F)
            stealth *= 1.25F;
        t.stealth = stealth;
        t.noise = noise;
        if (const auto found = w.agents.find(entity); found != w.agents.end()) {
            const Agent& agent = *found->second;
            t.dead = agent.dead;
            t.downed = agent.downed;
            t.yaw = agent.yaw;
        } else if (const auto* transform = w.registry.tryGet<Transform>(entity)) {
            t.yaw = transform->rotation.y();
        }
        t.crouchedPose = t.crouched;
        t.eyeHeight = headHeight - 0.1F;
        w.targetIndex[t.id] = w.targets.size();
        const int cx = static_cast<int>(std::floor(t.position.x / AIWorld::TargetCell));
        const int cz = static_cast<int>(std::floor(t.position.z / AIWorld::TargetCell));
        w.targetGrid[(static_cast<std::int64_t>(cx) << 32) ^ static_cast<std::uint32_t>(cz)].push_back(
            static_cast<std::uint32_t>(w.targets.size()));
        w.targets.push_back(t);
    };
    w.registry.view<AIPerceivableComponent, Transform>([&](const Entity entity, AIPerceivableComponent& p, Transform&) {
        if (p.enabled)
            describe(entity, p.faction, p.aimHeight, p.headHeight, p.visibility, p.noise, p.priority,
                     w.registry.has<AIAgentComponent>(entity));
    });
    w.registry.view<AIAgentComponent, Transform>([&](const Entity entity, AIAgentComponent& cfg, Transform&) {
        const auto* perceivable = w.registry.tryGet<AIPerceivableComponent>(entity);
        if (cfg.enabled && (perceivable == nullptr || !perceivable->enabled))
            describe(entity, cfg.faction, cfg.eyeHeight * 0.75F, cfg.eyeHeight, 1.0F, 1.0F, 1.0F, true);
    });
    std::erase_if(w.targetGrid, [](const auto& kv) { return kv.second.empty(); });
    for (const TargetInfo& t : w.targets)
        w.lastPositions[t.entity] = t.position;
    // Footsteps: anything that moves makes noise agents may hear.
    for (const TargetInfo& t : w.targets) {
        if (t.dead || t.speed < 1.0F)
            continue;
        float& timer = w.footstepTimers[t.entity];
        timer -= w.dt;
        if (timer > 0.0F)
            continue;
        timer = 0.45F;
        float loudness = t.speed > 4.0F ? 15.0F : t.speed > 2.2F ? 8.0F : 4.0F;
        if (t.crouched)
            loudness *= 0.4F;
        Stimulus step;
        step.type = StimulusType::Footstep;
        step.position = t.position;
        step.loudness = loudness * t.noise;
        step.source = t.id;
        step.sourceFaction = t.faction;
        w.emitStimulus(step);
    }
}

void trimStimuli(AIWorld& w) {
    const float cutoff = w.now - 1.5F;
    const auto old = std::find_if(w.stimuli.begin(), w.stimuli.end(), [&](const Stimulus& s) { return s.time >= cutoff; });
    const auto removed = static_cast<std::uint64_t>(old - w.stimuli.begin());
    w.stimuli.erase(w.stimuli.begin(), old);
    w.stimulusBase += removed;
}

void processBulletImpacts(AIWorld& w) {
    if (!w.settings.bulletImpactsHurtAgents)
        return;
    const auto impacts = w.scene.physics().bulletImpacts();
    if (impacts.empty())
        return;
    const auto signature = [](const BulletImpact& i) {
        std::uint64_t h = 1469598103934665603ULL;
        for (const float v : {i.origin.x(), i.origin.y(), i.origin.z(), i.point.x(), i.point.y(), i.point.z()}) {
            std::uint32_t bits;
            std::memcpy(&bits, &v, sizeof(bits));
            h = (h ^ bits) * 1099511628211ULL;
        }
        return (h ^ i.target) * 1099511628211ULL;
    };
    if (!w.impactsPrimed) {
        // Whatever was shot before the AI started is history.
        w.lastImpactSignature = signature(impacts.back());
        w.impactsPrimed = true;
        return;
    }
    std::size_t first = impacts.size();
    while (first > 0 && signature(impacts[first - 1]) != w.lastImpactSignature)
        --first;
    for (std::size_t i = first; i < impacts.size(); ++i) {
        const BulletImpact& impact = impacts[i];
        Stimulus bang;
        bang.type = StimulusType::Gunshot;
        bang.position = toGlm(impact.origin);
        bang.loudness = 130.0F;
        bang.sourceFaction = AIFaction::Player;
        // The shooter is whichever perceivable stands where the shot started.
        for (const TargetInfo& t : w.targets) {
            if (!t.agent && glm::distance(t.position + glm::vec3(0, 1.5F, 0), bang.position) < 3.0F) {
                bang.source = t.id;
                bang.sourceFaction = t.faction;
            }
        }
        w.emitStimulus(bang);
        if (impact.target != NullObjectId) {
            if (Agent* victim = w.findAgent(impact.target))
                w.damageAgent(*victim, w.settings.bulletDamage, bang.source, toGlm(impact.point), HitZone::Unknown);
        }
        // Near misses suppress whoever the round cracked past.
        const glm::vec3 from = toGlm(impact.origin);
        const glm::vec3 seg = toGlm(impact.point) - from;
        const float segLen2 = std::max(glm::dot(seg, seg), 1e-4F);
        for (auto& [entity, other] : w.agents) {
            Agent& o = *other;
            if (o.dead || o.downed || o.id == impact.target)
                continue;
            const glm::vec3 chest = o.pos + glm::vec3(0.0F, 1.1F, 0.0F);
            const float t = std::clamp(glm::dot(chest - from, seg) / segLen2, 0.0F, 1.0F);
            const float d = glm::distance(from + seg * t, chest);
            if (d < 2.5F) {
                o.suppression = std::min(1.0F, o.suppression + 0.25F * (1.0F - d / 2.5F));
                o.underFireUntil = std::max(o.underFireUntil, w.now + 1.5F);
            }
        }
    }
    w.lastImpactSignature = signature(impacts.back());
}

/**
 * Fraction of a target that is visible from `eye`, from rays to its chest, head and legs. A fully exposed
 * upper body skips the leg ray. Results are cached per target while neither side moved much, and when the
 * ray budget is spent the last known value is used (never "assume visible": that saw through walls).
 */
float exposureOf(AIWorld& w, Agent& a, const glm::vec3& eye, const TargetInfo& t) {
    Agent::ExposureCache* slot = nullptr;
    Agent::ExposureCache* oldest = &a.exposureCache[0];
    for (Agent::ExposureCache& entry : a.exposureCache) {
        if (entry.target == t.id)
            slot = &entry;
        if (entry.time < oldest->time)
            oldest = &entry;
    }
    if (slot != nullptr) {
        const float age = w.now - slot->time;
        const float moved = glm::distance(slot->eye, eye) + glm::distance(slot->targetPos, t.position);
        if (age < 0.12F || (age < 0.35F && moved < 0.25F))
            return slot->exposure;
    }
    const glm::vec3 chest = t.position + glm::vec3(0, t.aimHeight, 0);
    const glm::vec3 head = t.position + glm::vec3(0, t.headHeight, 0);
    const glm::vec3 legs = t.position + glm::vec3(0, 0.45F, 0);
    float visible = 0.0F;
    bool unknown = false;
    const auto sample = [&](const glm::vec3& point, const float weight) {
        const RayResult r = w.rayTest(eye, point, a.id, t.id);
        if (r == RayResult::Clear)
            visible += weight;
        else if (r == RayResult::Unknown)
            unknown = true;
        return r;
    };
    const RayResult chestResult = sample(chest, 0.5F);
    const RayResult headResult = sample(head, 0.3F);
    if (chestResult == RayResult::Clear && headResult == RayResult::Clear)
        visible = 1.0F;
    else if (!unknown)
        sample(legs, 0.2F);
    if (unknown)
        return slot != nullptr && w.now - slot->time < 1.0F ? slot->exposure : 0.0F;
    if (slot == nullptr)
        slot = oldest;
    *slot = Agent::ExposureCache{t.id, eye, t.position, visible, w.now};
    return visible;
}

void shareSighting(AIWorld& w, Agent& a, const AIAgentComponent& cfg, const TargetRecord& record) {
    if (cfg.squad == 0)
        return;
    w.squads.shareTarget(cfg.squad, record.id, record.lastKnownPosition, w.now);
    const SquadInfo* squad = w.squads.find(cfg.squad);
    if (squad == nullptr)
        return;
    for (const std::uint64_t memberId : squad->members) {
        if (memberId == a.id)
            continue;
        AIWorld::SquadMessage message;
        message.deliverAt = w.now + randomFloat(w.rng, 0.35F, 0.9F); // radio / shout latency
        message.squad = cfg.squad;
        message.sender = a.id;
        message.target = record.id;
        message.targetFaction = record.faction;
        message.position = record.lastKnownPosition;
        w.squadMessages.push_back(message);
    }
}

void deliverSquadMessages(AIWorld& w) {
    for (std::size_t i = 0; i < w.squadMessages.size();) {
        const AIWorld::SquadMessage& m = w.squadMessages[i];
        if (m.deliverAt > w.now) {
            ++i;
            continue;
        }
        if (const SquadInfo* squad = w.squads.find(m.squad)) {
            const Agent* sender = w.findAgent(m.sender);
            const bool senderJammed = sender != nullptr && w.jammed(sender->pos);
            for (const std::uint64_t memberId : squad->members) {
                if (memberId == m.sender)
                    continue;
                Agent* member = w.findAgent(memberId);
                if (member == nullptr || member->dead)
                    continue;
                // Jammed radio: only shouting range gets through.
                if (sender != nullptr && (senderJammed || w.jammed(member->pos)) &&
                    glm::distance(sender->pos, member->pos) > 35.0F)
                    continue;
                TargetRecord& record = member->memory.touch(m.target, m.targetFaction);
                if (record.awareness < 0.9F) {
                    record.awareness = 0.9F;
                    record.confirmed = true;
                    record.lastKnownPosition = m.position;
                    record.lastHeardTime = w.now;
                    record.lastSeenTime = std::max(record.lastSeenTime, w.now - 1.0F);
                }
            }
        }
        w.squadMessages[i] = w.squadMessages.back();
        w.squadMessages.pop_back();
    }
}

void senseAgent(AIWorld& w, Agent& a, AIAgentComponent& cfg) {
    const float dtSense = std::max(w.now - a.lastSenseTime, 1e-3F);
    a.lastSenseTime = w.now;
    const glm::vec3 eye = a.pos + glm::vec3(0.0F, cfg.eyeHeight, 0.0F);
    SightParams sight;
    sight.range = cfg.sightRange;
    sight.fov = cfg.fieldOfView;
    AwarenessParams awarenessParams;
    // A soldier who knows something is wrong looks harder and reacts faster.
    static constexpr float AlertSight[4] = {1.0F, 1.12F, 1.2F, 1.3F};
    static constexpr float AlertReaction[4] = {1.0F, 0.8F, 0.7F, 0.6F};
    const auto level = static_cast<std::size_t>(a.alert);
    awarenessParams.reactionTime = cfg.reactionTime * AlertReaction[level];
    const float alertness = AlertSight[level];
    // A moving head: while looking at something the gaze is where the body faces.
    const glm::vec3 forward = a.forward();

    // Sight, in two passes. The cone/range test is cheap and runs for everybody; line-of-sight rays (the
    // expensive part) go to the few targets that matter most this tick: the current target, whoever shot
    // it, targets already visible, then the ones that were not tested for the longest time. The rest keep
    // their state until their turn (a fraction of a second), so a 50-vs-50 fight costs a handful of rays
    // per agent instead of 150.
    struct Candidate {
        const TargetInfo* target;
        float distance;
        float rank;
    };
    static thread_local std::vector<Candidate> candidates;
    candidates.clear();
    const auto updateRecord = [&](const TargetInfo& t, const float distance, const float strength) {
        TargetRecord& record = a.memory.touch(t.id, t.faction);
        const float before = record.awareness;
        // Integrate over the time since this target was last tested (it may have waited a few ticks).
        const float elapsed = std::clamp(w.now - record.lastSampled, dtSense, 0.6F);
        record.lastSampled = w.now;
        record.visible = strength > 0.02F;
        record.awareness = stepAwareness(record.awareness, strength, elapsed, awarenessParams);
        record.distance = distance;
        if (record.visible) {
            record.lastKnownPosition = t.position;
            record.lastKnownVelocity = t.velocity;
            record.lastSeenTime = w.now;
            if (record.firstNoticedTime < -1e8F)
                record.firstNoticedTime = w.now;
        }
        if (record.awareness >= 1.0F && !record.confirmed) {
            record.confirmed = true;
            shareSighting(w, a, cfg, record);
            w.reportIntel(cfg.faction, t.position, 3.0F);
        } else if (record.confirmed && record.visible && before < 0.99F) {
            shareSighting(w, a, cfg, record);
        }
    };
    const auto rateThreat = [&](const TargetInfo& t, TargetRecord& record, const float distance) {
        record.threat = t.priority * (2.0F + (record.visible ? 3.0F : 0.0F) + (record.confirmed ? 1.0F : 0.0F)) /
                            (1.0F + distance * 0.04F) +
                        (t.id == a.lastAttacker && w.now - a.lastDamageAt < 6.0F ? 3.0F : 0.0F);
    };
    SightSample sample;
    sample.eye = eye;
    sample.forward = forward;
    sample.alertness = alertness;
    for (const TargetInfo& t : w.targets) {
        if (t.id == a.id || t.dead || t.downed || !w.hostile(cfg.faction, t.faction))
            continue;
        const float distance = glm::distance(t.position, a.pos);
        float strength = 0.0F;
        if (distance <= cfg.sightRange * 1.7F) {
            sample.target = t.position + glm::vec3(0.0F, t.aimHeight, 0.0F);
            sample.stealth = t.stealth;
            sample.exposure = 1.0F;
            strength = sightStrength(sight, sample);
        }
        TargetRecord* existing = a.memory.find(t.id);
        if (strength <= 0.0F) {
            // Out of the cone or range: no ray needed, it is simply not seen.
            if (existing != nullptr) {
                updateRecord(t, distance, 0.0F);
                rateThreat(t, *existing, distance);
            }
            continue;
        }
        float rank = std::min(w.now - (existing != nullptr ? existing->lastSampled : -1e9F), 3.0F) * 10.0F;
        if (t.id == a.targetId)
            rank += 100.0F;
        if (t.id == a.lastAttacker && w.now - a.lastDamageAt < 6.0F)
            rank += 50.0F;
        if (existing != nullptr && existing->visible)
            rank += 15.0F;
        rank -= distance * 0.05F;
        candidates.push_back({&t, distance, rank});
    }
    const std::size_t samples = std::min<std::size_t>(candidates.size(), w.raysLeft > 120 ? 4 : 3);
    std::partial_sort(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(samples), candidates.end(),
                      [](const Candidate& x, const Candidate& y) { return x.rank > y.rank; });
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const TargetInfo& t = *candidates[i].target;
        const float distance = candidates[i].distance;
        if (i < samples) {
            sample.target = t.position + glm::vec3(0.0F, t.aimHeight, 0.0F);
            sample.stealth = t.stealth;
            sample.exposure = exposureOf(w, a, eye, t);
            updateRecord(t, distance, sightStrength(sight, sample));
        } else if (TargetRecord* record = a.memory.find(t.id)) {
            // Not its turn: keep what it knew; a target that was visible is tracked until re-tested.
            record->distance = distance;
            if (record->visible) {
                record->lastKnownPosition = t.position;
                record->lastKnownVelocity = t.velocity;
                record->lastSeenTime = w.now;
            }
        } else {
            continue;
        }
        if (TargetRecord* record = a.memory.find(t.id))
            rateThreat(t, *record, distance);
    }

    // Hearing. Only the newest sound of each source counts per sense tick (a burst is one event), and in a
    // fight the gunfire of enemies it already sees tells nothing new: no occlusion rays for those.
    const std::size_t firstUnheard = a.seenStimulus > w.stimulusBase ? static_cast<std::size_t>(a.seenStimulus - w.stimulusBase) : 0;
    static thread_local std::vector<std::uint64_t> heardSources;
    heardSources.clear();
    bool investigateSet = false;
    for (std::size_t stimulusIndex = w.stimuli.size(); stimulusIndex-- > firstUnheard;) {
        const Stimulus& s = w.stimuli[stimulusIndex];
        if (s.source == a.id)
            continue;
        if (s.source != 0) {
            if (std::find(heardSources.begin(), heardSources.end(), s.source) != heardSources.end())
                continue;
            heardSources.push_back(s.source);
            if (const TargetRecord* known = a.memory.find(s.source); known != nullptr && known->visible)
                continue;
        }
        const bool loud = s.type == StimulusType::Gunshot || s.type == StimulusType::Explosion ||
                          s.type == StimulusType::Alert || s.type == StimulusType::Damage ||
                          s.type == StimulusType::Voice;
        if (!loud && s.sourceFaction != 0 && !w.hostile(cfg.faction, s.sourceFaction))
            continue; // friendly footsteps are not interesting
        const float roughDistance = glm::distance(s.position, eye);
        if (roughDistance > s.loudness * cfg.hearing)
            continue;
        float occlusion = 0.0F;
        if (roughDistance > 10.0F) {
            const RayResult r = w.rayTest(eye, s.position + glm::vec3(0, 1.0F, 0), a.id, s.source);
            occlusion = r == RayResult::Blocked ? 1.0F : r == RayResult::Unknown ? 0.5F : 0.0F;
        }
        const float heard = hearingStrength(s, eye, cfg.hearing, occlusion);
        if (heard < 0.04F)
            continue;
        glm::vec3 where = s.position;
        // Imprecise direction: the quieter, the bigger the error.
        const float error = (1.0F - heard) * 6.0F;
        where.x += randomFloat(w.rng, -error, error);
        where.z += randomFloat(w.rng, -error, error);
        const bool knownHostile = s.source != 0 && s.sourceFaction != 0 && w.hostile(cfg.faction, s.sourceFaction);
        if (knownHostile) {
            TargetRecord& record = a.memory.touch(s.source, s.sourceFaction);
            const float boost = s.type == StimulusType::Gunshot ? 0.95F : 0.5F;
            record.awareness = std::max(record.awareness, std::min(1.0F, heard * boost + 0.1F));
            record.lastHeardTime = w.now;
            if (!record.visible)
                record.lastKnownPosition = where;
            if (record.awareness >= 0.98F && !record.confirmed) {
                record.confirmed = true;
                record.lastSeenTime = w.now;
                shareSighting(w, a, cfg, record);
            }
            if (s.type == StimulusType::Gunshot || s.type == StimulusType::Explosion)
                w.reportIntel(cfg.faction, where, 1.2F * heard);
        }
        if (loud && a.mode != AgentMode::Combat)
            w.raiseAlert(a, AlertLevel::Searching, 45.0F);
        if (a.mode != AgentMode::Combat && !(a.investigatingTrace && !loud) &&
            (!investigateSet || (loud && !a.investigateUrgent))) {
            investigateSet = true;
            a.investigatePos = where;
            a.hasInvestigate = true;
            a.investigateSince = w.now;
            a.investigateUrgent = loud;
            a.investigateWait = 0.0F;
            a.investigatingTrace = false;
        }
    }
    a.seenStimulus = w.stimulusBase + w.stimuli.size();
    a.memory.update(w.now, cfg.memorySeconds);

    // Pick the target to fight: confirmed, recently known, highest threat.
    const TargetRecord* best = nullptr;
    for (const TargetRecord& r : a.memory.records()) {
        if (!r.confirmed || w.now - std::max(r.lastSeenTime, r.lastHeardTime) > cfg.memorySeconds)
            continue;
        if (const TargetInfo* t = w.findTarget(r.id); t != nullptr && (t->dead || t->downed))
            continue;
        if (best == nullptr || r.threat > best->threat)
            best = &r;
    }
    float maxAwareness = 0.0F;
    const TargetRecord* suspect = nullptr;
    for (const TargetRecord& r : a.memory.records())
        if (!r.confirmed && r.awareness > maxAwareness) {
            maxAwareness = r.awareness;
            suspect = &r;
        }
    a.suspectPos = suspect != nullptr ? suspect->lastKnownPosition : glm::vec3(0.0F);
    a.suspicion = suspect != nullptr && suspect->visible ? maxAwareness : 0.0F;
    if (best != nullptr) {
        if (a.targetId != best->id) {
            a.targetId = best->id;
            a.acquiredAt = w.now;
            a.hasToken = false;
        }
        a.targetVisible = best->visible;
        a.targetPos = best->lastKnownPosition;
        a.targetVel = best->lastKnownVelocity;
        a.targetDist = glm::distance(best->lastKnownPosition, a.pos);
        a.lastSawTarget = std::max(a.lastSawTarget, best->lastSeenTime);
        a.awareness = best->awareness;
    } else {
        if (a.targetId != 0)
            w.tokens.release(a.id);
        a.targetId = 0;
        a.targetVisible = false;
        a.awareness = maxAwareness;
    }
}

// ---------------------------------------------------------------------------------------------
// Movement
// ---------------------------------------------------------------------------------------------

void beginTraversal(AIWorld& w, Agent& a, const NavAgent::Traversal& t) {
    a.travelFrom = a.pos;
    a.travelTo = t.end;
    a.travelKind = t.kind;
    a.travelT = 0.0F;
    const float distance = glm::distance(a.travelFrom, a.travelTo);
    const float rise = a.travelTo.y - a.travelFrom.y;
    switch (t.kind) {
    case OffMeshKind::Jump: a.travelDuration = std::max(0.45F, distance / 5.5F); break;
    case OffMeshKind::Climb: a.travelDuration = std::max(0.9F, std::abs(rise) / 1.1F + 0.3F); break;
    case OffMeshKind::Vault: a.travelDuration = 0.75F; break;
    case OffMeshKind::Drop: a.travelDuration = std::max(0.4F, std::sqrt(2.0F * std::max(-rise, 0.5F) / 9.81F) + 0.2F); break;
    default: a.travelDuration = std::max(0.5F, distance / 3.0F); break;
    }
    (void)w;
}

void writePose(AIWorld& w, Agent& a, const glm::vec3* position, const float yaw) {
    w.registry.modify<Transform>(a.entity, [&](Transform& t) {
        if (position != nullptr)
            t.position = toVec3(*position);
        t.rotation.setY(yaw);
    });
}

/** Turns the body towards where the agent looks or walks. */
void updateFacing(AIWorld& w, Agent& a, const AIAgentComponent& cfg, const float dt) {
    glm::vec3 face(0.0F);
    if (a.hasLook) {
        face = a.lookTarget - a.pos;
    } else if (glm::length(glm::vec2(a.vel.x, a.vel.z)) > 0.4F) {
        face = a.vel;
    }
    face.y = 0.0F;
    if (glm::dot(face, face) < 1e-4F)
        return;
    const float delta = wrapDegrees(yawOf(face) - a.yaw);
    const float step = std::clamp(delta, -cfg.turnRate * dt, cfg.turnRate * dt);
    if (std::abs(step) < 0.02F)
        return;
    a.yaw = wrapDegrees(a.yaw + step);
    writePose(w, a, nullptr, a.yaw);
}

void locomote(AIWorld& w, Agent& a, AIAgentComponent& cfg, const float dt, const int searchBudget) {
    NavMesh* mesh = w.nav.get();
    const bool wantMove = a.move.active && a.moveFrame == w.frame;
    if (!wantMove)
        a.move.active = false;
    glm::vec2 desired(0.0F);
    // A leg wound: no standing, no running - it crawls. A stagger freezes it for a moment.
    if (a.legWound) {
        a.move.speed = std::min(a.move.speed, std::max(cfg.crouchSpeed * 0.45F, 0.4F));
        a.move.crouch = true;
    }
    const float maxSpeed = w.now < a.staggerUntil ? 0.0F : std::max(a.move.speed, 0.5F);

    // Off-mesh traversal drives the body along an arc and owns the position.
    if (mesh != nullptr && a.nav.state() == NavAgent::State::Traversing) {
        if (a.travelDuration <= 0.0F && a.nav.traversal())
            beginTraversal(w, a, *a.nav.traversal());
        a.travelT += dt / std::max(a.travelDuration, 0.05F);
        const float t = std::min(a.travelT, 1.0F);
        glm::vec3 p = glm::mix(a.travelFrom, a.travelTo, t);
        const float arc = a.travelKind == OffMeshKind::Jump ? glm::clamp(glm::distance(a.travelFrom, a.travelTo) * 0.25F, 0.5F, 2.2F)
                          : a.travelKind == OffMeshKind::Vault ? 0.7F
                                                                : 0.0F;
        p.y += 4.0F * t * (1.0F - t) * arc;
        glm::vec3 heading = a.travelTo - a.travelFrom;
        heading.y = 0.0F;
        if (glm::dot(heading, heading) > 1e-4F)
            a.yaw = yawOf(heading);
        writePose(w, a, &p, a.yaw);
        a.pos = p;
        if (auto* input = w.registry.tryGet<CharacterControllerInput>(a.entity))
            input->desiredVelocity = Vec3{};
        if (a.travelT >= 1.0F) {
            a.pos = a.travelTo;
            a.travelDuration = 0.0F;
            a.nav.completeTraversal(*mesh, a.pos);
        }
        return;
    }

    if (wantMove && mesh != nullptr && w.navReadyAround(a.pos)) {
        const bool newGoal = !a.navHasGoal || flatDistance(a.navGoal, a.move.goal) > 0.6F;
        if (newGoal && w.now - a.navIssuedAt >= 0.15F) {
            a.nav.moveTo(*mesh, a.pos, a.move.goal);
            a.navGoal = a.move.goal;
            a.navHasGoal = true;
            a.navIssuedAt = w.now;
            a.arrived = false;
            a.pathFailed = false;
        }
        if (a.navHasGoal) {
            const NavAgent::Steering steer = a.nav.update(*mesh, a.pos, dt, searchBudget);
            switch (a.nav.state()) {
            case NavAgent::State::Arrived:
                a.arrived = true;
                a.pathFailed = a.nav.partial();
                break;
            case NavAgent::State::Failed: a.pathFailed = true; break;
            case NavAgent::State::Traversing:
                if (a.nav.traversal()) {
                    beginTraversal(w, a, *a.nav.traversal());
                }
                break;
            default: break;
            }
            if (steer.valid)
                desired = glm::vec2(steer.direction.x, steer.direction.z) * maxSpeed * steer.speedScale;
        }
    } else if (!wantMove) {
        if (a.navHasGoal)
            a.nav.stop();
        a.navHasGoal = false;
    }

    // Local avoidance against everybody close by (agents and the player alike).
    const glm::vec2 velXZ{a.vel.x, a.vel.z};
    if (glm::dot(desired, desired) > 1e-4F) {
        static thread_local std::vector<AvoidanceNeighbor> neighbors;
        static thread_local std::vector<const TargetInfo*> near;
        neighbors.clear();
        near.clear();
        w.nearbyTargets(a.pos, 6.0F, near);
        for (const TargetInfo* tp : near) {
            const TargetInfo& t = *tp;
            if (t.id == a.id || t.dead)
                continue;
            const glm::vec3 d = t.position - a.pos;
            if (d.x * d.x + d.z * d.z > 36.0F || std::abs(d.y) > 2.5F)
                continue;
            neighbors.push_back({glm::vec2(t.position.x, t.position.z), glm::vec2(t.velocity.x, t.velocity.z), 0.4F});
        }
        const float radius = a.nav.config().radius;
        desired = avoidNeighbors(glm::vec2(a.pos.x, a.pos.z), radius, velXZ, desired, maxSpeed, neighbors);
    }
    // Accelerate towards the wanted velocity (a little quicker to stop than to start).
    glm::vec2 delta = desired - velXZ;
    const float maxDelta = cfg.acceleration * dt * (glm::dot(desired, desired) < 1e-4F ? 1.6F : 1.0F);
    const float deltaLength = glm::length(delta);
    if (deltaLength > maxDelta)
        delta *= maxDelta / deltaLength;
    const glm::vec2 next = velXZ + delta;
    a.vel = {next.x, 0.0F, next.y};
    a.crouched = a.move.crouch;

    auto* input = w.registry.tryGet<CharacterControllerInput>(a.entity);
    if (w.registry.has<CharacterControllerComponent>(a.entity)) {
        if (input == nullptr) {
            w.registry.add<CharacterControllerInput>(a.entity);
            input = w.registry.tryGet<CharacterControllerInput>(a.entity);
        }
        input->desiredVelocity = Vec3{a.vel.x, 0.0F, a.vel.z};
        input->crouch = a.move.crouch;
    } else if (glm::dot(next, next) > 1e-6F && mesh != nullptr) {
        // No physics body: glide along the navmesh surface.
        glm::vec3 target = a.pos + a.vel * dt;
        const NavPoint here = mesh->locate(a.pos, 1.5F);
        if (here.valid()) {
            const NavPoint moved = mesh->moveAlongSurface(here, target);
            if (moved.valid()) {
                target = moved.pos;
                writePose(w, a, &target, a.yaw);
                a.pos = target;
            }
        }
    }
    updateFacing(w, a, cfg, dt);
    a.move.crouch = false;
}

// ---------------------------------------------------------------------------------------------
// Squad roles
// ---------------------------------------------------------------------------------------------

void updateRoles(AIWorld& w) {
    for (auto& [id, squad] : w.squads.all()) {
        std::vector<Agent*> alive;
        for (const std::uint64_t memberId : squad.members) {
            Agent* member = w.findAgent(memberId);
            if (member != nullptr && !member->dead && !member->downed)
                alive.push_back(member);
        }
        for (Agent* member : alive)
            member->squadSize = static_cast<int>(alive.size());
        // The squad's target: the one most members know about.
        glm::vec3 targetPos{};
        bool known = false;
        for (Agent* member : alive)
            if (member->targetId != 0) {
                targetPos = member->targetPos;
                known = true;
                break;
            }
        if (!known)
            continue;
        std::sort(alive.begin(), alive.end(), [&](const Agent* x, const Agent* y) {
            return glm::distance(x->pos, targetPos) < glm::distance(y->pos, targetPos);
        });
        static constexpr SquadRole Layout[6] = {SquadRole::Rifleman, SquadRole::Support, SquadRole::Flanker,
                                                SquadRole::Assault,  SquadRole::Rifleman, SquadRole::Flanker};
        const std::size_t n = alive.size();
        for (std::size_t i = 0; i < n; ++i) {
            const auto* cfg = w.registry.tryGet<AIAgentComponent>(alive[i]->entity);
            if (cfg == nullptr)
                continue;
            SquadRole role = n == 1 ? SquadRole::Rifleman : n == 2 ? (i == 0 ? SquadRole::Rifleman : SquadRole::Flanker)
                                                                    : Layout[i % 6];
            if (cfg->archetype == AIArchetype::Sniper)
                role = SquadRole::Marksman;
            if (cfg->role != AIRolePreference::Auto)
                role = static_cast<SquadRole>(static_cast<int>(cfg->role) - 1);
            alive[i]->role = role;
        }
    }
}


// ---------------------------------------------------------------------------------------------
// Rescue: a downed squad mate gets a medic and covering guards
// ---------------------------------------------------------------------------------------------

/** Where the threat to a downed agent is believed to be (squad target, else whoever shot it). */
bool threatNear(AIWorld& w, const Agent& wounded, glm::vec3& out) {
    const auto* cfg = w.registry.tryGet<AIAgentComponent>(wounded.entity);
    if (cfg != nullptr) {
        if (const SquadInfo* squad = w.squads.find(cfg->squad); squad != nullptr && squad->target != 0 &&
                                                                  w.now - squad->targetTime < 15.0F) {
            out = squad->targetPosition;
            return true;
        }
    }
    if (wounded.lastAttacker != 0)
        if (const TargetInfo* shooter = w.findTarget(wounded.lastAttacker)) {
            out = shooter->position;
            return true;
        }
    return false;
}

void clearJob(Agent& a) {
    a.rescueTarget = 0;
    a.rescueRole = RescueRole::None;
    a.hasGuardGoal = false;
    a.reviveProgress = 0.0F;
}

void updateRescue(AIWorld& w) {
    for (auto& [id, squad] : w.squads.all()) {
        std::vector<Agent*> downed;
        std::vector<Agent*> helpers;
        for (const std::uint64_t memberId : squad.members) {
            Agent* member = w.findAgent(memberId);
            if (member == nullptr || member->dead)
                continue;
            if (member->downed)
                downed.push_back(member);
            else
                helpers.push_back(member);
        }
        // Drop jobs whose subject is gone, healed or somebody else's business now.
        for (Agent* helper : helpers) {
            if (helper->rescueTarget == 0)
                continue;
            const Agent* subject = w.findAgent(helper->rescueTarget);
            if (subject == nullptr || subject->dead || !subject->downed || helper->mode == AgentMode::Flee)
                clearJob(*helper);
        }
        if (downed.empty())
            continue;
        std::sort(downed.begin(), downed.end(),
                  [](const Agent* x, const Agent* y) { return x->downedUntil < y->downedUntil; });
        for (Agent* wounded : downed) {
            Agent* medic = nullptr;
            int guards = 0;
            for (Agent* helper : helpers)
                if (helper->rescueTarget == wounded->id) {
                    if (helper->rescueRole == RescueRole::Medic)
                        medic = helper;
                    else
                        ++guards;
                }
            const auto isFree = [&](const Agent* helper) {
                const auto* cfg = w.registry.tryGet<AIAgentComponent>(helper->entity);
                return cfg != nullptr && helper->rescueRole == RescueRole::None && helper->mode != AgentMode::Flee &&
                       cfg->archetype != AIArchetype::Sniper && cfg->archetype != AIArchetype::Civilian;
            };
            if (medic == nullptr) {
                Agent* best = nullptr;
                float bestDistance = 1e9F;
                for (Agent* helper : helpers) {
                    if (!isFree(helper) || w.now < helper->rescueCooldownUntil)
                        continue;
                    const auto& cfg = w.registry.get<AIAgentComponent>(helper->entity);
                    const float fraction = helper->health / std::max(cfg.health, 1.0F);
                    if (!cfg.canRescue || fraction < 0.3F || cfg.courage < 0.15F)
                        continue;
                    const float distance = glm::distance(helper->pos, wounded->pos);
                    if (distance < bestDistance) {
                        bestDistance = distance;
                        best = helper;
                    }
                }
                if (best != nullptr) {
                    best->rescueTarget = wounded->id;
                    best->rescueRole = RescueRole::Medic;
                    best->rescueAssignedAt = w.now;
                    best->reviveProgress = 0.0F;
                    best->hasGuardGoal = false;
                    medic = best;
                    AIRescueEvent event;
                    event.wounded = w.scene.findActor(wounded->id);
                    event.helper = w.scene.findActor(best->id);
                    event.phase = RescuePhase::Called;
                    EventBus::global().publish(event);
                }
            }
            // The rest cover the medic and the wounded (up to two guards per downed agent).
            std::vector<Agent*> candidates;
            for (Agent* helper : helpers)
                if (isFree(helper))
                    candidates.push_back(helper);
            std::sort(candidates.begin(), candidates.end(), [&](const Agent* x, const Agent* y) {
                return glm::distance(x->pos, wounded->pos) < glm::distance(y->pos, wounded->pos);
            });
            for (Agent* helper : candidates) {
                if (guards >= 2)
                    break;
                helper->rescueTarget = wounded->id;
                helper->rescueRole = RescueRole::Guard;
                helper->rescueAssignedAt = w.now;
                helper->hasGuardGoal = false;
                ++guards;
            }
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------------------------

void AIWorld::updateAgents() {
    raysLeft = settings.raysPerFrame;
    queriesLeft = settings.tacticalQueriesPerFrame;
    syncAgents(*this);
    snapshotTargets(*this);
    trimStimuli(*this);
    processBulletImpacts(*this);
    deliverSquadMessages(*this);

    int searching = 0;
    for (auto& [entity, agent] : agents)
        if (agent->nav.searching())
            ++searching;
    const int budget = std::max(40, settings.pathIterationsPerFrame / std::max(searching, 1));

    using Clock = std::chrono::steady_clock;
    Clock::duration senseTime{}, treeTime{}, moveTime{};
    for (auto& [entity, agentPtr] : agents) {
        Agent& a = *agentPtr;
        if (a.dead)
            continue;
        auto& cfg = registry.get<AIAgentComponent>(entity);
        a.pos = worldPosition(entity);
        if (const auto* state = registry.tryGet<CharacterControllerState>(entity)) {
            a.vel = glm::vec3(state->velocity.x(), 0.0F, state->velocity.z());
        }
        a.fireCooldown = std::max(0.0F, a.fireCooldown - dt);
        a.burstPause = std::max(0.0F, a.burstPause - dt);
        if (a.downed && now >= a.downedUntil) {
            killAgent(a, 0); // bled out
            continue;
        }
        const auto t0 = Clock::now();
        if (now >= a.nextSense && !a.downed) {
            senseAgent(*this, a, cfg);
            // Calm agents with nothing hostile anywhere near sense at a lower rate (most of an open world).
            bool quiet = a.alert == AlertLevel::Calm;
            if (quiet)
                for (const TargetInfo& t : targets)
                    if (!t.dead && hostile(cfg.faction, t.faction) &&
                        glm::distance(t.position, a.pos) < cfg.sightRange * 1.8F + 10.0F) {
                        quiet = false;
                        break;
                    }
            a.nextSense = now + (quiet ? 0.3F : 0.09F) + randomFloat(rng, 0.0F, 0.04F);
        }
        agentUpkeep(a, cfg);
        if (a.dead)
            continue;
        updateAlert(a, cfg);
        const auto t1 = Clock::now();
        a.hasLook = false;
        AgentCtx ctx{*this, a, cfg, dt};
        a.tree.tick(ctx, dt);
        const auto t2 = Clock::now();
        locomote(*this, a, cfg, dt, budget);
        senseTime += t1 - t0;
        treeTime += t2 - t1;
        moveTime += Clock::now() - t2;
    }
    updateIntel();
    stats.senseMs = std::chrono::duration<double, std::milli>(senseTime).count();
    stats.behaviorMs = std::chrono::duration<double, std::milli>(treeTime).count();
    stats.moveMs = std::chrono::duration<double, std::milli>(moveTime).count();
    stats.raysCast = settings.raysPerFrame - raysLeft;
    if (now >= nextPrune) {
        nextPrune = now + 5.0F;
        std::erase_if(lastPositions, [&](const auto& kv) { return !registry.valid(kv.first); });
        std::erase_if(footstepTimers, [&](const auto& kv) { return !registry.valid(kv.first); });
    }
    if (now >= nextRoleUpdate) {
        nextRoleUpdate = now + 1.0F;
        updateRoles(*this);
        tokens.prune(now);
    }
    if (now >= nextRescueUpdate) {
        nextRescueUpdate = now + 0.4F;
        updateRescue(*this);
    }
    stats.agents = agents.size();
}

} // namespace Engine::AI
