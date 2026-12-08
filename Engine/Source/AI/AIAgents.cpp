#include "AIWorld.h"

#include "Engine/ECS/Components/CharacterControllerComponent.h"
#include "Engine/Scripting/ScriptEvents.h"

#include <algorithm>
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
    for (const TargetInfo& t : targets)
        if (t.id == id)
            return &t;
    return nullptr;
}

void AIWorld::emitStimulus(const Stimulus& stimulus) {
    Stimulus copy = stimulus;
    copy.time = now;
    stimuli.push_back(copy);
}

bool AIWorld::rayBlocked(const glm::vec3& from, const glm::vec3& to, const ObjectId ignore, const ObjectId allowed) {
    if (raysLeft <= 0)
        return false; // out of budget: assume clear, the next update will retry
    --raysLeft;
    const glm::vec3 delta = to - from;
    const float length = glm::length(delta);
    if (length < 1e-3F)
        return false;
    const auto hit = scene.physics().raycast(toVec3(from), toVec3(delta / length), length, ignore);
    if (!hit)
        return false;
    if (hit->distance >= length - 0.25F)
        return false;
    return hit->actor.id() != allowed;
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
    if (victim.dead || amount <= 0.0F)
        return;
    (void)point;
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
    // Being shot is the best sighting there is: the agent knows who and roughly where.
    if (attacker != 0) {
        if (const TargetInfo* shooter = findTarget(attacker)) {
            TargetRecord& record = victim.memory.touch(attacker, shooter->faction);
            record.awareness = 1.0F;
            record.confirmed = true;
            record.lastKnownPosition = shooter->position;
            record.lastSeenTime = now;
            record.threat += 3.0F;
        }
    }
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
    const int maxHolders = squadSize >= 6 ? 3 : 2;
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
    if (yawError > 25.0F)
        return;
    if (a.burstLeft <= 0) {
        if (a.burstPause > 0.0F)
            return;
        a.burstLeft = std::max(1, c.cfg.burstSize + static_cast<int>(randomFloat(w.rng, -1.0F, 1.5F)));
    }
    if (a.fireCooldown > 0.0F)
        return;
    a.fireCooldown = 1.0F / std::max(c.cfg.fireRate, 0.5F);
    --a.burstLeft;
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
    float coneDegrees = glm::mix(7.5F, 0.35F, std::clamp(c.cfg.accuracy, 0.0F, 1.0F));
    coneDegrees *= (1.0F + distance / 45.0F) * (1.0F + 3.0F * aimError) * (moving ? 1.6F : 1.0F);
    if (suppress)
        coneDegrees = std::max(coneDegrees, 4.0F) * 2.5F;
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
    if (hit)
        shot.hit = hit->actor;
    EventBus::global().publish(shot);

    Stimulus bang;
    bang.type = StimulusType::Gunshot;
    bang.position = origin;
    bang.loudness = 140.0F;
    bang.source = a.id;
    bang.sourceFaction = c.cfg.faction;
    w.emitStimulus(bang);

    if (!hit)
        return;
    const ObjectId victimId = hit->actor.id();
    // Damage falls off past two thirds of the weapon range.
    const float falloff = 1.0F - 0.5F * std::clamp((hit->distance / c.cfg.weaponRange - 0.66F) / 0.34F, 0.0F, 1.0F);
    if (Agent* victim = w.findAgent(victimId)) {
        const auto* victimCfg = w.registry.tryGet<AIAgentComponent>(victim->entity);
        if (victimCfg != nullptr && w.hostile(c.cfg.faction, victimCfg->faction))
            w.damageAgent(*victim, c.cfg.damage * falloff, a.id, toGlm(hit->point));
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
    std::vector<Entity> present;
    w.registry.view<AIAgentComponent, Transform>([&](const Entity entity, AIAgentComponent& cfg, Transform&) {
        if (cfg.enabled)
            present.push_back(entity);
    });
    for (auto it = w.agents.begin(); it != w.agents.end();) {
        const bool alive = std::find(present.begin(), present.end(), it->first) != present.end();
        if (!alive) {
            Agent& gone = *it->second;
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
    std::unordered_set<Entity> done;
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
        if (const Agent* agent = w.agents.contains(entity) ? w.agents[entity].get() : nullptr) {
            t.dead = agent->dead;
            t.downed = agent->downed;
        }
        w.targets.push_back(t);
        done.insert(entity);
    };
    w.registry.view<AIPerceivableComponent, Transform>([&](const Entity entity, AIPerceivableComponent& p, Transform&) {
        if (p.enabled)
            describe(entity, p.faction, p.aimHeight, p.headHeight, p.visibility, p.noise, p.priority,
                     w.registry.has<AIAgentComponent>(entity));
    });
    w.registry.view<AIAgentComponent, Transform>([&](const Entity entity, AIAgentComponent& cfg, Transform&) {
        if (cfg.enabled && !done.contains(entity))
            describe(entity, cfg.faction, cfg.eyeHeight * 0.75F, cfg.eyeHeight, 1.0F, 1.0F, 1.0F, true);
    });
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
                w.damageAgent(*victim, w.settings.bulletDamage, bang.source, toGlm(impact.point));
        }
    }
    w.lastImpactSignature = signature(impacts.back());
}

/** Fraction of a target that is visible from `eye`, from rays to its chest, head and legs. */
float exposureOf(AIWorld& w, const Agent& a, const glm::vec3& eye, const TargetInfo& t) {
    const glm::vec3 samples[3] = {t.position + glm::vec3(0, t.aimHeight, 0), t.position + glm::vec3(0, t.headHeight, 0),
                                  t.position + glm::vec3(0, 0.45F, 0)};
    const float weights[3] = {0.5F, 0.3F, 0.2F};
    float visible = 0.0F;
    for (int i = 0; i < 3; ++i) {
        if (w.raysLeft <= 0)
            return 1.0F; // out of budget: trust the cone test for this frame
        if (!w.rayBlocked(eye, samples[i], a.id, t.id))
            visible += weights[i];
    }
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
            for (const std::uint64_t memberId : squad->members) {
                if (memberId == m.sender)
                    continue;
                Agent* member = w.findAgent(memberId);
                if (member == nullptr || member->dead)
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
    awarenessParams.reactionTime = cfg.reactionTime;
    const float alertness = a.mode == AgentMode::Combat ? 1.3F : (a.mode == AgentMode::Search || a.mode == AgentMode::Investigate) ? 1.12F : 1.0F;
    // A moving head: while looking at something the gaze is where the body faces.
    const glm::vec3 forward = a.forward();

    for (const TargetInfo& t : w.targets) {
        if (t.id == a.id || t.dead || t.downed || !w.hostile(cfg.faction, t.faction))
            continue;
        const float distance = glm::distance(t.position, a.pos);
        float strength = 0.0F;
        if (distance <= cfg.sightRange * 1.7F) {
            SightSample sample;
            sample.eye = eye;
            sample.forward = forward;
            sample.target = t.position + glm::vec3(0.0F, t.aimHeight, 0.0F);
            sample.stealth = t.stealth;
            sample.alertness = alertness;
            sample.exposure = 1.0F;
            strength = sightStrength(sight, sample);
            if (strength > 0.0F) {
                sample.exposure = exposureOf(w, a, eye, t);
                strength = sightStrength(sight, sample);
            }
        }
        TargetRecord* existing = a.memory.find(t.id);
        if (existing == nullptr && strength <= 0.0F)
            continue;
        TargetRecord& record = a.memory.touch(t.id, t.faction);
        const float before = record.awareness;
        record.visible = strength > 0.02F;
        record.awareness = stepAwareness(record.awareness, strength, dtSense, awarenessParams);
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
        } else if (record.confirmed && record.visible && before < 0.99F) {
            shareSighting(w, a, cfg, record);
        }
        record.threat = t.priority * (2.0F + (record.visible ? 3.0F : 0.0F) + (record.confirmed ? 1.0F : 0.0F)) /
                            (1.0F + distance * 0.04F) +
                        (t.id == a.lastAttacker && w.now - a.lastDamageAt < 6.0F ? 3.0F : 0.0F);
    }

    // Hearing.
    const std::size_t firstUnheard = a.seenStimulus > w.stimulusBase ? static_cast<std::size_t>(a.seenStimulus - w.stimulusBase) : 0;
    for (std::size_t stimulusIndex = firstUnheard; stimulusIndex < w.stimuli.size(); ++stimulusIndex) {
        const Stimulus& s = w.stimuli[stimulusIndex];
        if (s.source == a.id)
            continue;
        const bool loud = s.type == StimulusType::Gunshot || s.type == StimulusType::Explosion ||
                          s.type == StimulusType::Alert || s.type == StimulusType::Damage;
        if (!loud && s.sourceFaction != 0 && !w.hostile(cfg.faction, s.sourceFaction))
            continue; // friendly footsteps are not interesting
        const float roughDistance = glm::distance(s.position, eye);
        if (roughDistance > s.loudness * cfg.hearing)
            continue;
        const float occlusion =
            roughDistance > 10.0F && w.rayBlocked(eye, s.position + glm::vec3(0, 1.0F, 0), a.id, 0) ? 1.0F : 0.0F;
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
        }
        if (a.mode != AgentMode::Combat) {
            a.investigatePos = where;
            a.hasInvestigate = true;
            a.investigateSince = w.now;
            a.investigateUrgent = loud;
            a.investigateWait = 0.0F;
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
    const float maxSpeed = std::max(a.move.speed, 0.5F);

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
        std::vector<AvoidanceNeighbor> neighbors;
        for (const TargetInfo& t : w.targets) {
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
        if (now >= a.nextSense && !a.downed) {
            senseAgent(*this, a, cfg);
            a.nextSense = now + 0.09F + randomFloat(rng, 0.0F, 0.04F);
        }
        a.hasLook = false;
        AgentCtx ctx{*this, a, cfg, dt};
        a.tree.tick(ctx, dt);
        locomote(*this, a, cfg, dt, budget);
    }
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
