#include "Engine/AI/AI.h"

#include "AIWorld.h"

#include "Engine/ECS/Components/CharacterControllerComponent.h"
#include "Engine/Scripting/ScriptEvents.h"

#include <chrono>
#include <memory>
#include <unordered_map>

namespace Engine::AI {

namespace {

std::unordered_map<const Scene*, std::unique_ptr<AIWorld>>& worlds() {
    static std::unordered_map<const Scene*, std::unique_ptr<AIWorld>> instance;
    return instance;
}

glm::vec3 toGlm(const Vec3& v) {
    return {v.x(), v.y(), v.z()};
}
Vec3 toVec3(const glm::vec3& v) {
    return Vec3{v.x, v.y, v.z};
}

/** True when the scene contains anything the AI should run for. */
bool sceneUsesAI(Scene& scene) {
    Registry& registry = SceneAccess::registry(scene);
    bool any = false;
    registry.view<AIAgentComponent>([&](const Entity, AIAgentComponent&) { any = true; });
    if (!any)
        registry.view<NavMeshSurfaceComponent>([&](const Entity, NavMeshSurfaceComponent&) { any = true; });
    if (!any)
        registry.view<NavMeshLinkComponent>([&](const Entity, NavMeshLinkComponent&) { any = true; });
    return any;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// AIWorld
// ---------------------------------------------------------------------------------------------

AIWorld::AIWorld(Scene& s) : scene(s), registry(SceneAccess::registry(s)) {
    for (auto& row : relations)
        row.fill(Relation::Neutral);
    const auto hostileBoth = [&](const std::uint8_t a, const std::uint8_t b) {
        relations[a][b] = Relation::Hostile;
        relations[b][a] = Relation::Hostile;
    };
    const auto friendlyBoth = [&](const std::uint8_t a, const std::uint8_t b) {
        relations[a][b] = Relation::Friendly;
        relations[b][a] = Relation::Friendly;
    };
    hostileBoth(AIFaction::Player, AIFaction::Enemy);
    hostileBoth(AIFaction::Ally, AIFaction::Enemy);
    friendlyBoth(AIFaction::Player, AIFaction::Ally);
    friendlyBoth(AIFaction::Player, AIFaction::Civilian);
    friendlyBoth(AIFaction::Ally, AIFaction::Civilian);
    navSettings = NavMeshSettings{};
}

AIWorld::~AIWorld() {
    // Tile builds capture `this`; let them finish before anything is destroyed.
    while (runningJobs_->load() > 0)
        std::this_thread::yield();
}

void AIWorld::update(const float deltaTime) {
    const auto begin = std::chrono::steady_clock::now();
    dt = deltaTime;
    now += deltaTime;
    ++frame;
    scene.updateTransforms();
    updateNavigation();
    const auto mid = std::chrono::steady_clock::now();
    updateAgents();
    updateDebug();
    const auto end = std::chrono::steady_clock::now();
    stats.navMs = std::chrono::duration<double, std::milli>(mid - begin).count();
    stats.agentMs = std::chrono::duration<double, std::milli>(end - mid).count();
    stats.updateMs = stats.navMs + stats.agentMs;
}

AIWorld* findWorld(const Scene& scene) {
    const auto it = worlds().find(&scene);
    return it == worlds().end() ? nullptr : it->second.get();
}

AIWorld& worldOf(Scene& scene) {
    auto& slot = worlds()[&scene];
    if (!slot)
        slot = std::make_unique<AIWorld>(scene);
    return *slot;
}

// ---------------------------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------------------------

void update(Scene& scene, const float deltaTime) {
    if (findWorld(scene) == nullptr && !sceneUsesAI(scene))
        return;
    worldOf(scene).update(deltaTime);
}

void reset(Scene& scene) {
    resetOverlay(scene);
    worlds().erase(&scene);
}

void bakeNow(Scene& scene) {
    worldOf(scene).bakeAll();
}

NavMesh* navMesh(Scene& scene) {
    AIWorld* world = findWorld(scene);
    return world != nullptr ? world->nav.get() : nullptr;
}

CoverMap* coverMap(Scene& scene) {
    AIWorld* world = findWorld(scene);
    return world != nullptr ? &world->cover : nullptr;
}

bool findPath(Scene& scene, const Vec3 from, const Vec3 to, std::vector<Vec3>& out, const NavFilter& filter) {
    out.clear();
    NavMesh* mesh = navMesh(scene);
    if (mesh == nullptr)
        return false;
    const std::vector<PathPoint> path = mesh->findStraightPath(toGlm(from), toGlm(to), filter);
    for (const PathPoint& p : path)
        out.push_back(toVec3(p.pos));
    return !out.empty();
}

std::optional<Vec3> projectToNavMesh(Scene& scene, const Vec3 position, const float maxDistance) {
    NavMesh* mesh = navMesh(scene);
    if (mesh == nullptr)
        return std::nullopt;
    const NavPoint p = mesh->findNearestPoly(toGlm(position), {maxDistance, maxDistance, maxDistance});
    if (!p.valid())
        return std::nullopt;
    return toVec3(p.pos);
}

void reportNoise(Scene& scene, const Vec3 position, const float loudness, const StimulusType type, const Actor source) {
    AIWorld& world = worldOf(scene);
    Stimulus stimulus;
    stimulus.type = type;
    stimulus.position = toGlm(position);
    stimulus.loudness = loudness;
    stimulus.source = source.valid() ? source.id() : 0;
    if (const TargetInfo* t = world.findTarget(stimulus.source))
        stimulus.sourceFaction = t->faction;
    world.emitStimulus(stimulus);
}

bool damage(Scene& scene, const Actor victim, const float amount, const Actor attacker, const Vec3 hitPoint) {
    AIWorld* world = findWorld(scene);
    if (world == nullptr || !victim.valid())
        return false;
    Agent* agent = world->findAgent(victim.id());
    if (agent == nullptr)
        return false;
    world->damageAgent(*agent, amount, attacker.valid() ? attacker.id() : 0, toGlm(hitPoint), HitZone::Unknown);
    return true;
}

bool damage(Scene& scene, const Actor victim, const float amount, const Actor attacker, const Vec3 hitPoint,
            const HitZone zone) {
    AIWorld* world = findWorld(scene);
    if (world == nullptr || !victim.valid())
        return false;
    Agent* agent = world->findAgent(victim.id());
    if (agent == nullptr)
        return false;
    world->damageAgent(*agent, amount, attacker.valid() ? attacker.id() : 0, toGlm(hitPoint), zone);
    return true;
}

std::uint32_t reportTrace(Scene& scene, const TraceType type, const Vec3 position, const Actor owner,
                          const std::uint8_t faction, const float lifetime) {
    AIWorld& world = worldOf(scene);
    return world.traces.add(type, toGlm(position), world.now, owner.valid() ? owner.id() : 0, faction, lifetime);
}

bool removeTrace(Scene& scene, const std::uint32_t trace) {
    AIWorld* world = findWorld(scene);
    return world != nullptr && world->traces.remove(trace);
}

const TraceMap* traces(Scene& scene) {
    AIWorld* world = findWorld(scene);
    return world != nullptr ? &world->traces : nullptr;
}

void jamRadio(Scene& scene, const Vec3 center, const float radius, const float seconds) {
    AIWorld& world = worldOf(scene);
    world.jamZones.push_back({toGlm(center), radius, world.now + seconds});
}

bool answerRadio(Scene& scene, const Actor silentUnit) {
    AIWorld* world = findWorld(scene);
    if (world == nullptr || !silentUnit.valid())
        return false;
    const auto it = world->radioUnits.find(silentUnit.id());
    if (it == world->radioUnits.end())
        return false;
    it->second.answeredUntil = std::max(it->second.nextCheck, world->now) + 0.5F;
    it->second.missedAt = -1.0F;
    return true;
}

void reportIntel(Scene& scene, const std::uint8_t observer, const Vec3 position, const float weight) {
    worldOf(scene).reportIntel(observer, toGlm(position), weight);
}

float intelAt(Scene& scene, const std::uint8_t observer, const Vec3 position) {
    AIWorld* world = findWorld(scene);
    if (world == nullptr)
        return 0.0F;
    const auto it = world->intel.find(observer);
    return it == world->intel.end() ? 0.0F : it->second.heat(toGlm(position), world->now);
}

void alert(Scene& scene, const Actor agentActor, const Actor target) {
    AIWorld* world = findWorld(scene);
    if (world == nullptr || !agentActor.valid() || !target.valid())
        return;
    Agent* agent = world->findAgent(agentActor.id());
    if (agent == nullptr || agent->dead)
        return;
    std::uint8_t faction = AIFaction::Player;
    const Entity targetEntity = scene.findEntity(target.id());
    if (const auto* p = world->registry.tryGet<AIPerceivableComponent>(targetEntity))
        faction = p->faction;
    else if (const auto* a = world->registry.tryGet<AIAgentComponent>(targetEntity))
        faction = a->faction;
    TargetRecord& record = agent->memory.touch(target.id(), faction);
    record.awareness = 1.0F;
    record.confirmed = true;
    record.lastKnownPosition = toGlm(target.worldPosition());
    record.lastSeenTime = world->now;
    record.threat = 5.0F;
    world->raiseAlert(*agent, AlertLevel::Combat, 30.0F);
}

void setRelation(Scene& scene, const std::uint8_t factionA, const std::uint8_t factionB, const Relation relation) {
    AIWorld& world = worldOf(scene);
    if (factionA < 8 && factionB < 8) {
        world.relations[factionA][factionB] = relation;
        world.relations[factionB][factionA] = relation;
    }
    world.customRelations[static_cast<std::uint16_t>((factionA << 8U) | factionB)] = relation;
    world.customRelations[static_cast<std::uint16_t>((factionB << 8U) | factionA)] = relation;
}

Relation relation(const Scene& scene, const std::uint8_t factionA, const std::uint8_t factionB) {
    const AIWorld* world = findWorld(scene);
    if (world == nullptr) {
        if (factionA == factionB)
            return Relation::Friendly;
        const bool playerEnemy = (factionA == AIFaction::Player && factionB == AIFaction::Enemy) ||
                                 (factionB == AIFaction::Player && factionA == AIFaction::Enemy);
        return playerEnemy ? Relation::Hostile : Relation::Neutral;
    }
    return world->relationOf(factionA, factionB);
}

bool revive(Scene& scene, const Actor wounded, const Actor helper) {
    AIWorld* world = findWorld(scene);
    if (world == nullptr || !wounded.valid())
        return false;
    Agent* agent = world->findAgent(wounded.id());
    if (agent == nullptr || !agent->downed || agent->dead)
        return false;
    world->reviveAgent(*agent, helper.valid() ? helper.id() : 0);
    return true;
}

std::optional<AgentView> inspect(Scene& scene, const Actor actor) {
    AIWorld* world = findWorld(scene);
    if (world == nullptr || !actor.valid())
        return std::nullopt;
    Agent* agent = world->findAgent(actor.id());
    if (agent == nullptr)
        return std::nullopt;
    AgentView view;
    view.mode = agent->mode;
    view.awareness = agent->awareness;
    view.target = scene.findActor(agent->targetId);
    view.targetVisible = agent->targetVisible;
    view.targetLastKnown = toVec3(agent->targetPos);
    view.health = agent->health;
    view.inCover = agent->coverPhase == CoverPhase::Hidden || agent->coverPhase == CoverPhase::Peeking;
    view.moving = glm::length(glm::vec2(agent->vel.x, agent->vel.z)) > 0.3F;
    view.pathSearching = agent->nav.searching();
    view.action = agent->action;
    view.role = static_cast<std::uint8_t>(agent->role);
    if (agent->downed) {
        view.bleedOutRemaining = std::max(0.0F, agent->downedUntil - world->now);
        const auto& cfg = world->registry.get<AIAgentComponent>(agent->entity);
        view.reviveProgress = std::clamp(agent->reviveProgress / std::max(cfg.reviveSeconds, 0.5F), 0.0F, 1.0F);
    }
    view.rescueTarget = scene.findActor(agent->rescueTarget);
    view.rescueRole = static_cast<std::uint8_t>(agent->rescueRole);
    view.alert = agent->alert;
    view.morale = agent->morale;
    view.suppression = agent->suppression;
    view.wounds = static_cast<std::uint8_t>((agent->legWound ? WoundLeg : 0) | (agent->weaponArmWound ? WoundWeaponArm : 0) |
                                            (agent->supportArmWound ? WoundSupportArm : 0));
    view.bleedRate = agent->bleedRate;
    view.ammo = agent->ammo;
    view.reloading = world->now < agent->reloadUntil;
    view.hunting = agent->hunting;
    return view;
}

Stats stats(const Scene& scene) {
    const AIWorld* world = findWorld(scene);
    return world != nullptr ? world->stats : Stats{};
}

Settings& settings(Scene& scene) {
    return worldOf(scene).settings;
}

} // namespace Engine::AI
