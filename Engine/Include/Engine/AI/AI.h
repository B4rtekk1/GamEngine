#pragma once

/**
 * @file AI.h
 * @brief Scene-level AI: navmesh streaming, perception, squad tactics and combat behaviour.
 *
 * What a game does:
 *  1. Put a NavMeshSurfaceComponent on any actor (optional: defaults are used otherwise).
 *  2. Give characters an AIAgentComponent (+ CharacterControllerComponent for physics movement) and the
 *     things they should notice (player, vehicles) an AIPerceivableComponent.
 *  3. Optionally add AIPatrolRouteComponent routes and NavMeshLinkComponent jump/climb links.
 *  Application and the Editor's play mode call AI::update(); nothing else is needed.
 *
 * What the AI does, in short:
 *  - builds a tiled navmesh around agents and players on worker threads and rebuilds the tiles that
 *    change (destruction, moving props); generates cover points from the navmesh walls;
 *  - agents see (cone, range, stealth, light, line of sight), hear (gunshots, footsteps, explosions)
 *    and remember; awareness fills gradually, so they go suspicious -> investigate -> combat -> search;
 *  - squads share sightings, split into roles, share attack tokens, flank, suppress and use cover;
 *  - movement is funnel-path following with local avoidance, driving the CharacterController;
 *  - intelligence (GhostSector design vault, "Enemy AI"): alert levels that cool down, traces (blood,
 *    bodies, magazines...) that NPCs notice and follow, a not-omniscient "where are they" map built from
 *    what they perceived, hunting its hottest spots, radio check-ins whose missed replies raise the alarm,
 *    region alerts, reinforcement requests;
 *  - injuries by hit zone (legs: crawl to cover, arms: worse aim and reloads), bleeding, bandaging,
 *    morale (fall back / break) and suppression.
 */

#include "Engine/AI/Intel.h"
#include "Engine/AI/NavMesh.h"
#include "Engine/AI/Perception.h"
#include "Engine/AI/Tactics.h"
#include "Engine/ECS/Actor.h"
#include "Engine/ECS/Components/AIComponents.h"
#include "Engine/Math/Vec3.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace Engine {
class Scene;
}

namespace Engine::AI {

enum class AgentMode : std::uint8_t { Idle, Patrol, Investigate, Combat, Search, Flee, Dead, Downed };

enum class Relation : std::uint8_t { Hostile, Neutral, Friendly };

/** Read-only view of an agent's mind, for HUDs, debug overlays and tests. */
struct AgentView final {
    AgentMode mode = AgentMode::Idle;
    /** Awareness of the most noticed hostile (0..1). */
    float awareness = 0.0F;
    Actor target;
    bool targetVisible = false;
    Vec3 targetLastKnown;
    float health = 0.0F;
    bool inCover = false;
    bool moving = false;
    bool pathSearching = false;
    std::string action; ///< what the behaviour tree is doing ("take cover", "flank", ...)
    std::uint8_t role = 0;
    /** Downed: seconds until it bleeds out (0 otherwise). */
    float bleedOutRemaining = 0.0F;
    /** Downed: revive progress, 0..1. */
    float reviveProgress = 0.0F;
    /** Rescuer: the downed squad mate it is going to / reviving (invalid otherwise). */
    Actor rescueTarget;
    /** 0 none, 1 medic (revives), 2 guard (covers). */
    std::uint8_t rescueRole = 0;
    AlertLevel alert = AlertLevel::Calm;
    /** 0 broken .. 1 steady. */
    float morale = 1.0F;
    /** 0 .. 1, rounds cracking past it. */
    float suppression = 0.0F;
    /** Bitmask of WoundFlag. */
    std::uint8_t wounds = 0;
    /** Health lost per second to bleeding (0 = not bleeding / bandaged). */
    float bleedRate = 0.0F;
    int ammo = 0;
    bool reloading = false;
    /** Searching the intel map's hottest spot (no concrete target). */
    bool hunting = false;
};

enum WoundFlag : std::uint8_t { WoundLeg = 1, WoundWeaponArm = 2, WoundSupportArm = 4 };

struct Stats final {
    std::size_t navTiles = 0;
    std::size_t navPolys = 0;
    std::size_t tilesBuilding = 0;
    std::size_t tilesQueued = 0;
    std::size_t coverPoints = 0;
    std::size_t agents = 0;
    std::uint64_t tilesBuilt = 0;
    /** Milliseconds the last AI::update spent on the main thread. */
    double updateMs = 0.0;
    double navMs = 0.0;
    double agentMs = 0.0;
    /** Breakdown of agentMs: senses (sight/hearing/traces), behaviour trees, locomotion + avoidance. */
    double senseMs = 0.0;
    double behaviorMs = 0.0;
    double moveMs = 0.0;
    std::size_t traces = 0;
    std::size_t radioUnits = 0;
    /** Physics rays the AI cast during the last update. */
    int raysCast = 0;
};

// --- events (published on EventBus::global()) ---------------------------------------------------

/** An AI agent fired. `hit` is the actor the shot struck (invalid when it hit nothing or only geometry). */
struct AIShotEvent final {
    Actor shooter;
    Vec3 origin;
    Vec3 end;
    Actor hit;
    float damage = 0.0F;
    /** Surface normal at `end` (zero when the shot hit nothing). */
    Vec3 normal;
};

/** An AI agent hurt something that is not an AI agent (the player...): the game applies the damage. */
struct AIDamageEvent final {
    Actor victim;
    Actor attacker;
    float amount = 0.0F;
    Vec3 point;
};

struct AIDeathEvent final {
    Actor agent;
    Actor killer;
};

/** A squad mate was shot down (not killed): it can still be saved. */
struct AIDownedEvent final {
    Actor agent;
    Actor attacker;
};

enum class RescuePhase : std::uint8_t {
    /** A medic was sent for the downed agent (shout "man down!"). */
    Called,
    /** The medic is next to the downed agent and working on it. */
    Reviving,
    /** The agent is back on its feet. */
    Revived,
    /** The medic gave up (too much fire); another may try later. */
    Abandoned,
};

struct AIRescueEvent final {
    Actor wounded;
    Actor helper;
    RescuePhase phase = RescuePhase::Called;
};

/** An agent was hit in a body zone (animation: limp, clutch an arm, stagger). */
struct AIWoundEvent final {
    Actor agent;
    Actor attacker;
    HitZone zone = HitZone::Torso;
    float amount = 0.0F;
};

struct AIAlertChangedEvent final {
    Actor agent;
    AlertLevel from = AlertLevel::Calm;
    AlertLevel to = AlertLevel::Calm;
};

enum class RadioCall : std::uint8_t {
    /** Routine check-in answered. */
    CheckIn,
    /** A unit did not answer its check-in: the others go to look. */
    MissedReply,
    /** Contact / alarm called in for the region. */
    Alarm,
    /** A squad that lost half its men asks for reinforcements (see AIReinforcementRequestEvent). */
    Reinforcements,
};

struct AIRadioEvent final {
    Actor speaker; ///< who talks (invalid for the network's own "no reply" call)
    Actor subject; ///< the silent unit (MissedReply)
    RadioCall call = RadioCall::CheckIn;
    Vec3 position;
};

/** A squad lost about half its strength and could call it in: the game may spawn fresh soldiers. */
struct AIReinforcementRequestEvent final {
    std::uint32_t squad = 0;
    std::uint8_t faction = 0;
    Actor caller;
    Vec3 position; ///< where they are needed (the squad's target, or the squad itself)
};

/** An agent noticed a trace (bark "what's this...", "man down!"). */
struct AITraceNoticedEvent final {
    Actor agent;
    std::uint32_t trace = 0;
    TraceType type = TraceType::Blood;
    Vec3 position;
};

struct AIModeChangedEvent final {
    Actor agent;
    AgentMode from = AgentMode::Idle;
    AgentMode to = AgentMode::Idle;
    Actor target;
};

// --- API ------------------------------------------------------------------------------------------

/** Advances the AI of `scene`. Called once per frame by Application / the Editor's play mode. */
void update(Scene& scene, float deltaTime);

/** Forgets all AI state of a scene (scene reload, destruction). */
void reset(Scene& scene);

/** Builds every tile the scene's colliders touch right now (blocking; for editor bake, load screens, tests). */
void bakeNow(Scene& scene);

/** The scene's navmesh, null until the first tile was built. Valid until the next update(). */
[[nodiscard]] NavMesh* navMesh(Scene& scene);
[[nodiscard]] CoverMap* coverMap(Scene& scene);

/** Path between two world points as a funnel polyline; false when there is none (a partial path still returns true). */
[[nodiscard]] bool findPath(Scene& scene, Vec3 from, Vec3 to, std::vector<Vec3>& out, const NavFilter& filter = {});
/** Nearest walkable point within `maxDistance`. */
[[nodiscard]] std::optional<Vec3> projectToNavMesh(Scene& scene, Vec3 position, float maxDistance = 2.0F);

/** Makes a sound that agents may hear. */
void reportNoise(Scene& scene, Vec3 position, float loudness, StimulusType type = StimulusType::Impact,
                 Actor source = {});

/**
 * Hurts an agent (bullet, explosion...). Returns true when the victim is an agent. With a `hitPoint` on the
 * body the zone is classified from it (head 3x damage, limbs wound: see AIWoundEvent); without one it is a
 * torso hit.
 */
bool damage(Scene& scene, Actor victim, float amount, Actor attacker = {}, Vec3 hitPoint = {});
/** Same, with the zone known (bone hitboxes). */
bool damage(Scene& scene, Actor victim, float amount, Actor attacker, Vec3 hitPoint, HitZone zone);

/**
 * Leaves a trace NPCs may notice (a dropped magazine, footprints, a forced door...). Blood and bodies of
 * agents are added by the AI itself. Returns the trace id; `lifetime` < 0 uses the type's default.
 */
std::uint32_t reportTrace(Scene& scene, TraceType type, Vec3 position, Actor owner = {},
                          std::uint8_t faction = AIFaction::Player, float lifetime = -1.0F);
/** Cleans a trace up (magazine picked up, blood wiped, body hidden). */
bool removeTrace(Scene& scene, std::uint32_t trace);
/** Read-only access to the traces (debug, game logic). Null before the AI started. */
[[nodiscard]] const TraceMap* traces(Scene& scene);

/** Blocks enemy radio around `center` (the recon's jammer): no calls in or out, and no replies either. */
void jamRadio(Scene& scene, Vec3 center, float radius, float seconds);
/** Answers the next radio check-in for a silent unit (impersonation / recorded reply): buys one interval. */
bool answerRadio(Scene& scene, Actor silentUnit);
/**
 * Evidence for faction `observer` that a hostile is around `position` (an informant, a civilian report, a
 * camera). Squads on the Searching level hunt the strongest evidence.
 */
void reportIntel(Scene& scene, std::uint8_t observer, Vec3 position, float weight = 2.0F);
/** How strongly faction `observer` believes a hostile is around `position` (0 = no evidence). */
[[nodiscard]] float intelAt(Scene& scene, std::uint8_t observer, Vec3 position);

/** Forces an agent into combat with `target` (cutscenes, scripted ambushes). */
void alert(Scene& scene, Actor agent, Actor target);

/** Brings a downed agent back on its feet (scripted heal, a player medic). Returns false if it was not downed. */
bool revive(Scene& scene, Actor wounded, Actor helper = {});

void setRelation(Scene& scene, std::uint8_t factionA, std::uint8_t factionB, Relation relation);
[[nodiscard]] Relation relation(const Scene& scene, std::uint8_t factionA, std::uint8_t factionB);

[[nodiscard]] std::optional<AgentView> inspect(Scene& scene, Actor agent);
[[nodiscard]] Stats stats(const Scene& scene);

// --- on-screen info ------------------------------------------------------------------------------

/** One line of the agent info overlay, in screen pixels (top-left origin). */
struct OverlayLabel final {
    float x = 0.0F;
    float y = 0.0F;
    std::string text;
    /** RGBA 0..1. */
    float r = 1.0F, g = 1.0F, b = 1.0F, a = 1.0F;
};

/**
 * Builds the info overlay for a camera: over every agent within Settings::overlayRange its name, health,
 * what it is doing and its state (alert, wounds, bleeding, reloading, radio), coloured by side, plus a short
 * legend of how to fight them. `viewProjection` is the camera's projection * view (Vulkan clip space).
 */
[[nodiscard]] std::vector<OverlayLabel> overlayLabels(Scene& scene, const glm::mat4& viewProjection, glm::vec3 cameraPosition,
                                                      float width, float height);
/** The legend lines (how to fight the AI), shown in a corner while the overlay is on. */
[[nodiscard]] std::vector<std::string> overlayLegend();

/** Draws the overlay into the scene's UI canvas (the game's runtime; Application calls it every frame). */
void updateOverlay(Scene& scene);

/** Tunables of the AI system that are not per agent. */
struct Settings final {
    /** Per-frame A* iterations shared by all agents (bounds path search cost). */
    int pathIterationsPerFrame = 1500;
    /** Tile builds that may run on worker threads at once. */
    int maxTileJobs = 4;
    /** Tiles linked into the mesh per frame. */
    int tileCommitsPerFrame = 3;
    /** Seconds between scans of the scene's static colliders for changes. */
    float geometryScanInterval = 0.25F;
    /** Physics rays the AI may cast per frame (sight, cover, hearing occlusion). */
    int raysPerFrame = 160;
    /** Players' bullets (Physics::shootRay impacts) hurt agents they hit, and are heard. */
    bool bulletImpactsHurtAgents = true;
    float bulletDamage = 34.0F;
    /** Expensive tactical queries (position sampling, cover search) allowed per frame; spreads spikes. */
    int tacticalQueriesPerFrame = 6;
    /** Radio alarms reach squads of the same faction within this distance. */
    float regionRadius = 160.0F;
    /** Seconds after a missed check-in before the network reacts. */
    float radioReplyTimeout = 10.0F;
    /** Hit zones change damage and wound agents (legs, arms). */
    bool hitZones = true;
    /** NPCs notice traces (blood, bodies, magazines, footprints). */
    bool traces = true;
    /** On-screen agent info (health, action, state). The game runtime toggles it with the H key. */
    bool overlay = false;
    float overlayRange = 90.0F;
    /** Draw navmesh / paths / cover / senses in the scene (debug meshes). Bitmask of DebugFlag. */
    std::uint32_t debugFlags = 0;
};
enum DebugFlag : std::uint32_t { DebugNavMesh = 1, DebugCover = 2, DebugPaths = 4, DebugSenses = 8 };

[[nodiscard]] Settings& settings(Scene& scene);

} // namespace Engine::AI
