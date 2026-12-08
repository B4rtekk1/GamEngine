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
 *  - movement is funnel-path following with local avoidance, driving the CharacterController.
 */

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
};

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
};

// --- events (published on EventBus::global()) ---------------------------------------------------

/** An AI agent fired. `hit` is the actor the shot struck (invalid when it hit nothing or only geometry). */
struct AIShotEvent final {
    Actor shooter;
    Vec3 origin;
    Vec3 end;
    Actor hit;
    float damage = 0.0F;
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

/** Hurts an agent (bullet, explosion...). Returns true when the victim is an agent. */
bool damage(Scene& scene, Actor victim, float amount, Actor attacker = {}, Vec3 hitPoint = {});

/** Forces an agent into combat with `target` (cutscenes, scripted ambushes). */
void alert(Scene& scene, Actor agent, Actor target);

/** Brings a downed agent back on its feet (scripted heal, a player medic). Returns false if it was not downed. */
bool revive(Scene& scene, Actor wounded, Actor helper = {});

void setRelation(Scene& scene, std::uint8_t factionA, std::uint8_t factionB, Relation relation);
[[nodiscard]] Relation relation(const Scene& scene, std::uint8_t factionA, std::uint8_t factionB);

[[nodiscard]] std::optional<AgentView> inspect(Scene& scene, Actor agent);
[[nodiscard]] Stats stats(const Scene& scene);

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
    /** Draw navmesh / paths / cover / senses in the scene (debug meshes). Bitmask of DebugFlag. */
    std::uint32_t debugFlags = 0;
};
enum DebugFlag : std::uint32_t { DebugNavMesh = 1, DebugCover = 2, DebugPaths = 4, DebugSenses = 8 };

[[nodiscard]] Settings& settings(Scene& scene);

} // namespace Engine::AI
