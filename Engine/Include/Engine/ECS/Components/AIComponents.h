#pragma once

/**
 * @file AIComponents.h
 * @brief Authoring data for the AI module (Engine/AI/AI.h).
 *
 *  - AIAgentComponent: a brain-driven character. Needs a CharacterControllerComponent to walk through
 *    physics (without one it glides along the navmesh).
 *  - AIPerceivableComponent: marks something agents can notice (the player, vehicles, decoys).
 *  - AIPatrolRouteComponent: waypoints an agent walks when nothing is going on.
 *  - NavMeshSurfaceComponent: bake / streaming settings; at most one per scene (the first enabled wins).
 *  - NavMeshLinkComponent: an off-mesh connection (jump, climb, vault, drop) between two local points.
 *
 * Runtime state (paths, memory, awareness) lives in the AI system, not in components.
 */

#include "Engine/AI/NavMesh.h"
#include "Engine/Math/Vec3.h"

#include <cstdint>
#include <string>
#include <vector>

namespace Engine {
// NOLINTBEGIN(readability-magic-numbers)

/** Well known factions; any other number is a faction of its own. Hostility is set with AI::setRelation. */
namespace AIFaction {
inline constexpr std::uint8_t Neutral = 0;
inline constexpr std::uint8_t Player = 1;
inline constexpr std::uint8_t Enemy = 2;
inline constexpr std::uint8_t Civilian = 3;
inline constexpr std::uint8_t Ally = 4;
} // namespace AIFaction

enum class AIArchetype : std::uint8_t {
    /** Infantry: patrols, investigates, takes cover, flanks, suppresses. */
    Soldier,
    /** Holds its post, scans, and calls for help; never leaves a small leash. */
    Sentry,
    /** Never fights: flees from danger and raises the alarm. */
    Civilian,
    /** Long-range hold position shooter, relocates when found. */
    Sniper,
};

/** 0 = decided by the squad; otherwise AI::SquadRole + 1. */
enum class AIRolePreference : std::uint8_t { Auto, Rifleman, Assault, Support, Flanker, Marksman, Leader };

struct AIAgentComponent final {
    bool enabled = true;
    std::uint8_t faction = AIFaction::Enemy;
    /** Agents with the same non-zero squad id share sightings and split into roles. */
    std::uint32_t squad = 0;
    AIArchetype archetype = AIArchetype::Soldier;
    AIRolePreference role = AIRolePreference::Auto;

    // Locomotion (metres per second).
    float walkSpeed = 1.7F;
    float runSpeed = 4.6F;
    float crouchSpeed = 1.3F;
    /** Degrees per second the body can turn. */
    float turnRate = 420.0F;
    float acceleration = 14.0F;

    // Senses.
    float sightRange = 70.0F;
    /** Full field of view in degrees. */
    float fieldOfView = 110.0F;
    float eyeHeight = 1.6F;
    float hearing = 1.0F;
    /** Seconds to notice an exposed target at point blank. */
    float reactionTime = 0.7F;
    /** Seconds a lost target is still remembered. */
    float memorySeconds = 25.0F;

    // Combat.
    float health = 100.0F;
    /** 0 = never hits, 1 = laser; also scales with distance and movement. */
    float accuracy = 0.55F;
    float damage = 11.0F;
    float fireRate = 7.0F;
    int burstSize = 4;
    float weaponRange = 65.0F;
    /** Willingness to push forward / take risks, 0..1. */
    float aggression = 0.55F;
    /** Resistance to retreating when hurt, 0..1. */
    float courage = 0.5F;

    /** Name of an actor carrying an AIPatrolRouteComponent. */
    std::string patrolRoute;

    // Teamwork. A squad mate shot to zero health is *downed*, not dead, as long as another squad
    // member is still on its feet; the others cover it and a medic revives it.
    /** Seconds a downed agent lives without help; 0 = dies at once. */
    float bleedOutSeconds = 25.0F;
    /** Health pool while downed: hits drain it, empty means dead. */
    float downedHealth = 25.0F;
    /** Seconds a rescuer needs next to the downed agent. */
    float reviveSeconds = 4.0F;
    /** Health a revived agent gets back, as a fraction of `health`. */
    float revivedHealthFraction = 0.4F;
    /** Willing to run to a downed squad mate (false: may only cover it). */
    bool canRescue = true;

    // Intelligence and survival (GhostSector design: "Traces and radio", "NPC injuries and survival").
    /** Carries a radio: makes check-ins (a missed reply raises the alarm) and calls region alarms.
     *  Squad leaders (role Leader) and sentries always have one. */
    bool radio = false;
    /** Seconds between radio check-ins. */
    float radioCheckInterval = 60.0F;
    /** Rounds per magazine (0 = never reloads). */
    int magazineSize = 30;
    float reloadSeconds = 2.4F;
    /** Seconds to bandage a bleeding wound (in cover, when nobody is shooting at it). */
    float bandageSeconds = 5.0F;

    [[nodiscard]] bool operator==(const AIAgentComponent&) const = default;
};

struct AIPerceivableComponent final {
    bool enabled = true;
    std::uint8_t faction = AIFaction::Player;
    /** Camouflage: 1 normal, 0.5 half the sighting distance, 1.3 conspicuous. */
    float visibility = 1.0F;
    /** Multiplier on the noise this actor makes (footsteps, gear). */
    float noise = 1.0F;
    /** Where on the body to aim and test sight (metres above the pivot / feet). */
    float aimHeight = 1.3F;
    float headHeight = 1.7F;
    /** Marks a "valuable" target (the player): squads prefer it. */
    float priority = 1.0F;

    [[nodiscard]] bool operator==(const AIPerceivableComponent&) const = default;
};

struct AIPatrolRouteComponent final {
    /** World space positions. */
    std::vector<Vec3> points;
    bool loop = true;
    bool pingPong = false;
    float waitSeconds = 2.0F;
    /** Walk (false) or jog (true) between waypoints. */
    bool run = false;

    [[nodiscard]] bool operator==(const AIPatrolRouteComponent& other) const {
        if (loop != other.loop || pingPong != other.pingPong || waitSeconds != other.waitSeconds || run != other.run ||
            points.size() != other.points.size())
            return false;
        for (std::size_t i = 0; i < points.size(); ++i)
            if (points[i].x() != other.points[i].x() || points[i].y() != other.points[i].y() ||
                points[i].z() != other.points[i].z())
                return false;
        return true;
    }
};

enum class NavMeshCoverage : std::uint8_t {
    /** Tiles are built around agents and perceivables (open worlds, streamed terrain). */
    AroundActors,
    /** Everything the scene's colliders cover is baked as soon as the scene starts. */
    WholeScene,
};

struct NavMeshSurfaceComponent final {
    bool enabled = true;
    AI::NavMeshSettings settings{};
    NavMeshCoverage coverage = NavMeshCoverage::AroundActors;
    /** AroundActors: tiles within this distance of an actor are kept built. */
    float streamRadius = 120.0F;
    /** Rebuild tiles when static colliders move, appear or vanish (destruction, doors, props). */
    bool trackChanges = true;
    /** Generate cover points for the tactical AI. */
    bool generateCover = true;

    [[nodiscard]] bool operator==(const NavMeshSurfaceComponent&) const = default;
};

struct NavMeshLinkComponent final {
    bool enabled = true;
    /** Local space end points (transformed by the actor). */
    Vec3 start{-1.0F, 0.0F, 0.0F};
    Vec3 end{1.0F, 0.0F, 0.0F};
    float radius = 0.6F;
    bool bidirectional = true;
    AI::OffMeshKind kind = AI::OffMeshKind::Jump;

    [[nodiscard]] bool operator==(const NavMeshLinkComponent& other) const {
        return enabled == other.enabled && start.x() == other.start.x() && start.y() == other.start.y() &&
               start.z() == other.start.z() && end.x() == other.end.x() && end.y() == other.end.y() &&
               end.z() == other.end.z() && radius == other.radius && bidirectional == other.bidirectional &&
               kind == other.kind;
    }
};

// NOLINTEND(readability-magic-numbers)
} // namespace Engine
