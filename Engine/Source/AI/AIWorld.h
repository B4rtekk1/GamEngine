#pragma once

/** Private state of the scene AI. See Engine/AI/AI.h for the public API. */

#include "Engine/AI/AI.h"
#include "Engine/AI/BehaviorTree.h"
#include "Engine/AI/Intel.h"
#include "Engine/AI/Navigation.h"
#include "Engine/ECS/Registry.h"
#include "Engine/Scene/Scene.h"

#include <array>
#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <memory>
#include <mutex>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Engine::AI {

struct SceneAccess final {
    static Registry& registry(Scene& scene) noexcept {
        return scene.registry_;
    }
    static ObjectId objectId(const GameObject& object) noexcept {
        return object.objectId();
    }
};

class AIWorld;
struct Agent;
struct DebugMesh;

/** What behaviour tree nodes work with. */
struct AgentCtx final {
    AIWorld& world;
    Agent& agent;
    AIAgentComponent& cfg;
    float dt = 0.0F;
};

/** A thing agents can notice, snapshotted once per frame. */
struct TargetInfo final {
    Entity entity = NullEntity;
    ObjectId id = 0;
    std::uint8_t faction = 0;
    glm::vec3 position{};
    glm::vec3 velocity{};
    float stealth = 1.0F;
    float aimHeight = 1.3F;
    float headHeight = 1.7F;
    float priority = 1.0F;
    float noise = 1.0F;
    float speed = 0.0F;
    bool agent = false;
    bool crouched = false;
    bool dead = false;
    bool downed = false;
    bool crouchedPose = false;
    float yaw = 0.0F;
    float eyeHeight = 1.6F;
};

/** A ray test that may not have been cast (budget exhausted): callers must not treat Unknown as "clear". */
enum class RayResult : std::uint8_t { Clear, Blocked, Unknown };

enum class RescueRole : std::uint8_t { None, Medic, Guard };

enum class CoverPhase : std::uint8_t { None, Moving, Hidden, Peeking, Returning };

struct Agent final {
    Entity entity = NullEntity;
    ObjectId id = 0;
    NavAgent nav;
    PerceptionMemory memory;
    BT::Tree<AgentCtx> tree;

    // Pose (refreshed every frame from the transform).
    glm::vec3 pos{};
    glm::vec3 vel{};
    float yaw = 0.0F; ///< degrees, body forward = (-sin, 0, -cos)
    glm::vec3 home{};
    bool homeSet = false;

    // Mind.
    AgentMode mode = AgentMode::Idle;
    float awareness = 0.0F;
    ObjectId targetId = 0;
    bool targetVisible = false;
    glm::vec3 targetPos{};
    glm::vec3 targetVel{};
    float targetDist = 1e9F;
    float lastSawTarget = -1e9F;
    float acquiredAt = -1e9F;
    std::uint64_t seenStimulus = 0;
    float nextSense = 0.0F;
    float lastSenseTime = 0.0F;

    glm::vec3 investigatePos{};
    bool hasInvestigate = false;
    float investigateSince = 0.0F;
    float investigateWait = 0.0F;
    bool investigateUrgent = false;

    std::vector<glm::vec3> searchPoints;
    std::size_t searchIndex = 0;
    bool searching = false;
    float searchStarted = 0.0F;
    float searchWait = 0.0F;

    std::size_t patrolIndex = 0;
    int patrolDir = 1;
    float patrolWait = -1.0F;
    float idleLookTimer = 0.0F;
    float idleLookYaw = 0.0F;

    // Combat.
    float health = 100.0F;
    bool dead = false;

    // Teamwork: downed state of this agent, and the rescue job it was given.
    bool downed = false;
    float downedHealth = 0.0F;
    float downedUntil = 0.0F; ///< bleed-out time
    float reviveProgress = 0.0F; ///< seconds of work done on this (downed) agent
    int timesDowned = 0;
    ObjectId rescueTarget = 0;
    RescueRole rescueRole = RescueRole::None;
    float rescueAssignedAt = -1e9F;
    float rescueCooldownUntil = 0.0F;
    float reviveHitAt = -1e9F;
    glm::vec3 guardGoal{};
    bool hasGuardGoal = false;
    float nextGuardQuery = 0.0F;
    float underFireUntil = -1e9F;
    float lastDamageAt = -1e9F;
    ObjectId lastAttacker = 0;
    float fireCooldown = 0.0F;
    int burstLeft = 0;
    float burstPause = 0.0F;
    float aimError = 1.0F;
    std::uint32_t coverId = 0;
    CoverPhase coverPhase = CoverPhase::None;
    float coverTimer = 0.0F;
    bool peekLeft = false;
    float nextCoverSearch = 0.0F;
    glm::vec3 tacticalGoal{};
    bool hasTacticalGoal = false;
    float nextTacticalQuery = 0.0F;
    float tokenDeniedSince = -1.0F;
    bool hasToken = false;
    SquadRole role = SquadRole::Rifleman;
    float lastFiredAt = -1e9F;
    float suppressUntil = -1.0F;
    bool fledAlarm = false;
    int squadSize = 1;
    glm::vec3 peekPos{};
    glm::vec3 strafeGoal{};
    float strafeUntil = 0.0F;
    float tokenRetryAt = 0.0F;
    float suspicion = 0.0F;
    glm::vec3 suspectPos{};
    std::uint64_t moveFrame = 0;

    // Movement requested this frame (BT) / state of the request (locomotion).
    struct MoveRequest final {
        bool active = false;
        glm::vec3 goal{};
        float speed = 0.0F;
        bool crouch = false;
    } move;
    glm::vec3 navGoal{};
    bool navHasGoal = false;
    bool arrived = false;
    bool pathFailed = false;
    float navIssuedAt = -1e9F;
    glm::vec3 lookTarget{};
    bool hasLook = false;
    bool crouched = false;
    const char* action = "";

    // Alert level (GhostSector "Traces and radio"): the computed level, and a floor raised by events
    // (a body, a missed radio reply, a region alarm) that cools down one step at a time.
    AlertLevel alert = AlertLevel::Calm;
    AlertLevel alertFloor = AlertLevel::Calm;
    float alertFloorUntil = 0.0F;

    // Wounds by hit zone ("NPC injuries and survival").
    bool legWound = false;
    bool weaponArmWound = false;
    bool supportArmWound = false;
    float bleedRate = 0.0F; ///< health per second
    float staggerUntil = 0.0F;
    float bandageProgress = 0.0F;
    float nextBloodDrop = 0.0F;
    glm::vec3 lastBloodPos{1e9F};

    // Morale and suppression.
    float morale = 1.0F;
    float suppression = 0.0F;

    // Weapon.
    int ammo = 30;
    float reloadUntil = 0.0F;

    // Hunting (search driven by the intel map) and coordinated search.
    bool hunting = false;
    glm::vec3 searchCenter{};
    float nextHuntQuery = 0.0F;

    // Traces.
    float nextTraceScan = 0.0F;
    std::vector<std::uint32_t> seenTraces;
    std::uint64_t trailOwner = 0;
    std::uint32_t trailTrace = 0;
    TraceType investigateTrace = TraceType::Blood;
    bool investigatingTrace = false;

    // Exposure cache of the current sight target (avoids re-casting rays at a target that barely moved).
    struct ExposureCache final {
        ObjectId target = 0;
        glm::vec3 eye{};
        glm::vec3 targetPos{};
        float exposure = 0.0F;
        float time = -1e9F;
    };
    std::array<ExposureCache, 6> exposureCache{};

    // Off-mesh traversal.
    float travelT = 0.0F;
    float travelDuration = 0.0F;
    glm::vec3 travelFrom{};
    glm::vec3 travelTo{};
    OffMeshKind travelKind = OffMeshKind::Jump;

    [[nodiscard]] glm::vec3 forward() const noexcept {
        const float r = glm::radians(yaw);
        return {-std::sin(r), 0.0F, -std::cos(r)};
    }
};

class AIWorld final {
  public:
    explicit AIWorld(Scene& scene);
    ~AIWorld();
    AIWorld(const AIWorld&) = delete;
    AIWorld& operator=(const AIWorld&) = delete;

    void update(float dt);
    void bakeAll();
    void updateDebug();
    void replaceDebugActor(Actor& actor, const char* name, DebugMesh& soup);

    // ---- state (public to the AI translation units) -------------------------------------------
    Scene& scene;
    Registry& registry;
    Settings settings;
    float now = 0.0F;
    float dt = 0.0F;
    std::uint64_t frame = 0;
    mutable std::mt19937 rng{1337};
    Stats stats;

    // Navmesh.
    NavMeshSettings navSettings;
    NavMeshSurfaceComponent surface;
    bool haveSurface = false;
    std::unique_ptr<NavMesh> nav;
    CoverMap cover;
    AttackTokens tokens;
    SquadRegistry squads;
    std::vector<NavAreaBox> areaBoxes;

    // Agents.
    std::unordered_map<Entity, std::unique_ptr<Agent>> agents;
    std::unordered_map<ObjectId, Agent*> agentById;
    float nextPrune = 0.0F;
    std::vector<TargetInfo> targets;
    std::unordered_map<ObjectId, std::size_t> targetIndex;
    /** Uniform grid over targets (xz, 8 m cells), rebuilt every frame for neighbour queries. */
    std::unordered_map<std::int64_t, std::vector<std::uint32_t>> targetGrid;
    static constexpr float TargetCell = 8.0F;
    int queriesLeft = 0;
    std::vector<Stimulus> stimuli;
    std::uint64_t stimulusBase = 1; ///< id of stimuli[0]
    std::array<std::array<Relation, 8>, 8> relations{};
    std::unordered_map<std::uint16_t, Relation> customRelations;
    std::unordered_map<Entity, glm::vec3> lastPositions;
    std::unordered_map<Entity, float> footstepTimers;
    float nextRoleUpdate = 0.0F;
    float nextRescueUpdate = 0.0F;
    int raysLeft = 0;
    int pathBudgetLeft = 0;
    std::uint64_t lastImpactSignature = 0;
    bool impactsPrimed = false;

    // Squad comms (delayed sighting sharing).
    struct SquadMessage final {
        float deliverAt = 0.0F;
        std::uint32_t squad = 0;
        std::uint64_t sender = 0;
        ObjectId target = 0;
        std::uint8_t targetFaction = 0;
        glm::vec3 position{};
    };
    std::vector<SquadMessage> squadMessages;

    // Intelligence (GhostSector "Enemy AI": traces, the where-are-they map, radio, region alerts).
    TraceMap traces;
    /** Per observing faction: evidence of where its hostiles are. */
    std::unordered_map<std::uint8_t, IntelMap> intel;
    struct RadioUnit final {
        std::uint8_t faction = 0;
        std::uint32_t squad = 0;
        glm::vec3 lastPosition{};
        float nextCheck = 0.0F;
        float missedAt = -1.0F;
        float answeredUntil = -1.0F;
        float interval = 60.0F;
        bool gone = false;
    };
    std::unordered_map<ObjectId, RadioUnit> radioUnits;
    struct JamZone final {
        glm::vec3 center{};
        float radius = 0.0F;
        float until = 0.0F;
    };
    std::vector<JamZone> jamZones;
    struct RegionAlert final {
        float deliverAt = 0.0F;
        std::uint8_t faction = 0;
        std::uint32_t fromSquad = 0;
        glm::vec3 position{};
        AlertLevel level = AlertLevel::Suspicious;
        bool respond = false;
    };
    std::vector<RegionAlert> regionAlerts;
    struct SquadState final {
        int peak = 0;
        bool reinforcementsCalled = false;
        float lastBroadcast = -1e9F;
        std::vector<std::pair<glm::vec3, float>> searched; ///< spots checked recently (shared search)
    };
    std::unordered_map<std::uint32_t, SquadState> squadStates;
    float nextIntelUpkeep = 0.0F;
    /** Patrol route actor by name (resolved at most every 2 s instead of a scene search per agent per frame). */
    struct RouteCacheEntry final {
        Entity entity = NullEntity;
        float resolvedAt = -1e9F;
    };
    std::unordered_map<std::string, RouteCacheEntry> routeCache;

    // ---- helpers shared between translation units ----------------------------------------------
    [[nodiscard]] Relation relationOf(std::uint8_t a, std::uint8_t b) const;
    [[nodiscard]] bool hostile(std::uint8_t a, std::uint8_t b) const {
        return relationOf(a, b) == Relation::Hostile;
    }
    [[nodiscard]] glm::vec3 worldPosition(Entity entity) const;
    [[nodiscard]] Agent* findAgent(ObjectId id);
    [[nodiscard]] const TargetInfo* findTarget(ObjectId id) const;
    void emitStimulus(const Stimulus& stimulus);
    /** True when a physics ray from->to hits something other than `ignore`/`allowed` (consumes the ray budget). */
    [[nodiscard]] bool rayBlocked(const glm::vec3& from, const glm::vec3& to, ObjectId ignore, ObjectId allowed);
    /** Like rayBlocked, but says Unknown when the ray budget is spent instead of guessing "clear". */
    [[nodiscard]] RayResult rayTest(const glm::vec3& from, const glm::vec3& to, ObjectId ignore, ObjectId allowed);
    /** Takes one of the per-frame expensive tactical query slots (position sampling, cover search). */
    [[nodiscard]] bool takeQuery() {
        if (queriesLeft <= 0)
            return false;
        --queriesLeft;
        return true;
    }
    /** Targets within `radius` (xz) of `center`, via the target grid. */
    void nearbyTargets(const glm::vec3& center, float radius, std::vector<const TargetInfo*>& out) const;
    void damageAgent(Agent& victim, float amount, ObjectId attacker, const glm::vec3& point, HitZone zone);
    void damageAgent(Agent& victim, float amount, ObjectId attacker, const glm::vec3& point);
    void killAgent(Agent& victim, ObjectId killer);
    /** Shoots an agent down instead of killing it (see AIAgentComponent::bleedOutSeconds). */
    void downAgent(Agent& victim, ObjectId attacker);
    /** Back on its feet. `helper` may be 0 (scripted). */
    void reviveAgent(Agent& wounded, ObjectId helper);
    [[nodiscard]] bool canBeDowned(const Agent& victim) const;
    void setMode(Agent& agent, AgentMode mode);
    /** Raises the alert floor of `agent` to at least `level` for `seconds` (it then cools down step by step). */
    void raiseAlert(Agent& agent, AlertLevel level, float seconds);
    /** Evidence for faction `observer` that a hostile is near `position`. */
    void reportIntel(std::uint8_t observer, const glm::vec3& position, float weight);
    [[nodiscard]] bool jammed(const glm::vec3& position) const;
    /** True when the agent carries a radio (AIAgentComponent::radio, squad leaders and sentries). */
    [[nodiscard]] bool hasRadio(const Agent& agent) const;
    /**
     * Calls the alarm over the radio (or by shouting when there is none / it is jammed): squads of the same
     * faction within Settings::regionRadius raise their alert; with `respond` the nearest ones come to help.
     */
    void broadcastAlert(Agent& caller, const glm::vec3& position, AlertLevel level, bool respond);
    void noticeTrace(Agent& agent, const AIAgentComponent& cfg, const Trace& trace);

    // ---- navmesh side (AINavigation.cpp) -------------------------------------------------------
    void updateNavigation();
    [[nodiscard]] bool navReadyAround(const glm::vec3& position) const;

    // ---- agent side (AIAgents.cpp) --------------------------------------------------------------
    void updateAgents();
    /** Radio check-ins, region alerts, reinforcement requests, trace/intel upkeep (AIIntel.cpp). */
    void updateIntel();
    /** Per-agent, per-frame: bleeding (and its blood trail), morale, suppression, trace spotting. */
    void agentUpkeep(Agent& agent, const AIAgentComponent& cfg);
    /** Recomputes the agent's alert level from its state and floor; publishes changes, calls alarms. */
    void updateAlert(Agent& agent, const AIAgentComponent& cfg);

  private:
    friend struct NavigationImpl;
    struct GeometryEntry final {
        glm::mat4 world{1.0F};
        const void* meshKey = nullptr;
        std::uint64_t revision = 0;
        glm::vec3 boundsMin{};
        glm::vec3 boundsMax{};
        NavGeometry geometry;
        std::uint64_t stamp = 0;
        std::uint32_t shapeHash = 0;
    };
    struct TileJob final {
        std::uint64_t generation = 0;
    };
    std::unordered_map<Entity, GeometryEntry> geometry_;
    std::uint64_t geometryStamp_ = 0;
    float nextGeometryScan_ = 0.0F;
    float nextStreaming_ = 0.0F;
    std::unordered_set<std::uint64_t> dirtyTiles_;
    std::unordered_map<std::uint64_t, TileJob> jobs_;
    std::unordered_set<std::uint64_t> wanted_;
    std::mutex doneMutex_;
    std::vector<std::pair<NavTileData, std::uint64_t>> done_;
    std::vector<std::pair<int, int>> coverQueue_;
    std::unordered_map<Entity, std::uint32_t> linkIds_;
    glm::vec3 geometryMin_{0.0F};
    glm::vec3 geometryMax_{0.0F};
    bool haveGeometry_ = false;
    std::uint64_t generation_ = 1;
    Actor debugNavActor_;
    Actor debugCoverActor_;
    Actor debugPathActor_;
    std::uint64_t debugRevision_ = 0;
    glm::vec3 debugFocus_{1e9F};
    float nextDebug_ = 0.0F;
    std::unordered_set<std::uint64_t> emptyTiles_;
    std::unordered_set<std::uint64_t> geoTiles_;
    bool geoTilesDirty_ = true;
    std::uint64_t builtCount_ = 0;
    std::shared_ptr<std::atomic<int>> runningJobs_ = std::make_shared<std::atomic<int>>(0);

    void syncSurface();
    void scanGeometry();
    void rebuildGeometryTiles();
    void collectColliders(std::vector<Entity>& seen, bool& changed);
    void markDirty(const glm::vec3& min, const glm::vec3& max);
    void updateStreaming();
    void startJob(int tx, int tz);
    void commitTiles(int maxCommits);
    void updateCover();
    void syncLinks();
    void assembleTileGeometry(int tx, int tz, NavGeometry& out) const;
    void buildCoverForTile(int tx, int tz);
    [[nodiscard]] static std::uint64_t tileKeyOf(int tx, int tz) noexcept {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(tx)) << 32U) |
               static_cast<std::uint32_t>(tz);
    }
    void collectAnchors(std::vector<glm::vec3>& anchors) const;
};

// ---- agent operations shared by the behaviour tree and the agent update (AIAgents.cpp) ----------
namespace ops {
/** Requests walking to `goal`; Running while on the way, Success on arrival, Failure when unreachable. */
BT::Status moveTo(AgentCtx& c, const glm::vec3& goal, float speed, bool crouch = false);
void stop(AgentCtx& c, bool crouch = false);
void look(AgentCtx& c, const glm::vec3& point);
/** Fires bursts at `aimPoint` following the weapon's rate of fire. `suppress` sprays without a real aim. */
void fire(AgentCtx& c, const glm::vec3& aimPoint, bool suppress);
bool requestToken(AgentCtx& c);
[[nodiscard]] float healthFraction(const AgentCtx& c);
[[nodiscard]] bool inWeaponRange(const AgentCtx& c);
[[nodiscard]] glm::vec3 targetAimPoint(const AgentCtx& c);
} // namespace ops

/** Builds the behaviour tree for an archetype (AIBehavior.cpp). */
[[nodiscard]] BT::Tree<AgentCtx> buildBehavior(AIArchetype archetype);

/** Forgets the runtime overlay's canvas labels of a scene (AIOverlay.cpp). */
void resetOverlay(const Scene& scene);

/** Per-scene state registry. */
[[nodiscard]] AIWorld* findWorld(const Scene& scene);
[[nodiscard]] AIWorld& worldOf(Scene& scene);

} // namespace Engine::AI
