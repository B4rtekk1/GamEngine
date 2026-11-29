#pragma once

#include "Engine/Destruction/Damage.h"
#include "Engine/ECS/Actor.h"
#include "Engine/Math/Vec3.h"

#include <cstdint>
#include <filesystem>

namespace Engine {
class Scene;
struct RaycastHit;
} // namespace Engine

namespace Engine::Destruction {

/**
 * Tuning for bullet damage on static meshes. Every hit carves a real crater
 * into the geometry; enough hits close together (a corner, an edge, the same
 * spot on a wall) break a chunk off, which falls as a physics body.
 */
struct ImpactSettings final {
    /** Spall crater radius on the surface, metres (rifle round on concrete: 2-3 cm). */
    float holeRadius = 0.026F;
    /** Depth of the bullet channel into the material, metres; the spall is about a third of it. */
    float holeDepth = 0.045F;
    /** Hits within `breakRadius` of each other that break a chunk off. 0 disables chunks. */
    int hitsToBreak = 4;
    float breakRadius = 0.16F;
    /** Size range of a broken chunk (radius, metres). */
    float chunkRadiusMin = 0.09F;
    float chunkRadiusMax = 0.16F;
    /** Material density for the chunk's mass, kg/m^3 (concrete ~2400). */
    float density = 2400.0F;
    /** Debris pieces kept alive; the oldest one is removed past this. */
    int maxDebris = 48;
    /** Seconds before a debris piece is removed. */
    float debrisLifetime = 45.0F;
    /** Brightness of the freshly exposed spall (unweathered concrete reads lighter). */
    float freshShade = 1.12F;
    /** Brightness of the bullet's own channel at the bottom of the crater. */
    float coreShade = 0.2F;
    /**
     * Polygon chips thrown out of every impact (purely visual, no physics;
     * also enables the material's own fragments on destructibles). 0: off,
     * impacts give off dust instead.
     */
    int chipsPerHit = 0;
    /** Scale of the dust puff of every impact (0: none). */
    float dust = 1.0F;
    /**
     * Textured meshes would re-upload their textures on every carve (the
     * renderer keys textures by mesh resource). Off until that is shared.
     */
    bool allowTexturedMeshes = false;
    /**
     * Run the geometry carve on a worker thread and apply it in update()
     * (a frame or two later). Off: carve and apply inside applyImpact().
     */
    bool asynchronous = true;
    /** Health a round takes from a destructible's chunk (DestructibleComponent). */
    float chunkDamage = 35.0F;
    /** Impulse (N s) a round gives a chunk it breaks off. */
    float chunkImpulse = 6.0F;
};

struct ImpactResult final {
    /** The impact was taken by geometry (a crater, possibly still being carved). */
    bool carved{};
    /** A chunk breaks off; its debris body appears once the carve is applied. */
    bool broke{};
    /** The debris body, only when the carve ran synchronously. */
    Actor debris;
};

/**
 * Applies one bullet impact. Only static meshes (no rigidbody, or a static
 * one) whose MeshRenderer and collider are on the hit actor are carved.
 * The first carve gives the actor its own copy of a shared mesh. Chunk
 * breaks replace a primitive collider with a triangle-mesh collider so later
 * shots pass through the gap.
 */
ImpactResult applyImpact(Scene& scene, const RaycastHit& hit, Vec3 direction, const ImpactSettings& settings = {});

/**
 * Advances destruction: applies finished carves, animates fragments, ages
 * debris, splits new destructibles into chunks, runs collapses, lets broken
 * chunks come to rest and autosaves the world state. Call once per frame
 * while the scene simulates (Application and the editor's play mode do).
 */
void update(Scene& scene, float deltaTime, const ImpactSettings& settings = {});

/** Forgets the damage and debris bookkeeping of `scene` (scene unload). */
void reset(const Scene& scene);

// --- Structural destruction (DestructibleComponent) -------------------------

/** Damage to the chunk (or piece of debris) `target` belongs to. */
struct ChunkDamageResult final {
    /** `target` is a chunk or a piece of debris of a destructible. */
    bool structural{};
    /** It broke off (or crumbled) because of this damage. */
    bool broke{};
    /** Chunks that lost their support and collapse as a result. */
    int collapsed{};
    /** `target` was still one object: this hit starts its fracture. */
    bool whole{};
};

/**
 * Shorthand for applyDamage() with a projectile event on `target` (the
 * material's projectile factor applies). Takes `damage` health from a destructible's chunk; at zero it breaks off
 * with `impulse` (N s) applied at `point`, and whatever it held up may
 * collapse. Resting debris that runs out of health crumbles away.
 */
ChunkDamageResult damageChunk(Scene& scene, ObjectId target, float damage, Vec3 point, Vec3 impulse = {});

struct ExplosionSettings final {
    float radius = 5.0F;
    /** Damage at the centre; falls off quadratically to 0 at `radius`. */
    float damage = 6000.0F;
    /** Chunks closer than this fraction of the radius are blown out whatever their health. */
    float coreFraction = 0.35F;
    /** Launch speed (m/s) at the centre for broken chunks and loose bodies. */
    float speed = 14.0F;
};

/**
 * Fracture on demand: a Voronoi destructible stays one object until it is
 * first hit, then shatters around that point (dense small shards there,
 * larger jagged pieces farther away). The pieces are computed on a worker
 * thread and swapped in a frame or two later; damage meanwhile is replayed
 * on them. Off: the fracture finishes inside the hit (tests, tools).
 */
void setAsynchronousFracture(Scene& scene, bool enabled);
/** Waits for fractures still being computed and swaps them in. */
void finishPendingFractures(Scene& scene);

/**
 * Most falling debris simulated at once: rigid bodies (large and medium
 * tiers) and particle-simulated pieces (small tier). Past a budget the
 * oldest come to rest where they are. Defaults 256 / 1024.
 */
void setDebrisBudget(Scene& scene, int maxRigidBodies, int maxParticles = 1024);

/**
 * Shorthand for applyDamage() with an explosion event. Blast at `centre`:
 * damages chunks, bends plastic objects, throws debris and loose rigid
 * bodies. Returns chunks broken.
 */
int explode(Scene& scene, Vec3 centre, const ExplosionSettings& settings = {});

/** Is `target` a chunk of a destructible still standing in place? */
[[nodiscard]] bool isStructureChunk(const Scene& scene, ObjectId target);

struct DestructionStats final {
    int structures{};
    /** Not hit yet (or being fractured): still one object. */
    int structuresIntact{};
    int chunksInPlace{};
    int chunksFalling{};
    int chunksResting{};
    int chunksGone{};
    /** Falling debris per simulation tier (rigid bodies: large + medium). */
    int largeBodies{};
    int mediumBodies{};
    int particleDebris{};
    /** Visual fragments in flight (DebrisManager). */
    int fragmentsActive{};
    /** Fractures (whole objects and pieces of pieces) being computed on workers. */
    int fracturesPending{};
    /** Fractures swapped in so far and their total / latest generation time (worker time). */
    int fractures{};
    double fractureMilliseconds{};
    double lastFractureMilliseconds{};
    /** Dents on intact plastic objects, and main-thread time spent deforming meshes. */
    int dents{};
    double deformMilliseconds{};
};
[[nodiscard]] DestructionStats stats(const Scene& scene);

// --- World state persistence --------------------------------------------------

/**
 * Persist destruction of `scene` in `path`: it is loaded before the
 * destructibles are first split (so it must be set before the first
 * update()), and saved every `autosaveSeconds` while something changed.
 * Call saveWorldState() on exit to keep the last moments too.
 */
void setWorldStateFile(Scene& scene, std::filesystem::path path, float autosaveSeconds = 10.0F);

/** Writes the current state to the file set by setWorldStateFile(). */
bool saveWorldState(Scene& scene);

/** Writes the current state to `path` (atomically: temp file + rename). */
bool saveWorldState(Scene& scene, const std::filesystem::path& path);

/**
 * Reads a world state to apply when the destructibles are split. Only
 * possible before they are (returns false afterwards, or if the file is
 * missing or damaged).
 */
bool loadWorldState(Scene& scene, const std::filesystem::path& path);

} // namespace Engine::Destruction

namespace Engine::Destruction {
struct WorldState;
/** Snapshot of the destruction in `scene` (what saveWorldState writes). */
[[nodiscard]] WorldState captureWorldState(const Scene& scene);
/** Applies `state` when the destructibles are split; false once they are. */
bool applyWorldState(Scene& scene, WorldState state);

} // namespace Engine::Destruction
