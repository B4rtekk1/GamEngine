// Structural destruction (DestructionManager): objects with a
// DestructibleComponent are split into chunks when the scene starts
// simulating, damage events (DamageSystem) take health from chunks and
// spread through the fracture graph, whatever loses its load path
// collapses, broken chunks fall in one of three simulation tiers
// (PhysicsIntegration), destroyed debris fractures again (hierarchical
// fracture) and resting pieces stay in the world, saved as a delta against
// the authored scene. Material behaviour comes from MaterialDestructionModel.

#include "DestructionInternal.h"

#include "Engine/Core/Diagnostics.h"
#include "Engine/Core/Profiler.h"
#include "Engine/Core/TaskScheduler.h"
#include "Engine/Destruction/Damage.h"
#include "Engine/Destruction/Debris.h"
#include "Engine/Destruction/Deformation.h"
#include "Engine/Destruction/Destruction.h"
#include "Engine/Destruction/Fracture.h"
#include "Engine/Destruction/MaterialModel.h"
#include "Engine/Destruction/StructuralGraph.h"
#include "Engine/Destruction/WorldState.h"
#include "Engine/ECS/Components/ColliderComponent.h"
#include "Engine/ECS/Components/DestructibleComponent.h"
#include "Engine/ECS/Components/RigidbodyComponent.h"
#include "Engine/ECS/Components/RigidbodyRuntime.h"
#include "Engine/ECS/GameObject.h"
#include "Engine/Physics/PhysicsSystem.h"
#include "Engine/Scene/Components/IdentityComponents.h"
#include "Engine/Scene/TransformSystem.h"

#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Engine::Destruction {
namespace {

using Detail::eulerDegrees;

enum class ChunkState : std::uint8_t { InPlace, Falling, Resting, Gone };

/** How a loose chunk is simulated (MaterialDestructionModel::largeDebrisVolume / smallDebrisVolume). */
enum class DebrisTier : std::uint8_t {
    /** Rigid body with compound convex collision. */
    Large,
    /** Rigid body with one convex hull. */
    Medium,
    /** No physics body: the lightweight particle simulation. */
    Small,
};

constexpr int MaxFallingStartsPerFrame = 32;
constexpr int MaxParticleGroundProbesPerFrame = 32;

struct Chunk final {
    /** Stable index saves refer to. */
    std::uint32_t index{};
    /** Geometry while in place and at rest (exact collision). */
    std::shared_ptr<const Mesh> mesh;
    /** Slightly shrunken copy (or compound convex parts): the collision of a large falling chunk. */
    std::shared_ptr<const Mesh> hull;
    /** One convex hull: the collision of medium debris. */
    std::shared_ptr<const Mesh> simpleHull;
    /** Scale of the chunk object (authored chunks keep theirs). */
    glm::vec3 scale{1.0F};
    float volume{};
    float mass{};
    float health{};
    float maxHealth{};
    /** Bounding radius of the geometry around its origin, metres. */
    float radius{};
    /** Half its thinnest extent: how high its centre rests above the ground. */
    float restHeight{};
    /** World-space centre while in place (damage propagation, penetration). */
    glm::vec3 home{};
    ObjectId actor{NullObjectId};
    ChunkState state{ChunkState::InPlace};
    DebrisTier tier{DebrisTier::Large};
    /** Drawn by its own renderer (false: in place, drawn as part of the structure's merged mesh). */
    bool rendered{true};
    /** Its triangles in the merged mesh. */
    std::uint32_t firstVertex{};
    std::uint32_t vertexCount{};
    /** Fracture generation: 0 for chunks of the structure, n for pieces of a piece. */
    std::uint8_t level{};
    /** Piece of a destroyed piece: cosmetic, not saved (its parent is saved as destroyed). */
    bool transient{};
    /** A sub-fracture of this chunk is being computed. */
    bool splitting{};
    /** Out of the solver, waiting in StructureState::pendingBreaks to drop. */
    bool pendingBreak{};
};

void releaseGeometry(Chunk& chunk) {
    chunk.mesh.reset();
    chunk.hull.reset();
    chunk.simpleHull.reset();
}

/** Intact: one object until first hit. Fracturing: pieces being computed. Active: chunks. */
enum class Phase : std::uint8_t { Intact, Fracturing, Active };

/** One damage event after the material's factor, as structures consume it. */
struct Hit final {
    DamageType type{DamageType::Projectile};
    glm::vec3 point{};
    glm::vec3 direction{0.0F, 0.0F, -1.0F};
    float damage{};
    float radius{};
    float penetration{};
    glm::vec3 impulse{};
    bool blast{};
    ExplosionSettings explosion{};
};

/** chunkOfActor entry of a structure that is still one object. */
constexpr std::size_t WholeObject = std::numeric_limits<std::size_t>::max();

struct Structure final {
    Phase phase{Phase::Active};
    ObjectId root{NullObjectId};
    UUID uuid{NullUUID};
    DestructibleComponent settings;
    MaterialDestructionModel model{};
    std::uint64_t hash{};
    std::uint32_t indexSpace{};
    std::vector<Chunk> chunks;
    StructuralGraph graph;
    /** Look of the chunks, reused for debris spawned from a save. */
    Material surface{};
    bool materialOverride{};
    bool castShadow{true};
    // Voronoi: what the lazy fracture needs.
    std::shared_ptr<const Mesh> source;
    glm::vec3 position{};
    glm::quat rotation{1.0F, 0.0F, 0.0F, 0.0F};
    glm::vec3 scale{1.0F};
    ShadowCacheMode shadowMode{ShadowCacheMode::Auto};
    FractureSettings fracture;
    glm::vec3 boundsMin{};
    glm::vec3 boundsMax{};
    /** World-space grain direction (planar materials), for damage propagation. */
    glm::vec3 grain{0.0F};
    std::shared_ptr<FractureResult> result;
    TaskHandle job;
    /**
     * In-place chunks draw as one object: a fixed-size triangle soup with a
     * vertex range per chunk. A chunk that leaves gets its own renderer and
     * its range collapses to degenerate triangles (an in-place upload, no
     * draw-table rebuild). Null when the chunks draw individually.
     */
    ObjectId merged{NullObjectId};
    std::shared_ptr<Mesh> mergedMesh;
    std::vector<Hit> events;
    // Plastic materials while intact.
    /** Dents so far (fracture space): applied to the pieces too once it tears. */
    std::vector<Dent> dents;
    /** The object's own tessellated, deformed copy of its mesh (drawn while intact). */
    std::shared_ptr<Mesh> deformed;
    /** Accumulated dent depth relative to the thickness. */
    float strain{};
    float thickness{1.0F};
    /** Health of the whole object while intact (plastic materials and continuous forces). */
    float intactHealth{};
    float intactDamage{};
};

struct Falling final {
    std::size_t structure{};
    std::size_t chunk{};
    float age{};
    float still{};
    int frames{};
    glm::vec3 kick{};
    glm::vec3 spin{};
    bool kicked{};
    bool started{};
    /** Small tier: moved by `body`, not by PhysX. */
    bool particle{};
    Detail::ParticleBody body;
    float probeIn{};
};

struct PendingBreak final {
    std::size_t structure{};
    std::size_t chunk{};
    float delay{};
    glm::vec3 kick{};
};

struct ChunkRef final {
    std::size_t structure{};
    std::size_t chunk{};
};

/** A destroyed piece being split into smaller pieces on a worker. */
struct SubFracture final {
    std::size_t structure{};
    std::size_t chunk{};
    std::shared_ptr<FractureResult> result;
    TaskHandle job;
    /** Where it was hit (world) and the impulse of the hit. */
    glm::vec3 point{};
    glm::vec3 impulse{};
};

struct StructureState final {
    bool scanned{};
    std::vector<Structure> structures;
    std::unordered_map<ObjectId, ChunkRef> chunkOfActor;
    std::vector<Falling> falling;
    std::vector<PendingBreak> pendingBreaks;
    std::vector<SubFracture> subFractures;
    std::optional<WorldState> pending;
    std::filesystem::path file;
    bool fileLoaded{};
    float autosaveSeconds{10.0F};
    float sinceSave{};
    bool dirty{};
    bool asynchronous{true};
    /** Rigid bodies falling at once; past it the oldest freeze where they are. */
    int maxBodies{256};
    int maxParticles{1024};
    int fallingStartsThisFrame{};
    int groundProbesThisFrame{};
    /** Round-robin cursor of the check for chunk objects other code destroyed. */
    std::size_t livenessStructure{};
    std::size_t livenessChunk{};
    int fallingStartsOutsideUpdate{};
    bool updating{};
    std::mt19937 random{0xdec0deU};
    // Diagnostics.
    int fractures{};
    double fractureMilliseconds{};
    double lastFractureMilliseconds{};
    int dents{};
    double deformMilliseconds{};
};

std::unordered_map<const Scene*, StructureState>& structureStates() {
    static std::unordered_map<const Scene*, StructureState> value;
    return value;
}

StructureState* findState(const Scene& scene) {
    const auto found = structureStates().find(&scene);
    return found == structureStates().end() ? nullptr : &found->second;
}

/** World position from the transform cache: call scene.updateTransforms() once before a batch of these. */
glm::vec3 cachedPosition(const Registry& registry, const Entity entity) {
    return glm::vec3{TransformSystem::worldMatrix(registry, entity).native()[3]};
}

glm::quat rotationOf(const glm::mat4& world) {
    const glm::mat3 basis{glm::normalize(glm::vec3{world[0]}), glm::normalize(glm::vec3{world[1]}),
                          glm::normalize(glm::vec3{world[2]})};
    return glm::normalize(glm::quat_cast(basis));
}

glm::quat cachedRotation(const Registry& registry, const Entity entity) {
    return rotationOf(TransformSystem::worldMatrix(registry, entity).native());
}

/**
 * Places a parentless object. Writing the local transform is O(1); the
 * world-space setters update the whole scene's transforms on every call.
 */
void placeRoot(const Actor& actor, const glm::vec3& position, const glm::quat& rotation) {
    if (actor.hasRigidbody()) {
        // A dynamic body takes its pose through PhysX commands.
        actor.setPosition(Vec3{position});
        actor.setRotation(eulerDegrees(rotation));
        return;
    }
    // One transform edit instead of two (each is a change-log entry and a
    // renderer transform update): particle debris moves a thousand pieces a frame.
    const Vec3 euler = eulerDegrees(rotation);
    actor.modifyTransform([&](Transform& transform) {
        transform.position = Vec3{position};
        transform.rotation = euler;
    });
}

/** Pose of a parentless object straight from its local transform (no scene-wide transform update). */
void rootPose(const Registry& registry, const Entity entity, glm::vec3& position, glm::quat& rotation) {
    const glm::mat4 matrix = registry.get<Transform>(entity).matrix().native();
    position = glm::vec3{matrix[3]};
    rotation = rotationOf(matrix);
}

/**
 * Cooks every piece's collision shapes where this runs (a worker), so
 * swapping the pieces in on the main thread only loads them.
 */
void precookCollision(FractureResult& fracture) {
    GE_PROFILE_SCOPE("Destruction Precook");
    const auto cook = [](const std::shared_ptr<const Mesh>& shape) {
        if (shape && !shape->cookedConvex)
            const_cast<Mesh&>(*shape).cookedConvex = PhysicsSystem::cookConvexHull(*shape); // pieces are ours
    };
    for (const FracturePiece& piece : fracture.pieces) {
        if (piece.hull) {
            if (piece.hull->convexCollisionParts.empty())
                cook(piece.hull);
            for (const auto& part : piece.hull->convexCollisionParts)
                cook(part);
        }
        cook(piece.simpleHull);
    }
}

constexpr std::size_t FractureCacheBudget = 256U * 1024U * 1024U;

struct CachedFracture final {
    std::shared_ptr<const FractureResult> result;
    std::size_t bytes{};
};

struct FractureCache final {
    std::mutex mutex;
    std::unordered_map<std::uint64_t, CachedFracture> entries;
    std::deque<std::uint64_t> insertionOrder;
    std::size_t bytes{};
};

FractureCache& fractureCache() {
    static FractureCache cache;
    return cache;
}

std::size_t addAllocatedBytes(const std::size_t total, const std::size_t count, const std::size_t itemSize) {
    const std::size_t max = std::numeric_limits<std::size_t>::max();
    if (itemSize != 0 && count > max / itemSize)
        return max;
    const std::size_t bytes = count * itemSize;
    return bytes > max - total ? max : total + bytes;
}

std::size_t fractureMemoryBytes(const FractureResult& fracture) {
    std::size_t bytes = sizeof(FractureResult);
    bytes = addAllocatedBytes(bytes, fracture.pieces.capacity(), sizeof(FracturePiece));
    bytes = addAllocatedBytes(bytes, fracture.bonds.capacity(), sizeof(FractureBond));
    std::unordered_set<const Mesh*> counted;
    const auto countMesh = [&](const auto& self, const Mesh* mesh) -> void {
        if (mesh == nullptr || !counted.insert(mesh).second)
            return;
        bytes = addAllocatedBytes(bytes, mesh->vertices.capacity(), sizeof(Vertex));
        bytes = addAllocatedBytes(bytes, mesh->indices.capacity(), sizeof(std::uint32_t));
        bytes = addAllocatedBytes(bytes, mesh->convexCollisionParts.capacity(), sizeof(mesh->convexCollisionParts[0]));
        if (mesh->cookedConvex)
            bytes = addAllocatedBytes(bytes, mesh->cookedConvex->capacity(), sizeof(std::uint8_t));
        bytes = addAllocatedBytes(bytes, mesh->images.capacity(), sizeof(Mesh::Image));
        for (const Mesh::Image& image : mesh->images) {
            bytes = addAllocatedBytes(bytes, image.rgbaPixels.capacity(), sizeof(std::uint8_t));
            if (image.cooked) {
                bytes = addAllocatedBytes(bytes, image.cooked->data.capacity(), sizeof(std::uint8_t));
                bytes = addAllocatedBytes(bytes, image.cooked->mips.capacity(), sizeof(Assets::TextureMip));
            }
        }
        for (const auto& part : mesh->convexCollisionParts)
            self(self, part.get());
    };
    for (const FracturePiece& piece : fracture.pieces) {
        countMesh(countMesh, piece.mesh.get());
        countMesh(countMesh, piece.hull.get());
        countMesh(countMesh, piece.simpleHull.get());
    }
    return bytes;
}

void clearFractureCache() {
    FractureCache& cache = fractureCache();
    const std::scoped_lock lock(cache.mutex);
    cache.entries.clear();
    cache.insertionOrder.clear();
    cache.bytes = 0;
}

/** Fractures are shared by every instance of the same mesh, scale and settings. */
std::shared_ptr<const FractureResult> findCachedFracture(const Mesh& mesh, const glm::vec3& scale,
                                                         const FractureSettings& settings, const bool compute) {
    FractureCache& cache = fractureCache();
    const std::uint64_t hash = fractureHash(mesh, scale, settings);
    {
        const std::scoped_lock lock(cache.mutex);
        if (const auto found = cache.entries.find(hash); found != cache.entries.end())
            return found->second.result;
    }
    if (!compute)
        return nullptr;
    auto computed = std::make_shared<FractureResult>(fracture(mesh, scale, settings));
    precookCollision(*computed);
    std::shared_ptr<const FractureResult> result = std::move(computed);
    const std::size_t bytes = fractureMemoryBytes(*result);
    if (bytes > FractureCacheBudget)
        return result;
    const std::scoped_lock lock(cache.mutex);
    if (const auto found = cache.entries.find(hash); found != cache.entries.end())
        return found->second.result;
    while (cache.bytes > FractureCacheBudget - bytes && !cache.insertionOrder.empty()) {
        const std::uint64_t oldest = cache.insertionOrder.front();
        cache.insertionOrder.pop_front();
        if (const auto found = cache.entries.find(oldest); found != cache.entries.end()) {
            cache.bytes -= found->second.bytes;
            cache.entries.erase(found);
        }
    }
    cache.bytes += bytes;
    cache.insertionOrder.push_back(hash);
    return cache.entries.emplace(hash, CachedFracture{std::move(result), bytes}).first->second.result;
}

std::shared_ptr<const FractureResult> cachedFracture(const Mesh& mesh, const glm::vec3& scale,
                                                     const FractureSettings& settings) {
    return findCachedFracture(mesh, scale, settings, true);
}

/**
 * The pieces of a dented object: the fracture of the undeformed mesh (its
 * hash stays valid for saves) with the dents applied to every piece's own
 * copy of its geometry. Collision shapes keep the undented hulls.
 */
FractureResult deformedFracture(const FractureResult& fracture, const std::vector<Dent>& dents) {
    FractureResult copy = fracture;
    if (dents.empty())
        return copy;
    for (FracturePiece& piece : copy.pieces) {
        auto mesh = std::make_shared<Mesh>(*piece.mesh);
        static_cast<void>(deform(*mesh, glm::vec3{1.0F}, piece.centre, dents));
        mesh->markGeometryChanged();
        piece.mesh = std::move(mesh);
    }
    return copy;
}

std::shared_ptr<const Mesh> shrunkenCopy(const Mesh& mesh, const float factor) {
    auto hull = std::make_shared<Mesh>();
    hull->vertices = mesh.vertices;
    hull->indices = mesh.indices;
    for (Vertex& vertex : hull->vertices)
        vertex.position = Vec3{vertex.position.native() * factor};
    hull->recalculateLocalBounds();
    return hull;
}

float boundingRadius(const Mesh& mesh, const glm::vec3& scale) {
    float radius = 0.0F;
    for (const Vertex& vertex : mesh.vertices)
        radius = std::max(radius, glm::length(vertex.position.native() * scale));
    return radius;
}

float restHeight(const Mesh& mesh, const glm::vec3& scale) {
    const glm::vec3 size = (mesh.localBounds.max.native() - mesh.localBounds.min.native()) * glm::abs(scale);
    return std::max(std::min({size.x, size.y, size.z}) * 0.5F, 0.002F);
}

float chunkHealth(const MaterialDestructionModel& model, const float volume) {
    // Glass shards are weak whatever their size; everything else has a floor.
    const float floor = model.toughness < 500.0F ? 2.0F : 20.0F;
    return std::max(std::max(model.toughness, 1.0F) * volume, floor);
}

Structure* structureOf(StructureState& state, const ObjectId actor, std::size_t* chunk = nullptr) {
    const auto found = state.chunkOfActor.find(actor);
    if (found == state.chunkOfActor.end() || found->second.structure >= state.structures.size())
        return nullptr;
    if (chunk != nullptr)
        *chunk = found->second.chunk;
    return &state.structures[found->second.structure];
}

/**
 * Moving casters must leave the static shadow cache, and every moving
 * caster makes the renderer redraw shadow pages each frame. Small pieces
 * therefore cast no shadow while they fall (it is hard to see on a piece in
 * motion); at rest they cast again, into the static cache.
 */
void setShadowMode(Registry& registry, const Entity entity, const ShadowCacheMode mode, const bool castShadow) {
    if (!registry.has<MeshRendererComponent>(entity))
        return;
    const MeshRendererComponent& current = registry.get<MeshRendererComponent>(entity);
    if (current.shadowCacheMode == mode && current.castShadow == castShadow)
        return;
    registry.modify<MeshRendererComponent>(entity, [&](MeshRendererComponent& renderer) {
        renderer.shadowCacheMode = mode;
        renderer.castShadow = castShadow;
    });
}

/** Pieces at least this big (m^3) keep their shadow while they fall. */
constexpr float ShadowedFallingVolume = 1.0F;

/** Removes a chunk's triangles from its structure's merged mesh. */
void hideInMerged(Scene& scene, Structure& structure, const Chunk& chunk) {
    if (!structure.mergedMesh || chunk.vertexCount == 0)
        return;
    Mesh& mesh = *structure.mergedMesh;
    if (chunk.firstVertex + chunk.vertexCount > mesh.vertices.size())
        return;
    // Where its triangles were: the collapsed range no longer covers them,
    // and the shadow cache must forget them there.
    glm::vec3 low{std::numeric_limits<float>::max()};
    glm::vec3 high{std::numeric_limits<float>::lowest()};
    for (std::uint32_t v = chunk.firstVertex; v < chunk.firstVertex + chunk.vertexCount; ++v) {
        low = glm::min(low, mesh.vertices[v].position.native());
        high = glm::max(high, mesh.vertices[v].position.native());
    }
    const Vertex pad = mesh.vertices[chunk.firstVertex];
    std::fill_n(mesh.vertices.begin() + chunk.firstVertex, chunk.vertexCount, pad);
    mesh.markGeometryChanged();
    if (const Entity entity = scene.findEntity(structure.merged); entity != NullEntity)
        scene.requestMeshGeometryUpload(entity, chunk.firstVertex, chunk.vertexCount, AABB{Vec3{low}, Vec3{high}});
}

/** A chunk leaving its place is drawn on its own from now on. */
void giveOwnRenderer(Scene& scene, Structure& structure, Chunk& chunk) {
    if (chunk.rendered)
        return;
    chunk.rendered = true;
    hideInMerged(scene, structure, chunk);
    Actor actor = scene.findActor(chunk.actor);
    const Entity entity = scene.findEntity(chunk.actor);
    if (!actor.valid() || entity == NullEntity)
        return;
    actor.setMesh(chunk.mesh);
    SceneAccess::registry(scene).modify<MeshRendererComponent>(entity, [&](MeshRendererComponent& value) {
        value.material = structure.surface;
        value.materialOverride = structure.materialOverride;
        value.castShadow = structure.castShadow;
        value.shadowCacheMode = structure.shadowMode;
    });
}

DebrisTier tierOf(const Structure& structure, const Chunk& chunk) {
    if (chunk.volume >= structure.model.largeDebrisVolume)
        return DebrisTier::Large;
    if (chunk.volume >= structure.model.smallDebrisVolume)
        return DebrisTier::Medium;
    return DebrisTier::Small;
}

void setCollider(Registry& registry, const Entity entity, const ColliderComponent& collider) {
    if (registry.has<ColliderComponent>(entity))
        registry.modify<ColliderComponent>(entity, [&](ColliderComponent& value) { value = collider; });
    else
        registry.add<ColliderComponent>(entity, collider);
}

/** A chunk object at rest: static, exact collision (none for small debris), a fixed shadow. */
void makeResting(Scene& scene, Structure& structure, Chunk& chunk) {
    giveOwnRenderer(scene, structure, chunk);
    Registry& registry = SceneAccess::registry(scene);
    const Entity entity = scene.findEntity(chunk.actor);
    if (entity == NullEntity)
        return;
    if (registry.has<RigidbodyComponent>(entity))
        registry.remove<RigidbodyComponent>(entity);
    if (tierOf(structure, chunk) == DebrisTier::Small) {
        // Gravel: something to see, nothing to collide with (no PhysX actor at all).
        if (registry.has<ColliderComponent>(entity))
            registry.remove<ColliderComponent>(entity);
    } else {
        // Fractured chunks keep their convex parts (already cooked); authored ones their mesh.
        setCollider(registry, entity,
                    ColliderComponent{.shape = chunk.hull != chunk.mesh ? MeshCollider{chunk.hull, true}
                                                                        : MeshCollider{chunk.mesh},
                                      .friction = 0.8F});
    }
    setShadowMode(registry, entity, ShadowCacheMode::Static, structure.castShadow);
}

/**
 * A chunk object that falls, in its simulation tier: large and medium
 * debris become dynamic bodies (compound or single convex hull), small
 * debris loses its physics entirely and is moved by the particle simulation.
 * Returns the tier.
 */
DebrisTier makeFalling(Scene& scene, Structure& structure, Chunk& chunk) {
    giveOwnRenderer(scene, structure, chunk);
    Registry& registry = SceneAccess::registry(scene);
    Actor actor = scene.findActor(chunk.actor);
    const Entity entity = scene.findEntity(chunk.actor);
    chunk.tier = tierOf(structure, chunk);
    if (!actor.valid() || entity == NullEntity)
        return chunk.tier;
    // PhysX owns a dynamic body's world pose: it cannot keep a parent.
    if (actor.parent().valid())
        actor.clearParent(ParentMode::KeepWorld);
    setShadowMode(registry, entity, ShadowCacheMode::Dynamic,
                  structure.castShadow && chunk.volume >= ShadowedFallingVolume);
    if (chunk.tier == DebrisTier::Small) {
        if (registry.has<RigidbodyComponent>(entity))
            registry.remove<RigidbodyComponent>(entity);
        if (registry.has<ColliderComponent>(entity))
            registry.remove<ColliderComponent>(entity);
        return chunk.tier;
    }
    const std::shared_ptr<const Mesh>& shape =
        chunk.tier == DebrisTier::Medium && chunk.simpleHull ? chunk.simpleHull : chunk.hull;
    setCollider(registry, entity, ColliderComponent{.shape = MeshCollider{shape, true}, .friction = 0.8F});
    // Mass from volume x density; PhysX derives the inertia tensor from the collision geometry.
    const RigidbodyComponent body{.type = RigidbodyType::Dynamic,
                                  .mass = std::clamp(chunk.mass, 0.05F, 40000.0F),
                                  // Rubble, not balls: it stops quickly instead of
                                  // rolling (and redrawing shadows) for seconds.
                                  .linearDamping = 0.25F,
                                  .angularDamping = 0.9F};
    if (registry.has<RigidbodyComponent>(entity))
        registry.modify<RigidbodyComponent>(entity, [&](RigidbodyComponent& value) { value = body; });
    else
        registry.add<RigidbodyComponent>(entity, body);
    return chunk.tier;
}

void activateFalling(Scene& scene, StructureState& state, Falling& falling) {
    Structure& structure = state.structures[falling.structure];
    Chunk& chunk = structure.chunks[falling.chunk];
    const DebrisTier tier = makeFalling(scene, structure, chunk);
    falling.started = true;
    ++state.fallingStartsThisFrame;
    if (tier != DebrisTier::Small)
        return;

    falling.particle = true;
    falling.kicked = true;
    const Entity entity = scene.findEntity(chunk.actor);
    if (entity != NullEntity)
        rootPose(SceneAccess::registry(scene), entity, falling.body.position, falling.body.rotation);
    falling.body.velocity = falling.kick;
    falling.body.spin = falling.spin * (4.0F + glm::length(falling.kick));
    falling.body.radius = chunk.restHeight;
    falling.probeIn = 0.0F;
}

/** Puts a chunk in motion: its tier's simulation, launched with `kick` (m/s). */
void startFalling(Scene& scene, StructureState& state, const std::size_t s, const std::size_t c, const glm::vec3& kick,
                  const bool kicked = false) {
    Structure& structure = state.structures[s];
    Chunk& chunk = structure.chunks[c];
    chunk.state = ChunkState::Falling;
    const DebrisTier tier = tierOf(structure, chunk);
    chunk.tier = tier;
    std::uniform_real_distribution<float> unit{-1.0F, 1.0F};
    Falling falling{.structure = s,
                    .chunk = c,
                    .kick = kick,
                    .spin = glm::vec3{unit(state.random), unit(state.random), unit(state.random)},
                    .kicked = kicked,
                    .particle = tier == DebrisTier::Small};
    const bool withinStartBudget = state.updating ? state.fallingStartsThisFrame < MaxFallingStartsPerFrame
                                                  : state.fallingStartsOutsideUpdate < MaxFallingStartsPerFrame;
    if (withinStartBudget &&
        (tier != DebrisTier::Small || state.updating || state.fallingStartsOutsideUpdate < MaxParticleGroundProbesPerFrame)) {
        activateFalling(scene, state, falling);
        if (!state.updating)
            ++state.fallingStartsOutsideUpdate;
    }
    state.falling.push_back(falling);
}

/** Detaches a chunk now: from the structure (graph) and as a falling piece. */
void breakOff(Scene& scene, StructureState& state, const std::size_t s, const std::size_t c, const glm::vec3& kick) {
    GE_PROFILE_SCOPE("Destruction BreakOff");
    Structure& structure = state.structures[s];
    Chunk& chunk = structure.chunks[c];
    if (chunk.state != ChunkState::InPlace)
        return;
    structure.graph.remove(static_cast<std::uint32_t>(c));
    // Dust shaken out of the joint it leaves (a collapse crumbles in a haze).
    emitBreakDust(scene, Vec3{chunk.home}, std::cbrt(std::max(chunk.volume, 0.0F)), structure.surface.pbr.baseColor,
                  dustAmount(structure.model.debrisShape));
    // Debris starts with fresh health: it takes more to shatter it.
    chunk.health = chunk.maxHealth;
    startFalling(scene, state, s, c, kick);
    state.dirty = true;
}

/** Runs the structure's load solver and schedules what it no longer holds. */
int collapseStructure(StructureState& state, const std::size_t s) {
    GE_PROFILE_SCOPE("Destruction Collapse");
    Structure& structure = state.structures[s];
    const std::vector<std::uint32_t> falling = structure.graph.collapse();
    std::uniform_real_distribution<float> delay{0.0F, 0.12F};
    std::uniform_real_distribution<float> unit{-1.0F, 1.0F};
    for (const std::uint32_t c : falling) {
        // Out of the solver now; the body drops a moment later, so a
        // collapse crumbles instead of moving as one block.
        structure.graph.remove(c);
        structure.chunks[c].pendingBreak = true;
        state.pendingBreaks.push_back(
            {.structure = s,
             .chunk = c,
             .delay = delay(state.random),
             .kick = glm::vec3{unit(state.random), unit(state.random) * 0.3F, unit(state.random)} * 0.35F});
    }
    return static_cast<int>(falling.size());
}

/** Waiting to drop after a collapse (O(1): a flag, not a scan of pendingBreaks). */
bool scheduled(const StructureState& state, const std::size_t s, const std::size_t c) {
    return state.structures[s].chunks[c].pendingBreak;
}

void finishGraph(Structure& structure, std::vector<StructuralChunk> nodes, std::vector<StructuralBond> bonds,
                 const std::vector<float>& bottoms) {
    if (structure.settings.anchorToGround && !bottoms.empty()) {
        const float ground = *std::ranges::min_element(bottoms);
        for (std::size_t i = 0; i < nodes.size(); ++i)
            nodes[i].anchor = bottoms[i] <= ground + std::max(structure.settings.anchorTolerance, 0.0F);
    }
    structure.graph = StructuralGraph{std::move(nodes), std::move(bonds), structure.model.bondStrength};
}

/** Turns a fractured destructible into chunk objects. */
void activateFracture(Scene& scene, StructureState& state, const std::size_t s, const FractureResult& fracture) {
    GE_PROFILE_SCOPE("Destruction Activate");
    Structure& structure = state.structures[s];
    Registry& registry = SceneAccess::registry(scene);
    const Entity entity = scene.findEntity(structure.root);
    state.chunkOfActor.erase(structure.root);
    structure.phase = Phase::Active;
    structure.hash = fracture.hash;
    structure.fracture.hasImpact = fracture.hasImpact;
    structure.fracture.impact = fracture.impact;
    structure.indexSpace = static_cast<std::uint32_t>(fracture.pieces.size());
    ++state.fractures;
    state.lastFractureMilliseconds = fracture.milliseconds;
    state.fractureMilliseconds += fracture.milliseconds;
    const GameObject* object = scene.findByEntity(entity);
    const std::string name = object != nullptr ? SceneAccess::name(*object) : std::string{"Destructible"};
    const float density = std::max(structure.model.density, 1.0F);
    std::vector<StructuralChunk> nodes;
    std::vector<StructuralBond> bonds;
    std::vector<float> bottoms;
    // One object draws every chunk still in place (single material only:
    // the soup has no render sections).
    const bool merge = std::ranges::all_of(fracture.pieces, [](const FracturePiece& piece) {
        return piece.mesh->renderSections.size() <= 1;
    });
    if (merge) {
        auto soup = std::make_shared<Mesh>();
        soup->materials = fracture.pieces.front().mesh->materials;
        soup->images = fracture.pieces.front().mesh->images;
        std::size_t vertices = 0;
        for (const FracturePiece& piece : fracture.pieces)
            vertices += piece.mesh->indices.size();
        soup->vertices.reserve(vertices);
        for (const FracturePiece& piece : fracture.pieces)
            for (const std::uint32_t index : piece.mesh->indices) {
                Vertex vertex = piece.mesh->vertices[index];
                vertex.position = Vec3{vertex.position.native() + piece.centre};
                soup->vertices.push_back(vertex);
            }
        soup->indices.resize(soup->vertices.size());
        for (std::size_t i = 0; i < soup->indices.size(); ++i)
            soup->indices[i] = static_cast<std::uint32_t>(i);
        soup->recalculateLocalBounds();
        soup->markGeometryChanged();
        Actor mergedActor = scene.createMesh(name + " (intact)", soup);
        placeRoot(mergedActor, structure.position, structure.rotation);
        registry.modify<MeshRendererComponent>(scene.findEntity(mergedActor.id()), [&](MeshRendererComponent& value) {
            value.material = structure.surface;
            value.materialOverride = structure.materialOverride;
            value.castShadow = structure.castShadow;
            value.shadowCacheMode = structure.shadowMode;
        });
        structure.merged = mergedActor.id();
        structure.mergedMesh = std::move(soup);
    }
    std::uint32_t nextVertex = 0;
    for (const FracturePiece& piece : fracture.pieces) {
        Chunk chunk;
        chunk.index = piece.index;
        chunk.mesh = piece.mesh;
        chunk.hull = piece.hull ? std::shared_ptr<const Mesh>{piece.hull} : shrunkenCopy(*piece.mesh, 0.94F);
        chunk.simpleHull = piece.simpleHull ? std::shared_ptr<const Mesh>{piece.simpleHull} : chunk.hull;
        chunk.volume = piece.volume;
        chunk.mass = piece.volume * density;
        chunk.maxHealth = chunk.health = chunkHealth(structure.model, piece.volume);
        chunk.radius = boundingRadius(*piece.mesh, glm::vec3{1.0F});
        chunk.restHeight = restHeight(*piece.mesh, glm::vec3{1.0F});
        chunk.home = structure.position + structure.rotation * piece.centreOfMass;
        // Merged: the chunk object is only a collider until it leaves.
        Actor actor = merge ? scene.createActor(name + " #" + std::to_string(piece.index))
                            : scene.createMesh(name + " #" + std::to_string(piece.index), piece.mesh);
        placeRoot(actor, structure.position + structure.rotation * piece.centre, structure.rotation);
        const Entity chunkEntity = scene.findEntity(actor.id());
        chunk.rendered = !merge;
        chunk.firstVertex = nextVertex;
        chunk.vertexCount = static_cast<std::uint32_t>(piece.mesh->indices.size());
        nextVertex += chunk.vertexCount;
        if (!merge)
            registry.modify<MeshRendererComponent>(chunkEntity, [&](MeshRendererComponent& value) {
                value.material = structure.surface;
                value.materialOverride = structure.materialOverride;
                value.castShadow = structure.castShadow;
                value.shadowCacheMode = structure.shadowMode;
            });
        // Convex parts, cooked once: the same shapes collide in place, falling and at rest.
        registry.add<ColliderComponent>(
            chunkEntity, ColliderComponent{.shape = MeshCollider{chunk.hull, true}, .friction = 0.8F});
        chunk.actor = actor.id();
        state.chunkOfActor[chunk.actor] = {s, structure.chunks.size()};
        nodes.push_back({.mass = chunk.mass, .centre = chunk.home});
        float bottom = std::numeric_limits<float>::max();
        for (int corner = 0; corner < 8; ++corner) {
            const glm::vec3 p{(corner & 1) ? piece.boundsMax.x : piece.boundsMin.x,
                              (corner & 2) ? piece.boundsMax.y : piece.boundsMin.y,
                              (corner & 4) ? piece.boundsMax.z : piece.boundsMin.z};
            bottom = std::min(bottom, (structure.position + structure.rotation * p).y);
        }
        bottoms.push_back(bottom);
        structure.chunks.push_back(std::move(chunk));
    }
    for (const FractureBond& bond : fracture.bonds)
        bonds.push_back({.a = bond.a, .b = bond.b, .area = bond.area});
    finishGraph(structure, std::move(nodes), std::move(bonds), bottoms);
    // The chunks replace the whole object.
    if (entity != NullEntity) {
        if (registry.has<MeshRendererComponent>(entity))
            registry.remove<MeshRendererComponent>(entity);
        if (registry.has<ColliderComponent>(entity))
            registry.remove<ColliderComponent>(entity);
    }
    structure.source.reset();
    structure.result.reset();
    structure.deformed.reset();
    state.dirty = true;
}

/**
 * Starts the fracture of an intact destructible around `impact` (world).
 * Asynchronous: the pieces are computed on a worker and swapped in by
 * update() a frame or two later; the object stays whole until then.
 */
void startFracture(StructureState& state, const std::size_t s, const glm::vec3& impact, const bool asynchronous) {
    Structure& structure = state.structures[s];
    if (structure.phase != Phase::Intact || !structure.source)
        return;
    structure.fracture.hasImpact = true;
    structure.fracture.impact = glm::inverse(structure.rotation) * (impact - structure.position);
    structure.result = std::make_shared<FractureResult>();
    structure.phase = Phase::Fracturing;
    const std::vector<Dent> dents = structure.dents;
    if (const auto cached = findCachedFracture(*structure.source, structure.scale, structure.fracture, false);
        cached && dents.empty()) {
        *structure.result = *cached;
        return;
    }
    if (!asynchronous) {
        *structure.result = deformedFracture(*cachedFracture(*structure.source, structure.scale, structure.fracture), dents);
        return;
    }
    structure.job = TaskScheduler::global().schedule(
        [source = structure.source, scale = structure.scale, settings = structure.fracture, out = structure.result,
         dents] { *out = deformedFracture(*cachedFracture(*source, scale, settings), dents); },
        TaskPriority::High);
}

/** Makes the intact object draw its own tessellated copy, ready to dent. */
Mesh* deformableMesh(Scene& scene, Structure& structure) {
    if (structure.deformed)
        return structure.deformed.get();
    if (!structure.source)
        return nullptr;
    auto copy = std::make_shared<Mesh>(*structure.source);
    // Vertices every few centimetres: a flat plate has only its corners otherwise.
    static_cast<void>(tessellate(*copy, structure.scale, 0.05F, 40000));
    // Moving vertices invalidates baked meshlet bounds and LODs: draw it as plain geometry.
    copy->meshlets.clear();
    copy->meshletVertices.clear();
    copy->meshletTriangles.clear();
    copy->meshletClusters.clear();
    copy->lodIndices.clear();
    copy->sourcePath.clear();
    copy->markGeometryChanged();
    structure.deformed = std::move(copy);
    if (Actor actor = scene.findActor(structure.root); actor.valid())
        actor.setMesh(structure.deformed);
    return structure.deformed.get();
}

/** Applies dents to an intact object's drawn mesh (one partial upload). */
void applyDents(Scene& scene, Structure& structure, const std::span<const Dent> dents) {
    Mesh* mesh = deformableMesh(scene, structure);
    if (mesh == nullptr)
        return;
    const DeformedRange range = deform(*mesh, structure.scale, glm::vec3{0.0F}, dents);
    if (range.vertexCount == 0)
        return;
    if (const Entity entity = scene.findEntity(structure.root); entity != NullEntity)
        scene.requestMeshGeometryUpload(entity, range.firstVertex, range.vertexCount);
}

/** Default footprint of a dent for each damage type (metres). */
float dentRadius(const Hit& hit) {
    if (hit.radius > 0.0F)
        return hit.radius;
    switch (hit.type) {
    case DamageType::Projectile:
        return 0.06F + hit.penetration * 0.5F;
    case DamageType::Melee:
        return 0.15F;
    case DamageType::Continuous:
        return 0.25F;
    case DamageType::Explosion:
        break;
    }
    return 0.5F;
}

/**
 * Plastic response of an intact object: a dent (wide ones bend it), and a
 * tear (fracture) once the accumulated strain or damage is too much.
 * Returns true when it starts to tear.
 */
bool deformIntact(Scene& scene, StructureState& state, const std::size_t s, const Hit& hit, const glm::vec3& point) {
    const auto started = std::chrono::steady_clock::now();
    Structure& structure = state.structures[s];
    const MaterialDestructionModel& model = structure.model;
    const glm::quat inverse = glm::inverse(structure.rotation);
    glm::vec3 direction = hit.direction;
    direction = glm::dot(direction, direction) > 1.0e-8F ? glm::normalize(direction) : glm::vec3{0.0F, -1.0F, 0.0F};
    float radius = dentRadius(hit);
    const glm::vec3 size = structure.boundsMax - structure.boundsMin;
    radius = std::min(radius, std::max({size.x, size.y, size.z}) * 0.75F);
    const float area = 3.14159265F * radius * radius;
    const float depth = std::min(model.maxDentDepth, model.plasticity * hit.damage / std::max(area, 1.0e-3F));
    if (depth > 1.0e-4F) {
        const Dent dent{.point = inverse * (point - structure.position),
                        .direction = glm::normalize(inverse * direction),
                        .radius = radius,
                        .depth = depth};
        structure.dents.push_back(dent);
        applyDents(scene, structure, std::span{&dent, 1});
        structure.strain += depth / std::max(structure.thickness, 0.005F);
        ++state.dents;
        state.dirty = true;
    }
    structure.intactHealth -= hit.damage;
    state.deformMilliseconds +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    return structure.strain >= model.tearStrain || structure.intactHealth <= 0.0F;
}

/** Splits one destructible into chunk objects (Children) or prepares its lazy fracture (Voronoi). */
std::optional<Structure> buildStructure(Scene& scene, const Entity entity) {
    Registry& registry = SceneAccess::registry(scene);
    GameObject* object = scene.findByEntity(entity);
    if (object == nullptr || !registry.has<UUIDComponent>(entity))
        return std::nullopt;
    Actor root = scene.findActor(SceneAccess::objectId(*object));
    Structure structure;
    structure.root = SceneAccess::objectId(*object);
    structure.uuid = registry.get<UUIDComponent>(entity).value;
    structure.settings = registry.get<DestructibleComponent>(entity);
    structure.model = materialModel(structure.settings);
    const float density = std::max(structure.model.density, 1.0F);

    std::vector<StructuralChunk> nodes;
    std::vector<StructuralBond> bonds;
    std::vector<float> bottoms;

    if (structure.settings.mode == FractureMode::Voronoi) {
        if (!registry.has<MeshRendererComponent>(entity))
            return std::nullopt;
        const MeshRendererComponent& renderer = registry.get<MeshRendererComponent>(entity);
        const auto source = renderer.mesh.source();
        if (!source || source->empty()) {
            Diagnostics::instance().report(DiagnosticSeverity::Warning,
                                           "Destructible '" + SceneAccess::name(*object) + "' has no mesh data to fracture",
                                           {.subsystem = "Destruction"});
            return std::nullopt;
        }
        // Stays one object until the first hit decides where it shatters.
        structure.phase = Phase::Intact;
        structure.surface = renderer.material;
        structure.materialOverride = renderer.materialOverride;
        structure.castShadow = renderer.castShadow;
        structure.shadowMode = renderer.shadowCacheMode;
        structure.source = source;
        const glm::mat4 world = TransformSystem::worldMatrix(registry, entity).native();
        structure.position = glm::vec3{world[3]};
        structure.rotation = cachedRotation(registry, entity);
        structure.scale = {glm::length(glm::vec3{world[0]}), glm::length(glm::vec3{world[1]}),
                           glm::length(glm::vec3{world[2]})};
        structure.fracture.pieces = structure.settings.pieces;
        structure.fracture.seed = structure.settings.seed;
        applyMaterial(structure.fracture, structure.model);
        structure.fracture.interior.occlusionStrength = 0.0F;
        const glm::vec3 grain{structure.settings.grainAxis[0], structure.settings.grainAxis[1],
                              structure.settings.grainAxis[2]};
        if (glm::dot(grain, grain) > 1.0e-8F) {
            // Local direction -> fracture space (scaled local space).
            structure.fracture.grainAxis = glm::normalize(grain * structure.scale);
            structure.grain = glm::normalize(structure.rotation * structure.fracture.grainAxis);
        }
        structure.indexSpace = 0;
        const glm::vec3 low = source->localBounds.min.native();
        const glm::vec3 high = source->localBounds.max.native();
        structure.boundsMin = glm::vec3{std::numeric_limits<float>::max()};
        structure.boundsMax = glm::vec3{std::numeric_limits<float>::lowest()};
        for (int corner = 0; corner < 8; ++corner) {
            const glm::vec3 p{world * glm::vec4{(corner & 1) ? high.x : low.x, (corner & 2) ? high.y : low.y,
                                                (corner & 4) ? high.z : low.z, 1.0F}};
            structure.boundsMin = glm::min(structure.boundsMin, p);
            structure.boundsMax = glm::max(structure.boundsMax, p);
        }
        const glm::vec3 size = (high - low) * structure.scale;
        structure.thickness = std::max(std::min({size.x, size.y, size.z}), 1.0e-3F);
        if (glm::dot(structure.grain, structure.grain) < 1.0e-8F && structure.model.grainPropagation > 0.0F) {
            // Default grain: the longest axis (as the planar fracture uses).
            int axis = 0;
            for (int k = 1; k < 3; ++k)
                if (size[k] > size[axis])
                    axis = k;
            glm::vec3 local{0.0F};
            local[axis] = 1.0F;
            structure.grain = glm::normalize(structure.rotation * local);
        }
        const MassProperties mass = massProperties(*source);
        float volume = mass.volume * std::abs(structure.scale.x * structure.scale.y * structure.scale.z);
        if (volume < 1.0e-6F)
            volume = 0.6F * size.x * size.y * size.z;
        structure.intactHealth = std::max(structure.model.toughness * volume, 20.0F);
        return structure;
    }

    // Authored chunks: every child with a mesh, in UUID order (stable).
    std::vector<std::pair<UUID, Actor>> children;
    for (const Actor& child : root.children()) {
        const Entity childEntity = scene.findEntity(child.id());
        if (childEntity == NullEntity || !registry.has<MeshRendererComponent>(childEntity) ||
            !registry.has<UUIDComponent>(childEntity))
            continue;
        const auto mesh = registry.get<MeshRendererComponent>(childEntity).mesh.source();
        if (!mesh || mesh->empty())
            continue;
        children.emplace_back(registry.get<UUIDComponent>(childEntity).value, child);
    }
    if (children.empty())
        return std::nullopt;
    std::ranges::sort(children, {}, &std::pair<UUID, Actor>::first);
    scene.updateTransforms(); // once; world matrices below come from the cache
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    std::vector<ChunkBox> boxes;
    for (std::uint32_t i = 0; i < children.size(); ++i) {
        const Actor& child = children[i].second;
        const Entity childEntity = scene.findEntity(child.id());
        const MeshRendererComponent& renderer = registry.get<MeshRendererComponent>(childEntity);
        const auto mesh = renderer.mesh.source();
        if (i == 0) {
            structure.surface = renderer.material;
            structure.materialOverride = renderer.materialOverride;
            structure.castShadow = renderer.castShadow;
        }
        hash = (hash ^ children[i].first) * 0x100000001b3ULL;
        const glm::mat4 world = TransformSystem::worldMatrix(registry, childEntity).native();
        const glm::vec3 scale{glm::length(glm::vec3{world[0]}), glm::length(glm::vec3{world[1]}),
                              glm::length(glm::vec3{world[2]})};
        ChunkBox box{glm::vec3{std::numeric_limits<float>::max()}, glm::vec3{std::numeric_limits<float>::lowest()}};
        const glm::vec3 low = mesh->localBounds.min.native();
        const glm::vec3 high = mesh->localBounds.max.native();
        for (int corner = 0; corner < 8; ++corner) {
            const glm::vec3 p{(corner & 1) ? high.x : low.x, (corner & 2) ? high.y : low.y,
                              (corner & 4) ? high.z : low.z};
            const glm::vec3 w{world * glm::vec4{p, 1.0F}};
            box.min = glm::min(box.min, w);
            box.max = glm::max(box.max, w);
        }
        boxes.push_back(box);
        const MassProperties mass = massProperties(*mesh);
        float volume = mass.volume * std::abs(scale.x * scale.y * scale.z);
        const glm::vec3 size = box.max - box.min;
        if (volume < 1.0e-6F) // open mesh: estimate from its box
            volume = 0.6F * size.x * size.y * size.z;
        Chunk chunk;
        chunk.index = i;
        chunk.mesh = mesh;
        chunk.hull = mesh;
        chunk.simpleHull = mesh;
        chunk.scale = scale;
        chunk.volume = volume;
        chunk.mass = volume * density;
        chunk.maxHealth = chunk.health = chunkHealth(structure.model, volume);
        chunk.radius = boundingRadius(*mesh, scale);
        chunk.restHeight = restHeight(*mesh, scale);
        chunk.home = (box.min + box.max) * 0.5F;
        chunk.actor = child.id();
        if (!registry.has<ColliderComponent>(childEntity))
            registry.add<ColliderComponent>(childEntity,
                                            ColliderComponent{.shape = MeshCollider{mesh}, .friction = 0.8F});
        nodes.push_back({.mass = chunk.mass, .centre = chunk.home});
        bottoms.push_back(box.min.y);
        structure.chunks.push_back(std::move(chunk));
    }
    for (const FractureBond& bond : bondsFromBoxes(boxes))
        bonds.push_back({.a = bond.a, .b = bond.b, .area = bond.area});
    structure.hash = hash;
    structure.indexSpace = static_cast<std::uint32_t>(children.size());
    finishGraph(structure, std::move(nodes), std::move(bonds), bottoms);
    return structure;
}

/** Puts a removed chunk where a save says it rests (or falls). */
void placeDebris(Scene& scene, StructureState& state, const std::size_t s, const std::size_t c,
                 const DebrisRecord& record) {
    Structure& structure = state.structures[s];
    Chunk& chunk = structure.chunks[c];
    Actor actor = scene.findActor(chunk.actor);
    if (!actor.valid())
        return;
    if (actor.parent().valid())
        actor.clearParent(ParentMode::KeepWorld);
    placeRoot(actor, record.position, record.rotation);
    if (record.resting) {
        chunk.state = ChunkState::Resting;
        makeResting(scene, structure, chunk);
    } else {
        startFalling(scene, state, s, c, glm::vec3{0.0F}, true);
    }
}

void applyRecord(Scene& scene, StructureState& state, const std::size_t s, const WorldState& world) {
    Structure& structure = state.structures[s];
    const auto record = std::ranges::find(world.structures, structure.uuid, &StructureRecord::uuid);
    if (record == world.structures.end() || record->removed.empty())
        return;
    if (record->fractureHash != structure.hash) {
        Diagnostics::instance().report(DiagnosticSeverity::Warning,
                                       "Saved destruction of object " + std::to_string(structure.uuid) +
                                           " no longer matches its fracture; it starts intact",
                                       {.subsystem = "Destruction"});
        return;
    }
    std::unordered_map<std::uint32_t, std::size_t> byIndex;
    for (std::size_t c = 0; c < structure.chunks.size(); ++c)
        byIndex.emplace(structure.chunks[c].index, c);
    for (const std::uint32_t index : record->removed) {
        const auto found = byIndex.find(index);
        if (found == byIndex.end())
            continue;
        Chunk& chunk = structure.chunks[found->second];
        structure.graph.remove(static_cast<std::uint32_t>(found->second));
        chunk.state = ChunkState::Gone;
    }
    for (const DebrisRecord& debris : world.debris) {
        if (debris.structure != structure.uuid)
            continue;
        const auto found = byIndex.find(debris.chunk);
        if (found == byIndex.end() || state.structures[s].chunks[found->second].state != ChunkState::Gone)
            continue;
        placeDebris(scene, state, s, found->second, debris);
    }
    // Removed chunks with no resting place were destroyed.
    for (Chunk& chunk : state.structures[s].chunks) {
        if (chunk.state != ChunkState::Gone)
            continue;
        if (!chunk.rendered)
            hideInMerged(scene, state.structures[s], chunk);
        state.chunkOfActor.erase(chunk.actor);
        if (Actor actor = scene.findActor(chunk.actor); actor.valid())
            actor.destroy();
        releaseGeometry(chunk);
        chunk.actor = NullObjectId;
    }
}

void scan(Scene& scene, StructureState& state) {
    state.scanned = true;
    if (!state.fileLoaded && !state.file.empty()) {
        state.fileLoaded = true;
        std::ifstream input{state.file, std::ios::binary};
        if (input) {
            const std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>{input},
                                                  std::istreambuf_iterator<char>{}};
            if (auto decoded = decodeWorldState(bytes))
                state.pending = std::move(*decoded);
            else
                Diagnostics::instance().report(DiagnosticSeverity::Warning,
                                               "World state " + state.file.string() + " is damaged; ignored",
                                               {.subsystem = "Destruction"});
        }
    }
    Registry& registry = SceneAccess::registry(scene);
    scene.updateTransforms(); // once; structures read world poses from the cache
    std::vector<Entity> entities;
    registry.view<DestructibleComponent>(
        [&](const Entity entity, const DestructibleComponent&) { entities.push_back(entity); });
    for (const Entity entity : entities) {
        // Not on bodies that already move.
        if (registry.has<RigidbodyComponent>(entity) &&
            registry.get<RigidbodyComponent>(entity).type != RigidbodyType::Static)
            continue;
        auto structure = buildStructure(scene, entity);
        if (!structure)
            continue;
        const std::size_t s = state.structures.size();
        state.structures.push_back(std::move(*structure));
        if (state.structures[s].phase == Phase::Intact)
            state.chunkOfActor[state.structures[s].root] = {s, WholeObject};
        for (std::size_t c = 0; c < state.structures[s].chunks.size(); ++c)
            state.chunkOfActor[state.structures[s].chunks[c].actor] = {s, c};
        if (state.pending && state.structures[s].settings.persistent) {
            const auto record = std::ranges::find(state.pending->structures, state.structures[s].uuid,
                                                  &StructureRecord::uuid);
            Structure& intact = state.structures[s];
            if (record != state.pending->structures.end() && intact.phase == Phase::Intact) {
                // Saved deformation: the same dents again.
                if (!record->dents.empty()) {
                    intact.dents = record->dents;
                    applyDents(scene, intact, intact.dents);
                    for (const Dent& dent : intact.dents)
                        intact.strain += dent.depth / std::max(intact.thickness, 0.005F);
                }
                // Saved damage: shatter it the way it shattered then (same impact, same pieces).
                if (record->hasImpact) {
                    intact.fracture.hasImpact = true;
                    intact.fracture.impact = record->impact;
                    const FractureResult result = deformedFracture(
                        *cachedFracture(*intact.source, intact.scale, intact.fracture), intact.dents);
                    activateFracture(scene, state, s, result);
                }
            }
            if (state.structures[s].phase == Phase::Active)
                applyRecord(scene, state, s, *state.pending);
        }
        // A loaded state is already consistent; this only catches what a
        // changed solver would no longer hold.
        static_cast<void>(collapseStructure(state, s));
    }
    state.pending.reset();
}

/** Takes a chunk out of the world (crumbled, shot to gravel, fell out of the world). */
void destroyChunk(Scene& scene, StructureState& state, Chunk& chunk) {
    chunk.state = ChunkState::Gone;
    state.chunkOfActor.erase(chunk.actor);
    if (Actor actor = scene.findActor(chunk.actor); actor.valid())
        actor.destroy();
    releaseGeometry(chunk);
    chunk.actor = NullObjectId;
    state.dirty = true;
}

void settle(Scene& scene, StructureState& state, const Falling& falling) {
    GE_PROFILE_SCOPE("Destruction Settle");
    Structure& structure = state.structures[falling.structure];
    Chunk& chunk = structure.chunks[falling.chunk];
    const float size = std::cbrt(std::max(chunk.volume, 0.0F));
    Actor actor = scene.findActor(chunk.actor);
    const Entity entity = scene.findEntity(chunk.actor);
    const bool lost = entity != NullEntity && SceneAccess::registry(scene).get<Transform>(entity).position.y() < -500.0F;
    if (!actor.valid() || size < structure.settings.minDebrisSize || lost) {
        destroyChunk(scene, state, chunk); // crumbled to gravel, or fell out of the world
    } else {
        chunk.state = ChunkState::Resting;
        makeResting(scene, structure, chunk);
        state.dirty = true;
    }
}

void updateFalling(Scene& scene, StructureState& state, const float deltaTime) {
    GE_PROFILE_SCOPE("Destruction Falling");
    Registry& registry = SceneAccess::registry(scene);
    for (Falling& falling : state.falling) {
        if (falling.started)
            continue;
        const Structure& structure = state.structures[falling.structure];
        const Chunk& chunk = structure.chunks[falling.chunk];
        if (chunk.state != ChunkState::Falling)
            continue;
        const DebrisTier tier = tierOf(structure, chunk);
        if (state.fallingStartsThisFrame >= MaxFallingStartsPerFrame ||
            (tier == DebrisTier::Small && state.groundProbesThisFrame >= MaxParticleGroundProbesPerFrame))
            continue;
        activateFalling(scene, state, falling);
    }
    for (Falling& falling : state.falling) {
        if (!falling.started || !falling.particle || falling.frames != 0 ||
            state.groundProbesThisFrame >= MaxParticleGroundProbesPerFrame)
            continue;
        const Chunk& chunk = state.structures[falling.structure].chunks[falling.chunk];
        if (chunk.state != ChunkState::Falling)
            continue;
        falling.body.hasGround = Detail::probeGround(scene, falling.body.position, chunk.actor,
                                                     falling.body.groundHeight, falling.body.groundNormal);
        falling.probeIn = 0.3F;
        ++state.groundProbesThisFrame;
    }
    // Too many at once: the oldest freeze where they are.
    int bodies = 0;
    int particles = 0;
    for (const Falling& falling : state.falling) {
        if (!falling.started)
            continue;
        (falling.particle ? particles : bodies) += 1;
    }
    for (std::size_t i = 0; i < state.falling.size() && (bodies > state.maxBodies || particles > state.maxParticles);
         ++i) {
        Falling& oldest = state.falling[i];
        if (!oldest.started)
            continue;
        int& count = oldest.particle ? particles : bodies;
        const int limit = oldest.particle ? state.maxParticles : state.maxBodies;
        if (count <= limit || state.structures[oldest.structure].chunks[oldest.chunk].state != ChunkState::Falling)
            continue;
        settle(scene, state, oldest);
        --count;
    }
    std::vector<Falling> still;
    still.reserve(state.falling.size());
    for (Falling& falling : state.falling) {
        const Chunk& chunk = state.structures[falling.structure].chunks[falling.chunk];
        if (chunk.state != ChunkState::Falling)
            continue;
        if (!falling.started) {
            still.push_back(falling);
            continue;
        }
        const Entity entity = scene.findEntity(chunk.actor);
        if (entity == NullEntity) {
            settle(scene, state, falling);
            continue;
        }
        falling.age += deltaTime;
        ++falling.frames;
        if (falling.particle) {
            // Small tier: no PhysX body. Probe the ground now and then while it moves.
            falling.probeIn -= deltaTime;
            if (falling.probeIn <= 0.0F && state.groundProbesThisFrame < MaxParticleGroundProbesPerFrame) {
                falling.probeIn = 0.3F;
                falling.body.hasGround = Detail::probeGround(scene, falling.body.position, chunk.actor,
                                                             falling.body.groundHeight, falling.body.groundNormal);
                ++state.groundProbesThisFrame;
            }
            const bool rest = Detail::integrateParticle(falling.body, deltaTime, 0.2F, 0.6F, 0.1F);
            if (Actor actor = scene.findActor(chunk.actor); actor.valid())
                placeRoot(actor, falling.body.position, falling.body.rotation);
            if (rest || falling.age > 8.0F) {
                settle(scene, state, falling);
                continue;
            }
            still.push_back(falling);
            continue;
        }
        // Commands sent before PhysX created the body are lost: launch it
        // once the step after the detach has made it.
        if (!falling.kicked && falling.frames >= 3) {
            falling.kicked = true;
            if (Actor actor = scene.findActor(chunk.actor); actor.valid()) {
                actor.setVelocity(Vec3{actor.velocity().native() + falling.kick});
                // A little tumble: pieces that drop perfectly flat look placed
                // (degrees per second, like the rest of the engine).
                const glm::vec3 spin = falling.spin * (35.0F + 8.0F * glm::length(falling.kick));
                if (!registry.has<PhysicsCommandBuffer>(entity))
                    registry.add<PhysicsCommandBuffer>(entity);
                registry.modify<PhysicsCommandBuffer>(
                    entity, [&](PhysicsCommandBuffer& commands) { commands.angularVelocity = Vec3{spin}; });
            }
        }
        float speed = 1.0e9F;
        float spin = 1.0e9F;
        if (registry.has<RigidbodyState>(entity)) {
            const RigidbodyState& body = registry.get<RigidbodyState>(entity);
            speed = glm::length(body.linearVelocity.native());
            spin = glm::length(body.angularVelocity.native());
        }
        // Pieces lying on other pieces never quite stop (contact jitter):
        // slow enough for long enough counts as at rest.
        // RigidbodyState::angularVelocity is in degrees per second.
        if (falling.kicked && speed < 0.25F && spin < 10.0F)
            falling.still += deltaTime;
        else
            falling.still = 0.0F;
        const bool lost = registry.has<Transform>(entity) && registry.get<Transform>(entity).position.y() < -500.0F;
        if (falling.still > 0.4F || falling.age > 8.0F || lost) {
            settle(scene, state, falling);
            continue;
        }
        still.push_back(falling);
    }
    state.falling = std::move(still);
}

void autosave(Scene& scene, StructureState& state, const float deltaTime) {
    GE_PROFILE_SCOPE("Destruction Autosave");
    if (state.file.empty())
        return;
    state.sinceSave += deltaTime;
    if (!state.dirty || state.sinceSave < state.autosaveSeconds)
        return;
    static_cast<void>(saveWorldState(scene));
}

/** The in-place chunk of an active structure nearest to a world point (what a queued hit lands on). */
std::size_t chunkAt(const Structure& structure, const glm::vec3& point) {
    std::size_t best = structure.chunks.size();
    float bestScore = std::numeric_limits<float>::max();
    for (std::size_t c = 0; c < structure.chunks.size(); ++c) {
        const Chunk& chunk = structure.chunks[c];
        if (chunk.state != ChunkState::InPlace)
            continue;
        const float score = glm::distance(chunk.home, point) / std::max(chunk.radius, 0.01F);
        if (score < bestScore) {
            bestScore = score;
            best = c;
        }
    }
    return best;
}

/** Velocity a chunk of `mass` gets from `impulse` (N s). */
glm::vec3 launchVelocity(const Chunk& chunk, const glm::vec3& impulse) {
    return impulse / std::clamp(chunk.mass, 0.05F, 40000.0F);
}

/**
 * Takes `damage` from an in-place chunk and spreads a share of it through
 * its intact bonds (split by contact area, along the grain for planar
 * materials). Breaks off what runs out of health; no collapse here.
 * Returns the chunks broken.
 */
int weaken(Scene& scene, StructureState& state, const std::size_t s, const std::size_t c, const float damage,
           const glm::vec3& impulse, const int depth) {
    Structure& structure = state.structures[s];
    Chunk& chunk = structure.chunks[c];
    if (chunk.state != ChunkState::InPlace || damage <= 0.0F || scheduled(state, s, c))
        return 0;
    const MaterialDestructionModel& model = structure.model;
    // Neighbours through intact bonds, gathered first: breaking off removes the chunk's bonds.
    struct Neighbour final {
        std::size_t chunk;
        float weight;
    };
    std::vector<Neighbour> neighbours;
    float total = 0.0F;
    const bool spreads = depth < model.propagationDepth && model.propagation > 0.0F;
    for (const std::uint32_t k : spreads ? structure.graph.bondsOf(static_cast<std::uint32_t>(c))
                                         : std::span<const std::uint32_t>{}) {
        const StructuralBond& bond = structure.graph.bond(k);
        const std::size_t other = bond.a == c ? bond.b : bond.a;
        if (other >= structure.chunks.size() || structure.chunks[other].state != ChunkState::InPlace ||
            !structure.graph.bondIntact(k))
            continue;
        float weight = bond.area;
        if (model.grainPropagation > 0.0F && glm::dot(structure.grain, structure.grain) > 0.5F) {
            const glm::vec3 offset = structure.chunks[other].home - chunk.home;
            const float along =
                glm::dot(offset, offset) > 1.0e-10F ? std::abs(glm::dot(glm::normalize(offset), structure.grain)) : 0.0F;
            weight *= (1.0F - model.grainPropagation) + model.grainPropagation * along;
        }
        neighbours.push_back({other, weight});
        total += weight;
    }
    chunk.health -= damage;
    int broken = 0;
    if (chunk.health <= 0.0F) {
        breakOff(scene, state, s, c, launchVelocity(chunk, impulse));
        broken = 1;
    }
    if (total <= 0.0F)
        return broken;
    const float spread = damage * model.propagation;
    for (const Neighbour& neighbour : neighbours)
        broken += weaken(scene, state, s, neighbour.chunk, spread * neighbour.weight / total, impulse * 0.3F, depth + 1);
    return broken;
}

/** Distance from a point to the segment [a, b], and the parameter along it. */
float segmentDistance(const glm::vec3& p, const glm::vec3& a, const glm::vec3& b, float& t) {
    const glm::vec3 ab = b - a;
    const float length = glm::dot(ab, ab);
    t = length > 1.0e-12F ? std::clamp(glm::dot(p - a, ab) / length, 0.0F, 1.0F) : 0.0F;
    return glm::distance(p, a + ab * t);
}

/** A point event (projectile, melee, continuous) on an active structure, starting at chunk `c`. */
int hitStructure(Scene& scene, StructureState& state, const std::size_t s, const std::size_t c, const Hit& hit) {
    int broken = weaken(scene, state, s, c, hit.damage, hit.impulse, 0);
    // Through the material along the shot, and over the area of effect.
    if (hit.penetration > 0.0F || hit.radius > 0.0F) {
        glm::vec3 direction = hit.direction;
        direction = glm::dot(direction, direction) > 1.0e-8F ? glm::normalize(direction) : glm::vec3{0.0F};
        const glm::vec3 end = hit.point + direction * hit.penetration;
        for (std::size_t other = 0; other < state.structures[s].chunks.size(); ++other) {
            const Chunk& chunk = state.structures[s].chunks[other];
            if (other == c || chunk.state != ChunkState::InPlace)
                continue;
            float factor = 0.0F;
            if (hit.penetration > 0.0F) {
                float t = 0.0F;
                if (segmentDistance(chunk.home, hit.point, end, t) <= chunk.radius)
                    factor = std::max(factor, 0.7F * (1.0F - t));
            }
            if (hit.radius > 0.0F) {
                const float distance = std::max(glm::distance(chunk.home, hit.point) - chunk.radius, 0.0F);
                if (distance < hit.radius) {
                    const float falloff = 1.0F - distance / hit.radius;
                    factor = std::max(factor, falloff * falloff);
                }
            }
            if (factor > 0.0F)
                broken += weaken(scene, state, s, other, hit.damage * factor, hit.impulse * factor, 1);
        }
    }
    return broken;
}

/** Starts splitting a destroyed piece of debris into smaller pieces (hierarchical fracture). */
bool startSubFracture(Scene& scene, StructureState& state, const std::size_t s, const std::size_t c,
                      const glm::vec3& point, const glm::vec3& impulse) {
    Structure& structure = state.structures[s];
    Chunk& chunk = structure.chunks[c];
    if (chunk.splitting || chunk.level >= structure.settings.hierarchyLevels ||
        chunk.volume < structure.model.minSubFractureVolume || structure.model.subPieces < 2 || !chunk.mesh)
        return false;
    const Entity entity = scene.findEntity(chunk.actor);
    if (entity == NullEntity)
        return false;
    glm::vec3 position{};
    glm::quat rotation{};
    rootPose(SceneAccess::registry(scene), entity, position, rotation);
    FractureSettings settings = structure.fracture;
    settings.pieces = structure.model.subPieces;
    settings.cellsPerPiece = 1;
    settings.seed = structure.fracture.seed * 0x9e3779b1U + chunk.index * 131U + chunk.level * 7U + 1U;
    settings.hasImpact = true;
    // Hit point in the piece's own (scaled) space; pieces are fractured with their scale baked in.
    settings.impact = (glm::inverse(rotation) * (point - position));
    settings.impactRadius = std::max(chunk.radius * 0.5F, 0.05F);
    settings.grainAxis = glm::vec3{0.0F};
    settings.impactDirection = glm::vec3{0.0F};
    chunk.splitting = true;
    SubFracture sub{.structure = s, .chunk = c, .result = std::make_shared<FractureResult>(), .point = point,
                    .impulse = impulse};
    if (!state.asynchronous) {
        *sub.result = *cachedFracture(*chunk.mesh, chunk.scale, settings);
    } else {
        sub.job = TaskScheduler::global().schedule(
            [mesh = chunk.mesh, scale = chunk.scale, settings, out = sub.result] {
                *out = *cachedFracture(*mesh, scale, settings);
            },
            TaskPriority::Normal);
    }
    state.subFractures.push_back(std::move(sub));
    return true;
}

/** Swaps a destroyed piece for its sub-pieces, flying apart from where it was hit. */
int finishSubFracture(Scene& scene, StructureState& state, const SubFracture& sub) {
    Structure& structure = state.structures[sub.structure];
    if (sub.chunk >= structure.chunks.size())
        return 0;
    Chunk& parent = structure.chunks[sub.chunk];
    parent.splitting = false;
    const Entity entity = scene.findEntity(parent.actor);
    if (parent.state == ChunkState::Gone || parent.state == ChunkState::InPlace || entity == NullEntity)
        return 0;
    const FractureResult& fracture = *sub.result;
    if (fracture.pieces.size() < 2) {
        destroyChunk(scene, state, parent); // nothing to split into: it crumbles
        return 1;
    }
    ++state.fractures;
    state.lastFractureMilliseconds = fracture.milliseconds;
    state.fractureMilliseconds += fracture.milliseconds;
    Registry& registry = SceneAccess::registry(scene);
    glm::vec3 position{};
    glm::quat rotation{};
    rootPose(registry, entity, position, rotation);
    glm::vec3 velocity{0.0F};
    if (registry.has<RigidbodyState>(entity))
        velocity = registry.get<RigidbodyState>(entity).linearVelocity.native();
    for (const Falling& falling : state.falling)
        if (falling.structure == sub.structure && falling.chunk == sub.chunk && falling.particle)
            velocity = falling.body.velocity;
    const std::uint8_t level = parent.level + 1;
    const std::uint32_t parentIndex = parent.index;
    destroyChunk(scene, state, parent); // parent reference is not used below (chunks may grow)
    const float density = std::max(structure.model.density, 1.0F);
    std::uniform_real_distribution<float> unit{-1.0F, 1.0F};
    int spawned = 0;
    for (const FracturePiece& piece : fracture.pieces) {
        Chunk chunk;
        chunk.index = parentIndex;
        chunk.mesh = piece.mesh;
        chunk.hull = piece.hull ? std::shared_ptr<const Mesh>{piece.hull} : shrunkenCopy(*piece.mesh, 0.94F);
        chunk.simpleHull = piece.simpleHull ? std::shared_ptr<const Mesh>{piece.simpleHull} : chunk.hull;
        chunk.volume = piece.volume;
        chunk.mass = piece.volume * density;
        chunk.maxHealth = chunk.health = chunkHealth(structure.model, piece.volume);
        chunk.radius = boundingRadius(*piece.mesh, glm::vec3{1.0F});
        chunk.restHeight = restHeight(*piece.mesh, glm::vec3{1.0F});
        chunk.level = level;
        chunk.transient = true;
        chunk.state = ChunkState::Falling;
        const glm::vec3 centre = position + rotation * piece.centre;
        chunk.home = centre;
        Actor actor = scene.createMesh("Debris piece", piece.mesh);
        placeRoot(actor, centre, rotation);
        chunk.actor = actor.id();
        const std::size_t c = state.structures[sub.structure].chunks.size();
        state.structures[sub.structure].chunks.push_back(std::move(chunk));
        state.chunkOfActor[actor.id()] = {sub.structure, c};
        const Chunk& added = state.structures[sub.structure].chunks[c];
        // Apart from the hit point, plus the hit's impulse and the parent's motion.
        glm::vec3 away = centre - sub.point;
        away = glm::dot(away, away) > 1.0e-8F ? glm::normalize(away) : glm::vec3{0.0F, 1.0F, 0.0F};
        const glm::vec3 kick = velocity + away * 1.5F + launchVelocity(added, sub.impulse) * 0.5F +
                               glm::vec3{unit(state.random), unit(state.random), unit(state.random)} * 0.3F;
        startFalling(scene, state, sub.structure, c, kick);
        ++spawned;
    }
    state.dirty = true;
    return spawned;
}

/** Damage to loose debris: it fractures again (hierarchy) or crumbles to gravel. */
int damageDebris(Scene& scene, StructureState& state, const std::size_t s, const std::size_t c, const Hit& hit) {
    Chunk& chunk = state.structures[s].chunks[c];
    if (chunk.splitting)
        return 0;
    chunk.health -= std::max(hit.damage, 0.0F);
    if (chunk.health > 0.0F)
        return 0;
    if (startSubFracture(scene, state, s, c, hit.point, hit.impulse)) {
        if (!state.asynchronous) {
            const SubFracture sub = std::move(state.subFractures.back());
            state.subFractures.pop_back();
            static_cast<void>(finishSubFracture(scene, state, sub));
        }
        return 1;
    }
    destroyChunk(scene, state, chunk);
    return 1;
}

int blastStructure(Scene& scene, StructureState& state, std::size_t s, const glm::vec3& centre,
                   const ExplosionSettings& settings, bool& hit);

/** Swaps in finished fractures and replays the damage that waited for them; returns chunks broken. */
int finishFractures(Scene& scene, StructureState& state, const bool wait) {
    int broken = 0;
    for (std::size_t s = 0; s < state.structures.size(); ++s) {
        Structure& structure = state.structures[s];
        if (structure.phase != Phase::Fracturing)
            continue;
        if (structure.job) {
            if (!wait && !structure.job.ready())
                continue;
            structure.job.wait();
        }
        const std::shared_ptr<FractureResult> result = structure.result;
        if (!result || result->pieces.empty()) {
            structure.phase = Phase::Intact; // nothing to shatter into
            continue;
        }
        activateFracture(scene, state, s, *result);
        std::vector<Hit> events = std::move(state.structures[s].events);
        bool touched = false;
        for (const Hit& event : events) {
            if (event.blast) {
                bool hit = false;
                broken += blastStructure(scene, state, s, event.point, event.explosion, hit);
                touched |= hit;
            } else if (const std::size_t c = chunkAt(state.structures[s], event.point);
                       c < state.structures[s].chunks.size()) {
                const int count = hitStructure(scene, state, s, c, event);
                broken += count;
                touched |= count > 0;
            }
        }
        if (touched)
            broken += collapseStructure(state, s);
    }
    // Pieces of pieces.
    for (std::size_t i = 0; i < state.subFractures.size();) {
        SubFracture& sub = state.subFractures[i];
        if (sub.job && !wait && !sub.job.ready()) {
            ++i;
            continue;
        }
        if (sub.job)
            sub.job.wait();
        const SubFracture done = std::move(sub);
        state.subFractures.erase(state.subFractures.begin() + static_cast<std::ptrdiff_t>(i));
        broken += finishSubFracture(scene, state, done);
    }
    return broken;
}

/**
 * Chunk objects destroyed by other code (scripts, the editor) leave their
 * structure. A few hundred live chunks are checked per frame, round robin:
 * a lookup for every chunk of every structure each frame is wasted work in a
 * city of destructibles, and a destroyed actor is harmless for a moment
 * (everything that touches a chunk's actor checks that it still exists).
 */
void detectRemovedChunks(Scene& scene, StructureState& state) {
    GE_PROFILE_SCOPE("Destruction Liveness");
    constexpr int MaxLivenessChecksPerFrame = 512;
    std::size_t total = 0;
    for (const Structure& structure : state.structures)
        total += structure.chunks.size();
    int budget = MaxLivenessChecksPerFrame;
    for (std::size_t visited = 0; visited < total && budget > 0;) {
        if (state.livenessStructure >= state.structures.size()) {
            state.livenessStructure = 0;
            state.livenessChunk = 0;
        }
        Structure& structure = state.structures[state.livenessStructure];
        if (state.livenessChunk >= structure.chunks.size()) {
            ++state.livenessStructure;
            state.livenessChunk = 0;
            continue;
        }
        const std::size_t c = state.livenessChunk++;
        ++visited;
        Chunk& chunk = structure.chunks[c];
        if (chunk.state == ChunkState::Gone)
            continue;
        --budget;
        if (scene.find(chunk.actor) != nullptr)
            continue;
        if (chunk.state == ChunkState::InPlace)
            structure.graph.remove(static_cast<std::uint32_t>(c));
        if (!chunk.rendered)
            hideInMerged(scene, structure, chunk);
        state.chunkOfActor.erase(chunk.actor);
        chunk.state = ChunkState::Gone;
        releaseGeometry(chunk);
        chunk.actor = NullObjectId;
        state.dirty = true;
    }
}

} // namespace

namespace Detail {

void updateStructures(Scene& scene, const float deltaTime) {
    StructureState& state = structureStates()[&scene];
    const float dt = std::clamp(deltaTime, 0.0F, 0.1F);
    if (state.scanned && !state.structures.empty() &&
        std::ranges::none_of(state.structures,
                             [&](const Structure& structure) { return scene.find(structure.root) != nullptr; })) {
        // The scene was reloaded under us: start over (keep the save file).
        for (const SubFracture& sub : state.subFractures)
            if (sub.job)
                sub.job.wait();
        clearFractureCache();
        StructureState fresh;
        fresh.file = std::move(state.file);
        fresh.autosaveSeconds = state.autosaveSeconds;
        fresh.maxBodies = state.maxBodies;
        state = std::move(fresh);
    }
    state.fallingStartsThisFrame = 0;
    state.groundProbesThisFrame = 0;
    state.fallingStartsThisFrame = state.fallingStartsOutsideUpdate;
    state.fallingStartsOutsideUpdate = 0;
    state.updating = true;
    if (!state.scanned)
        scan(scene, state);
    if (state.structures.empty()) {
        state.updating = false;
        return;
    }
    static_cast<void>(finishFractures(scene, state, false));
    detectRemovedChunks(scene, state);
    std::vector<PendingBreak> waiting;
    for (PendingBreak& pending : state.pendingBreaks) {
        pending.delay -= dt;
        if (pending.delay > 0.0F) {
            waiting.push_back(pending);
            continue;
        }
        Structure& structure = state.structures[pending.structure];
        Chunk& chunk = structure.chunks[pending.chunk];
        chunk.pendingBreak = false;
        if (chunk.state != ChunkState::InPlace)
            continue;
        // Already out of the graph: breakOff only changes the body.
        breakOff(scene, state, pending.structure, pending.chunk, pending.kick);
    }
    state.pendingBreaks = std::move(waiting);
    updateFalling(scene, state, dt);
    autosave(scene, state, dt);
    state.updating = false;
}

void resetStructures(const Scene& scene) {
    const auto found = structureStates().find(&scene);
    if (found != structureStates().end()) {
        for (const Structure& structure : found->second.structures)
            if (structure.job)
                structure.job.wait(); // the worker writes into the structure's result
        for (const SubFracture& sub : found->second.subFractures)
            if (sub.job)
                sub.job.wait();
        structureStates().erase(found);
    }
    if (structureStates().empty())
        clearFractureCache();
}

} // namespace Detail

namespace {

int blastStructure(Scene& scene, StructureState& state, const std::size_t s, const glm::vec3& centre,
                   const ExplosionSettings& settings, bool& hit) {
    const float radius = std::max(settings.radius, 0.01F);
    int broken = 0;
    // Particle-simulated pieces of this structure by chunk, found once
    // (a scan of every falling piece per chunk is quadratic in a big blast).
    std::vector<std::uint32_t> particleOf(state.structures[s].chunks.size(), std::numeric_limits<std::uint32_t>::max());
    for (std::size_t f = 0; f < state.falling.size(); ++f) {
        const Falling& falling = state.falling[f];
        if (falling.structure == s && falling.particle && falling.chunk < particleOf.size())
            particleOf[falling.chunk] = static_cast<std::uint32_t>(f);
    }
    for (std::size_t c = 0; c < state.structures[s].chunks.size(); ++c) {
        Chunk& chunk = state.structures[s].chunks[c];
        if (chunk.state == ChunkState::Gone)
            continue;
        const Entity entity = scene.findEntity(chunk.actor);
        if (entity == NullEntity)
            continue;
        const glm::vec3 position =
            chunk.state == ChunkState::InPlace ? chunk.home : cachedPosition(SceneAccess::registry(scene), entity);
        const float distance = std::max(glm::distance(position, centre) - chunk.radius, 0.0F);
        if (distance >= radius)
            continue;
        const float falloff = 1.0F - distance / radius;
        glm::vec3 away = position - centre;
        away = glm::dot(away, away) > 1.0e-8F ? glm::normalize(away) : glm::vec3{0.0F, 1.0F, 0.0F};
        // Blasts throw upward too: debris arcs instead of sliding.
        const glm::vec3 launch =
            glm::normalize(away + glm::vec3{0.0F, 0.35F, 0.0F}) * settings.speed * falloff * falloff;
        const float damage = settings.damage * falloff * falloff;
        if (chunk.state == ChunkState::InPlace) {
            if (scheduled(state, s, c))
                continue;
            chunk.health -= damage;
            if (chunk.health <= 0.0F || distance < radius * settings.coreFraction) {
                breakOff(scene, state, s, c, launch);
                ++broken;
                hit = true;
            }
        } else if (chunk.state == ChunkState::Resting) {
            // Loose debris: wake it and throw it (shatter it when the blast is strong enough).
            if (damage >= chunk.health * 2.0F) {
                Hit blast{.type = DamageType::Explosion, .point = centre, .damage = damage, .impulse = launch * chunk.mass};
                broken += damageDebris(scene, state, s, c, blast);
                continue;
            }
            startFalling(scene, state, s, c, launch);
            state.dirty = true;
        } else {
            bool particle = false;
            // Pieces split off during this blast are not in the table (none is a particle yet).
            if (const std::uint32_t f = c < particleOf.size() ? particleOf[c] : std::numeric_limits<std::uint32_t>::max();
                f < state.falling.size()) {
                Falling& falling = state.falling[f];
                falling.body.velocity += launch;
                falling.body.resting = false;
                falling.body.still = 0.0F;
                particle = true;
            }
            if (!particle)
                if (Actor actor = scene.findActor(chunk.actor); actor.valid() && actor.hasRigidbody())
                    actor.setVelocity(Vec3{actor.velocity().native() + launch});
            state.dirty = true;
        }
    }
    return broken;
}

/** Distance from a point to an axis-aligned box. */
float distanceToBox(const glm::vec3& point, const glm::vec3& low, const glm::vec3& high) {
    return glm::distance(point, glm::clamp(point, low, high));
}

float typeFactor(const MaterialDestructionModel& model, const DamageType type) {
    switch (type) {
    case DamageType::Projectile:
        return model.projectileFactor;
    case DamageType::Explosion:
        return model.explosionFactor;
    case DamageType::Melee:
        return model.meleeFactor;
    case DamageType::Continuous:
        return model.continuousFactor;
    }
    return 1.0F;
}

/** Point events (everything but explosions) on the destructible `target` belongs to. */
DamageResult pointDamage(Scene& scene, StructureState& state, const ObjectId target, const DamageEvent& event) {
    DamageResult result;
    std::size_t c = 0;
    Structure* structure = structureOf(state, target, &c);
    if (structure == nullptr)
        return result;
    result.structural = true;
    const auto s = static_cast<std::size_t>(structure - state.structures.data());
    const MaterialDestructionModel& model = structure->model;
    glm::vec3 direction = event.direction.native();
    direction = glm::dot(direction, direction) > 1.0e-8F ? glm::normalize(direction) : glm::vec3{0.0F, -1.0F, 0.0F};
    Hit hit{.type = event.type,
            .point = event.position.native(),
            .direction = direction,
            .damage = std::max(event.energy, 0.0F) * typeFactor(model, event.type),
            .radius = std::max(event.radius, 0.0F),
            .penetration = std::max(event.penetration, 0.0F)};
    hit.impulse = event.impulse ? event.impulse->native()
                                : direction * (event.type == DamageType::Continuous ? 0.0F : hit.damage * 0.15F);
    if (c == WholeObject) {
        if (structure->phase == Phase::Fracturing) {
            structure->events.push_back(hit); // replayed on the pieces
            return result;
        }
        // Whole objects: plastic ones dent until they tear; sustained forces
        // accumulate; everything else shatters at the first hit, around it.
        bool fracture = true;
        if (model.plastic) {
            result.deformed = true;
            fracture = deformIntact(scene, state, s, hit, hit.point);
        } else if (event.type == DamageType::Continuous) {
            structure->intactDamage += hit.damage;
            const float threshold = structure->intactHealth / static_cast<float>(std::max(structure->settings.pieces, 1U));
            fracture = structure->intactDamage >= threshold;
        }
        if (!fracture)
            return result;
        structure = &state.structures[s];
        structure->events.push_back(hit);
        startFracture(state, s, hit.point, state.asynchronous);
        result.fractureStarted = true;
        if (!state.asynchronous)
            result.broken = finishFractures(scene, state, true);
        return result;
    }
    Chunk& chunk = structure->chunks[c];
    if (chunk.state == ChunkState::InPlace) {
        result.broken = hitStructure(scene, state, s, c, hit);
        if (result.broken > 0)
            result.collapsed = collapseStructure(state, s);
    } else if (chunk.state == ChunkState::Falling || chunk.state == ChunkState::Resting) {
        result.broken = damageDebris(scene, state, s, c, hit);
    }
    return result;
}

DamageResult explosionDamage(Scene& scene, const DamageEvent& event) {
    DamageResult result;
    const glm::vec3 centre = event.position.native();
    ExplosionSettings settings;
    settings.radius = std::max(event.radius, 0.01F);
    settings.damage = std::max(event.energy, 0.0F);
    if (event.impulse)
        settings.speed = glm::length(event.impulse->native());
    const float radius = settings.radius;
    Registry& registry = SceneAccess::registry(scene);
    StructureState* state = findState(scene);
    scene.updateTransforms(); // once; the loops below read the cache
    emitBlastDust(scene, Vec3{centre}, radius);
    if (state != nullptr) {
        bool fractureStarted = false;
        for (std::size_t s = 0; s < state->structures.size(); ++s) {
            Structure& structure = state->structures[s];
            ExplosionSettings scaled = settings;
            scaled.damage *= structure.model.explosionFactor;
            const bool activeBefore = structure.phase == Phase::Active;
            if (!activeBefore) {
                if (distanceToBox(centre, structure.boundsMin, structure.boundsMax) >= radius)
                    continue;
                result.structural = true;
                const glm::vec3 nearest = glm::clamp(centre, structure.boundsMin, structure.boundsMax);
                if (structure.phase == Phase::Intact && structure.model.plastic) {
                    // Metal bends away from the blast before it tears.
                    const float falloff = 1.0F - std::min(glm::distance(nearest, centre) / radius, 1.0F);
                    Hit push{.type = DamageType::Explosion,
                             .point = nearest,
                             .direction = nearest - centre,
                             .damage = scaled.damage * falloff * falloff * 0.05F,
                             .radius = radius * 0.6F};
                    if (glm::dot(push.direction, push.direction) < 1.0e-8F)
                        push.direction = glm::vec3{0.0F, -1.0F, 0.0F};
                    result.deformed = true;
                    if (!deformIntact(scene, *state, s, push, nearest))
                        continue;
                }
                // Shatters around the point of the object nearest the blast.
                state->structures[s].events.push_back({.type = DamageType::Explosion, .point = centre, .blast = true,
                                                       .explosion = scaled});
                startFracture(*state, s, nearest, state->asynchronous);
                fractureStarted = true;
                result.fractureStarted = true;
                continue;
            }
            bool hit = false;
            const int broken = blastStructure(scene, *state, s, centre, scaled, hit);
            result.broken += broken;
            result.structural |= hit;
            if (hit)
                result.collapsed += collapseStructure(*state, s);
        }
        if (fractureStarted && !state->asynchronous)
            result.broken += finishFractures(scene, *state, true);
    }
    // Any other loose rigid body in range.
    std::vector<ObjectId> bodies;
    registry.view<RigidbodyComponent>([&](const Entity entity, const RigidbodyComponent& body) {
        if (body.type != RigidbodyType::Dynamic)
            return;
        if (const GameObject* object = scene.findByEntity(entity); object != nullptr)
            bodies.push_back(SceneAccess::objectId(*object));
    });
    for (const ObjectId id : bodies) {
        if (state != nullptr && state->chunkOfActor.contains(id))
            continue;
        Actor actor = scene.findActor(id);
        const glm::vec3 position = cachedPosition(registry, scene.findEntity(id));
        const float distance = glm::distance(position, centre);
        if (distance >= radius)
            continue;
        const float falloff = 1.0F - distance / radius;
        glm::vec3 away = position - centre;
        away = glm::dot(away, away) > 1.0e-8F ? glm::normalize(away) : glm::vec3{0.0F, 1.0F, 0.0F};
        actor.setVelocity(Vec3{actor.velocity().native() + glm::normalize(away + glm::vec3{0.0F, 0.35F, 0.0F}) *
                                                               settings.speed * falloff * falloff});
    }
    return result;
}

} // namespace

DamageResult applyDamage(Scene& scene, const DamageEvent& event) {
    GE_PROFILE_SCOPE("Destruction Damage");
    if (event.type == DamageType::Explosion)
        return explosionDamage(scene, event);
    StructureState* state = findState(scene);
    if (state == nullptr)
        return {};
    ObjectId target = event.target;
    if (target == NullObjectId) {
        // Find what the event lands on: along its direction, from just before the point.
        glm::vec3 direction = event.direction.native();
        direction = glm::dot(direction, direction) > 1.0e-8F ? glm::normalize(direction) : glm::vec3{0.0F, -1.0F, 0.0F};
        const auto hit = scene.physics().raycast(Vec3{event.position.native() - direction * 0.1F}, Vec3{direction},
                                                 0.2F + event.penetration);
        if (!hit)
            return {};
        target = hit->actor.id();
    }
    return pointDamage(scene, *state, target, event);
}

bool isStructureChunk(const Scene& scene, const ObjectId target) {
    StructureState* state = findState(scene);
    if (state == nullptr)
        return false;
    std::size_t c = 0;
    const Structure* structure = structureOf(*state, target, &c);
    if (structure == nullptr)
        return false;
    return c == WholeObject || structure->chunks[c].state == ChunkState::InPlace;
}

const MaterialDestructionModel* structureMaterial(const Scene& scene, const ObjectId target) {
    StructureState* state = findState(scene);
    if (state == nullptr)
        return nullptr;
    const Structure* structure = structureOf(*state, target);
    return structure != nullptr ? &structure->model : nullptr;
}

ChunkDamageResult damageChunk(Scene& scene, const ObjectId target, const float damage, const Vec3 point,
                              const Vec3 impulse) {
    StructureState* state = findState(scene);
    if (state == nullptr)
        return {};
    std::size_t c = 0;
    const Structure* structure = structureOf(*state, target, &c);
    if (structure == nullptr)
        return {};
    const bool whole = c == WholeObject;
    glm::vec3 direction = impulse.native();
    direction = glm::dot(direction, direction) > 1.0e-8F ? glm::normalize(direction) : glm::vec3{0.0F, 0.0F, -1.0F};
    const DamageResult result = pointDamage(scene, *state, target,
                                            {.type = DamageType::Projectile,
                                             .position = point,
                                             .direction = Vec3{direction},
                                             .energy = damage,
                                             .impulse = impulse,
                                             .target = target});
    return {.structural = result.structural,
            .broke = result.broken > 0,
            .collapsed = result.collapsed,
            .whole = whole};
}

int explode(Scene& scene, const Vec3 centre, const ExplosionSettings& settings) {
    const DamageResult result = explosionDamage(scene, {.type = DamageType::Explosion,
                                                        .position = centre,
                                                        .energy = settings.damage,
                                                        .radius = settings.radius,
                                                        .impulse = Vec3{settings.speed, 0.0F, 0.0F}});
    return result.broken;
}

DestructionStats stats(const Scene& scene) {
    DestructionStats result;
    const StructureState* state = findState(scene);
    const FragmentStats fragments = fragmentStats(scene);
    result.fragmentsActive = fragments.active;
    if (state == nullptr)
        return result;
    result.structures = static_cast<int>(state->structures.size());
    for (const Structure& structure : state->structures) {
        if (structure.phase != Phase::Active)
            ++result.structuresIntact;
        if (structure.phase == Phase::Fracturing)
            ++result.fracturesPending;
        result.dents += static_cast<int>(structure.dents.size());
        for (const Chunk& chunk : structure.chunks) {
            switch (chunk.state) {
            case ChunkState::InPlace:
                ++result.chunksInPlace;
                break;
            case ChunkState::Falling:
                ++result.chunksFalling;
                break;
            case ChunkState::Resting:
                ++result.chunksResting;
                break;
            case ChunkState::Gone:
                ++result.chunksGone;
                break;
            }
        }
    }
    for (const Falling& falling : state->falling) {
        if (!falling.started)
            continue;
        if (falling.particle) {
            ++result.particleDebris;
            continue;
        }
        const DebrisTier tier = state->structures[falling.structure].chunks[falling.chunk].tier;
        ++(tier == DebrisTier::Large ? result.largeBodies : result.mediumBodies);
    }
    result.fracturesPending += static_cast<int>(state->subFractures.size());
    result.fractures = state->fractures;
    result.fractureMilliseconds = state->fractureMilliseconds;
    result.lastFractureMilliseconds = state->lastFractureMilliseconds;
    result.deformMilliseconds = state->deformMilliseconds;
    return result;
}

WorldState captureWorldState(const Scene& scene) {
    WorldState world;
    const StructureState* state = findState(scene);
    if (state == nullptr)
        return world;
    if (!state->scanned && state->pending)
        return *state->pending;
    Scene& mutableScene = const_cast<Scene&>(scene);
    mutableScene.updateTransforms(); // once; debris poses come from the cache
    const Registry& registry = SceneAccess::registry(scene);
    for (const Structure& structure : state->structures) {
        if (!structure.settings.persistent)
            continue;
        StructureRecord record{.uuid = structure.uuid, .fractureHash = structure.hash,
                               .chunkCount = structure.indexSpace, .removed = {},
                               .hasImpact = structure.fracture.hasImpact && structure.phase == Phase::Active,
                               .impact = structure.fracture.impact, .dents = structure.dents};
        if (structure.phase != Phase::Active) {
            // Still whole: only its deformation, if any, is worth saving.
            if (!record.dents.empty())
                world.structures.push_back(std::move(record));
            continue;
        }
        for (const Chunk& chunk : structure.chunks) {
            if (chunk.state == ChunkState::InPlace || chunk.transient)
                continue; // pieces of pieces are cosmetic: their parent is saved as destroyed
            record.removed.push_back(chunk.index);
            if (chunk.state == ChunkState::Gone)
                continue;
            const Entity entity = mutableScene.findEntity(chunk.actor);
            if (entity == NullEntity)
                continue;
            world.debris.push_back({.structure = structure.uuid,
                                    .chunk = chunk.index,
                                    .position = cachedPosition(registry, entity),
                                    .rotation = cachedRotation(registry, entity),
                                    .resting = chunk.state == ChunkState::Resting});
        }
        if (!record.removed.empty() || !record.dents.empty()) {
            std::ranges::sort(record.removed);
            record.removed.erase(std::unique(record.removed.begin(), record.removed.end()), record.removed.end());
            world.structures.push_back(std::move(record));
        }
    }
    return world;
}

bool applyWorldState(Scene& scene, WorldState state) {
    StructureState& structures = structureStates()[&scene];
    if (structures.scanned)
        return false;
    structures.pending = std::move(state);
    structures.fileLoaded = true; // an explicit state wins over the file
    return true;
}

void setAsynchronousFracture(Scene& scene, const bool enabled) {
    structureStates()[&scene].asynchronous = enabled;
}

void setDebrisBudget(Scene& scene, const int maxRigidBodies, const int maxParticles) {
    StructureState& state = structureStates()[&scene];
    state.maxBodies = std::max(maxRigidBodies, 1);
    state.maxParticles = std::max(maxParticles, 1);
}

void finishPendingFractures(Scene& scene) {
    if (StructureState* state = findState(scene); state != nullptr)
        static_cast<void>(finishFractures(scene, *state, true));
}

void setWorldStateFile(Scene& scene, std::filesystem::path path, const float autosaveSeconds) {
    StructureState& state = structureStates()[&scene];
    state.file = std::move(path);
    state.autosaveSeconds = std::max(autosaveSeconds, 0.5F);
}

bool saveWorldState(Scene& scene) {
    StructureState* state = findState(scene);
    if (state == nullptr || state->file.empty())
        return false;
    return saveWorldState(scene, state->file);
}

bool saveWorldState(Scene& scene, const std::filesystem::path& path) {
    const std::vector<std::uint8_t> bytes = encodeWorldState(captureWorldState(scene));
    std::error_code error;
    if (path.has_parent_path())
        std::filesystem::create_directories(path.parent_path(), error);
    std::filesystem::path temporary = path;
    temporary += ".tmp";
    {
        std::ofstream output{temporary, std::ios::binary | std::ios::trunc};
        if (!output)
            return false;
        output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!output)
            return false;
    }
    std::filesystem::rename(temporary, path, error);
    if (error)
        return false;
    if (StructureState* state = findState(scene); state != nullptr) {
        state->dirty = false;
        state->sinceSave = 0.0F;
    }
    return true;
}

bool loadWorldState(Scene& scene, const std::filesystem::path& path) {
    std::ifstream input{path, std::ios::binary};
    if (!input)
        return false;
    const std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
    auto decoded = decodeWorldState(bytes);
    if (!decoded)
        return false;
    return applyWorldState(scene, std::move(*decoded));
}

} // namespace Engine::Destruction
