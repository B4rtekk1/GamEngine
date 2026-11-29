#include "Engine/Destruction/Destruction.h"

#include "DestructionInternal.h"
#include "Engine/Core/TaskScheduler.h"
#include "Engine/Destruction/Damage.h"
#include "Engine/Destruction/Debris.h"
#include "Engine/Destruction/MeshCarve.h"
#include "Engine/ECS/Components/ColliderComponent.h"
#include "Engine/ECS/Components/RigidbodyComponent.h"
#include "Engine/ECS/GameObject.h"
#include "Engine/Physics/PhysicsSystem.h"
#include "Engine/Scene/Scene.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace Engine::Destruction {

namespace {

struct Hit final {
    glm::vec3 point{};
    glm::vec3 normal{};
};

struct Damage final {
    std::vector<Hit> hits;
};

struct Debris final {
    ObjectId id{NullObjectId};
    float age{};
    int frames{};
    /** Launch velocity, applied once PhysX has created the body. */
    glm::vec3 kick{};
    bool kicked{};
};

/**
 * A carved target, drawn from a fixed-capacity "triangle soup": triangle i
 * is vertices 3i..3i+2, the index buffer is the identity, and unused slots
 * are degenerate. Carving replaces triangles slot by slot, so the renderer
 * only re-uploads the touched range: no draw-table change, no full upload.
 * Only outgrowing the capacity (or the first carve) swaps the mesh, and that
 * goes through the renderer's incremental topology path.
 */
/**
 * One impact's carve. The neighbourhood is copied out of the soup on the
 * main thread, the CSG runs on a worker, and the delta is applied back on
 * the main thread by update(). Impacts on one target run one at a time, in
 * order, so every delta applies to the soup it was computed from.
 */
struct CarveJob final {
    std::vector<CarveStep> steps;
    glm::mat4 world{1.0F};
    bool breakChunk{};
    glm::vec3 point{};
    glm::vec3 normal{};
    glm::vec3 shot{};
    ImpactSettings settings;
    // Worker input and output.
    Mesh local;
    std::vector<std::uint32_t> slotOfLocal;
    std::optional<CarveDelta> delta;
    TaskHandle task;
};

struct CarvedMesh final {
    std::shared_ptr<Mesh> soup;
    std::vector<std::uint32_t> freeSlots;
    std::shared_ptr<CarveJob> running;
    std::deque<std::shared_ptr<CarveJob>> queued;
};

struct SceneState final {
    std::unordered_map<ObjectId, Damage> damage;
    std::unordered_map<ObjectId, CarvedMesh> carved;
    std::deque<Debris> debris;
    std::mt19937 random{0x5eedU};
    std::uint32_t debrisCounter{};
};

// Runtime-only bookkeeping: damage is not saved with the scene yet.
std::unordered_map<const Scene*, SceneState>& states() {
    static std::unordered_map<const Scene*, SceneState> value;
    return value;
}

float signedVolume(const Mesh& mesh) {
    double volume = 0.0;
    for (std::size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
        const glm::vec3 a = mesh.vertices[mesh.indices[t]].position.native();
        const glm::vec3 b = mesh.vertices[mesh.indices[t + 1]].position.native();
        const glm::vec3 c = mesh.vertices[mesh.indices[t + 2]].position.native();
        volume += static_cast<double>(glm::dot(a, glm::cross(b, c)));
    }
    return static_cast<float>(volume / 6.0);
}

bool isStaticTarget(const Registry& registry, const Entity entity) {
    if (!registry.has<RigidbodyComponent>(entity))
        return true;
    return registry.get<RigidbodyComponent>(entity).type == RigidbodyType::Static;
}

void removeOldestDebris(Scene& scene, SceneState& state) {
    const Debris oldest = state.debris.front();
    state.debris.pop_front();
    if (Actor actor = scene.findActor(oldest.id); actor.valid())
        actor.destroy();
}

Actor spawnDebris(Scene& scene, SceneState& state, const MeshRendererComponent& sourceRenderer, const CarveOutput& carve,
                  const glm::vec3& normal, const glm::vec3& direction, const ImpactSettings& settings) {
    const float volume = std::abs(signedVolume(*carve.removed));
    // Slivers are not worth a rigid body.
    if (volume < 2.0e-6F || carve.removed->vertexCount() < 4)
        return {};
    while (!state.debris.empty() && static_cast<int>(state.debris.size()) >= std::max(settings.maxDebris, 1))
        removeOldestDebris(scene, state);

    const std::string name = "Debris " + std::to_string(state.debrisCounter++);
    Actor debris = scene.createMesh(name, carve.removed);
    const Entity entity = scene.findEntity(debris.id());
    if (entity == NullEntity)
        return {};
    // Same surface as the wall it came from.
    SceneAccess::registry(scene).modify<MeshRendererComponent>(entity, [&](MeshRendererComponent& renderer) {
        renderer.material = sourceRenderer.material;
        renderer.materialOverride = sourceRenderer.materialOverride;
        renderer.shadowCacheMode = ShadowCacheMode::Dynamic;
    });
    // Out of its socket by half its thickness: a jagged piece's convex hull
    // would otherwise start wedged in the concave socket it left.
    float nearest = std::numeric_limits<float>::max();
    float farthest = std::numeric_limits<float>::lowest();
    for (const Vertex& vertex : carve.removed->vertices) {
        const float along = glm::dot(vertex.position.native(), normal);
        nearest = std::min(nearest, along);
        farthest = std::max(farthest, along);
    }
    const float thickness = farthest > nearest ? farthest - nearest : 0.0F;
    debris.setPosition(Vec3{carve.removedOrigin + normal * (thickness * 0.5F + 0.01F)});
    const float mass = std::clamp(volume * std::max(settings.density, 1.0F), 0.05F, 400.0F);
    debris.addRigidbody(RigidbodyComponent{.type = RigidbodyType::Dynamic,
                                           .mass = mass,
                                           .linearDamping = 0.1F,
                                           .angularDamping = 0.2F});
    // Dynamic mesh colliders are cooked as convex hulls. The hull of a
    // jagged piece is bigger than the piece and would overlap the concave
    // socket it left, so the collider is a shrunken copy.
    auto hull = std::make_shared<Mesh>();
    hull->vertices = carve.removed->vertices;
    hull->indices = carve.removed->indices;
    for (Vertex& vertex : hull->vertices)
        vertex.position = Vec3{vertex.position.native() * 0.75F};
    hull->recalculateLocalBounds();
    Registry& registry = SceneAccess::registry(scene);
    registry.add<ColliderComponent>(entity, ColliderComponent{.shape = MeshCollider{hull}, .friction = 0.8F});
    std::uniform_real_distribution<float> unit{-1.0F, 1.0F};
    const glm::vec3 kick = normal * 2.2F + direction * 0.4F +
                           glm::vec3{unit(state.random), unit(state.random), unit(state.random)} * 0.5F;
    state.debris.push_back({.id = debris.id(), .kick = kick});
    return debris;
}

constexpr std::uint32_t SoupSpareTriangles = 3000;

void collapseSlot(Mesh& soup, const std::uint32_t slot) {
    const Vertex pad = soup.vertices[slot * 3];
    soup.vertices[slot * 3 + 1] = pad;
    soup.vertices[slot * 3 + 2] = pad;
}

/** A soup holding `triangles` (3 vertices each) with room for more. */
CarvedMesh makeSoup(const Mesh& like, const std::vector<Vertex>& triangles, const std::uint32_t capacity) {
    CarvedMesh carved;
    carved.soup = std::make_shared<Mesh>();
    Mesh& soup = *carved.soup;
    soup.materials = like.materials;
    soup.images = like.images;
    soup.vertices.resize(std::size_t{capacity} * 3);
    soup.indices.resize(std::size_t{capacity} * 3);
    for (std::size_t i = 0; i < soup.indices.size(); ++i)
        soup.indices[i] = static_cast<std::uint32_t>(i);
    const std::size_t used = triangles.size() / 3;
    std::copy(triangles.begin(), triangles.end(), soup.vertices.begin());
    const Vertex pad = triangles.empty() ? Vertex{} : triangles.front();
    std::fill(soup.vertices.begin() + static_cast<std::ptrdiff_t>(used * 3), soup.vertices.end(), pad);
    for (std::uint32_t slot = capacity; slot-- > used;)
        carved.freeSlots.push_back(slot);
    soup.recalculateLocalBounds();
    soup.markGeometryChanged();
    return carved;
}

/** Live (non-degenerate) triangles of a soup as a compact indexed mesh, for physics. */
std::shared_ptr<Mesh> compactSoup(const Mesh& soup) {
    auto mesh = std::make_shared<Mesh>();
    for (std::size_t t = 0; t + 2 < soup.vertices.size(); t += 3) {
        const glm::vec3 a = soup.vertices[t].position.native();
        const glm::vec3 b = soup.vertices[t + 1].position.native();
        const glm::vec3 c = soup.vertices[t + 2].position.native();
        if (glm::dot(glm::cross(b - a, c - a), glm::cross(b - a, c - a)) < 1.0e-20F)
            continue;
        for (std::size_t k = 0; k < 3; ++k) {
            mesh->indices.push_back(static_cast<std::uint32_t>(mesh->vertices.size()));
            mesh->vertices.push_back(soup.vertices[t + k]);
        }
    }
    mesh->recalculateLocalBounds();
    return mesh;
}

} // namespace

/** Throws `count` fragments of the target's material out of the impact (DebrisManager). */
void spawnChips(Scene& scene, const PBRMaterial& surface, const glm::vec3& point, const glm::vec3& normal,
                const glm::vec3& shot, const int count, const float sizeMin, const float sizeMax, const float speed,
                const DebrisShape shape = DebrisShape::Rock) {
    if (count <= 0)
        return;
    PBRMaterial material = surface;
    // Freshly broken material reads lighter and matte.
    material.baseColor = Color{std::min(material.baseColor.r() * 1.15F, 1.0F), std::min(material.baseColor.g() * 1.15F, 1.0F),
                               std::min(material.baseColor.b() * 1.15F, 1.0F), 1.0F};
    material.roughness = 1.0F;
    if (shape != DebrisShape::Flake)
        material.metallic = 0.0F;
    emitFragments(scene, {.point = Vec3{point},
                          .normal = Vec3{normal},
                          .direction = Vec3{shot},
                          .shape = shape,
                          .count = count,
                          .sizeMin = sizeMin,
                          .sizeMax = sizeMax,
                          .speed = speed,
                          .lifeMin = 0.4F,
                          .lifeMax = 1.4F,
                          .material = material});
}

/** Copies the soup triangles near the job's cutters into job.local. */
void extractNeighbourhood(const Mesh& soup, CarveJob& job) {
    glm::vec3 low{std::numeric_limits<float>::max()};
    glm::vec3 high{std::numeric_limits<float>::lowest()};
    for (const CarveStep& step : job.steps) {
        for (const glm::vec3& p : step.cutter.positions) {
            low = glm::min(low, p);
            high = glm::max(high, p);
        }
    }
    low -= glm::vec3{2.0e-3F};
    high += glm::vec3{2.0e-3F};
    const glm::mat4 toLocal = glm::inverse(job.world);
    glm::vec3 localLow{std::numeric_limits<float>::max()};
    glm::vec3 localHigh{std::numeric_limits<float>::lowest()};
    for (int corner = 0; corner < 8; ++corner) {
        const glm::vec3 p{(corner & 1) ? high.x : low.x, (corner & 2) ? high.y : low.y, (corner & 4) ? high.z : low.z};
        const glm::vec3 local{toLocal * glm::vec4{p, 1.0F}};
        localLow = glm::min(localLow, local);
        localHigh = glm::max(localHigh, local);
    }
    job.local.materials = soup.materials;
    for (std::uint32_t slot = 0; slot < soup.vertices.size() / 3; ++slot) {
        const glm::vec3 a = soup.vertices[slot * 3].position.native();
        const glm::vec3 b = soup.vertices[slot * 3 + 1].position.native();
        const glm::vec3 c = soup.vertices[slot * 3 + 2].position.native();
        const glm::vec3 triangleLow = glm::min(a, glm::min(b, c));
        const glm::vec3 triangleHigh = glm::max(a, glm::max(b, c));
        if (glm::any(glm::greaterThan(triangleLow, localHigh)) || glm::any(glm::lessThan(triangleHigh, localLow)))
            continue;
        if (glm::dot(glm::cross(b - a, c - a), glm::cross(b - a, c - a)) < 1.0e-20F)
            continue; // a free slot
        for (std::uint32_t k = 0; k < 3; ++k) {
            job.local.indices.push_back(static_cast<std::uint32_t>(job.local.vertices.size()));
            job.local.vertices.push_back(soup.vertices[slot * 3 + k]);
        }
        job.slotOfLocal.push_back(slot);
    }
}

/** Writes a finished carve into the soup and applies its side effects. */
void applyCarve(Scene& scene, SceneState& state, const ObjectId target, CarvedMesh& carvedMesh, CarveJob& job) {
    if (!job.delta)
        return;
    Registry& registry = SceneAccess::registry(scene);
    const Entity entity = scene.findEntity(target);
    if (entity == NullEntity || !registry.has<MeshRendererComponent>(entity) ||
        registry.get<MeshRendererComponent>(entity).mesh.source().get() != carvedMesh.soup.get())
        return;
    Actor actor = scene.findActor(target);
    Mesh& soup = *carvedMesh.soup;
    CarveDelta& delta = *job.delta;
    std::vector<std::uint32_t> slots;
    slots.reserve(delta.removedTriangles.size());
    for (const std::uint32_t local : delta.removedTriangles)
        slots.push_back(job.slotOfLocal[local]);
    const auto added = static_cast<std::uint32_t>(delta.addedTriangles.size() / 3);
    std::uint32_t lowSlot = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t highSlot = 0;
    for (const std::uint32_t slot : slots) {
        lowSlot = std::min(lowSlot, slot);
        highSlot = std::max(highSlot, slot);
    }
    bool swapMesh = false;
    if (added > slots.size() + carvedMesh.freeSlots.size()) {
        // Out of room: a larger soup (an incremental topology change).
        std::vector<bool> removed(soup.vertices.size() / 3, false);
        for (const std::uint32_t slot : slots)
            removed[slot] = true;
        std::vector<Vertex> live;
        live.reserve(soup.vertices.size() + delta.addedTriangles.size());
        for (std::size_t t = 0; t < removed.size(); ++t) {
            if (removed[t])
                continue;
            const glm::vec3 a = soup.vertices[t * 3].position.native();
            const glm::vec3 b = soup.vertices[t * 3 + 1].position.native();
            const glm::vec3 c = soup.vertices[t * 3 + 2].position.native();
            if (glm::dot(glm::cross(b - a, c - a), glm::cross(b - a, c - a)) < 1.0e-20F)
                continue;
            live.insert(live.end(), soup.vertices.begin() + static_cast<std::ptrdiff_t>(t * 3),
                        soup.vertices.begin() + static_cast<std::ptrdiff_t>(t * 3 + 3));
        }
        live.insert(live.end(), delta.addedTriangles.begin(), delta.addedTriangles.end());
        const auto liveTriangles = static_cast<std::uint32_t>(live.size() / 3);
        CarvedMesh grown = makeSoup(soup, live, liveTriangles + std::max(liveTriangles / 2, SoupSpareTriangles));
        carvedMesh.soup = std::move(grown.soup);
        carvedMesh.freeSlots = std::move(grown.freeSlots);
        swapMesh = true;
    } else {
        // Reuse the carved slots first (they are local), then free ones.
        std::ranges::sort(slots, std::greater<>{});
        for (std::uint32_t next = 0; next < added; ++next) {
            std::uint32_t slot = 0;
            if (!slots.empty()) {
                slot = slots.back();
                slots.pop_back();
            } else {
                slot = carvedMesh.freeSlots.back();
                carvedMesh.freeSlots.pop_back();
            }
            std::copy_n(delta.addedTriangles.begin() + static_cast<std::ptrdiff_t>(next) * 3, 3,
                        soup.vertices.begin() + static_cast<std::ptrdiff_t>(slot) * 3);
            lowSlot = std::min(lowSlot, slot);
            highSlot = std::max(highSlot, slot);
        }
        for (const std::uint32_t slot : slots) {
            collapseSlot(soup, slot);
            carvedMesh.freeSlots.push_back(slot);
        }
        soup.markGeometryChanged();
    }
    if (swapMesh)
        actor.setMesh(carvedMesh.soup);
    else if (lowSlot <= highSlot)
        scene.requestMeshGeometryUpload(entity, lowSlot * 3, (highSlot - lowSlot + 1) * 3);

    if (job.breakChunk) {
        // Let bullets and the player pass through the new gap.
        if (registry.has<ColliderComponent>(entity) && !registry.get<ColliderComponent>(entity).isTrigger) {
            registry.modify<ColliderComponent>(entity, [&](ColliderComponent& collider) {
                collider.shape = MeshCollider{compactSoup(*carvedMesh.soup)};
                collider.offset = {};
            });
        }
        if (delta.removed) {
            // Copy: spawning may grow the component pool.
            const MeshRendererComponent sourceRenderer = registry.get<MeshRendererComponent>(entity);
            CarveOutput piece;
            piece.removed = delta.removed;
            piece.removedOrigin = delta.removedOrigin;
            static_cast<void>(spawnDebris(scene, state, sourceRenderer, piece, job.normal, job.shot, job.settings));
        }
    }
}

/** Applies a finished carve of `target` and starts its next queued one. */
void pumpCarves(Scene& scene, SceneState& state, const ObjectId target, CarvedMesh& carvedMesh,
                const bool asynchronous) {
    for (;;) {
        if (carvedMesh.running) {
            if (asynchronous && !carvedMesh.running->task.ready())
                return;
            carvedMesh.running->task.wait();
            const std::shared_ptr<CarveJob> done = std::move(carvedMesh.running);
            applyCarve(scene, state, target, carvedMesh, *done);
        }
        if (carvedMesh.queued.empty() || !carvedMesh.soup)
            return;
        std::shared_ptr<CarveJob> job = std::move(carvedMesh.queued.front());
        carvedMesh.queued.pop_front();
        extractNeighbourhood(*carvedMesh.soup, *job);
        if (job->local.indices.empty())
            continue;
        CarveJob* raw = job.get();
        job->task = TaskScheduler::global().schedule(
            [raw] { raw->delta = carveTriangles(raw->local, raw->world, raw->steps, raw->breakChunk); },
            TaskPriority::High);
        carvedMesh.running = std::move(job);
    }
}

ImpactResult applyCrater(Scene& scene, const RaycastHit& hit, Vec3 direction, const ImpactSettings& settings,
                         ImpactResult result);

ImpactResult applyImpact(Scene& scene, const RaycastHit& hit, const Vec3 direction, const ImpactSettings& settings) {
    ImpactResult result;
    if (!hit.actor.valid())
        return result;
    // A destructible's chunk loses health with every round; once it breaks
    // off there is nothing left to put a crater in.
    ImpactSettings effective = settings;
    glm::vec3 shot = direction.native();
    shot = glm::dot(shot, shot) > 1.0e-8F ? glm::normalize(shot) : -hit.normal.native();
    const MaterialDestructionModel* model = structureMaterial(scene, hit.actor.id());
    const bool chunk = model != nullptr && isStructureChunk(scene, hit.actor.id());
    const DamageResult damage = applyDamage(scene, {.type = DamageType::Projectile,
                                                    .position = hit.point,
                                                    .direction = Vec3{shot},
                                                    .energy = settings.chunkDamage,
                                                    .impulse = Vec3{shot * settings.chunkImpulse},
                                                    .target = hit.actor.id()});
    if (damage.structural && model != nullptr) {
        // Fragments of the material that was hit: chips, shards, splinters, flakes.
        const Entity entity = scene.findEntity(hit.actor.id());
        const Registry& registry = SceneAccess::registry(scene);
        PBRMaterial surface{};
        if (entity != NullEntity && registry.has<MeshRendererComponent>(entity))
            surface = registry.get<MeshRendererComponent>(entity).material.pbr;
        const bool heavy = damage.broken > 0 || damage.fractureStarted;
        if (settings.chipsPerHit > 0)
            spawnChips(scene, surface, hit.point.native(), hit.normal.native(), shot,
                       model->fragmentsPerHit * (heavy ? 3 : 1), model->fragmentSizeMin,
                       model->fragmentSizeMax * (damage.broken > 0 ? 2.0F : 1.0F), 2.5F, model->debrisShape);
        emitImpactDust(scene, hit.point, hit.normal, Vec3{shot}, surface.baseColor,
                       settings.dust * dustAmount(model->debrisShape) * (heavy ? 2.0F : 1.0F));
        result.carved = true;
        // A whole object shatters a frame or two from now (or dents): a crater
        // in it would cost a mesh copy and an upload, then be thrown away.
        if (damage.broken > 0 || damage.fractureStarted || damage.deformed || !chunk) {
            result.broke = damage.broken > 0 || damage.fractureStarted;
            return result;
        }
        // Chunks break whole: no small pieces carved out of them.
        effective.hitsToBreak = 0;
        effective.chipsPerHit = 0; // already thrown
        effective.dust = 0.0F;
    }
    return applyCrater(scene, hit, direction, effective, result);
}

ImpactResult applyCrater(Scene& scene, const RaycastHit& hit, const Vec3 direction, const ImpactSettings& settings,
                         ImpactResult result) {
    Registry& registry = SceneAccess::registry(scene);
    const Entity entity = scene.findEntity(hit.actor.id());
    if (entity == NullEntity || !registry.has<MeshRendererComponent>(entity) || !isStaticTarget(registry, entity))
        return result;
    const auto drawn = registry.get<MeshRendererComponent>(entity).mesh.source();
    if (!drawn || drawn->empty())
        return result;
    if (!drawn->images.empty() && !settings.allowTexturedMeshes)
        return result;

    SceneState& state = states()[&scene];
    // Carve the compact mesh behind our own soup; anything else (first hit,
    // or the mesh was replaced since) starts from what is drawn.
    CarvedMesh& carvedMesh = state.carved[hit.actor.id()];
    bool swapMesh = false;
    if (!carvedMesh.soup || carvedMesh.soup.get() != drawn.get()) {
        // First carve: unroll the (possibly shared) mesh into this object's
        // own soup. Vertex colours are 8-bit unorm: a white surface leaves
        // no room to show freshly exposed, lighter material, so the surface
        // moves to SurfaceColorScale and the material compensates.
        MeshRendererComponent& renderer = registry.get<MeshRendererComponent>(entity);
        const bool rendererMaterial = drawn->materials.empty() || renderer.materialOverride;
        constexpr float SurfaceColorScale = 0.8F;
        std::vector<Vertex> triangles;
        triangles.reserve(drawn->indices.size());
        for (const std::uint32_t index : drawn->indices) {
            Vertex vertex = drawn->vertices[index];
            if (rendererMaterial)
                vertex.color = Vec3{vertex.color.native() * SurfaceColorScale};
            triangles.push_back(vertex);
        }
        carvedMesh = makeSoup(*drawn, triangles,
                              static_cast<std::uint32_t>(triangles.size() / 3) + SoupSpareTriangles);
        if (rendererMaterial)
            registry.modify<MeshRendererComponent>(entity, [](MeshRendererComponent& value) {
                Color& base = value.material.pbr.baseColor;
                base = Color{std::min(base.r() / SurfaceColorScale, 1.0F), std::min(base.g() / SurfaceColorScale, 1.0F),
                             std::min(base.b() / SurfaceColorScale, 1.0F), base.a()};
            });
        swapMesh = true;
    }
    const glm::vec3 point = hit.point.native();
    glm::vec3 normal = hit.normal.native();
    normal = glm::dot(normal, normal) > 1.0e-8F ? glm::normalize(normal) : glm::vec3{0.0F, 1.0F, 0.0F};
    glm::vec3 shot = direction.native();
    shot = glm::dot(shot, shot) > 1.0e-8F ? glm::normalize(shot) : -normal;

    // Group this hit with earlier ones close to it.
    Damage& damage = state.damage[hit.actor.id()];
    // A round landing in an existing crater widens the damage, not a new
    // crater on top of it: re-cutting the same spot only fragments it.
    // It still counts towards breaking a chunk off.
    bool insideCrater = false;
    for (const Hit& earlier : damage.hits)
        insideCrater |= glm::distance(earlier.point, point) < settings.holeRadius * 0.7F;
    damage.hits.push_back({point, normal});
    std::vector<std::size_t> cluster;
    const float breakRadius = std::max(settings.breakRadius, 0.01F);
    for (std::size_t i = 0; i < damage.hits.size(); ++i) {
        if (glm::distance(damage.hits[i].point, point) <= breakRadius)
            cluster.push_back(i);
    }
    const bool breakChunk = settings.hitsToBreak > 0 && static_cast<int>(cluster.size()) >= settings.hitsToBreak;
    if (insideCrater && !breakChunk) {
        result.carved = true;
        const PBRMaterial surface = registry.get<MeshRendererComponent>(entity).material.pbr;
        spawnChips(scene, surface, point, normal, shot, settings.chipsPerHit, 0.002F, 0.009F, 3.0F);
        emitImpactDust(scene, Vec3{point}, Vec3{normal}, Vec3{shot}, surface.baseColor, settings.dust * 0.7F);
        if (swapMesh)
            hit.actor.setMesh(carvedMesh.soup);
        return result;
    }

    const glm::mat4 world = hit.actor.worldMatrix().native();
    std::uniform_real_distribution<float> unit{0.0F, 1.0F};
    std::vector<CarveStep> steps;
    InteriorStyle style{};
    if (breakChunk) {
        glm::vec3 centre{};
        glm::vec3 averageNormal{};
        for (const std::size_t i : cluster) {
            centre += damage.hits[i].point;
            averageNormal += damage.hits[i].normal;
        }
        centre /= static_cast<float>(cluster.size());
        averageNormal = glm::dot(averageNormal, averageNormal) > 1.0e-8F ? glm::normalize(averageNormal) : normal;
        const float low = std::max(settings.chunkRadiusMin, 0.01F);
        const float high = std::max(settings.chunkRadiusMax, low);
        const float radius = low + (high - low) * unit(state.random);
        // Centred a little inside the surface: the piece comes out as a
        // wedge, and on an edge or corner it takes the corner with it.
        const glm::vec3 inside = centre - averageNormal * (radius * 0.3F);
        const glm::vec3 radii{radius * (0.75F + 0.5F * unit(state.random)),
                              radius * (0.75F + 0.5F * unit(state.random)),
                              radius * (0.6F + 0.3F * unit(state.random))};
        // Few, strongly displaced faces: the angular fracture of concrete.
        CutterShape cutter = makeRockCutter(inside, -averageNormal, radii, 0, 0.38F, state.random());
        cutter.shade.assign(cutter.positions.size() / 3, settings.freshShade);
        // Shadowing already darkens a deep pit; keep the baked term light.
        style.occlusionDepth = radius * 0.8F;
        style.occlusionStrength = 0.25F;
        steps.push_back({std::move(cutter), style, averageNormal, centre});
    } else {
        const float radius = std::max(settings.holeRadius, 0.002F) * (0.75F + 0.5F * unit(state.random));
        const float channel = std::max(settings.holeDepth, 0.004F) * (0.8F + 0.4F * unit(state.random));
        const glm::vec3 into = glm::normalize(-normal * 0.6F + shot * 0.4F);
        const float spallDepth = channel * 0.3F;
        style.occlusionDepth = spallDepth;
        // One cutter: ragged spall cone narrowing into the bullet channel.
        steps.push_back({makeCraterCutter(point, into, radius, spallDepth, std::max(radius * 0.16F, 0.0025F),
                                          channel, std::max(radius * 0.4F, 0.004F),
                                          9 + static_cast<int>(unit(state.random) * 4.0F), 0.45F, settings.freshShade,
                                          settings.freshShade * 0.85F, settings.coreShade, state.random()),
                         style, normal, point});
        // Sometimes a flake breaks off the rim, making the outline jagged.
        if (unit(state.random) < 0.55F) {
            const glm::vec3 tangent = glm::normalize(
                std::abs(normal.y) < 0.9F ? glm::cross(normal, glm::vec3{0, 1, 0}) : glm::cross(normal, glm::vec3{1, 0, 0}));
            const glm::vec3 bitangent = glm::cross(normal, tangent);
            const float angle = unit(state.random) * 6.2831853F;
            const glm::vec3 at = point + (tangent * std::cos(angle) + bitangent * std::sin(angle)) *
                                             (radius * (0.75F + 0.3F * unit(state.random)));
            const float size = radius * (0.35F + 0.25F * unit(state.random));
            CutterShape flake = makeRockCutter(at, -normal, {size, size * 0.8F, size * 0.45F}, 0, 0.4F,
                                               state.random());
            flake.shade.assign(flake.positions.size() / 3, settings.freshShade);
            steps.push_back({std::move(flake), style, normal, point});
        }
    }

    if (swapMesh)
        hit.actor.setMesh(carvedMesh.soup);
    {
        // Immediate feedback; the geometry follows when the carve is done.
        const PBRMaterial surface = registry.get<MeshRendererComponent>(entity).material.pbr;
        if (breakChunk)
            spawnChips(scene, surface, point, normal, shot, settings.chipsPerHit * 3, 0.006F, 0.03F, 1.8F);
        else
            spawnChips(scene, surface, point, normal, shot, settings.chipsPerHit, 0.002F, 0.009F, 3.0F);
        emitImpactDust(scene, Vec3{point}, Vec3{normal}, Vec3{shot}, surface.baseColor,
                       settings.dust * (breakChunk ? 2.0F : 1.0F));
    }
    if (breakChunk) {
        // Forget the hits that make this chunk.
        std::vector<Hit> left;
        left.reserve(damage.hits.size());
        for (std::size_t i = 0; i < damage.hits.size(); ++i) {
            if (!std::ranges::binary_search(cluster, i))
                left.push_back(damage.hits[i]);
        }
        damage.hits = std::move(left);
    }
    // Keep only a bounded history per target.
    constexpr std::size_t MaxHitsPerTarget = 64;
    if (damage.hits.size() > MaxHitsPerTarget)
        damage.hits.erase(damage.hits.begin(),
                          damage.hits.begin() + static_cast<std::ptrdiff_t>(damage.hits.size() - MaxHitsPerTarget));

    auto job = std::make_shared<CarveJob>();
    job->steps = std::move(steps);
    job->world = world;
    job->breakChunk = breakChunk;
    job->point = point;
    job->normal = normal;
    job->shot = shot;
    job->settings = settings;
    carvedMesh.queued.push_back(std::move(job));
    result.carved = true;
    result.broke = breakChunk;
    pumpCarves(scene, state, hit.actor.id(), carvedMesh, settings.asynchronous);
    if (!settings.asynchronous && breakChunk && !state.debris.empty())
        result.debris = scene.findActor(state.debris.back().id);
    return result;
}

void update(Scene& scene, const float deltaTime, const ImpactSettings& settings) {
    Detail::updateStructures(scene, deltaTime);
    Detail::updateFragments(scene, deltaTime);
    const auto found = states().find(&scene);
    if (found == states().end())
        return;
    SceneState& state = found->second;
    for (Debris& piece : state.debris) {
        piece.age += std::max(deltaTime, 0.0F);
        ++piece.frames;
        // Commands sent before the PhysX body exists are dropped: launch the
        // piece once the physics step after its spawn has created it.
        if (!piece.kicked && piece.frames >= 3) {
            piece.kicked = true;
            if (Actor actor = scene.findActor(piece.id); actor.valid() && actor.hasRigidbody())
                actor.rigidbody().setVelocity(Vec3{piece.kick});
        }
    }
    for (auto& [target, carvedMesh] : state.carved)
        pumpCarves(scene, state, target, carvedMesh, settings.asynchronous);
    while (!state.debris.empty() &&
           (state.debris.front().age > settings.debrisLifetime || scene.find(state.debris.front().id) == nullptr))
        removeOldestDebris(scene, state);
    // Damage of destroyed targets.
    std::erase_if(state.damage, [&](const auto& entry) { return scene.find(entry.first) == nullptr; });
    std::erase_if(state.carved, [&](auto& entry) {
        if (scene.find(entry.first) != nullptr)
            return false;
        if (entry.second.running)
            entry.second.running->task.wait(); // the worker reads the job
        return true;
    });
}

void reset(const Scene& scene) {
    Detail::resetStructures(scene);
    Detail::resetFragments(scene);
    const auto found = states().find(&scene);
    if (found == states().end())
        return;
    for (auto& [target, carvedMesh] : found->second.carved) {
        static_cast<void>(target);
        if (carvedMesh.running)
            carvedMesh.running->task.wait();
    }
    states().erase(found);
}

} // namespace Engine::Destruction
