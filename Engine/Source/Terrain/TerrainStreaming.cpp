#include "Engine/Terrain/TerrainStreaming.h"

#include "Engine/Core/TaskScheduler.h"
#include "Engine/ECS/Actor.h"
#include "Engine/ECS/Components/TerrainStreamerComponent.h"
#include "Engine/Physics/PhysicsSystem.h"
#include "Engine/Scene/Scene.h"
#include "Engine/Renderer/Geometry/Cube.h"
#include "Engine/Terrain/TerrainWorld.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Engine::TerrainStreaming {

struct SceneAccess final {
    static Registry& registry(Scene& scene) {
        return scene.registry();
    }
};

namespace {

std::optional<Vec3> g_focusOverride;

constexpr std::size_t LodCount = 6; // steps 1, 2, 4, 8, 16, 32

/** A tile being built on a worker. */
struct Job final {
    TaskHandle task;
    std::atomic<bool> done{false};
    std::shared_ptr<const Mesh> mesh;
    std::shared_ptr<const Mesh> collision;
    std::uint32_t lod{};
    bool wantsCollider{};
    bool failed{};
};

struct Tile final {
    Actor actor;
    bool resident{};
    std::uint32_t lod{};
    bool collider{};
    std::size_t triangles{};
    bool failed{};
    std::shared_ptr<Job> job;
    // Props (buildings) of this tile.
    std::vector<Actor> props;
    std::vector<TerrainWorld::Prop> pendingProps;
    std::uint32_t propCount{}; // props read from disk (created + pending)
    bool propsRead{};
    bool propColliders{};
};

} // namespace

struct Runtime final {
    TerrainWorld::Manifest manifest;
    bool manifestLoaded{};
    bool manifestFailed{};
    std::unordered_map<std::uint64_t, Tile> tiles;
    std::shared_ptr<const Mesh> boxMesh; // one unit cube with white vertices, shared by every prop
    Stats stats;
};

namespace {

[[nodiscard]] std::uint64_t tileKey(const std::uint32_t x, const std::uint32_t z) noexcept {
    return (static_cast<std::uint64_t>(x) << 32) | z;
}

/** Distance in the ground plane from a point to a tile's square (0 inside). */
[[nodiscard]] float distanceToTile(const TerrainWorld::Manifest& manifest, const std::uint32_t x, const std::uint32_t z,
                                   const Vec3& focus) noexcept {
    const Vec3 centre = manifest.tileCentre(x, z);
    const float half = manifest.tileSize * 0.5F;
    const float dx = std::max(std::abs(focus.x() - centre.x()) - half, 0.0F);
    const float dz = std::max(std::abs(focus.z() - centre.z()) - half, 0.0F);
    return std::hypot(dx, dz);
}

[[nodiscard]] std::uint32_t lodIndexFor(const TerrainStreamerComponent& streamer, const float distance) noexcept {
    for (std::size_t i = 0; i < streamer.lodDistances.size(); ++i)
        if (distance <= streamer.lodDistances[i])
            return static_cast<std::uint32_t>(i);
    return static_cast<std::uint32_t>(streamer.lodDistances.size());
}

void loadManifest(Runtime& runtime, const TerrainStreamerComponent& streamer, const Scene& scene) {
    if (runtime.manifestLoaded || runtime.manifestFailed || streamer.world.empty())
        return;
    std::vector<std::filesystem::path> candidates;
    if (streamer.world.is_absolute()) {
        candidates.push_back(streamer.world);
    } else {
        const auto root = scene.assetRoot();
        if (!root.empty()) {
            candidates.push_back(root / streamer.world);
            candidates.push_back(root.parent_path() / streamer.world);
        }
        candidates.push_back(streamer.world);
    }
    for (const auto& candidate : candidates) {
        if (auto manifest = TerrainWorld::loadManifest(candidate)) {
            runtime.manifest = std::move(*manifest);
            runtime.manifestLoaded = true;
            return;
        }
    }
    runtime.manifestFailed = true;
}

void startJob(Runtime& runtime, const TerrainStreamerComponent& streamer, Tile& tile, const std::uint32_t x,
              const std::uint32_t z, const std::uint32_t lod, const bool collider) {
    auto job = std::make_shared<Job>();
    job->lod = lod;
    job->wantsCollider = collider;
    const TerrainWorld::Manifest manifest = runtime.manifest;
    const float skirt = streamer.skirtDepth;
    const std::uint32_t colliderStep = std::max<std::uint32_t>(streamer.colliderStep, 1);
    job->task = TaskScheduler::global().schedule(
        [job, manifest, x, z, lod, collider, skirt, colliderStep] {
            auto data = TerrainWorld::readTile(manifest, x, z);
            if (!data) {
                job->failed = true;
                job->done.store(true, std::memory_order_release);
                return;
            }
            TerrainWorld::TileMeshOptions render;
            render.step = 1U << lod;
            render.skirtDepth = skirt;
            job->mesh = std::make_shared<const Mesh>(TerrainWorld::buildTileMesh(manifest, *data, x, z, render));
            if (collider) {
                TerrainWorld::TileMeshOptions collision;
                collision.step = colliderStep;
                Mesh collisionMesh = TerrainWorld::buildTileMesh(manifest, *data, x, z, collision);
                // Cook here, on the worker: the physics system then only loads it.
                collisionMesh.cookedTriangles = PhysicsSystem::cookTriangleMesh(collisionMesh);
                job->collision = std::make_shared<const Mesh>(std::move(collisionMesh));
            }
            job->done.store(true, std::memory_order_release);
        },
        TaskPriority::Low);
    tile.job = std::move(job);
}

void destroyProps(Scene& scene, Tile& tile) {
    for (const Actor& prop : tile.props)
        if (prop.valid())
            scene.destroy(prop);
    tile.props.clear();
    tile.pendingProps.clear();
    tile.propCount = 0;
    tile.propsRead = false;
    tile.propColliders = false;
}

struct Wanted final {
    std::uint32_t x{};
    std::uint32_t z{};
    float distance{};
    std::uint32_t lod{};
    bool collider{};
};

void updateStreamer(Scene& scene, const Entity entity, const Vec3& focus) {
    Registry& registry = SceneAccess::registry(scene);
    const TerrainStreamerComponent streamer = registry.get<TerrainStreamerComponent>(entity);
    if (!streamer.enabled)
        return;
    std::shared_ptr<Runtime> runtime = streamer.runtime;
    if (!runtime) {
        runtime = std::make_shared<Runtime>();
        registry.modify<TerrainStreamerComponent>(entity, [&](TerrainStreamerComponent& value) { value.runtime = runtime; });
    }
    loadManifest(*runtime, streamer, scene);
    if (!runtime->manifestLoaded)
        return;
    const TerrainWorld::Manifest& manifest = runtime->manifest;

    // 1. Which tiles should exist, at which detail.
    std::vector<Wanted> wanted;
    const float reach = streamer.loadRadius;
    const auto firstTile = [&](const float coordinate, const float worldSize) {
        return static_cast<int>(std::floor((coordinate - reach + worldSize * 0.5F) / manifest.tileSize));
    };
    const int minX = std::max(firstTile(focus.x(), manifest.worldWidth()), 0);
    const int maxX = std::min(firstTile(focus.x() + 2.0F * reach, manifest.worldWidth()), static_cast<int>(manifest.tilesX) - 1);
    const int minZ = std::max(firstTile(focus.z(), manifest.worldDepth()), 0);
    const int maxZ = std::min(firstTile(focus.z() + 2.0F * reach, manifest.worldDepth()), static_cast<int>(manifest.tilesZ) - 1);
    for (int z = minZ; z <= maxZ; ++z) {
        for (int x = minX; x <= maxX; ++x) {
            const auto ux = static_cast<std::uint32_t>(x);
            const auto uz = static_cast<std::uint32_t>(z);
            const float distance = distanceToTile(manifest, ux, uz, focus);
            const auto found = runtime->tiles.find(tileKey(ux, uz));
            const bool known = found != runtime->tiles.end() && found->second.resident;
            // A resident tile between loadRadius and loadRadius + unloadMargin is kept (step 2) but gets no new work.
            if (distance > reach)
                continue;
            Wanted item{ux, uz, distance, lodIndexFor(streamer, distance), distance <= streamer.colliderRadius};
            if (known) {
                // Hysteresis: only change detail once the camera is clearly past the threshold.
                const std::uint32_t current = found->second.lod;
                if (item.lod > current && lodIndexFor(streamer, distance / 1.08F) <= current)
                    item.lod = current;
                else if (item.lod < current && lodIndexFor(streamer, distance * 1.08F) >= current)
                    item.lod = current;
                if (found->second.collider && !item.collider && distance <= streamer.colliderRadius * 1.25F)
                    item.collider = true;
            }
            wanted.push_back(item);
        }
    }
    std::ranges::sort(wanted, {}, &Wanted::distance);

    // 2. Drop what is out of range.
    for (auto it = runtime->tiles.begin(); it != runtime->tiles.end();) {
        const auto x = static_cast<std::uint32_t>(it->first >> 32);
        const auto z = static_cast<std::uint32_t>(it->first & 0xFFFFFFFFU);
        const float distance = distanceToTile(manifest, x, z, focus);
        if (distance > streamer.loadRadius + streamer.unloadMargin) {
            destroyProps(scene, it->second);
            if (it->second.resident && it->second.actor.valid()) {
                scene.destroy(it->second.actor);
                ++runtime->stats.tilesDestroyed;
            }
            it = runtime->tiles.erase(it);
        } else {
            ++it;
        }
    }

    // 3. Start builds, nearest first.
    std::size_t inFlight = 0;
    for (const auto& [key, tile] : runtime->tiles)
        if (tile.job)
            ++inFlight;
    for (const Wanted& item : wanted) {
        if (inFlight >= streamer.maxJobs)
            break;
        Tile& tile = runtime->tiles[tileKey(item.x, item.z)];
        if (tile.job || tile.failed)
            continue;
        if (tile.resident && tile.lod == item.lod && tile.collider == item.collider)
            continue;
        startJob(*runtime, streamer, tile, item.x, item.z, item.lod, item.collider);
        ++inFlight;
    }

    // 4. Turn finished builds into entities.
    std::uint32_t applied = 0;
    for (const Wanted& item : wanted) {
        if (applied >= streamer.tilesPerFrame)
            break;
        const auto found = runtime->tiles.find(tileKey(item.x, item.z));
        if (found == runtime->tiles.end())
            continue;
        Tile& tile = found->second;
        if (!tile.job || !tile.job->done.load(std::memory_order_acquire))
            continue;
        const std::shared_ptr<Job> job = std::move(tile.job);
        tile.job.reset();
        if (job->failed || !job->mesh) {
            tile.failed = true; // a missing or damaged tile file: do not retry every frame
            continue;
        }
        if (job->lod != item.lod || job->wantsCollider != item.collider) {
            ++runtime->stats.tilesDiscarded; // the camera moved on; the next frame starts the right one
            continue;
        }
        const auto start = std::chrono::steady_clock::now();
        TerrainTileComponent marker;
        marker.tileX = item.x;
        marker.tileZ = item.z;
        marker.step = 1U << job->lod;
        marker.hasCollider = job->collision != nullptr;
        Actor actor = scene.createTerrainTile("Terrain Tile " + std::to_string(item.x) + "_" + std::to_string(item.z),
                                              job->mesh, job->collision, manifest.tileCentre(item.x, item.z), marker,
                                              job->lod >= streamer.shadowMinLod);
        if (tile.resident && tile.actor.valid())
            scene.destroy(tile.actor);
        else
            ++runtime->stats.tilesLoaded;
        tile.actor = actor;
        tile.resident = true;
        tile.lod = job->lod;
        tile.collider = marker.hasCollider;
        tile.triangles = job->mesh->indices.size() / 3;
        const float elapsed =
            std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
        runtime->stats.lastApplyMs = elapsed;
        runtime->stats.worstApplyMs = std::max(runtime->stats.worstApplyMs, elapsed);
        ++applied;
    }

    // 6. Props (buildings): read when their tile is close enough, created a few per frame, nearest tile first.
    if (streamer.propRadius > 0.0F) {
        if (!runtime->boxMesh) {
            Mesh box = Cube::createMesh();
            for (Vertex& vertex : box.vertices)
                vertex.color = {1.0F, 1.0F, 1.0F}; // the cube prefab has per-face colours; the albedo is the material's
            runtime->boxMesh = std::make_shared<const Mesh>(std::move(box));
        }
        std::uint32_t budget = streamer.propsPerFrame;
        for (const Wanted& item : wanted) {
            const auto found = runtime->tiles.find(tileKey(item.x, item.z));
            if (found == runtime->tiles.end() || !found->second.resident)
                continue;
            Tile& tile = found->second;
            if (item.distance > streamer.propRadius) {
                if (item.distance > streamer.propRadius * 1.1F && (tile.propsRead || !tile.props.empty()))
                    destroyProps(scene, tile);
                continue;
            }
            if (!tile.propsRead) {
                tile.pendingProps = TerrainWorld::readProps(manifest, item.x, item.z);
                tile.propCount = static_cast<std::uint32_t>(tile.pendingProps.size());
                tile.propsRead = true;
            }
            const bool collide = item.distance <= streamer.colliderRadius;
            while (budget > 0 && !tile.pendingProps.empty()) {
                const TerrainWorld::Prop prop = tile.pendingProps.back();
                tile.pendingProps.pop_back();
                TerrainTileComponent marker;
                marker.tileX = item.x;
                marker.tileZ = item.z;
                marker.hasCollider = collide;
                marker.prop = true;
                tile.props.push_back(scene.createTerrainProp(
                    "Building " + std::to_string(item.x) + "_" + std::to_string(item.z) + "_" +
                        std::to_string(tile.props.size()),
                    runtime->boxMesh, prop.colour, prop.position, prop.yaw, prop.size, collide, marker));
                --budget;
            }
            if (collide && !tile.propColliders && tile.pendingProps.empty()) {
                for (const Actor& prop : tile.props)
                    scene.addTerrainPropCollider(prop);
                tile.propColliders = true;
            }
            if (!collide && tile.propColliders && item.distance > streamer.colliderRadius * 1.25F)
                tile.propColliders = false; // (colliders stay until the props go; flag only gates re-adding)
        }
    }

    // 5. Builds of tiles that left the wanted set: free their slots.
    std::unordered_set<std::uint64_t> wantedKeys;
    for (const Wanted& item : wanted)
        wantedKeys.insert(tileKey(item.x, item.z));
    for (auto& [key, tile] : runtime->tiles) {
        if (tile.job && tile.job->done.load(std::memory_order_acquire) && !wantedKeys.contains(key)) {
            tile.job.reset();
            ++runtime->stats.tilesDiscarded;
        }
    }
}

} // namespace

void setFocus(const std::optional<Vec3>& focus) {
    g_focusOverride = focus;
}

void update(Scene& scene, const float deltaTime) {
    Registry& registry = SceneAccess::registry(scene);
    std::vector<Entity> streamers;
    registry.view<TerrainStreamerComponent>(
        [&](const Entity entity, const TerrainStreamerComponent&) { streamers.push_back(entity); });
    if (streamers.empty())
        return;

    // Diagnostics for headless runs (profiling, CI):
    //   GAMENGINE_TERRAIN_FLY=<m/s>   flies the primary camera diagonally across the world
    //   GAMENGINE_TERRAIN_STATS=1     prints streaming statistics once a second
    static const float flySpeed = [] {
        const char* value = std::getenv("GAMENGINE_TERRAIN_FLY");
        return value != nullptr ? static_cast<float>(std::atof(value)) : 0.0F;
    }();
    static const bool printStats = std::getenv("GAMENGINE_TERRAIN_STATS") != nullptr;
    static float flyTime = 0.0F;
    static float statsTimer = 0.0F;
    if (flySpeed > 0.0F) {
        if (Actor camera = scene.primaryCamera(); camera.valid()) {
            flyTime += deltaTime;
            const float travel = flySpeed * flyTime;
            // Start 100 m inside the NW corner; wrap so a long run keeps going.
            const float lap = 7000.0F;
            const float along = std::fmod(travel, lap);
            const float t = along <= lap * 0.5F ? along : lap - along;
            camera.setPosition({-1750.0F + t, 90.0F, -1750.0F + t * 0.6F});
            camera.setRotation({-8.0F, 0.0F, 0.0F});
        }
    }
    if (printStats) {
        statsTimer += deltaTime;
        if (statsTimer >= 1.0F) {
            statsTimer = 0.0F;
            const Stats s = stats(scene);
            std::fprintf(stderr,
                         "[terrain] resident=%zu colliders=%zu jobs=%zu loaded=%zu destroyed=%zu discarded=%zu "
                         "tris=%zu props=%zu(+%zu pending) apply=%.2fms worst=%.2fms\n",
                         s.residentTiles, s.collidingTiles, s.pendingJobs, s.tilesLoaded, s.tilesDestroyed,
                         s.tilesDiscarded, s.triangles, s.propEntities, s.propsPending, s.lastApplyMs,
                         s.worstApplyMs);
        }
    }
    Vec3 focus;
    if (g_focusOverride) {
        focus = *g_focusOverride;
    } else if (const auto camera = scene.primaryViewCamera()) {
        focus = camera->position();
    } else {
        return;
    }
    for (const Entity entity : streamers)
        updateStreamer(scene, entity, focus);
}

Stats stats(Scene& scene) {
    Stats total;
    Registry& registry = SceneAccess::registry(scene);
    registry.view<TerrainStreamerComponent>([&](const Entity, const TerrainStreamerComponent& streamer) {
        if (!streamer.runtime)
            return;
        const Runtime& runtime = *streamer.runtime;
        total.tilesLoaded += runtime.stats.tilesLoaded;
        total.tilesDestroyed += runtime.stats.tilesDestroyed;
        total.tilesDiscarded += runtime.stats.tilesDiscarded;
        total.lastApplyMs = std::max(total.lastApplyMs, runtime.stats.lastApplyMs);
        total.worstApplyMs = std::max(total.worstApplyMs, runtime.stats.worstApplyMs);
        for (const auto& [key, tile] : runtime.tiles) {
            if (tile.job)
                ++total.pendingJobs;
            total.propEntities += tile.props.size();
            total.propsPending += tile.pendingProps.size();
            if (!tile.resident)
                continue;
            ++total.residentTiles;
            total.collidingTiles += tile.collider ? 1U : 0U;
            total.triangles += tile.triangles;
        }
    });
    return total;
}

} // namespace Engine::TerrainStreaming
