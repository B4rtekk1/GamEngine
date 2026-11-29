#include "AIWorld.h"

#include "Engine/Core/TaskScheduler.h"
#include "Engine/ECS/Components/CharacterControllerComponent.h"
#include "Engine/ECS/Components/ColliderComponent.h"
#include "Engine/ECS/Components/RigidbodyComponent.h"
#include "Engine/Renderer/Geometry/Mesh.h"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace Engine::AI {

namespace {

std::uint32_t mix(std::uint32_t h, const float value) {
    h ^= std::bit_cast<std::uint32_t>(value) + 0x9E3779B9U + (h << 6U) + (h >> 2U);
    return h;
}

glm::vec3 toGlm(const Vec3& v) {
    return {v.x(), v.y(), v.z()};
}

/** Wedge used by RampCollider: 6 points, same as the physics cooking. */
void addRamp(NavGeometry& out, const glm::mat4& world, const glm::vec3& e) {
    const auto p = [&](const float x, const float y, const float z) {
        return glm::vec3(world * glm::vec4(x * e.x, y * e.y, z * e.z, 1.0F));
    };
    const glm::vec3 a = p(-1, -1, -1);
    const glm::vec3 b = p(1, -1, -1);
    const glm::vec3 c = p(1, 1, 1);
    const glm::vec3 d = p(-1, 1, 1);
    const glm::vec3 ee = p(1, -1, 1);
    const glm::vec3 f = p(-1, -1, 1);
    const bool mirrored = glm::determinant(glm::mat3(world)) < 0.0F;
    const auto tri = [&](const glm::vec3& x, const glm::vec3& y, const glm::vec3& z) {
        if (mirrored)
            out.addTriangle(x, z, y);
        else
            out.addTriangle(x, y, z);
    };
    tri(a, c, b); // slope
    tri(a, d, c);
    tri(a, b, ee); // bottom
    tri(a, ee, f);
    tri(f, ee, c); // back
    tri(f, c, d);
    tri(a, f, d); // left
    tri(b, c, ee); // right
}

/** Adds a mesh to the soup, orienting every triangle by the mesh's own vertex normals when it has them. */
void addOrientedMesh(NavGeometry& out, const glm::mat4& world, const Mesh& mesh) {
    const auto base = static_cast<std::uint32_t>(out.vertices.size());
    const std::size_t firstTriangle = out.triangleCount();
    out.vertices.reserve(out.vertices.size() + mesh.vertices.size());
    for (const Vertex& vertex : mesh.vertices)
        out.vertices.push_back(glm::vec3(world * glm::vec4(toGlm(vertex.position), 1.0F)));
    const bool mirrored = glm::determinant(glm::mat3(world)) < 0.0F;
    const std::size_t triangles = mesh.indices.size() / 3;
    out.indices.reserve(out.indices.size() + triangles * 3);
    for (std::size_t t = 0; t < triangles; ++t) {
        const std::uint32_t i0 = mesh.indices[t * 3];
        const std::uint32_t i1 = mesh.indices[t * 3 + 1];
        const std::uint32_t i2 = mesh.indices[t * 3 + 2];
        if (i0 >= mesh.vertices.size() || i1 >= mesh.vertices.size() || i2 >= mesh.vertices.size())
            continue;
        const glm::vec3 a = toGlm(mesh.vertices[i0].position);
        const glm::vec3 b = toGlm(mesh.vertices[i1].position);
        const glm::vec3 c = toGlm(mesh.vertices[i2].position);
        const glm::vec3 geometric = glm::cross(b - a, c - a);
        const glm::vec3 vertexNormal =
            toGlm(mesh.vertices[i0].normal) + toGlm(mesh.vertices[i1].normal) + toGlm(mesh.vertices[i2].normal);
        bool flip = false;
        if (glm::dot(vertexNormal, vertexNormal) > 0.25F && glm::dot(geometric, geometric) > 1e-12F)
            flip = glm::dot(geometric, vertexNormal) < 0.0F;
        if (mirrored)
            flip = !flip;
        out.indices.push_back(base + i0);
        out.indices.push_back(base + (flip ? i2 : i1));
        out.indices.push_back(base + (flip ? i1 : i2));
    }
    out.triangleAreas.resize(firstTriangle, 0);
    out.triangleAreas.resize(out.triangleCount(), 0);
}

void boundsOf(const NavGeometry& geometry, glm::vec3& lo, glm::vec3& hi) {
    lo = glm::vec3(std::numeric_limits<float>::max());
    hi = glm::vec3(std::numeric_limits<float>::lowest());
    for (const glm::vec3& v : geometry.vertices) {
        lo = glm::min(lo, v);
        hi = glm::max(hi, v);
    }
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Surface / geometry
// ---------------------------------------------------------------------------------------------

void AIWorld::syncSurface() {
    const NavMeshSurfaceComponent* found = nullptr;
    registry.view<NavMeshSurfaceComponent>([&](const Entity, NavMeshSurfaceComponent& s) {
        if (found == nullptr && s.enabled)
            found = &s;
    });
    NavMeshSurfaceComponent next = found != nullptr ? *found : NavMeshSurfaceComponent{};
    haveSurface = found != nullptr;
    const bool rebuild = nav == nullptr || !(next.settings == navSettings);
    surface = next;
    if (!rebuild)
        return;
    navSettings = next.settings;
    nav = std::make_unique<NavMesh>(navSettings);
    ++generation_;
    cover.clear();
    wanted_.clear();
    emptyTiles_.clear();
    dirtyTiles_.clear();
    coverQueue_.clear();
    linkIds_.clear();
    {
        const std::lock_guard lock(doneMutex_);
        done_.clear();
    }
    for (auto& [entity, entry] : geometry_)
        entry.stamp = 0;
    geoTilesDirty_ = true;
}

void AIWorld::markDirty(const glm::vec3& min, const glm::vec3& max) {
    if (nav == nullptr)
        return;
    const float margin = navSettings.agentRadius + 1.0F;
    const auto [x0, z0] = nav->tileAt(min.x - margin, min.z - margin);
    const auto [x1, z1] = nav->tileAt(max.x + margin, max.z + margin);
    // A huge entity (terrain) changing would dirty thousands of tiles; only rebuild what exists or is wanted.
    for (int tz = z0; tz <= z1; ++tz)
        for (int tx = x0; tx <= x1; ++tx) {
            const std::uint64_t key = tileKeyOf(tx, tz);
            if (nav->hasTile(tx, tz) || wanted_.contains(key) || jobs_.contains(key) || emptyTiles_.contains(key))
                dirtyTiles_.insert(key);
        }
}

void AIWorld::collectColliders(std::vector<Entity>& seen, bool& changed) {
    std::vector<Entity> candidates;
    registry.view<ColliderComponent, Transform>([&](const Entity entity, ColliderComponent& collider, Transform&) {
        if (collider.isTrigger)
            return;
        if (const auto* body = registry.tryGet<RigidbodyComponent>(entity); body != nullptr &&
                                                                          body->type != RigidbodyType::Static)
            return;
        if (registry.has<CharacterControllerComponent>(entity) || registry.has<AIAgentComponent>(entity) ||
            registry.has<AIPerceivableComponent>(entity))
            return;
        candidates.push_back(entity);
    });
    for (const Entity entity : candidates) {
        seen.push_back(entity);
        const ColliderComponent& collider = registry.get<ColliderComponent>(entity);
        const glm::mat4 world = registry.get<Transform>(entity).worldMatrix().native();
        const glm::mat4 shapeWorld = world * glm::translate(glm::mat4(1.0F), toGlm(collider.offset));

        const void* meshKey = nullptr;
        std::uint64_t revision = 0;
        std::uint32_t shapeHash = static_cast<std::uint32_t>(collider.shape.index()) + 1U;
        const MeshCollider* meshCollider = std::get_if<MeshCollider>(&collider.shape);
        if (meshCollider != nullptr) {
            if (!meshCollider->mesh)
                continue;
            meshKey = meshCollider->mesh.get();
            revision = meshCollider->mesh->geometryRevision;
        } else if (const auto* box = std::get_if<BoxCollider>(&collider.shape)) {
            for (const float v : {box->halfExtents.x(), box->halfExtents.y(), box->halfExtents.z()})
                shapeHash = mix(shapeHash, v);
        } else if (const auto* sphere = std::get_if<SphereCollider>(&collider.shape)) {
            shapeHash = mix(shapeHash, sphere->radius);
        } else if (const auto* capsule = std::get_if<CapsuleCollider>(&collider.shape)) {
            shapeHash = mix(mix(shapeHash, capsule->radius), capsule->height);
        } else if (const auto* ramp = std::get_if<RampCollider>(&collider.shape)) {
            for (const float v : {ramp->halfExtents.x(), ramp->halfExtents.y(), ramp->halfExtents.z()})
                shapeHash = mix(shapeHash, v);
        }

        GeometryEntry& entry = geometry_[entity];
        const bool unchanged = entry.stamp != 0 && entry.meshKey == meshKey && entry.revision == revision &&
                               entry.shapeHash == shapeHash &&
                               std::memcmp(&entry.world, &shapeWorld, sizeof(glm::mat4)) == 0;
        entry.stamp = geometryStamp_;
        if (unchanged)
            continue;

        const bool existed = entry.shapeHash != 0 || !entry.geometry.empty();
        const glm::vec3 oldMin = entry.boundsMin;
        const glm::vec3 oldMax = entry.boundsMax;
        entry.world = shapeWorld;
        entry.meshKey = meshKey;
        entry.revision = revision;
        entry.shapeHash = shapeHash;
        entry.geometry = NavGeometry{};
        if (meshCollider != nullptr) {
            addOrientedMesh(entry.geometry, shapeWorld, *meshCollider->mesh);
        } else if (const auto* box = std::get_if<BoxCollider>(&collider.shape)) {
            entry.geometry.addBox(shapeWorld, toGlm(box->halfExtents));
        } else if (const auto* sphere = std::get_if<SphereCollider>(&collider.shape)) {
            entry.geometry.addBox(shapeWorld, glm::vec3(sphere->radius));
        } else if (const auto* capsule = std::get_if<CapsuleCollider>(&collider.shape)) {
            entry.geometry.addBox(shapeWorld, {capsule->radius, capsule->height * 0.5F, capsule->radius});
        } else if (const auto* ramp = std::get_if<RampCollider>(&collider.shape)) {
            addRamp(entry.geometry, shapeWorld, toGlm(ramp->halfExtents));
        }
        if (entry.geometry.empty()) {
            entry.boundsMin = entry.boundsMax = glm::vec3(0.0F);
            continue;
        }
        boundsOf(entry.geometry, entry.boundsMin, entry.boundsMax);
        changed = true;
        if (haveGeometry_ && surface.trackChanges) {
            markDirty(entry.boundsMin, entry.boundsMax);
            if (existed)
                markDirty(oldMin, oldMax);
        }
    }
}

void AIWorld::scanGeometry() {
    ++geometryStamp_;
    std::vector<Entity> seen;
    bool changed = false;
    collectColliders(seen, changed);
    // Entries nobody touched this scan: the collider is gone (destroyed, turned dynamic, became a chunk).
    for (auto it = geometry_.begin(); it != geometry_.end();) {
        if (it->second.stamp != geometryStamp_) {
            if (haveGeometry_ && surface.trackChanges && !it->second.geometry.empty())
                markDirty(it->second.boundsMin, it->second.boundsMax);
            it = geometry_.erase(it);
            changed = true;
        } else {
            ++it;
        }
    }
    if (changed || !haveGeometry_) {
        geoTilesDirty_ = true;
        haveGeometry_ = !geometry_.empty();
        bool first = true;
        for (const auto& [entity, entry] : geometry_) {
            if (entry.geometry.empty())
                continue;
            geometryMin_ = first ? entry.boundsMin : glm::min(geometryMin_, entry.boundsMin);
            geometryMax_ = first ? entry.boundsMax : glm::max(geometryMax_, entry.boundsMax);
            first = false;
        }
    }
}

void AIWorld::rebuildGeometryTiles() {
    geoTiles_.clear();
    const float margin = navSettings.agentRadius + 1.0F;
    for (const auto& [entity, entry] : geometry_) {
        if (entry.geometry.empty())
            continue;
        const auto [x0, z0] = nav->tileAt(entry.boundsMin.x - margin, entry.boundsMin.z - margin);
        const auto [x1, z1] = nav->tileAt(entry.boundsMax.x + margin, entry.boundsMax.z + margin);
        const std::int64_t count = static_cast<std::int64_t>(x1 - x0 + 1) * static_cast<std::int64_t>(z1 - z0 + 1);
        if (count > 250000)
            continue; // a degenerate, world sized entity: ignore for tile selection
        for (int tz = z0; tz <= z1; ++tz)
            for (int tx = x0; tx <= x1; ++tx)
                geoTiles_.insert(tileKeyOf(tx, tz));
    }
    geoTilesDirty_ = false;
}

// ---------------------------------------------------------------------------------------------
// Tiles
// ---------------------------------------------------------------------------------------------

void AIWorld::collectAnchors(std::vector<glm::vec3>& anchors) const {
    for (const auto& [entity, agent] : agents)
        if (!agent->dead)
            anchors.push_back(agent->pos);
    for (const TargetInfo& target : targets)
        if (!target.agent)
            anchors.push_back(target.position);
}

void AIWorld::assembleTileGeometry(const int tx, const int tz, NavGeometry& out) const {
    const float size = navSettings.tileWorldSize();
    const float border = (std::ceil(navSettings.agentRadius / navSettings.cellSize) + 3.0F) * navSettings.cellSize;
    const glm::vec3 lo{static_cast<float>(tx) * size - border, -1e9F, static_cast<float>(tz) * size - border};
    const glm::vec3 hi{static_cast<float>(tx + 1) * size + border, 1e9F, static_cast<float>(tz + 1) * size + border};
    for (const auto& [entity, entry] : geometry_) {
        if (entry.geometry.empty() || entry.boundsMax.x < lo.x || entry.boundsMin.x > hi.x ||
            entry.boundsMax.z < lo.z || entry.boundsMin.z > hi.z)
            continue;
        const NavGeometry& source = entry.geometry;
        const std::size_t triangles = source.triangleCount();
        for (std::size_t t = 0; t < triangles; ++t) {
            const glm::vec3& a = source.vertices[source.indices[t * 3]];
            const glm::vec3& b = source.vertices[source.indices[t * 3 + 1]];
            const glm::vec3& c = source.vertices[source.indices[t * 3 + 2]];
            const float minX = std::min({a.x, b.x, c.x});
            const float maxX = std::max({a.x, b.x, c.x});
            const float minZ = std::min({a.z, b.z, c.z});
            const float maxZ = std::max({a.z, b.z, c.z});
            if (maxX < lo.x || minX > hi.x || maxZ < lo.z || minZ > hi.z)
                continue;
            out.addTriangle(a, b, c, t < source.triangleAreas.size() ? source.triangleAreas[t] : 0);
        }
    }
}

void AIWorld::startJob(const int tx, const int tz) {
    const std::uint64_t key = tileKeyOf(tx, tz);
    auto geometry = std::make_shared<NavGeometry>();
    assembleTileGeometry(tx, tz, *geometry);
    dirtyTiles_.erase(key);
    if (geometry->empty()) {
        // Nothing to walk on here (anymore).
        emptyTiles_.insert(key);
        if (nav->hasTile(tx, tz)) {
            nav->removeTile(tx, tz);
            cover.removeIn({static_cast<float>(tx) * navSettings.tileWorldSize(), -1e6F,
                            static_cast<float>(tz) * navSettings.tileWorldSize()},
                           {static_cast<float>(tx + 1) * navSettings.tileWorldSize(), 1e6F,
                            static_cast<float>(tz + 1) * navSettings.tileWorldSize()});
        }
        return;
    }
    jobs_.emplace(key, TileJob{generation_});
    const NavMeshSettings settings = navSettings;
    const std::vector<NavAreaBox> boxes = areaBoxes;
    const std::uint64_t generation = generation_;
    auto running = runningJobs_;
    running->fetch_add(1);
    // The world outlives its jobs: the destructor waits for `runningJobs_` to reach zero.
    static_cast<void>(TaskScheduler::global().schedule(
        [this, tx, tz, settings, geometry, boxes, generation, running] {
            NavTileData data = NavMesh::buildTile(settings, tx, tz, *geometry, boxes);
            {
                const std::lock_guard lock(doneMutex_);
                done_.emplace_back(std::move(data), generation);
            }
            running->fetch_sub(1);
        },
        TaskPriority::Low));
}

void AIWorld::commitTiles(const int maxCommits) {
    std::vector<std::pair<NavTileData, std::uint64_t>> batch;
    {
        const std::lock_guard lock(doneMutex_);
        const std::size_t take = std::min<std::size_t>(done_.size(), static_cast<std::size_t>(maxCommits));
        for (std::size_t i = 0; i < take; ++i)
            batch.push_back(std::move(done_[i]));
        done_.erase(done_.begin(), done_.begin() + static_cast<std::ptrdiff_t>(take));
    }
    for (auto& [data, generation] : batch) {
        const std::uint64_t key = tileKeyOf(data.tx, data.tz);
        jobs_.erase(key);
        if (generation != generation_ || nav == nullptr)
            continue;
        if (dirtyTiles_.contains(key))
            continue; // the world changed while the tile was being built: it will be built again
        const int tx = data.tx;
        const int tz = data.tz;
        if (data.polys.empty()) {
            nav->removeTile(tx, tz);
            emptyTiles_.insert(key);
        } else {
            emptyTiles_.erase(key);
            nav->setTile(std::move(data));
            ++builtCount_;
            if (surface.generateCover)
                coverQueue_.emplace_back(tx, tz);
        }
    }
}

void AIWorld::buildCoverForTile(const int tx, const int tz) {
    if (nav == nullptr || !nav->hasTile(tx, tz))
        return;
    const float size = navSettings.tileWorldSize();
    const glm::vec3 lo{static_cast<float>(tx) * size, -1e6F, static_cast<float>(tz) * size};
    const glm::vec3 hi{static_cast<float>(tx + 1) * size, 1e6F, static_cast<float>(tz + 1) * size};
    cover.removeIn(lo, hi);
    Physics& physics = scene.physics();
    const CoverMap::Probe probe = [&](const glm::vec3& from, const glm::vec3& to) {
        const glm::vec3 direction = to - from;
        const float length = glm::length(direction);
        if (length < 1e-4F)
            return false;
        const auto hit = physics.raycast(Vec3{from.x, from.y, from.z},
                                         Vec3{direction.x / length, direction.y / length, direction.z / length}, length);
        return hit.has_value() && hit->distance <= length + 0.01F;
    };
    cover.generate(*nav, lo, hi, probe);
}

void AIWorld::updateCover() {
    if (coverQueue_.empty() || nav == nullptr)
        return;
    const auto [tx, tz] = coverQueue_.front();
    coverQueue_.erase(coverQueue_.begin());
    buildCoverForTile(tx, tz);
}

void AIWorld::updateStreaming() {
    if (nav == nullptr || !haveGeometry_)
        return;
    if (geoTilesDirty_)
        rebuildGeometryTiles();
    const float size = navSettings.tileWorldSize();
    std::vector<glm::vec3> anchors;
    collectAnchors(anchors);

    // The tiles that should exist, nearest to an actor first.
    struct Want {
        int tx, tz;
        float distance;
    };
    std::vector<Want> want;
    std::unordered_set<std::uint64_t> keep;
    const auto consider = [&](const int tx, const int tz, const float distance) {
        const std::uint64_t key = tileKeyOf(tx, tz);
        if (!geoTiles_.contains(key))
            return;
        if (keep.insert(key).second)
            want.push_back({tx, tz, distance});
    };
    if (surface.coverage == NavMeshCoverage::WholeScene) {
        const auto [x0, z0] = nav->tileAt(geometryMin_.x, geometryMin_.z);
        const auto [x1, z1] = nav->tileAt(geometryMax_.x, geometryMax_.z);
        if (static_cast<std::int64_t>(x1 - x0 + 1) * (z1 - z0 + 1) <= 6000) {
            for (int tz = z0; tz <= z1; ++tz)
                for (int tx = x0; tx <= x1; ++tx) {
                    float nearest = 0.0F;
                    if (!anchors.empty()) {
                        nearest = 1e9F;
                        const glm::vec3 center{(static_cast<float>(tx) + 0.5F) * size, 0.0F,
                                               (static_cast<float>(tz) + 0.5F) * size};
                        for (const glm::vec3& a : anchors)
                            nearest = std::min(nearest, glm::distance(glm::vec2(a.x, a.z), glm::vec2(center.x, center.z)));
                    }
                    consider(tx, tz, nearest);
                }
        }
    } else {
        const float radius = std::max(surface.streamRadius, size);
        for (const glm::vec3& a : anchors) {
            const auto [x0, z0] = nav->tileAt(a.x - radius, a.z - radius);
            const auto [x1, z1] = nav->tileAt(a.x + radius, a.z + radius);
            for (int tz = z0; tz <= z1; ++tz)
                for (int tx = x0; tx <= x1; ++tx) {
                    const glm::vec2 center{(static_cast<float>(tx) + 0.5F) * size, (static_cast<float>(tz) + 0.5F) * size};
                    const float d = glm::distance(center, glm::vec2(a.x, a.z));
                    if (d <= radius + size * 0.71F)
                        consider(tx, tz, d);
                }
        }
        // The distance recorded is the first anchor's; refine to the nearest.
        for (Want& w : want) {
            const glm::vec2 center{(static_cast<float>(w.tx) + 0.5F) * size, (static_cast<float>(w.tz) + 0.5F) * size};
            float nearest = 1e9F;
            for (const glm::vec3& a : anchors)
                nearest = std::min(nearest, glm::distance(center, glm::vec2(a.x, a.z)));
            w.distance = nearest;
        }
    }
    wanted_ = keep;
    std::sort(want.begin(), want.end(), [](const Want& a, const Want& b) { return a.distance < b.distance; });

    // Start builds for missing or stale tiles.
    int running = runningJobs_->load();
    for (const Want& w : want) {
        if (running >= settings.maxTileJobs)
            break;
        const std::uint64_t key = tileKeyOf(w.tx, w.tz);
        if (jobs_.contains(key))
            continue;
        if ((nav->hasTile(w.tx, w.tz) || emptyTiles_.contains(key)) && !dirtyTiles_.contains(key))
            continue;
        startJob(w.tx, w.tz);
        if (jobs_.contains(key))
            ++running;
    }

    // Drop tiles that are far from everything (hysteresis: 1.3x the stream radius).
    if (surface.coverage == NavMeshCoverage::AroundActors && !anchors.empty()) {
        const float dropRadius = std::max(surface.streamRadius, size) * 1.3F + size;
        std::vector<std::pair<int, int>> drop;
        nav->forEachTile([&](const int tx, const int tz) {
            const glm::vec2 center{(static_cast<float>(tx) + 0.5F) * size, (static_cast<float>(tz) + 0.5F) * size};
            for (const glm::vec3& a : anchors)
                if (glm::distance(center, glm::vec2(a.x, a.z)) <= dropRadius)
                    return;
            drop.emplace_back(tx, tz);
        });
        for (const auto& [tx, tz] : drop) {
            nav->removeTile(tx, tz);
            cover.removeIn({static_cast<float>(tx) * size, -1e6F, static_cast<float>(tz) * size},
                           {static_cast<float>(tx + 1) * size, 1e6F, static_cast<float>(tz + 1) * size});
        }
    }
}

void AIWorld::syncLinks() {
    if (nav == nullptr)
        return;
    std::vector<Entity> seen;
    std::vector<std::pair<Entity, OffMeshLink>> wantedLinks;
    registry.view<NavMeshLinkComponent, Transform>([&](const Entity entity, NavMeshLinkComponent& link, Transform& t) {
        if (!link.enabled)
            return;
        const glm::mat4 world = t.worldMatrix().native();
        OffMeshLink l;
        l.start = glm::vec3(world * glm::vec4(toGlm(link.start), 1.0F));
        l.end = glm::vec3(world * glm::vec4(toGlm(link.end), 1.0F));
        l.radius = link.radius;
        l.bidirectional = link.bidirectional;
        l.kind = link.kind;
        wantedLinks.emplace_back(entity, l);
    });
    for (const auto& [entity, link] : wantedLinks) {
        seen.push_back(entity);
        const auto existing = linkIds_.find(entity);
        if (existing != linkIds_.end()) {
            const auto& current = nav->offMeshLinks();
            const auto it = std::find_if(current.begin(), current.end(),
                                         [&](const OffMeshLink& o) { return o.id == existing->second; });
            if (it != current.end() && it->start == link.start && it->end == link.end && it->radius == link.radius &&
                it->bidirectional == link.bidirectional && it->kind == link.kind)
                continue;
            nav->removeOffMeshLink(existing->second);
        }
        linkIds_[entity] = nav->addOffMeshLink(link);
    }
    for (auto it = linkIds_.begin(); it != linkIds_.end();) {
        if (std::find(seen.begin(), seen.end(), it->first) == seen.end()) {
            nav->removeOffMeshLink(it->second);
            it = linkIds_.erase(it);
        } else {
            ++it;
        }
    }
}

bool AIWorld::navReadyAround(const glm::vec3& position) const {
    if (nav == nullptr)
        return false;
    const auto [tx, tz] = nav->tileAt(position.x, position.z);
    return nav->hasTile(tx, tz);
}

void AIWorld::updateNavigation() {
    syncSurface();
    if (now >= nextGeometryScan_) {
        nextGeometryScan_ = now + settings.geometryScanInterval;
        scene.updateTransforms();
        scanGeometry();
        syncLinks();
    }
    if (now >= nextStreaming_) {
        nextStreaming_ = now + 0.2F;
        updateStreaming();
    }
    commitTiles(settings.tileCommitsPerFrame);
    updateCover();
    stats.navTiles = nav ? nav->tileCount() : 0;
    stats.navPolys = nav ? nav->polyCount() : 0;
    stats.tilesBuilding = jobs_.size();
    stats.tilesQueued = dirtyTiles_.size();
    stats.coverPoints = cover.size();
    stats.tilesBuilt = builtCount_;
}

void AIWorld::bakeAll() {
    syncSurface();
    scene.updateTransforms();
    scanGeometry();
    syncLinks();
    if (nav == nullptr || !haveGeometry_)
        return;
    rebuildGeometryTiles();
    // Wait for in-flight jobs first, then build the rest in parallel on the shared scheduler.
    while (runningJobs_->load() > 0)
        std::this_thread::yield();
    commitTiles(1 << 20);
    jobs_.clear();
    struct Job {
        int tx, tz;
        NavGeometry geometry;
        NavTileData result;
    };
    std::vector<Job> work;
    const auto [x0, z0] = nav->tileAt(geometryMin_.x, geometryMin_.z);
    const auto [x1, z1] = nav->tileAt(geometryMax_.x, geometryMax_.z);
    if (static_cast<std::int64_t>(x1 - x0 + 1) * (z1 - z0 + 1) > 20000)
        return;
    for (int tz = z0; tz <= z1; ++tz)
        for (int tx = x0; tx <= x1; ++tx) {
            if (!geoTiles_.contains(tileKeyOf(tx, tz)))
                continue;
            Job job{tx, tz, {}, {}};
            assembleTileGeometry(tx, tz, job.geometry);
            if (!job.geometry.empty())
                work.push_back(std::move(job));
        }
    const NavMeshSettings settings = navSettings;
    const std::vector<NavAreaBox> boxes = areaBoxes;
    auto tasks = TaskScheduler::global().parallelFor(work.size(), [&](const std::size_t i) {
        work[i].result = NavMesh::buildTile(settings, work[i].tx, work[i].tz, work[i].geometry, boxes);
    });
    for (const TaskHandle& task : tasks)
        task.wait();
    dirtyTiles_.clear();
    for (Job& job : work) {
        if (job.result.polys.empty()) {
            emptyTiles_.insert(tileKeyOf(job.tx, job.tz));
            continue;
        }
        nav->setTile(std::move(job.result));
        ++builtCount_;
        coverQueue_.emplace_back(job.tx, job.tz);
    }
    while (!coverQueue_.empty())
        updateCover();
    stats.navTiles = nav->tileCount();
    stats.navPolys = nav->polyCount();
    stats.coverPoints = cover.size();
    stats.tilesBuilt = builtCount_;
}

} // namespace Engine::AI
