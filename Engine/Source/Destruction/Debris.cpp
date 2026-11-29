// DebrisManager: pooled, instanced visual fragments with a lightweight particle simulation.

#include "Engine/Destruction/Debris.h"

#include "DestructionInternal.h"
#include "Engine/Core/Profiler.h"
#include "Engine/Destruction/MeshCarve.h"
#include "Engine/ECS/GameObject.h"
#include "Engine/Physics/PhysicsSystem.h"

#include <array>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace Engine::Destruction {
namespace Detail {

bool probeGround(Scene& scene, const glm::vec3& from, const ObjectId ignored, float& height, glm::vec3& normal) {
    const auto hit = scene.physics().raycast(Vec3{from + glm::vec3{0.0F, 0.05F, 0.0F}}, Vec3{0.0F, -1.0F, 0.0F},
                                             60.0F, ignored);
    if (!hit)
        return false;
    height = hit->point.y();
    glm::vec3 n = hit->normal.native();
    n = glm::dot(n, n) > 1.0e-8F ? glm::normalize(n) : glm::vec3{0.0F, 1.0F, 0.0F};
    if (n.y < 0.2F) // a wall below: treat as a floor at the hit height
        n = glm::vec3{0.0F, 1.0F, 0.0F};
    normal = n;
    return true;
}

} // namespace Detail

namespace {

constexpr std::array<std::size_t, 4> PoolSize{96, 96, 64, 48}; // rock, shard, splinter, flake
/**
 * Scale of a pooled fragment not in use. It stays where it last was (or
 * where its pool was created) instead of being parked far away: the
 * renderer fits its scene bounds, and with them the shadow clipmaps' depth
 * range and coarsest level, around every renderable, so a pool parked a
 * kilometre below the map made every shadow coarser and invalidated the
 * whole shadow cache when the bounds were refit.
 */
constexpr float HiddenScale = 1.0e-4F;

struct Fragment final {
    ObjectId id{NullObjectId};
    Detail::ParticleBody body;
    float life{};
    float size{};
    bool active{};
};

struct Pool final {
    std::vector<Fragment> fragments;
    std::size_t next{};
};

struct FragmentState final {
    std::array<Pool, 4> pools;
    std::mt19937 random{0xf4a9U};
    std::uint64_t probes{};
};

std::unordered_map<const Scene*, FragmentState>& fragmentStates() {
    static std::unordered_map<const Scene*, FragmentState> value;
    return value;
}

/** Closed mesh with flat normals from a triangle list (counter-clockwise outside). */
std::shared_ptr<Mesh> flatMesh(const std::vector<glm::vec3>& positions) {
    auto mesh = std::make_shared<Mesh>();
    for (std::size_t i = 0; i + 2 < positions.size(); i += 3) {
        const glm::vec3 cross = glm::cross(positions[i + 1] - positions[i], positions[i + 2] - positions[i]);
        if (glm::dot(cross, cross) < 1.0e-14F)
            continue;
        const glm::vec3 n = glm::normalize(cross);
        const glm::vec3 t =
            std::abs(n.y) < 0.9F ? glm::normalize(glm::cross(glm::vec3{0, 1, 0}, n)) : glm::vec3{1, 0, 0};
        for (std::size_t k = 0; k < 3; ++k) {
            Vertex vertex{};
            vertex.position = Vec3{positions[i + k]};
            vertex.normal = Vec3{n};
            vertex.color = Vec3{1.0F, 1.0F, 1.0F};
            vertex.tangent = Vec4{t.x, t.y, t.z, 1.0F};
            mesh->indices.push_back(static_cast<std::uint32_t>(mesh->vertices.size()));
            mesh->vertices.push_back(vertex);
        }
    }
    mesh->recalculateLocalBounds();
    return mesh;
}

/** A prism over a convex outline (counter-clockwise in xy) from z = -h to +h, optionally tapered at the top. */
std::vector<glm::vec3> prism(const std::vector<glm::vec2>& outline, const float halfHeight, const float taper) {
    std::vector<glm::vec3> triangles;
    const std::size_t n = outline.size();
    const auto top = [&](const glm::vec2& p) { return glm::vec3{p * taper, halfHeight}; };
    const auto bottom = [&](const glm::vec2& p) { return glm::vec3{p, -halfHeight}; };
    for (std::size_t i = 1; i + 1 < n; ++i) {
        triangles.insert(triangles.end(), {top(outline[0]), top(outline[i]), top(outline[i + 1])});
        triangles.insert(triangles.end(), {bottom(outline[0]), bottom(outline[i + 1]), bottom(outline[i])});
    }
    for (std::size_t i = 0; i < n; ++i) {
        const glm::vec2& a = outline[i];
        const glm::vec2& b = outline[(i + 1) % n];
        triangles.insert(triangles.end(), {bottom(a), bottom(b), top(b)});
        triangles.insert(triangles.end(), {bottom(a), top(b), top(a)});
    }
    return triangles;
}

/** Unit-size fragment mesh of each shape; every fragment of a pool shares it (instanced). */
std::shared_ptr<Mesh> shapeMesh(const DebrisShape shape) {
    switch (shape) {
    case DebrisShape::Rock: {
        const CutterShape rock = makeRockCutter({}, {0.0F, 0.0F, 1.0F}, {0.5F, 0.42F, 0.3F}, 0, 0.45F, 0xc41fU);
        return flatMesh(rock.positions);
    }
    case DebrisShape::Shard:
        // A thin, irregular triangle of glass.
        return flatMesh(prism({{-0.5F, -0.32F}, {0.5F, -0.12F}, {-0.08F, 0.5F}}, 0.03F, 1.0F));
    case DebrisShape::Splinter:
        // A long, thin sliver with pointed ends (along x).
        return flatMesh(prism({{-0.5F, 0.0F}, {-0.2F, -0.07F}, {0.3F, -0.05F}, {0.5F, 0.01F}, {0.15F, 0.06F},
                               {-0.25F, 0.05F}},
                              0.03F, 0.8F));
    case DebrisShape::Flake:
        // A small, slightly curled metal flake.
        return flatMesh(prism({{-0.5F, -0.35F}, {0.45F, -0.4F}, {0.5F, 0.3F}, {-0.4F, 0.38F}}, 0.015F, 0.92F));
    }
    return flatMesh({});
}

void hide(Scene& scene, Fragment& fragment, const glm::vec3& position) {
    fragment.active = false;
    if (Actor actor = scene.findActor(fragment.id); actor.valid())
        actor.modifyTransform([&](Transform& transform) {
            transform.position = Vec3{position};
            transform.scale = Vec3{HiddenScale, HiddenScale, HiddenScale};
        });
}

/** Creates a shape's pool once: one renderer append, then only transform and material updates. */
Pool& ensurePool(Scene& scene, FragmentState& state, const DebrisShape shape, const glm::vec3& where) {
    const auto index = static_cast<std::size_t>(shape);
    Pool& pool = state.pools[index];
    if (!pool.fragments.empty() && scene.find(pool.fragments.front().id) != nullptr)
        return pool;
    pool.fragments.clear();
    pool.next = 0;
    const std::shared_ptr<Mesh> mesh = shapeMesh(shape);
    constexpr std::array<const char*, 4> Names{"Rock", "Shard", "Splinter", "Flake"};
    Registry& registry = SceneAccess::registry(scene);
    for (std::size_t i = 0; i < PoolSize[index]; ++i) {
        const std::string name = std::string{"Destruction fragment "} + Names[index] + " " + std::to_string(i);
        Actor actor = scene.findActor(name);
        if (!actor.valid())
            actor = scene.createMesh(name, mesh);
        if (const Entity entity = scene.findEntity(actor.id());
            entity != NullEntity && registry.has<MeshRendererComponent>(entity))
            registry.modify<MeshRendererComponent>(entity, [](MeshRendererComponent& renderer) {
                renderer.castShadow = false; // tiny and fast: not worth a shadow page redraw
                renderer.shadowCacheMode = ShadowCacheMode::Dynamic;
                renderer.materialOverride = true;
            });
        Fragment fragment{.id = actor.id()};
        hide(scene, fragment, where);
        pool.fragments.push_back(fragment);
    }
    return pool;
}

} // namespace

void emitFragments(Scene& scene, const FragmentBurst& burst) {
    if (burst.count <= 0)
        return;
    GE_PROFILE_SCOPE("Destruction Fragments");
    FragmentState& state = fragmentStates()[&scene];
    Pool& pool = ensurePool(scene, state, burst.shape, burst.point.native());
    if (pool.fragments.empty())
        return;
    Registry& registry = SceneAccess::registry(scene);
    std::uniform_real_distribution<float> unit{0.0F, 1.0F};
    std::uniform_real_distribution<float> signedUnit{-1.0F, 1.0F};
    glm::vec3 normal = burst.normal.native();
    normal = glm::dot(normal, normal) > 1.0e-8F ? glm::normalize(normal) : glm::vec3{0.0F, 1.0F, 0.0F};
    glm::vec3 shot = burst.direction.native();
    shot = glm::dot(shot, shot) > 1.0e-8F ? glm::normalize(shot) : -normal;
    const glm::vec3 point = burst.point.native();
    // Reflected shot: fragments leave in a cone around the bounce direction.
    const glm::vec3 bounce = glm::normalize(shot - 2.0F * glm::dot(shot, normal) * normal + normal * 0.6F);
    float groundHeight = 0.0F;
    glm::vec3 groundNormal{0.0F, 1.0F, 0.0F};
    bool ground = false;
    if (burst.collide) {
        ++state.probes;
        // Start just off the surface on the hit side: the probe must not stop on the hit object's top.
        ground = Detail::probeGround(scene, point + normal * 0.05F, NullObjectId, groundHeight, groundNormal);
        if (ground && groundHeight > point.y + 0.02F)
            ground = false;
    }
    PBRMaterial material = burst.material;
    material.roughness = std::max(material.roughness, 0.6F);
    material.emissiveIntensity = 0.0F;
    const Color base = material.baseColor;
    for (int n = 0; n < burst.count; ++n) {
        Fragment& fragment = pool.fragments[pool.next];
        pool.next = (pool.next + 1) % pool.fragments.size();
        Actor actor = scene.findActor(fragment.id);
        if (!actor.valid())
            continue;
        glm::vec3 direction = bounce + glm::vec3{signedUnit(state.random), signedUnit(state.random),
                                                 signedUnit(state.random)} * 0.9F;
        if (glm::dot(direction, normal) < 0.15F)
            direction += normal * (0.15F - glm::dot(direction, normal));
        direction = glm::normalize(direction);
        const float size =
            burst.sizeMin + (std::max(burst.sizeMax, burst.sizeMin) - burst.sizeMin) * unit(state.random) * unit(state.random);
        Detail::ParticleBody& body = fragment.body;
        body = {};
        body.position = point + normal * (0.004F + size * 0.5F);
        body.velocity = direction * burst.speed * (0.45F + 0.8F * unit(state.random));
        body.rotation = glm::normalize(glm::quat{unit(state.random) + 0.1F, signedUnit(state.random),
                                                 signedUnit(state.random), signedUnit(state.random)});
        body.spin = glm::vec3{signedUnit(state.random), signedUnit(state.random), signedUnit(state.random)} * 25.0F;
        body.radius = size * 0.2F;
        body.hasGround = ground;
        body.groundHeight = groundHeight;
        body.groundNormal = groundNormal;
        fragment.size = size;
        fragment.life = burst.lifeMin + (std::max(burst.lifeMax, burst.lifeMin) - burst.lifeMin) * unit(state.random);
        fragment.active = true;
        // Per-fragment variation: pieces of one material do not all look alike.
        const float shade = 1.0F + burst.variation * signedUnit(state.random);
        material.baseColor = Color{std::clamp(base.r() * shade, 0.0F, 1.0F), std::clamp(base.g() * shade, 0.0F, 1.0F),
                                   std::clamp(base.b() * shade, 0.0F, 1.0F), base.a()};
        if (const Entity entity = scene.findEntity(fragment.id); entity != NullEntity)
            registry.modify<MeshRendererComponent>(
                entity, [&](MeshRendererComponent& renderer) { renderer.material.pbr = material; });
        const Vec3 euler = Detail::eulerDegrees(body.rotation);
        actor.modifyTransform([&](Transform& transform) {
            transform.scale = Vec3{size, size, size};
            transform.position = Vec3{body.position};
            transform.rotation = euler;
        });
    }
}

namespace {

/** Dust albedo: the material, lighter and greyer (pulverized). The billboards are lit by the sun and sky. */
Color dustColor(const Color& surface, const float opacity) {
    const glm::vec3 base{surface.r(), surface.g(), surface.b()};
    const glm::vec3 grey{0.62F, 0.6F, 0.57F};
    const glm::vec3 colour = glm::mix(base, grey, 0.45F);
    return Color{colour.x, colour.y, colour.z, std::clamp(opacity, 0.0F, 1.0F)};
}

glm::vec3 unitOr(const Vec3& value, const glm::vec3& fallback) {
    const glm::vec3 v = value.native();
    return glm::dot(v, v) > 1.0e-8F ? glm::normalize(v) : fallback;
}

} // namespace

float dustAmount(const DebrisShape shape) noexcept {
    switch (shape) {
    case DebrisShape::Rock:
        return 1.0F;
    case DebrisShape::Splinter:
        return 0.5F;
    case DebrisShape::Shard:
        return 0.2F;
    case DebrisShape::Flake:
        return 0.15F;
    }
    return 1.0F;
}

void emitImpactDust(Scene& scene, const Vec3& point, const Vec3& normal, const Vec3& shot, const Color& surface,
                    const float strength) {
    if (strength <= 0.01F)
        return;
    const glm::vec3 n = unitOr(normal, glm::vec3{0.0F, 1.0F, 0.0F});
    const glm::vec3 d = unitOr(shot, -n);
    // Out of the crater along the reflected shot, mostly along the normal.
    const glm::vec3 bounce = glm::normalize(d - 2.0F * glm::dot(d, n) * n + n * 1.5F);
    const glm::vec3 centre = bounce * (1.4F * std::sqrt(strength));
    const glm::vec3 spread{0.55F, 0.45F, 0.55F};
    Particles::ParticleBurst burst;
    burst.position = Vec3{point.native() + n * 0.04F};
    burst.minVelocity = Vec3{centre - spread};
    burst.maxVelocity = Vec3{centre + spread + glm::vec3{0.0F, 0.25F, 0.0F}};
    // Many small, faint puffs: the cloud's shape comes from how they spread,
    // not from one big sprite.
    burst.color = dustColor(surface, 0.22F * std::min(strength, 1.5F));
    burst.minLifeTime = 0.8F;
    burst.maxLifeTime = 2.4F;
    burst.minSize = 0.012F;
    burst.maxSize = 0.03F + 0.012F * std::min(strength, 2.0F);
    burst.count = static_cast<unsigned>(std::clamp(28.0F * strength, 6.0F, 72.0F));
    burst.spawnRadius = 0.035F;
    scene.emitParticleBurst(burst);
}

void emitBreakDust(Scene& scene, const Vec3& centre, const float size, const Color& surface, const float strength) {
    if (strength <= 0.01F)
        return;
    const float edge = std::clamp(size, 0.05F, 2.0F);
    Particles::ParticleBurst burst;
    burst.position = centre;
    burst.minVelocity = Vec3{-0.45F * edge - 0.2F, -0.1F, -0.45F * edge - 0.2F};
    burst.maxVelocity = Vec3{0.45F * edge + 0.2F, 0.35F + 0.3F * edge, 0.45F * edge + 0.2F};
    burst.color = dustColor(surface, 0.2F * std::min(strength, 1.0F));
    burst.minLifeTime = 1.6F;
    burst.maxLifeTime = 3.8F;
    burst.minSize = 0.025F * edge + 0.015F;
    burst.maxSize = 0.07F * edge + 0.03F;
    burst.count = static_cast<unsigned>(std::clamp(28.0F * edge * strength + 8.0F, 6.0F, 72.0F));
    burst.spawnRadius = 0.45F * edge;
    scene.emitParticleBurst(burst);
}

void emitBlastDust(Scene& scene, const Vec3& centre, const float radius) {
    const float r = std::clamp(radius, 0.5F, 30.0F);
    const Color colour = dustColor(Color{0.5F, 0.47F, 0.43F, 1.0F}, 0.26F);
    Particles::ParticleBurst core;
    core.position = centre;
    core.minVelocity = Vec3{-0.9F * r, 0.2F * r, -0.9F * r};
    core.maxVelocity = Vec3{0.9F * r, 1.1F * r, 0.9F * r};
    core.color = colour;
    core.minLifeTime = 3.0F;
    core.maxLifeTime = 7.0F;
    // Hundreds of fist- to football-sized puffs, not a few sprites as big as the blast.
    core.minSize = 0.025F * r;
    core.maxSize = 0.06F * r;
    core.count = static_cast<unsigned>(std::clamp(70.0F * r, 120.0F, 900.0F));
    core.spawnRadius = 0.3F * r;
    scene.emitParticleBurst(core);
    // Rolling out along the ground.
    Particles::ParticleBurst skirt = core;
    skirt.minVelocity = Vec3{-1.8F * r, 0.0F, -1.8F * r};
    skirt.maxVelocity = Vec3{1.8F * r, 0.25F * r, 1.8F * r};
    skirt.minSize = 0.02F * r;
    skirt.maxSize = 0.045F * r;
    skirt.count = static_cast<unsigned>(std::clamp(50.0F * r, 80.0F, 600.0F));
    skirt.spawnRadius = 0.2F * r;
    skirt.minLifeTime = 2.5F;
    skirt.maxLifeTime = 5.5F;
    scene.emitParticleBurst(skirt);
    // The fireball: a few big flipbook sprites that play the whole atlas, fire first and then the smoke.
    Particles::ParticleBurst fire;
    fire.position = centre;
    fire.color = Color{1.0F, 1.0F, 1.0F, 1.0F};
    fire.minVelocity = Vec3{-0.12F * r, 0.15F * r, -0.12F * r};
    fire.maxVelocity = Vec3{0.12F * r, 0.45F * r, 0.12F * r};
    fire.minLifeTime = 2.6F;
    fire.maxLifeTime = 3.4F;
    fire.minSize = 0.28F * r;
    fire.maxSize = 0.42F * r;
    fire.count = 4;
    fire.spawnRadius = 0.12F * r;
    fire.firstFrame = 0;
    fire.lastFrame = 24;
    scene.emitParticleBurst(fire);
}

FragmentStats fragmentStats(const Scene& scene) {
    FragmentStats stats;
    const auto found = fragmentStates().find(&scene);
    if (found == fragmentStates().end())
        return stats;
    for (const Pool& pool : found->second.pools) {
        stats.pooled += static_cast<int>(pool.fragments.size());
        for (const Fragment& fragment : pool.fragments)
            stats.active += fragment.active ? 1 : 0;
    }
    stats.probes = found->second.probes;
    return stats;
}

namespace Detail {

void updateFragments(Scene& scene, const float deltaTime) {
    const auto found = fragmentStates().find(&scene);
    if (found == fragmentStates().end())
        return;
    GE_PROFILE_SCOPE("Destruction Fragments Update");
    const float dt = std::clamp(deltaTime, 0.0F, 0.05F);
    for (Pool& pool : found->second.pools) {
        for (Fragment& fragment : pool.fragments) {
            if (!fragment.active)
                continue;
            fragment.life -= dt;
            if (fragment.life <= 0.0F) {
                hide(scene, fragment, fragment.body.position);
                continue;
            }
            const bool wasResting = fragment.body.resting;
            integrateParticle(fragment.body, dt, 0.3F, 0.5F, 0.4F);
            if (wasResting)
                continue; // nothing moves: no transform write
            Actor actor = scene.findActor(fragment.id);
            if (!actor.valid()) {
                fragment.active = false;
                continue;
            }
            const Vec3 euler = eulerDegrees(fragment.body.rotation);
            actor.modifyTransform([&](Transform& transform) {
                transform.position = Vec3{fragment.body.position};
                transform.rotation = euler;
            });
        }
    }
}

void resetFragments(const Scene& scene) {
    fragmentStates().erase(&scene);
}

} // namespace Detail
} // namespace Engine::Destruction
