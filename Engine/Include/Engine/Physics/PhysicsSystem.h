#pragma once

#include "Engine/ECS/Actor.h"
#include "Engine/ECS/Registry.h"
#include "Engine/Math/Vec3.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace Engine {
class Scene;
class Mesh;

struct PhysicsDiagnostics final {
    double collisionCookingCpuMs{};
    std::uint64_t convexCookCount{}, triangleCookCount{}, actorCreations{};
    /** Convex shapes loaded from Mesh::cookedConvex (cooked on another thread). */
    std::uint64_t precookedConvexLoads{};
    /** Triangle meshes loaded from Mesh::cookedTriangles instead of cooked on the main thread. */
    std::uint64_t precookedTriangleLoads{};
};
struct RaycastHit final {
    Actor actor;
    Vec3 point;
    Vec3 normal;
    float distance{};
};

/** Runtime-only shot diagnostics; positions remain valid after a target is destroyed. */
struct BulletImpact final {
    Vec3 origin;
    Vec3 point;
    Vec3 normal;
    ObjectId target{NullObjectId};
};

/**
 * @brief NVIDIA PhysX-backed rigid-body simulation and scene queries.
 */
class PhysicsSystem final {
  public:
    explicit PhysicsSystem(Vec3 gravity = {0.0F, -9.81F, 0.0F}) noexcept // NOLINT g = 9.81
        : gravity_(gravity) {}

    [[nodiscard]] PhysicsDiagnostics diagnostics() const noexcept;

    /**
     * Cooks the convex hull of `mesh`'s vertices (scale 1) for
     * Mesh::cookedConvex. Thread-safe: meant for worker threads, so that
     * creating the body later only loads the result. Null on failure.
     */
    [[nodiscard]] static std::shared_ptr<const std::vector<std::uint8_t>> cookConvexHull(const Mesh& mesh);

    /**
     * Cooks `mesh` as a triangle mesh (scale 1, for static colliders) into
     * Mesh::cookedTriangles. Thread-safe. The mesh must already be clean
     * (no degenerate triangles, no duplicate vertices): terrain tiles are.
     * Null on failure.
     */
    [[nodiscard]] static std::shared_ptr<const std::vector<std::uint8_t>> cookTriangleMesh(const Mesh& mesh);

    /** Advances dynamic rigid bodies in a scene by one simulation step. */
    void update(Scene& scene, float deltaTime) const;

    /**
     * Presents dynamic bodies at `alpha` (0..1) between their poses before
     * and after the latest fixed step. Call after stepping, once per frame.
     */
    void interpolate(Scene& scene, float alpha) const;

    /** Discards the PhysX world so the next update builds a fresh simulation. */
    void reset() const noexcept;

    /**
     * When enabled, update() starts the PhysX step and returns without
     * waiting for it, so the simulation overlaps scripts and rendering. Its
     * results reach the ECS at the next update(), raycast() or synchronize();
     * until then interpolate() keeps presenting the last completed step.
     * Disabled by default: update() then returns with results applied.
     */
    void setPipelinedSimulation(bool enabled) noexcept {
        pipelined_ = enabled;
    }
    [[nodiscard]] bool pipelinedSimulation() const noexcept {
        return pipelined_;
    }
    /** Applies an in-flight pipelined step to the scene, if there is one. */
    void synchronize(Scene& scene) const;

    [[nodiscard]] Vec3 gravity() const noexcept {
        return gravity_;
    }
    void setGravity(Vec3 gravity) noexcept {
        gravity_ = gravity;
    }

    [[nodiscard]] std::optional<RaycastHit> raycast(Scene& scene, Vec3 origin, Vec3 direction,
                                                    float maxDistance = 1000.0F,
                                                    ObjectId ignoredActor = NullObjectId) const; // NOLINT

  private:
    /** Read-only query after update has synchronized the PhysX world. */
    [[nodiscard]] std::optional<RaycastHit> raycastPrepared(Scene& scene, Vec3 origin, Vec3 direction,
                                                            float maxDistance, ObjectId ignoredActor) const;
    struct BroadPhaseCache;
    void finishPendingStep(Scene& scene) const;

    Vec3 gravity_;
    bool pipelined_{};
    mutable std::shared_ptr<BroadPhaseCache> broadPhaseCache_;
};

/**
 * Scene-bound gameplay facade over the engine's PhysX system.
 *
 * It intentionally omits the Scene argument: a Scene owns exactly one
 * facade and therefore exactly one underlying physics world.
 */
class Physics final {
  public:
    explicit Physics(Scene& scene) noexcept : scene_(&scene) {}

    /** Allows hosts such as the editor to drive the same world used by scene queries. */
    [[nodiscard]] PhysicsSystem& system() noexcept {
        return system_;
    }
    [[nodiscard]] const PhysicsSystem& system() const noexcept {
        return system_;
    }

    [[nodiscard]] Vec3 gravity() const noexcept {
        return system_.gravity();
    }
    void setGravity(Vec3 gravity) noexcept {
        system_.setGravity(gravity);
    }

    /** Scene query; `ignoredActor` (e.g. the asking character) is skipped. Records no impact. */
    [[nodiscard]] std::optional<RaycastHit> raycast(Vec3 origin, Vec3 direction, float maxDistance = 1000.0F, // NOLINT
                                                    ObjectId ignoredActor = NullObjectId) const;

    /** Fires a hitscan shot and retains the most recent 128 surface impacts. */
    [[nodiscard]] std::optional<RaycastHit> shootRay(Vec3 origin, Vec3 direction, float maxDistance = 1000.0F,
                                                     ObjectId ignoredActor = NullObjectId); // NOLINT

    [[nodiscard]] std::span<const BulletImpact> bulletImpacts() const noexcept {
        return bulletImpacts_;
    }
    void clearBulletImpacts() noexcept {
        bulletImpacts_.clear();
    }

  private:
    friend class Application;
    friend class Scene;

    void update(float deltaTime) const;
    void interpolate(float alpha) const;
    void setPipelinedSimulation(bool enabled) noexcept {
        system_.setPipelinedSimulation(enabled);
    }
    void synchronize() const;
    void reset() noexcept {
        system_.reset();
        clearBulletImpacts();
    }

    Scene* scene_;
    PhysicsSystem system_{};
    std::vector<BulletImpact> bulletImpacts_;
};
} // namespace Engine
