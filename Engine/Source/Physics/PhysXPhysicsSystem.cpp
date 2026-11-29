#include "Engine/Core/Profiler.h"
#include "Engine/Core/TaskScheduler.h"
#include "Engine/Core/Transform.h"
#include "Engine/ECS/Components/CharacterControllerComponent.h"
#include "Engine/ECS/Components/ColliderComponent.h"
#include "Engine/ECS/Components/RigidbodyComponent.h"
#include "Engine/ECS/Components/RigidbodyRuntime.h"
#include "Engine/ECS/Components/TerrainGrassComponent.h"
#include "Engine/Physics/PhysicsSystem.h"
#include "Engine/Renderer/Geometry/Mesh.h"
#include "Engine/Scene/Scene.h"
#include "Engine/Scene/TransformSystem.h"

#include <PxPhysicsAPI.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cooking/PxCooking.h>
#include <cstdint>
#include <extensions/PxDefaultStreams.h>
#include <extensions/PxExtensionsAPI.h>
#include <extensions/PxRigidBodyExt.h>
#include <mutex>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Engine {
namespace {
constexpr float DegreesToRadians = 0.01745329251994329577F;
constexpr float RadiansToDegrees = 57.295779513082320876F;
constexpr float MinimumDimension = 1.0e-4F;
constexpr physx::PxU32 PhysXVersion = (static_cast<physx::PxU32>(PX_PHYSICS_VERSION_MAJOR) << 24U) +
                                      (static_cast<physx::PxU32>(PX_PHYSICS_VERSION_MINOR) << 16U) +
                                      (static_cast<physx::PxU32>(PX_PHYSICS_VERSION_BUGFIX) << 8U);

physx::PxVec3 toPhysX(const Vec3& value) noexcept {
    return {value.x(), value.y(), value.z()};
}

Vec3 fromPhysX(const physx::PxVec3& value) noexcept {
    return {value.x, value.y, value.z};
}

struct GrassSphere final {
    Entity entity{NullEntity};
    Vec3 center;
    Vec3 velocity;
    float radius{};
};

void trampleTerrainGrass(Registry& registry, const float deltaTime) {
    bool hasGrass = false;
    registry.view<Transform, TerrainGrassComponent>([&](Entity, const Transform&, const TerrainGrassComponent& grass) {
        hasGrass = hasGrass || !grass.instances.empty();
    });
    if (!hasGrass) {
        return;
    }
    std::vector<GrassSphere> spheres;
    registry.view<Transform, ColliderComponent>(
        [&](const Entity entity, const Transform&, const ColliderComponent& collider) {
            const Transform transform = TransformSystem::worldTransform(registry, entity);
            const glm::vec3 center = glm::vec3{transform.matrix().native() * glm::vec4{collider.offset.native(), 1.0F}};
            const float scale = std::max({
                std::abs(transform.scale.x()),
                std::abs(transform.scale.y()),
                std::abs(transform.scale.z()),
            });
            const RigidbodyState* state = registry.tryGet<RigidbodyState>(entity);
            const Vec3 velocity = state != nullptr ? state->linearVelocity : Vec3{};
            // Treat every collider as a conservative horizontal
            // interaction volume.  This keeps the inexpensive spatial
            // hash path while allowing the common player capsule,
            // boxes, ramps and mesh-backed props to affect grass.
            float localRadius = 0.0F;
            if (const auto* sphere = std::get_if<SphereCollider>(&collider.shape)) {
                localRadius = sphere->radius;
            } else if (const auto* capsule = std::get_if<CapsuleCollider>(&collider.shape)) {
                localRadius = std::max(capsule->radius, capsule->height * 0.5F);
            } else if (const auto* box = std::get_if<BoxCollider>(&collider.shape)) {
                localRadius = std::hypot(box->halfExtents.x(), box->halfExtents.z());
            } else if (const auto* ramp = std::get_if<RampCollider>(&collider.shape)) {
                localRadius = std::hypot(ramp->halfExtents.x(), ramp->halfExtents.z());
            } else if (const auto* mesh = std::get_if<MeshCollider>(&collider.shape)) {
                // MeshCollider has no cheap primitive bounds in this
                // system; use its transform scale as a conservative
                // contact radius until mesh overlap is GPU-driven.
                (void)mesh;
                localRadius = 0.5F;
            }
            if (localRadius <= 0.0F) {
                return;
            }
            spheres.push_back({entity, Vec3{center}, velocity, localRadius * scale});
        });
    if (spheres.empty()) {
        return;
    }
    std::vector<float> grassCoverage(spheres.size());

    std::vector<Entity> changedTerrains;
    registry.view<Transform, TerrainGrassComponent>(
        [&](const Entity entity, const Transform&, TerrainGrassComponent& grass) {
            if (grass.instances.empty()) {
                return;
            }
            const Transform terrainTransform = TransformSystem::worldTransform(registry, entity);
            grass.rebuildSpatialIndex();
            const glm::mat4 terrainMatrix = terrainTransform.matrix().native();
            const glm::mat4 inverseTerrain = glm::inverse(terrainMatrix);
            const float terrainScale =
                std::max(0.001F, std::min(std::abs(terrainTransform.scale.x()), std::abs(terrainTransform.scale.z())));
            bool changed = false;

            // Recover only blades which were previously pressed.  The
            // exponential response is stable at any fixed timestep and
            // makes a footprint soften naturally instead of remaining a
            // hard, permanent decal.
            constexpr float recoveryPerSecond = 0.75F;
            const float recovery = std::exp(-recoveryPerSecond * deltaTime);
            std::size_t recoveredCount = 0;
            for (const std::size_t index : grass.recoveringInstances) {
                if (index >= grass.instances.size()) {
                    continue;
                }
                auto& instance = grass.instances[index];
                instance.trampled *= recovery;
                if (instance.trampled <= 0.01F) {
                    instance.trampled = 0.0F;
                    if (index < grass.recoveringInstanceMarks.size()) {
                        grass.recoveringInstanceMarks[index] = 0;
                    }
                } else {
                    grass.recoveringInstances[recoveredCount++] = index;
                }
                grass.markInstanceDirty(index);
                changed = true;
            }
            grass.recoveringInstances.resize(recoveredCount);

            for (std::size_t sphereIndex = 0; sphereIndex < spheres.size(); ++sphereIndex) {
                const GrassSphere& sphere = spheres[sphereIndex];
                constexpr float grassReach = 0.45F;
                const Vec3 localCenter{glm::vec3{inverseTerrain * glm::vec4{sphere.center.native(), 1.0F}}};
                const float localRadius = (sphere.radius + grassReach) / terrainScale;
                const auto minimumX = static_cast<std::int32_t>(
                    std::floor((localCenter.x() - localRadius) / TerrainGrassComponent::SpatialCellSize));
                const auto maximumX = static_cast<std::int32_t>(
                    std::floor((localCenter.x() + localRadius) / TerrainGrassComponent::SpatialCellSize));
                const auto minimumZ = static_cast<std::int32_t>(
                    std::floor((localCenter.z() - localRadius) / TerrainGrassComponent::SpatialCellSize));
                const auto maximumZ = static_cast<std::int32_t>(
                    std::floor((localCenter.z() + localRadius) / TerrainGrassComponent::SpatialCellSize));
                const glm::vec3 localVelocity = glm::vec3{inverseTerrain * glm::vec4{sphere.velocity.native(), 0.0F}};
                const float localSpeed = std::hypot(localVelocity.x, localVelocity.z);
                for (std::int32_t cellX = minimumX; cellX <= maximumX; ++cellX) {
                    for (std::int32_t cellZ = minimumZ; cellZ <= maximumZ; ++cellZ) {
                        const auto cell = grass.spatialCells.find(TerrainGrassComponent::spatialKey(cellX, cellZ));
                        if (cell == grass.spatialCells.end()) {
                            continue;
                        }
                        for (const std::size_t index : cell->second) {
                            auto& instance = grass.instances[index];
                            const Vec3 worldPosition{
                                glm::vec3{terrainMatrix * glm::vec4{instance.position.native(), 1.0F}}};
                            const float influence = sphere.radius + grassReach;
                            const Vec3 delta = worldPosition - sphere.center;
                            const float horizontalDistance = std::hypot(delta.x(), delta.z());
                            // Project the spherical contact volume onto
                            // the terrain. This prevents objects high
                            // above the grass from creating a footprint.
                            const float footprintSquared = influence * influence - delta.y() * delta.y();
                            if (footprintSquared <= 0.0F) {
                                continue;
                            }
                            const float footprintRadius = std::sqrt(footprintSquared);
                            if (horizontalDistance >= footprintRadius) {
                                continue;
                            }
                            const float target =
                                std::clamp((1.0F - horizontalDistance / footprintRadius) * 1.35F, 0.0F, 1.0F);
                            grassCoverage[sphereIndex] += target;

                            float directionX =
                                localSpeed > 1.0e-4F ? localVelocity.x : instance.position.x() - localCenter.x();
                            float directionZ =
                                localSpeed > 1.0e-4F ? localVelocity.z : instance.position.z() - localCenter.z();
                            float directionLength = std::hypot(directionX, directionZ);
                            if (directionLength < 1.0e-4F) {
                                directionX = 1.0F;
                                directionZ = 0.0F;
                            } else {
                                directionX /= directionLength;
                                directionZ /= directionLength;
                            }
                            // Moving objects comb grass along their
                            // trajectory; stationary contacts retain a
                            // subtle radial response. Blend rather than
                            // snap to keep the trail visually stable.
                            const float blend = std::clamp(target * 1.5F, 0.2F, 1.0F);
                            directionX = instance.bendX * (1.0F - blend) + directionX * blend;
                            directionZ = instance.bendZ * (1.0F - blend) + directionZ * blend;
                            directionLength = std::hypot(directionX, directionZ);
                            if (directionLength > 1.0e-4F) {
                                instance.bendX = directionX / directionLength;
                                instance.bendZ = directionZ / directionLength;
                            }
                            instance.trampled = std::max(instance.trampled, target);
                            grass.markRecovering(index);
                            grass.markInstanceDirty(index);
                            changed = true;
                        }
                    }
                }
            }
            if (changed) {
                changedTerrains.push_back(entity);
            }
        });
    for (const Entity entity : changedTerrains) {
        registry.markChanged<TerrainGrassComponent>(entity);
    }

    // Grass applies rolling resistance only in the horizontal plane:
    // falling, jumping, and gravity must retain their normal response.
    constexpr float grassDragPerSecond = 1.2F;
    for (std::size_t i = 0; i < spheres.size(); ++i) {
        const float coverage = std::min(grassCoverage[i], 1.0F);
        if (coverage <= 0.0F || !registry.has<RigidbodyComponent>(spheres[i].entity)) {
            continue;
        }
        const RigidbodyState* state = registry.tryGet<RigidbodyState>(spheres[i].entity);
        if (state == nullptr) {
            continue;
        }
        const float damping = std::exp(-grassDragPerSecond * coverage * deltaTime);
        if (!registry.has<PhysicsCommandBuffer>(spheres[i].entity)) {
            registry.add<PhysicsCommandBuffer>(spheres[i].entity);
        }
        registry.modify<PhysicsCommandBuffer>(spheres[i].entity, [&](auto& commands) {
            Vec3 velocity = state->linearVelocity;
            velocity.setX(velocity.x() * damping);
            velocity.setZ(velocity.z() * damping);
            commands.linearVelocity = velocity;
            commands.angularVelocity = state->angularVelocity * damping;
        });
    }
}

Quat transformRotation(const Transform& transform) {
    return Quat::angleAxis(transform.rotation.x() * DegreesToRadians, {1.0F, 0.0F, 0.0F}) *
           Quat::angleAxis(transform.rotation.y() * DegreesToRadians, {0.0F, 1.0F, 0.0F}) *
           Quat::angleAxis(transform.rotation.z() * DegreesToRadians, {0.0F, 0.0F, 1.0F});
}

physx::PxQuat toPhysX(const Quat& value) noexcept {
    return {value.x(), value.y(), value.z(), value.w()};
}

Quat fromPhysX(const physx::PxQuat& value) noexcept {
    return Quat{value.w, value.x, value.y, value.z};
}

physx::PxTransform toPhysX(const Transform& transform) {
    return {toPhysX(transform.position), toPhysX(transformRotation(transform))};
}

Vec3 eulerDegrees(const Quat& rotation) {
    const Vec3 axisX = rotation * Vec3{1.0F, 0.0F, 0.0F};
    const Vec3 axisY = rotation * Vec3{0.0F, 1.0F, 0.0F};
    const Vec3 axisZ = rotation * Vec3{0.0F, 0.0F, 1.0F};
    const float y = std::asin(std::clamp(axisZ.x(), -1.0F, 1.0F)); // NOLINT
    const float cosY = std::cos(y);
    const float x = std::abs(cosY) > 1.0e-5F // NOLINT
                        ? std::atan2(-axisZ.y(), axisZ.z())
                        : std::atan2(axisY.z(), axisY.y());
    const float z = std::abs(cosY) > 1.0e-5F // NOLINT
                        ? std::atan2(-axisY.x(), axisX.x())
                        : 0.0F;
    return {x * RadiansToDegrees, y * RadiansToDegrees, z * RadiansToDegrees};
}

Vec3 absoluteScale(const Transform& transform) noexcept {
    return {std::max(std::abs(transform.scale.x()), MinimumDimension),
            std::max(std::abs(transform.scale.y()), MinimumDimension),
            std::max(std::abs(transform.scale.z()), MinimumDimension)};
}

bool same(const Vec3& lhs, const Vec3& rhs) noexcept {
    constexpr float epsilon = 1.0e-4F;
    return std::abs(lhs.x() - rhs.x()) <= epsilon && std::abs(lhs.y() - rhs.y()) <= epsilon &&
           std::abs(lhs.z() - rhs.z()) <= epsilon;
}

bool samePose(const Transform& lhs, const Transform& rhs) noexcept {
    return same(lhs.position, rhs.position) && same(lhs.rotation, rhs.rotation);
}

bool nonZero(const Vec3& value) noexcept {
    return value.x() != 0.0F || value.y() != 0.0F || value.z() != 0.0F;
}

/** Entities with a character controller get a PhysX CCT instead of a rigid actor. */
bool needsRigidActor(const Registry& owner, const Entity entity) {
    return (owner.has<ColliderComponent>(entity) || owner.has<RigidbodyComponent>(entity)) &&
           !owner.has<CharacterControllerComponent>(entity);
}

physx::PxExtendedVec3 toExtended(const Vec3& value) noexcept {
    return {value.x(), value.y(), value.z()};
}

Vec3 fromExtended(const physx::PxExtendedVec3& value) noexcept {
    return {static_cast<float>(value.x), static_cast<float>(value.y), static_cast<float>(value.z)};
}

/** Clamps authored capsule settings into a range PhysX accepts. */
CharacterControllerComponent sanitizeCharacter(CharacterControllerComponent config) noexcept {
    constexpr float MinimumRadius = 0.05F;
    constexpr float MinimumCylinder = 0.01F;
    config.radius = std::max(config.radius, MinimumRadius);
    config.height = std::max(config.height, 2.0F * config.radius + MinimumCylinder);
    config.crouchHeight = std::clamp(config.crouchHeight, 2.0F * config.radius + MinimumCylinder, config.height);
    config.skinWidth = std::clamp(config.skinWidth, 0.001F, config.radius * 0.5F);
    config.stepOffset = std::clamp(config.stepOffset, 0.0F, config.crouchHeight * 0.5F);
    config.slopeLimit = std::clamp(config.slopeLimit, 0.0F, 89.0F);
    config.pushForce = std::max(config.pushForce, 0.0F);
    return config;
}

/** PhysX capsule height excludes both hemispheres. */
float cylinderHeight(const float totalHeight, const float radius) noexcept {
    return std::max(totalHeight - 2.0F * radius, 0.01F);
}

/** Character controllers walk through trigger volumes and skip one ignored actor. */
class CharacterQueryFilter final : public physx::PxQueryFilterCallback {
  public:
    const physx::PxRigidActor* ignored{};

    physx::PxQueryHitType::Enum preFilter(const physx::PxFilterData&, const physx::PxShape* shape,
                                          const physx::PxRigidActor* actor, physx::PxHitFlags&) override {
        if (actor == ignored || shape == nullptr ||
            shape->getFlags().isSet(physx::PxShapeFlag::eTRIGGER_SHAPE))
            return physx::PxQueryHitType::eNONE;
        return physx::PxQueryHitType::eBLOCK;
    }
    physx::PxQueryHitType::Enum postFilter(const physx::PxFilterData&, const physx::PxQueryHit&,
                                           const physx::PxShape*, const physx::PxRigidActor*) override {
        return physx::PxQueryHitType::eBLOCK;
    }
};

/** Pushes dynamic bodies a character walks into and records the ground normal. */
class CharacterHitReport final : public physx::PxUserControllerHitReport {
  public:
    float pushForce{};
    float deltaTime{};
    // Most upward-facing surface touched during the current step.
    physx::PxVec3 groundNormal{0.0F, 1.0F, 0.0F};
    bool touchedGround{};

    void beginStep(const float force, const float stepTime) noexcept {
        pushForce = force;
        deltaTime = stepTime;
        groundNormal = {0.0F, 1.0F, 0.0F};
        touchedGround = false;
    }

    void onShapeHit(const physx::PxControllerShapeHit& hit) override {
        if (hit.worldNormal.y > 0.0F && (!touchedGround || hit.worldNormal.y > groundNormal.y)) {
            groundNormal = hit.worldNormal;
            touchedGround = true;
        }
        if (pushForce <= 0.0F || hit.actor == nullptr)
            return;
        auto* body = hit.actor->is<physx::PxRigidDynamic>();
        if (body == nullptr || body->getRigidBodyFlags().isSet(physx::PxRigidBodyFlag::eKINEMATIC))
            return;
        // Standing on a crate must not shove it sideways.
        if (hit.dir.y < -0.5F)
            return;
        physx::PxVec3 direction{hit.dir.x, 0.0F, hit.dir.z};
        if (direction.magnitudeSquared() < 1.0e-6F)
            return;
        direction.normalize();
        const physx::PxVec3 point{static_cast<float>(hit.worldPos.x), static_cast<float>(hit.worldPos.y),
                                  static_cast<float>(hit.worldPos.z)};
        physx::PxRigidBodyExt::addForceAtPos(*body, direction * (pushForce * deltaTime), point,
                                             physx::PxForceMode::eIMPULSE);
    }
    void onControllerHit(const physx::PxControllersHit&) override {}
    void onObstacleHit(const physx::PxControllerObstacleHit&) override {}
};

physx::PxFilterFlags simulationFilter(physx::PxFilterObjectAttributes attributes0, physx::PxFilterData filter0,
                                      physx::PxFilterObjectAttributes attributes1, physx::PxFilterData filter1,
                                      physx::PxPairFlags& pairFlags, const void* constantBlock,
                                      physx::PxU32 constantBlockSize) {
    const auto result = physx::PxDefaultSimulationFilterShader(attributes0, filter0, attributes1, filter1, pairFlags,
                                                               constantBlock, constantBlockSize);
    if (!physx::PxFilterObjectIsTrigger(attributes0) && !physx::PxFilterObjectIsTrigger(attributes1))
        pairFlags |= physx::PxPairFlag::eDETECT_CCD_CONTACT;
    return result;
}

/** Bridges PhysX task submission into the engine-wide CPU pool. */
class PhysicsDispatcher final : public physx::PxCpuDispatcher {
  public:
    explicit PhysicsDispatcher(TaskScheduler& scheduler) : scheduler_(scheduler) {}

    void submitTask(physx::PxBaseTask& task) override {
        static_cast<void>(scheduler_.schedule(
            [&task] {
                try {
                    task.run();
                } catch (...) {
                    task.release();
                    throw;
                }
                task.release();
            },
            TaskPriority::High));
    }

    [[nodiscard]] physx::PxU32 getWorkerCount() const override {
        return static_cast<physx::PxU32>(scheduler_.worker_count());
    }

  private:
    TaskScheduler& scheduler_;
};
} // namespace

struct PhysXContext final {
    physx::PxDefaultAllocator allocator;
    physx::PxDefaultErrorCallback errorCallback;
    physx::PxFoundation* foundation{};
    physx::PxPhysics* physics{};

    PhysXContext() {
        foundation = PxCreateFoundation(PhysXVersion, allocator, errorCallback);
        if (foundation == nullptr)
            throw std::runtime_error("PxCreateFoundation failed");
        physx::PxTolerancesScale scale;
        scale.length = 1.0F;
        scale.speed = 9.81F;
        physics = PxCreatePhysics(PhysXVersion, *foundation, scale, true, nullptr);
        if (physics == nullptr) {
            foundation->release();
            foundation = nullptr;
            throw std::runtime_error("PxCreatePhysics failed");
        }
        if (!PxInitExtensions(*physics, nullptr)) {
            physics->release();
            foundation->release();
            physics = nullptr;
            foundation = nullptr;
            throw std::runtime_error("PxInitExtensions failed");
        }
    }
    ~PhysXContext() {
        if (physics != nullptr) {
            PxCloseExtensions();
            physics->release();
        }
        if (foundation != nullptr)
            foundation->release();
    }
};

[[nodiscard]] std::shared_ptr<PhysXContext> processPhysXContext() {
    static std::mutex mutex;
    static std::weak_ptr<PhysXContext> context;
    std::scoped_lock lock{mutex};
    auto shared = context.lock();
    if (!shared) {
        shared = std::make_shared<PhysXContext>();
        context = shared;
    }
    return shared;
}

std::shared_ptr<const std::vector<std::uint8_t>> PhysicsSystem::cookConvexHull(const Mesh& mesh) {
    using namespace physx;
    if (mesh.vertices.size() < 4)
        return nullptr;
    // Keeps the foundation alive while cooking; cooking itself is stateless.
    const std::shared_ptr<PhysXContext> context = processPhysXContext();
    PxTolerancesScale scale;
    scale.length = 1.0F;
    scale.speed = 9.81F; // NOLINT g=9.81
    PxCookingParams parameters{scale};
    parameters.meshPreprocessParams |= PxMeshPreprocessingFlag::eWELD_VERTICES;
    parameters.meshWeldTolerance = 1.0e-4F; // NOLINT
    std::vector<PxVec3> points;
    points.reserve(mesh.vertices.size());
    for (const Vertex& vertex : mesh.vertices)
        points.emplace_back(vertex.position.x(), vertex.position.y(), vertex.position.z());
    PxConvexMeshDesc description;
    description.points.count = static_cast<PxU32>(points.size());
    description.points.stride = sizeof(PxVec3);
    description.points.data = points.data();
    description.flags = PxConvexFlag::eCOMPUTE_CONVEX;
    description.vertexLimit = 255; // NOLINT uint8_t
    PxDefaultMemoryOutputStream output;
    if (!PxCookConvexMesh(parameters, description, output))
        return nullptr;
    return std::make_shared<const std::vector<std::uint8_t>>(output.getData(), output.getData() + output.getSize());
}

std::shared_ptr<const std::vector<std::uint8_t>> PhysicsSystem::cookTriangleMesh(const Mesh& mesh) {
    using namespace physx;
    if (mesh.vertices.empty() || mesh.indices.size() < 3)
        return nullptr;
    const std::shared_ptr<PhysXContext> context = processPhysXContext();
    PxTolerancesScale scale;
    scale.length = 1.0F;
    scale.speed = 9.81F; // NOLINT g=9.81
    PxCookingParams parameters{scale};
    // The caller guarantees a clean mesh: skip PhysX's validation pass.
    parameters.meshPreprocessParams |= PxMeshPreprocessingFlag::eDISABLE_CLEAN_MESH;
    std::vector<PxVec3> points;
    points.reserve(mesh.vertices.size());
    for (const Vertex& vertex : mesh.vertices)
        points.emplace_back(vertex.position.x(), vertex.position.y(), vertex.position.z());
    PxTriangleMeshDesc description;
    description.points.count = static_cast<PxU32>(points.size());
    description.points.stride = sizeof(PxVec3);
    description.points.data = points.data();
    description.triangles.count = static_cast<PxU32>(mesh.indices.size() / 3);
    description.triangles.stride = sizeof(std::uint32_t) * 3;
    description.triangles.data = mesh.indices.data();
    PxDefaultMemoryOutputStream output;
    if (!PxCookTriangleMesh(parameters, description, output))
        return nullptr;
    return std::make_shared<const std::vector<std::uint8_t>>(output.getData(), output.getData() + output.getSize());
}

struct PhysicsSystem::BroadPhaseCache final {
    mutable PhysicsDiagnostics diagnostics;
    struct ActorRecord final {
        physx::PxRigidActor* actor{};
        Transform lastTransform{};
        RigidbodyType bodyType{RigidbodyType::Static};
        std::uint64_t scaleWorldRevision{};
        std::uint64_t poseWorldRevision{};
        Vec3 lastLinearVelocity;
        Vec3 lastAngularVelocity;
        // Dynamic poses around the latest fixed step, for render interpolation.
        physx::PxTransform previousPose{physx::PxIdentity};
        physx::PxTransform currentPose{physx::PxIdentity};
        bool hasStepPoses{};
        // Pose before an in-flight pipelined step. It becomes previousPose
        // only when that step's results are fetched, so interpolation keeps
        // using the last completed pair while PhysX simulates.
        physx::PxTransform pendingPreviousPose{physx::PxIdentity};
        // A resting body's pose was already presented for this step.
        bool restPosePresented{};
    };

    struct CookedMeshKey final {
        const Mesh* mesh{};
        std::uint64_t revision{};
        Vec3 scale{};

        [[nodiscard]] bool operator==(const CookedMeshKey& other) const noexcept {
            return mesh == other.mesh && revision == other.revision && scale.x() == other.scale.x() &&
                   scale.y() == other.scale.y() && scale.z() == other.scale.z();
        }
    };

    struct CookedMeshKeyHash final {
        [[nodiscard]] std::size_t operator()(const CookedMeshKey& key) const noexcept {
            const auto combine = [](std::size_t seed, const std::size_t value) {
                return seed ^ (value + 0x9e3779b9U + (seed << 6U) + (seed >> 2U));
            };
            std::size_t result = std::hash<const Mesh*>{}(key.mesh);
            result = combine(result, std::hash<std::uint64_t>{}(key.revision));
            result = combine(result, std::hash<float>{}(key.scale.x()));
            result = combine(result, std::hash<float>{}(key.scale.y()));
            return combine(result, std::hash<float>{}(key.scale.z()));
        }
    };

    std::shared_ptr<PhysXContext> context;
    physx::PxCookingParams cookingParameters{physx::PxTolerancesScale{}};
    std::unique_ptr<PhysicsDispatcher> dispatcher;
    physx::PxScene* physicsScene{};
    // A pipelined step has been started with simulate() but not fetched.
    bool simulationPending{};
    float pendingDeltaTime{};
    Registry* registry{};
    std::uint64_t structuralRevision{};
    std::uint64_t colliderRevision{};
    std::uint64_t rigidbodyRevision{};
    std::uint64_t observedTransformRevision{};
    std::uint64_t observedCommandRevision{};
    bool forcePosePush{};
    std::unordered_map<Entity, ActorRecord> actors;
    std::vector<Entity> scaleChanged;
    std::unordered_map<CookedMeshKey, physx::PxConvexMesh*, CookedMeshKeyHash> convexMeshes;
    std::unordered_map<CookedMeshKey, physx::PxTriangleMesh*, CookedMeshKeyHash> triangleMeshes;
    std::unordered_map<CookedMeshKey, std::weak_ptr<const Mesh>, CookedMeshKeyHash> meshSources;

    struct ControllerRecord final {
        physx::PxController* controller{};
        CharacterControllerComponent config{};
        float verticalSpeed{};
        float airTime{};
        bool grounded{};
        bool crouched{};
        // Foot positions around the latest fixed step, for render interpolation.
        Vec3 previousFoot;
        Vec3 currentFoot;
        // Last foot position written into Transform; any other value is a teleport.
        Vec3 presentedFoot;
    };
    physx::PxControllerManager* controllerManager{};
    physx::PxMaterial* controllerMaterial{};
    std::unordered_map<Entity, ControllerRecord> controllers;
    CharacterHitReport characterHits;
    CharacterQueryFilter characterFilter;

    BroadPhaseCache() {
        using namespace physx;
        PxTolerancesScale scale;
        scale.length = 1.0F;
        scale.speed = 9.81F; // NOLINT g=9.81
        context = processPhysXContext();

        cookingParameters = PxCookingParams{scale};
        cookingParameters.meshPreprocessParams |= PxMeshPreprocessingFlag::eWELD_VERTICES;
        cookingParameters.meshWeldTolerance = 1.0e-4F; // NOLINT

        dispatcher = std::make_unique<PhysicsDispatcher>(TaskScheduler::global());

        PxSceneDesc sceneDescription{scale};
        sceneDescription.gravity = {0.0F, -9.81F, 0.0F}; // NOLINT g=9.81
        sceneDescription.cpuDispatcher = dispatcher.get();
        sceneDescription.filterShader = simulationFilter;
        sceneDescription.flags |= PxSceneFlag::eENABLE_ACTIVE_ACTORS;
        sceneDescription.flags |= PxSceneFlag::eENABLE_CCD;
        // Objects added to or re-enabled in the scene-query tree go to a
        // secondary pruner until the next rebuild. The default incremental
        // BVH rebalances on every insertion; a fracture enables every cell
        // shape of a pane at once, and with 500 panes that dominated the
        // impact frame. The PxBVH pruner builds in bulk: 74 -> 47 ms peak.
        sceneDescription.dynamicTreeSecondaryPruner = PxDynamicTreeSecondaryPruner::eBVH;
        physicsScene = context->physics->createScene(sceneDescription);
        if (physicsScene == nullptr) {
            fail("PxPhysics::createScene failed");
        }
    }

    ~BroadPhaseCache() {
        shutdown();
    }

    BroadPhaseCache(const BroadPhaseCache&) = delete;

    BroadPhaseCache& operator=(const BroadPhaseCache&) = delete;

    [[noreturn]] void fail(const char* message) {
        shutdown();
        throw std::runtime_error(message);
    }

    void shutdown() noexcept {
        // PhysX objects cannot be released while the scene is simulating.
        if (simulationPending && physicsScene != nullptr)
            physicsScene->fetchResults(true);
        simulationPending = false;
        releaseControllers();
        if (controllerManager != nullptr) {
            controllerManager->release();
            controllerManager = nullptr;
        }
        if (controllerMaterial != nullptr) {
            controllerMaterial->release();
            controllerMaterial = nullptr;
        }
        releaseActors();
        releaseCookedMeshes();
        if (physicsScene != nullptr) {
            physicsScene->release();
            physicsScene = nullptr;
        }
        dispatcher.reset();
        context.reset();
    }

    void releaseActors() noexcept {
        for (auto& record : actors | std::views::values) {
            if (record.actor != nullptr) {
                record.actor->release();
            }
        }
        actors.clear();
    }

    void releaseControllers() noexcept {
        for (auto& record : controllers | std::views::values) {
            if (record.controller != nullptr)
                record.controller->release();
        }
        controllers.clear();
    }

    void releaseCookedMeshes() noexcept {
        for (const auto& mesh : convexMeshes | std::views::values) {
            if (mesh != nullptr) {
                mesh->release();
            }
        }
        convexMeshes.clear();
        meshSources.clear();
        for (const auto& mesh : triangleMeshes | std::views::values) {
            if (mesh != nullptr) {
                mesh->release();
            }
        }
        triangleMeshes.clear();
    }

    [[nodiscard]] std::optional<Entity> entityForActor(const physx::PxRigidActor* actor) const {
        if (actor == nullptr || actor->userData == nullptr) {
            return std::nullopt;
        }
        return static_cast<Entity>(reinterpret_cast<std::uintptr_t>(actor->userData));
    }

    static physx::PxShape* attachGeometry(physx::PxRigidActor& actor, const physx::PxGeometry& geometry,
                                          const physx::PxMaterial& material, const physx::PxTransform& localPose,
                                          const bool trigger) {
        physx::PxShape* shape = physx::PxRigidActorExt::createExclusiveShape(actor, geometry, material);
        if (shape == nullptr) {
            return nullptr;
        }
        shape->setLocalPose(localPose);
        shape->setFlag(physx::PxShapeFlag::eSIMULATION_SHAPE, !trigger);
        shape->setFlag(physx::PxShapeFlag::eTRIGGER_SHAPE, trigger);
        return shape;
    }

    physx::PxConvexMesh* cookConvex(const std::vector<physx::PxVec3>& points) const {
        if (points.size() < 4) {
            return nullptr;
        }
        physx::PxConvexMeshDesc description;
        description.points.count = static_cast<physx::PxU32>(points.size());
        description.points.stride = sizeof(physx::PxVec3);
        description.points.data = points.data();
        description.flags = physx::PxConvexFlag::eCOMPUTE_CONVEX;
        description.vertexLimit = 255; // NOLINT uint8_t

        GE_PROFILE_SCOPE("CollisionCookingCPU");
        const auto cookStart = std::chrono::steady_clock::now();
        ++diagnostics.convexCookCount;
        physx::PxDefaultMemoryOutputStream output;
        if (!PxCookConvexMesh(cookingParameters, description, output)) {
            return nullptr;
        }
        physx::PxDefaultMemoryInputData input{output.getData(), output.getSize()};
        auto* result = context->physics->createConvexMesh(input);
        diagnostics.collisionCookingCpuMs +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cookStart).count();
        return result;
    }

    physx::PxTriangleMesh* cookTriangleMesh(const Mesh& mesh, const Vec3& scale) const {
        if (mesh.vertices.empty() || mesh.indices.size() < 3) {
            return nullptr;
        }
        std::vector<physx::PxVec3> points;
        points.reserve(mesh.vertices.size());
        for (const Vertex& vertex : mesh.vertices) {
            points.emplace_back(vertex.position.x() * scale.x(), vertex.position.y() * scale.y(),
                                vertex.position.z() * scale.z());
        }

        physx::PxTriangleMeshDesc description;
        description.points.count = static_cast<physx::PxU32>(points.size());
        description.points.stride = sizeof(physx::PxVec3);
        description.points.data = points.data();
        description.triangles.count = static_cast<physx::PxU32>(mesh.indices.size() / 3);
        description.triangles.stride = sizeof(std::uint32_t) * 3;
        // Engine meshes are authored counter-clockwise.  Preserve their
        // winding so PhysX contact normals point out of the rendered mesh.
        description.triangles.data = mesh.indices.data();

        GE_PROFILE_SCOPE("CollisionCookingCPU");
        const auto cookStart = std::chrono::steady_clock::now();
        ++diagnostics.triangleCookCount;
        physx::PxDefaultMemoryOutputStream output;
        if (!PxCookTriangleMesh(cookingParameters, description, output)) {
            return nullptr;
        }
        physx::PxDefaultMemoryInputData input{output.getData(), output.getSize()};
        auto* result = context->physics->createTriangleMesh(input);
        diagnostics.collisionCookingCpuMs +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cookStart).count();
        return result;
    }

    physx::PxConvexMesh* cachedConvexMesh(const std::shared_ptr<const Mesh>& source, const Vec3& scale) {
        const Mesh& mesh = *source;
        const CookedMeshKey key{.mesh = &mesh, .revision = mesh.geometryRevision, .scale = scale};
        if (const auto existing = convexMeshes.find(key); existing != convexMeshes.end()) {
            return existing->second;
        }
        // Unit scale within float noise: a moving body's scale is decomposed
        // from its world matrix and comes back as 0.99999994 and the like.
        const auto unit = [](const float value) { return std::abs(value - 1.0F) < 1.0e-4F; };
        if (mesh.cookedConvex && !mesh.cookedConvex->empty() && unit(scale.x()) && unit(scale.y()) &&
            unit(scale.z())) {
            // Cooked on a worker: only the load happens here.
            physx::PxDefaultMemoryInputData input{const_cast<physx::PxU8*>(mesh.cookedConvex->data()),
                                                  static_cast<physx::PxU32>(mesh.cookedConvex->size())};
            if (physx::PxConvexMesh* loaded = context->physics->createConvexMesh(input); loaded != nullptr) {
                ++diagnostics.precookedConvexLoads;
                convexMeshes.emplace(key, loaded);
                meshSources[key] = source;
                return loaded;
            }
        }
        std::vector<physx::PxVec3> points;
        points.reserve(mesh.vertices.size());
        for (const Vertex& vertex : mesh.vertices) {
            points.emplace_back(vertex.position.x() * scale.x(), vertex.position.y() * scale.y(),
                                vertex.position.z() * scale.z());
        }
        physx::PxConvexMesh* cooked = cookConvex(points);
        if (cooked != nullptr) {
            convexMeshes.emplace(key, cooked);
            meshSources[key] = source;
        }
        return cooked;
    }

    physx::PxTriangleMesh* cachedTriangleMesh(const std::shared_ptr<const Mesh>& source, const Vec3& scale) {
        const Mesh& mesh = *source;
        const CookedMeshKey key{&mesh, mesh.geometryRevision, scale};
        if (const auto existing = triangleMeshes.find(key); existing != triangleMeshes.end()) {
            return existing->second;
        }
        physx::PxTriangleMesh* cooked = nullptr;
        const auto unit = [](const float value) { return std::abs(value - 1.0F) < 1.0e-4F; };
        if (mesh.cookedTriangles && !mesh.cookedTriangles->empty() && unit(scale.x()) && unit(scale.y()) &&
            unit(scale.z())) {
            // Cooked on a worker: only the load happens here.
            physx::PxDefaultMemoryInputData input{const_cast<physx::PxU8*>(mesh.cookedTriangles->data()),
                                                  static_cast<physx::PxU32>(mesh.cookedTriangles->size())};
            cooked = context->physics->createTriangleMesh(input);
            if (cooked != nullptr)
                ++diagnostics.precookedTriangleLoads;
        }
        if (cooked == nullptr)
            cooked = cookTriangleMesh(mesh, scale);
        if (cooked != nullptr) {
            triangleMeshes.emplace(key, cooked);
            meshSources[key] = source;
        }
        return cooked;
    }

    static bool attachBoundsFallback(physx::PxRigidActor& actor, const Mesh& mesh, const Vec3& scale,
                                     const ColliderComponent& collider, physx::PxMaterial& material) {
        if (mesh.vertices.empty()) {
            return false;
        }
        Vec3 minimum = mesh.vertices.front().position;
        Vec3 maximum = minimum;
        for (const Vertex& vertex : mesh.vertices) {
            minimum = {std::min(minimum.x(), vertex.position.x()), std::min(minimum.y(), vertex.position.y()),
                       std::min(minimum.z(), vertex.position.z())};
            maximum = {std::max(maximum.x(), vertex.position.x()), std::max(maximum.y(), vertex.position.y()),
                       std::max(maximum.z(), vertex.position.z())};
        }
        const Vec3 center = minimum + maximum * 0.5F;
        const Vec3 extents = maximum - minimum * 0.5F * scale;
        const physx::PxBoxGeometry geometry{std::max(extents.x(), MinimumDimension),
                                            std::max(extents.y(), MinimumDimension),
                                            std::max(extents.z(), MinimumDimension)};
        return attachGeometry(actor, geometry, material,
                              physx::PxTransform{toPhysX((center + collider.offset) * scale)}, // NOLINT
                              collider.isTrigger) != nullptr;
    }

    // NOLINTNEXTLINE(readability-function-cognitive-complexity)
    bool attachCollider(physx::PxRigidActor& actor, const ColliderComponent& collider, const Transform& transform,
                        const bool dynamic) {
        using namespace physx;
        PxMaterial* material =
            context->physics->createMaterial(std::max(collider.friction, 0.0F), std::max(collider.friction, 0.0F),
                                             std::clamp(collider.restitution, 0.0F, 1.0F));
        if (material == nullptr) {
            return false;
        }

        const Vec3 scale = absoluteScale(transform);
        const PxTransform localOffset{toPhysX(collider.offset * scale)};
        bool attached = std::visit(
            [&]<typename T>(const T& shape) {
                using Shape = std::decay_t<T>;
                if constexpr (std::is_same_v<Shape, BoxCollider>) {
                    const Vec3 extents = shape.halfExtents * scale;
                    const PxBoxGeometry geometry{std::max(extents.x(), MinimumDimension),
                                                 std::max(extents.y(), MinimumDimension),
                                                 std::max(extents.z(), MinimumDimension)};
                    return attachGeometry(actor, geometry, *material, localOffset, collider.isTrigger) != nullptr;
                } else if constexpr (std::is_same_v<Shape, SphereCollider>) {
                    const float radius = shape.radius * std::max({scale.x(), scale.y(), scale.z()});
                    const PxSphereGeometry geometry{std::max(radius, MinimumDimension)};
                    return attachGeometry(actor, geometry, *material, localOffset, collider.isTrigger) != nullptr;
                } else if constexpr (std::is_same_v<Shape, CapsuleCollider>) {
                    const float radius = shape.radius * std::max(scale.x(), scale.z());
                    const float totalHeight = shape.height * scale.y();
                    const float halfHeight = std::max((totalHeight * 0.5F) - radius, MinimumDimension);
                    const PxCapsuleGeometry geometry{std::max(radius, MinimumDimension), halfHeight};
                    const PxTransform capsulePose{localOffset.p, PxQuat{PxHalfPi, PxVec3{0.0F, 0.0F, 1.0F}}};
                    return attachGeometry(actor, geometry, *material, capsulePose, collider.isTrigger) != nullptr;
                } else if constexpr (std::is_same_v<Shape, RampCollider>) {
                    const Vec3 extent = shape.halfExtents * scale;
                    const std::vector<PxVec3> points{
                        {-extent.x(), -extent.y(), -extent.z()}, {extent.x(), -extent.y(), -extent.z()},
                        {-extent.x(), -extent.y(), extent.z()},  {extent.x(), -extent.y(), extent.z()},
                        {-extent.x(), extent.y(), extent.z()},   {extent.x(), extent.y(), extent.z()},
                    };
                    PxConvexMesh* mesh = cookConvex(points);
                    if (mesh == nullptr) {
                        return false;
                    }
                    const PxConvexMeshGeometry geometry{mesh};
                    const bool result =
                        attachGeometry(actor, geometry, *material, localOffset, collider.isTrigger) != nullptr;
                    mesh->release();
                    return result;
                } else {
                    if (shape.mesh == nullptr || shape.mesh->vertices.empty()) {
                        return false;
                    }
                    if (dynamic || shape.convex) {
                        if (!shape.mesh->convexCollisionParts.empty()) {
                            bool success = true;
                            for (const auto& part : shape.mesh->convexCollisionParts) {
                                auto* mesh = cachedConvexMesh(part, scale);
                                auto* attachedPart = mesh ? attachGeometry(actor, PxConvexMeshGeometry{mesh}, *material,
                                                                           localOffset, collider.isTrigger)
                                                          : nullptr;
                                if (!attachedPart) {
                                    success = false;
                                    break;
                                }
                                const float depth = shape.mesh->localBounds.max.z() - shape.mesh->localBounds.min.z();
                                attachedPart->setContactOffset(std::clamp(depth * scale.z() * 0.2F, 0.0001F, 0.02F));
                            }
                            return success;
                        }
                        if (PxConvexMesh* mesh = cachedConvexMesh(shape.mesh, scale); mesh != nullptr) {
                            const PxConvexMeshGeometry geometry{mesh};
                            const bool result =
                                attachGeometry(actor, geometry, *material, localOffset, collider.isTrigger) != nullptr;
                            return result;
                        }
                        return attachBoundsFallback(actor, *shape.mesh, scale, collider, *material);
                    }

                    PxTriangleMesh* mesh = cachedTriangleMesh(shape.mesh, scale);
                    if (mesh == nullptr) {
                        return false;
                    }
                    PxTriangleMeshGeometry geometry{mesh};
                    // Keep two-sided queries (raycasts and sweeps) available;
                    // simulation contact orientation still comes from the
                    // counter-clockwise triangle winding supplied above.
                    geometry.meshFlags |= PxMeshGeometryFlag::eDOUBLE_SIDED;
                    const bool result =
                        attachGeometry(actor, geometry, *material, localOffset, collider.isTrigger) != nullptr;
                    return result;
                }
            },
            collider.shape);
        material->release();
        return attached;
    }

    static void configureRigidBody(physx::PxRigidDynamic& rigid, const RigidbodyComponent& body) {
        using namespace physx;
        rigid.setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, body.type == RigidbodyType::Kinematic);
        rigid.setActorFlag(PxActorFlag::eDISABLE_GRAVITY, !body.useGravity);
        rigid.setLinearDamping(std::max(body.linearDamping, 0.0F));
        rigid.setAngularDamping(std::max(body.angularDamping, 0.0F));
        PxRigidDynamicLockFlags locks;
        if (body.fixedRotation) {
            locks |= PxRigidDynamicLockFlag::eLOCK_ANGULAR_X;
            locks |= PxRigidDynamicLockFlag::eLOCK_ANGULAR_Y;
            locks |= PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z;
        }
        rigid.setRigidDynamicLockFlags(locks);
        if (rigid.getNbShapes() == 0) {
            rigid.setMass(std::max(body.mass, MinimumDimension));
            rigid.setMassSpaceInertiaTensor({1.0F, 1.0F, 1.0F});
        } else {
            PxRigidBodyExt::setMassAndUpdateInertia(rigid, std::max(body.mass, MinimumDimension));
        }
    }

    static void restoreRigidBodyState(Registry& owner, const Entity entity, physx::PxRigidDynamic& rigid) {
        const RigidbodyState* state = owner.tryGet<RigidbodyState>(entity);
        if (state == nullptr) {
            return;
        }

        rigid.setLinearVelocity(toPhysX(state->linearVelocity), false);
        rigid.setAngularVelocity(toPhysX(state->angularVelocity * DegreesToRadians), false);
    }

    ActorRecord createActor(const Entity entity, Registry& owner, Transform& transform) {
        ++diagnostics.actorCreations;
        using namespace physx;
        RigidbodyComponent* body =
            owner.has<RigidbodyComponent>(entity) ? &owner.get<RigidbodyComponent>(entity) : nullptr;
        const bool dynamic = body != nullptr && body->type != RigidbodyType::Static;
        if (body != nullptr && body->type == RigidbodyType::Dynamic && owner.has<ParentComponent>(entity)) {
            throw std::logic_error("Dynamic rigid bodies cannot be parented; PhysX owns their world pose");
        }

        PxRigidActor* actor = dynamic
                                  ? static_cast<PxRigidActor*>(context->physics->createRigidDynamic(toPhysX(transform)))
                                  : static_cast<PxRigidActor*>(context->physics->createRigidStatic(toPhysX(transform)));
        if (actor == nullptr) {
            throw std::runtime_error("PhysX rigid actor creation failed");
        }
        actor->userData = reinterpret_cast<void*>(static_cast<std::uintptr_t>(entity));
        if (owner.has<ColliderComponent>(entity)) {
            const ColliderComponent& collider = owner.get<ColliderComponent>(entity);
            if (!attachCollider(*actor, collider, transform, dynamic)) {
                actor->release();
                throw std::runtime_error("PhysX collider creation/cooking failed");
            }
        }

        ActorRecord record{
            .actor = actor,
            .lastTransform = transform,
            .bodyType = body == nullptr ? RigidbodyType::Static : body->type,
            .scaleWorldRevision = owner.get<Transform>(entity).worldRevision(),
            .poseWorldRevision = owner.get<Transform>(entity).worldRevision(),
        };
        if (dynamic) {
            auto& rigid = *static_cast<PxRigidDynamic*>(actor);
            configureRigidBody(rigid, *body);
            restoreRigidBodyState(owner, entity, rigid);
        }
        physicsScene->addActor(*actor);
        return record;
    }

    void rebuild(Registry& owner) {
        releaseControllers();
        releaseActors();
        registry = &owner;
        owner.view<Transform>([&](const Entity entity, Transform&) {
            if (!needsRigidActor(owner, entity)) {
                return;
            }
            Transform world = TransformSystem::worldTransform(owner, entity);
            actors.emplace(entity, createActor(entity, owner, world));
        });
        structuralRevision = owner.structuralRevision();
        colliderRevision = owner.componentRevision<ColliderComponent>();
        rigidbodyRevision = owner.componentRevision<RigidbodyComponent>();
        // Fresh actors were created from the current world pose; nothing is
        // pending in the change trackers.
        observedTransformRevision = owner.componentRevision<Transform>();
        observedCommandRevision = owner.componentRevision<PhysicsCommandBuffer>();
        forcePosePush = false;
    }

    void removeActor(const Entity entity) noexcept {
        const auto record = actors.find(entity);
        if (record == actors.end()) {
            return;
        }
        if (record->second.actor != nullptr) {
            record->second.actor->release();
        }
        actors.erase(record);
    }

    void synchronizeActor(Registry& owner, const Entity entity) {
        if (!owner.valid(entity) || !owner.has<Transform>(entity) || !needsRigidActor(owner, entity)) {
            removeActor(entity);
            return;
        }
        Transform world = TransformSystem::worldTransform(owner, entity);
        removeActor(entity);
        actors.emplace(entity, createActor(entity, owner, world));
    }

    void reconcileStructure(Registry& owner, std::unordered_set<Entity>& created) {
        std::vector<Entity> stale;
        stale.reserve(actors.size());
        for (auto& [entity, record] : actors) {
            if (!owner.valid(entity) || !owner.has<Transform>(entity) || !needsRigidActor(owner, entity)) {
                stale.push_back(entity);
            } else {
                // A Transform can be removed and re-added between physics
                // calls, restarting its world revision at the same value.
                record.scaleWorldRevision = 0;
                record.poseWorldRevision = 0;
            }
        }
        for (const Entity entity : stale) {
            removeActor(entity);
        }
        owner.view<Transform>([&](const Entity entity, Transform&) {
            if (actors.contains(entity) || !needsRigidActor(owner, entity)) {
                return;
            }
            Transform world = TransformSystem::worldTransform(owner, entity);
            actors.emplace(entity, createActor(entity, owner, world));
            created.insert(entity);
        });
        // Surviving records had their pose revision reset above so that a
        // Transform removed and re-added between calls is re-pushed even when
        // its fresh world revision happens to match the old value.
        forcePosePush = true;
    }

    void pruneCookedMeshes() {
        // Procedural meshes are replaced frequently. Retire stale entries
        // before an allocator can reuse their source address as a cache key.
        for (auto it = meshSources.begin(); it != meshSources.end();) {
            if (!it->second.expired()) {
                ++it;
                continue;
            }
            if (auto convex = convexMeshes.find(it->first); convex != convexMeshes.end()) {
                convex->second->release();
                convexMeshes.erase(convex);
            }
            if (auto triangle = triangleMeshes.find(it->first); triangle != triangleMeshes.end()) {
                triangle->second->release();
                triangleMeshes.erase(triangle);
            }
            it = meshSources.erase(it);
        }
    }

    void ensureWorld(Registry& owner) {
        GE_PROFILE_SCOPE("PhysicsActorSyncCPU");
        if (registry != &owner) {
            rebuild(owner);
            return;
        }

        std::unordered_set<Entity> created;
        if (structuralRevision != owner.structuralRevision()) {
            reconcileStructure(owner, created);
            structuralRevision = owner.structuralRevision();
        }
        std::unordered_set<Entity> rebuilt;
        if (colliderRevision != owner.componentRevision<ColliderComponent>()) {
            for (const Entity entity : owner.componentEntitiesChangedSince<ColliderComponent>(colliderRevision)) {
                if (created.contains(entity))
                    continue;
                synchronizeActor(owner, entity);
                rebuilt.insert(entity);
            }
            colliderRevision = owner.componentRevision<ColliderComponent>();
        }
        if (rigidbodyRevision != owner.componentRevision<RigidbodyComponent>()) {
            for (const Entity entity : owner.componentEntitiesChangedSince<RigidbodyComponent>(rigidbodyRevision)) {
                if (created.contains(entity))
                    continue;
                const auto record = actors.find(entity);
                if (!owner.valid(entity) || !owner.has<RigidbodyComponent>(entity) || record == actors.end() ||
                    record->second.bodyType != owner.get<RigidbodyComponent>(entity).type) {
                    if (!rebuilt.contains(entity)) {
                        synchronizeActor(owner, entity);
                        rebuilt.insert(entity);
                    }
                } else if (record->second.bodyType != RigidbodyType::Static) {
                    const RigidbodyComponent& body = owner.get<RigidbodyComponent>(entity);
                    configureRigidBody(*static_cast<physx::PxRigidDynamic*>(record->second.actor), body);
                }
            }
            rigidbodyRevision = owner.componentRevision<RigidbodyComponent>();
        }

        scaleChanged.clear();
        for (auto& [entity, record] : actors) {
            const Transform& local = owner.get<Transform>(entity);
            if (record.scaleWorldRevision == local.worldRevision()) {
                continue;
            }
            const Vec3 currentScale = record.bodyType == RigidbodyType::Dynamic ? local.scale : local.worldScale();
            if (!same(record.lastTransform.scale, currentScale)) {
                scaleChanged.push_back(entity);
            } else {
                record.scaleWorldRevision = local.worldRevision();
            }
        }
        for (const Entity entity : scaleChanged) {
            if (created.contains(entity) || rebuilt.contains(entity))
                continue;
            synchronizeActor(owner, entity);
            rebuilt.insert(entity);
        }
    }

    void pushEcsState(Registry& owner) {
        GE_PROFILE_SCOPE("PhysicsStatePushCPU");
        using namespace physx;
        // Static and kinematic poses are owned by Transform. A parent change
        // also moves its children without bumping their local revision, so
        // the transform system's last resolved list covers both. Stale list
        // entries are rejected by the per-actor pose revision below.
        const auto pushPose = [&](const Entity entity) {
            const auto recordIt = actors.find(entity);
            if (recordIt == actors.end() || recordIt->second.bodyType == RigidbodyType::Dynamic) {
                return;
            }
            const Transform* local = owner.tryGet<Transform>(entity);
            if (local == nullptr) {
                return;
            }
            ActorRecord& record = recordIt->second;
            if (record.poseWorldRevision == local->worldRevision()) {
                return;
            }
            const Transform transform = local->worldTransform();
            if (!samePose(transform, record.lastTransform)) {
                if (record.bodyType == RigidbodyType::Static) {
                    record.actor->setGlobalPose(toPhysX(transform), true);
                } else {
                    static_cast<PxRigidDynamic*>(record.actor)->setKinematicTarget(toPhysX(transform));
                }
                record.lastTransform = transform;
            }
            record.poseWorldRevision = local->worldRevision();
        };
        if (forcePosePush) {
            for (const auto& [entity, record] : actors) {
                (void)record;
                pushPose(entity);
            }
            forcePosePush = false;
        }
        for (const Entity entity : TransformSystem::changedWorldTransforms(owner)) {
            pushPose(entity);
        }
        if (observedTransformRevision != owner.componentRevision<Transform>()) {
            // The change log also covers local edits that were resolved by an
            // earlier updateDirty() and are no longer in the retained list.
            owner.forEachComponentChangedSinceUnique<Transform>(observedTransformRevision, pushPose);
            observedTransformRevision = owner.componentRevision<Transform>();
        }

        // Commands are consumed here and then cleared in place, so they are
        // applied exactly when their component revision moves. Dynamic poses
        // themselves are owned by PhysX and never need a per-frame push.
        if (observedCommandRevision == owner.componentRevision<PhysicsCommandBuffer>()) {
            return;
        }
        owner.forEachComponentChangedSinceUnique<PhysicsCommandBuffer>(
            observedCommandRevision, [&](const Entity entity) { applyDynamicCommands(owner, entity); });
        observedCommandRevision = owner.componentRevision<PhysicsCommandBuffer>();
    }

    void applyDynamicCommands(Registry& owner, const Entity entity) {
        using namespace physx;
        const auto recordIt = actors.find(entity);
        if (recordIt == actors.end() || recordIt->second.bodyType != RigidbodyType::Dynamic) {
            return;
        }
        PhysicsCommandBuffer* commands = owner.tryGet<PhysicsCommandBuffer>(entity);
        if (commands == nullptr) {
            return;
        }
        auto& rigid = *static_cast<PxRigidDynamic*>(recordIt->second.actor);
        if (commands->teleportPosition.has_value() || commands->teleportRotation.has_value()) {
            PxTransform pose = rigid.getGlobalPose();
            if (commands->teleportPosition) {
                pose.p = toPhysX(*commands->teleportPosition);
            }
            if (commands->teleportRotation) {
                pose.q = toPhysX(transformRotation(Transform{.rotation = *commands->teleportRotation}));
            }
            rigid.setGlobalPose(pose, true);
        }
        if (commands->linearVelocity) {
            rigid.setLinearVelocity(toPhysX(*commands->linearVelocity));
        }
        if (commands->angularVelocity) {
            rigid.setAngularVelocity(toPhysX(*commands->angularVelocity * DegreesToRadians));
        }
        if (nonZero(commands->force)) {
            rigid.addForce(toPhysX(commands->force), PxForceMode::eFORCE);
        }
        if (nonZero(commands->torque)) {
            rigid.addTorque(toPhysX(commands->torque), PxForceMode::eFORCE);
        }
        if (nonZero(commands->impulse)) {
            rigid.addForce(toPhysX(commands->impulse), PxForceMode::eIMPULSE);
        }
        if (nonZero(commands->angularImpulse)) {
            rigid.addTorque(toPhysX(commands->angularImpulse), PxForceMode::eIMPULSE);
        }
        commands->clear();
    }

    // Commands (teleports included) were applied before this, so a teleport
    // starts and ends the step at its new pose instead of sweeping to it.
    void captureStepPoses(const bool beforeStep, const bool pipelined = false) {
        for (auto& [entity, record] : actors) {
            (void)entity;
            if (record.bodyType != RigidbodyType::Dynamic)
                continue;
            const physx::PxTransform pose = record.actor->getGlobalPose();
            if (beforeStep) {
                (pipelined ? record.pendingPreviousPose : record.previousPose) = pose;
            } else {
                if (pipelined)
                    record.previousPose = record.pendingPreviousPose;
                record.currentPose = pose;
                record.hasStepPoses = true;
                record.restPosePresented = false;
            }
        }
    }

    // Fixed steps do not run every rendered frame. Present each dynamic body
    // between its last two simulated poses, so it (and any camera attached to
    // it) moves every frame rather than in steps. PhysX keeps owning the
    // simulated pose: dynamic Transforms are never pushed back into it.
    void interpolatePoses(Registry& owner, const float alpha) {
        for (auto& [entity, record] : actors) {
            if (record.bodyType != RigidbodyType::Dynamic || !record.hasStepPoses)
                continue;
            // tryGet validates the entity itself.
            Transform* transform = owner.tryGet<Transform>(entity);
            if (transform == nullptr)
                continue;
            const physx::PxTransform& from = record.previousPose;
            const physx::PxTransform& to = record.currentPose;
            // Sleeping and resting bodies have identical step poses. Present
            // `to` itself: the blended quaternion differs from it in the last
            // bits depending on alpha, which marked every resting body's
            // Transform changed on every frame (renderer uploads, shadow
            // cache invalidation) and redid the Euler conversion for nothing.
            const bool atRest = from == to;
            if (atRest && record.restPosePresented)
                continue;
            physx::PxVec3 position = to.p;
            physx::PxQuat rotation = to.q;
            if (!atRest) {
                position = from.p + (to.p - from.p) * alpha;
                // Normalized lerp along the shorter arc; one fixed step is small.
                const physx::PxQuat target = from.q.dot(to.q) < 0.0F ? -to.q : to.q;
                rotation = from.q * (1.0F - alpha) + target * alpha;
                rotation.normalize();
            }
            record.restPosePresented = atRest;
            const Vec3 newPosition = fromPhysX(position);
            const Vec3 newRotation = eulerDegrees(fromPhysX(rotation).normalized());
            if (newPosition.native() == transform->position.native() &&
                newRotation.native() == transform->rotation.native())
                continue;
            transform->position = newPosition;
            transform->rotation = newRotation;
            owner.markChanged<Transform>(entity);
        }
    }

    physx::PxController* createController(const Entity entity, const CharacterControllerComponent& config,
                                          const Vec3& foot) {
        using namespace physx;
        PxCapsuleControllerDesc description;
        description.radius = config.radius;
        description.height = cylinderHeight(config.height, config.radius);
        description.stepOffset = config.stepOffset;
        description.slopeLimit = std::cos(config.slopeLimit * DegreesToRadians);
        description.contactOffset = config.skinWidth;
        description.upDirection = {0.0F, 1.0F, 0.0F};
        description.material = controllerMaterial;
        description.climbingMode = PxCapsuleClimbingMode::eCONSTRAINED;
        description.nonWalkableMode = PxControllerNonWalkableMode::ePREVENT_CLIMBING_AND_FORCE_SLIDING;
        description.reportCallback = &characterHits;
        description.userData = reinterpret_cast<void*>(static_cast<std::uintptr_t>(entity));
        description.position = {foot.x(), foot.y() + config.skinWidth + config.radius + description.height * 0.5F,
                                foot.z()};
        if (!description.isValid())
            throw std::runtime_error("Invalid character controller settings");
        PxController* controller = controllerManager->createController(description);
        if (controller == nullptr)
            throw std::runtime_error("PhysX character controller creation failed");
        controller->setFootPosition(toExtended(foot));
        // Raycasts resolve hits through actor userData, exactly like rigid actors.
        controller->getActor()->userData = reinterpret_cast<void*>(static_cast<std::uintptr_t>(entity));
        return controller;
    }

    void ensureControllers(Registry& owner) {
        if (controllerManager == nullptr) {
            controllerManager = PxCreateControllerManager(*physicsScene);
            if (controllerManager == nullptr)
                fail("PxCreateControllerManager failed");
            // Let characters stand on and push moving bodies without overlap recovery fights.
            controllerManager->setOverlapRecoveryModule(true);
        }
        if (controllerMaterial == nullptr) {
            controllerMaterial = context->physics->createMaterial(0.5F, 0.5F, 0.0F);
            if (controllerMaterial == nullptr)
                fail("PhysX character material creation failed");
        }
        for (auto it = controllers.begin(); it != controllers.end();) {
            if (owner.valid(it->first) && owner.has<Transform>(it->first) &&
                owner.has<CharacterControllerComponent>(it->first)) {
                ++it;
                continue;
            }
            it->second.controller->release();
            it = controllers.erase(it);
        }

        std::vector<Entity> wanted;
        owner.view<CharacterControllerComponent>([&](const Entity entity, CharacterControllerComponent&) {
            if (owner.has<Transform>(entity))
                wanted.push_back(entity);
        });
        for (const Entity entity : wanted) {
            if (owner.has<ParentComponent>(entity))
                throw std::logic_error("Character controllers cannot be parented; PhysX owns their world position");
            const CharacterControllerComponent config =
                sanitizeCharacter(owner.get<CharacterControllerComponent>(entity));
            auto existing = controllers.find(entity);
            if (existing == controllers.end()) {
                const Vec3 foot = TransformSystem::worldTransform(owner, entity).position;
                ControllerRecord record{
                    .controller = createController(entity, config, foot),
                    .config = config,
                    .previousFoot = foot,
                    .currentFoot = foot,
                    .presentedFoot = foot,
                };
                record.grounded = false;
                controllers.emplace(entity, record);
            } else if (!(existing->second.config == config)) {
                // Edited capsule settings: rebuild in place, keeping motion.
                const Vec3 foot = fromExtended(existing->second.controller->getFootPosition());
                existing->second.controller->release();
                existing->second.controller = createController(entity, config, foot);
                existing->second.config = config;
                existing->second.crouched = false;
            }
            // Gameplay scripts only fill these in; they never need to change
            // ECS structure from inside a script update.
            if (!owner.has<CharacterControllerState>(entity))
                owner.add<CharacterControllerState>(entity);
            if (!owner.has<CharacterControllerInput>(entity))
                owner.add<CharacterControllerInput>(entity);
        }
    }

    [[nodiscard]] bool hasStandingRoom(const ControllerRecord& record) {
        using namespace physx;
        const CharacterControllerComponent& config = record.config;
        const PxExtendedVec3 foot = record.controller->getFootPosition();
        const float halfCylinder = cylinderHeight(config.height, config.radius) * 0.5F;
        // Slightly thinner and lifted so the floor and touching walls do not count.
        const float lift = config.skinWidth + 0.02F;
        const PxCapsuleGeometry geometry{std::max(config.radius - config.skinWidth, 0.01F), halfCylinder};
        const PxTransform pose{PxVec3{static_cast<float>(foot.x),
                                      static_cast<float>(foot.y) + lift + config.radius + halfCylinder,
                                      static_cast<float>(foot.z)},
                               PxQuat{PxHalfPi, PxVec3{0.0F, 0.0F, 1.0F}}};
        characterFilter.ignored = record.controller->getActor();
        PxOverlapBuffer hit;
        const PxQueryFilterData filterData{PxQueryFlag::eSTATIC | PxQueryFlag::eDYNAMIC | PxQueryFlag::ePREFILTER |
                                           PxQueryFlag::eANY_HIT};
        const bool blocked = physicsScene->overlap(geometry, pose, hit, filterData, &characterFilter);
        characterFilter.ignored = nullptr;
        return !blocked;
    }

    void stepControllers(Registry& owner, const float deltaTime, const float gravity) {
        GE_PROFILE_SCOPE("CharacterControllersCPU");
        using namespace physx;
        const PxControllerFilters filters{nullptr, &characterFilter, nullptr};
        for (auto& [entity, record] : controllers) {
            Transform* transform = owner.tryGet<Transform>(entity);
            if (transform == nullptr)
                continue;
            if (!same(transform->position, record.presentedFoot)) {
                // Gameplay code (or the editor) moved the character: teleport.
                record.controller->setFootPosition(toExtended(transform->position));
                record.previousFoot = record.currentFoot = record.presentedFoot = transform->position;
                record.verticalSpeed = 0.0F;
            }
            CharacterControllerInput input{};
            if (CharacterControllerInput* request = owner.tryGet<CharacterControllerInput>(entity)) {
                input = *request;
                request->jump = false;
            }
            const CharacterControllerComponent& config = record.config;

            if (input.crouch && !record.crouched) {
                record.controller->resize(cylinderHeight(config.crouchHeight, config.radius));
                record.crouched = true;
            } else if (!input.crouch && record.crouched && hasStandingRoom(record)) {
                record.controller->resize(cylinderHeight(config.height, config.radius));
                record.crouched = false;
            }

            bool jumped = false;
            if (input.jump && record.grounded && !record.crouched) {
                record.verticalSpeed = std::max(input.jumpSpeed, 0.0F);
                jumped = true;
            }
            record.verticalSpeed += gravity * config.gravityScale * deltaTime;

            const PxExtendedVec3 before = record.controller->getFootPosition();
            const PxVec3 displacement{input.desiredVelocity.x() * deltaTime, record.verticalSpeed * deltaTime,
                                      input.desiredVelocity.z() * deltaTime};
            characterHits.beginStep(config.pushForce, deltaTime);
            const PxControllerCollisionFlags flags = record.controller->move(displacement, 1.0e-4F, deltaTime, filters);
            bool grounded = flags.isSet(PxControllerCollisionFlag::eCOLLISION_DOWN);

            // Walking down stairs or a slope: stick to the ground instead of
            // launching off every edge, but keep falling off a real ledge.
            if (!grounded && record.grounded && !jumped && record.verticalSpeed <= 0.0F) {
                const PxExtendedVec3 beforeSnap = record.controller->getFootPosition();
                const PxControllerCollisionFlags snap = record.controller->move(
                    {0.0F, -(config.stepOffset + config.skinWidth), 0.0F}, 1.0e-4F, deltaTime, filters);
                if (snap.isSet(PxControllerCollisionFlag::eCOLLISION_DOWN))
                    grounded = true;
                else
                    record.controller->setFootPosition(beforeSnap);
            }

            const bool landed = grounded && !record.grounded;
            const float landingSpeed = landed ? std::max(-record.verticalSpeed, 0.0F) : 0.0F;
            if (grounded && record.verticalSpeed < 0.0F)
                record.verticalSpeed = 0.0F;
            if (flags.isSet(PxControllerCollisionFlag::eCOLLISION_UP) && record.verticalSpeed > 0.0F)
                record.verticalSpeed = 0.0F;
            record.grounded = grounded;
            record.airTime = grounded ? 0.0F : record.airTime + deltaTime;

            const Vec3 after = fromExtended(record.controller->getFootPosition());
            record.previousFoot = record.currentFoot;
            record.currentFoot = after;
            // Present the stepped pose; interpolate() refines it between steps.
            transform->position = after;
            record.presentedFoot = after;
            owner.markChanged<Transform>(entity);

            if (CharacterControllerState* state = owner.tryGet<CharacterControllerState>(entity)) {
                state->velocity = (after - fromExtended(before)) * (1.0F / deltaTime);
                state->groundNormal = grounded && characterHits.touchedGround ? fromPhysX(characterHits.groundNormal)
                                                                               : Vec3{0.0F, 1.0F, 0.0F};
                state->currentHeight = record.crouched ? config.crouchHeight : config.height;
                state->airTime = record.airTime;
                state->grounded = grounded;
                state->crouched = record.crouched;
                state->hitCeiling = flags.isSet(PxControllerCollisionFlag::eCOLLISION_UP);
                state->hitSides = flags.isSet(PxControllerCollisionFlag::eCOLLISION_SIDES);
                state->jumped = jumped;
                state->landed = landed;
                if (landed)
                    state->landingSpeed = landingSpeed;
            }
        }
    }

    void interpolateControllers(Registry& owner, const float alpha) {
        for (auto& [entity, record] : controllers) {
            Transform* transform = owner.tryGet<Transform>(entity);
            if (transform == nullptr || !same(transform->position, record.presentedFoot))
                continue; // a pending teleport wins over interpolation
            const Vec3 position = record.previousFoot + (record.currentFoot - record.previousFoot) * alpha;
            if (position.native() == transform->position.native())
                continue;
            transform->position = position;
            record.presentedFoot = position;
            owner.markChanged<Transform>(entity);
        }
    }

    [[nodiscard]] const physx::PxRigidActor* controllerActor(const Entity entity) const {
        const auto record = controllers.find(entity);
        return record == controllers.end() ? nullptr : record->second.controller->getActor();
    }

    void pullPhysXState(Registry& owner) {
        physx::PxU32 activeCount = 0;
        physx::PxActor** activeActors = physicsScene->getActiveActors(activeCount);
        for (physx::PxU32 index = 0; index < activeCount; ++index) {
            const auto entity = entityForActor(static_cast<physx::PxRigidActor*>(activeActors[index]));
            if (!entity || !owner.valid(*entity) || !owner.has<RigidbodyComponent>(*entity) ||
                owner.has<CharacterControllerComponent>(*entity)) {
                continue;
            }
            const auto recordIt = actors.find(*entity);
            if (recordIt == actors.end() || recordIt->second.actor != activeActors[index])
                continue;
            ActorRecord& record = recordIt->second;
            auto& body = owner.get<RigidbodyComponent>(*entity);
            if (body.type != RigidbodyType::Dynamic) {
                continue;
            }
            const auto& rigid = *static_cast<physx::PxRigidDynamic*>(record.actor);
            const physx::PxTransform pose = rigid.getGlobalPose();
            Transform& transform = owner.get<Transform>(*entity);
            transform.position = fromPhysX(pose.p);
            transform.rotation = eulerDegrees(fromPhysX(pose.q).normalized());
            RigidbodyState* state = owner.tryGet<RigidbodyState>(*entity);
            if (state == nullptr)
                state = &owner.add<RigidbodyState>(*entity);
            state->linearVelocity = fromPhysX(rigid.getLinearVelocity());
            state->angularVelocity = fromPhysX(rigid.getAngularVelocity()) * RadiansToDegrees;
            if (body.fixedRotation)
                state->angularVelocity = {};
            record.lastTransform = transform;
            owner.markChanged<Transform>(*entity);
        }
    }
};

PhysicsDiagnostics PhysicsSystem::diagnostics() const noexcept {
    return broadPhaseCache_ ? broadPhaseCache_->diagnostics : PhysicsDiagnostics{};
}

void PhysicsSystem::reset() const noexcept {
    broadPhaseCache_.reset();
}

void PhysicsSystem::finishPendingStep(Scene& scene) const {
    if (!broadPhaseCache_ || !broadPhaseCache_->simulationPending)
        return;
    BroadPhaseCache& runtime = *broadPhaseCache_;
    runtime.physicsScene->fetchResults(true);
    runtime.simulationPending = false;
    runtime.captureStepPoses(false, true);
    Registry& registry = scene.registry();
    runtime.pullPhysXState(registry);
    trampleTerrainGrass(registry, runtime.pendingDeltaTime);
}

void PhysicsSystem::synchronize(Scene& scene) const {
    finishPendingStep(scene);
}

void PhysicsSystem::update(Scene& scene, const float deltaTime) const {
    if (deltaTime <= 0.0F) {
        return;
    }
    if (!broadPhaseCache_) {
        broadPhaseCache_ = std::make_shared<BroadPhaseCache>();
    }
    // A pipelined step from the previous call must land before the ECS is
    // pushed into PhysX again.
    finishPendingStep(scene);
    BroadPhaseCache& runtime = *broadPhaseCache_;
    Registry& registry = scene.registry();
    TransformSystem::updateDirty(registry);
    runtime.pruneCookedMeshes();
    runtime.ensureWorld(registry);
    runtime.physicsScene->setGravity(toPhysX(gravity_));
    runtime.pushEcsState(registry);
    // Characters move with scene queries, which need a scene that is not
    // simulating; their kinematic actors then take part in this step.
    runtime.ensureControllers(registry);
    runtime.stepControllers(registry, deltaTime, gravity_.y());
    {
        GE_PROFILE_SCOPE("PhysXSimulationCPU");
        if (pipelined_) {
            // Leave PhysX running on its worker threads; the results are
            // fetched by the next update(), raycast() or synchronize().
            runtime.captureStepPoses(true, true);
            runtime.pendingDeltaTime = deltaTime;
            runtime.physicsScene->simulate(deltaTime);
            runtime.simulationPending = true;
            return;
        }
        runtime.captureStepPoses(true);
        runtime.physicsScene->simulate(deltaTime);
        runtime.physicsScene->fetchResults(true);
        runtime.captureStepPoses(false);
    }
    runtime.pullPhysXState(registry);
    trampleTerrainGrass(registry, deltaTime);
}

std::optional<RaycastHit> PhysicsSystem::raycast(Scene& scene, const Vec3 origin, Vec3 direction,
                                                 const float maxDistance, const ObjectId ignoredActor) const {
    const float directionLength = direction.length();
    if (directionLength <= 0.0F || maxDistance <= 0.0F) {
        return std::nullopt;
    }
    direction *= 1.0F / directionLength;

    if (!broadPhaseCache_) {
        broadPhaseCache_ = std::make_shared<BroadPhaseCache>();
    }
    // Scene queries and ECS pushes need a scene that is not simulating.
    finishPendingStep(scene);
    BroadPhaseCache& runtime = *broadPhaseCache_;
    Registry& registry = scene.registry();
    TransformSystem::updateDirty(registry);
    runtime.ensureWorld(registry);
    runtime.pushEcsState(registry);
    runtime.ensureControllers(registry);

    return raycastPrepared(scene, origin, direction, maxDistance, ignoredActor);
}

std::optional<RaycastHit> PhysicsSystem::raycastPrepared(Scene& scene, const Vec3 origin, const Vec3 direction,
                                                         const float maxDistance, const ObjectId ignoredActor) const {
    if (!broadPhaseCache_ || !broadPhaseCache_->physicsScene)
        return std::nullopt;
    finishPendingStep(scene);
    BroadPhaseCache& runtime = *broadPhaseCache_;
    physx::PxRaycastBuffer hit;
    const physx::PxHitFlags hitFlags = physx::PxHitFlag::ePOSITION | physx::PxHitFlag::eNORMAL;
    struct IgnoreActorFilter final : physx::PxQueryFilterCallback {
        const physx::PxRigidActor* ignored{};
        physx::PxQueryHitType::Enum preFilter(const physx::PxFilterData&, const physx::PxShape*,
                                              const physx::PxRigidActor* candidate, physx::PxHitFlags&) override {
            return candidate == ignored ? physx::PxQueryHitType::eNONE : physx::PxQueryHitType::eBLOCK;
        }
        physx::PxQueryHitType::Enum postFilter(const physx::PxFilterData&, const physx::PxQueryHit&,
                                               const physx::PxShape*, const physx::PxRigidActor*) override {
            return physx::PxQueryHitType::eBLOCK;
        }
    } filter;
    const Entity ignoredEntity = scene.findEntity(ignoredActor);
    if (const auto record = runtime.actors.find(ignoredEntity); record != runtime.actors.end())
        filter.ignored = record->second.actor;
    else
        filter.ignored = runtime.controllerActor(ignoredEntity);
    physx::PxQueryFilterData queryFilter;
    if (filter.ignored)
        queryFilter.flags |= physx::PxQueryFlag::ePREFILTER;
    if (!runtime.physicsScene->raycast(toPhysX(origin), toPhysX(direction), maxDistance, hit, hitFlags, queryFilter,
                                       &filter) ||
        !hit.hasBlock || hit.block.actor == nullptr) {
        return std::nullopt;
    }

    const std::optional<Entity> entity = runtime.entityForActor(hit.block.actor);
    if (!entity.has_value()) {
        return std::nullopt;
    }
    GameObject* object = scene.findByEntity(*entity);
    if (object == nullptr) {
        return std::nullopt;
    }
    return RaycastHit{
        .actor = Actor{scene, object->objectId()},
        .point = fromPhysX(hit.block.position),
        .normal = fromPhysX(hit.block.normal),
        .distance = hit.block.distance,
    };
}

void PhysicsSystem::interpolate(Scene& scene, const float alpha) const {
    if (!broadPhaseCache_)
        return;
    broadPhaseCache_->interpolatePoses(scene.registry(), std::clamp(alpha, 0.0F, 1.0F));
    broadPhaseCache_->interpolateControllers(scene.registry(), std::clamp(alpha, 0.0F, 1.0F));
}

void Physics::update(const float deltaTime) const {
    system_.update(*scene_, deltaTime);
}

void Physics::interpolate(const float alpha) const {
    system_.interpolate(*scene_, alpha);
}

void Physics::synchronize() const {
    system_.synchronize(*scene_);
}

std::optional<RaycastHit> Physics::raycast(const Vec3 origin, const Vec3 direction, const float maxDistance,
                                           const ObjectId ignoredActor) const {
    return system_.raycast(*scene_, origin, direction, maxDistance, ignoredActor);
}

std::optional<RaycastHit> Physics::shootRay(const Vec3 origin, const Vec3 direction, const float maxDistance,
                                            const ObjectId ignoredActor) {
    const float directionLength = direction.length();
    if (directionLength <= 0.0F || maxDistance <= 0.0F)
        return std::nullopt;
    auto hit = system_.raycast(*scene_, origin, direction * (1.0F / directionLength), maxDistance, ignoredActor);
    if (hit) {
        constexpr std::size_t MaxBulletImpacts = 128;
        if (bulletImpacts_.size() == MaxBulletImpacts)
            bulletImpacts_.erase(bulletImpacts_.begin());
        bulletImpacts_.push_back({origin, hit->point, hit->normal, hit->actor.id()});
    }
    return hit;
}
} // namespace Engine
