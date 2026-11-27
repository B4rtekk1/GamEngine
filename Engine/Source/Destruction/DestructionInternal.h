#pragma once

#include "Engine/Destruction/MaterialModel.h"
#include "Engine/Scene/Scene.h"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>

namespace Engine::Destruction {

/** Registry access for destruction (Scene keeps its registry protected). */
struct SceneAccess final {
    static Registry& registry(Scene& scene) {
        return scene.registry();
    }
    static const Registry& registry(const Scene& scene) {
        return scene.registry();
    }
    static ObjectId objectId(const GameObject& object) {
        return object.objectId();
    }
    static const std::string& name(const GameObject& object) {
        return object.name();
    }
};

/** Material model of the destructible `target` belongs to (a chunk, debris or the whole object); null otherwise. */
[[nodiscard]] const MaterialDestructionModel* structureMaterial(const Scene& scene, ObjectId target);

namespace Detail {
/** Structural part of update(): split, collapse, settle, autosave. */
void updateStructures(Scene& scene, float deltaTime);
void resetStructures(const Scene& scene);
/** Visual fragments (Debris.cpp). */
void updateFragments(Scene& scene, float deltaTime);
void resetFragments(const Scene& scene);

/** Euler angles (degrees) in the engine's Transform convention (same as Actor::setWorldRotation). */
inline Vec3 eulerDegrees(const glm::quat& rotation) {
    constexpr float Degrees = 57.29577951308232F;
    const glm::vec3 axisX = rotation * glm::vec3{1.0F, 0.0F, 0.0F};
    const glm::vec3 axisY = rotation * glm::vec3{0.0F, 1.0F, 0.0F};
    const glm::vec3 axisZ = rotation * glm::vec3{0.0F, 0.0F, 1.0F};
    const float y = std::asin(std::clamp(axisZ.x, -1.0F, 1.0F));
    const float cosY = std::cos(y);
    const float x = std::abs(cosY) > 1.0e-5F ? std::atan2(-axisZ.y, axisZ.z) : std::atan2(axisY.z, axisY.y);
    const float z = std::abs(cosY) > 1.0e-5F ? std::atan2(-axisY.x, axisX.x) : 0.0F;
    return {x * Degrees, y * Degrees, z * Degrees};
}

/**
 * A rigid point with orientation, moved without a physics body: gravity,
 * quadratic drag, and a ground plane found by a raycast. Used for visual
 * fragments and for the smallest tier of structural debris.
 */
struct ParticleBody final {
    glm::vec3 position{};
    glm::vec3 velocity{};
    glm::quat rotation{1.0F, 0.0F, 0.0F, 0.0F};
    /** rad/s */
    glm::vec3 spin{};
    /** Distance from the centre to the lowest point (rests on the ground at this height). */
    float radius{0.01F};
    bool hasGround{};
    float groundHeight{-1.0e9F};
    glm::vec3 groundNormal{0.0F, 1.0F, 0.0F};
    float still{};
    bool resting{};
};

/** Plane height of the ground below `from` (a raycast), ignoring `ignored`; false when nothing is below. */
bool probeGround(Scene& scene, const glm::vec3& from, ObjectId ignored, float& height, glm::vec3& normal);

/** One step; returns true once the body has been at rest for a moment. */
inline bool integrateParticle(ParticleBody& body, const float dt, const float restitution = 0.25F,
                              const float friction = 0.55F, const float drag = 0.15F) {
    if (body.resting)
        return true;
    body.velocity.y -= 9.81F * dt;
    body.velocity *= std::exp(-drag * dt * (1.0F + glm::length(body.velocity) * 0.1F));
    body.position += body.velocity * dt;
    const float angle = glm::length(body.spin) * dt;
    if (angle > 1.0e-6F)
        body.rotation = glm::normalize(glm::angleAxis(angle, glm::normalize(body.spin)) * body.rotation);
    if (body.hasGround) {
        // Distance to the ground plane (through the plane's point straight below).
        const float above = body.position.y - body.groundHeight - body.radius;
        if (above < 0.0F) {
            body.position.y -= above;
            const glm::vec3 n = body.groundNormal;
            const float into = glm::dot(body.velocity, n);
            if (into < 0.0F) {
                const glm::vec3 normal = n * into;
                const glm::vec3 tangent = body.velocity - normal;
                body.velocity = tangent * (1.0F - friction) - normal * restitution;
                body.spin *= 0.6F;
            }
            if (glm::length(body.velocity) < 0.15F) {
                body.velocity = glm::vec3{0.0F};
                body.spin *= 0.5F;
                body.still += dt;
            }
        } else {
            body.still = 0.0F;
        }
    }
    if (body.still > 0.25F || body.position.y < -500.0F)
        body.resting = true;
    return body.resting;
}

} // namespace Detail
} // namespace Engine::Destruction
