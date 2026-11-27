#pragma once

/**
 * @file CharacterControllerComponent.h
 * @brief Kinematic capsule character driven by PhysX's character controller.
 *
 * The entity Transform position is the character's FOOT position (bottom of
 * the capsule). The controller owns that position while the scene simulates;
 * writing Transform.position from gameplay code teleports the character.
 * Rotation is not touched by physics: gameplay code sets the yaw itself.
 *
 * Division of labour:
 *  - the engine is the motor: gravity, collision, steps, slopes, ground
 *    snapping, jumping, crouch capsule resize and pushing dynamic bodies;
 *  - gameplay code is the feel: it writes the wanted horizontal velocity
 *    (acceleration, air control, sprint, lean...) into CharacterControllerInput
 *    every frame and reads CharacterControllerState back.
 *
 * The step is a pure function of (input, previous state, world), so it can be
 * re-run for client-side prediction once networking exists.
 */

#include "Engine/Math/Vec3.h"

namespace Engine {
// NOLINTBEGIN(readability-magic-numbers)

/** Authored character capsule settings. Serialized with the scene. */
struct CharacterControllerComponent final {
    /// Capsule radius in metres.
    float radius = 0.35F;
    /// Total standing height (including both hemispheres) in metres.
    float height = 1.8F;
    /// Total crouched height in metres; must not be smaller than 2 * radius.
    float crouchHeight = 1.2F;
    /// Highest obstacle (stairs, kerbs) the character walks onto without jumping.
    float stepOffset = 0.4F;
    /// Steepest walkable slope in degrees; steeper surfaces make the character slide.
    float slopeLimit = 50.0F;
    /// PhysX contact offset (skin) kept between the capsule and the world.
    float skinWidth = 0.04F;
    /// Force in newtons applied to dynamic bodies the character walks into.
    float pushForce = 250.0F;
    /// Multiplier applied to the scene gravity.
    float gravityScale = 1.0F;

    [[nodiscard]] bool operator==(const CharacterControllerComponent&) const = default;
};

/**
 * Runtime-only movement request written by gameplay code. Never serialized.
 * The physics step reads it every fixed step and clears one-shot requests.
 */
struct CharacterControllerInput final {
    /// Wanted world-space horizontal velocity in m/s; the Y component is ignored.
    Vec3 desiredVelocity;
    /// One-shot jump request; consumed (cleared) by the next physics step.
    bool jump = false;
    /// Vertical take-off speed used when the jump is performed, in m/s.
    float jumpSpeed = 4.5F;
    /// Hold to crouch; standing up waits until there is head room.
    bool crouch = false;
};

/** Runtime-only result of the last physics step. Never serialized. */
struct CharacterControllerState final {
    /// Velocity actually achieved during the last step, in m/s.
    Vec3 velocity;
    /// Normal of the walkable surface under the character (up when airborne).
    Vec3 groundNormal{0.0F, 1.0F, 0.0F};
    /// Current total capsule height in metres.
    float currentHeight = 0.0F;
    /// Seconds since the character last stood on walkable ground.
    float airTime = 0.0F;
    /// True when the character stands on walkable ground.
    bool grounded = false;
    /// True while the capsule uses crouchHeight.
    bool crouched = false;
    /// True when the last step hit something above the capsule.
    bool hitCeiling = false;
    /// True when the last step was blocked sideways (walls, crates).
    bool hitSides = false;
    /// True for exactly the step in which a jump took off.
    bool jumped = false;
    /// True for exactly the step in which the character touched down.
    bool landed = false;
    /// Downward speed at the moment of the last landing, in m/s (fall damage).
    float landingSpeed = 0.0F;
};

// NOLINTEND(readability-magic-numbers)
} // namespace Engine
