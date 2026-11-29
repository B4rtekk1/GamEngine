#pragma once

#include <Engine/Scripting/Gameplay.h>

/**
 * First person controller for the AI demo: WASD walk, Shift run, C crouch, Space jump, mouse look.
 * Attach to an entity with a Character Controller that has a primary camera as its child.
 * Also emits footstep-style noise through the AI module automatically (the AI hears movement).
 */
class PlayerController final : public Engine::Script {
  public:
    void onUpdate(float deltaTime) override;

    GE_PROPERTY(Header("Movement"), Range(0.5F, 10.0F), Tooltip("Walk speed in m/s."))
    float WalkSpeed = 3.5F;

    GE_PROPERTY(Range(1.0F, 15.0F), Tooltip("Run speed in m/s when holding Shift."))
    float RunSpeed = 6.0F;

    GE_PROPERTY(Range(0.01F, 1.0F), Tooltip("Mouse sensitivity in degrees per pixel."))
    float Sensitivity = 0.12F;

    GE_PROPERTY(Range(1.0F, 1000.0F), Tooltip("Hit points; at zero the player respawns at the start."))
    float MaxHealth = 100.0F;

    void onCreate() override;

  private:
    float health_{100.0F};
    Engine::Vec3 spawn_{};
    float yaw_{0.0F};
    float pitch_{0.0F};
    bool initialised_{false};
};
