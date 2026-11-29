#include "PlayerController.h"

#include <Engine/AI/AI.h>
#include "Engine/ECS/Components/CharacterControllerComponent.h"

#include <algorithm>
#include <cmath>

void PlayerController::onCreate() {
    health_ = MaxHealth;
    spawn_ = position();
    // Soldiers report their hits; the game decides what a hit means.
    on<Engine::AI::AIDamageEvent>([this](const Engine::AI::AIDamageEvent& hit) {
        if (hit.victim.id() != actor().id())
            return;
        health_ -= hit.amount;
        if (health_ <= 0.0F) {
            console.log("Player down - respawning");
            health_ = MaxHealth;
            setPosition(spawn_);
        }
    });
}

void PlayerController::onUpdate(float) {
    auto& registry = ecs();
    auto* input = registry.tryGet<Engine::CharacterControllerInput>(entity());
    if (input == nullptr)
        return;
    const bool captured = Input::cursorMode() == Engine::CursorMode::Locked;
    if (!initialised_) {
        yaw_ = rotation().y();
        initialised_ = true;
    }
    if (captured) {
        const auto delta = Input::mouseDelta();
        yaw_ -= delta.x() * Sensitivity;
        pitch_ = std::clamp(pitch_ - delta.y() * Sensitivity, -85.0F, 85.0F);
    }
    // Body forward is -Z; the child camera's view yaw is 0 = +X, so it needs -90 - 2 * bodyYaw.
    setRotation({0.0F, yaw_, 0.0F});
    for (const auto& child : children()) {
        if (child.camera().valid())
            child.setRotation({pitch_, -90.0F - 2.0F * yaw_, 0.0F});
    }
    const float r = yaw_ * 3.14159265F / 180.0F;
    const Engine::Vec3 forward{-std::sin(r), 0.0F, -std::cos(r)};
    const Engine::Vec3 right{std::cos(r), 0.0F, -std::sin(r)};
    Engine::Vec3 wish{};
    if (captured) {
        if (Input::keyDown(Key::W)) wish += forward;
        if (Input::keyDown(Key::S)) wish -= forward;
        if (Input::keyDown(Key::D)) wish += right;
        if (Input::keyDown(Key::A)) wish -= right;
    }
    const bool crouch = captured && Input::keyDown(Key::C);
    const float speed = crouch ? WalkSpeed * 0.5F : (Input::keyDown(Key::LeftShift) ? RunSpeed : WalkSpeed);
    const float length = wish.length();
    input->desiredVelocity = length > 0.001F ? wish * (speed / length) : Engine::Vec3{};
    input->crouch = crouch;
    input->jump = captured && Input::keyDown(Key::Space);
}
