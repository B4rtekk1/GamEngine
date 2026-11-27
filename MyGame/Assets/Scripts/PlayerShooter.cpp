#include "PlayerShooter.h"

#include <algorithm>

void PlayerShooter::onUpdate(float) {
    // Releasing capture with Escape lets the editor controls be used without firing.
    if (canFire_ && Input::cursorMode() == Engine::CursorMode::Locked && Input::mouseDown(Mouse::Left))
        fire();
}

void PlayerShooter::fire() {
    const auto primary = scene().primaryCamera();
    const auto camera = scene().primaryViewCamera();
    if (!primary.valid() || !camera)
        return;
    // A camera is commonly a child of the player's capsule. Exclude that body.
    auto owner = primary;
    while (owner.parent().valid())
        owner = owner.parent();
    static_cast<void>(physics().shootRay(camera->position(), camera->forward(), std::max(Range, 0.01F), owner.id()));

    canFire_ = false;
    after(1.0F / std::max(FireRate, 0.01F), [this] { canFire_ = true; });
}
