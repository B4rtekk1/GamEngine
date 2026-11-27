#include "Engine/Scripting/Script.h"

#include "Engine/ECS/Actor.h"
#include "Engine/ECS/Components/ScriptComponent.h"
#include "Engine/Physics/PhysicsSystem.h"
#include "Engine/Scene/Scene.h"

#include <limits>
#include <stdexcept>

namespace Engine {
Actor Script::actor() const {
    if (scene_ == nullptr || registry_ == nullptr || entity_ == NullEntity) {
        throw std::logic_error("Script is not attached to a live actor");
    }
    const auto* object = scene_->findByEntity(entity_);
    if (object == nullptr) {
        throw std::logic_error("Script actor no longer exists");
    }
    return Actor{*scene_, object->objectId()};
}

Scene& Script::scene() const {
    if (scene_ == nullptr) {
        throw std::logic_error("Script is not attached to a scene");
    }
    return *scene_;
}

Physics& Script::physics() const {
    return scene().physics();
}

std::string Script::name() const {
    return actor().name();
}

bool Script::enabled() const {
    return registry_ != nullptr && registry_->valid(entity_) && registry_->has<ScriptComponent>(entity_) &&
           registry_->get<ScriptComponent>(entity_).enabled;
}

void Script::setEnabled(const bool enabled) const {
    if (registry_ == nullptr || !registry_->valid(entity_) || !registry_->has<ScriptComponent>(entity_)) {
        throw std::logic_error("Script is not attached to a live ScriptComponent");
    }
    if (registry_->get<ScriptComponent>(entity_).enabled == enabled)
        return;
    registry_->modify<ScriptComponent>(entity_, [enabled](ScriptComponent& component) { component.enabled = enabled; });
}

void Script::destroySelf() const {
    actor().destroy();
}

Actor Script::parent() const {
    return actor().parent();
}

std::vector<Actor> Script::children() const {
    return actor().children();
}

Vec3 Script::worldPosition() const {
    return actor().worldPosition();
}

Quat Script::worldRotation() const {
    return actor().worldRotation();
}

void Script::setWorldPosition(const Vec3 position) const {
    actor().setWorldPosition(position);
}

Vec3 Script::forward() const {
    return actor().forward();
}

Vec3 Script::right() const {
    return actor().right();
}

Vec3 Script::up() const {
    return actor().up();
}

void Script::moveLocal(const Vec3 offset) const {
    const auto self = actor();
    self.setWorldPosition(self.worldPosition() + self.right() * offset.x() + self.up() * offset.y() +
                          self.forward() * offset.z());
}

void Script::lookAt(const Vec3 target) const {
    actor().lookAt(target);
}

float Script::distanceTo(const Actor& other) const {
    if (!other.valid())
        return std::numeric_limits<float>::infinity();
    return (other.worldPosition() - worldPosition()).length();
}

RigidbodyHandle Script::rigidbody() const {
    return actor().rigidbody();
}

ColliderHandle Script::collider() const {
    return actor().collider();
}

CameraHandle Script::camera() const {
    return actor().camera();
}

LightHandle Script::light() const {
    return actor().light();
}

Actor Script::find(const std::string_view name) const {
    return scene().findActor(std::string{name});
}

Actor Script::findWithTag(const std::string_view tag) const {
    return scene().findByTag(tag);
}

std::vector<Actor> Script::findAllWithTag(const std::string_view tag) const {
    return scene().findAllByTag(tag);
}

Actor Script::spawn(std::string name) const {
    return scene().createActor(std::move(name));
}

Actor Script::spawn(std::string name, const Vec3 position) const {
    auto spawned = spawn(std::move(name));
    spawned.setPosition(position);
    return spawned;
}

Actor Script::spawnPrefab(std::string name, const std::filesystem::path& path, const Vec3 position) const {
    auto spawned = scene().createPrefab(std::move(name), path);
    spawned.setWorldPosition(position);
    return spawned;
}

void Script::destroy(Actor target) const {
    if (target.valid())
        target.destroy();
}

Script* Script::scriptOf(const Actor& target) const {
    if (scene_ == nullptr || registry_ == nullptr || !target.valid() || target.scene_ != scene_)
        return nullptr;
    const Entity entity = scene_->findEntity(target.id());
    if (!registry_->valid(entity) || !registry_->has<ScriptComponent>(entity))
        return nullptr;
    return registry_->get<ScriptComponent>(entity).instance();
}

std::vector<Script*> Script::allScripts() const {
    std::vector<Script*> scripts;
    if (registry_ == nullptr)
        return scripts;
    std::as_const(*registry_).view<ScriptComponent>([&](const Entity, const ScriptComponent& component) {
        if (auto* script = component.instance())
            scripts.push_back(script);
    });
    return scripts;
}

std::optional<RaycastHit> Script::raycast(const Vec3 origin, const Vec3 direction, const float maxDistance) const {
    return physics().raycast(origin, direction, maxDistance, actor().id());
}

std::optional<RaycastHit> Script::raycastForward(const float maxDistance) const {
    const auto self = actor();
    return physics().raycast(self.worldPosition(), self.forward(), maxDistance, self.id());
}
} // namespace Engine
