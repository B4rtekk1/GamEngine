#pragma once

#include "Engine/Core/Time.h"
#include "Engine/Core/Transform.h"
#include "Engine/ECS/Actor.h"
#include "Engine/ECS/Components/RigidbodyRuntime.h"
#include "Engine/ECS/Entity.h"
#include "Engine/ECS/Registry.h"
#include "Engine/Input/Input.h"
#include "Engine/Scripting/Console.h"
#include "Engine/Scripting/ScriptEvents.h"
#include "Engine/Scripting/ScriptTimers.h"

#include <concepts>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace Engine {
class Scene;
class Physics;
struct RaycastHit;

/**
 * Base class for native C++ behaviours attached to entities.
 *
 * A typical script only needs this header (or Engine/Scripting/Gameplay.h):
 *
 *     class Turret final : public Engine::Script {
 *       public:
 *         GE_PROPERTY(Range(0.1F, 10.0F)) float FireInterval = 0.5F;
 *
 *         void onCreate() override {
 *             target_ = findWithTag("Player");
 *             every(FireInterval, [this] { fire(); });
 *             on<PlayerDied>([this](const PlayerDied&) { setEnabled(false); });
 *         }
 *         void onUpdate(float) override {
 *             if (target_.valid())
 *                 lookAt(target_.worldPosition());
 *             if (Input::keyPressed(Key::R))
 *                 emit("turret.reloaded");
 *         }
 *
 *       private:
 *         void fire() {
 *             if (auto hit = raycastForward(100.0F))
 *                 console.log("Hit", hit->actor.name());
 *         }
 *         Engine::Actor target_;
 *     };
 *
 * Every helper that needs the scene (actor(), find(), spawn(), physics, ...)
 * throws std::logic_error when the script runs without one.
 */
class Script {
  public:
    Script() = default;
    Script(const Script&) = delete;
    Script& operator=(const Script&) = delete;
    virtual ~Script() = default;

    // ----------------------------------------------------------------------
    // Short names usable unqualified inside any script.
    // ----------------------------------------------------------------------
    using Input = Engine::Input;
    using Time = Engine::Time;
    using Key = KeyCode;
    using Mouse = MouseButton;
    using Pad = GamepadButton;
    using PadAxis = GamepadAxis;

    /** Browser-style log: console.log(...), console.warn(...), console.error(...). See Console. */
    static constexpr const Console& console = Engine::console;

    // ----------------------------------------------------------------------
    // Lifecycle
    // ----------------------------------------------------------------------

    /** Called once, immediately before the first update. */
    virtual void onCreate() {}

    /** Called after creation, and whenever the ScriptComponent becomes enabled. */
    virtual void onEnable() {}

    /** Called once per frame while the ScriptComponent is enabled. Timers run just before it. */
    virtual void onUpdate(float deltaTime) {
        (void)deltaTime;
    }

    /**
     * Called once per frame after every script's onUpdate. Use it for work
     * that must see this frame's movement, such as a following camera.
     */
    virtual void onLateUpdate(float deltaTime) {
        (void)deltaTime;
    }

    /** Called before a live ScriptComponent is disabled or destroyed. */
    virtual void onDisable() {}

    /** Called when the runtime instance is removed. */
    virtual void onDestroy() {}

    /** Optional state hook used by native hot reload. */
    [[nodiscard]] virtual std::string saveHotReloadState() const {
        return {};
    }

    /** Optional state hook used by native hot reload. */
    virtual void loadHotReloadState(std::string_view state) {
        (void)state;
    }

    // ----------------------------------------------------------------------
    // Self
    // ----------------------------------------------------------------------

    /** Returns the high-level actor controlled by this script. */
    [[nodiscard]] Actor actor() const;

    /** Returns the scene containing the scripted actor. */
    [[nodiscard]] Scene& scene() const;

    /** Returns scene-bound gameplay physics queries. */
    [[nodiscard]] Physics& physics() const;

    /** Name of the scripted actor. */
    [[nodiscard]] std::string name() const;

    /** Whether the ScriptComponent is enabled. */
    [[nodiscard]] bool enabled() const;

    /** Enables or disables this script; onDisable/onEnable run on the next script update. */
    void setEnabled(bool enabled) const;

    /** Destroys the scripted actor (at the end of the current script update). */
    void destroySelf() const;

    /** Returns this script actor's parent, or an invalid Actor for a root actor. */
    [[nodiscard]] Actor parent() const;

    /** Returns this script actor's direct children. */
    [[nodiscard]] std::vector<Actor> children() const;

    // ----------------------------------------------------------------------
    // Transform. position()/rotation()/scale() are local, like transform().
    // ----------------------------------------------------------------------

    /** Returns the script entity's read-only local transform. */
    [[nodiscard]] const Transform& transform() const {
        return ecs().get<Transform>(entity_);
    }
    [[nodiscard]] Vec3 position() const {
        return transform().position;
    }
    /** Local Euler rotation in degrees. */
    [[nodiscard]] Vec3 rotation() const {
        return transform().rotation;
    }
    [[nodiscard]] Vec3 scale() const {
        return transform().scale;
    }

    /** Sets the local position; a dynamic rigid body is teleported instead. */
    void setPosition(Vec3 value) {
        if (isDynamicBody()) {
            queuePhysics([value](auto& commands) { commands.teleportPosition = value; });
            return;
        }
        ecs().modify<Transform>(entity_, [&](auto& transform) { transform.position = value; });
    }
    /** Sets the local Euler rotation in degrees; a dynamic rigid body is teleported instead. */
    void setRotation(Vec3 value) {
        if (isDynamicBody()) {
            queuePhysics([value](auto& commands) { commands.teleportRotation = value; });
            return;
        }
        ecs().modify<Transform>(entity_, [&](auto& transform) { transform.rotation = value; });
    }
    void setScale(Vec3 value) {
        ecs().modify<Transform>(entity_, [&](auto& transform) { transform.scale = value; });
    }
    void translate(Vec3 offset) {
        setPosition(transform().position + offset);
    }
    /** Adds Euler degrees to the local rotation. */
    void rotate(Vec3 offset) {
        setRotation(transform().rotation + offset);
    }

    [[nodiscard]] Vec3 worldPosition() const;
    [[nodiscard]] Quat worldRotation() const;
    void setWorldPosition(Vec3 position) const;

    /** World-space basis vectors. Forward is local -Z. */
    [[nodiscard]] Vec3 forward() const;
    [[nodiscard]] Vec3 right() const;
    [[nodiscard]] Vec3 up() const;

    /** Moves along this actor's own axes: x = right, y = up, z = forward. */
    void moveLocal(Vec3 offset) const;

    /** Rotates the actor so its forward vector faces @p target in world space. */
    void lookAt(Vec3 target) const;

    /** Distance in world space between this actor and @p other (infinity when invalid). */
    [[nodiscard]] float distanceTo(const Actor& other) const;

    // ----------------------------------------------------------------------
    // Components of the scripted actor
    // ----------------------------------------------------------------------

    [[nodiscard]] RigidbodyHandle rigidbody() const;
    [[nodiscard]] ColliderHandle collider() const;
    [[nodiscard]] CameraHandle camera() const;
    [[nodiscard]] LightHandle light() const;

    // ----------------------------------------------------------------------
    // Scene: finding, spawning and destroying actors
    // ----------------------------------------------------------------------

    /** First actor called @p name, or an invalid Actor. */
    [[nodiscard]] Actor find(std::string_view name) const;

    /** First actor tagged @p tag, or an invalid Actor. */
    [[nodiscard]] Actor findWithTag(std::string_view tag) const;
    [[nodiscard]] std::vector<Actor> findAllWithTag(std::string_view tag) const;

    /** Creates an empty actor. Names are made unique by the scene. */
    [[nodiscard]] Actor spawn(std::string name) const;
    [[nodiscard]] Actor spawn(std::string name, Vec3 position) const;

    /** Instantiates a model/prefab asset at @p position. */
    [[nodiscard]] Actor spawnPrefab(std::string name, const std::filesystem::path& path, Vec3 position) const;

    /** Creates an actor running script @p T. Its onCreate runs on the next script update. */
    template <typename T>
        requires std::derived_from<T, Script>
    [[nodiscard]] Actor spawnWith(std::string name, Vec3 position) const {
        auto spawned = spawn(std::move(name), position);
        spawned.template attach<T>();
        return spawned;
    }

    /** Destroys @p target (at the end of the current script update). */
    void destroy(Actor target) const;

    // ----------------------------------------------------------------------
    // Other scripts
    // ----------------------------------------------------------------------

    /**
     * Returns the running script of type @p T on @p target, or nullptr when the
     * actor has no such script or it has not been created yet.
     */
    template <typename T>
        requires std::derived_from<T, Script>
    [[nodiscard]] T* getScript(const Actor& target) const {
        return dynamic_cast<T*>(scriptOf(target));
    }

    /** First running script of type @p T in the scene, or nullptr. */
    template <typename T>
        requires std::derived_from<T, Script>
    [[nodiscard]] T* findScript() const {
        for (auto* script : allScripts())
            if (auto* typed = dynamic_cast<T*>(script))
                return typed;
        return nullptr;
    }

    /** Every running script of type @p T in the scene. */
    template <typename T>
        requires std::derived_from<T, Script>
    [[nodiscard]] std::vector<T*> findScripts() const {
        std::vector<T*> result;
        for (auto* script : allScripts())
            if (auto* typed = dynamic_cast<T*>(script))
                result.push_back(typed);
        return result;
    }

    // ----------------------------------------------------------------------
    // Timers (advance with scaled time, only while the script is enabled)
    // ----------------------------------------------------------------------

    /** Runs @p callback once after @p seconds. */
    TimerId after(const float seconds, std::function<void()> callback) {
        return timers_.after(seconds, std::move(callback));
    }
    /** Runs @p callback every @p seconds until cancelled or the script is destroyed. */
    TimerId every(const float seconds, std::function<void()> callback) {
        return timers_.every(seconds, std::move(callback));
    }
    bool cancel(const TimerId timer) noexcept {
        return timers_.cancel(timer);
    }
    void cancelAllTimers() noexcept {
        timers_.clear();
    }
    [[nodiscard]] bool timerActive(const TimerId timer) const noexcept {
        return timers_.active(timer);
    }

    // ----------------------------------------------------------------------
    // Events (see EventBus). Subscriptions end when the script is destroyed.
    // ----------------------------------------------------------------------

    /** Subscribes to typed event @p Event: on<Damage>([this](const Damage& d) { ... }). */
    template <typename Event, typename Handler>
        requires std::invocable<Handler&, const Event&>
    void on(Handler&& handler) {
        subscriptions_.push_back(EventBus::global().subscribe<Event>(std::forward<Handler>(handler)));
    }

    /** Subscribes to a named event: on("door.opened", [this] { ... }). */
    template <typename Handler>
        requires std::invocable<Handler&>
    void on(const std::string_view name, Handler&& handler) {
        subscriptions_.push_back(EventBus::global().subscribe(name, std::forward<Handler>(handler)));
    }

    /** Publishes a typed event, or a named one when given a string. */
    template <typename Event> void emit(const Event& event) const {
        EventBus::global().publish(event);
    }

    /** Ends every subscription made with on(). */
    void unsubscribeAll() noexcept {
        subscriptions_.clear();
    }

    // ----------------------------------------------------------------------
    // Physics shortcuts. Rays never hit the scripted actor itself.
    // ----------------------------------------------------------------------

    [[nodiscard]] std::optional<RaycastHit> raycast(Vec3 origin, Vec3 direction, float maxDistance = 1000.0F) const;

    /** Casts from this actor's world position along forward(). */
    [[nodiscard]] std::optional<RaycastHit> raycastForward(float maxDistance = 1000.0F) const;

    // ----------------------------------------------------------------------
    // Low-level access
    // ----------------------------------------------------------------------

    [[nodiscard]] Entity entity() const noexcept {
        return entity_;
    }
    /**
     * Advanced ECS access.
     *
     * Prefer actor(), scene(), physics() and other gameplay APIs.
     */
    [[nodiscard]] Registry& ecs() const noexcept {
        return *registry_;
    }

  private:
    friend class ScriptSystem;

    [[nodiscard]] bool isDynamicBody() const {
        return ecs().has<RigidbodyComponent>(entity_) &&
               ecs().get<RigidbodyComponent>(entity_).type == RigidbodyType::Dynamic;
    }
    template <typename Func> void queuePhysics(Func&& func) {
        if (!ecs().has<PhysicsCommandBuffer>(entity_))
            ecs().add<PhysicsCommandBuffer>(entity_);
        ecs().modify<PhysicsCommandBuffer>(entity_, std::forward<Func>(func));
    }

    [[nodiscard]] Script* scriptOf(const Actor& target) const;
    [[nodiscard]] std::vector<Script*> allScripts() const;

    void attach(Registry& registry, Entity entity) noexcept {
        scene_ = nullptr;
        registry_ = &registry;
        entity_ = entity;
    }

    void attach(Scene& scene, Registry& registry, Entity entity) noexcept {
        scene_ = &scene;
        registry_ = &registry;
        entity_ = entity;
    }

    Scene* scene_{};
    Registry* registry_{};
    Entity entity_{NullEntity};
    ScriptTimers timers_;
    std::vector<EventBus::Subscription> subscriptions_;
};
} // namespace Engine
