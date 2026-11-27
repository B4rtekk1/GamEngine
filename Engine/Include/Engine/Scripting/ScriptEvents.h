#pragma once

#include "Engine/Scripting/ScriptRegistry.h"

#include <concepts>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <typeinfo>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Engine {
/**
 * Game-thread publish/subscribe channel between scripts, and between scripts
 * and engine code.
 *
 * Events are either typed (any copyable struct, identified by its C++ type)
 * or named (a string, with no payload):
 *
 *     struct PlayerDied { Actor player; };
 *     auto sub = EventBus::global().subscribe<PlayerDied>([](const PlayerDied& e) { ... });
 *     EventBus::global().publish(PlayerDied{player});
 *     EventBus::global().publish("door.opened");
 *
 * Inside a Script use on<T>() / on("name") and emit(), which tie the
 * subscription to the script's lifetime.
 *
 * Handlers run synchronously, in subscription order. A handler may subscribe
 * or unsubscribe (itself or others) while an event is being delivered; a
 * handler added during delivery first receives the next event.
 */
class EventBus final {
  public:
    /** Unsubscribes on destruction. Move-only. */
    class Subscription final {
      public:
        Subscription() = default;
        Subscription(const Subscription&) = delete;
        Subscription& operator=(const Subscription&) = delete;
        Subscription(Subscription&& other) noexcept
            : bus_(std::exchange(other.bus_, nullptr)), id_(std::exchange(other.id_, 0)) {}
        Subscription& operator=(Subscription&& other) noexcept {
            if (this != &other) {
                reset();
                bus_ = std::exchange(other.bus_, nullptr);
                id_ = std::exchange(other.id_, 0);
            }
            return *this;
        }
        ~Subscription() {
            reset();
        }

        [[nodiscard]] bool active() const noexcept {
            return bus_ != nullptr;
        }
        void reset() noexcept {
            if (bus_ != nullptr)
                bus_->remove(id_);
            bus_ = nullptr;
            id_ = 0;
        }

      private:
        friend class EventBus;
        Subscription(EventBus& bus, const std::uint64_t id) noexcept : bus_(&bus), id_(id) {}
        EventBus* bus_{};
        std::uint64_t id_{};
    };

    EventBus() = default;
    EventBus(const EventBus&) = delete;
    EventBus& operator=(const EventBus&) = delete;

    /** Process-wide bus, defined in the Engine library so game modules share it. */
    [[nodiscard]] static EventBus& global();

    template <typename Event, typename Handler>
        requires std::invocable<Handler&, const Event&>
    [[nodiscard]] Subscription subscribe(Handler&& handler) {
        static_assert(!std::is_reference_v<Event> && !std::is_const_v<Event>,
                      "subscribe<T>: name the plain event type, e.g. subscribe<Damage>");
        return add(typeKey<Event>(), [fn = std::forward<Handler>(handler)](const void* payload) mutable {
            fn(*static_cast<const Event*>(payload));
        });
    }

    template <typename Handler>
        requires std::invocable<Handler&>
    [[nodiscard]] Subscription subscribe(const std::string_view name, Handler&& handler) {
        return add(nameKey(name), [fn = std::forward<Handler>(handler)](const void*) mutable { fn(); });
    }

    /** Delivers a typed event to every subscriber of its type. Strings publish a named event. */
    template <typename Event>
        requires(!std::convertible_to<const Event&, std::string_view>)
    void publish(const Event& event) {
        dispatch(typeKey<std::remove_cvref_t<Event>>(), &event);
    }

    /** Delivers a named event. */
    void publish(const std::string_view name) {
        dispatch(nameKey(name), nullptr);
    }

    template <typename Event> [[nodiscard]] std::size_t subscriberCount() const {
        return count(typeKey<Event>());
    }
    [[nodiscard]] std::size_t subscriberCount(const std::string_view name) const {
        return count(nameKey(name));
    }

  private:
    struct Handler final {
        std::uint64_t id{};
        bool active{true};
        std::function<void(const void*)> invoke;
    };

    // Keyed by the mangled type name rather than std::type_index: a game
    // module and the engine may hold distinct type_info objects for one type.
    template <typename Event> [[nodiscard]] static std::string typeKey() {
        return std::string{"type:"} + typeid(Event).name();
    }
    [[nodiscard]] static std::string nameKey(const std::string_view name) {
        return std::string{"name:"} + std::string{name};
    }

    Subscription add(std::string key, std::function<void(const void*)> invoke);
    void dispatch(const std::string& key, const void* payload);
    void remove(std::uint64_t id) noexcept;
    [[nodiscard]] std::size_t count(const std::string& key) const;

    std::unordered_map<std::string, std::vector<std::shared_ptr<Handler>>, TransparentStringHash, std::equal_to<>>
        handlers_;
    std::unordered_map<std::uint64_t, std::string> keysById_;
    std::uint64_t nextId_{};
};
} // namespace Engine
