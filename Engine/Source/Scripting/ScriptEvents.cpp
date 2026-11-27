#include "Engine/Scripting/ScriptEvents.h"

#include <algorithm>

namespace Engine {
EventBus& EventBus::global() {
    static EventBus bus;
    return bus;
}

EventBus::Subscription EventBus::add(std::string key, std::function<void(const void*)> invoke) {
    const auto id = ++nextId_;
    auto handler = std::make_shared<Handler>();
    handler->id = id;
    handler->invoke = std::move(invoke);
    keysById_.emplace(id, key);
    handlers_[std::move(key)].push_back(std::move(handler));
    return Subscription{*this, id};
}

void EventBus::dispatch(const std::string& key, const void* payload) {
    const auto found = handlers_.find(key);
    if (found == handlers_.end() || found->second.empty())
        return;
    // Deliver to a snapshot: handlers may subscribe or unsubscribe meanwhile.
    // A handler removed during delivery is marked inactive and skipped.
    const auto snapshot = found->second;
    for (const auto& handler : snapshot) {
        if (handler->active)
            handler->invoke(payload);
    }
}

void EventBus::remove(const std::uint64_t id) noexcept {
    const auto key = keysById_.find(id);
    if (key == keysById_.end())
        return;
    if (const auto list = handlers_.find(key->second); list != handlers_.end()) {
        auto& handlers = list->second;
        for (const auto& handler : handlers) {
            if (handler->id == id)
                handler->active = false;
        }
        std::erase_if(handlers, [id](const auto& handler) { return handler->id == id; });
        if (handlers.empty())
            handlers_.erase(list);
    }
    keysById_.erase(key);
}

std::size_t EventBus::count(const std::string& key) const {
    const auto found = handlers_.find(key);
    return found == handlers_.end() ? 0 : found->second.size();
}
} // namespace Engine
