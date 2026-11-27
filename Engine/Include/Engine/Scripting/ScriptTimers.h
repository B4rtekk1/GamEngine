#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace Engine {
/** Identifies a timer created by Script::after() or Script::every(). 0 is never a live timer. */
using TimerId = std::uint32_t;
inline constexpr TimerId NullTimerId = 0;

/**
 * Delayed and repeating callbacks owned by one script.
 *
 * Timers advance with the script's (scaled) frame delta, immediately before
 * onUpdate, and only while the script is enabled. A callback may freely
 * create or cancel timers, including its own. Destroying the script drops
 * every pending timer.
 */
class ScriptTimers final {
  public:
    /** Runs `callback` once, `delaySeconds` from now. */
    TimerId after(const float delaySeconds, std::function<void()> callback) {
        return add(std::max(delaySeconds, 0.0F), 0.0F, false, std::move(callback));
    }

    /**
     * Runs `callback` every `intervalSeconds`, the first time one interval from
     * now. An interval of zero or less runs it once per frame. A long frame
     * catches up by running it several times, at most MaxCatchUp.
     */
    TimerId every(const float intervalSeconds, std::function<void()> callback) {
        const float interval = std::max(intervalSeconds, 0.0F);
        return add(interval, interval, true, std::move(callback));
    }

    /** Cancels a pending timer. Returns false when it already finished or never existed. */
    bool cancel(const TimerId id) noexcept {
        for (auto* list : {&timers_, &pending_}) {
            for (auto& timer : *list) {
                if (timer.id == id && !timer.cancelled) {
                    timer.cancelled = true;
                    if (!ticking_)
                        compact();
                    return true;
                }
            }
        }
        return false;
    }

    /** Cancels every pending timer. */
    void clear() noexcept {
        for (auto* list : {&timers_, &pending_})
            for (auto& timer : *list)
                timer.cancelled = true;
        if (!ticking_)
            compact();
    }

    [[nodiscard]] bool active(const TimerId id) const noexcept {
        for (const auto* list : {&timers_, &pending_})
            for (const auto& timer : *list)
                if (timer.id == id)
                    return !timer.cancelled;
        return false;
    }

    [[nodiscard]] std::size_t size() const noexcept {
        std::size_t count = 0;
        for (const auto* list : {&timers_, &pending_})
            count += static_cast<std::size_t>(std::ranges::count_if(*list, [](const Timer& t) { return !t.cancelled; }));
        return count;
    }

    /** Advances every timer and runs the due callbacks. Called by ScriptSystem. */
    void tick(const float deltaSeconds) {
        if (timers_.empty() && pending_.empty())
            return;
        const float delta = std::max(deltaSeconds, 0.0F);
        ticking_ = true;
        // Restore the bookkeeping even when a callback throws.
        struct Finish final {
            ScriptTimers& owner;
            ~Finish() {
                owner.ticking_ = false;
                owner.compact();
            }
        } finish{*this};

        // Timers created by a callback land in pending_, so timers_ never
        // reallocates while a callback stored in it is running.
        for (std::size_t index = 0; index < timers_.size(); ++index) {
            if (timers_[index].cancelled)
                continue;
            timers_[index].remaining -= delta;
            int runs = 0;
            while (!timers_[index].cancelled && timers_[index].remaining <= 0.0F) {
                auto& timer = timers_[index];
                if (!timer.repeat)
                    timer.cancelled = true; // finished; a re-entrant cancel() then reports false
                else if (timer.interval > 0.0F)
                    timer.remaining += timer.interval;
                else
                    timer.remaining = 0.0F;
                timer.callback();
                if (!timers_[index].repeat || timers_[index].interval <= 0.0F || ++runs >= MaxCatchUp)
                    break;
            }
            if (timers_[index].repeat && timers_[index].remaining <= 0.0F && timers_[index].interval > 0.0F)
                timers_[index].remaining = timers_[index].interval; // drop the backlog beyond MaxCatchUp
        }
    }

    static constexpr int MaxCatchUp = 8;

  private:
    struct Timer final {
        TimerId id{};
        float remaining{};
        float interval{};
        bool repeat{};
        bool cancelled{};
        std::function<void()> callback;
    };

    TimerId add(const float delay, const float interval, const bool repeat, std::function<void()> callback) {
        if (!callback)
            return NullTimerId;
        if (++nextId_ == NullTimerId)
            ++nextId_;
        auto& list = ticking_ ? pending_ : timers_;
        list.push_back(Timer{.id = nextId_,
                             .remaining = delay,
                             .interval = interval,
                             .repeat = repeat,
                             .cancelled = false,
                             .callback = std::move(callback)});
        return nextId_;
    }

    void compact() noexcept {
        std::erase_if(timers_, [](const Timer& timer) { return timer.cancelled; });
        for (auto& timer : pending_)
            if (!timer.cancelled)
                timers_.push_back(std::move(timer));
        pending_.clear();
    }

    std::vector<Timer> timers_;
    std::vector<Timer> pending_;
    TimerId nextId_{NullTimerId};
    bool ticking_{};
};
} // namespace Engine
