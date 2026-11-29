#pragma once

#include <cmath>
#include <cstdint>
#include <glm/mat4x4.hpp>
#include <glm/vec4.hpp>

namespace Engine {
// Reuse depth only when the projection changes by whole virtual pages.
// In particular, even a small depth/basis change requires rerasterization.
inline bool vsmClipPageShift(const glm::mat4& previous, const glm::mat4& current, std::uint32_t pagesPerAxis,
                             std::int32_t& shiftX, std::int32_t& shiftY) noexcept {
    for (glm::length_t column = 0; column < 4; ++column)
        for (glm::length_t row = 0; row < 4; ++row) {
            if (!std::isfinite(previous[column][row]) || !std::isfinite(current[column][row]))
                return false;
            if (column == 3 && (row == 0 || row == 1))
                continue;
            if (previous[column][row] != current[column][row])
                return false;
        }
    if (previous[3][3] == 0.0F || current[3][3] == 0.0F)
        return false;
    const glm::vec2 delta = (glm::vec2(current[3]) / current[3][3] - glm::vec2(previous[3]) / previous[3][3]) *
                            (0.5F * static_cast<float>(pagesPerAxis));
    // Out-of-range shifts cannot retain any page and must not be cast to int.
    if (!std::isfinite(delta.x) || !std::isfinite(delta.y) || std::abs(delta.x) >= pagesPerAxis ||
        std::abs(delta.y) >= pagesPerAxis)
        return false;
    shiftX = static_cast<std::int32_t>(std::round(delta.x));
    shiftY = static_cast<std::int32_t>(std::round(delta.y));
    return std::abs(delta.x - shiftX) < 1.0e-3F && std::abs(delta.y - shiftY) < 1.0e-3F;
}

// Keep the admitted resident working set stable under oversubscription.
// Cycling misses ahead of residents causes endless eviction and flicker.
inline bool vsmRequestBefore(std::uint32_t left, std::uint32_t right, bool leftResident, bool rightResident,
                             bool leftDeferred, bool rightDeferred, std::uint32_t pagesPerLevel) noexcept {
    if (left / pagesPerLevel != right / pagesPerLevel)
        return left / pagesPerLevel < right / pagesPerLevel;
    if (leftResident != rightResident)
        return leftResident;
    if (leftDeferred != rightDeferred)
        return leftDeferred;
    return left < right;
}

// Receiver feedback oscillates with the temporal jitter sequence. When the
// atlas is oversubscribed, a tile missing from one frame's admitted set is
// otherwise evicted and re-rendered a few frames later, forever. Only tiles
// unused for a short grace period may be replaced; the miss keeps sampling
// its resident coarser level meanwhile.
inline constexpr std::uint64_t VsmMinimumEvictionAge = 8;

inline bool vsmPageEvictable(std::uint64_t lastUsed, std::uint64_t cacheClock) noexcept {
    return cacheClock >= lastUsed && cacheClock - lastUsed >= VsmMinimumEvictionAge;
}

// Virtual pages [first, last] along one axis that a caster spanning
// [low, high] (clip-map UV) can have written. Pages are rasterized without a
// border and casters are not offset in light space, so only the footprint
// plus `margin` (a texel, for rounding) is stale when it changes.
inline void vsmDirtyPageSpan(const float low, const float high, const std::int32_t pagesPerAxis, const float margin,
                             std::int32_t& first, std::int32_t& last) noexcept {
    const auto page = [&](const float uv) {
        const float clamped = uv < 0.0F ? 0.0F : (uv > 1.0F ? 1.0F : uv);
        const auto index = static_cast<std::int32_t>(std::floor(clamped * static_cast<float>(pagesPerAxis)));
        return index < 0 ? 0 : (index > pagesPerAxis - 1 ? pagesPerAxis - 1 : index);
    };
    first = page(low - margin);
    last = page(high + margin);
}

// Dirty pages of coarse levels (>= firstThrottledLevel) are refreshed at most
// every 2^min(level - firstThrottledLevel + 1, 3) frames. They stay dirty
// until refreshed, so the final state always lands; continuous motion just
// redraws the large, expensive coarse pages less often.
inline bool vsmRefreshThrottled(const std::uint32_t level, const std::uint32_t firstThrottledLevel,
                                const std::uint64_t cacheClock, const std::uint64_t lastRendered) noexcept {
    if (level < firstThrottledLevel || cacheClock < lastRendered)
        return false;
    const std::uint32_t step = level - firstThrottledLevel + 1U;
    const std::uint64_t period = std::uint64_t{1} << (step < 3U ? step : 3U);
    return cacheClock - lastRendered < period;
}

inline bool vsmRefreshBefore(std::uint32_t left, std::uint32_t right, std::uint64_t leftRendered,
                             std::uint64_t rightRendered, std::uint32_t leftLevel, std::uint32_t rightLevel) noexcept {
    if (leftRendered != rightRendered)
        return leftRendered < rightRendered;
    if (leftLevel != rightLevel)
        return leftLevel > rightLevel;
    return left < right;
}
} // namespace Engine
