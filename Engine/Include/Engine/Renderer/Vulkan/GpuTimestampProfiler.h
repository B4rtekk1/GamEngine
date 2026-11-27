#pragma once

#include "Engine/Renderer/Renderer.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>
#include <vulkan/vulkan.h>

namespace Engine {
/** Fence-safe, dynamically named Vulkan timestamp timeline collector. */
class GpuTimestampProfiler final {
  public:
    void create(VkPhysicalDevice physicalDevice, VkDevice device);
    void destroy() noexcept;
    void beginFrame(VkCommandBuffer commandBuffer, std::uint32_t frameIndex) const;
    void endFrame(VkCommandBuffer commandBuffer, std::uint32_t frameIndex) const;
    void markSubmitted(std::uint32_t frameIndex, std::uint64_t frameNumber) noexcept;
    [[nodiscard]] bool hasCompletedFrame() const noexcept;
    void beginZone(VkCommandBuffer commandBuffer, std::uint32_t frameIndex, ProfileNameId name) const;
    void endZone(VkCommandBuffer commandBuffer, std::uint32_t frameIndex) const;
    /** Debug-utils label only, for queues whose timestamps are not collected. */
    void beginLabel(VkCommandBuffer commandBuffer, ProfileNameId name) const;
    void endLabel(VkCommandBuffer commandBuffer) const;
    [[nodiscard]] std::optional<GpuProfileFrame> completedFrame(std::uint32_t frameIndex) const;
    /** Zones recorded until the prefix is cleared are named "<prefix><name>"
     * (a second view recording the same passes keeps its own entries). */
    void setZonePrefix(std::string prefix) {
        zonePrefix_ = std::move(prefix);
    }

  private:
    static constexpr std::uint32_t FramesInFlight = 2;
    static constexpr std::uint32_t MaxZonesPerFrame = 160;
    static constexpr std::uint32_t QueriesPerFrame = 2 + MaxZonesPerFrame * 2;
    struct PendingEvent final {
        ProfileNameId name{};
        std::uint16_t depth{};
    };
    [[nodiscard]] static constexpr std::uint32_t query(std::uint32_t frame, std::uint32_t local) noexcept {
        return frame * QueriesPerFrame + local;
    }

    VkDevice device_{VK_NULL_HANDLE};
    VkQueryPool queryPool_{VK_NULL_HANDLE};
    // Zones double as debug-utils labels so external GPU tools (Nsight,
    // RenderDoc) group work by the same pass names as the profile panel.
    PFN_vkCmdBeginDebugUtilsLabelEXT beginLabel_{};
    PFN_vkCmdEndDebugUtilsLabelEXT endLabel_{};
    float timestampPeriodNs_{};
    std::array<bool, FramesInFlight> submitted_{};
    mutable std::array<std::vector<PendingEvent>, FramesInFlight> events_;
    mutable std::array<std::vector<std::uint32_t>, FramesInFlight> zoneStack_;
    mutable std::array<std::uint32_t, FramesInFlight> suppressedZoneDepth_{};
    std::array<std::uint64_t, FramesInFlight> frameNumbers_{};
    mutable bool hasCompletedFrame_{};
    std::string zonePrefix_;
    mutable std::unordered_map<ProfileNameId, ProfileNameId> prefixedNames_;
    [[nodiscard]] ProfileNameId zoneName(ProfileNameId name) const;
};
} // namespace Engine
