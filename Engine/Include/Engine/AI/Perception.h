#pragma once

/**
 * @file Perception.h
 * @brief Sight, hearing and target memory for AI agents (pure logic, no scene access).
 *
 * The scene layer feeds in raycast results; this file turns them into awareness. Awareness is a 0..1
 * meter per target (Splinter Cell / Far Cry style): it fills faster when the target is close, centred
 * in the view cone, fully exposed and loud/bright; it drains when the target is out of sight. At 1 the
 * agent knows. Hearing and damage raise it directly. Memory keeps the last known position so the
 * agent can search instead of forgetting instantly.
 */

#include <glm/glm.hpp>

#include <cstdint>
#include <vector>

namespace Engine::AI {

enum class StimulusType : std::uint8_t { Gunshot, Footstep, Explosion, Voice, Impact, Damage, Alert };

struct Stimulus final {
    StimulusType type = StimulusType::Footstep;
    glm::vec3 position{};
    /** Distance in metres at which the sound is still clearly heard, before occlusion. */
    float loudness = 10.0F;
    std::uint64_t source = 0;
    std::uint8_t sourceFaction = 0;
    float time = 0.0F;
};

struct SightParams final {
    float range = 70.0F;
    /** Full horizontal field of view in degrees. */
    float fov = 110.0F;
    /** Inside this radius the agent notices things all around it. */
    float peripheralRange = 4.0F;
    /** Vertical half angle limit in degrees. */
    float verticalHalfAngle = 55.0F;
};

struct SightSample final {
    glm::vec3 eye{};
    glm::vec3 forward{0, 0, -1};
    glm::vec3 target{};
    /** Multiplies the range at which the target is noticed (crouched 0.6, sprinting 1.3, camouflage < 1). */
    float stealth = 1.0F;
    /** Fraction of the target visible (0 fully hidden, 1 fully exposed). */
    float exposure = 1.0F;
    /** 0 dark .. 1 bright; scales the effective range between 0.5x and 1x. */
    float light = 1.0F;
    /** Alert agents see further (1 = calm, up to ~1.4 in combat). */
    float alertness = 1.0F;
};

/** 0 when out of cone/range/occluded, up to 1 for an exposed target right in front of the agent. */
[[nodiscard]] float sightStrength(const SightParams& params, const SightSample& sample) noexcept;

struct AwarenessParams final {
    /** Seconds to fully notice an exposed target at point blank. */
    float reactionTime = 0.6F;
    /** Awareness lost per second when not perceiving the target. */
    float decayPerSecond = 0.12F;
};

/** One integration step of the awareness meter. */
[[nodiscard]] float stepAwareness(float awareness, float strength, float dt, const AwarenessParams& params) noexcept;

/** 0..1 how well a sound is heard (distance falloff, `occlusion` 0..1 muffles it), scaled by hearing skill. */
[[nodiscard]] float hearingStrength(const Stimulus& stimulus, const glm::vec3& listener, float hearingScale,
                                    float occlusion) noexcept;

struct TargetRecord final {
    std::uint64_t id = 0;
    std::uint8_t faction = 0;
    glm::vec3 lastKnownPosition{};
    glm::vec3 lastKnownVelocity{};
    float awareness = 0.0F;
    float lastSeenTime = -1e9F;
    float lastHeardTime = -1e9F;
    float firstNoticedTime = -1e9F;
    float distance = 1e9F;
    bool visible = false;
    /** Awareness reached 1 at some point (a real sighting, not just a noise). */
    bool confirmed = false;
    /** Threat ranking set by the scene layer (distance, weapon, who it is shooting at). */
    float threat = 0.0F;
    /** Last time line of sight to it was actually tested (the scene layer spreads its ray budget). */
    float lastSampled = -1e9F;
};

class PerceptionMemory final {
  public:
    [[nodiscard]] TargetRecord& touch(std::uint64_t id, std::uint8_t faction);
    [[nodiscard]] TargetRecord* find(std::uint64_t id) noexcept;
    [[nodiscard]] const TargetRecord* find(std::uint64_t id) const noexcept;
    void forget(std::uint64_t id);
    void clear() {
        records_.clear();
    }
    /** Drops records unseen for `memorySeconds`. Call once per update. */
    void update(float now, float memorySeconds);
    [[nodiscard]] const std::vector<TargetRecord>& records() const noexcept {
        return records_;
    }
    [[nodiscard]] std::vector<TargetRecord>& records() noexcept {
        return records_;
    }
    /** Highest threat among records with awareness >= minimumAwareness; null when none. */
    [[nodiscard]] const TargetRecord* best(float minimumAwareness) const noexcept;

  private:
    std::vector<TargetRecord> records_;
};

} // namespace Engine::AI
