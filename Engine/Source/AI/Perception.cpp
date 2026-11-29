#include "Engine/AI/Perception.h"

#include <algorithm>
#include <cmath>

namespace Engine::AI {

float sightStrength(const SightParams& params, const SightSample& sample) noexcept {
    const glm::vec3 delta = sample.target - sample.eye;
    const float distance = glm::length(delta);
    if (distance < 1e-3F)
        return sample.exposure;
    const float lightScale = 0.5F + 0.5F * std::clamp(sample.light, 0.0F, 1.0F);
    const float effectiveRange = params.range * std::max(sample.stealth, 0.0F) * lightScale *
                                 std::max(sample.alertness, 0.1F);
    if (distance > effectiveRange || sample.exposure <= 0.0F)
        return 0.0F;
    const glm::vec3 direction = delta / distance;
    const bool peripheral = distance <= params.peripheralRange * std::max(sample.stealth, 0.2F);
    float angleWeight = 1.0F;
    if (!peripheral) {
        const glm::vec3 flatForward = glm::normalize(glm::vec3(sample.forward.x, 0.0F, sample.forward.z) +
                                                     glm::vec3(1e-6F, 0.0F, 0.0F));
        const glm::vec3 flatDirection = glm::normalize(glm::vec3(direction.x, 0.0F, direction.z) +
                                                       glm::vec3(1e-6F, 0.0F, 0.0F));
        const float halfFov = glm::radians(params.fov * 0.5F);
        const float horizontal = std::acos(std::clamp(glm::dot(flatForward, flatDirection), -1.0F, 1.0F));
        if (horizontal > halfFov)
            return 0.0F;
        const float vertical = std::asin(std::clamp(direction.y, -1.0F, 1.0F));
        if (std::abs(vertical) > glm::radians(params.verticalHalfAngle))
            return 0.0F;
        // Full attention in the middle of the cone, half at its edge.
        angleWeight = 1.0F - 0.5F * (horizontal / halfFov);
    }
    const float distanceWeight = 1.0F - 0.75F * std::clamp(distance / effectiveRange, 0.0F, 1.0F);
    return std::clamp(angleWeight * distanceWeight * sample.exposure, 0.0F, 1.0F);
}

float stepAwareness(const float awareness, const float strength, const float dt, const AwarenessParams& params) noexcept {
    if (strength > 0.0F) {
        // strength 1 fills the meter in reactionTime; far/edge-of-view targets take proportionally longer.
        const float rate = strength * strength / std::max(params.reactionTime, 0.05F) + strength * 0.2F;
        return std::min(1.0F, awareness + rate * dt);
    }
    return std::max(0.0F, awareness - params.decayPerSecond * dt);
}

float hearingStrength(const Stimulus& stimulus, const glm::vec3& listener, const float hearingScale,
                      const float occlusion) noexcept {
    const float reach = stimulus.loudness * std::max(hearingScale, 0.0F) * (1.0F - 0.55F * std::clamp(occlusion, 0.0F, 1.0F));
    if (reach <= 0.0F)
        return 0.0F;
    const float distance = glm::distance(stimulus.position, listener);
    if (distance >= reach)
        return 0.0F;
    const float t = 1.0F - distance / reach;
    return t * t * (3.0F - 2.0F * t); // smoothstep: sharp loud events, soft edges
}

TargetRecord& PerceptionMemory::touch(const std::uint64_t id, const std::uint8_t faction) {
    if (TargetRecord* existing = find(id))
        return *existing;
    TargetRecord record;
    record.id = id;
    record.faction = faction;
    records_.push_back(record);
    return records_.back();
}

TargetRecord* PerceptionMemory::find(const std::uint64_t id) noexcept {
    for (TargetRecord& r : records_)
        if (r.id == id)
            return &r;
    return nullptr;
}

const TargetRecord* PerceptionMemory::find(const std::uint64_t id) const noexcept {
    for (const TargetRecord& r : records_)
        if (r.id == id)
            return &r;
    return nullptr;
}

void PerceptionMemory::forget(const std::uint64_t id) {
    std::erase_if(records_, [&](const TargetRecord& r) { return r.id == id; });
}

void PerceptionMemory::update(const float now, const float memorySeconds) {
    std::erase_if(records_, [&](const TargetRecord& r) {
        const float last = std::max(r.lastSeenTime, r.lastHeardTime);
        return !r.visible && r.awareness <= 0.0F && now - last > memorySeconds;
    });
}

const TargetRecord* PerceptionMemory::best(const float minimumAwareness) const noexcept {
    const TargetRecord* result = nullptr;
    for (const TargetRecord& r : records_) {
        if (r.awareness < minimumAwareness)
            continue;
        if (result == nullptr || r.threat > result->threat)
            result = &r;
    }
    return result;
}

} // namespace Engine::AI
