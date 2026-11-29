#pragma once

/**
 * @file Navigation.h
 * @brief Per-agent path following (corridor + funnel steering) and local avoidance.
 *
 * NavAgent keeps a polygon corridor and recomputes the first few "corners" of the funnel path every
 * update, so the route is always the taut string from where the agent really is (Detour crowd style):
 * physics pushes, avoidance and tile rebuilds never leave the agent with a stale polyline.
 * Searches are sliced: the owner passes an iteration budget so a hundred agents repathing at once
 * cost a bounded amount per frame.
 */

#include "Engine/AI/NavMesh.h"

#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace Engine::AI {

class PathCorridor final {
  public:
    enum class Update : std::uint8_t { Ok, Lost };

    void setPath(std::span<const PolyRef> path, const glm::vec3& position, const glm::vec3& target);
    void clear();
    [[nodiscard]] bool empty() const noexcept {
        return path_.empty();
    }
    [[nodiscard]] const std::vector<PolyRef>& path() const noexcept {
        return path_;
    }
    [[nodiscard]] const glm::vec3& position() const noexcept {
        return position_;
    }
    [[nodiscard]] const glm::vec3& target() const noexcept {
        return target_;
    }
    /** True while the first `lookAhead` polygons still exist (no tile was rebuilt under us). */
    [[nodiscard]] bool isValid(const NavMesh& mesh, std::size_t lookAhead = 10) const;
    /** Moves the corridor start to the agent's real position, trimming the polygons already passed. */
    Update updateFromWorld(const NavMesh& mesh, const glm::vec3& worldPosition, const NavFilter& filter);

  private:
    std::vector<PolyRef> path_;
    glm::vec3 position_{};
    glm::vec3 target_{};
};

struct NavAgentConfig final {
    float radius = 0.4F;
    /** Distance at which the destination counts as reached. */
    float arriveRadius = 0.35F;
    /** Within this distance of the destination the agent slows down. */
    float slowRadius = 1.5F;
    float repathCooldown = 0.5F;
    /** Declared stuck when it moved less than stuckDistance in stuckSeconds while trying to move. */
    float stuckSeconds = 1.6F;
    float stuckDistance = 0.25F;
    glm::vec3 searchExtents{1.5F, 2.5F, 1.5F};
    NavFilter filter{};
};

class NavAgent final {
  public:
    enum class State : std::uint8_t { Idle, Moving, Traversing, Arrived, Failed };

    struct Steering final {
        bool valid = false;
        /** Unit vector (xz) the agent wants to walk along. */
        glm::vec3 direction{};
        /** 0..1 fraction of the agent's maximum speed (slows for arrival and sharp corners). */
        float speedScale = 0.0F;
        glm::vec3 nextCorner{};
        /** Distance along the funnel path still to cover (first corners only; lower bound). */
        float remaining = 0.0F;
    };

    struct Traversal final {
        OffMeshKind kind = OffMeshKind::Jump;
        glm::vec3 start{};
        glm::vec3 end{};
        std::uint32_t id = 0;
    };

    void configure(const NavAgentConfig& config) {
        config_ = config;
    }
    [[nodiscard]] const NavAgentConfig& config() const noexcept {
        return config_;
    }

    /** Starts (or restarts) a trip. Returns false when `from` or `to` is nowhere near the mesh. */
    bool moveTo(const NavMesh& mesh, const glm::vec3& from, const glm::vec3& to);
    void stop();

    /**
     * Advances the agent. `searchIterations` is this agent's A* budget for the call.
     * `position` is where the body really is (physics decides, not us).
     */
    Steering update(const NavMesh& mesh, const glm::vec3& position, float dt, int searchIterations);

    [[nodiscard]] State state() const noexcept {
        return state_;
    }
    [[nodiscard]] bool searching() const noexcept {
        return search_ != nullptr;
    }
    /** True when the destination could only be approached (the goal is not connected). */
    [[nodiscard]] bool partial() const noexcept {
        return partial_;
    }
    [[nodiscard]] const glm::vec3& destination() const noexcept {
        return destination_;
    }
    [[nodiscard]] const std::optional<Traversal>& traversal() const noexcept {
        return traversal_;
    }
    /** The owner finished moving the body across the off-mesh link. */
    void completeTraversal(const NavMesh& mesh, const glm::vec3& position);
    [[nodiscard]] const std::vector<PathPoint>& corners() const noexcept {
        return corners_;
    }
    [[nodiscard]] const PathCorridor& corridor() const noexcept {
        return corridor_;
    }
    [[nodiscard]] int repathCount() const noexcept {
        return repaths_;
    }

  private:
    void requestSearch(const NavMesh& mesh, const glm::vec3& from);

    NavAgentConfig config_{};
    State state_ = State::Idle;
    PathCorridor corridor_;
    std::unique_ptr<PathSearch> search_;
    std::vector<PathPoint> corners_;
    std::optional<Traversal> traversal_;
    glm::vec3 destination_{};
    NavPoint destinationPoly_{};
    bool partial_ = false;
    float time_ = 0.0F;
    float nextRepathAt_ = 0.0F;
    float stuckClock_ = 0.0F;
    glm::vec3 stuckAnchor_{};
    int stuckStrikes_ = 0;
    int repaths_ = 0;
};

// ---------------------------------------------------------------------------------------------
// Local avoidance
// ---------------------------------------------------------------------------------------------

struct AvoidanceNeighbor final {
    glm::vec2 position{};
    glm::vec2 velocity{};
    float radius = 0.4F;
};

struct AvoidanceParams final {
    /** Seconds of look-ahead for predicted collisions. */
    float horizon = 2.0F;
    int rings = 3;
    int angles = 16;
    float desiredWeight = 2.0F;
    float currentWeight = 0.75F;
    float collisionWeight = 4.0F;
    /** Prefer passing neighbours on the right (breaks head-on symmetry). */
    float rightBias = 0.35F;
};

/**
 * Picks a velocity near `desired` that avoids the neighbours' predicted paths (velocity-obstacle style
 * sampling, as in Detour's ObstacleAvoidance). All vectors are in the xz plane.
 */
[[nodiscard]] glm::vec2 avoidNeighbors(const glm::vec2& position, float radius, const glm::vec2& currentVelocity,
                                       const glm::vec2& desiredVelocity, float maxSpeed,
                                       std::span<const AvoidanceNeighbor> neighbors,
                                       const AvoidanceParams& params = {});

} // namespace Engine::AI
