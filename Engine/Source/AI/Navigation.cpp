#include "Engine/AI/Navigation.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace Engine::AI {

namespace {

glm::vec3 flat(const glm::vec3& v) {
    return {v.x, 0.0F, v.z};
}

float flatDistance(const glm::vec3& a, const glm::vec3& b) {
    return glm::length(glm::vec2(a.x - b.x, a.z - b.z));
}

glm::vec3 normalizeFlat(const glm::vec3& v) {
    const glm::vec3 f = flat(v);
    const float l = glm::length(f);
    return l > 1e-5F ? f / l : glm::vec3(0.0F);
}

} // namespace

// ---------------------------------------------------------------------------------------------
// PathCorridor
// ---------------------------------------------------------------------------------------------

void PathCorridor::setPath(const std::span<const PolyRef> path, const glm::vec3& position, const glm::vec3& target) {
    path_.assign(path.begin(), path.end());
    position_ = position;
    target_ = target;
}

void PathCorridor::clear() {
    path_.clear();
}

bool PathCorridor::isValid(const NavMesh& mesh, const std::size_t lookAhead) const {
    const std::size_t n = std::min(lookAhead, path_.size());
    for (std::size_t i = 0; i < n; ++i)
        if (!mesh.isValid(path_[i]))
            return false;
    return n > 0 && mesh.isValid(path_.back());
}

PathCorridor::Update PathCorridor::updateFromWorld(const NavMesh& mesh, const glm::vec3& worldPosition,
                                                   const NavFilter& filter) {
    if (path_.empty())
        return Update::Lost;
    NavPoint current = mesh.locate(worldPosition, 1.5F, filter);
    if (!current.valid())
        current = mesh.findNearestPoly(worldPosition, {1.0F, 2.0F, 1.0F}, filter);
    if (!current.valid())
        return Update::Lost;
    const std::size_t window = std::min<std::size_t>(path_.size(), 12);
    for (std::size_t i = 0; i < window; ++i) {
        if (path_[i] == current.poly) {
            path_.erase(path_.begin(), path_.begin() + static_cast<std::ptrdiff_t>(i));
            position_ = current.pos;
            return Update::Ok;
        }
    }
    // Pushed off the corridor (avoidance, a shove): rejoin it with a tiny local search.
    for (std::size_t k = std::min<std::size_t>(path_.size() - 1, 5); k >= 1; --k) {
        const NavPoint rejoin{path_[k], mesh.closestPointOnPoly(path_[k], target_)};
        PathSearch local(mesh, current, rejoin, filter, 96);
        while (local.step(32) == PathSearch::Status::Running) {
        }
        if (local.status() == PathSearch::Status::Succeeded) {
            std::vector<PolyRef> merged = local.corridor();
            merged.insert(merged.end(), path_.begin() + static_cast<std::ptrdiff_t>(k) + 1, path_.end());
            path_ = std::move(merged);
            position_ = current.pos;
            return Update::Ok;
        }
        if (k == 1)
            break;
    }
    return Update::Lost;
}

// ---------------------------------------------------------------------------------------------
// NavAgent
// ---------------------------------------------------------------------------------------------

bool NavAgent::moveTo(const NavMesh& mesh, const glm::vec3& from, const glm::vec3& to) {
    destination_ = to;
    destinationPoly_ = mesh.findNearestPoly(to, config_.searchExtents * 2.0F, config_.filter);
    if (!destinationPoly_.valid()) {
        state_ = State::Failed;
        return false;
    }
    stuckStrikes_ = 0;
    partial_ = false;
    traversal_.reset();
    state_ = State::Moving;
    requestSearch(mesh, from);
    return state_ == State::Moving;
}

void NavAgent::stop() {
    state_ = State::Idle;
    search_.reset();
    corridor_.clear();
    corners_.clear();
    traversal_.reset();
}

void NavAgent::requestSearch(const NavMesh& mesh, const glm::vec3& from) {
    NavPoint start = mesh.locate(from, 1.5F, config_.filter);
    if (!start.valid())
        start = mesh.findNearestPoly(from, config_.searchExtents, config_.filter);
    if (!start.valid() || !destinationPoly_.valid() || !mesh.isValid(destinationPoly_.poly)) {
        // The goal polygon may have been rebuilt since moveTo: look it up again.
        destinationPoly_ = mesh.findNearestPoly(destination_, config_.searchExtents * 2.0F, config_.filter);
        if (!start.valid() || !destinationPoly_.valid()) {
            search_.reset();
            state_ = State::Failed;
            return;
        }
    }
    search_ = std::make_unique<PathSearch>(mesh, start, destinationPoly_, config_.filter);
    nextRepathAt_ = time_ + config_.repathCooldown;
    ++repaths_;
}

void NavAgent::completeTraversal(const NavMesh& mesh, const glm::vec3& position) {
    traversal_.reset();
    if (state_ == State::Traversing)
        state_ = State::Moving;
    if (corridor_.updateFromWorld(mesh, position, config_.filter) == PathCorridor::Update::Lost)
        requestSearch(mesh, position);
    stuckClock_ = 0.0F;
    stuckAnchor_ = position;
}

NavAgent::Steering NavAgent::update(const NavMesh& mesh, const glm::vec3& position, const float dt,
                                    const int searchIterations) {
    Steering steering;
    time_ += dt;
    if (state_ != State::Moving)
        return steering;

    if (search_ != nullptr) {
        search_->step(searchIterations);
        if (search_->status() != PathSearch::Status::Running) {
            const PathSearch::Status status = search_->status();
            if (status == PathSearch::Status::Failed) {
                search_.reset();
                if (corridor_.empty()) {
                    state_ = State::Failed;
                    return steering;
                }
            } else {
                partial_ = status == PathSearch::Status::Partial;
                glm::vec3 target = destination_;
                const std::vector<PolyRef>& found = search_->corridor();
                if (partial_ && !found.empty())
                    target = mesh.closestPointOnPoly(found.back(), destination_);
                else if (!found.empty())
                    target = mesh.closestPointOnPoly(found.back(), destination_);
                corridor_.setPath(found, position, target);
                search_.reset();
            }
        }
    }
    if (corridor_.empty())
        return steering;

    if (!corridor_.isValid(mesh)) {
        // A tile under the route was rebuilt: re-plan from where we stand.
        if (search_ == nullptr && time_ >= nextRepathAt_)
            requestSearch(mesh, position);
        if (!corridor_.isValid(mesh, 1))
            return steering;
    }
    if (corridor_.updateFromWorld(mesh, position, config_.filter) == PathCorridor::Update::Lost) {
        if (search_ == nullptr && time_ >= nextRepathAt_)
            requestSearch(mesh, position);
        return steering;
    }

    corners_ = mesh.findStraightPath(corridor_.position(), corridor_.target(), corridor_.path(), 4);
    if (corners_.size() < 2) {
        state_ = State::Arrived;
        return steering;
    }

    const float toTarget = flatDistance(position, corridor_.target());
    const bool lastLeg = corners_.size() == 2 && (corners_.back().flags & PathFlag::End) != 0;
    if (lastLeg && toTarget <= config_.arriveRadius) {
        state_ = State::Arrived;
        corners_.clear();
        return steering;
    }

    // Off-mesh link: when the next corner is its take-off point and we are on it, hand over.
    if ((corners_[1].flags & PathFlag::OffMeshStart) != 0 && corners_.size() >= 3 &&
        flatDistance(position, corners_[1].pos) < std::max(0.45F, config_.radius + 0.1F)) {
        traversal_ = Traversal{corners_[1].kind, corners_[1].pos, corners_[2].pos, corners_[1].offMeshId};
        state_ = State::Traversing;
        return steering;
    }

    // Smooth steering direction: bend towards the corner after next without cutting it.
    glm::vec3 dir0 = flat(corners_[1].pos - position);
    const float len0 = glm::length(dir0);
    glm::vec3 direction = len0 > 1e-4F ? dir0 / len0 : glm::vec3(0.0F);
    if (corners_.size() > 2 && (corners_[1].flags & PathFlag::OffMeshStart) == 0 && len0 > 1e-4F) {
        const glm::vec3 dir1 = normalizeFlat(corners_[2].pos - position);
        const glm::vec3 blended = dir0 - dir1 * len0 * 0.5F;
        const glm::vec3 smooth = normalizeFlat(blended);
        if (glm::length(smooth) > 0.0F && len0 > config_.radius)
            direction = smooth;
    }
    steering.valid = true;
    steering.direction = direction;
    steering.nextCorner = corners_[1].pos;
    float remaining = 0.0F;
    for (std::size_t i = 1; i < corners_.size(); ++i)
        remaining += flatDistance(corners_[i - 1].pos, corners_[i].pos);
    steering.remaining = remaining;
    float scale = 1.0F;
    if (lastLeg)
        scale = std::clamp(toTarget / config_.slowRadius, 0.35F, 1.0F);
    steering.speedScale = scale;

    // Stuck detection: trying to move, going nowhere.
    stuckClock_ += dt;
    if (stuckClock_ >= config_.stuckSeconds) {
        if (flatDistance(position, stuckAnchor_) < config_.stuckDistance) {
            if (++stuckStrikes_ >= 3) {
                state_ = State::Failed;
                steering = {};
                return steering;
            }
            if (search_ == nullptr)
                requestSearch(mesh, position);
        } else {
            stuckStrikes_ = 0;
        }
        stuckClock_ = 0.0F;
        stuckAnchor_ = position;
    }
    return steering;
}

// ---------------------------------------------------------------------------------------------
// Avoidance
// ---------------------------------------------------------------------------------------------

namespace {

/** Time until a disc moving with `v` (relative) at `p` (relative offset) touches radius `r`; huge if never. */
float timeToCollision(const glm::vec2& p, const glm::vec2& v, const float r) {
    const float c = glm::dot(p, p) - r * r;
    const float a = glm::dot(v, v);
    const float b = glm::dot(p, v);
    if (c < 0.0F) // already overlapping: only a problem if still closing in
        return b > 0.0F ? 0.0F : 1e9F;
    if (a < 1e-8F || b <= 0.0F)
        return 1e9F;
    const float discriminant = b * b - a * c;
    if (discriminant < 0.0F)
        return 1e9F;
    return std::max(0.0F, (b - std::sqrt(discriminant)) / a);
}

} // namespace

glm::vec2 avoidNeighbors(const glm::vec2& position, const float radius, const glm::vec2& currentVelocity,
                         const glm::vec2& desiredVelocity, const float maxSpeed,
                         const std::span<const AvoidanceNeighbor> neighbors, const AvoidanceParams& params) {
    if (neighbors.empty() || maxSpeed <= 1e-4F)
        return desiredVelocity;
    const float desiredLength = glm::length(desiredVelocity);
    const glm::vec2 forward = desiredLength > 1e-4F ? desiredVelocity / desiredLength : glm::vec2(1.0F, 0.0F);
    const glm::vec2 left{-forward.y, forward.x};

    float bestScore = std::numeric_limits<float>::max();
    glm::vec2 best = desiredVelocity;
    const auto evaluate = [&](const glm::vec2& candidate) {
        float tmin = params.horizon;
        for (const AvoidanceNeighbor& n : neighbors)
            tmin = std::min(tmin, timeToCollision(n.position - position, candidate - n.velocity, radius + n.radius));
        // Grows sharply as the predicted impact gets close (1/t), zero at the horizon.
        const float imminence = std::max(0.0F, params.horizon / (tmin + 0.1F) - params.horizon / (params.horizon + 0.1F));
        float score = params.desiredWeight * glm::length(candidate - desiredVelocity) / maxSpeed +
                      params.currentWeight * glm::length(candidate - currentVelocity) / maxSpeed +
                      params.collisionWeight * imminence;
        score += params.rightBias * std::max(0.0F, glm::dot(candidate, left)) / maxSpeed;
        if (score < bestScore) {
            bestScore = score;
            best = candidate;
        }
    };
    evaluate(desiredVelocity);
    evaluate(glm::vec2(0.0F));
    for (int ring = 1; ring <= params.rings; ++ring) {
        const float speed = maxSpeed * static_cast<float>(ring) / static_cast<float>(params.rings);
        for (int a = 0; a < params.angles; ++a) {
            const float angle = 6.2831853F * static_cast<float>(a) / static_cast<float>(params.angles);
            evaluate(glm::vec2(std::cos(angle), std::sin(angle)) * speed);
        }
    }
    return best;
}

} // namespace Engine::AI
