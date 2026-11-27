#pragma once

/**
 * @file Debris.h
 * @brief Visual destruction fragments (DebrisManager).
 *
 * Chips, shards, splinters and flakes thrown out of impacts are not physics
 * bodies: a lightweight particle simulation (gravity, drag, one ground probe
 * per burst, bounce and friction) moves them. They come from fixed pools,
 * one per shape, created once per scene; every fragment of a shape shares
 * one mesh, so the GPU-driven renderer draws a pool as instances of that
 * mesh, and spawning or retiring a fragment changes only its transform and
 * material (no renderer topology change, no allocation).
 */

#include "Engine/Destruction/MaterialModel.h"
#include "Engine/Math/Vec3.h"
#include "Engine/Renderer/Materials/PBRMaterial.h"

namespace Engine {
class Scene;
}

namespace Engine::Destruction {

struct FragmentBurst final {
    Vec3 point;
    /** Surface normal at the impact: fragments leave on this side. */
    Vec3 normal{0.0F, 1.0F, 0.0F};
    /** Direction of the hit (the incoming shot); fragments spray around its reflection. */
    Vec3 direction{0.0F, -1.0F, 0.0F};
    DebrisShape shape = DebrisShape::Rock;
    int count = 6;
    /** Edge length range of a fragment, metres. */
    float sizeMin = 0.004F;
    float sizeMax = 0.02F;
    /** Launch speed, m/s. */
    float speed = 3.0F;
    float lifeMin = 0.6F;
    float lifeMax = 1.6F;
    /** Look of the material it came from; per-fragment brightness varies by `variation`. */
    PBRMaterial material{};
    float variation = 0.1F;
    /** Probe the ground under the burst so fragments bounce and settle (one raycast per burst). */
    bool collide = true;
};

/** Throws a burst of fragments; the oldest live fragments of that shape are reused when the pool is full. */
void emitFragments(Scene& scene, const FragmentBurst& burst);

struct FragmentStats final {
    int active{};
    int pooled{};
    /** Ground probes (raycasts) so far. */
    std::uint64_t probes{};
};
[[nodiscard]] FragmentStats fragmentStats(const Scene& scene);

} // namespace Engine::Destruction
