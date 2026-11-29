#pragma once

#include "Engine/Math/Vec3.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace Engine {
class Scene;
}

namespace Engine::TerrainStreaming {

/**
 * Keeps the tiles of every TerrainStreamerComponent in sync with the camera:
 * builds missing tiles on worker threads, creates their entities on the
 * calling thread (a few per frame), swaps LOD when the camera moves, and
 * removes tiles that fell out of range. Call once per frame, on the main
 * thread, after gameplay and before the physics step.
 */
void update(Scene& scene, float deltaTime);

/**
 * Streams around this point instead of the primary camera (an editor camera,
 * or a game that streams around the player's body). nullopt: use the camera.
 */
void setFocus(const std::optional<Vec3>& focus);

struct Stats final {
    std::size_t residentTiles{};
    std::size_t collidingTiles{};
    std::size_t pendingJobs{};
    /** Prop (building) entities alive, and props read from disk but not yet created. */
    std::size_t propEntities{};
    std::size_t propsPending{};
    std::size_t tilesLoaded{};   // created since start
    std::size_t tilesDestroyed{};
    /** Finished tile builds dropped because the camera moved on before they were applied. */
    std::size_t tilesDiscarded{};
    /** Triangles drawn by resident tile meshes. */
    std::size_t triangles{};
    float lastApplyMs{};
    float worstApplyMs{};
};

/** Sum over every streamer in the scene. */
[[nodiscard]] Stats stats(Scene& scene);

} // namespace Engine::TerrainStreaming
