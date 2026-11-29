#pragma once

/**
 * @file NavMesh.h
 * @brief Tiled navigation mesh: voxel based build, A* + funnel queries, off-mesh links.
 *
 * Design (AAA-style, dependency free):
 *  - The world is cut into square tiles (settings().tileCells cells wide) aligned to the origin, so a
 *    tile is rebuilt on its own: destruction, streamed terrain and moving props only touch the tiles
 *    they overlap. Building a tile is a pure function of its geometry (buildTile) and is thread safe;
 *    only setTile / removeTile (linking) touch the shared mesh.
 *  - Build pipeline per tile: rasterise triangles into a solid-span heightfield -> filter ledges, low
 *    ceilings and step-height obstacles -> compact open spans -> erode by the agent radius -> merge
 *    walkable spans into convex (rectangular, bilinear-height) polygons -> link neighbours.
 *  - Queries: nearest poly, sliced A* (PathSearch), funnel straight path, navmesh raycast, wall
 *    sliding (moveAlongSurface), Dijkstra flood (findPolysAround), random points, boundary segments
 *    (cover generation) and off-mesh links (jump, climb, vault, drop).
 *
 * Coordinates are world metres, Y up. All query functions are const and thread safe as long as the
 * mesh is not modified concurrently.
 */

#include <glm/glm.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

namespace Engine::AI {

/** Reference to one polygon; 0 is invalid. Becomes stale when its tile is rebuilt (isValid). */
using PolyRef = std::uint64_t;
inline constexpr PolyRef InvalidPoly = 0;

/** Surface types. Index into NavFilter::areaCost. Area 0 means "not walkable". */
namespace Area {
enum : std::uint8_t {
    None = 0,
    Ground = 1,
    Road = 2,
    Grass = 3,
    Mud = 4,
    Water = 5,
    Door = 6,
    Hazard = 7,
    /** Triangle area meaning "solid obstacle": never walkable and blocks what stands on it. */
    Obstacle = 255,
    Count = 32,
};
}

/** Per-polygon capability bits tested by NavFilter. */
namespace PolyFlag {
enum : std::uint16_t {
    Walk = 1,
    Swim = 2,
    Door = 4,
    Jump = 8,
    /** Switched on at runtime to close a polygon (locked door, blocked road). */
    Disabled = 0x8000,
    All = 0x7FFF,
};
}

enum class OffMeshKind : std::uint8_t { Jump, Climb, Vault, Drop, Door, Custom };

struct NavMeshSettings final {
    float cellSize = 0.25F;
    float cellHeight = 0.15F;
    float agentRadius = 0.4F;
    float agentHeight = 1.8F;
    /** Highest step that is walked up (and the largest drop that is still walked down). */
    float agentClimb = 0.45F;
    /** Steepest walkable slope in degrees. */
    float agentMaxSlope = 48.0F;
    /** Tile edge length in cells (tile world size = tileCells * cellSize). */
    int tileCells = 96;
    /** Largest deviation from a polygon's bilinear surface when merging cells, metres. */
    float maxHeightError = 0.14F;
    /** Longest polygon edge in cells; bounds polygon size so paths stay well shaped. */
    int maxPolyCells = 40;

    [[nodiscard]] float tileWorldSize() const noexcept {
        return static_cast<float>(tileCells) * cellSize;
    }
    [[nodiscard]] bool operator==(const NavMeshSettings&) const = default;
};

/** Triangle soup handed to the tile builder. Triangles wind counter-clockwise seen from outside. */
struct NavGeometry final {
    std::vector<glm::vec3> vertices;
    std::vector<std::uint32_t> indices;
    /** Optional, one entry per triangle. 0 (or missing) = Area::Ground, Area::Obstacle = blocks. */
    std::vector<std::uint8_t> triangleAreas;

    void addTriangle(const glm::vec3& a, const glm::vec3& b, const glm::vec3& c, std::uint8_t area = 0);
    /** Oriented box: `world` maps the unit-centred box [-half, +half] to world space. */
    void addBox(const glm::mat4& world, const glm::vec3& halfExtents, std::uint8_t area = 0);
    void addMesh(const glm::mat4& world, std::span<const glm::vec3> localVertices,
                 std::span<const std::uint32_t> localIndices, std::uint8_t area = 0);
    [[nodiscard]] std::size_t triangleCount() const noexcept {
        return indices.size() / 3;
    }
    [[nodiscard]] bool empty() const noexcept {
        return indices.empty();
    }
};

/** Walkable surfaces inside an axis-aligned box get `area` (mud, road, water, ...). */
struct NavAreaBox final {
    glm::vec3 min{};
    glm::vec3 max{};
    std::uint8_t area = Area::Ground;
};

/** Which polygons a query may use and what crossing them costs. */
struct NavFilter final {
    std::uint16_t includeFlags = PolyFlag::All;
    std::uint16_t excludeFlags = PolyFlag::Disabled;
    float areaCost[Area::Count];
    /** Bit n set = area n allowed. */
    std::uint32_t areaMask = 0xFFFFFFFFU;

    NavFilter() noexcept {
        for (float& cost : areaCost)
            cost = 1.0F;
        areaCost[Area::Road] = 0.85F;
        areaCost[Area::Grass] = 1.25F;
        areaCost[Area::Mud] = 2.5F;
        areaCost[Area::Water] = 3.0F;
        areaCost[Area::Door] = 1.2F;
        areaCost[Area::Hazard] = 12.0F;
    }
    void setAreaAllowed(std::uint8_t area, bool allowed) noexcept {
        if (allowed)
            areaMask |= (1U << area);
        else
            areaMask &= ~(1U << area);
    }
};

struct NavLink final {
    PolyRef to = InvalidPoly;
    /** Portal end points seen travelling out of the owning polygon. For off-mesh links both are the start. */
    glm::vec3 left{};
    glm::vec3 right{};
    /** For off-mesh links: where the traversal lands. */
    glm::vec3 landing{};
    float cost = 0.0F;
    std::uint32_t offMeshId = 0;
    OffMeshKind offMeshKind = OffMeshKind::Jump;
    std::uint8_t side = 0; ///< 0 -x, 1 +z, 2 +x, 3 -z (edge links only)
    bool offMesh = false;
};

/** One walkable convex polygon: an axis aligned rectangle with bilinear heights. */
struct NavPoly final {
    float x0 = 0, z0 = 0, x1 = 0, z1 = 0;
    /** Heights at (x0,z0), (x1,z0), (x0,z1), (x1,z1). */
    float h[4] = {};
    std::int32_t gx0 = 0, gz0 = 0, gx1 = 0, gz1 = 0; ///< global cell bounds [min,max)
    float minY = 0, maxY = 0;
    std::uint8_t area = Area::Ground;
    std::uint16_t flags = PolyFlag::Walk;
    std::vector<NavLink> links;

    [[nodiscard]] glm::vec3 center() const noexcept {
        const float cx = 0.5F * (x0 + x1);
        const float cz = 0.5F * (z0 + z1);
        return {cx, heightAt(cx, cz), cz};
    }
    [[nodiscard]] float heightAt(float x, float z) const noexcept {
        const float u = x1 > x0 ? std::clamp((x - x0) / (x1 - x0), 0.0F, 1.0F) : 0.0F;
        const float v = z1 > z0 ? std::clamp((z - z0) / (z1 - z0), 0.0F, 1.0F) : 0.0F;
        const float a = h[0] + (h[1] - h[0]) * u;
        const float b = h[2] + (h[3] - h[2]) * u;
        return a + (b - a) * v;
    }
    [[nodiscard]] bool containsXZ(float x, float z, float eps = 0.0F) const noexcept {
        return x >= x0 - eps && x <= x1 + eps && z >= z0 - eps && z <= z1 + eps;
    }
    [[nodiscard]] glm::vec3 corner(int i) const noexcept {
        const float x = (i == 0 || i == 3) ? x0 : x1;
        const float z = (i < 2) ? z0 : z1;
        // Walk the rectangle counter-clockwise in (x,z): (x0,z0) (x1,z0) (x1,z1) (x0,z1).
        const int hi = i == 0 ? 0 : i == 1 ? 1 : i == 2 ? 3 : 2;
        return {x, h[hi], z};
    }
    [[nodiscard]] float areaXZ() const noexcept {
        return (x1 - x0) * (z1 - z0);
    }
};

/** Result of NavMesh::buildTile, ready for NavMesh::setTile. */
struct NavTileData final {
    int tx = 0, tz = 0;
    std::vector<NavPoly> polys; ///< intra tile links use local polygon indices in NavLink::to
    glm::vec3 boundsMin{};
    glm::vec3 boundsMax{};
};

struct NavPoint final {
    PolyRef poly = InvalidPoly;
    glm::vec3 pos{};
    [[nodiscard]] bool valid() const noexcept {
        return poly != InvalidPoly;
    }
};

namespace PathFlag {
enum : std::uint8_t { Start = 1, End = 2, OffMeshStart = 4, OffMeshEnd = 8 };
}

struct PathPoint final {
    glm::vec3 pos{};
    PolyRef poly = InvalidPoly;
    std::uint8_t flags = 0;
    OffMeshKind kind = OffMeshKind::Jump;
    std::uint32_t offMeshId = 0;
};

struct RaycastResult final {
    bool hit = false;
    /** Fraction (0..1) of the ray travelled before the wall; 1 when the ray is free. */
    float t = 1.0F;
    glm::vec3 point{};
    glm::vec3 normal{}; ///< outward normal of the wall that was hit
    PolyRef lastPoly = InvalidPoly;
};

struct OffMeshLink final {
    std::uint32_t id = 0; ///< assigned by addOffMeshLink
    glm::vec3 start{};
    glm::vec3 end{};
    float radius = 0.6F;
    bool bidirectional = true;
    OffMeshKind kind = OffMeshKind::Jump;
    std::uint8_t area = Area::Ground;
    /** < 0: length * area cost. */
    float cost = -1.0F;
};

struct FloodNode final {
    PolyRef poly = InvalidPoly;
    glm::vec3 pos{}; ///< entry point (midpoint of the portal used)
    float cost = 0.0F;
    std::int32_t parent = -1;
};

struct BoundarySegment final {
    glm::vec3 a{};
    glm::vec3 b{};
    glm::vec3 normal{}; ///< outward (towards the obstacle / drop), horizontal
    PolyRef poly = InvalidPoly;
};

class NavMesh;

/** Resumable A* over polygons; lets a path queue spend a fixed budget per frame. */
class PathSearch final {
  public:
    enum class Status : std::uint8_t { Running, Succeeded, Partial, Failed };

    PathSearch(const NavMesh& mesh, const NavPoint& start, const NavPoint& goal, const NavFilter& filter,
               std::size_t maxNodes = 8192);

    /** Expands up to `iterations` polygons. */
    Status step(int iterations);
    [[nodiscard]] Status status() const noexcept {
        return status_;
    }
    /** Polygon corridor from start to goal (or to the closest reachable polygon when Partial). */
    [[nodiscard]] const std::vector<PolyRef>& corridor() const noexcept {
        return corridor_;
    }
    [[nodiscard]] float cost() const noexcept {
        return cost_;
    }
    [[nodiscard]] int iterations() const noexcept {
        return iterations_;
    }

  private:
    struct Node {
        PolyRef poly;
        glm::vec3 pos;
        float g, f;
        std::int32_t parent;
        bool closed;
    };
    void finish(std::int32_t best, bool complete);

    const NavMesh* mesh_;
    std::uint64_t revision_;
    NavPoint start_, goal_;
    NavFilter filter_;
    std::size_t maxNodes_;
    std::vector<Node> nodes_;
    std::unordered_map<PolyRef, std::int32_t> index_;
    std::vector<std::int32_t> open_; ///< binary heap of node indices ordered by f
    std::vector<PolyRef> corridor_;
    Status status_ = Status::Running;
    std::int32_t bestNode_ = -1;
    float bestH_ = 0.0F;
    float cost_ = 0.0F;
    int iterations_ = 0;
};

class NavMesh final {
  public:
    explicit NavMesh(const NavMeshSettings& settings = {});

    [[nodiscard]] const NavMeshSettings& settings() const noexcept {
        return settings_;
    }

    // --- build ----------------------------------------------------------------------------------
    /**
     * Builds one tile from `geometry` (all triangles that may touch the tile plus the border; the
     * builder clips). Pure and thread safe. Returns an empty tile when nothing walkable is found.
     */
    [[nodiscard]] static NavTileData buildTile(const NavMeshSettings& settings, int tx, int tz,
                                               const NavGeometry& geometry,
                                               std::span<const NavAreaBox> areaBoxes = {});

    /** World rectangle (xz) a tile owns. */
    void tileBounds(int tx, int tz, glm::vec2& minXZ, glm::vec2& maxXZ) const noexcept;
    [[nodiscard]] std::pair<int, int> tileAt(float x, float z) const noexcept;

    /** Inserts or replaces a tile and links it to its neighbours and to off-mesh links. */
    void setTile(NavTileData&& tile);
    void removeTile(int tx, int tz);
    void clear();
    [[nodiscard]] bool hasTile(int tx, int tz) const noexcept;
    [[nodiscard]] std::size_t tileCount() const noexcept;
    [[nodiscard]] std::size_t polyCount() const noexcept;
    /** Incremented by every setTile / removeTile / flag change. */
    [[nodiscard]] std::uint64_t revision() const noexcept {
        return revision_;
    }
    /** Tiles whose world rectangle overlaps [min,max] (xz). */
    void tilesOverlapping(const glm::vec3& min, const glm::vec3& max, std::vector<std::pair<int, int>>& out) const;
    void forEachTile(const std::function<void(int tx, int tz)>& fn) const;

    // --- polygons -------------------------------------------------------------------------------
    [[nodiscard]] bool isValid(PolyRef ref) const noexcept;
    [[nodiscard]] const NavPoly* poly(PolyRef ref) const noexcept;
    void setPolyFlags(PolyRef ref, std::uint16_t flags);
    void setPolyArea(PolyRef ref, std::uint8_t area);

    // --- off-mesh links -------------------------------------------------------------------------
    std::uint32_t addOffMeshLink(OffMeshLink link);
    void removeOffMeshLink(std::uint32_t id);
    [[nodiscard]] const std::vector<OffMeshLink>& offMeshLinks() const noexcept {
        return offMeshLinks_;
    }

    // --- queries --------------------------------------------------------------------------------
    /** Closest polygon point inside the box (center +- halfExtents); invalid when none. */
    [[nodiscard]] NavPoint findNearestPoly(const glm::vec3& center, const glm::vec3& halfExtents,
                                           const NavFilter& filter = {}) const;
    /** The polygon directly below/at `pos` (xz contained, |dy| tolerance); invalid when off-mesh. */
    [[nodiscard]] NavPoint locate(const glm::vec3& pos, float yTolerance = 1.0F, const NavFilter& filter = {}) const;
    [[nodiscard]] glm::vec3 closestPointOnPoly(PolyRef ref, const glm::vec3& pos) const;

    struct PathResult final {
        PathSearch::Status status = PathSearch::Status::Failed;
        std::vector<PolyRef> corridor;
        float cost = 0.0F;
    };
    [[nodiscard]] PathResult findPath(const NavPoint& start, const NavPoint& goal, const NavFilter& filter = {}) const;

    /** Funnel ("string pulling") path through a corridor. */
    [[nodiscard]] std::vector<PathPoint> findStraightPath(const glm::vec3& startPos, const glm::vec3& endPos,
                                                          std::span<const PolyRef> corridor,
                                                          std::size_t maxPoints = 1U << 20) const;

    /** Convenience: nearest polys + A* + funnel. Empty when no (partial) path exists. */
    [[nodiscard]] std::vector<PathPoint> findStraightPath(const glm::vec3& from, const glm::vec3& to,
                                                          const NavFilter& filter = {},
                                                          const glm::vec3& searchExtents = {2.0F, 3.0F, 2.0F}) const;

    [[nodiscard]] RaycastResult raycast(const NavPoint& start, const glm::vec3& end,
                                        const NavFilter& filter = {}) const;
    /** Moves along the surface sliding along walls; returns the final position and polygon. */
    [[nodiscard]] NavPoint moveAlongSurface(const NavPoint& start, const glm::vec3& end,
                                            const NavFilter& filter = {}) const;
    /** Dijkstra flood from `start` up to `maxCost`; nodes in visit order (index 0 is the start). */
    void findPolysAround(const NavPoint& start, float maxCost, const NavFilter& filter,
                         std::vector<FloodNode>& out) const;
    /** Uniformly distributed (by area) walkable point; `r1`,`r2`,`r3` in [0,1). */
    [[nodiscard]] NavPoint findRandomPoint(const NavFilter& filter, float r1, float r2, float r3) const;
    [[nodiscard]] NavPoint findRandomPointAround(const NavPoint& center, float radius, const NavFilter& filter,
                                                 float r1, float r2, float r3) const;
    /** Horizontal distance from `pos` to the nearest boundary within `maxRadius` (maxRadius if none). */
    [[nodiscard]] float distanceToWall(const NavPoint& at, float maxRadius, const NavFilter& filter = {}) const;
    /** Boundary (obstacle / drop) segments of every polygon overlapping [min,max]. */
    void boundarySegments(const glm::vec3& min, const glm::vec3& max, std::vector<BoundarySegment>& out,
                          float minLength = 0.4F) const;
    /** Appends every polygon whose rectangle overlaps [min,max] (xz) and spans y. */
    void polysInBox(const glm::vec3& min, const glm::vec3& max, std::vector<PolyRef>& out) const;

    /** Triangulated polygon surface (for debug rendering): 3 vertices per triangle. */
    void debugTriangles(const glm::vec3& min, const glm::vec3& max, std::vector<glm::vec3>& out,
                        std::vector<std::uint8_t>* areas = nullptr) const;

    [[nodiscard]] PolyRef makeRef(std::uint32_t slot, std::uint32_t polyIndex) const noexcept;

  private:
    friend class PathSearch;
    struct Tile {
        int tx = 0, tz = 0;
        std::uint16_t salt = 1;
        bool active = false;
        std::vector<NavPoly> polys;
        glm::vec3 boundsMin{}, boundsMax{};
    };

    [[nodiscard]] static std::uint64_t tileKey(int tx, int tz) noexcept {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(tx)) << 32U) |
               static_cast<std::uint32_t>(tz);
    }
    [[nodiscard]] const Tile* findTile(int tx, int tz) const noexcept;
    [[nodiscard]] std::uint32_t slotOf(int tx, int tz) const noexcept;
    [[nodiscard]] NavPoly* mutablePoly(PolyRef ref) noexcept;
    void linkTilePair(std::uint32_t slotA, std::uint32_t slotB, int side);
    void unlinkFromNeighbours(std::uint32_t slot);
    void connectOffMesh(std::size_t index);
    void disconnectOffMesh(std::uint32_t id);
    void reconnectOffMeshNear(const glm::vec3& min, const glm::vec3& max);
    [[nodiscard]] std::vector<PathPoint> funnel(const glm::vec3& startPos, const glm::vec3& endPos,
                                                std::span<const PolyRef> corridor, std::size_t maxPoints) const;
    [[nodiscard]] bool findLink(PolyRef from, PolyRef to, const NavLink*& link) const noexcept;

    NavMeshSettings settings_;
    std::vector<Tile> tiles_;
    std::unordered_map<std::uint64_t, std::uint32_t> tileSlots_;
    std::vector<OffMeshLink> offMeshLinks_;
    /** offMeshId -> polygons that hold its links (start poly, end poly). */
    std::unordered_map<std::uint32_t, std::pair<PolyRef, PolyRef>> offMeshHolders_;
    std::uint32_t nextOffMeshId_ = 1;
    std::uint64_t revision_ = 1;
};

} // namespace Engine::AI
