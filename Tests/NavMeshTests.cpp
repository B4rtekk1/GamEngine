#include "Engine/AI/NavMesh.h"

#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>

#include <cmath>

using namespace Engine::AI;

namespace {

void addFloor(NavGeometry& geometry, const float x0, const float z0, const float x1, const float z1, const float y,
              const std::uint8_t area = 0) {
    geometry.addTriangle({x0, y, z0}, {x0, y, z1}, {x1, y, z1}, area);
    geometry.addTriangle({x0, y, z0}, {x1, y, z1}, {x1, y, z0}, area);
}

NavMeshSettings testSettings() {
    NavMeshSettings settings;
    settings.cellSize = 0.25F;
    settings.cellHeight = 0.1F;
    settings.agentRadius = 0.4F;
    settings.agentHeight = 1.8F;
    settings.agentClimb = 0.4F;
    settings.tileCells = 64; // 16 m tiles
    return settings;
}

/** Builds every tile the geometry touches (0..extent metres) into a mesh. */
NavMesh buildMesh(const NavGeometry& geometry, const float extent, const NavMeshSettings& settings = testSettings(),
                  const std::vector<NavAreaBox>& boxes = {}) {
    NavMesh mesh(settings);
    const float size = settings.tileWorldSize();
    const int tiles = static_cast<int>(std::ceil(extent / size));
    for (int tz = 0; tz < tiles; ++tz)
        for (int tx = 0; tx < tiles; ++tx)
            mesh.setTile(NavMesh::buildTile(settings, tx, tz, geometry, boxes));
    return mesh;
}

float pathLength(const std::vector<PathPoint>& path) {
    float length = 0.0F;
    for (std::size_t i = 1; i < path.size(); ++i)
        length += glm::distance(path[i - 1].pos, path[i].pos);
    return length;
}

} // namespace

TEST(NavMeshBuild, FlatGroundIsFewLargePolygons) {
    NavGeometry geometry;
    addFloor(geometry, 0, 0, 32, 32, 0.0F);
    const NavMesh mesh = buildMesh(geometry, 32);
    EXPECT_EQ(mesh.tileCount(), 4U);
    // Flat open ground merges into a handful of rectangles per tile, not one per cell.
    EXPECT_LT(mesh.polyCount(), 40U);
    EXPECT_GT(mesh.polyCount(), 0U);
}

TEST(NavMeshBuild, AgentRadiusErodesTheBorder) {
    NavGeometry geometry;
    addFloor(geometry, 0, 0, 16, 16, 0.0F);
    const NavMesh mesh = buildMesh(geometry, 16);
    // Close to the edge is not walkable, the interior is.
    EXPECT_TRUE(mesh.locate({8, 0, 8}).valid());
    EXPECT_FALSE(mesh.locate({0.1F, 0, 8}).valid());
    EXPECT_TRUE(mesh.locate({1.0F, 0, 8}).valid());
}

TEST(NavMeshBuild, WallBlocksAndStraightPathGoesAround) {
    NavGeometry geometry;
    addFloor(geometry, 0, 0, 32, 32, 0.0F);
    // A 2 m high wall from z=0 to z=20 at x=16, leaving a gap at the top.
    geometry.addBox(glm::translate(glm::mat4(1.0F), glm::vec3(16.0F, 1.0F, 10.0F)), {0.25F, 1.0F, 10.0F});
    const NavMesh mesh = buildMesh(geometry, 32);

    const std::vector<PathPoint> path = mesh.findStraightPath({6, 0, 5}, {26, 0, 5});
    ASSERT_GE(path.size(), 3U);
    EXPECT_EQ(path.front().flags & PathFlag::Start, PathFlag::Start);
    EXPECT_EQ(path.back().flags & PathFlag::End, PathFlag::End);
    // Direct distance is 20 m; going around the wall's end (z=20) costs much more.
    EXPECT_GT(pathLength(path), 30.0F);
    // No segment of the path crosses the wall.
    for (std::size_t i = 1; i < path.size(); ++i) {
        const glm::vec3 a = path[i - 1].pos;
        const glm::vec3 b = path[i].pos;
        if ((a.x - 16.0F) * (b.x - 16.0F) < 0.0F) {
            const float t = (16.0F - a.x) / (b.x - a.x);
            EXPECT_GT(a.z + (b.z - a.z) * t, 20.0F);
        }
    }
}

TEST(NavMeshBuild, LowStepsAreWalkableHighLedgesAreNot) {
    NavGeometry geometry;
    addFloor(geometry, 0, 0, 24, 24, 0.0F);
    // A 0.3 m step box and a 1.2 m crate (too high to climb).
    geometry.addBox(glm::translate(glm::mat4(1.0F), glm::vec3(12.0F, 0.15F, 4.0F)), {3.0F, 0.15F, 3.0F});
    geometry.addBox(glm::translate(glm::mat4(1.0F), glm::vec3(12.0F, 0.6F, 16.0F)), {3.0F, 0.6F, 3.0F});
    const NavMesh mesh = buildMesh(geometry, 24);
    const NavPoint step = mesh.locate({12, 0.3F, 4}, 0.3F);
    EXPECT_TRUE(step.valid());
    EXPECT_NEAR(step.pos.y, 0.3F, 0.15F);
    // Top of the 1.2 m crate cannot be reached from the ground.
    const std::vector<PathPoint> up = mesh.findStraightPath({12, 0, 10}, {12, 1.2F, 16});
    if (!up.empty()) {
        EXPECT_LT(up.back().pos.y, 1.0F);
    }
}

TEST(NavMeshBuild, RampIsWalkableAndKeepsHeight) {
    NavGeometry geometry;
    addFloor(geometry, 0, 0, 32, 32, 0.0F);
    // 10 m ramp rising 2 m (11 degrees) along +x between x=10..20.
    const glm::vec3 a{10, 0, 8};
    const glm::vec3 b{10, 0, 24};
    const glm::vec3 c{20, 2, 24};
    const glm::vec3 d{20, 2, 8};
    geometry.addTriangle(a, b, c);
    geometry.addTriangle(a, c, d);
    const NavMesh mesh = buildMesh(geometry, 32);
    const std::vector<PathPoint> path = mesh.findStraightPath({5, 0, 16}, {18, 1.6F, 16});
    ASSERT_FALSE(path.empty());
    EXPECT_NEAR(path.back().pos.y, 1.6F, 0.25F);
    const NavPoint onRamp = mesh.locate({15, 1.0F, 16}, 0.5F);
    ASSERT_TRUE(onRamp.valid());
    EXPECT_NEAR(onRamp.pos.y, 1.0F, 0.25F);
}

TEST(NavMeshBuild, TileBoundariesAreLinked) {
    NavGeometry geometry;
    addFloor(geometry, 0, 0, 48, 16, 0.0F);
    const NavMesh mesh = buildMesh(geometry, 48);
    const std::vector<PathPoint> path = mesh.findStraightPath({3, 0, 8}, {45, 0, 8});
    ASSERT_GE(path.size(), 2U);
    EXPECT_NEAR(pathLength(path), 42.0F, 0.5F);
}

TEST(NavMeshBuild, RebuildingATileInvalidatesRefsAndRelinks) {
    NavGeometry geometry;
    addFloor(geometry, 0, 0, 32, 16, 0.0F);
    NavMesh mesh = buildMesh(geometry, 32);
    const NavPoint before = mesh.locate({4, 0, 8});
    ASSERT_TRUE(before.valid());
    const std::uint64_t revision = mesh.revision();
    mesh.setTile(NavMesh::buildTile(testSettings(), 0, 0, geometry));
    EXPECT_GT(mesh.revision(), revision);
    EXPECT_FALSE(mesh.isValid(before.poly));
    EXPECT_TRUE(mesh.locate({4, 0, 8}).valid());
    // Still connected to the neighbouring tile after the rebuild.
    EXPECT_FALSE(mesh.findStraightPath({4, 0, 8}, {28, 0, 8}).empty());
    mesh.removeTile(1, 0);
    EXPECT_FALSE(mesh.locate({20, 0, 8}).valid());
}

TEST(NavMeshBuild, DestructionOpensAGapAfterTileRebuild) {
    NavGeometry geometry;
    addFloor(geometry, 0, 0, 32, 32, 0.0F);
    // A full wall across the map at x=16 with no gap.
    geometry.addBox(glm::translate(glm::mat4(1.0F), glm::vec3(16.0F, 1.0F, 16.0F)), {0.25F, 1.0F, 16.0F});
    NavMesh mesh = buildMesh(geometry, 32);
    EXPECT_TRUE(mesh.findStraightPath({6, 0, 16}, {26, 0, 16}).empty() ||
                mesh.findPath(mesh.locate({6, 0, 16}), mesh.locate({26, 0, 16})).status !=
                    PathSearch::Status::Succeeded);

    // The wall is blown up: rebuild the tiles without it.
    NavGeometry open;
    addFloor(open, 0, 0, 32, 32, 0.0F);
    for (int tz = 0; tz < 2; ++tz)
        for (int tx = 0; tx < 2; ++tx)
            mesh.setTile(NavMesh::buildTile(testSettings(), tx, tz, open));
    const std::vector<PathPoint> path = mesh.findStraightPath({6, 0, 16}, {26, 0, 16});
    ASSERT_GE(path.size(), 2U);
    EXPECT_NEAR(pathLength(path), 20.0F, 0.5F);
}

TEST(NavMeshQuery, FunnelPullsTheStringTightAroundACorner) {
    NavGeometry geometry;
    // L-shaped corridor: horizontal arm along x then vertical arm along z, 6 m wide.
    addFloor(geometry, 0, 0, 30, 6, 0.0F);
    addFloor(geometry, 24, 0, 30, 30, 0.0F);
    const NavMesh mesh = buildMesh(geometry, 32);
    const std::vector<PathPoint> path = mesh.findStraightPath({3, 0, 3}, {27, 0, 27});
    ASSERT_GE(path.size(), 3U);
    // The corner point hugs the inner corner of the L (x ~ 24 + radius, z ~ 6 - radius).
    bool hasCorner = false;
    for (const PathPoint& p : path)
        if (std::abs(p.pos.x - 24.4F) < 1.0F && std::abs(p.pos.z - 5.6F) < 1.0F)
            hasCorner = true;
    EXPECT_TRUE(hasCorner);
    const float direct = glm::distance(glm::vec3(3, 0, 3), glm::vec3(27, 0, 27));
    EXPECT_GT(pathLength(path), direct);
    EXPECT_LT(pathLength(path), 43.6F); // the optimal route bends once, at the inner corner
}

TEST(NavMeshQuery, RaycastStopsAtWallsAndSlides) {
    NavGeometry geometry;
    addFloor(geometry, 0, 0, 32, 32, 0.0F);
    geometry.addBox(glm::translate(glm::mat4(1.0F), glm::vec3(16.0F, 1.0F, 16.0F)), {0.25F, 1.0F, 6.0F});
    const NavMesh mesh = buildMesh(geometry, 32);
    const NavPoint start = mesh.locate({8, 0, 16});
    ASSERT_TRUE(start.valid());
    const RaycastResult blocked = mesh.raycast(start, {24, 0, 16});
    EXPECT_TRUE(blocked.hit);
    EXPECT_LT(blocked.t, 0.6F);
    EXPECT_GT(blocked.normal.x, 0.5F); // wall faces back towards the ray's origin? outward normal of the exit edge
    const RaycastResult free = mesh.raycast(start, {8, 0, 24});
    EXPECT_FALSE(free.hit);

    const NavPoint moved = mesh.moveAlongSurface(start, {24, 0, 17});
    ASSERT_TRUE(moved.valid());
    EXPECT_LT(moved.pos.x, 16.0F); // slid up against the wall, did not pass through
}

TEST(NavMeshQuery, AreaCostsSteerPathsAroundMud) {
    NavGeometry geometry;
    addFloor(geometry, 0, 0, 32, 32, 0.0F);
    const std::vector<NavAreaBox> boxes{{{12.0F, -1.0F, 4.0F}, {20.0F, 1.0F, 28.0F}, Area::Mud}};
    const NavMesh mesh = buildMesh(geometry, 32, testSettings(), boxes);
    const NavPoint start = mesh.locate({6, 0, 16});
    const NavPoint goal = mesh.locate({26, 0, 16});
    ASSERT_TRUE(start.valid() && goal.valid());
    NavFilter cheap;
    cheap.areaCost[Area::Mud] = 1.0F;
    NavFilter costly;
    costly.areaCost[Area::Mud] = 20.0F;
    const auto direct = mesh.findStraightPath(start.pos, goal.pos, mesh.findPath(start, goal, cheap).corridor);
    const auto around = mesh.findStraightPath(start.pos, goal.pos, mesh.findPath(start, goal, costly).corridor);
    EXPECT_NEAR(pathLength(direct), 20.0F, 0.6F);
    EXPECT_GT(pathLength(around), 24.0F);
    NavFilter forbidden;
    forbidden.setAreaAllowed(Area::Mud, false);
    EXPECT_NE(mesh.findPath(start, goal, forbidden).status, PathSearch::Status::Failed);
}

TEST(NavMeshQuery, OffMeshLinkBridgesAGap) {
    NavGeometry geometry;
    // Two islands separated by a 4 m wide ravine.
    addFloor(geometry, 0, 0, 16, 16, 0.0F);
    addFloor(geometry, 20, 0, 36, 16, 0.0F);
    NavMesh mesh = buildMesh(geometry, 36);
    EXPECT_NE(mesh.findPath(mesh.locate({8, 0, 8}), mesh.locate({28, 0, 8})).status, PathSearch::Status::Succeeded);

    OffMeshLink jump;
    jump.start = {14.5F, 0, 8};
    jump.end = {21.5F, 0, 8};
    jump.kind = OffMeshKind::Jump;
    const std::uint32_t id = mesh.addOffMeshLink(jump);
    const std::vector<PathPoint> path = mesh.findStraightPath({8, 0, 8}, {28, 0, 8});
    ASSERT_FALSE(path.empty());
    bool sawStart = false;
    bool sawEnd = false;
    for (const PathPoint& p : path) {
        sawStart = sawStart || (p.flags & PathFlag::OffMeshStart) != 0;
        sawEnd = sawEnd || (p.flags & PathFlag::OffMeshEnd) != 0;
    }
    EXPECT_TRUE(sawStart && sawEnd);

    mesh.removeOffMeshLink(id);
    EXPECT_NE(mesh.findPath(mesh.locate({8, 0, 8}), mesh.locate({28, 0, 8})).status, PathSearch::Status::Succeeded);
}

TEST(NavMeshQuery, FloodRandomPointsAndBoundaries) {
    NavGeometry geometry;
    addFloor(geometry, 0, 0, 32, 32, 0.0F);
    const NavMesh mesh = buildMesh(geometry, 32);
    const NavPoint center = mesh.locate({16, 0, 16});
    std::vector<FloodNode> nodes;
    mesh.findPolysAround(center, 6.0F, {}, nodes);
    EXPECT_GE(nodes.size(), 1U);
    for (float r = 0.05F; r < 1.0F; r += 0.19F) {
        const NavPoint p = mesh.findRandomPoint({}, r, 1.0F - r, r * 0.5F);
        EXPECT_TRUE(p.valid());
        const NavPoint q = mesh.findRandomPointAround(center, 5.0F, {}, r, r, 1.0F - r);
        ASSERT_TRUE(q.valid());
        EXPECT_LE(glm::distance(glm::vec2(q.pos.x, q.pos.z), glm::vec2(16, 16)), 5.1F);
    }
    std::vector<BoundarySegment> boundary;
    mesh.boundarySegments({-1, -1, -1}, {33, 1, 33}, boundary);
    EXPECT_FALSE(boundary.empty());
    EXPECT_NEAR(mesh.distanceToWall(mesh.locate({16, 0, 16}), 30.0F), 15.0F, 1.5F);
}

TEST(NavMeshQuery, SlicedSearchFinishesAndReportsPartialPaths) {
    NavGeometry geometry;
    addFloor(geometry, 0, 0, 32, 32, 0.0F);
    const NavMesh mesh = buildMesh(geometry, 32);
    const NavPoint start = mesh.locate({4, 0, 4});
    const NavPoint goal = mesh.locate({28, 0, 28});
    PathSearch search(mesh, start, goal, {});
    int slices = 0;
    while (search.step(1) == PathSearch::Status::Running && ++slices < 10000) {
    }
    EXPECT_EQ(search.status(), PathSearch::Status::Succeeded);
    EXPECT_GE(search.corridor().size(), 2U);
    EXPECT_EQ(search.corridor().front(), start.poly);
    EXPECT_EQ(search.corridor().back(), goal.poly);
}
