#include "Engine/AI/BehaviorTree.h"
#include "Engine/AI/Intel.h"
#include "Engine/AI/NavMesh.h"
#include "Engine/AI/Navigation.h"
#include "Engine/AI/Perception.h"
#include "Engine/AI/Tactics.h"

#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>

#include <cmath>

using namespace Engine::AI;

namespace {

void addFloor(NavGeometry& geometry, const float x0, const float z0, const float x1, const float z1, const float y) {
    geometry.addTriangle({x0, y, z0}, {x0, y, z1}, {x1, y, z1});
    geometry.addTriangle({x0, y, z0}, {x1, y, z1}, {x1, y, z0});
}

NavMeshSettings settings() {
    NavMeshSettings s;
    s.cellSize = 0.25F;
    s.cellHeight = 0.1F;
    s.tileCells = 64;
    return s;
}

NavMesh build(const NavGeometry& geometry, const float extent) {
    const NavMeshSettings s = settings();
    NavMesh mesh(s);
    const int tiles = static_cast<int>(std::ceil(extent / s.tileWorldSize()));
    for (int tz = 0; tz < tiles; ++tz)
        for (int tx = 0; tx < tiles; ++tx)
            mesh.setTile(NavMesh::buildTile(s, tx, tz, geometry));
    return mesh;
}

} // namespace

// --------------------------------------------------------------------------------------------
// Behaviour trees
// --------------------------------------------------------------------------------------------

namespace {
struct Ctx {
    int a = 0;
    int b = 0;
    bool threat = false;
    int aborted = 0;
};
using namespace Engine::AI::BT;
} // namespace

TEST(BehaviorTree, SequenceRunsInOrderAndResumesTheRunningChild) {
    Ctx ctx;
    int enteredSecond = 0;
    auto tree = makeTree<Ctx>(sequence<Ctx>(
        "seq", action<Ctx>("first", [](Ctx& c, float) { ++c.a; return Status::Success; }),
        action<Ctx>("second", [&](Ctx& c, float) { ++enteredSecond; return ++c.b < 3 ? Status::Running : Status::Success; })));
    EXPECT_EQ(tree.tick(ctx, 0.1F), Status::Running);
    EXPECT_EQ(tree.tick(ctx, 0.1F), Status::Running);
    EXPECT_EQ(tree.tick(ctx, 0.1F), Status::Success);
    EXPECT_EQ(ctx.a, 1) << "a running sequence must not restart its finished children";
    EXPECT_EQ(enteredSecond, 3);
}

TEST(BehaviorTree, ReactiveSelectorInterruptsLowerPriorityBranch) {
    Ctx ctx;
    auto tree = makeTree<Ctx>(reactiveSelector<Ctx>(
        "root",
        reactiveSequence<Ctx>("react", condition<Ctx>("threat?", [](Ctx& c) { return c.threat; }),
                      action<Ctx>("fight", [](Ctx& c, float) { ++c.a; return Status::Running; })),
        action<Ctx>("patrol", [](Ctx& c, float) { ++c.b; return Status::Running; },
                    [](Ctx& c) { ++c.aborted; })));
    tree.tick(ctx, 0.1F);
    tree.tick(ctx, 0.1F);
    EXPECT_EQ(ctx.b, 2);
    ctx.threat = true;
    tree.tick(ctx, 0.1F);
    EXPECT_EQ(ctx.a, 1);
    EXPECT_EQ(ctx.aborted, 1) << "patrol is cancelled the moment a higher priority branch takes over";
    tree.tick(ctx, 0.1F);
    EXPECT_EQ(ctx.b, 2);
    ctx.threat = false;
    tree.tick(ctx, 0.1F);
    EXPECT_EQ(ctx.b, 3) << "patrol resumes when the threat is gone";
}

TEST(BehaviorTree, DecoratorsCooldownTimeoutAndGuard) {
    Ctx ctx;
    auto cd = makeTree<Ctx>(cooldown<Ctx>(1.0F, action<Ctx>("shoot", [](Ctx& c, float) { ++c.a; return Status::Success; })));
    EXPECT_EQ(cd.tick(ctx, 0.0F), Status::Success);
    EXPECT_EQ(cd.tick(ctx, 0.5F), Status::Failure);
    EXPECT_EQ(cd.tick(ctx, 0.6F), Status::Success);
    EXPECT_EQ(ctx.a, 2);

    Ctx slow;
    auto to = makeTree<Ctx>(timeout<Ctx>(1.0F, action<Ctx>("forever", [](Ctx&, float) { return Status::Running; })));
    EXPECT_EQ(to.tick(slow, 0.6F), Status::Running);
    EXPECT_EQ(to.tick(slow, 0.6F), Status::Failure);

    Ctx g;
    auto gt = makeTree<Ctx>(guard<Ctx>("guard", [](Ctx& c) { return c.threat; },
                                       action<Ctx>("run", [](Ctx&, float) { return Status::Running; },
                                                   [](Ctx& c) { ++c.aborted; })));
    g.threat = true;
    EXPECT_EQ(gt.tick(g, 0.1F), Status::Running);
    g.threat = false;
    EXPECT_EQ(gt.tick(g, 0.1F), Status::Failure);
    EXPECT_EQ(g.aborted, 1);
}

TEST(BehaviorTree, UtilitySelectorPicksTheBestAndKeepsItWithHysteresis) {
    struct U {
        float scoreA = 0.5F;
        float scoreB = 0.2F;
        int ranA = 0;
        int ranB = 0;
    } ctx;
    auto node = std::make_unique<UtilitySelectorNode<U>>("brain", 0.2F);
    node->add([](U& u) { return u.scoreA; },
              action<U>("A", [](U& u, float) { ++u.ranA; return Status::Running; }));
    node->add([](U& u) { return u.scoreB; },
              action<U>("B", [](U& u, float) { ++u.ranB; return Status::Running; }));
    auto tree = makeTree<U>(std::move(node));
    tree.tick(ctx, 0.1F);
    EXPECT_EQ(ctx.ranA, 1);
    ctx.scoreB = 0.6F; // better, but not by more than the 0.2 margin
    tree.tick(ctx, 0.1F);
    EXPECT_EQ(ctx.ranA, 2);
    ctx.scoreB = 0.9F;
    tree.tick(ctx, 0.1F);
    EXPECT_EQ(ctx.ranB, 1);
}

// --------------------------------------------------------------------------------------------
// Perception
// --------------------------------------------------------------------------------------------

TEST(Perception, SightConeRangeAndStealth) {
    SightParams params;
    params.range = 50.0F;
    params.fov = 100.0F;
    SightSample sample;
    sample.eye = {0, 1.6F, 0};
    sample.forward = {0, 0, -1};
    sample.target = {0, 1.6F, -20};
    const float ahead = sightStrength(params, sample);
    EXPECT_GT(ahead, 0.4F);
    sample.target = {0, 1.6F, 20}; // directly behind
    EXPECT_EQ(sightStrength(params, sample), 0.0F);
    sample.target = {0, 1.6F, 3}; // behind but inside the peripheral radius
    EXPECT_GT(sightStrength(params, sample), 0.0F);
    sample.target = {0, 1.6F, -60};
    EXPECT_EQ(sightStrength(params, sample), 0.0F) << "beyond range";
    sample.target = {0, 1.6F, -20};
    sample.stealth = 0.3F; // crouched in the grass: 15 m effective range
    EXPECT_EQ(sightStrength(params, sample), 0.0F);
    sample.stealth = 1.0F;
    sample.exposure = 0.0F; // fully covered
    EXPECT_EQ(sightStrength(params, sample), 0.0F);
}

TEST(Perception, AwarenessFillsFasterWhenCloserAndDecaysWhenLost) {
    AwarenessParams params;
    float close = 0.0F;
    float far = 0.0F;
    float t = 0.0F;
    while (close < 1.0F && t < 10.0F) {
        close = stepAwareness(close, 0.9F, 0.05F, params);
        t += 0.05F;
    }
    const float closeTime = t;
    t = 0.0F;
    while (far < 1.0F && t < 30.0F) {
        far = stepAwareness(far, 0.25F, 0.05F, params);
        t += 0.05F;
    }
    EXPECT_LT(closeTime, 1.0F);
    EXPECT_GT(t, closeTime * 3.0F);
    EXPECT_LT(stepAwareness(1.0F, 0.0F, 1.0F, params), 1.0F);
}

TEST(Perception, HearingFallsOffWithDistanceAndOcclusion) {
    Stimulus shot;
    shot.position = {0, 0, 0};
    shot.loudness = 100.0F;
    const float near = hearingStrength(shot, {10, 0, 0}, 1.0F, 0.0F);
    const float far = hearingStrength(shot, {80, 0, 0}, 1.0F, 0.0F);
    const float muffled = hearingStrength(shot, {80, 0, 0}, 1.0F, 1.0F);
    EXPECT_GT(near, far);
    EXPECT_GT(far, muffled);
    EXPECT_EQ(hearingStrength(shot, {120, 0, 0}, 1.0F, 0.0F), 0.0F);
}

TEST(Perception, MemoryKeepsTargetsUntilForgotten) {
    PerceptionMemory memory;
    TargetRecord& record = memory.touch(7, 1);
    record.lastSeenTime = 10.0F;
    record.awareness = 0.0F;
    memory.update(12.0F, 20.0F);
    EXPECT_NE(memory.find(7), nullptr);
    memory.update(40.0F, 20.0F);
    EXPECT_EQ(memory.find(7), nullptr);
}

// --------------------------------------------------------------------------------------------
// Navigation
// --------------------------------------------------------------------------------------------

TEST(NavAgent, WalksAroundAWallWithoutEverCrossingIt) {
    NavGeometry geometry;
    addFloor(geometry, 0, 0, 40, 40, 0.0F);
    geometry.addBox(glm::translate(glm::mat4(1.0F), glm::vec3(20.0F, 1.0F, 14.0F)), {0.3F, 1.0F, 14.0F});
    const NavMesh mesh = build(geometry, 48);

    NavAgent agent;
    glm::vec3 position{6, 0, 10};
    ASSERT_TRUE(agent.moveTo(mesh, position, {34, 0, 10}));
    const float speed = 4.0F;
    const float dt = 1.0F / 60.0F;
    bool crossedWall = false;
    float elapsed = 0.0F;
    while (agent.state() == NavAgent::State::Moving && elapsed < 40.0F) {
        const NavAgent::Steering steering = agent.update(mesh, position, dt, 200);
        if (steering.valid) {
            const glm::vec3 previous = position;
            position += steering.direction * speed * steering.speedScale * dt;
            if ((previous.x - 20.0F) * (position.x - 20.0F) < 0.0F && position.z < 28.0F)
                crossedWall = true;
        }
        elapsed += dt;
    }
    EXPECT_EQ(agent.state(), NavAgent::State::Arrived);
    EXPECT_FALSE(crossedWall);
    EXPECT_LT(glm::distance(glm::vec2(position.x, position.z), glm::vec2(34, 10)), 0.6F);
    EXPECT_LT(elapsed, 25.0F);
}

TEST(NavAgent, ReplansWhenATileIsRebuiltUnderIt) {
    NavGeometry geometry;
    addFloor(geometry, 0, 0, 48, 16, 0.0F);
    NavMesh mesh = build(geometry, 48);
    NavAgent agent;
    glm::vec3 position{3, 0, 8};
    ASSERT_TRUE(agent.moveTo(mesh, position, {44, 0, 8}));
    const float dt = 1.0F / 60.0F;
    for (int i = 0; i < 90; ++i) {
        const NavAgent::Steering s = agent.update(mesh, position, dt, 200);
        if (s.valid)
            position += s.direction * 4.0F * s.speedScale * dt;
    }
    ASSERT_EQ(agent.state(), NavAgent::State::Moving);
    const int before = agent.repathCount();
    // A tile on the route is rebuilt (destruction, streaming).
    mesh.setTile(NavMesh::buildTile(settings(), 1, 0, geometry));
    for (int i = 0; i < 600 && agent.state() == NavAgent::State::Moving; ++i) {
        const NavAgent::Steering s = agent.update(mesh, position, dt, 200);
        if (s.valid)
            position += s.direction * 4.0F * s.speedScale * dt;
    }
    EXPECT_EQ(agent.state(), NavAgent::State::Arrived);
    EXPECT_GT(agent.repathCount(), before);
}

TEST(NavAgent, ReportsAnOffMeshTraversalAndContinuesAfterIt) {
    NavGeometry geometry;
    addFloor(geometry, 0, 0, 16, 16, 0.0F);
    addFloor(geometry, 20, 0, 36, 16, 0.0F);
    NavMesh mesh = build(geometry, 36);
    OffMeshLink link;
    link.start = {14.5F, 0, 8};
    link.end = {21.5F, 0, 8};
    link.kind = OffMeshKind::Jump;
    mesh.addOffMeshLink(link);

    NavAgent agent;
    glm::vec3 position{4, 0, 8};
    ASSERT_TRUE(agent.moveTo(mesh, position, {30, 0, 8}));
    const float dt = 1.0F / 60.0F;
    bool jumped = false;
    for (int i = 0; i < 2000 && agent.state() != NavAgent::State::Arrived && agent.state() != NavAgent::State::Failed;
         ++i) {
        if (agent.state() == NavAgent::State::Traversing) {
            ASSERT_TRUE(agent.traversal().has_value());
            EXPECT_EQ(agent.traversal()->kind, OffMeshKind::Jump);
            position = agent.traversal()->end;
            jumped = true;
            agent.completeTraversal(mesh, position);
            continue;
        }
        const NavAgent::Steering s = agent.update(mesh, position, dt, 200);
        if (s.valid)
            position += s.direction * 4.0F * s.speedScale * dt;
    }
    EXPECT_TRUE(jumped);
    EXPECT_EQ(agent.state(), NavAgent::State::Arrived);
}

TEST(NavAgent, UnreachableGoalGivesAPartialPath) {
    NavGeometry geometry;
    addFloor(geometry, 0, 0, 16, 16, 0.0F);
    addFloor(geometry, 20, 0, 36, 16, 0.0F); // separate island
    const NavMesh mesh = build(geometry, 36);
    NavAgent agent;
    glm::vec3 position{4, 0, 8};
    ASSERT_TRUE(agent.moveTo(mesh, position, {30, 0, 8}));
    const float dt = 1.0F / 60.0F;
    for (int i = 0; i < 1500 && agent.state() == NavAgent::State::Moving; ++i) {
        const NavAgent::Steering s = agent.update(mesh, position, dt, 200);
        if (s.valid)
            position += s.direction * 4.0F * s.speedScale * dt;
    }
    EXPECT_TRUE(agent.partial());
    EXPECT_GT(position.x, 12.0F) << "walks as close to the goal as the mesh allows";
    EXPECT_LT(position.x, 16.0F);
}

TEST(Avoidance, TwoAgentsHeadOnSidestepEachOther) {
    glm::vec2 a{0, 0};
    glm::vec2 b{10, 0};
    glm::vec2 va{0, 0};
    glm::vec2 vb{0, 0};
    const float dt = 1.0F / 30.0F;
    const float speed = 2.0F;
    float minGap = 1e9F;
    for (int i = 0; i < 400; ++i) {
        const AvoidanceNeighbor nb{b, vb, 0.4F};
        const AvoidanceNeighbor na{a, va, 0.4F};
        const glm::vec2 desiredA = glm::normalize(glm::vec2(10, 0) - a) * speed;
        const glm::vec2 desiredB = glm::normalize(glm::vec2(0, 0) - b) * speed;
        va = avoidNeighbors(a, 0.4F, va, desiredA, speed, std::span(&nb, 1));
        vb = avoidNeighbors(b, 0.4F, vb, desiredB, speed, std::span(&na, 1));
        a += va * dt;
        b += vb * dt;
        minGap = std::min(minGap, glm::distance(a, b));
    }
    EXPECT_GT(minGap, 0.6F) << "agents must not walk through each other";
    EXPECT_LT(glm::distance(a, glm::vec2(10, 0)), 1.5F) << "and still reach their goals";
}

// --------------------------------------------------------------------------------------------
// Tactics
// --------------------------------------------------------------------------------------------

TEST(Tactics, CoverIsGeneratedBehindWallsAndRespectsTheThreatDirection) {
    NavGeometry geometry;
    addFloor(geometry, 0, 0, 48, 48, 0.0F);
    // A 3 m high, 10 m wide wall at z = 24 (faces north/south).
    const glm::mat4 wall = glm::translate(glm::mat4(1.0F), glm::vec3(24.0F, 1.5F, 24.0F));
    geometry.addBox(wall, {5.0F, 1.5F, 0.3F});
    const NavMesh mesh = build(geometry, 48);

    // Simple analytic probe: the wall's AABB.
    const CoverMap::Probe probe = [](const glm::vec3& from, const glm::vec3& to) {
        const glm::vec3 lo{19.0F, 0.0F, 23.7F};
        const glm::vec3 hi{29.0F, 3.0F, 24.3F};
        glm::vec3 dir = to - from;
        float t0 = 0.0F;
        float t1 = 1.0F;
        for (int axis = 0; axis < 3; ++axis) {
            if (std::abs(dir[axis]) < 1e-6F) {
                if (from[axis] < lo[axis] || from[axis] > hi[axis])
                    return false;
                continue;
            }
            float a = (lo[axis] - from[axis]) / dir[axis];
            float b = (hi[axis] - from[axis]) / dir[axis];
            if (a > b)
                std::swap(a, b);
            t0 = std::max(t0, a);
            t1 = std::min(t1, b);
            if (t0 > t1)
                return false;
        }
        return true;
    };
    CoverMap covers;
    const std::size_t created = covers.generate(mesh, {0, -5, 0}, {48, 5, 48}, probe);
    EXPECT_GT(created, 4U);

    CoverQuery query;
    query.agentPosition = {24, 0, 18};
    query.threatPosition = {24, 0, 4}; // enemy south of the wall
    query.requester = 1;
    CoverPoint* cover = covers.findBest(query);
    ASSERT_NE(cover, nullptr);
    EXPECT_GT(cover->position.z, 24.0F) << "cover must be on the far side of the wall, away from the threat";
    EXPECT_EQ(cover->height, CoverHeight::High);
    EXPECT_GT(CoverMap::protection(*cover, query.threatPosition), 0.5F);

    // Reservation: a second soldier gets a different spot.
    ASSERT_TRUE(covers.reserve(cover->id, 1, 0.0F, 10.0F));
    query.requester = 2;
    CoverPoint* other = covers.findBest(query);
    ASSERT_NE(other, nullptr);
    EXPECT_NE(other->id, cover->id);
    covers.release(1);
}

TEST(Tactics, AttackTokensLimitSimultaneousAttackers) {
    AttackTokens tokens;
    EXPECT_TRUE(tokens.request(100, 1, 0.0F, 2, 3.0F));
    EXPECT_TRUE(tokens.request(100, 2, 0.0F, 2, 3.0F));
    EXPECT_FALSE(tokens.request(100, 3, 0.0F, 2, 3.0F));
    EXPECT_TRUE(tokens.request(100, 1, 1.0F, 2, 3.0F)) << "holders renew";
    EXPECT_TRUE(tokens.request(100, 3, 5.0F, 2, 3.0F)) << "expired tokens free up";
    tokens.release(1);
    EXPECT_FALSE(tokens.holds(100, 1, 5.0F));
}

TEST(Tactics, SquadsShareTheNewestSighting) {
    SquadRegistry squads;
    squads.join(3, 10);
    squads.join(3, 11);
    squads.shareTarget(3, 99, {5, 0, 5}, 4.0F);
    squads.shareTarget(3, 99, {1, 0, 1}, 2.0F); // older news is ignored
    const SquadInfo* info = squads.find(3);
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->members.size(), 2U);
    EXPECT_FLOAT_EQ(info->targetPosition.x, 5.0F);
    squads.leave(3, 10);
    EXPECT_EQ(squads.find(3)->leader, 11U);
    squads.leave(3, 11);
    EXPECT_EQ(squads.find(3), nullptr);
}

TEST(Tactics, PositionQueryFindsAFlankingPoint) {
    NavGeometry geometry;
    addFloor(geometry, 0, 0, 48, 48, 0.0F);
    const NavMesh mesh = build(geometry, 48);
    const NavPoint origin = mesh.locate({10, 0, 24});
    const glm::vec3 enemy{30, 0, 24};
    std::vector<PositionCandidate> candidates;
    samplePositions(mesh, origin, 30.0F, 3.0F, 400, {}, candidates);
    ASSERT_GT(candidates.size(), 20U);
    // A flank: roughly 90 degrees off the line from our squad to the enemy, in weapon range.
    const std::size_t best = pickBest(candidates, [&](const PositionCandidate& c) {
        const glm::vec3 toEnemy = glm::normalize(enemy - origin.pos);
        const glm::vec3 fromEnemy = glm::normalize(c.point.pos - enemy);
        const float angle = std::abs(glm::dot(glm::vec2(toEnemy.x, toEnemy.z), glm::vec2(fromEnemy.x, fromEnemy.z)));
        const float range = glm::distance(c.point.pos, enemy);
        if (range < 12.0F || range > 25.0F)
            return -1.0F;
        return 1.0F - angle - 0.01F * c.pathCost;
    });
    ASSERT_NE(best, static_cast<std::size_t>(-1));
    EXPECT_GT(std::abs(candidates[best].point.pos.z - 24.0F), 8.0F) << "the flank is off to the side";
}

// ---------------------------------------------------------------------------------------------
// Intel: hit zones, traces, the where-are-they map
// ---------------------------------------------------------------------------------------------

TEST(AIIntel, HitZonesFollowTheBody) {
    const glm::vec3 feet{0.0F, 0.0F, 0.0F};
    // Facing -Z (yaw 0): the right (weapon) arm is on +X.
    EXPECT_EQ(classifyHit(feet, 0.0F, 1.6F, false, {0.0F, 1.7F, 0.0F}), HitZone::Head);
    EXPECT_EQ(classifyHit(feet, 0.0F, 1.6F, false, {0.0F, 1.2F, 0.0F}), HitZone::Torso);
    EXPECT_EQ(classifyHit(feet, 0.0F, 1.6F, false, {0.0F, 0.5F, 0.0F}), HitZone::Legs);
    EXPECT_EQ(classifyHit(feet, 0.0F, 1.6F, false, {0.3F, 1.2F, 0.0F}), HitZone::WeaponArm);
    EXPECT_EQ(classifyHit(feet, 0.0F, 1.6F, false, {-0.3F, 1.2F, 0.0F}), HitZone::SupportArm);
    // Turned around, the sides swap.
    EXPECT_EQ(classifyHit(feet, 180.0F, 1.6F, false, {0.3F, 1.2F, 0.0F}), HitZone::SupportArm);
    // Crouched: the head is lower.
    EXPECT_EQ(classifyHit(feet, 0.0F, 1.6F, true, {0.0F, 1.2F, 0.0F}), HitZone::Head);
    EXPECT_GT(zoneDamageMultiplier(HitZone::Head), zoneDamageMultiplier(HitZone::Torso));
    EXPECT_LT(zoneDamageMultiplier(HitZone::Legs), zoneDamageMultiplier(HitZone::Torso));
}

TEST(AIIntel, TracesAreFoundNearbyFadeAndFormTrails) {
    TraceMap map;
    const std::uint32_t body = map.add(TraceType::Body, {0, 0, 0}, 0.0F, 7);
    map.add(TraceType::Magazine, {50, 0, 0}, 0.0F);
    // A blood trail of actor 9 heading +Z.
    for (int i = 0; i < 4; ++i)
        map.add(TraceType::Blood, {0.0F, 0.0F, 2.0F * static_cast<float>(i)}, static_cast<float>(i), 9);
    std::vector<const Trace*> near;
    map.query({0, 0, 0}, 10.0F, near);
    EXPECT_EQ(near.size(), 5U); // body + 4 drops, not the far magazine
    const Trace* next = map.nextInTrail(9, TraceType::Blood, {0, 0, 2}, 5.0F, 4U); // after the drop at z=2 (id 4)
    ASSERT_NE(next, nullptr);
    EXPECT_FLOAT_EQ(next->position.z, 4.0F) << "the next drop is the oldest newer one";
    map.prune(10000.0F);
    EXPECT_NE(map.get(body), nullptr) << "bodies stay until removed";
    EXPECT_EQ(map.size(), 1U) << "blood and magazines fade";
    map.removeOwned(7, TraceType::Body);
    EXPECT_EQ(map.size(), 0U);
}

TEST(AIIntel, IntelMapDecaysAndSearchingLowersIt) {
    IntelMap map(16.0F, 100.0F);
    map.report({100, 0, 100}, 4.0F, 0.0F);
    map.report({-200, 0, 0}, 1.0F, 0.0F);
    EXPECT_NEAR(map.heat({100, 0, 100}, 0.0F), 4.0F, 1e-3F);
    EXPECT_NEAR(map.heat({100, 0, 100}, 100.0F), 2.0F, 1e-2F) << "half life";
    glm::vec3 hot;
    ASSERT_TRUE(map.hottest({0, 0, 0}, 300.0F, 0.5F, 0.0F, hot));
    EXPECT_NEAR(hot.x, 104.0F, 8.1F);
    map.searched(hot, 20.0F, 0.1F, 0.0F);
    ASSERT_TRUE(map.hottest({0, 0, 0}, 300.0F, 0.5F, 0.0F, hot));
    EXPECT_LT(hot.x, 0.0F) << "after a fruitless search the other lead is hotter";
    EXPECT_FALSE(map.hottest({0, 0, 0}, 50.0F, 0.5F, 0.0F, hot)) << "out of radius";
}
