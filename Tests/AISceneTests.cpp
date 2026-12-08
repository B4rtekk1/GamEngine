#include "Engine/AI/AI.h"
#include "Engine/ECS/Components/CharacterControllerComponent.h"
#include "Engine/Scene/Scene.h"
#include "Engine/Scene/SceneEditor.h"
#include "Engine/Scene/SceneSerializer.h"
#include "Engine/Scripting/ScriptEvents.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace Engine;

struct Arena {
    Scene scene;
    Actor ground;

    explicit Arena(const float half = 40.0F) {
        ground = scene.createActor("Ground");
        ground.setPosition({0.0F, -0.5F, 0.0F});
        ground.addBoxCollider({half, 0.5F, half});
        Actor surface = scene.createActor("NavMesh");
        scene.editor().add<NavMeshSurfaceComponent>(scene.findEntity(surface.id()),
                                                    NavMeshSurfaceComponent{.coverage = NavMeshCoverage::WholeScene});
    }

    Actor wall(const std::string& name, const Vec3 center, const Vec3 half) {
        Actor w = scene.createActor(name);
        w.setPosition(center);
        w.addBoxCollider(half);
        return w;
    }

    Actor soldier(const std::string& name, const Vec3 position, const AIAgentComponent& config = {}) {
        Actor a = scene.createActor(name);
        a.setPosition(position);
        const Entity entity = scene.findEntity(a.id());
        scene.editor().add<CharacterControllerComponent>(entity, CharacterControllerComponent{});
        scene.editor().add<CharacterControllerInput>(entity);
        scene.editor().add<AIAgentComponent>(entity, config);
        return a;
    }

    Actor player(const Vec3 position) {
        Actor a = scene.createActor("Player");
        a.setPosition(position);
        const Entity entity = scene.findEntity(a.id());
        scene.editor().add<CharacterControllerComponent>(entity, CharacterControllerComponent{});
        scene.editor().add<CharacterControllerInput>(entity);
        scene.editor().add<AIPerceivableComponent>(entity, AIPerceivableComponent{});
        return a;
    }

    void step(const int frames, const float dt = 1.0F / 60.0F) {
        for (int i = 0; i < frames; ++i) {
            AI::update(scene, dt);
            scene.physics().system().update(scene, dt);
        }
    }

    /** Steps until `done` returns true; returns whether it did within `seconds`. */
    template <typename Predicate> bool stepUntil(Predicate&& done, const float seconds) {
        const int frames = static_cast<int>(seconds * 60.0F);
        for (int i = 0; i < frames; ++i) {
            step(1);
            if (done())
                return true;
        }
        return false;
    }
};

AIAgentComponent deadlyShot() {
    AIAgentComponent config;
    config.accuracy = 0.95F;
    config.reactionTime = 0.3F;
    return config;
}

} // namespace

TEST(AIScene, BakesTheNavMeshFromStaticColliders) {
    Arena arena;
    arena.wall("Wall", {0.0F, 1.5F, 0.0F}, {0.25F, 1.5F, 12.0F});
    AI::bakeNow(arena.scene);
    AI::NavMesh* mesh = AI::navMesh(arena.scene);
    ASSERT_NE(mesh, nullptr);
    EXPECT_GT(mesh->polyCount(), 0U);
    std::vector<Vec3> path;
    ASSERT_TRUE(AI::findPath(arena.scene, {-10.0F, 0.0F, 0.0F}, {10.0F, 0.0F, 0.0F}, path));
    float length = 0.0F;
    for (std::size_t i = 1; i < path.size(); ++i)
        length += (path[i] - path[i - 1]).length();
    EXPECT_GT(length, 30.0F) << "the wall is 24 m long: the route has to go around it";
    EXPECT_GT(AI::stats(arena.scene).navPolys, 0U);
}

TEST(AIScene, AgentPatrolsAroundObstaclesAndNeverWalksThroughThem) {
    Arena arena;
    arena.wall("Wall", {5.0F, 1.5F, 0.0F}, {0.25F, 1.5F, 6.0F});
    Actor route = arena.scene.createActor("Route");
    AIPatrolRouteComponent points;
    points.points = {Vec3{10.0F, 0.0F, 0.0F}, Vec3{-10.0F, 0.0F, 0.0F}};
    points.waitSeconds = 0.3F;
    arena.scene.editor().add<AIPatrolRouteComponent>(arena.scene.findEntity(route.id()), points);
    AIAgentComponent config;
    config.patrolRoute = "Route";
    const Actor guard = arena.soldier("Guard", {-10.0F, 0.0F, 0.0F}, config);
    AI::bakeNow(arena.scene);

    bool crossedWall = false;
    bool reachedEast = false;
    const bool done = arena.stepUntil(
        [&] {
            const Vec3 p = guard.worldPosition();
            if (std::abs(p.x() - 5.0F) < 0.3F && std::abs(p.z()) < 6.0F)
                crossedWall = true;
            reachedEast = reachedEast || p.x() > 9.0F;
            return reachedEast;
        },
        40.0F);
    EXPECT_TRUE(done) << "the soldier must reach the first waypoint";
    EXPECT_FALSE(crossedWall);
    const auto view = AI::inspect(arena.scene, guard);
    ASSERT_TRUE(view.has_value());
    EXPECT_TRUE(view->mode == AI::AgentMode::Patrol || view->mode == AI::AgentMode::Idle);
}

TEST(AIScene, SoldierSpotsThePlayerInFrontOfItAndOpensFire) {
    Arena arena;
    const Actor player = arena.player({0.0F, 0.0F, -18.0F});
    const Actor soldier = arena.soldier("Soldier", {0.0F, 0.0F, 0.0F}, deadlyShot()); // faces -Z
    AI::bakeNow(arena.scene);
    int shots = 0;
    int damage = 0;
    const auto shotSub = EventBus::global().subscribe<AI::AIShotEvent>([&](const AI::AIShotEvent&) { ++shots; });
    const auto damageSub = EventBus::global().subscribe<AI::AIDamageEvent>([&](const AI::AIDamageEvent& e) {
        if (e.victim.id() == player.id())
            ++damage;
    });
    const bool engaged = arena.stepUntil(
        [&] {
            const auto view = AI::inspect(arena.scene, soldier);
            return view && view->mode == AI::AgentMode::Combat && shots > 0;
        },
        12.0F);
    EXPECT_TRUE(engaged) << "mode=" << static_cast<int>(AI::inspect(arena.scene, soldier)->mode)
                         << " awareness=" << AI::inspect(arena.scene, soldier)->awareness;
    arena.step(60 * 6);
    EXPECT_GT(shots, 5);
    EXPECT_GT(damage, 0) << "a competent shooter lands hits on a standing target at 18 m";
}

TEST(AIScene, WallsBlockSight) {
    Arena arena;
    arena.wall("Barrier", {0.0F, 2.0F, -9.0F}, {20.0F, 2.0F, 0.3F});
    arena.player({0.0F, 0.0F, -18.0F});
    const Actor soldier = arena.soldier("Soldier", {0.0F, 0.0F, 0.0F}, deadlyShot());
    AI::bakeNow(arena.scene);
    int shots = 0;
    const auto sub = EventBus::global().subscribe<AI::AIShotEvent>([&](const AI::AIShotEvent&) { ++shots; });
    arena.step(60 * 8);
    EXPECT_EQ(shots, 0);
    const auto view = AI::inspect(arena.scene, soldier);
    ASSERT_TRUE(view.has_value());
    EXPECT_NE(view->mode, AI::AgentMode::Combat);
}

TEST(AIScene, GunshotsAreHeardAndInvestigated) {
    Arena arena;
    const Actor soldier = arena.soldier("Soldier", {0.0F, 0.0F, 0.0F});
    AI::bakeNow(arena.scene);
    arena.step(30);
    AI::reportNoise(arena.scene, {0.0F, 0.0F, 25.0F}, 90.0F, AI::StimulusType::Gunshot);
    const bool investigating = arena.stepUntil(
        [&] {
            const auto view = AI::inspect(arena.scene, soldier);
            return view && view->mode == AI::AgentMode::Investigate;
        },
        3.0F);
    EXPECT_TRUE(investigating);
    arena.step(60 * 6);
    EXPECT_GT(soldier.worldPosition().z(), 5.0F) << "the soldier walks towards where the sound came from";
}

TEST(AIScene, AgentsDieAndPublishEvents) {
    Arena arena;
    const Actor victim = arena.soldier("Victim", {0.0F, 0.0F, 0.0F});
    const Actor killer = arena.player({0.0F, 0.0F, -10.0F});
    AI::bakeNow(arena.scene);
    arena.step(5);
    int deaths = 0;
    const auto sub = EventBus::global().subscribe<AI::AIDeathEvent>([&](const AI::AIDeathEvent& e) {
        if (e.agent.id() == victim.id() && e.killer.id() == killer.id())
            ++deaths;
    });
    EXPECT_TRUE(AI::damage(arena.scene, victim, 40.0F, killer, {}));
    EXPECT_EQ(AI::inspect(arena.scene, victim)->health, 60.0F);
    EXPECT_TRUE(AI::damage(arena.scene, victim, 100.0F, killer, {}));
    EXPECT_EQ(deaths, 1);
    EXPECT_EQ(AI::inspect(arena.scene, victim)->mode, AI::AgentMode::Dead);
    EXPECT_FALSE(AI::damage(arena.scene, arena.ground, 5.0F, killer, {})) << "not an agent";
}

TEST(AIScene, BlastingAWallOpensTheRouteAfterTheTilesRebuild) {
    Arena arena;
    const Actor wall = arena.wall("Dam", {0.0F, 2.0F, 0.0F}, {0.3F, 2.0F, 40.0F});
    arena.player({-8.0F, 0.0F, 0.0F}); // keeps the tiles around the action alive
    AI::bakeNow(arena.scene);
    std::vector<Vec3> path;
    const bool pathBefore = AI::findPath(arena.scene, {-10.0F, 0.0F, 0.0F}, {10.0F, 0.0F, 0.0F}, path);
    // The dam spans the whole arena: the best a path can do is stop at the wall (a partial path).
    EXPECT_TRUE(!pathBefore || path.back().x() < 0.0F);

    arena.scene.destroy(wall);
    const bool opened = arena.stepUntil(
        [&] {
            if (!AI::findPath(arena.scene, {-10.0F, 0.0F, 0.0F}, {10.0F, 0.0F, 0.0F}, path))
                return false;
            float l = 0.0F;
            for (std::size_t i = 1; i < path.size(); ++i)
                l += (path[i] - path[i - 1]).length();
            return l < 21.5F;
        },
        6.0F);
    EXPECT_TRUE(opened) << "tiles under the destroyed collider are rebuilt on workers and linked in";
}

TEST(AIScene, AIComponentsSurviveASceneRoundTrip) {
    Scene scene;
    Actor agent = scene.createActor("Agent");
    AIAgentComponent config;
    config.faction = AIFaction::Ally;
    config.squad = 7;
    config.archetype = AIArchetype::Sniper;
    config.role = AIRolePreference::Marksman;
    config.accuracy = 0.8F;
    config.patrolRoute = "North loop";
    scene.editor().add<AIAgentComponent>(scene.findEntity(agent.id()), config);
    Actor route = scene.createActor("North loop");
    AIPatrolRouteComponent patrol;
    patrol.points = {Vec3{1, 2, 3}, Vec3{4, 5, 6}};
    patrol.pingPong = true;
    patrol.loop = false;
    scene.editor().add<AIPatrolRouteComponent>(scene.findEntity(route.id()), patrol);
    Actor surface = scene.createActor("Surface");
    NavMeshSurfaceComponent nav;
    nav.coverage = NavMeshCoverage::WholeScene;
    nav.streamRadius = 77.0F;
    nav.settings.agentRadius = 0.55F;
    nav.settings.tileCells = 64;
    scene.editor().add<NavMeshSurfaceComponent>(scene.findEntity(surface.id()), nav);
    Actor link = scene.createActor("Link");
    NavMeshLinkComponent jump;
    jump.kind = AI::OffMeshKind::Climb;
    jump.end = Vec3{0, 3, 1};
    scene.editor().add<NavMeshLinkComponent>(scene.findEntity(link.id()), jump);
    Actor target = scene.createActor("Target");
    scene.editor().add<AIPerceivableComponent>(scene.findEntity(target.id()),
                                               AIPerceivableComponent{.faction = AIFaction::Civilian, .visibility = 0.5F});

    std::stringstream stream;
    SceneSerializer::save(scene, stream);
    Scene loaded;
    SceneSerializer::load(loaded, stream);
    const Actor a2 = loaded.findActor("Agent");
    ASSERT_TRUE(a2.valid());
    const auto& c = loaded.editor().read<AIAgentComponent>(loaded.findEntity(a2.id()));
    EXPECT_EQ(c, config);
    EXPECT_EQ(loaded.editor().read<AIPatrolRouteComponent>(loaded.findEntity(loaded.findActor("North loop").id())), patrol);
    EXPECT_EQ(loaded.editor().read<NavMeshSurfaceComponent>(loaded.findEntity(loaded.findActor("Surface").id())), nav);
    EXPECT_EQ(loaded.editor().read<NavMeshLinkComponent>(loaded.findEntity(loaded.findActor("Link").id())), jump);
    EXPECT_EQ(loaded.editor().read<AIPerceivableComponent>(loaded.findEntity(loaded.findActor("Target").id())).visibility,
              0.5F);
}

TEST(AIScene, SquadSplitsIntoRolesAndLimitsHowManyShootAtOnce) {
    Arena arena(60.0F);
    // Two low walls give the squad something to hide behind.
    arena.wall("Cover A", {-6.0F, 0.6F, -6.0F}, {2.5F, 0.6F, 0.3F});
    arena.wall("Cover B", {6.0F, 1.0F, -4.0F}, {2.5F, 1.0F, 0.3F});
    const Actor player = arena.player({0.0F, 0.0F, -40.0F});
    AIAgentComponent config = deadlyShot();
    config.squad = 5;
    config.accuracy = 0.7F;
    std::vector<Actor> squad;
    for (int i = 0; i < 4; ++i)
        squad.push_back(arena.soldier("Soldier " + std::to_string(i), {-6.0F + 4.0F * static_cast<float>(i), 0.0F, 6.0F}, config));
    AI::bakeNow(arena.scene);

    std::unordered_map<ObjectId, int> shotsByAgent;
    std::vector<ObjectId> window;
    int worstShootersPerSecond = 0;
    int frame = 0;
    const auto sub = EventBus::global().subscribe<AI::AIShotEvent>([&](const AI::AIShotEvent& e) {
        ++shotsByAgent[e.shooter.id()];
        window.push_back(e.shooter.id());
    });
    // Everybody is turned towards the player so the fight starts immediately.
    for (const Actor& s : squad)
        AI::alert(arena.scene, s, player);
    for (; frame < 60 * 14; ++frame) {
        arena.step(1);
        if (frame % 60 == 59) {
            std::sort(window.begin(), window.end());
            window.erase(std::unique(window.begin(), window.end()), window.end());
            worstShootersPerSecond = std::max(worstShootersPerSecond, static_cast<int>(window.size()));
            window.clear();
        }
    }
    std::set<std::uint8_t> roles;
    int engaged = 0;
    for (const Actor& s : squad) {
        const auto view = AI::inspect(arena.scene, s);
        ASSERT_TRUE(view.has_value());
        roles.insert(view->role);
        engaged += view->mode == AI::AgentMode::Combat ? 1 : 0;
    }
    EXPECT_EQ(engaged, 4);
    EXPECT_GE(roles.size(), 3U) << "the squad assigns different roles";
    EXPECT_GE(shotsByAgent.size(), 2U);
    EXPECT_LE(worstShootersPerSecond, 3) << "attack tokens keep the rest from all firing at once";
}

TEST(AIScene, ASquadMateShotToZeroIsDownedNotDeadWhileSomeoneCanHelp) {
    Arena arena;
    AIAgentComponent config;
    config.squad = 9;
    const Actor wounded = arena.soldier("Wounded", {0.0F, 0.0F, 0.0F}, config);
    const Actor mate = arena.soldier("Mate", {6.0F, 0.0F, 0.0F}, config);
    const Actor shooter = arena.player({0.0F, 0.0F, -30.0F});
    AI::bakeNow(arena.scene);
    arena.step(5);
    int downedEvents = 0;
    const auto sub = EventBus::global().subscribe<AI::AIDownedEvent>([&](const AI::AIDownedEvent& e) {
        if (e.agent.id() == wounded.id())
            ++downedEvents;
    });
    EXPECT_TRUE(AI::damage(arena.scene, wounded, 500.0F, shooter, {}));
    const auto view = AI::inspect(arena.scene, wounded);
    ASSERT_TRUE(view.has_value());
    EXPECT_EQ(view->mode, AI::AgentMode::Downed);
    EXPECT_EQ(view->health, 0.0F);
    EXPECT_GT(view->bleedOutRemaining, 20.0F);
    EXPECT_EQ(downedEvents, 1);

    // The last one standing has nobody to help it: it dies.
    EXPECT_TRUE(AI::damage(arena.scene, mate, 500.0F, shooter, {}));
    EXPECT_EQ(AI::inspect(arena.scene, mate)->mode, AI::AgentMode::Dead);
}

TEST(AIScene, AgentWithoutAHealthySquadMateDiesAtOnce) {
    Arena arena;
    AIAgentComponent config;
    config.squad = 3;
    const Actor lone = arena.soldier("Lone", {0.0F, 0.0F, 0.0F}, config);
    AI::bakeNow(arena.scene);
    arena.step(5);
    AI::damage(arena.scene, lone, 500.0F);
    EXPECT_EQ(AI::inspect(arena.scene, lone)->mode, AI::AgentMode::Dead);
}

TEST(AIScene, AMedicRunsToTheDownedMateAndRevivesIt) {
    Arena arena;
    AIAgentComponent config;
    config.squad = 4;
    config.reviveSeconds = 2.0F;
    const Actor wounded = arena.soldier("Wounded", {0.0F, 0.0F, 0.0F}, config);
    const Actor medic = arena.soldier("Medic", {14.0F, 0.0F, 0.0F}, config);
    AI::bakeNow(arena.scene);
    arena.step(5);
    std::vector<AI::RescuePhase> phases;
    const auto sub = EventBus::global().subscribe<AI::AIRescueEvent>([&](const AI::AIRescueEvent& e) {
        if (e.wounded.id() == wounded.id())
            phases.push_back(e.phase);
    });
    AI::damage(arena.scene, wounded, 500.0F);
    ASSERT_EQ(AI::inspect(arena.scene, wounded)->mode, AI::AgentMode::Downed);

    bool sawMedicRole = false;
    const bool revived = arena.stepUntil(
        [&] {
            const auto helper = AI::inspect(arena.scene, medic);
            sawMedicRole = sawMedicRole || (helper && helper->rescueRole == 1);
            return AI::inspect(arena.scene, wounded)->mode != AI::AgentMode::Downed;
        },
        25.0F);
    EXPECT_TRUE(revived) << "the medic has to arrive and finish the job before the agent bleeds out";
    EXPECT_TRUE(sawMedicRole);
    const auto after = AI::inspect(arena.scene, wounded);
    ASSERT_TRUE(after.has_value());
    EXPECT_NE(after->mode, AI::AgentMode::Dead);
    EXPECT_NEAR(after->health, 40.0F, 0.5F) << "revived with revivedHealthFraction of its health";
    ASSERT_GE(phases.size(), 3U);
    EXPECT_EQ(phases.front(), AI::RescuePhase::Called);
    EXPECT_EQ(phases.back(), AI::RescuePhase::Revived);
    EXPECT_FALSE(AI::revive(arena.scene, wounded)) << "already on its feet";
}

TEST(AIScene, ADownedAgentBleedsOutWhenNobodyMayHelp) {
    Arena arena;
    AIAgentComponent config;
    config.squad = 6;
    config.bleedOutSeconds = 3.0F;
    config.canRescue = false;
    const Actor wounded = arena.soldier("Wounded", {0.0F, 0.0F, 0.0F}, config);
    const Actor mate = arena.soldier("Mate", {5.0F, 0.0F, 0.0F}, config);
    AI::bakeNow(arena.scene);
    arena.step(5);
    AI::damage(arena.scene, wounded, 500.0F);
    ASSERT_EQ(AI::inspect(arena.scene, wounded)->mode, AI::AgentMode::Downed);
    arena.step(60);
    EXPECT_EQ(AI::inspect(arena.scene, wounded)->mode, AI::AgentMode::Downed);
    arena.step(150);
    EXPECT_EQ(AI::inspect(arena.scene, wounded)->mode, AI::AgentMode::Dead);
    EXPECT_NE(AI::inspect(arena.scene, mate)->mode, AI::AgentMode::Dead);
}

TEST(AIScene, SquadMatesCoverTheWoundedWhileTheMedicWorks) {
    Arena arena(60.0F);
    arena.wall("Cover", {0.0F, 1.0F, -6.0F}, {4.0F, 1.0F, 0.3F});
    const Actor enemy = arena.player({0.0F, 0.0F, -35.0F});
    AIAgentComponent config = deadlyShot();
    config.squad = 8;
    config.reviveSeconds = 2.5F;
    std::vector<Actor> squad;
    for (int i = 0; i < 3; ++i)
        squad.push_back(arena.soldier("Soldier " + std::to_string(i), {-4.0F + 4.0F * static_cast<float>(i), 0.0F, 8.0F}, config));
    AI::bakeNow(arena.scene);
    arena.step(5);
    for (const Actor& s : squad)
        AI::alert(arena.scene, s, enemy);
    arena.step(60 * 3);
    AI::damage(arena.scene, squad[0], 500.0F, enemy, {});
    ASSERT_EQ(AI::inspect(arena.scene, squad[0])->mode, AI::AgentMode::Downed);

    bool sawGuard = false;
    bool sawMedic = false;
    int shotsWhileRescuing = 0;
    const auto sub = EventBus::global().subscribe<AI::AIShotEvent>([&](const AI::AIShotEvent& e) {
        if (e.shooter.id() == squad[1].id() || e.shooter.id() == squad[2].id())
            ++shotsWhileRescuing;
    });
    const bool revived = arena.stepUntil(
        [&] {
            for (std::size_t i = 1; i < squad.size(); ++i) {
                const auto view = AI::inspect(arena.scene, squad[i]);
                sawGuard = sawGuard || (view && view->rescueRole == 2);
                sawMedic = sawMedic || (view && view->rescueRole == 1);
            }
            return AI::inspect(arena.scene, squad[0])->mode != AI::AgentMode::Downed;
        },
        24.0F);
    EXPECT_TRUE(revived);
    EXPECT_TRUE(sawMedic);
    EXPECT_TRUE(sawGuard) << "the third member covers instead of leaving the wounded alone";
    EXPECT_GT(shotsWhileRescuing, 0) << "covering fire at the threat";
}

TEST(AIScene, RescueSettingsSurviveASceneRoundTrip) {
    Scene scene;
    Actor soldier = scene.createActor("Soldier");
    AIAgentComponent config;
    config.squad = 2;
    config.bleedOutSeconds = 11.0F;
    config.downedHealth = 40.0F;
    config.reviveSeconds = 3.5F;
    config.revivedHealthFraction = 0.6F;
    config.canRescue = false;
    scene.editor().add<AIAgentComponent>(scene.findEntity(soldier.id()), config);
    std::stringstream stream;
    SceneSerializer::save(scene, stream);
    Scene loaded;
    SceneSerializer::load(loaded, stream);
    const Actor again = loaded.findActor("Soldier");
    ASSERT_TRUE(again.valid());
    const auto& restored = loaded.editor().read<AIAgentComponent>(loaded.findEntity(again.id()));
    EXPECT_EQ(restored.bleedOutSeconds, 11.0F);
    EXPECT_EQ(restored.downedHealth, 40.0F);
    EXPECT_EQ(restored.reviveSeconds, 3.5F);
    EXPECT_EQ(restored.revivedHealthFraction, 0.6F);
    EXPECT_FALSE(restored.canRescue);
}

TEST(AIScene, ManyAgentsFitInAFrameBudget) {
    Arena arena(80.0F);
    for (int i = 0; i < 4; ++i)
        arena.wall("Block " + std::to_string(i), {-30.0F + 20.0F * static_cast<float>(i), 1.5F, 10.0F}, {4.0F, 1.5F, 0.4F});
    arena.player({0.0F, 0.0F, 0.0F}); // inside everybody's view range: a real firefight, not idle agents
    AIAgentComponent config;
    config.accuracy = 0.4F;
    for (int i = 0; i < 100; ++i) {
        AIAgentComponent c = config;
        c.squad = 1U + static_cast<std::uint32_t>(i / 5);
        arena.soldier("Grunt " + std::to_string(i),
                      {-45.0F + 9.0F * static_cast<float>(i % 10), 0.0F, 20.0F + 5.0F * static_cast<float>(i / 10)}, c);
    }
    AI::bakeNow(arena.scene);
    arena.step(60); // settle
    double total = 0.0;
    double worst = 0.0;
    const int frames = 60 * 6;
    for (int i = 0; i < frames; ++i) {
        const auto begin = std::chrono::steady_clock::now();
        AI::update(arena.scene, 1.0F / 60.0F);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        total += ms;
        worst = std::max(worst, ms);
        arena.scene.physics().system().update(arena.scene, 1.0F / 60.0F);
    }
    const AI::Stats stats = AI::stats(arena.scene);
    std::printf("[ai perf] 100 agents in a firefight: avg %.3f ms, worst %.3f ms per AI::update (debug build); %zu polys, %zu cover points\n",
                total / frames, worst, stats.navPolys, stats.coverPoints);
    EXPECT_EQ(stats.agents, 100U);
    EXPECT_LT(total / frames, 40.0) << "a debug build (checked PhysX rays) must still keep a 100-agent firefight playable";
}

TEST(AIScene, DebugOverlaysAppearAndDisappear) {
    Arena arena;
    arena.wall("Wall", {0.0F, 1.5F, 5.0F}, {4.0F, 1.5F, 0.3F});
    arena.player({0.0F, 0.0F, 0.0F});
    arena.soldier("Soldier", {10.0F, 0.0F, 0.0F});
    AI::bakeNow(arena.scene);
    AI::settings(arena.scene).debugFlags = AI::DebugNavMesh | AI::DebugCover | AI::DebugPaths;
    arena.step(60);
    EXPECT_TRUE(arena.scene.findActor("__AI Debug NavMesh").valid());
    EXPECT_TRUE(arena.scene.findActor("__AI Debug Cover").valid());
    EXPECT_TRUE(arena.scene.findActor("__AI Debug Paths").valid());
    AI::settings(arena.scene).debugFlags = 0;
    arena.step(2);
    EXPECT_FALSE(arena.scene.findActor("__AI Debug NavMesh").valid());
    EXPECT_FALSE(arena.scene.findActor("__AI Debug Paths").valid());
}
