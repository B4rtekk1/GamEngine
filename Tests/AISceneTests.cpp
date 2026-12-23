#include "Engine/AI/AI.h"
#include "Engine/Effects/CombatEffects.h"
#include "Engine/ECS/Components/CharacterControllerComponent.h"
#include "Engine/Scene/Scene.h"
#include "Engine/Scene/SceneEditor.h"
#include "Engine/Scene/SceneSerializer.h"
#include "Engine/Scripting/ScriptEvents.h"

#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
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

TEST(AIScene, TwoArmiesInACityFitInAFrameBudget) {
    // A dense "city": 1600 static boxes (the geometry scan and streaming must stay cheap), two factions of
    // 50 agents fighting each other (agent-vs-agent sensing, avoidance and tactical queries all scale with n^2).
    Arena arena(160.0F);
    for (int z = 0; z < 40; ++z)
        for (int x = 0; x < 40; ++x)
            if ((x % 8 != 0) && (z % 8 != 0) && ((x + z) % 3 == 0))
                arena.wall("Box " + std::to_string(x) + "_" + std::to_string(z),
                           {-150.0F + 7.5F * static_cast<float>(x), 1.5F, -150.0F + 7.5F * static_cast<float>(z)},
                           {1.2F, 1.5F, 1.2F});
    arena.player({0.0F, 0.0F, -120.0F});
    std::vector<Actor> units;
    for (int i = 0; i < 100; ++i) {
        AIAgentComponent c;
        c.accuracy = 0.35F;
        const bool ally = i % 2 == 0;
        c.faction = ally ? AIFaction::Ally : AIFaction::Enemy;
        c.squad = 1U + static_cast<std::uint32_t>(i % 2) * 100U + static_cast<std::uint32_t>(i / 10);
        const float side = ally ? -1.0F : 1.0F;
        units.push_back(arena.soldier("Unit " + std::to_string(i),
                      {-40.0F + 8.0F * static_cast<float>((i / 2) % 10), 0.0F, side * (18.0F + 6.0F * static_cast<float>(i / 20))}, c));
    }
    AI::bakeNow(arena.scene);
    arena.step(30);
    double total = 0.0;
    double worst = 0.0;
    double nav = 0.0;
    double sense = 0.0;
    double behavior = 0.0;
    double move = 0.0;
    double rays = 0.0;
    const int frames = 60 * 8;
    for (int i = 0; i < frames; ++i) {
        const auto begin = std::chrono::steady_clock::now();
        AI::update(arena.scene, 1.0F / 60.0F);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        total += ms;
        worst = std::max(worst, ms);
        const AI::Stats frame = AI::stats(arena.scene);
        nav += frame.navMs;
        sense += frame.senseMs;
        behavior += frame.behaviorMs;
        move += frame.moveMs;
        rays += frame.raysCast;
        arena.scene.physics().system().update(arena.scene, 1.0F / 60.0F);
    }
    const AI::Stats stats = AI::stats(arena.scene);
    int fighting = 0;
    int engaged = 0; // fighting, or out of it the way a soldier would be (dead, downed, falling back, bandaging)
    std::map<std::string, int> actions;
    for (const Actor& unit : units)
        if (const auto view = AI::inspect(arena.scene, unit)) {
            fighting += view->mode == AI::AgentMode::Combat ? 1 : 0;
            engaged += view->mode == AI::AgentMode::Combat || view->mode == AI::AgentMode::Dead ||
                               view->mode == AI::AgentMode::Downed || view->alert >= AI::AlertLevel::Searching
                           ? 1
                           : 0;
            ++actions[std::to_string(static_cast<int>(view->mode)) + ":" + view->action];
        }
    for (const auto& [name, count] : actions)
        std::printf("  [ai perf] %s x%d\n", name.c_str(), count);
    std::printf("[ai perf] 50 vs 50 in a 1600-box city: avg %.3f ms (nav %.3f, sense %.3f, behaviour %.3f, move %.3f, %.0f rays), "
                "worst %.3f ms; %zu polys, %zu cover, %d in combat\n",
                total / frames, nav / frames, sense / frames, behavior / frames, move / frames, rays / frames, worst,
                stats.navPolys, stats.coverPoints, fighting);
    EXPECT_GT(engaged, 80) << "the two armies must be at war, not idle";
    EXPECT_LT(total / frames, 40.0);
}

// ---------------------------------------------------------------------------------------------
// GhostSector design: injuries, traces, radio, intel, morale
// ---------------------------------------------------------------------------------------------

TEST(AIScene, HitZonesWoundAndChangeTheSoldier) {
    Arena arena;
    const Actor player = arena.player({0.0F, 0.0F, -30.0F});
    const Actor legShot = arena.soldier("Leg", {-5.0F, 0.0F, 0.0F});
    const Actor armShot = arena.soldier("Arm", {5.0F, 0.0F, 0.0F});
    const Actor headShot = arena.soldier("Head", {15.0F, 0.0F, 0.0F});
    AI::bakeNow(arena.scene);
    arena.step(5);
    std::vector<AI::HitZone> zones;
    const auto sub = EventBus::global().subscribe<AI::AIWoundEvent>([&](const AI::AIWoundEvent& e) { zones.push_back(e.zone); });
    // Hit points on the body (the agents face -Z: the weapon arm is on +X).
    AI::damage(arena.scene, legShot, 20.0F, player, {-5.0F, 0.5F, 0.0F});
    AI::damage(arena.scene, armShot, 20.0F, player, {5.3F, 1.2F, 0.0F});
    AI::damage(arena.scene, headShot, 40.0F, player, {15.0F, 1.7F, 0.0F});
    const auto leg = AI::inspect(arena.scene, legShot);
    const auto arm = AI::inspect(arena.scene, armShot);
    ASSERT_TRUE(leg && arm);
    EXPECT_TRUE(leg->wounds & AI::WoundLeg);
    EXPECT_GT(leg->bleedRate, 0.0F);
    EXPECT_NEAR(leg->health, 100.0F - 20.0F * 0.7F, 1e-3F);
    EXPECT_TRUE(arm->wounds & AI::WoundWeaponArm);
    EXPECT_EQ(AI::inspect(arena.scene, headShot)->mode, AI::AgentMode::Dead) << "40 x3 to the head";
    ASSERT_EQ(zones.size(), 2U) << "wound events for the survivors";
    // The leg-wounded soldier can no longer run: it crawls (slow and crouched) to cover.
    float fastest = 0.0F;
    for (int i = 0; i < 60 * 4; ++i) {
        arena.step(1);
        const auto view = AI::inspect(arena.scene, legShot);
        if (view && view->mode != AI::AgentMode::Dead) {
            const auto input = arena.scene.editor().read<CharacterControllerInput>(arena.scene.findEntity(legShot.id()));
            fastest = std::max(fastest, input.desiredVelocity.length());
        }
    }
    EXPECT_LT(fastest, 1.0F) << "a leg wound means crawling";
    EXPECT_GT(AI::traces(arena.scene)->size(), 0U) << "hits and bleeding leave blood";
}

TEST(AIScene, ABodyFoundOnPatrolRaisesTheAlarmAndIsInvestigated) {
    Arena arena;
    const Actor victim = arena.soldier("Victim", {0.0F, 0.0F, -20.0F});
    const Actor guard = arena.soldier("Guard", {0.0F, 0.0F, 0.0F}); // faces -Z, towards the victim
    AI::bakeNow(arena.scene);
    arena.step(5);
    std::vector<AI::TraceType> noticed;
    const auto sub = EventBus::global().subscribe<AI::AITraceNoticedEvent>(
        [&](const AI::AITraceNoticedEvent& e) { noticed.push_back(e.type); });
    AI::damage(arena.scene, victim, 500.0F); // killed silently (no gunshot to hear)
    const bool searching = arena.stepUntil(
        [&] {
            const auto view = AI::inspect(arena.scene, guard);
            return view && view->alert >= AI::AlertLevel::Searching;
        },
        3.0F);
    EXPECT_TRUE(searching);
    EXPECT_NE(std::find(noticed.begin(), noticed.end(), AI::TraceType::Body), noticed.end());
    arena.step(60 * 6);
    EXPECT_LT(guard.worldPosition().z(), -10.0F) << "the guard goes to the body";
}

TEST(AIScene, BloodTrailsAreFollowed) {
    Arena arena;
    const Actor tracker = arena.soldier("Tracker", {0.0F, 0.0F, 0.0F});
    AI::bakeNow(arena.scene);
    arena.step(5);
    // A trail of the player's blood leading away from the tracker, past its nose.
    const Actor player = arena.player({0.0F, 0.0F, 38.0F}); // far behind the tracker
    for (int i = 0; i < 8; ++i)
        AI::reportTrace(arena.scene, AI::TraceType::Blood, {0.0F, 0.0F, -4.0F - 3.0F * static_cast<float>(i)}, player);
    arena.step(60 * 14);
    EXPECT_LT(tracker.worldPosition().z(), -18.0F) << "the tracker follows the drops to the end of the trail";
}

TEST(AIScene, AMissedRadioReplySendsSomeoneToLook) {
    Arena arena;
    AIAgentComponent radioman;
    radioman.radio = true;
    radioman.radioCheckInterval = 5.0F;
    const Actor sentry = arena.soldier("Radioman", {0.0F, 0.0F, -30.0F}, radioman);
    const Actor patrol = arena.soldier("Patrol", {0.0F, 0.0F, 25.0F});
    AI::bakeNow(arena.scene);
    AI::settings(arena.scene).radioReplyTimeout = 2.0F;
    arena.step(5);
    int checkIns = 0;
    int missed = 0;
    const auto sub = EventBus::global().subscribe<AI::AIRadioEvent>([&](const AI::AIRadioEvent& e) {
        checkIns += e.call == AI::RadioCall::CheckIn ? 1 : 0;
        missed += e.call == AI::RadioCall::MissedReply && e.subject.id() == sentry.id() ? 1 : 0;
    });
    arena.step(60 * 6);
    EXPECT_GT(checkIns, 0);
    EXPECT_EQ(missed, 0);
    AI::damage(arena.scene, sentry, 500.0F); // silent kill, far from the patrol
    const bool reported = arena.stepUntil([&] { return missed > 0; }, 10.0F);
    EXPECT_TRUE(reported);
    arena.step(60 * 20);
    EXPECT_LT(patrol.worldPosition().z(), -10.0F) << "the patrol goes to the silent unit's last position";
}

TEST(AIScene, JammingSilencesTheRadioButTheSilenceIsNoticed) {
    Arena arena;
    AIAgentComponent radioman;
    radioman.radio = true;
    radioman.radioCheckInterval = 5.0F;
    const Actor sentry = arena.soldier("Radioman", {0.0F, 0.0F, -30.0F}, radioman);
    arena.soldier("Other", {0.0F, 0.0F, 30.0F});
    AI::bakeNow(arena.scene);
    AI::settings(arena.scene).radioReplyTimeout = 2.0F;
    int missed = 0;
    const auto sub = EventBus::global().subscribe<AI::AIRadioEvent>([&](const AI::AIRadioEvent& e) {
        missed += e.call == AI::RadioCall::MissedReply && e.subject.id() == sentry.id() ? 1 : 0;
    });
    AI::jamRadio(arena.scene, {0.0F, 0.0F, -30.0F}, 10.0F, 60.0F);
    EXPECT_TRUE(arena.stepUntil([&] { return missed > 0; }, 12.0F)) << "a jammed unit cannot answer either";
    // Answering for it buys time.
    missed = 0;
    EXPECT_TRUE(AI::answerRadio(arena.scene, sentry));
    arena.step(60 * 4);
    EXPECT_EQ(missed, 0);
}

TEST(AIScene, SquadsHuntWhereTheEvidencePoints) {
    Arena arena(60.0F);
    const Actor hunter = arena.soldier("Hunter", {0.0F, 0.0F, 0.0F});
    AI::bakeNow(arena.scene);
    arena.step(5);
    AI::damage(arena.scene, hunter, 5.0F); // shot at by nobody it saw: it is on edge (Searching), no target
    AI::reportIntel(arena.scene, AIFaction::Enemy, {40.0F, 0.0F, 40.0F}, 5.0F); // "a civilian saw them over there"
    EXPECT_GT(AI::intelAt(arena.scene, AIFaction::Enemy, {40.0F, 0.0F, 40.0F}), 4.0F);
    bool hunted = false;
    for (int i = 0; i < 60 * 25 && !hunted; ++i) {
        arena.step(1);
        hunted = (hunter.worldPosition() - Vec3{40.0F, 0.0F, 40.0F}).length() < 20.0F;
    }
    EXPECT_TRUE(hunted) << "it went to search where the evidence points";
    EXPECT_TRUE(AI::inspect(arena.scene, hunter)->hunting || AI::inspect(arena.scene, hunter)->mode == AI::AgentMode::Search);
}

TEST(AIScene, AlertLevelsCoolDownWhenNothingIsFound) {
    Arena arena;
    const Actor soldier = arena.soldier("Soldier", {0.0F, 0.0F, 0.0F});
    AI::bakeNow(arena.scene);
    arena.step(5);
    AI::reportTrace(arena.scene, AI::TraceType::Magazine, {0.0F, 0.0F, -4.0F});
    EXPECT_TRUE(arena.stepUntil([&] { return AI::inspect(arena.scene, soldier)->alert == AI::AlertLevel::Suspicious; }, 3.0F));
    EXPECT_TRUE(arena.stepUntil([&] { return AI::inspect(arena.scene, soldier)->alert == AI::AlertLevel::Calm; }, 200.0F))
        << "suspicion fades if nothing else turns up";
}

TEST(AIScene, ASquadThatLostHalfItsMenCallsForReinforcements) {
    Arena arena;
    AIAgentComponent cfg;
    cfg.squad = 7;
    cfg.bleedOutSeconds = 0.0F; // die at once
    std::vector<Actor> squad;
    for (int i = 0; i < 4; ++i) {
        AIAgentComponent c = cfg;
        c.radio = i == 3;
        squad.push_back(arena.soldier("S" + std::to_string(i), {static_cast<float>(i) * 3.0F, 0.0F, 0.0F}, c));
    }
    AI::bakeNow(arena.scene);
    arena.step(5);
    int requests = 0;
    const auto sub = EventBus::global().subscribe<AI::AIReinforcementRequestEvent>([&](const AI::AIReinforcementRequestEvent& e) {
        requests += e.squad == 7 ? 1 : 0;
    });
    AI::damage(arena.scene, squad[0], 500.0F);
    arena.step(90);
    EXPECT_EQ(requests, 0);
    AI::damage(arena.scene, squad[1], 500.0F);
    arena.step(90);
    EXPECT_EQ(requests, 1);
    arena.step(90);
    EXPECT_EQ(requests, 1) << "once";
}

TEST(AIScene, AShakenConscriptFallsBackWhileAVeteranHolds) {
    Arena arena;
    const Actor player = arena.player({0.0F, 0.0F, -25.0F});
    const auto makeSquad = [&](const std::uint32_t id, const float x, const float courage) {
        std::vector<Actor> members;
        for (int i = 0; i < 4; ++i) {
            AIAgentComponent c;
            c.squad = id;
            c.courage = courage;
            c.bleedOutSeconds = 0.0F;
            c.accuracy = 0.05F;
            members.push_back(arena.soldier("M" + std::to_string(id) + "_" + std::to_string(i),
                                            {x + static_cast<float>(i) * 2.0F, 0.0F, 0.0F}, c));
        }
        return members;
    };
    const auto conscripts = makeSquad(1, -20.0F, 0.1F);
    const auto veterans = makeSquad(2, 14.0F, 0.95F);
    AI::bakeNow(arena.scene);
    arena.step(60 * 2);
    for (const auto* members : {&conscripts, &veterans}) {
        AI::damage(arena.scene, (*members)[0], 500.0F, player);
        AI::damage(arena.scene, (*members)[1], 500.0F, player);
        AI::damage(arena.scene, (*members)[2], 30.0F, player, {});
    }
    float conscriptMorale = 1.0F;
    float veteranMorale = 1.0F;
    bool conscriptBroke = false;
    for (int i = 0; i < 60 * 3; ++i) {
        arena.step(1);
        const auto c = AI::inspect(arena.scene, conscripts[2]);
        const auto v = AI::inspect(arena.scene, veterans[2]);
        conscriptMorale = std::min(conscriptMorale, c->morale);
        veteranMorale = std::min(veteranMorale, v->morale);
        conscriptBroke |= c->action == "fall back" || c->mode == AI::AgentMode::Flee;
        EXPECT_NE(v->mode, AI::AgentMode::Flee);
    }
    EXPECT_LT(conscriptMorale, 0.6F);
    EXPECT_TRUE(conscriptBroke) << "losing half the squad breaks a conscript";
}

TEST(AIScene, IntelSettingsSurviveASceneRoundTrip) {
    Scene scene;
    Actor a = scene.createActor("Radioman");
    AIAgentComponent cfg;
    cfg.radio = true;
    cfg.radioCheckInterval = 33.0F;
    cfg.magazineSize = 20;
    cfg.reloadSeconds = 3.5F;
    cfg.bandageSeconds = 7.0F;
    scene.editor().add<AIAgentComponent>(scene.findEntity(a.id()), cfg);
    std::stringstream stream;
    SceneSerializer::save(scene, stream);
    Scene loaded;
    SceneSerializer::load(loaded, stream);
    const Actor b = loaded.findActor("Radioman");
    ASSERT_TRUE(b.valid());
    EXPECT_EQ(loaded.editor().read<AIAgentComponent>(loaded.findEntity(b.id())), cfg);
}

TEST(AIScene, DemoSceneSquadsActuallyFight) {
    // MyGame's AIDemo: 4 allies vs 4 enemies on patrol routes, walls in between. They must find each
    // other and trade fire, not hide forever.
    Scene scene;
    SceneSerializer::load(scene, std::filesystem::path{GAMENGINE_SOURCE_DIR} / "MyGame/Assets/Scenes/AIDemo.scene");
    std::vector<Actor> units;
    for (int i = 1; i <= 4; ++i) {
        units.push_back(scene.findActor("Ally " + std::to_string(i)));
        units.push_back(scene.findActor("Enemy " + std::to_string(i)));
    }
    for (const Actor& u : units)
        ASSERT_TRUE(u.valid());
    AI::bakeNow(scene);
    if (std::getenv("AI_DEMO_NOZONES") != nullptr)
        AI::settings(scene).hitZones = false;
    std::unordered_map<ObjectId, int> shots;
    int deaths = 0;
    int hits = 0;
    const auto shotSub = EventBus::global().subscribe<AI::AIShotEvent>([&](const AI::AIShotEvent& e) {
        ++shots[e.shooter.id()];
        hits += e.hit.valid() && AI::inspect(scene, e.hit).has_value() ? 1 : 0;
    });
    const auto deathSub = EventBus::global().subscribe<AI::AIDeathEvent>([&](const AI::AIDeathEvent&) { ++deaths; });
    std::map<std::string, int> actionFrames;
    const bool verbose = std::getenv("AI_DEMO_LOG") != nullptr;
    for (int frame = 0; frame < 60 * 60; ++frame) {
        AI::update(scene, 1.0F / 60.0F);
        scene.physics().system().update(scene, 1.0F / 60.0F);
        for (const Actor& u : units)
            if (const auto v = AI::inspect(scene, u); v && v->mode != AI::AgentMode::Dead)
                ++actionFrames[v->action];
        if (verbose && frame % 120 == 0) {
            std::printf("t=%2ds\n", frame / 60);
            for (const Actor& u : units) {
                const auto v = AI::inspect(scene, u);
                std::printf("  %-8s mode=%d %-16s alert=%d hp=%5.1f supp=%.2f mor=%.2f ammo=%2d vis=%d shots=%d\n",
                            u.name().c_str(), static_cast<int>(v->mode), v->action.c_str(), static_cast<int>(v->alert), v->health,
                            v->suppression, v->morale, v->ammo, v->targetVisible ? 1 : 0, shots[u.id()]);
            }
        }
    }
    int total = 0;
    for (const auto& [id, n] : shots)
        total += n;
    float damage = 0.0F;
    int downed = 0;
    for (const Actor& u : units)
        if (const auto v = AI::inspect(scene, u)) {
            damage += v->mode == AI::AgentMode::Dead || v->mode == AI::AgentMode::Downed ? 100.0F : 100.0F - v->health;
            downed += v->mode == AI::AgentMode::Downed ? 1 : 0;
        }
    std::printf("[ai demo] %d shots, %d agent hits, %d deaths, %d downed, %.0f damage in 60 s\n", total, hits, deaths, downed, damage);
    for (const auto& [action, frames] : actionFrames)
        std::printf("  [ai demo] %-18s %5.1f s\n", action.c_str(), static_cast<float>(frames) / 60.0F);
    EXPECT_GT(total, 500) << "the squads trade fire";
    EXPECT_GT(damage, 150.0F) << "and actually hurt each other";
}

TEST(AIScene, ShotsLeaveTracersBulletHolesAndBlood) {
    Arena arena;
    arena.wall("Backstop", {0.0F, 2.0F, -24.0F}, {10.0F, 2.0F, 0.4F});
    arena.player({0.0F, 0.0F, -18.0F});
    AIAgentComponent shooter;
    shooter.accuracy = 0.3F; // misses hit the wall behind the player
    arena.soldier("Shooter", {0.0F, 0.0F, 0.0F}, shooter);
    const Actor victim = arena.soldier("Victim", {6.0F, 0.0F, 0.0F});
    AI::bakeNow(arena.scene);
    int peakTracers = 0;
    for (int i = 0; i < 60 * 8; ++i) {
        arena.step(1);
        Effects::update(arena.scene, 1.0F / 60.0F);
        peakTracers = std::max(peakTracers, Effects::stats(arena.scene).tracersInFlight);
    }
    EXPECT_GT(peakTracers, 0) << "AI rounds draw tracers";
    EXPECT_GT(Effects::stats(arena.scene).bulletHoles, 0) << "misses leave holes in the wall";
    // A body hit: blood from the AI's trace on the ground under it.
    const int bloodBefore = Effects::stats(arena.scene).bloodDecals;
    AI::damage(arena.scene, victim, 20.0F, {}, {6.0F, 1.2F, 0.0F});
    arena.step(1);
    Effects::update(arena.scene, 1.0F / 60.0F);
    EXPECT_GT(Effects::stats(arena.scene).bloodDecals, bloodBefore);
    // Cleaning the blood up removes the decal.
    std::vector<const AI::Trace*> near;
    AI::traces(arena.scene)->query({6.0F, 0.0F, 0.0F}, 3.0F, near);
    std::vector<std::uint32_t> ids;
    for (const AI::Trace* t : near)
        if (t->type == AI::TraceType::Blood)
            ids.push_back(t->id);
    ASSERT_FALSE(ids.empty());
    const int withBlood = Effects::stats(arena.scene).bloodDecals;
    for (const std::uint32_t id : ids)
        AI::removeTrace(arena.scene, id);
    for (int i = 0; i < 60; ++i)
        Effects::update(arena.scene, 1.0F / 60.0F);
    EXPECT_LT(Effects::stats(arena.scene).bloodDecals, withBlood);
}

TEST(AIScene, OverlayShowsHealthAndStateOverAgents) {
    Arena arena;
    const Actor soldier = arena.soldier("Grunt", {0.0F, 0.0F, -10.0F});
    AI::bakeNow(arena.scene);
    arena.step(5);
    AI::damage(arena.scene, soldier, 30.0F, {}, {0.0F, 0.5F, -10.0F}); // legs: 21 damage
    arena.step(1);
    // A camera at the origin looking down -Z (Vulkan clip space, y down).
    glm::mat4 projection = glm::perspectiveRH_ZO(glm::radians(60.0F), 16.0F / 9.0F, 0.1F, 500.0F);
    projection[1][1] *= -1.0F;
    const glm::mat4 view = glm::lookAt(glm::vec3(0.0F, 1.7F, 0.0F), glm::vec3(0.0F, 1.7F, -1.0F), glm::vec3(0.0F, 1.0F, 0.0F));
    const auto labels = AI::overlayLabels(arena.scene, projection * view, {0.0F, 1.7F, 0.0F}, 1920.0F, 1080.0F);
    std::string all;
    for (const AI::OverlayLabel& label : labels) {
        all += label.text + "\n";
        EXPECT_GT(label.x, 400.0F);
        EXPECT_LT(label.x, 1500.0F);
    }
    EXPECT_NE(all.find("Grunt  HP 79/100"), std::string::npos) << all;
    EXPECT_NE(all.find("LEG"), std::string::npos) << all;
    EXPECT_NE(all.find("BLEED"), std::string::npos) << all;
    EXPECT_FALSE(AI::overlayLegend().empty());
}

TEST(AIScene, SceneFileFromEnvironmentFightsThePlayer) {
    // Smoke check for a game scene: AI_SCENE_CHECK=<path.scene> (skipped otherwise).
    const char* path = std::getenv("AI_SCENE_CHECK");
    if (path == nullptr)
        GTEST_SKIP();
    Scene scene;
    SceneSerializer::load(scene, std::filesystem::path{path});
    const Actor player = scene.findActor("Player");
    ASSERT_TRUE(player.valid());
    AI::bakeNow(scene);
    int damageToPlayer = 0;
    const auto sub = EventBus::global().subscribe<AI::AIDamageEvent>([&](const AI::AIDamageEvent& e) {
        damageToPlayer += e.victim.id() == player.id() ? 1 : 0;
    });
    for (int frame = 0; frame < 60 * 40 && damageToPlayer == 0; ++frame) {
        AI::update(scene, 1.0F / 60.0F);
        scene.physics().system().update(scene, 1.0F / 60.0F);
    }
    std::printf("[ai scene] player hit %d times\n", damageToPlayer);
    EXPECT_GT(damageToPlayer, 0) << "enemies find and shoot the player";
}
