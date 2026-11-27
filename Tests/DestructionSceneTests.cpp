#include "Engine/Destruction/Destruction.h"
#include "Engine/Destruction/WorldState.h"
#include "Engine/ECS/Components/DestructibleComponent.h"
#include "Engine/ECS/Components/MeshRendererComponent.h"
#include "Engine/Physics/PhysicsSystem.h"
#include "Engine/Scene/Scene.h"
#include "Engine/Scene/SceneEditor.h"
#include "Engine/Scene/SceneSerializer.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <optional>
#include <sstream>

namespace {
namespace Destruction = Engine::Destruction;

constexpr float Step = 1.0F / 60.0F;

/** A 4 x 3 x 0.3 m concrete wall standing on a ground slab, authored (not yet simulated). */
void buildWall(Engine::Scene& scene, const std::uint32_t pieces, const std::uint8_t hierarchyLevels = 1) {
    Engine::Actor ground = scene.createActor("Ground");
    ground.setPosition({0.0F, -0.5F, 0.0F});
    ground.addBoxCollider({30.0F, 0.5F, 30.0F});
    Engine::Actor wall = scene.createCube("Wall");
    wall.setPosition({0.0F, 1.5F, 0.0F});
    wall.setScale({4.0F, 3.0F, 0.3F});
    wall.addMeshCollider();
    scene.editor().add<Engine::DestructibleComponent>(
        scene.findEntity(wall.id()),
        Engine::DestructibleComponent{.pieces = pieces, .seed = 11, .hierarchyLevels = hierarchyLevels});
}

void simulate(Engine::Scene& scene, Engine::PhysicsSystem& physics, const int frames) {
    for (int frame = 0; frame < frames; ++frame) {
        Destruction::update(scene, Step);
        physics.update(scene, Step);
    }
}

/** Steps until nothing falls any more (bounded by the 20 s settle limit). */
void simulateUntilAtRest(Engine::Scene& scene, Engine::PhysicsSystem& physics) {
    for (int frame = 0; frame < 60 * 25; ++frame) {
        simulate(scene, physics, 1);
        const auto stats = Destruction::stats(scene);
        if (frame > 30 && stats.chunksFalling == 0)
            return;
    }
}

std::string authored(const std::uint32_t pieces, const std::uint8_t hierarchyLevels = 1) {
    Engine::Scene scene;
    buildWall(scene, pieces, hierarchyLevels);
    std::ostringstream output;
    Engine::SceneSerializer::save(scene, output);
    return output.str();
}

void load(Engine::Scene& scene, const std::string& text, const bool asynchronous = false) {
    std::istringstream input{text};
    Engine::SceneSerializer::load(scene, input);
    Destruction::setAsynchronousFracture(scene, asynchronous);
}

/** Shoots the wall once at (x, y): the first hit decides how it shatters. */
std::optional<Engine::RaycastHit> shoot(Engine::Scene& scene, const float x, const float y, const float damage = 35.0F) {
    auto hit = scene.physics().raycast({x, y, 5.0F}, {0.0F, 0.0F, -1.0F}, 20.0F);
    if (hit)
        static_cast<void>(Destruction::damageChunk(scene, hit->actor.id(), damage, hit->point, {0.0F, 0.0F, -5.0F}));
    return hit;
}

} // namespace

TEST(StructuralDestruction, StaysWholeUntilHitThenShattersIntoChunksThatStand) {
    Engine::Scene scene;
    load(scene, authored(16));
    Engine::PhysicsSystem physics;
    simulate(scene, physics, 30);
    EXPECT_EQ(Destruction::stats(scene).structuresIntact, 1);
    EXPECT_EQ(Destruction::stats(scene).chunksInPlace, 0);
    EXPECT_TRUE(scene.findActor("Wall").hasCollider());
    ASSERT_TRUE(shoot(scene, 0.5F, 2.2F));
    const auto first = Destruction::stats(scene);
    EXPECT_EQ(first.structures, 1);
    EXPECT_EQ(first.structuresIntact, 0);
    EXPECT_GE(first.chunksInPlace, 12);
    simulate(scene, physics, 120);
    const auto later = Destruction::stats(scene);
    EXPECT_EQ(later.chunksInPlace, first.chunksInPlace);
    EXPECT_EQ(later.chunksFalling, 0);
    // The intact wall object no longer draws: its chunks do.
    EXPECT_FALSE(scene.findActor("Wall").hasCollider());
    Destruction::reset(scene);
}

TEST(StructuralDestruction, DestructibleRoundTripsThroughTheSceneFile) {
    Engine::Scene scene;
    load(scene, authored(40));
    const Engine::Entity wall = scene.findEntity(scene.findActor("Wall").id());
    ASSERT_TRUE(scene.editor().has<Engine::DestructibleComponent>(wall));
    const auto value = scene.editor().read<Engine::DestructibleComponent>(wall);
    EXPECT_EQ(value.pieces, 40U);
    EXPECT_EQ(value.seed, 11U);
    EXPECT_EQ(value.material, Engine::DestructibleMaterial::Concrete);
}

TEST(StructuralDestruction, RoundsBreakAChunkOffAfterItsHealthIsGone) {
    Engine::Scene scene;
    load(scene, authored(16));
    Engine::PhysicsSystem physics;
    simulate(scene, physics, 1);
    // The first round shatters the wall around it (small shards there);
    // a big piece far from it takes many rounds.
    ASSERT_TRUE(shoot(scene, -1.6F, 0.4F, 0.0F));
    simulate(scene, physics, 1);
    const auto hit = scene.physics().raycast({1.6F, 2.6F, 5.0F}, {0.0F, 0.0F, -1.0F}, 20.0F);
    ASSERT_TRUE(hit);
    ASSERT_TRUE(Destruction::isStructureChunk(scene, hit->actor.id()));
    int rounds = 0;
    Destruction::ChunkDamageResult result;
    while (!result.broke && rounds < 10000) {
        result = Destruction::damageChunk(scene, hit->actor.id(), 35.0F, hit->point, {0.0F, 0.0F, -5.0F});
        ++rounds;
    }
    EXPECT_TRUE(result.structural);
    EXPECT_TRUE(result.broke);
    EXPECT_GT(rounds, 1);
    EXPECT_FALSE(Destruction::isStructureChunk(scene, hit->actor.id()));
    simulate(scene, physics, 5);
    EXPECT_GE(Destruction::stats(scene).chunksFalling, 1);
    Destruction::reset(scene);
}

TEST(StructuralDestruction, BlowingOutTheBaseBringsTheWholeWallDown) {
    Engine::Scene scene;
    load(scene, authored(16));
    Engine::PhysicsSystem physics;
    simulate(scene, physics, 1);
    const int standing = Destruction::stats(scene).chunksInPlace;
    EXPECT_EQ(standing, 0); // still whole: the blast shatters it
    // Only the bottom is in the blast; everything above loses its support.
    const int broken = Destruction::explode(scene, {0.0F, -0.4F, 0.0F}, {.radius = 2.6F, .damage = 1.0e6F});
    EXPECT_GT(broken, 0);
    simulate(scene, physics, 30);
    const auto stats = Destruction::stats(scene);
    EXPECT_EQ(stats.chunksInPlace, 0) << "of " << standing;
    Destruction::reset(scene);
}

TEST(StructuralDestruction, ManyPiecesCollapseCheaply) {
    constexpr std::uint32_t Pieces = 256;
    Engine::Scene scene;
    load(scene, authored(Pieces, 0));
    Engine::PhysicsSystem physics;
    simulate(scene, physics, 1);
    ASSERT_TRUE(shoot(scene, 0.5F, 2.2F, 0.0F));
    simulate(scene, physics, 1);
    const auto initialActors = physics.diagnostics().actorCreations;
    const auto initialStats = Destruction::stats(scene);
    const int chunkCount = initialStats.chunksInPlace + initialStats.chunksFalling + initialStats.chunksResting +
                           initialStats.chunksGone;
    ASSERT_GE(chunkCount, static_cast<int>(Pieces));

    ASSERT_GT(Destruction::explode(scene, {0.0F, 1.5F, 0.0F}, {.radius = 10.0F, .damage = 1.0e6F}), 0);
    const auto started = std::chrono::steady_clock::now();
    simulate(scene, physics, 300);
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    const auto statsAfterFiveSeconds = Destruction::stats(scene);
    simulateUntilAtRest(scene, physics);
    const auto createdActors = physics.diagnostics().actorCreations - initialActors;
    std::cout << "256-piece collapse: " << elapsed << " s, " << createdActors << " actor creations, "
              << statsAfterFiveSeconds.chunksFalling << " still falling after 5 s\n";

    EXPECT_LE(createdActors, static_cast<std::uint64_t>(chunkCount) * 2 + 8);
    EXPECT_EQ(Destruction::stats(scene).chunksFalling, 0);
    Destruction::reset(scene);
}

TEST(StructuralDestruction, RestingDebrisIsSavedAndComesBackWhereItLay) {
    const std::string scene = authored(16);
    Destruction::WorldState saved;
    Destruction::DestructionStats before;
    {
        Engine::Scene world;
        load(world, scene);
        Engine::PhysicsSystem physics;
        simulate(world, physics, 1);
        EXPECT_GT(Destruction::explode(world, {0.6F, 1.4F, 0.4F}, {.radius = 1.4F}), 0);
        simulate(world, physics, 1);
        simulateUntilAtRest(world, physics);
        before = Destruction::stats(world);
        EXPECT_EQ(before.chunksFalling, 0);
        EXPECT_GT(before.chunksResting + before.chunksGone, 0);
        // Through the file format, as a real save would go.
        const auto file = std::filesystem::temp_directory_path() / "GamEngineDestructionTest.world";
        ASSERT_TRUE(Destruction::saveWorldState(world, file));
        const auto bytes = Destruction::encodeWorldState(Destruction::captureWorldState(world));
        saved = *Destruction::decodeWorldState(bytes);
        ASSERT_FALSE(saved.debris.empty());
        ASSERT_EQ(saved.structures.size(), 1U);
        EXPECT_TRUE(saved.structures[0].hasImpact);
        Destruction::reset(world);

        Engine::Scene restored;
        load(restored, scene);
        ASSERT_TRUE(Destruction::loadWorldState(restored, file));
        std::filesystem::remove(file);
        Engine::PhysicsSystem restoredPhysics;
        simulate(restored, restoredPhysics, 1);
        const auto after = Destruction::stats(restored);
        EXPECT_EQ(after.chunksInPlace, before.chunksInPlace);
        EXPECT_EQ(after.chunksResting, before.chunksResting);
        EXPECT_EQ(after.chunksFalling, 0);
        // Same pieces in the same places, and they stay there.
        simulate(restored, restoredPhysics, 120);
        const Destruction::WorldState again = Destruction::captureWorldState(restored);
        ASSERT_EQ(again.debris.size(), saved.debris.size());
        for (const Destruction::DebrisRecord& original : saved.debris) {
            const auto match = std::ranges::find_if(again.debris, [&](const Destruction::DebrisRecord& debris) {
                return debris.chunk == original.chunk;
            });
            ASSERT_NE(match, again.debris.end());
            EXPECT_LT(glm::distance(match->position, original.position), 0.01F) << "chunk " << original.chunk;
            EXPECT_TRUE(match->resting);
        }
        // Loading is only possible before the destructibles are split.
        EXPECT_FALSE(Destruction::applyWorldState(restored, saved));
        Destruction::reset(restored);
    }
}

TEST(StructuralDestruction, AsynchronousFractureKeepsTheObjectWholeUntilThePiecesAreReady) {
    Engine::Scene scene;
    load(scene, authored(24), true);
    Engine::PhysicsSystem physics;
    simulate(scene, physics, 1);
    // A blast while the pieces are computed is not lost: it lands on them.
    ASSERT_TRUE(shoot(scene, -1.0F, 1.0F));
    EXPECT_EQ(Destruction::explode(scene, {-1.0F, 1.0F, 0.4F}, {.radius = 1.2F}), 0);
    EXPECT_EQ(Destruction::stats(scene).structuresIntact, 1);
    Destruction::finishPendingFractures(scene);
    const auto stats = Destruction::stats(scene);
    EXPECT_EQ(stats.structuresIntact, 0);
    EXPECT_GT(stats.chunksFalling, 0);
    EXPECT_FALSE(scene.findActor("Wall").hasCollider());
    Destruction::reset(scene);
}

TEST(StructuralDestruction, ManyDifferentFirstHitsShatterAndSimulateCleanly) {
    // Each first hit gives a different fracture; all of them must cook and
    // simulate (debug PhysX asserts on degenerate geometry).
    const std::string text = authored(32);
    int shattered = 0;
    for (int i = 0; i < 10; ++i) {
        Engine::Scene scene;
        load(scene, text);
        Engine::PhysicsSystem physics;
        simulate(scene, physics, 1);
        const float x = -1.8F + 0.37F * static_cast<float>(i);
        const float y = 0.2F + 0.29F * static_cast<float>(i % 9);
        ASSERT_TRUE(shoot(scene, x, y));
        Destruction::explode(scene, {x, y, 0.5F}, {.radius = 1.3F});
        simulate(scene, physics, 240);
        const auto stats = Destruction::stats(scene);
        shattered += stats.structuresIntact == 0 ? 1 : 0;
        EXPECT_GT(stats.chunksFalling + stats.chunksResting + stats.chunksGone, 0) << "hit " << i;
        Destruction::reset(scene);
    }
    EXPECT_EQ(shattered, 10);
}

TEST(StructuralDestruction, PiecesLoadPrecookedCollisionAndDrawAsOneObjectUntilTheyLeave) {
    Engine::Scene scene;
    load(scene, authored(24));
    Engine::PhysicsSystem physics;
    simulate(scene, physics, 1);
    const auto before = physics.diagnostics();
    ASSERT_TRUE(shoot(scene, 1.2F, 1.0F, 0.0F));
    simulate(scene, physics, 2);
    const auto after = physics.diagnostics();
    // Every piece's shapes were cooked by the fracture job: the main thread only loads them.
    EXPECT_GT(after.precookedConvexLoads, before.precookedConvexLoads);
    EXPECT_EQ(after.convexCookCount, before.convexCookCount);
    EXPECT_EQ(after.triangleCookCount, before.triangleCookCount);

    // One renderer for all the chunks in place; colliders per chunk.
    const Engine::Actor merged = scene.findActor("Wall (intact)");
    ASSERT_TRUE(merged.valid());
    const auto hit = scene.physics().raycast({1.2F, 1.0F, 5.0F}, {0.0F, 0.0F, -1.0F}, 20.0F);
    ASSERT_TRUE(hit);
    ASSERT_TRUE(Destruction::isStructureChunk(scene, hit->actor.id()));
    const Engine::Entity chunk = scene.findEntity(hit->actor.id());
    EXPECT_FALSE(scene.editor().has<Engine::MeshRendererComponent>(chunk));

    // Knocked out: drawn on its own, and gone from the merged mesh.
    Destruction::ChunkDamageResult result;
    for (int round = 0; round < 1000 && !result.broke; ++round)
        result = Destruction::damageChunk(scene, hit->actor.id(), 1000.0F, hit->point, {0.0F, 0.0F, -5.0F});
    ASSERT_TRUE(result.broke);
    EXPECT_TRUE(scene.editor().has<Engine::MeshRendererComponent>(chunk));
    const auto soup = scene.editor().read<Engine::MeshRendererComponent>(scene.findEntity(merged.id())).mesh.source();
    ASSERT_TRUE(soup);
    std::size_t collapsed = 0;
    for (std::size_t t = 0; t + 2 < soup->vertices.size(); t += 3) {
        const glm::vec3 a = soup->vertices[t].position.native();
        if (a == soup->vertices[t + 1].position.native() && a == soup->vertices[t + 2].position.native())
            ++collapsed;
    }
    EXPECT_GT(collapsed, 0U);
    simulate(scene, physics, 60);
    EXPECT_EQ(physics.diagnostics().convexCookCount, before.convexCookCount); // falling reuses the shapes
    Destruction::reset(scene);
}
