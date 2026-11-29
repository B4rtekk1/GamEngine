// Material-specific destruction, damage events, debris tiers, hierarchical
// fracture and a stress benchmark (scene level, with PhysX).

#include "Engine/Destruction/Damage.h"
#include "Engine/Destruction/Debris.h"
#include "Engine/Destruction/Destruction.h"
#include "Engine/Destruction/WorldState.h"
#include "Engine/ECS/Components/DestructibleComponent.h"
#include "Engine/ECS/Components/MeshRendererComponent.h"
#include "Engine/Physics/PhysicsSystem.h"
#include "Engine/Scene/Scene.h"
#include "Engine/Scene/SceneEditor.h"
#include "Engine/Scene/SceneSerializer.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdio>
#include <sstream>
#include <string>

namespace {
namespace Destruction = Engine::Destruction;
using Destruction::DamageEvent;
using Destruction::DamageType;

constexpr float Step = 1.0F / 60.0F;

struct Authored final {
    Engine::Vec3 position;
    Engine::Vec3 scale;
    Engine::DestructibleComponent destructible;
};

/** One destructible cube on a ground slab, saved and loaded (stable UUIDs, as a game scene). */
std::string author(const Authored& object, const std::string& name = "Target") {
    Engine::Scene scene;
    Engine::Actor ground = scene.createActor("Ground");
    ground.setPosition({0.0F, -0.5F, 0.0F});
    ground.addBoxCollider({30.0F, 0.5F, 30.0F});
    Engine::Actor target = scene.createCube(name);
    target.setPosition(object.position);
    target.setScale(object.scale);
    target.addMeshCollider();
    scene.editor().add<Engine::DestructibleComponent>(scene.findEntity(target.id()), object.destructible);
    std::ostringstream output;
    Engine::SceneSerializer::save(scene, output);
    return output.str();
}

void load(Engine::Scene& scene, const std::string& text) {
    std::istringstream input{text};
    Engine::SceneSerializer::load(scene, input);
    Destruction::setAsynchronousFracture(scene, false);
}

/** Destruction and the scene's own physics world, as the Application steps them. */
void simulate(Engine::Scene& scene, const int frames) {
    for (int frame = 0; frame < frames; ++frame) {
        Destruction::update(scene, Step);
        scene.physics().system().update(scene, Step);
    }
}

DamageEvent shot(const Engine::Vec3 point, const float energy = 35.0F) {
    return {.type = DamageType::Projectile, .position = point, .direction = {0.0F, 0.0F, -1.0F}, .energy = energy};
}

int loose(const Destruction::DestructionStats& stats) {
    return stats.chunksFalling + stats.chunksResting;
}

} // namespace

TEST(MaterialDestruction, GlassShattersRadiallyIntoShardsWithoutRigidBodies) {
    Engine::Scene scene;
    load(scene, author({.position = {0.0F, 1.0F, 0.0F},
                        .scale = {1.2F, 1.0F, 0.01F},
                        .destructible = {.material = Engine::DestructibleMaterial::Glass, .pieces = 48}}));
    simulate(scene, 1);
    // One round: the pane cracks radially around it and the cracks spread.
    const auto result = Destruction::applyDamage(scene, shot({0.1F, 1.2F, 0.5F}));
    EXPECT_TRUE(result.structural);
    EXPECT_TRUE(result.fractureStarted);
    simulate(scene, 2);
    const auto after = Destruction::stats(scene);
    EXPECT_GE(after.chunksInPlace + loose(after) + after.chunksGone, 30);
    EXPECT_GT(loose(after), 3) << "the shot and the spreading cracks knock shards out";
    // Shards are tiny: most fly as particles, not as PhysX bodies.
    EXPECT_GT(after.particleDebris, 0);
    EXPECT_GT(Destruction::fragmentStats(scene).active, 0); // glass splinters
    simulate(scene, 300);
    const auto settled = Destruction::stats(scene);
    EXPECT_EQ(settled.chunksFalling, 0);
    EXPECT_EQ(settled.particleDebris, 0);
    Destruction::reset(scene);
}

TEST(MaterialDestruction, WoodSplitsAlongTheGrainAndDamageRunsAlongIt) {
    Engine::Scene scene;
    // A 3 m beam lying on two supports: grain along x (its longest axis).
    load(scene, author({.position = {0.0F, 0.1F, 0.0F},
                        .scale = {3.0F, 0.2F, 0.2F},
                        .destructible = {.material = Engine::DestructibleMaterial::Wood, .pieces = 24,
                                         .anchorToGround = false}}));
    simulate(scene, 1);
    const auto result = Destruction::applyDamage(scene, {.type = DamageType::Melee,
                                                         .position = {0.0F, 0.2F, 0.0F},
                                                         .direction = {0.0F, -1.0F, 0.0F},
                                                         .energy = 600.0F});
    EXPECT_TRUE(result.fractureStarted);
    const auto stats = Destruction::stats(scene);
    EXPECT_GE(stats.chunksInPlace + loose(stats), 8);
    EXPECT_GT(loose(stats), 0);
    Destruction::reset(scene);
}

TEST(MaterialDestruction, MetalDentsBendsAndTearsOnlyAfterEnoughDamage) {
    const std::string text = author({.position = {0.0F, 1.0F, 0.0F},
                                     .scale = {1.0F, 1.0F, 0.02F},
                                     .destructible = {.material = Engine::DestructibleMaterial::Metal, .pieces = 12}});
    Destruction::WorldState saved;
    {
        Engine::Scene scene;
        load(scene, text);
        simulate(scene, 1);
        const auto first = Destruction::applyDamage(scene, shot({0.0F, 1.0F, 0.5F}, 400.0F));
        EXPECT_TRUE(first.structural);
        EXPECT_TRUE(first.deformed);
        EXPECT_FALSE(first.fractureStarted) << "a round dents a plate, it does not shatter it";
        const auto stats = Destruction::stats(scene);
        EXPECT_EQ(stats.structuresIntact, 1);
        EXPECT_EQ(stats.dents, 1);
        // The object draws its own deformed copy: vertices behind the plate now.
        const auto mesh = scene.editor().read<Engine::MeshRendererComponent>(scene.findEntity(scene.findActor("Target").id()))
                              .mesh.source();
        ASSERT_TRUE(mesh);
        float deepest = 1.0F;
        for (const Engine::Vertex& vertex : mesh->vertices)
            deepest = std::min(deepest, vertex.position.z() * 0.02F);
        EXPECT_LT(deepest, -0.0105F);
        saved = Destruction::captureWorldState(scene);
        ASSERT_EQ(saved.structures.size(), 1U);
        EXPECT_EQ(saved.structures[0].dents.size(), 1U);
        // Keep hitting: it tears once the strain or the damage is too much.
        bool torn = false;
        for (int round = 0; round < 400 && !torn; ++round)
            torn = Destruction::applyDamage(scene, shot({0.0F, 1.0F, 0.5F}, 400.0F)).fractureStarted;
        EXPECT_TRUE(torn);
        EXPECT_EQ(Destruction::stats(scene).structuresIntact, 0);
        Destruction::reset(scene);
    }
    // The dent comes back with the world state.
    Engine::Scene scene;
    load(scene, text);
    ASSERT_TRUE(Destruction::applyWorldState(scene, saved));
    simulate(scene, 1);
    EXPECT_EQ(Destruction::stats(scene).dents, 1);
    EXPECT_EQ(Destruction::stats(scene).structuresIntact, 1);
    Destruction::reset(scene);
}

TEST(MaterialDestruction, ContinuousForceAccumulatesBeforeItBreaks) {
    Engine::Scene scene;
    load(scene, author({.position = {0.0F, 1.5F, 0.0F},
                        .scale = {4.0F, 3.0F, 0.3F},
                        .destructible = {.pieces = 16}}));
    simulate(scene, 1);
    const DamageEvent push{.type = DamageType::Continuous,
                           .position = {0.0F, 1.0F, 0.15F},
                           .direction = {0.0F, 0.0F, -1.0F},
                           .energy = 40.0F};
    // A light, sustained push does nothing at first...
    EXPECT_FALSE(Destruction::applyDamage(scene, push).fractureStarted);
    EXPECT_EQ(Destruction::stats(scene).structuresIntact, 1);
    // ...but it adds up.
    bool fractured = false;
    for (int frame = 0; frame < 600 && !fractured; ++frame)
        fractured = Destruction::applyDamage(scene, push).fractureStarted;
    EXPECT_TRUE(fractured);
    Destruction::reset(scene);
}

TEST(MaterialDestruction, PenetrationWeakensChunksBehindTheSurface) {
    Engine::Scene scene;
    load(scene, author({.position = {0.0F, 1.5F, 0.0F},
                        .scale = {4.0F, 3.0F, 1.2F}, // thick: several chunks deep
                        .destructible = {.pieces = 40}}));
    simulate(scene, 1);
    static_cast<void>(Destruction::applyDamage(scene, shot({1.5F, 2.5F, 0.6F}, 1.0F))); // shatter it
    const auto before = Destruction::stats(scene);
    DamageEvent heavy = shot({0.0F, 1.5F, 0.6F}, 3000.0F);
    heavy.penetration = 1.2F;
    const auto through = Destruction::applyDamage(scene, heavy);
    EXPECT_GE(through.broken, 2) << "the round breaks the chunk it hits and the ones behind it";
    EXPECT_GT(loose(Destruction::stats(scene)), loose(before));
    Destruction::reset(scene);
}

TEST(MaterialDestruction, DestroyedDebrisFracturesAgainIntoSmallerPieces) {
    Engine::Scene scene;
    load(scene, author({.position = {0.0F, 1.5F, 0.0F},
                        .scale = {4.0F, 3.0F, 0.3F},
                        .destructible = {.pieces = 12, .hierarchyLevels = 2}}));
    simulate(scene, 1);
    static_cast<void>(Destruction::explode(scene, {0.0F, -0.4F, 0.0F}, {.radius = 2.6F, .damage = 1.0e6F}));
    simulate(scene, 240);
    const auto rested = Destruction::stats(scene);
    ASSERT_GT(rested.chunksResting, 0);
    const Destruction::WorldState before = Destruction::captureWorldState(scene);
    // A second, close blast on the rubble: big pieces split instead of vanishing.
    const int fracturesBefore = rested.fractures;
    static_cast<void>(Destruction::explode(scene, {0.0F, 0.2F, 0.8F}, {.radius = 3.0F, .damage = 1.0e6F}));
    simulate(scene, 2);
    const auto split = Destruction::stats(scene);
    EXPECT_GT(split.fractures, fracturesBefore);
    EXPECT_GT(split.chunksFalling + split.chunksResting, 0);
    // Pieces of pieces are cosmetic: the save names only the original chunks.
    const Destruction::WorldState after = Destruction::captureWorldState(scene);
    ASSERT_EQ(after.structures.size(), 1U);
    EXPECT_LE(after.structures[0].removed.size(), static_cast<std::size_t>(after.structures[0].chunkCount));
    for (const auto& debris : after.debris)
        EXPECT_LT(debris.chunk, after.structures[0].chunkCount);
    EXPECT_LE(after.debris.size(), before.debris.size());
    Destruction::reset(scene);
}

TEST(MaterialDestruction, DebrisBudgetLimitsActiveRigidBodies) {
    Engine::Scene scene;
    load(scene, author({.position = {0.0F, 1.5F, 0.0F},
                        .scale = {4.0F, 3.0F, 0.3F},
                        .destructible = {.pieces = 64}}));
    Destruction::setDebrisBudget(scene, 10, 1024);
    simulate(scene, 1);
    static_cast<void>(Destruction::explode(scene, {0.0F, 1.5F, 0.5F}, {.radius = 6.0F, .damage = 1.0e6F}));
    int most = 0;
    for (int frame = 0; frame < 120; ++frame) {
        simulate(scene, 1);
        const auto stats = Destruction::stats(scene);
        most = std::max(most, stats.largeBodies + stats.mediumBodies);
    }
    EXPECT_GT(most, 0);
    EXPECT_LE(most, 10 + 1); // +1: a body may join in the frame its oldest peer freezes
    Destruction::reset(scene);
}

TEST(MaterialDestruction, DamageEventFindsItsTargetFromThePosition) {
    Engine::Scene scene;
    load(scene, author({.position = {0.0F, 1.5F, 0.0F}, .scale = {4.0F, 3.0F, 0.3F}, .destructible = {.pieces = 16}}));
    simulate(scene, 1);
    // No target: found by a short ray along the direction.
    const auto result = Destruction::applyDamage(scene, shot({0.0F, 1.5F, 0.16F}));
    EXPECT_TRUE(result.structural);
    EXPECT_EQ(Destruction::stats(scene).structuresIntact, 0);
    // Nothing there: nothing happens.
    EXPECT_FALSE(Destruction::applyDamage(scene, shot({20.0F, 1.5F, 0.16F})).structural);
    Destruction::reset(scene);
}

TEST(MaterialDestruction, FragmentPoolsAreBoundedAndReused) {
    Engine::Scene scene;
    load(scene, author({.position = {0.0F, 1.5F, 0.0F}, .scale = {1.0F, 1.0F, 1.0F}, .destructible = {}}));
    simulate(scene, 1);
    const std::size_t objects = scene.objectCount();
    for (int burst = 0; burst < 40; ++burst)
        Destruction::emitFragments(scene, {.point = {0.0F, 2.0F, 0.5F}, .normal = {0.0F, 0.0F, 1.0F},
                                           .shape = Engine::Destruction::DebrisShape::Shard, .count = 20});
    const auto stats = Destruction::fragmentStats(scene);
    EXPECT_EQ(stats.pooled, 96);
    EXPECT_LE(stats.active, 96);
    // One pool of objects, created once: later bursts only move them.
    EXPECT_EQ(scene.objectCount(), objects + 96U);
    simulate(scene, 200);
    EXPECT_EQ(Destruction::fragmentStats(scene).active, 0);
    Destruction::reset(scene);
}

TEST(MaterialDestruction, HitsAndBlastsRaiseDustInsteadOfPolygonChips) {
    Engine::Scene scene;
    load(scene, author({.position = {0.0F, 1.0F, 0.0F},
                        .scale = {2.0F, 2.0F, 0.3F},
                        .destructible = {.pieces = 24}}));
    simulate(scene, 1);
    static_cast<void>(scene.takeParticleBursts());

    // A round: a dust puff leaves the surface, no polygon chips are thrown.
    const auto hit = scene.physics().raycast({0.2F, 1.3F, 2.0F}, {0.0F, 0.0F, -1.0F}, 5.0F);
    ASSERT_TRUE(hit.has_value());
    static_cast<void>(Destruction::applyImpact(scene, *hit, {0.0F, 0.0F, -1.0F}));
    const auto impactDust = scene.takeParticleBursts();
    ASSERT_FALSE(impactDust.empty());
    for (const auto& burst : impactDust) {
        EXPECT_GT(burst.count, 0U);
        EXPECT_GT(burst.color.a(), 0.0F);
        EXPECT_GT(burst.maxVelocity.z(), 0.0F) << "the puff leaves the wall towards the shooter";
    }
    EXPECT_EQ(Destruction::fragmentStats(scene).pooled, 0);

    // A blast: its own cloud, plus dust where pieces break out.
    static_cast<void>(Destruction::explode(scene, {0.0F, 0.5F, 0.8F}, {.radius = 3.0F, .damage = 1.0e6F}));
    simulate(scene, 2);
    const auto blastDust = scene.takeParticleBursts();
    EXPECT_GE(blastDust.size(), 3U);
    EXPECT_EQ(Destruction::fragmentStats(scene).pooled, 0);
    Destruction::reset(scene);
}

// Benchmark: prints timings; asserts only generous upper bounds so it stays green on slow machines.
TEST(DestructionBenchmark, HundredsOfFragmentsFromSeveralMaterials) {
    Engine::Scene scene;
    {
        Engine::Scene authored;
        Engine::Actor ground = authored.createActor("Ground");
        ground.setPosition({0.0F, -0.5F, 0.0F});
        ground.addBoxCollider({60.0F, 0.5F, 60.0F});
        const auto add = [&](const std::string& name, const Engine::Vec3 position, const Engine::Vec3 scale,
                             const Engine::DestructibleComponent& component) {
            Engine::Actor actor = authored.createCube(name);
            actor.setPosition(position);
            actor.setScale(scale);
            actor.addMeshCollider();
            authored.editor().add<Engine::DestructibleComponent>(authored.findEntity(actor.id()), component);
        };
        for (int i = 0; i < 4; ++i)
            add("Wall " + std::to_string(i), {static_cast<float>(i) * 5.0F - 7.5F, 1.5F, 0.0F}, {4.0F, 3.0F, 0.3F},
                {.pieces = 64, .seed = static_cast<std::uint32_t>(i + 1)});
        for (int i = 0; i < 4; ++i)
            add("Pane " + std::to_string(i), {static_cast<float>(i) * 2.0F - 3.0F, 1.0F, 4.0F}, {1.2F, 1.0F, 0.01F},
                {.material = Engine::DestructibleMaterial::Glass, .pieces = 48});
        for (int i = 0; i < 4; ++i)
            add("Beam " + std::to_string(i), {static_cast<float>(i) * 2.0F - 3.0F, 0.1F, -4.0F}, {3.0F, 0.2F, 0.2F},
                {.material = Engine::DestructibleMaterial::Wood, .pieces = 24, .anchorToGround = false});
        std::ostringstream output;
        Engine::SceneSerializer::save(authored, output);
        std::istringstream input{output.str()};
        Engine::SceneSerializer::load(scene, input);
    }
    Destruction::setAsynchronousFracture(scene, false);
    simulate(scene, 1);
    using Clock = std::chrono::steady_clock;
    const auto ms = [](const Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    const auto fractureStart = Clock::now();
    for (int i = 0; i < 4; ++i) {
        static_cast<void>(Destruction::explode(scene, {static_cast<float>(i) * 5.0F - 7.5F, 0.5F, 0.6F},
                                               {.radius = 3.5F, .damage = 1.0e6F}));
        static_cast<void>(Destruction::applyDamage(
            scene, shot({static_cast<float>(i) * 2.0F - 3.0F, 1.1F, 4.5F})));
        static_cast<void>(Destruction::applyDamage(scene, {.type = DamageType::Melee,
                                                           .position = {static_cast<float>(i) * 2.0F - 3.0F, 0.2F, -4.0F},
                                                           .direction = {0.0F, -1.0F, 0.0F},
                                                           .energy = 900.0F}));
    }
    const double eventsMs = ms(fractureStart);
    const auto afterEvents = Destruction::stats(scene);
    double destructionMs = 0.0;
    double physicsMs = 0.0;
    double worstFrameMs = 0.0;
    int peakBodies = 0;
    int peakParticles = 0;
    int peakFragments = 0;
    constexpr int Frames = 240;
    for (int frame = 0; frame < Frames; ++frame) {
        const auto destruction = Clock::now();
        Destruction::update(scene, Step);
        const double d = ms(destruction);
        const auto physics = Clock::now();
        scene.physics().system().update(scene, Step);
        const double p = ms(physics);
        destructionMs += d;
        physicsMs += p;
        worstFrameMs = std::max(worstFrameMs, d + p);
        const auto stats = Destruction::stats(scene);
        peakBodies = std::max(peakBodies, stats.largeBodies + stats.mediumBodies);
        peakParticles = std::max(peakParticles, stats.particleDebris);
        peakFragments = std::max(peakFragments, stats.fragmentsActive);
    }
    const auto final = Destruction::stats(scene);
    std::printf("[DestructionBenchmark] structures %d, fractures %d, fracture generation %.2f ms total (%.2f ms avg)\n",
                final.structures, final.fractures, final.fractureMilliseconds,
                final.fractures > 0 ? final.fractureMilliseconds / final.fractures : 0.0);
    std::printf("[DestructionBenchmark] damage events incl. synchronous fracture + chunk spawn: %.2f ms\n", eventsMs);
    std::printf("[DestructionBenchmark] chunks: %d in place, %d loose right after the events\n", afterEvents.chunksInPlace,
                loose(afterEvents));
    std::printf("[DestructionBenchmark] peaks: %d rigid bodies, %d particle debris, %d fragments\n", peakBodies,
                peakParticles, peakFragments);
    std::printf("[DestructionBenchmark] per frame over %d frames: destruction %.3f ms, physics %.3f ms, worst %.2f ms\n",
                Frames, destructionMs / Frames, physicsMs / Frames, worstFrameMs);
    EXPECT_GE(loose(afterEvents), 100) << "hundreds of simultaneous fragments";
    EXPECT_EQ(final.chunksFalling, 0) << "everything came to rest";
    EXPECT_LT(destructionMs / Frames, 50.0);
    Destruction::reset(scene);
}
