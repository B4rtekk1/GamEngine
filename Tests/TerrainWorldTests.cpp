#include "Engine/ECS/Components/TerrainStreamerComponent.h"
#include "Engine/Scene/Scene.h"
#include "Engine/Scene/SceneEditor.h"
#include "Engine/Scene/SceneSerializer.h"
#include "Engine/Terrain/GaeaImporter.h"
#include "Engine/Terrain/TerrainStreaming.h"
#include "Engine/Terrain/TerrainWorld.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <sstream>
#include <thread>

namespace {
namespace TW = Engine::TerrainWorld;

float testHeight(const float x, const float z) {
    return 40.0F + 0.05F * x + 6.0F * std::sin(x * 0.11F) * std::cos(z * 0.07F);
}

/** A 4 x 4 world of 64 m tiles (65 samples, 1 m apart), centred on the origin. */
TW::Manifest makeWorld(const std::filesystem::path& root) {
    std::filesystem::remove_all(root);
    TW::Manifest manifest;
    manifest.root = root;
    manifest.tilesX = 4;
    manifest.tilesZ = 4;
    manifest.tileSize = 64.0F;
    manifest.tileResolution = 65;
    manifest.minimumHeight = 0.0F;
    manifest.maximumHeight = 100.0F;
    TW::writeWorld(manifest, testHeight);
    return manifest;
}

std::filesystem::path temporaryRoot(const char* name) {
    return std::filesystem::temp_directory_path() / name;
}

void settle(Engine::Scene& scene, const int maxFrames = 600) {
    for (int frame = 0; frame < maxFrames; ++frame) {
        Engine::TerrainStreaming::update(scene, 1.0F / 60.0F);
        const auto stats = Engine::TerrainStreaming::stats(scene);
        if (frame > 4 && stats.pendingJobs == 0)
            return;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

} // namespace

TEST(TerrainWorld, ManifestRoundTripsAndRejectsGarbage) {
    const auto root = temporaryRoot("ge_terrain_manifest");
    const TW::Manifest written = makeWorld(root);
    const auto loaded = TW::loadManifest(root);
    ASSERT_TRUE(loaded.has_value());
    EXPECT_EQ(loaded->tilesX, written.tilesX);
    EXPECT_EQ(loaded->tileResolution, written.tileResolution);
    EXPECT_FLOAT_EQ(loaded->tileSize, 64.0F);
    EXPECT_FLOAT_EQ(loaded->worldWidth(), 256.0F);
    EXPECT_FALSE(TW::loadManifest(root / "missing").has_value());
    std::filesystem::remove_all(root);
}

TEST(TerrainWorld, NeighbouringTilesShareBorderSamplesAndApron) {
    const auto root = temporaryRoot("ge_terrain_borders");
    const TW::Manifest manifest = makeWorld(root);
    const auto left = TW::readTile(manifest, 1, 2);
    const auto right = TW::readTile(manifest, 2, 2);
    ASSERT_TRUE(left && right);
    constexpr float quantum = 100.0F / 65535.0F;
    const int last = static_cast<int>(manifest.tileResolution) - 1;
    for (int z = 0; z <= last; ++z) {
        // The shared border sample, and the neighbour's interior seen through the apron.
        EXPECT_NEAR(left->at(last, z), right->at(0, z), quantum);
        EXPECT_NEAR(left->at(last + 1, z), right->at(1, z), quantum);
        EXPECT_NEAR(right->at(-1, z), left->at(last - 1, z), quantum);
    }
    // And the stored height is the analytic one at that world position.
    const Engine::Vec3 centre = manifest.tileCentre(1, 2);
    EXPECT_NEAR(left->at(10, 20), testHeight(centre.x() - 32.0F + 10.0F, centre.z() - 32.0F + 20.0F), 2.0F * quantum);
    std::filesystem::remove_all(root);
}

namespace {
/** What the tests need to know about one tile mesh (measured where the Mesh lives and dies). */
struct MeshFacts {
    std::size_t vertices{};
    float firstY{};
    float lastY{};
    float lastX{};
    float minY{};
    float vertexY{}; // y of vertex `probe`
    bool indicesInRange{true};
};

MeshFacts measure(const TW::Manifest& manifest, const TW::TileData& tile, const TW::TileMeshOptions& options,
                  const std::size_t probe) {
    const Engine::Mesh mesh = TW::buildTileMesh(manifest, tile, 0, 0, options);
    MeshFacts facts;
    facts.vertices = mesh.vertices.size();
    facts.firstY = mesh.vertices.front().position.y();
    facts.lastY = mesh.vertices[facts.vertices > 4225 ? 4224 : (options.skirtDepth > 0.0F ? 80 : facts.vertices - 1)].position.y();
    facts.lastX = mesh.vertices[options.skirtDepth > 0.0F ? 80 : facts.vertices - 1].position.x();
    facts.minY = mesh.localBounds.min.y();
    facts.vertexY = probe < mesh.vertices.size() ? mesh.vertices[probe].position.y() : 0.0F;
    for (const auto index : mesh.indices)
        if (index >= mesh.vertices.size())
            facts.indicesInRange = false;
    return facts;
}
} // namespace

TEST(TerrainWorld, CoarseMeshKeepsTileBorderAndSkirtHangsBelow) {
    const auto root = temporaryRoot("ge_terrain_mesh");
    const TW::Manifest manifest = makeWorld(root);
    const auto tile = TW::readTile(manifest, 0, 0);
    ASSERT_TRUE(tile.has_value());
    const MeshFacts fine = measure(manifest, *tile, {.step = 1}, 0);
    const MeshFacts coarse = measure(manifest, *tile, {.step = 8}, 0);
    const MeshFacts skirted = measure(manifest, *tile, {.step = 8, .skirtDepth = 5.0F}, 81);
    EXPECT_EQ(fine.vertices, 65U * 65U);
    EXPECT_EQ(coarse.vertices, 9U * 9U);
    // The corner vertices agree at every detail level, so neighbours meet.
    EXPECT_FLOAT_EQ(fine.firstY, coarse.firstY);
    EXPECT_FLOAT_EQ(fine.lastY, coarse.lastY);
    EXPECT_FLOAT_EQ(coarse.lastX, 32.0F);
    EXPECT_EQ(skirted.vertices, coarse.vertices + 4U * 9U);
    EXPECT_FLOAT_EQ(skirted.vertexY, coarse.firstY - 5.0F);
    EXPECT_LT(skirted.minY, coarse.minY);
    EXPECT_TRUE(skirted.indicesInRange);
    std::filesystem::remove_all(root);
}

TEST(TerrainStreaming, LoadsNearTilesWithColliderAndDropsFarOnes) {
    const auto root = temporaryRoot("ge_terrain_streaming");
    makeWorld(root);
    Engine::Scene scene;
    Engine::TerrainStreamerComponent streamer;
    streamer.world = root;
    streamer.loadRadius = 70.0F;
    streamer.unloadMargin = 8.0F;
    streamer.colliderRadius = 20.0F;
    streamer.lodDistances = {30.0F, 60.0F, 90.0F, 120.0F, 150.0F};
    streamer.tilesPerFrame = 8;
    Engine::Actor holder = scene.createActor("Streamer");
    scene.editor().add<Engine::TerrainStreamerComponent>(scene.findEntity(holder.id()), streamer);

    // Standing in tile (1,1)'s corner at the world centre: all four centre tiles touch the focus.
    Engine::TerrainStreaming::setFocus(Engine::Vec3{0.0F, 50.0F, 0.0F});
    settle(scene);
    auto stats = Engine::TerrainStreaming::stats(scene);
    EXPECT_GE(stats.residentTiles, 4U);
    EXPECT_LT(stats.residentTiles, 16U) << "tiles beyond the load radius must not be loaded";
    EXPECT_EQ(stats.collidingTiles, 4U) << "the four tiles touching the focus are within the collider radius";
    EXPECT_EQ(stats.pendingJobs, 0U);

    // Streamed tiles are runtime-only.
    std::ostringstream saved;
    Engine::SceneSerializer::save(scene, saved);
    EXPECT_EQ(saved.str().find("Terrain Tile"), std::string::npos);
    EXPECT_NE(saved.str().find("TERRAIN_STREAMER"), std::string::npos);

    // Moving to the far corner drops the old tiles and loads new ones.
    const auto firstLoaded = stats.tilesLoaded;
    Engine::TerrainStreaming::setFocus(Engine::Vec3{-120.0F, 50.0F, -120.0F});
    settle(scene);
    stats = Engine::TerrainStreaming::stats(scene);
    EXPECT_GT(stats.tilesDestroyed, 0U);
    EXPECT_GT(stats.tilesLoaded, firstLoaded);
    EXPECT_GE(stats.collidingTiles, 1U);

    Engine::TerrainStreaming::setFocus(std::nullopt);
    std::filesystem::remove_all(root);
}

TEST(TerrainStreaming, StreamerComponentSurvivesSceneRoundTrip) {
    Engine::Scene scene;
    Engine::TerrainStreamerComponent streamer;
    streamer.world = "Worlds/Test";
    streamer.loadRadius = 1234.0F;
    streamer.colliderStep = 4;
    streamer.shadowMinLod = 3;
    streamer.lodDistances = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F};
    Engine::Actor holder = scene.createActor("Streamer");
    scene.editor().add<Engine::TerrainStreamerComponent>(scene.findEntity(holder.id()), streamer);
    std::ostringstream saved;
    Engine::SceneSerializer::save(scene, saved);

    Engine::Scene loaded;
    std::istringstream input{saved.str()};
    Engine::SceneSerializer::load(loaded, input);
    const Engine::Actor again = loaded.findActor("Streamer");
    ASSERT_TRUE(again.valid());
    const auto& value = loaded.editor().read<Engine::TerrainStreamerComponent>(loaded.findEntity(again.id()));
    EXPECT_EQ(value.world.generic_string(), "Worlds/Test");
    EXPECT_FLOAT_EQ(value.loadRadius, 1234.0F);
    EXPECT_EQ(value.colliderStep, 4U);
    EXPECT_EQ(value.shadowMinLod, 3U);
    EXPECT_FLOAT_EQ(value.lodDistances[4], 5.0F);
}

TEST(TerrainWorld, GaeaImportBuildsTilesMatchingTheHeightmap) {
    const auto root = temporaryRoot("ge_terrain_gaea");
    std::filesystem::remove_all(root);
    TW::GaeaHeightmap map;
    map.width = 129;
    map.height = 129;
    map.samples.resize(129U * 129U);
    for (std::uint32_t z = 0; z < 129; ++z)
        for (std::uint32_t x = 0; x < 129; ++x)
            map.samples[z * 129 + x] = static_cast<float>(x) / 128.0F; // ramp along +X

    TW::GaeaImportOptions options;
    options.worldSize = 128.0F;
    options.heightScale = 100.0F;
    options.tileResolution = 65;
    std::string error;
    const auto manifest = TW::importGaeaHeightmap(map, root, options, error);
    ASSERT_TRUE(manifest.has_value()) << error;
    EXPECT_EQ(manifest->tilesX, 2U);

    const auto tile = TW::readTile(*manifest, 1, 0); // east half: heights 50..100
    ASSERT_TRUE(tile.has_value());
    EXPECT_NEAR(tile->at(0, 10), 50.0F, 0.1F);
    EXPECT_NEAR(tile->at(64, 10), 100.0F, 0.1F);
}

TEST(TerrainWorld, GaeaImportReportsMissingFile) {
    std::string error;
    EXPECT_FALSE(TW::loadGaeaHeightmap("does/not/exist.exr", error).has_value());
    EXPECT_FALSE(error.empty());
}
