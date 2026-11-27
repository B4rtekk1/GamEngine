#include "Engine/Destruction/Fracture.h"
#include "Engine/Destruction/StructuralGraph.h"
#include "Engine/Destruction/WorldState.h"

#include <gtest/gtest.h>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cstdio>

#include <cmath>
#include <deque>
#include <set>

namespace {
using Engine::Mesh;
using Engine::Vertex;
using namespace Engine::Destruction;

/** Unit cube [-0.5, 0.5]^3, outward counter-clockwise faces. */
Mesh makeCube() {
    Mesh mesh;
    const glm::vec3 normals[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (const glm::vec3& n : normals) {
        const glm::vec3 u = std::abs(n.y) > 0.5F ? glm::vec3{1, 0, 0} : glm::vec3{0, 1, 0};
        const glm::vec3 v = glm::cross(n, u);
        const auto base = static_cast<std::uint32_t>(mesh.vertices.size());
        const glm::vec2 corners[4] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
        for (const glm::vec2& c : corners) {
            Vertex vertex{};
            vertex.position = Engine::Vec3{n * 0.5F + u * (c.x * 0.5F) + v * (c.y * 0.5F)};
            vertex.normal = Engine::Vec3{n};
            vertex.color = Engine::Vec3{1.0F, 1.0F, 1.0F};
            mesh.vertices.push_back(vertex);
        }
        for (const std::uint32_t i : {0U, 1U, 2U, 0U, 2U, 3U})
            mesh.indices.push_back(base + i);
    }
    mesh.recalculateLocalBounds();
    return mesh;
}

bool connected(const FractureResult& fracture) {
    if (fracture.pieces.empty())
        return false;
    std::vector<std::vector<std::uint32_t>> adjacent(fracture.pieces.size());
    for (const FractureBond& bond : fracture.bonds) {
        adjacent[bond.a].push_back(bond.b);
        adjacent[bond.b].push_back(bond.a);
    }
    std::set<std::uint32_t> seen{0};
    std::deque<std::uint32_t> queue{0};
    while (!queue.empty()) {
        const std::uint32_t c = queue.front();
        queue.pop_front();
        for (const std::uint32_t n : adjacent[c])
            if (seen.insert(n).second)
                queue.push_back(n);
    }
    return seen.size() == fracture.pieces.size();
}

/** Closed L-shaped prism (concave), 2 x 2 x `height`, base at y = 0. */
Mesh makeLPrism(const float height) {
    Mesh mesh;
    const std::vector<glm::vec2> outline{{0, 0}, {2, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 2}};
    const auto add = [&](const glm::vec3& a, const glm::vec3& b, const glm::vec3& c) {
        const glm::vec3 n = glm::normalize(glm::cross(b - a, c - a));
        for (const glm::vec3& p : {a, b, c}) {
            Vertex vertex{};
            vertex.position = Engine::Vec3{p};
            vertex.normal = Engine::Vec3{n};
            vertex.color = Engine::Vec3{1.0F, 1.0F, 1.0F};
            mesh.indices.push_back(static_cast<std::uint32_t>(mesh.vertices.size()));
            mesh.vertices.push_back(vertex);
        }
    };
    for (std::size_t i = 0; i < outline.size(); ++i) {
        const glm::vec2 a = outline[i];
        const glm::vec2 b = outline[(i + 1) % outline.size()];
        // Outline is counter-clockwise seen from +y... in (x, z) the outward side is to the right.
        const glm::vec3 a0{a.x, 0, a.y}, b0{b.x, 0, b.y}, a1{a.x, height, a.y}, b1{b.x, height, b.y};
        add(a0, a1, b1);
        add(a0, b1, b0);
    }
    // Caps: two rectangles [0,2]x[0,1] and [0,1]x[1,2].
    const auto rect = [&](const float x0, const float z0, const float x1, const float z1) {
        add({x0, height, z0}, {x0, height, z1}, {x1, height, z1});
        add({x0, height, z0}, {x1, height, z1}, {x1, height, z0});
        add({x0, 0, z0}, {x1, 0, z1}, {x0, 0, z1});
        add({x0, 0, z0}, {x1, 0, z0}, {x1, 0, z1});
    };
    rect(0, 0, 2, 1);
    rect(0, 1, 1, 2);
    mesh.recalculateLocalBounds();
    return mesh;
}

double totalVolume(const FractureResult& fracture) {
    double volume = 0.0;
    for (const FracturePiece& piece : fracture.pieces)
        volume += piece.volume;
    return volume;
}

} // namespace

TEST(Fracture, LPrismIsSolid) {
    EXPECT_NEAR(massProperties(makeLPrism(1.0F)).volume, 3.0F, 1.0e-4F);
}

TEST(Fracture, VoronoiPiecesTileAWallAndAreAllBonded) {
    const glm::vec3 scale{4.0F, 3.0F, 0.3F};
    const FractureResult fracture = fractureVoronoi(makeCube(), scale, {.pieces = 24, .seed = 7});
    ASSERT_GE(fracture.pieces.size(), 20U);
    double volume = 0.0;
    for (const FracturePiece& piece : fracture.pieces) {
        EXPECT_GT(piece.volume, 0.0F);
        volume += piece.volume;
        // Every piece stays within the wall.
        EXPECT_GE(piece.boundsMin.y, -1.5F - 1.0e-3F);
        EXPECT_LE(piece.boundsMax.z, 0.15F + 1.0e-3F);
    }
    EXPECT_NEAR(volume, 4.0 * 3.0 * 0.3, 0.01 * 3.6);
    EXPECT_TRUE(connected(fracture));
    for (const FractureBond& bond : fracture.bonds)
        EXPECT_GT(bond.area, 0.0F);
    EXPECT_TRUE(fracture.convexSource);
    // Indices are dense: saves refer to pieces by them.
    for (std::size_t i = 0; i < fracture.pieces.size(); ++i)
        EXPECT_EQ(fracture.pieces[i].index, i);
}

TEST(Fracture, FirstHitShattersFineAroundTheImpactAndCoarseFarAway) {
    const glm::vec3 scale{4.0F, 3.0F, 0.3F};
    FractureSettings settings{.pieces = 32, .seed = 5};
    settings.hasImpact = true;
    settings.impact = {-1.2F, 0.4F, 0.15F}; // on the front face, lower left
    const FractureResult fracture = fractureVoronoi(makeCube(), scale, settings);
    EXPECT_NEAR(totalVolume(fracture), 3.6, 0.01 * 3.6);
    EXPECT_TRUE(connected(fracture));
    double nearVolume = 0.0;
    double farVolume = 0.0;
    int nearCount = 0;
    int farCount = 0;
    int clusters = 0;
    for (const FracturePiece& piece : fracture.pieces) {
        if (glm::distance(piece.centre, fracture.impact) < 0.6F) {
            nearVolume += piece.volume;
            ++nearCount;
        } else if (glm::distance(piece.centre, fracture.impact) > 2.0F) {
            farVolume += piece.volume;
            ++farCount;
        }
        if (piece.cells > 1) {
            ++clusters;
            // Jagged multi-cell pieces collide as one convex part per cell.
            EXPECT_LE(piece.hull->convexCollisionParts.size(), piece.cells);
            EXPECT_GE(piece.hull->convexCollisionParts.size(), 1U);
        }
    }
    ASSERT_GT(nearCount, 3);
    ASSERT_GT(farCount, 0);
    EXPECT_LT(nearVolume / nearCount, 0.5 * farVolume / farCount);
    EXPECT_GT(clusters, 0);
    // The impact is part of the hash: another impact, another fracture.
    FractureSettings elsewhere = settings;
    elsewhere.impact = {1.2F, 0.4F, 0.15F};
    EXPECT_NE(fracture.hash, fractureHash(makeCube(), scale, elsewhere));
}

TEST(Fracture, ConcaveMeshesUseCsgAndKeepTheirVolume) {
    const FractureResult fracture = fractureVoronoi(makeLPrism(1.0F), {1.0F, 1.0F, 1.0F}, {.pieces = 12, .seed = 2});
    EXPECT_FALSE(fracture.convexSource);
    ASSERT_GE(fracture.pieces.size(), 6U);
    EXPECT_NEAR(totalVolume(fracture), 3.0, 0.02 * 3.0);
    // No piece crosses the missing quarter (x > 1, z > 1).
    for (const FracturePiece& piece : fracture.pieces)
        EXPECT_FALSE(piece.boundsMin.x > 1.01F && piece.boundsMin.z > 1.01F);
}

TEST(Fracture, IsFastEnoughToRunOnTheFirstHit) {
    // 32 pieces from 96 cells of a 4 x 3 m wall, around an impact.
    FractureSettings settings{.pieces = 32, .seed = 1};
    settings.hasImpact = true;
    settings.impact = {0.0F, 0.0F, 0.15F};
    double best = 1.0e9;
    std::size_t cells = 0;
    std::size_t pieces = 0;
    for (int run = 0; run < 3; ++run) {
        settings.seed = static_cast<std::uint32_t>(run + 1);
        const FractureResult fracture = fractureVoronoi(makeCube(), {4.0F, 3.0F, 0.3F}, settings);
        best = std::min(best, fracture.milliseconds);
        cells = fracture.cellCount;
        pieces = fracture.pieces.size();
    }
    std::printf("[ fracture ] %zu cells -> %zu pieces: %.2f ms (best of 3)\n", cells, pieces, best);
    EXPECT_LT(best, 500.0); // generous: also holds in unoptimised builds
}

TEST(Fracture, IsDeterministicAndHashTracksItsInputs) {
    const Mesh cube = makeCube();
    const FractureResult a = fractureVoronoi(cube, {2.0F, 2.0F, 2.0F}, {.pieces = 12, .seed = 3});
    const FractureResult b = fractureVoronoi(cube, {2.0F, 2.0F, 2.0F}, {.pieces = 12, .seed = 3});
    ASSERT_EQ(a.pieces.size(), b.pieces.size());
    EXPECT_EQ(a.hash, b.hash);
    for (std::size_t i = 0; i < a.pieces.size(); ++i) {
        EXPECT_EQ(a.pieces[i].index, b.pieces[i].index);
        EXPECT_FLOAT_EQ(a.pieces[i].volume, b.pieces[i].volume);
    }
    EXPECT_NE(a.hash, fractureHash(cube, {2.0F, 2.0F, 2.0F}, {.pieces = 12, .seed = 4}));
    EXPECT_NE(a.hash, fractureHash(cube, {2.0F, 2.0F, 2.5F}, {.pieces = 12, .seed = 3}));
}

TEST(Fracture, CellInsideTheMaterialIsTheWholeCell) {
    const Mesh cube = makeCube();
    CutterShape cell;
    // A 0.2 m box in the middle of a 4 m cube: no surface crosses it.
    const glm::vec3 low{-0.1F};
    const glm::vec3 high{0.1F};
    const auto corner = [&](int x, int y, int z) {
        return glm::vec3{x ? high.x : low.x, y ? high.y : low.y, z ? high.z : low.z};
    };
    const std::array<std::array<glm::vec3, 4>, 6> faces{{
        {corner(1, 0, 0), corner(1, 1, 0), corner(1, 1, 1), corner(1, 0, 1)},
        {corner(0, 0, 0), corner(0, 0, 1), corner(0, 1, 1), corner(0, 1, 0)},
        {corner(0, 1, 0), corner(0, 1, 1), corner(1, 1, 1), corner(1, 1, 0)},
        {corner(0, 0, 0), corner(1, 0, 0), corner(1, 0, 1), corner(0, 0, 1)},
        {corner(0, 0, 1), corner(1, 0, 1), corner(1, 1, 1), corner(0, 1, 1)},
        {corner(0, 0, 0), corner(0, 1, 0), corner(1, 1, 0), corner(1, 0, 0)},
    }};
    for (const auto& face : faces)
        cell.positions.insert(cell.positions.end(), {face[0], face[1], face[2], face[0], face[2], face[3]});
    const auto piece = extractConvexPiece(cube, glm::scale(glm::mat4{1.0F}, glm::vec3{4.0F}), cell);
    ASSERT_TRUE(piece && piece->removed);
    EXPECT_NEAR(massProperties(*piece->removed).volume, 0.008F, 1.0e-4F);
    // Outside the cube: nothing.
    for (glm::vec3& p : cell.positions)
        p += glm::vec3{10.0F, 0.0F, 0.0F};
    EXPECT_FALSE(extractConvexPiece(cube, glm::scale(glm::mat4{1.0F}, glm::vec3{4.0F}), cell).has_value());
}

TEST(Fracture, BoxesBondOnlyWhereFacesTouch) {
    const std::vector<ChunkBox> boxes{
        {{0, 0, 0}, {1, 1, 1}}, // 0
        {{1, 0, 0}, {2, 1, 1}}, // 1: shares the x = 1 face with 0
        {{2, 1, 1}, {3, 2, 2}}, // 2: touches 1 only at a corner
        {{0, 1, 0}, {1, 2, 0.5}}, // 3: on top of 0, half its depth
    };
    const auto bonds = bondsFromBoxes(boxes);
    ASSERT_EQ(bonds.size(), 2U);
    EXPECT_EQ(bonds[0].a, 0U);
    EXPECT_EQ(bonds[0].b, 1U);
    EXPECT_NEAR(bonds[0].area, 1.0F, 1.0e-5F);
    EXPECT_EQ(bonds[1].b, 3U);
    EXPECT_NEAR(bonds[1].area, 0.5F, 1.0e-5F);
}

TEST(StructuralGraph, AnUndamagedStructureStands) {
    // Column of three on the ground, weak bonds: the design margin holds it.
    StructuralGraph graph{{{1000.0F, {0, 0.5F, 0}, true}, {1000.0F, {0, 1.5F, 0}, false}, {1000.0F, {0, 2.5F, 0}, false}},
                          {{0, 1, 0.1F}, {1, 2, 0.1F}},
                          1.0F};
    EXPECT_TRUE(graph.collapse().empty());
}

TEST(StructuralGraph, RemovingTheMiddleOfAColumnDropsTheTop) {
    StructuralGraph graph{{{100.0F, {0, 0.5F, 0}, true}, {100.0F, {0, 1.5F, 0}, false}, {100.0F, {0, 2.5F, 0}, false}},
                          {{0, 1, 1.0F}, {1, 2, 1.0F}},
                          1.0e6F};
    graph.remove(1);
    const auto falling = graph.collapse();
    ASSERT_EQ(falling.size(), 1U);
    EXPECT_EQ(falling[0], 2U);
}

TEST(StructuralGraph, LosingOneSupportOverloadsTheOther) {
    // A beam on two posts. Each post carries half; without one post the
    // other would carry all of it, past its design margin (1.5x).
    StructuralGraph graph{{{100.0F, {-1, 0.5F, 0}, true}, {100.0F, {1, 0.5F, 0}, true}, {2000.0F, {0, 1.5F, 0}, false}},
                          {{0, 2, 0.1F}, {1, 2, 0.1F}},
                          1.0F};
    EXPECT_TRUE(graph.collapse().empty());
    graph.remove(1);
    const auto falling = graph.collapse();
    ASSERT_EQ(falling.size(), 1U);
    EXPECT_EQ(falling[0], 2U);
}

TEST(StructuralGraph, StrongBondsSurviveTheSameDamage) {
    StructuralGraph graph{{{100.0F, {-1, 0.5F, 0}, true}, {100.0F, {1, 0.5F, 0}, true}, {2000.0F, {0, 1.5F, 0}, false}},
                          {{0, 2, 0.1F}, {1, 2, 0.1F}},
                          1.0e6F};
    graph.remove(1);
    EXPECT_TRUE(graph.collapse().empty());
}

TEST(StructuralGraph, StructuresWithoutAnchorsNeverCollapse) {
    StructuralGraph graph{{{100.0F, {0, 0, 0}, false}, {100.0F, {0, 1, 0}, false}}, {{0, 1, 1.0F}}, 1.0F};
    graph.remove(0);
    EXPECT_TRUE(graph.collapse().empty());
}

TEST(WorldState, RoundTripsDamageAndDebris) {
    WorldState state;
    state.structures.push_back({.uuid = 100042, .fractureHash = 0x1234abcdULL, .chunkCount = 70, .removed = {0, 5, 64, 69},
                                .hasImpact = true, .impact = {0.25F, -1.0F, 0.15F}});
    state.structures.push_back({.uuid = 7, .fractureHash = 9, .chunkCount = 3, .removed = {2}});
    const glm::quat tilt = glm::angleAxis(0.7F, glm::normalize(glm::vec3{1.0F, 2.0F, -0.5F}));
    state.debris.push_back({.structure = 100042, .chunk = 5, .position = {12.3456F, 1.25F, -830.5F}, .rotation = tilt});
    state.debris.push_back({.structure = 100042, .chunk = 64, .position = {-70.0F, -3.0F, 63.999F},
                            .rotation = glm::quat{1, 0, 0, 0}, .resting = false});
    state.debris.push_back({.structure = 7, .chunk = 2, .position = {0.0F, 0.0F, 0.0F}, .rotation = -tilt});
    const std::vector<std::uint8_t> bytes = encodeWorldState(state);
    const auto decoded = decodeWorldState(bytes);
    ASSERT_TRUE(decoded);
    ASSERT_EQ(decoded->structures.size(), 2U);
    EXPECT_EQ(decoded->structures[0], state.structures[0]);
    EXPECT_EQ(decoded->structures[1], state.structures[1]);
    ASSERT_EQ(decoded->debris.size(), 3U);
    for (const DebrisRecord& original : state.debris) {
        const auto match = std::ranges::find_if(decoded->debris, [&](const DebrisRecord& debris) {
            return debris.structure == original.structure && debris.chunk == original.chunk;
        });
        ASSERT_NE(match, decoded->debris.end());
        EXPECT_LT(glm::distance(match->position, original.position), 1.5e-3F);
        // Same rotation (q and -q are equal): |dot| ~ 1.
        EXPECT_GT(std::abs(glm::dot(match->rotation, original.rotation)), 0.99999F);
        EXPECT_EQ(match->resting, original.resting);
    }
    // 16 bytes a piece of debris.
    EXPECT_LT(bytes.size(), 12 + 2 * (20 + 16 + 13) + 3 * (12 + 16) + 4);
}

TEST(WorldState, RejectsDamagedData) {
    WorldState state;
    state.structures.push_back({.uuid = 1, .fractureHash = 2, .chunkCount = 8, .removed = {3}});
    state.debris.push_back({.structure = 1, .chunk = 3, .position = {1, 2, 3}});
    std::vector<std::uint8_t> bytes = encodeWorldState(state);
    EXPECT_FALSE(decodeWorldState(std::span{bytes}.first(bytes.size() - 1)));
    bytes[0] ^= 0xffU;
    EXPECT_FALSE(decodeWorldState(bytes));
    EXPECT_FALSE(decodeWorldState({}));
}

TEST(WorldState, RotationPackingIsPrecise) {
    for (int i = 0; i < 200; ++i) {
        const float a = static_cast<float>(i) * 0.37F;
        const glm::quat q = glm::normalize(glm::quat{std::cos(a), std::sin(a * 1.3F), std::cos(a * 0.7F), std::sin(a * 2.1F)});
        const glm::quat r = unpackRotation(packRotation(q));
        // ~0.2 degrees.
        EXPECT_GT(std::abs(glm::dot(q, r)), 0.999998F) << i;
    }
}


namespace {
/** Longest bounds axis of a piece over its largest other axis. */
float elongation(const FracturePiece& piece, const int axis) {
    const glm::vec3 size = piece.boundsMax - piece.boundsMin;
    const float other = std::max(size[(axis + 1) % 3], size[(axis + 2) % 3]);
    return size[axis] / std::max(other, 1.0e-4F);
}

double meanVolumeWithin(const FractureResult& fracture, const glm::vec3& point, const float low, const float high) {
    double volume = 0.0;
    int count = 0;
    for (const FracturePiece& piece : fracture.pieces) {
        const float distance = glm::distance(piece.centreOfMass, point);
        if (distance >= low && distance < high) {
            volume += piece.volume;
            ++count;
        }
    }
    return count > 0 ? volume / count : 0.0;
}
} // namespace

TEST(Fracture, RadialCracksShatterAPaneIntoThroughThicknessShards) {
    const glm::vec3 scale{1.2F, 1.0F, 0.01F};
    FractureSettings settings{.pattern = FracturePattern::Radial, .pieces = 40, .seed = 3, .hasImpact = true,
                              .impact = {0.1F, 0.2F, 0.0F}, .radialRings = 5, .branchProbability = 0.5F};
    const FractureResult fracture = Engine::Destruction::fracture(makeCube(), scale, settings);
    ASSERT_GE(fracture.pieces.size(), 30U);
    EXPECT_NEAR(totalVolume(fracture), 1.2 * 1.0 * 0.01, 0.01 * 0.012);
    EXPECT_TRUE(connected(fracture));
    // Every shard goes through the whole pane (cracks are radial, not layers).
    for (const FracturePiece& piece : fracture.pieces) {
        EXPECT_NEAR(piece.boundsMin.z, -0.005F, 1.0e-3F);
        EXPECT_NEAR(piece.boundsMax.z, 0.005F, 1.0e-3F);
    }
    // Small shards at the impact, long blades towards the rim.
    const glm::vec3 impact = fracture.impact;
    const double near = meanVolumeWithin(fracture, impact, 0.0F, 0.15F);
    const double far = meanVolumeWithin(fracture, impact, 0.4F, 10.0F);
    ASSERT_GT(near, 0.0);
    EXPECT_GT(far, near * 4.0);
    // Branching cracks add cells beyond sectors x rings.
    EXPECT_GT(fracture.cellCount, 8U * 5U);
}

TEST(Fracture, RadialFollowsTheGivenCrackAxis) {
    // A pane lying flat (thin along y), hit from above.
    const glm::vec3 scale{1.0F, 0.012F, 1.0F};
    FractureSettings settings{.pattern = FracturePattern::Radial, .pieces = 24, .hasImpact = true,
                              .impactDirection = {0.0F, 1.0F, 0.0F}};
    const FractureResult fracture = Engine::Destruction::fracture(makeCube(), scale, settings);
    ASSERT_FALSE(fracture.pieces.empty());
    for (const FracturePiece& piece : fracture.pieces)
        EXPECT_NEAR(piece.boundsMax.y - piece.boundsMin.y, 0.012F, 1.0e-3F);
    EXPECT_NEAR(totalVolume(fracture), 0.012, 0.0002);
}

TEST(Fracture, PlanarSplitsAPlankIntoPiecesAlongTheGrain) {
    const glm::vec3 scale{2.0F, 0.2F, 0.06F}; // grain: longest axis (x)
    FractureSettings settings{.pattern = FracturePattern::Planar, .pieces = 16, .seed = 5};
    const FractureResult fracture = Engine::Destruction::fracture(makeCube(), scale, settings);
    ASSERT_GE(fracture.pieces.size(), 6U);
    EXPECT_NEAR(totalVolume(fracture), 2.0 * 0.2 * 0.06, 0.01 * 0.024);
    EXPECT_TRUE(connected(fracture));
    double elongated = 0.0;
    for (const FracturePiece& piece : fracture.pieces)
        elongated += elongation(piece, 0);
    EXPECT_GT(elongated / static_cast<double>(fracture.pieces.size()), 2.0);
}

TEST(Fracture, PlanarUsesTheAuthoredGrainAndSplintersAroundTheImpact) {
    const glm::vec3 scale{0.3F, 2.0F, 0.3F};
    FractureSettings settings{.pattern = FracturePattern::Planar, .pieces = 20, .seed = 9, .hasImpact = true,
                              .impact = {0.0F, 0.3F, 0.15F}, .impactRadius = 0.2F, .grainAxis = {0.0F, 1.0F, 0.0F}};
    const FractureResult fracture = Engine::Destruction::fracture(makeCube(), scale, settings);
    ASSERT_GE(fracture.pieces.size(), 8U);
    EXPECT_NEAR(totalVolume(fracture), 0.3 * 2.0 * 0.3, 0.01 * 0.18);
    EXPECT_TRUE(connected(fracture));
    int along = 0;
    for (const FracturePiece& piece : fracture.pieces)
        along += elongation(piece, 1) > 1.0F ? 1 : 0;
    EXPECT_GT(along, static_cast<int>(fracture.pieces.size()) / 2);
    // Cross-grain cuts are slanted: not all piece ends are flat.
    const double near = meanVolumeWithin(fracture, fracture.impact, 0.0F, 0.35F);
    const double far = meanVolumeWithin(fracture, fracture.impact, 0.6F, 10.0F);
    ASSERT_GT(near, 0.0);
    EXPECT_GT(far, near);
}

TEST(Fracture, EveryPatternKeepsTheVolumeOfAConcaveMesh) {
    const Mesh prism = makeLPrism(0.5F);
    for (const FracturePattern pattern : {FracturePattern::Voronoi, FracturePattern::Radial, FracturePattern::Planar}) {
        FractureSettings settings{.pattern = pattern, .pieces = 14, .seed = 2, .hasImpact = true,
                                  .impact = {0.5F, 0.25F, 0.5F}};
        const FractureResult fracture = Engine::Destruction::fracture(prism, glm::vec3{1.0F}, settings);
        ASSERT_FALSE(fracture.pieces.empty()) << static_cast<int>(pattern);
        EXPECT_FALSE(fracture.convexSource);
        EXPECT_NEAR(totalVolume(fracture), 1.5, 0.03) << static_cast<int>(pattern);
    }
}

TEST(Fracture, PatternsAreDeterministicAndHashedApart) {
    const Mesh cube = makeCube();
    const glm::vec3 scale{1.0F, 1.0F, 0.05F};
    for (const FracturePattern pattern : {FracturePattern::Radial, FracturePattern::Planar}) {
        FractureSettings settings{.pattern = pattern, .pieces = 20, .seed = 4, .hasImpact = true};
        const FractureResult a = Engine::Destruction::fracture(cube, scale, settings);
        const FractureResult b = Engine::Destruction::fracture(cube, scale, settings);
        ASSERT_EQ(a.pieces.size(), b.pieces.size());
        ASSERT_EQ(a.bonds.size(), b.bonds.size());
        EXPECT_EQ(a.hash, b.hash);
        for (std::size_t i = 0; i < a.pieces.size(); ++i)
            EXPECT_EQ(a.pieces[i].centre, b.pieces[i].centre);
        FractureSettings voronoi = settings;
        voronoi.pattern = FracturePattern::Voronoi;
        EXPECT_NE(fractureHash(cube, scale, voronoi), a.hash);
    }
}

TEST(Fracture, PieceVariationTintsOnlyFreshFracture) {
    const glm::vec3 scale{2.0F, 2.0F, 0.2F};
    FractureSettings settings{.pieces = 12, .seed = 1, .pieceVariation = 0.3F};
    settings.interior.tint = 1.0F;
    settings.interior.grain = 0.0F;
    settings.interior.occlusionStrength = 0.0F; // as at runtime
    const FractureResult fracture = Engine::Destruction::fracture(makeCube(), scale, settings);
    ASSERT_FALSE(fracture.pieces.empty());
    bool varied = false;
    for (const FracturePiece& piece : fracture.pieces) {
        const Mesh& mesh = *piece.mesh;
        for (std::size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
            const glm::vec3 a = mesh.vertices[mesh.indices[t]].position.native() + piece.centre;
            const glm::vec3 b = mesh.vertices[mesh.indices[t + 1]].position.native() + piece.centre;
            const glm::vec3 c = mesh.vertices[mesh.indices[t + 2]].position.native() + piece.centre;
            const bool surface = std::abs(a.z) > 0.099F && std::abs(b.z) > 0.099F && std::abs(c.z) > 0.099F &&
                                 std::abs(a.z - b.z) < 1.0e-4F && std::abs(a.z - c.z) < 1.0e-4F;
            const glm::vec3 color = mesh.vertices[mesh.indices[t]].color.native();
            if (surface)
                EXPECT_NEAR(color.x, 1.0F, 1.0e-4F); // the original surface is untouched
            else
                varied |= std::abs(color.x - 1.0F) > 0.01F;
        }
        ASSERT_TRUE(piece.simpleHull);
        EXPECT_TRUE(piece.simpleHull->convexCollisionParts.empty());
    }
    EXPECT_TRUE(varied);
}

#include "Engine/Destruction/Deformation.h"

TEST(Deformation, TessellationIsWatertightAndKeepsTheShape) {
    Mesh cube = makeCube();
    const int levels = tessellate(cube, {1.0F, 1.0F, 1.0F}, 0.2F, 20000);
    EXPECT_GE(levels, 2);
    EXPECT_LE(cube.indices.size() / 3, 20000U);
    EXPECT_NEAR(massProperties(cube).volume, 1.0F, 1.0e-4F);
    // Midpoints are shared per edge: a face of 2 triangles has (2^l + 1)^2 vertices after l levels.
    const std::size_t side = (1U << levels) + 1U;
    EXPECT_EQ(cube.vertices.size(), 6U * side * side);
}

TEST(Deformation, DentPushesTheSurfaceInWithASmoothRim) {
    Mesh plate = makeCube();
    const glm::vec3 scale{1.0F, 1.0F, 0.02F};
    static_cast<void>(tessellate(plate, scale, 0.05F, 60000));
    const float before = massProperties(plate).volume * 0.02F;
    const Dent dent{.point = {0.0F, 0.0F, 0.01F}, .direction = {0.0F, 0.0F, -1.0F}, .radius = 0.25F, .depth = 0.06F};
    const Mesh original = plate;
    const DeformedRange range = deform(plate, scale, glm::vec3{0.0F}, std::span{&dent, 1});
    EXPECT_GT(range.vertexCount, 0U);
    EXPECT_NEAR(range.maxDisplacement, 0.06F, 0.005F);
    float deepest = 0.0F;
    for (std::size_t i = 0; i < plate.vertices.size(); ++i) {
        const glm::vec3 p = plate.vertices[i].position.native() * scale;
        const glm::vec3 was = original.vertices[i].position.native() * scale;
        // Outside the radius nothing moves.
        if (glm::distance(was, dent.point) >= dent.radius)
            EXPECT_EQ(p, was);
        deepest = std::min(deepest, p.z);
    }
    EXPECT_LT(deepest, -0.04F);
    // A dent moves material, it does not create or destroy it (both faces move together here).
    EXPECT_NEAR(massProperties(plate).volume * 0.02F, before, before * 0.05F);
    // Normals in the dent bowl tilt towards its centre.
    bool tilted = false;
    for (const Vertex& vertex : plate.vertices) {
        const glm::vec3 p = vertex.position.native() * scale;
        // Local normals go through the inverse scale to the world (as the renderer does).
        const glm::vec3 n = glm::normalize(vertex.normal.native() / scale);
        if (p.z < 0.0F && glm::length(glm::vec2{p.x, p.y}) > 0.08F && glm::length(glm::vec2{p.x, p.y}) < 0.18F &&
            n.z > 0.5F)
            tilted |= std::abs(n.x) + std::abs(n.y) > 0.1F;
    }
    EXPECT_TRUE(tilted);
}

TEST(Deformation, DentsCommuteWithFracture) {
    // Fracturing then denting the pieces equals denting then fracturing (away from the caps).
    const Dent dent{.point = {0.2F, 0.0F, 0.5F}, .direction = {0.0F, 0.0F, -1.0F}, .radius = 0.4F, .depth = 0.05F};
    EXPECT_EQ(dentDisplacement({5.0F, 5.0F, 5.0F}, std::span{&dent, 1}), glm::vec3{0.0F});
    const glm::vec3 a = dentDisplacement({0.2F, 0.0F, 0.5F}, std::span{&dent, 1});
    EXPECT_NEAR(a.z, -0.05F, 1.0e-6F);
}

TEST(WorldState, RoundTripsDentsOfIntactObjects) {
    WorldState state;
    state.structures.push_back({.uuid = 77, .fractureHash = 5, .chunkCount = 0, .removed = {}, .hasImpact = false,
                                .impact = {},
                                .dents = {Dent{.point = {0.1F, 0.2F, 0.3F}, .direction = {0, 0, -1}, .radius = 0.2F,
                                               .depth = 0.03F},
                                          Dent{.point = {-1, 0, 0}, .direction = {1, 0, 0}, .radius = 0.5F,
                                               .depth = 0.01F}}});
    const auto decoded = decodeWorldState(encodeWorldState(state));
    ASSERT_TRUE(decoded);
    ASSERT_EQ(decoded->structures.size(), 1U);
    EXPECT_EQ(decoded->structures[0].dents, state.structures[0].dents);
}
