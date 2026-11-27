#include "Engine/Assets/Gmesh.h"
#include "Engine/Core/SceneCamera.h"
#include "Engine/ECS/Components/CharacterControllerComponent.h"
#include "Engine/ECS/Components/MeshRendererComponent.h"
#include "Engine/ECS/Components/RigidbodyRuntime.h"
#include "Engine/ECS/Components/TerrainGrassComponent.h"
#include "Engine/Physics/PhysicsSystem.h"
#include "Engine/Scene/Components/IdentityComponents.h"
#include "Engine/Scene/Components/LightComponent.h"
#include "Engine/Scene/Prefab.h"
#include "Engine/Scene/Scene.h"
#include "Engine/Scene/SceneEditor.h"
#include "Engine/Scene/SceneSerializer.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <sstream>
#include <stdexcept>

namespace {

TEST(PhysXPhysics, HitscanRecordsOnlySurfaceHitsAndKeepsTheLatest128) {
    Engine::Scene scene;
    auto target = scene.createActor("Target");
    target.setPosition({5.0F, 0.0F, 0.0F});
    target.addBoxCollider({0.5F, 0.5F, 0.5F});

    ASSERT_TRUE(scene.physics().raycast({}, {1.0F, 0.0F, 0.0F}, 10.0F));
    EXPECT_TRUE(scene.physics().bulletImpacts().empty());
    EXPECT_FALSE(scene.physics().shootRay({}, {-1.0F, 0.0F, 0.0F}, 10.0F));
    EXPECT_FALSE(scene.physics().shootRay({}, {1.0F, 0.0F, 0.0F}, 4.0F));
    EXPECT_TRUE(scene.physics().bulletImpacts().empty());

    const auto hit = scene.physics().shootRay({}, {1.0F, 0.0F, 0.0F}, 10.0F);
    ASSERT_TRUE(hit);
    ASSERT_EQ(scene.physics().bulletImpacts().size(), 1);
    const auto& impact = scene.physics().bulletImpacts().front();
    EXPECT_EQ(impact.target, target.id());
    EXPECT_NEAR(impact.point.x(), 4.5F, 0.001F);
    EXPECT_NEAR(impact.normal.x(), -1.0F, 0.001F);

    for (int index = 0; index < 130; ++index) {
        ASSERT_TRUE(scene.physics().shootRay({0.0F, 0.001F * index, 0.0F}, {1.0F, 0.0F, 0.0F}, 10.0F));
    }
    const auto impacts = scene.physics().bulletImpacts();
    ASSERT_EQ(impacts.size(), 128);
    EXPECT_NEAR(impacts.front().point.y(), 0.002F, 0.001F);
    EXPECT_NEAR(impacts.back().point.y(), 0.129F, 0.001F);
    target.destroy();
    EXPECT_NEAR(scene.physics().bulletImpacts().back().point.x(), 4.5F, 0.001F);
    scene.physics().clearBulletImpacts();
    EXPECT_TRUE(scene.physics().bulletImpacts().empty());
}

TEST(PhysXPhysics, RestoringSceneClearsRuntimeBulletImpacts) {
    Engine::Scene scene;
    const auto target = scene.createActor("Target");
    target.setPosition({5.0F, 0.0F, 0.0F});
    target.addBoxCollider({0.5F, 0.5F, 0.5F});
    std::ostringstream snapshot;
    Engine::SceneSerializer::save(scene, snapshot);
    ASSERT_TRUE(scene.physics().shootRay({}, {1.0F, 0.0F, 0.0F}, 10.0F));
    std::istringstream input{snapshot.str()};
    Engine::SceneSerializer::load(scene, input);
    EXPECT_TRUE(scene.physics().bulletImpacts().empty());
}

TEST(PhysXPhysics, ParentedCameraShotsUseWorldPositionAndExcludeThePlayerCollider) {
    Engine::Scene scene;
    const auto player = scene.createActor("Player");
    player.setPosition({10.0F, 3.0F, 4.0F});
    player.setRotation({0.0F, 45.0F, 0.0F});
    player.addSphereCollider(2.0F);
    const auto camera = scene.createCamera("Camera");
    camera.setParent(player, Engine::ParentMode::KeepLocal);
    camera.setPosition({0.0F, 0.5F, 0.0F});
    camera.setRotation({-10.0F, -90.0F, 0.0F});
    const auto view = scene.primaryViewCamera(16.0F / 9.0F);
    ASSERT_TRUE(view);
    EXPECT_NEAR(view->position().x(), 10.0F, 0.001F);
    EXPECT_NEAR(view->position().y(), 3.5F, 0.001F);
    EXPECT_NEAR(view->position().z(), 4.0F, 0.001F);
    EXPECT_GT(view->forward().x(), 0.5F);
    EXPECT_LT(view->forward().z(), -0.5F);
    const auto target = scene.createActor("Target");
    target.setPosition(view->position() + view->forward() * 10.0F);
    target.addSphereCollider(0.5F);
    const auto hit = scene.physics().shootRay(view->position(), view->forward(), 100.0F, player.id());
    ASSERT_TRUE(hit);
    EXPECT_EQ(hit->actor.id(), target.id());
    EXPECT_NEAR(hit->distance, 9.5F, 0.01F);
    const auto clip =
        view->projectionMatrix().native() * view->viewMatrix().native() * glm::vec4{hit->point.native(), 1.0F};
    EXPECT_NEAR(clip.x / clip.w, 0.0F, 0.001F);
    EXPECT_NEAR(clip.y / clip.w, 0.0F, 0.001F);
}

TEST(PhysXPhysics, ExcludingAShooterSkipsItsColliderRatherThanStoppingTheRay) {
    Engine::Scene scene;
    const auto player = scene.createActor("Player");
    player.setPosition({2.0F, 0.0F, 0.0F});
    player.addBoxCollider({0.5F, 0.5F, 0.5F});
    const auto target = scene.createActor("Target");
    target.setPosition({5.0F, 0.0F, 0.0F});
    target.addBoxCollider({0.5F, 0.5F, 0.5F});
    const auto hit = scene.physics().shootRay({}, {1.0F, 0.0F, 0.0F}, 10.0F, player.id());
    ASSERT_TRUE(hit);
    EXPECT_EQ(hit->actor.id(), target.id());
}

TEST(Scene, GameObjectsDoNotReceiveMeshRenderersUntilTheyBecomeMeshObjects) {
    Engine::Scene scene;
    static_cast<void>(scene.createGameObject("Empty"));
    const auto editor = scene.editor();
    EXPECT_FALSE(editor.has<Engine::MeshRendererComponent>(scene.findEntity(scene.findActor("Empty").id())));

    const Engine::Actor cube = scene.createCube("Cube");
    ASSERT_TRUE(cube.valid());
    EXPECT_TRUE(editor.has<Engine::MeshRendererComponent>(scene.findEntity(cube.id())));
}

TEST(PhysXPhysics, DynamicBoxFallsAndRestsOnStaticGround) {
    Engine::Scene scene;
    const Engine::Actor ground = scene.createActor("Ground");
    ground.addBoxCollider({5.0F, 0.5F, 5.0F});

    const Engine::Actor box = scene.createActor("Box");
    box.setPosition({0.0F, 3.0F, 0.0F});
    box.addBoxCollider({0.5F, 0.5F, 0.5F});
    box.addRigidbody();

    Engine::PhysicsSystem physics;
    for (int step = 0; step < 240; ++step)
        physics.update(scene, 1.0F / 60.0F);

    EXPECT_NEAR(box.position().y(), 1.0F, 0.03F);
    EXPECT_LT(box.velocity().length(), 0.05F);
}

Engine::Entity addCharacter(Engine::Scene& scene, const Engine::Actor& actor,
                            const Engine::CharacterControllerComponent& config = {}) {
    const Engine::Entity entity = scene.findEntity(actor.id());
    scene.editor().add<Engine::CharacterControllerComponent>(entity, config);
    // The physics system adds runtime input/state; create input up front so
    // tests can write it before the first step.
    scene.editor().add<Engine::CharacterControllerInput>(entity);
    return entity;
}

template <typename Func> void editInput(Engine::Scene& scene, const Engine::Entity entity, Func&& func) {
    scene.editor().patch<Engine::CharacterControllerInput>(entity, std::forward<Func>(func));
}

const Engine::CharacterControllerState& characterState(Engine::Scene& scene, const Engine::Entity entity) {
    return scene.editor().read<Engine::CharacterControllerState>(entity);
}

void stepCharacters(Engine::Scene& scene, Engine::PhysicsSystem& physics, const int steps) {
    for (int step = 0; step < steps; ++step)
        physics.update(scene, 1.0F / 60.0F);
}

TEST(CharacterController, FallsAndStandsOnGroundWithFootAtTransform) {
    Engine::Scene scene;
    const Engine::Actor ground = scene.createActor("Ground");
    ground.setPosition({0.0F, -0.5F, 0.0F});
    ground.addBoxCollider({20.0F, 0.5F, 20.0F});
    const Engine::Actor player = scene.createActor("Player");
    player.setPosition({0.0F, 2.0F, 0.0F});
    const Engine::Entity entity = addCharacter(scene, player);

    Engine::PhysicsSystem physics;
    stepCharacters(scene, physics, 120);

    const auto& state = characterState(scene, entity);
    EXPECT_TRUE(state.grounded);
    EXPECT_NEAR(player.position().y(), 0.0F, 0.02F);
    EXPECT_NEAR(state.groundNormal.y(), 1.0F, 0.01F);
    EXPECT_NEAR(state.currentHeight, 1.8F, 0.001F);
}

TEST(CharacterController, WalksAtDesiredVelocityAndIsStoppedByWalls) {
    Engine::Scene scene;
    const Engine::Actor ground = scene.createActor("Ground");
    ground.setPosition({0.0F, -0.5F, 0.0F});
    ground.addBoxCollider({20.0F, 0.5F, 20.0F});
    const Engine::Actor wall = scene.createActor("Wall");
    wall.setPosition({3.0F, 1.5F, 0.0F});
    wall.addBoxCollider({0.25F, 1.5F, 5.0F});
    const Engine::Actor player = scene.createActor("Player");
    const Engine::Entity entity = addCharacter(scene, player);
    Engine::PhysicsSystem physics;
    stepCharacters(scene, physics, 10);

    editInput(scene, entity, [](auto& input) { input.desiredVelocity = {2.0F, 0.0F, 0.0F}; });
    stepCharacters(scene, physics, 30);
    EXPECT_NEAR(player.position().x(), 1.0F, 0.05F);
    EXPECT_NEAR(characterState(scene, entity).velocity.x(), 2.0F, 0.05F);

    stepCharacters(scene, physics, 180);
    // Wall face at x = 2.75, capsule radius 0.35 plus skin.
    EXPECT_NEAR(player.position().x(), 2.75F - 0.35F, 0.06F);
    EXPECT_TRUE(characterState(scene, entity).hitSides);
    EXPECT_TRUE(characterState(scene, entity).grounded);
}

TEST(CharacterController, OpenGroundIsNotASideHitAndRotationDoesNotMove) {
    Engine::Scene scene;
    const Engine::Actor ground = scene.createActor("Ground");
    ground.setPosition({0.0F, -0.5F, 0.0F});
    ground.addBoxCollider({50.0F, 0.5F, 50.0F});
    const Engine::Actor player = scene.createActor("Player");
    const Engine::Entity entity = addCharacter(scene, player);
    const Engine::Actor camera = scene.createCamera("Camera");
    camera.setParent(player, Engine::ParentMode::KeepLocal);
    camera.setPosition({0.0F, 1.65F, 0.0F});
    Engine::PhysicsSystem physics;
    stepCharacters(scene, physics, 30);
    const Engine::Vec3 rest = player.position();

    // Turning on the spot, as mouse look does every frame.
    for (int step = 0; step < 120; ++step) {
        player.setRotation({0.0F, static_cast<float>(step) * 3.0F, 0.0F});
        physics.update(scene, 1.0F / 60.0F);
        physics.interpolate(scene, 0.5F);
    }
    EXPECT_NEAR(player.position().x(), rest.x(), 0.001F);
    EXPECT_NEAR(player.position().z(), rest.z(), 0.001F);

    editInput(scene, entity, [](auto& input) { input.desiredVelocity = {4.0F, 0.0F, 0.0F}; });
    for (int step = 0; step < 60; ++step) {
        physics.update(scene, 1.0F / 60.0F);
        EXPECT_FALSE(characterState(scene, entity).hitSides) << "step " << step;
    }
    EXPECT_NEAR(characterState(scene, entity).velocity.x(), 4.0F, 0.05F);
}

TEST(CharacterController, JumpsOnceAndReportsLanding) {
    Engine::Scene scene;
    const Engine::Actor ground = scene.createActor("Ground");
    ground.setPosition({0.0F, -0.5F, 0.0F});
    ground.addBoxCollider({20.0F, 0.5F, 20.0F});
    const Engine::Actor player = scene.createActor("Player");
    const Engine::Entity entity = addCharacter(scene, player);
    Engine::PhysicsSystem physics;
    stepCharacters(scene, physics, 10);

    editInput(scene, entity, [](auto& input) {
        input.jump = true;
        input.jumpSpeed = 4.0F;
    });
    stepCharacters(scene, physics, 1);
    EXPECT_FALSE(scene.editor().read<Engine::CharacterControllerInput>(entity).jump);
    EXPECT_TRUE(characterState(scene, entity).jumped);

    float apex = 0.0F;
    bool landed = false;
    for (int step = 0; step < 120 && !landed; ++step) {
        stepCharacters(scene, physics, 1);
        apex = std::max(apex, player.position().y());
        landed = characterState(scene, entity).landed;
    }
    // v^2 / 2g = 0.815 m
    EXPECT_NEAR(apex, 0.815F, 0.08F);
    EXPECT_TRUE(landed);
    EXPECT_GT(characterState(scene, entity).landingSpeed, 3.0F);
}

TEST(CharacterController, ClimbsStepsButNotWallsAndSticksWhenWalkingDown) {
    Engine::Scene scene;
    const Engine::Actor ground = scene.createActor("Ground");
    ground.setPosition({0.0F, -0.5F, 0.0F});
    ground.addBoxCollider({20.0F, 0.5F, 20.0F});
    // A 0.3 m step from x = 1 to x = 3.
    const Engine::Actor step = scene.createActor("Step");
    step.setPosition({2.0F, 0.15F, 0.0F});
    step.addBoxCollider({1.0F, 0.15F, 2.0F});
    const Engine::Actor player = scene.createActor("Player");
    const Engine::Entity entity = addCharacter(scene, player);
    Engine::PhysicsSystem physics;
    stepCharacters(scene, physics, 10);

    editInput(scene, entity, [](auto& input) { input.desiredVelocity = {2.0F, 0.0F, 0.0F}; });
    stepCharacters(scene, physics, 60); // x ~ 2: on the step
    EXPECT_NEAR(player.position().y(), 0.3F, 0.03F);
    stepCharacters(scene, physics, 45); // x ~ 3.5: stepped down again
    EXPECT_NEAR(player.position().y(), 0.0F, 0.03F);
    EXPECT_TRUE(characterState(scene, entity).grounded);
}

TEST(CharacterController, CrouchesAndOnlyStandsUpWithHeadRoom) {
    Engine::Scene scene;
    const Engine::Actor ground = scene.createActor("Ground");
    ground.setPosition({0.0F, -0.5F, 0.0F});
    ground.addBoxCollider({20.0F, 0.5F, 20.0F});
    // A 1.4 m high tunnel ceiling from x = 2 to x = 6.
    const Engine::Actor ceiling = scene.createActor("Ceiling");
    ceiling.setPosition({4.0F, 1.6F, 0.0F});
    ceiling.addBoxCollider({2.0F, 0.2F, 2.0F});
    const Engine::Actor player = scene.createActor("Player");
    const Engine::Entity entity = addCharacter(scene, player);
    Engine::PhysicsSystem physics;
    stepCharacters(scene, physics, 10);

    editInput(scene, entity, [](auto& input) {
        input.crouch = true;
        input.desiredVelocity = {2.0F, 0.0F, 0.0F};
    });
    stepCharacters(scene, physics, 60); // x ~ 2: entering the tunnel crouched
    EXPECT_TRUE(characterState(scene, entity).crouched);
    EXPECT_NEAR(characterState(scene, entity).currentHeight, 1.2F, 0.001F);
    stepCharacters(scene, physics, 30); // x ~ 3: inside

    editInput(scene, entity, [](auto& input) {
        input.crouch = false;
        input.desiredVelocity = {};
    });
    stepCharacters(scene, physics, 10);
    EXPECT_TRUE(characterState(scene, entity).crouched);

    editInput(scene, entity, [](auto& input) { input.desiredVelocity = {-2.0F, 0.0F, 0.0F}; });
    stepCharacters(scene, physics, 60); // back out at x ~ 1
    EXPECT_FALSE(characterState(scene, entity).crouched);
}

TEST(CharacterController, TeleportsWhenGameplayWritesTransformAndPushesCrates) {
    Engine::Scene scene;
    const Engine::Actor ground = scene.createActor("Ground");
    ground.setPosition({0.0F, -0.5F, 0.0F});
    ground.addBoxCollider({20.0F, 0.5F, 20.0F});
    const Engine::Actor crate = scene.createActor("Crate");
    crate.setPosition({1.5F, 0.4F, 0.0F});
    crate.addBoxCollider({0.4F, 0.4F, 0.4F});
    crate.addRigidbody(Engine::RigidbodyComponent{.mass = 10.0F});
    const Engine::Actor player = scene.createActor("Player");
    const Engine::Entity entity = addCharacter(scene, player);
    Engine::PhysicsSystem physics;
    stepCharacters(scene, physics, 10);

    editInput(scene, entity, [](auto& input) { input.desiredVelocity = {2.0F, 0.0F, 0.0F}; });
    stepCharacters(scene, physics, 90);
    EXPECT_GT(crate.position().x(), 1.8F);

    editInput(scene, entity, [](auto& input) { input.desiredVelocity = {}; });
    player.setPosition({-5.0F, 1.0F, 5.0F});
    stepCharacters(scene, physics, 60);
    EXPECT_NEAR(player.position().x(), -5.0F, 0.01F);
    EXPECT_NEAR(player.position().z(), 5.0F, 0.01F);
    EXPECT_NEAR(player.position().y(), 0.0F, 0.02F);
}

/**
 * Mirrors the GhostSector ramps: rotated, scaled unit box colliders whose low
 * edge sits flush with the ground. The low end is taken from the rendered
 * transform (what the player sees), so a collider rotated differently from its
 * mesh makes the character walk into the ramp's high end. Returns the highest
 * foot height reached while walking up the visible slope.
 */
float walkUpRamp(const float angleDegrees, const float rampLength, const float centreY) {
    Engine::Scene scene;
    const Engine::Actor ground = scene.createActor("Ground");
    ground.setPosition({0.0F, -0.5F, 0.0F});
    ground.setScale({200.0F, 1.0F, 200.0F});
    ground.addBoxCollider({0.5F, 0.5F, 0.5F});
    const Engine::Actor ramp = scene.createActor("Ramp");
    ramp.setPosition({0.0F, centreY, 0.0F});
    ramp.setRotation({angleDegrees, 0.0F, 0.0F});
    ramp.setScale({3.0F, 0.2F, rampLength});
    ramp.addBoxCollider({0.5F, 0.5F, 0.5F});

    // Rendered top-face edges at local z = +-0.5.
    const glm::mat4 model = scene.editor().read<Engine::Transform>(scene.findEntity(ramp.id())).matrix().native();
    const glm::vec4 plusEnd = model * glm::vec4{0.0F, 0.5F, 0.5F, 1.0F};
    const glm::vec4 minusEnd = model * glm::vec4{0.0F, 0.5F, -0.5F, 1.0F};
    const glm::vec4 low = plusEnd.y < minusEnd.y ? plusEnd : minusEnd;
    const glm::vec4 high = plusEnd.y < minusEnd.y ? minusEnd : plusEnd;
    const float direction = high.z > low.z ? 1.0F : -1.0F;

    // The collider surface must follow the rendered slope.
    const glm::vec4 middle = (low + high) * 0.5F;
    const auto surface = scene.physics().raycast({middle.x, 10.0F, middle.z}, {0.0F, -1.0F, 0.0F}, 20.0F);
    EXPECT_TRUE(surface);
    if (surface)
        EXPECT_NEAR(surface->point.y(), middle.y, 0.05F) << angleDegrees << " degree ramp collider is mirrored";

    const Engine::Actor player = scene.createActor("Player");
    player.setPosition({0.0F, 0.0F, low.z - direction * 2.0F});
    const Engine::Entity entity = addCharacter(scene, player);
    Engine::PhysicsSystem physics;
    stepCharacters(scene, physics, 10);
    editInput(scene, entity, [&](auto& input) { input.desiredVelocity = {0.0F, 0.0F, direction * 4.0F}; });
    float highest = player.position().y();
    // 1/120 s, the editor's fixed physics step.
    for (int step = 0; step < 360; ++step) {
        physics.update(scene, 1.0F / 120.0F);
        highest = std::max(highest, player.position().y());
    }
    return highest;
}

TEST(CharacterController, WalksUpWalkableRampsButNotTooSteepOnes) {
    // "Ramp 25deg (walkable)" from GhostSector: 6 m long, top ~2.5 m.
    EXPECT_GT(walkUpRamp(25.0F, 6.0F, 1.1678548F), 2.0F);
    // A 45 degree ramp (low edge flush with the ground) is still under the 50 degree default slope limit.
    EXPECT_GT(walkUpRamp(45.0F, 4.0F, 1.3435F), 2.0F);
    // "Ramp 60deg (too steep)": the character may not climb past the step offset.
    EXPECT_LT(walkUpRamp(60.0F, 4.0F, 1.6320509F), 0.6F);
}

TEST(Transform, WorldRotationMatchesTheLocalEulerConvention) {
    Engine::Scene scene;
    const Engine::Actor parent = scene.createActor("Parent");
    parent.setRotation({25.0F, -40.0F, 10.0F});
    const Engine::Actor child = scene.createActor("Child");
    child.setParent(parent, Engine::ParentMode::KeepLocal);
    scene.updateTransforms();
    const auto& rotation = scene.editor().read<Engine::Transform>(scene.findEntity(parent.id())).worldRotation();
    EXPECT_NEAR(rotation.x(), 25.0F, 1.0e-3F);
    EXPECT_NEAR(rotation.y(), -40.0F, 1.0e-3F);
    EXPECT_NEAR(rotation.z(), 10.0F, 1.0e-3F);
    // A parented child's world rotation composes as parent * local.
    child.setRotation({0.0F, 30.0F, 0.0F});
    scene.updateTransforms();
    const auto& parentTransform = scene.editor().read<Engine::Transform>(scene.findEntity(parent.id()));
    const auto& childTransform = scene.editor().read<Engine::Transform>(scene.findEntity(child.id()));
    const Engine::Transform rebuilt{.rotation = childTransform.worldRotation()};
    const glm::mat4 expected = parentTransform.matrix().native() *
                               Engine::Transform{.rotation = {0.0F, 30.0F, 0.0F}}.matrix().native();
    const glm::mat4 actual = rebuilt.matrix().native();
    for (int column = 0; column < 3; ++column)
        for (int row = 0; row < 3; ++row)
            EXPECT_NEAR(actual[column][row], expected[column][row], 1.0e-4F) << column << "," << row;
}

TEST(CharacterController, IsHitByRaycastsAndCanBeExcludedAsShooter) {
    Engine::Scene scene;
    const Engine::Actor player = scene.createActor("Player");
    player.setPosition({5.0F, -0.9F, 0.0F});
    addCharacter(scene, player, Engine::CharacterControllerComponent{.gravityScale = 0.0F});
    const auto hit = scene.physics().raycast({}, {1.0F, 0.0F, 0.0F}, 10.0F);
    ASSERT_TRUE(hit);
    EXPECT_EQ(hit->actor.id(), player.id());
    // PhysX shrinks the CCT's query proxy to 80 % of the capsule (scaleCoeff).
    EXPECT_NEAR(hit->point.x(), 5.0F - 0.35F * 0.8F, 0.02F);
    EXPECT_FALSE(scene.physics().shootRay({5.0F, 0.0F, 0.0F}, {1.0F, 0.0F, 0.0F}, 10.0F, player.id()));
}

TEST(CharacterController, RoundTripsThroughSceneSerializer) {
    Engine::Scene scene;
    const Engine::Actor player = scene.createActor("Player");
    addCharacter(scene, player,
                 Engine::CharacterControllerComponent{.radius = 0.4F, .height = 1.85F, .crouchHeight = 1.1F,
                                                      .stepOffset = 0.35F, .slopeLimit = 45.0F, .skinWidth = 0.03F,
                                                      .pushForce = 100.0F, .gravityScale = 1.5F});
    std::ostringstream saved;
    Engine::SceneSerializer::save(scene, saved);
    Engine::Scene loaded;
    std::istringstream input{saved.str()};
    Engine::SceneSerializer::load(loaded, input);
    const auto loadedPlayer = loaded.findActor("Player");
    ASSERT_TRUE(loadedPlayer.valid());
    const auto& character =
        loaded.editor().read<Engine::CharacterControllerComponent>(loaded.findEntity(loadedPlayer.id()));
    EXPECT_FLOAT_EQ(character.radius, 0.4F);
    EXPECT_FLOAT_EQ(character.height, 1.85F);
    EXPECT_FLOAT_EQ(character.crouchHeight, 1.1F);
    EXPECT_FLOAT_EQ(character.stepOffset, 0.35F);
    EXPECT_FLOAT_EQ(character.slopeLimit, 45.0F);
    EXPECT_FLOAT_EQ(character.skinWidth, 0.03F);
    EXPECT_FLOAT_EQ(character.pushForce, 100.0F);
    EXPECT_FLOAT_EQ(character.gravityScale, 1.5F);
}

TEST(PhysXPhysics, PipelinedSimulationMatchesSynchronousStepsOneUpdateLater) {
    const auto makeScene = [](Engine::Scene& scene) {
        const Engine::Actor ground = scene.createActor("Ground");
        ground.addBoxCollider({5.0F, 0.5F, 5.0F});
        const Engine::Actor box = scene.createActor("Box");
        box.setPosition({0.0F, 3.0F, 0.0F});
        box.addBoxCollider({0.5F, 0.5F, 0.5F});
        box.addRigidbody();
        return box;
    };
    Engine::Scene synchronousScene;
    const Engine::Actor synchronousBox = makeScene(synchronousScene);
    Engine::Scene pipelinedScene;
    const Engine::Actor pipelinedBox = makeScene(pipelinedScene);

    Engine::PhysicsSystem synchronous;
    Engine::PhysicsSystem pipelined;
    pipelined.setPipelinedSimulation(true);
    for (int step = 0; step < 30; ++step) {
        synchronous.update(synchronousScene, 1.0F / 60.0F);
        pipelined.update(pipelinedScene, 1.0F / 60.0F);
    }
    // The 30th pipelined step is still in flight: the ECS holds step 29.
    EXPECT_GT(pipelinedBox.position().y(), synchronousBox.position().y());
    pipelined.synchronize(pipelinedScene);
    EXPECT_NEAR(pipelinedBox.position().y(), synchronousBox.position().y(), 1.0e-5F);

    // A query completes the in-flight step before touching the scene.
    pipelined.update(pipelinedScene, 1.0F / 60.0F);
    synchronous.update(synchronousScene, 1.0F / 60.0F);
    EXPECT_TRUE(pipelined.raycast(pipelinedScene, {0.0F, 10.0F, 0.0F}, {0.0F, -1.0F, 0.0F}, 20.0F));
    EXPECT_NEAR(pipelinedBox.position().y(), synchronousBox.position().y(), 1.0e-5F);
}

TEST(PhysXPhysics, TriggerDoesNotStopDynamicBody) {
    Engine::Scene scene;
    const Engine::Actor trigger = scene.createActor("Trigger");
    trigger.addBoxCollider({5.0F, 0.25F, 5.0F});
    trigger.setColliderTrigger(true);

    const Engine::Actor sphere = scene.createActor("Sphere");
    sphere.setPosition({0.0F, 2.0F, 0.0F});
    sphere.addSphereCollider(0.5F);
    sphere.addRigidbody();

    Engine::PhysicsSystem physics;
    for (int step = 0; step < 90; ++step)
        physics.update(scene, 1.0F / 60.0F);

    EXPECT_LT(sphere.position().y(), -2.0F);
}

TEST(PhysXPhysics, DynamicSphereRestsOnTerrainMesh) {
    Engine::Scene scene;
    static_cast<void>(scene.createTerrain("Terrain", Engine::TerrainComponent{33, 100.0F, 100.0F, -10.0F, 10.0F}));

    const Engine::Actor sphere = scene.createActor("Sphere");
    sphere.setPosition({0.0F, 3.0F, 0.0F});
    sphere.addSphereCollider(0.5F);
    sphere.addRigidbody();

    Engine::PhysicsSystem physics;
    for (int step = 0; step < 240; ++step)
        physics.update(scene, 1.0F / 60.0F);

    EXPECT_NEAR(sphere.position().y(), 0.5F, 0.03F);
    EXPECT_LT(sphere.velocity().length(), 0.05F);
}

TEST(PhysXPhysics, RaycastReturnsPhysXHitDataAndActor) {
    Engine::Scene scene;
    const Engine::Actor target = scene.createActor("Ray target");
    target.setPosition({0.0F, 1.0F, 0.0F});
    target.addBoxCollider({1.0F, 1.0F, 1.0F});

    const auto hit = scene.physics().raycast({0.0F, 5.0F, 0.0F}, {0.0F, -1.0F, 0.0F}, 10.0F);

    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->actor.name(), "Ray target");
    EXPECT_NEAR(hit->distance, 3.0F, 1.0e-4F);
    EXPECT_NEAR(hit->point.y(), 2.0F, 1.0e-4F);
    EXPECT_NEAR(hit->normal.y(), 1.0F, 1.0e-4F);
}

TEST(PhysXPhysics, RaycastRejectsInvalidQueriesAndNormalizesDirection) {
    Engine::Scene scene;
    Engine::PhysicsSystem physics;
    EXPECT_FALSE(physics.raycast(scene, {}, {}, 10.0F).has_value());
    EXPECT_FALSE(physics.raycast(scene, {}, {0.0F, -1.0F, 0.0F}, 0.0F).has_value());
    EXPECT_FALSE(physics.raycast(scene, {}, {0.0F, -1.0F, 0.0F}, -1.0F).has_value());

    const auto target = scene.createActor("Ray target");
    target.setPosition({0.0F, 1.0F, 0.0F});
    target.addBoxCollider({1.0F, 1.0F, 1.0F});
    const auto hit = physics.raycast(scene, {0.0F, 5.0F, 0.0F}, {0.0F, -2.0F, 0.0F}, 10.0F);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->actor.id(), target.id());
    EXPECT_NEAR(hit->distance, 3.0F, 1.0e-4F);

    Engine::Scene emptyScene;
    EXPECT_FALSE(physics.raycast(emptyScene, {}, {1.0F, 0.0F, 0.0F}, 10.0F).has_value());
}

TEST(PhysXPhysics, SphereTramplesAndGrassGraduallyRecovers) {
    Engine::Scene scene;
    const Engine::Actor terrain = scene.createTerrain("Terrain", Engine::TerrainComponent{5, 4.0F, 4.0F, -1.0F, 1.0F});
    Engine::TerrainGrassComponent grass;
    grass.instances.push_back({.position = {0.0F, 0.0F, 0.0F}});
    scene.editor().add<Engine::TerrainGrassComponent>(scene.findEntity(terrain.id()), grass);

    const Engine::Actor sphere = scene.createActor("Trampling sphere");
    sphere.setPosition({0.0F, 0.5F, 0.0F});
    sphere.addSphereCollider(0.5F);
    sphere.addRigidbody();
    sphere.setVelocity({5.0F, 0.0F, 0.0F});

    Engine::PhysicsSystem physics;
    physics.update(scene, 1.0F / 60.0F);
    const auto entity = scene.findEntity(terrain.id());
    const float trampled = scene.editor().read<Engine::TerrainGrassComponent>(entity).instances.front().trampled;
    EXPECT_GT(trampled, 0.5F);
    EXPECT_LT(sphere.velocity().x(), 5.0F);

    sphere.setPosition({10.0F, 0.5F, 0.0F});
    physics.update(scene, 1.0F / 60.0F);
    EXPECT_LT(scene.editor().read<Engine::TerrainGrassComponent>(entity).instances.front().trampled, trampled);
}

TEST(Prefab, CubePreservesRenderSettingsWhenInstantiatedInScene) {
    Engine::PBRMaterial material;
    material.metallic = 0.7F;
    material.roughness = 0.2F;
    auto prefab = Engine::Prefab::cube(material);
    prefab.setCastShadow(false);
    prefab.setCullingBatch(9);
    ASSERT_NE(prefab.mesh(), nullptr);
    EXPECT_EQ(prefab.mesh()->vertices.size(), 24u);
    EXPECT_EQ(prefab.mesh()->indices.size(), 36u);

    Engine::Scene scene;
    const auto actor = scene.createPrefab("Prefab cube", prefab);
    ASSERT_TRUE(actor.valid());
    EXPECT_EQ(actor.name(), "Prefab cube");
    const auto entity = scene.findEntity(actor.id());
    ASSERT_NE(entity, Engine::NullEntity);
    const auto& renderer = scene.editor().read<Engine::MeshRendererComponent>(entity);
    EXPECT_EQ(renderer.mesh.source(), prefab.mesh());
    EXPECT_FLOAT_EQ(renderer.material.pbr.metallic, 0.7F);
    EXPECT_FLOAT_EQ(renderer.material.pbr.roughness, 0.2F);
    EXPECT_FALSE(renderer.castShadow);
    EXPECT_EQ(renderer.cullingBatch, 9u);
}

TEST(Scene, MaintainsUniqueNamesAndFreshIdentityAcrossDuplication) {
    Engine::Scene scene;
    const auto first = scene.createActor("Player");
    auto second = scene.createActor("Player");
    ASSERT_TRUE(first.valid());
    ASSERT_TRUE(second.valid());
    EXPECT_EQ(first.name(), "Player");
    EXPECT_EQ(second.name(), "Player 2");

    second.setName("Enemy");
    EXPECT_EQ(second.name(), "Enemy");
    EXPECT_TRUE(scene.findActor("Player").valid());
    EXPECT_TRUE(scene.findActor("Enemy").valid());

    const auto firstEntity = scene.findEntity(first.id());
    const auto originalUuid = scene.editor().read<Engine::UUIDComponent>(firstEntity).value;
    const auto copy = scene.duplicate(first);
    ASSERT_TRUE(copy.valid());
    EXPECT_EQ(copy.name(), "Player 2");
    const auto copyEntity = scene.findEntity(copy.id());
    EXPECT_NE(scene.editor().read<Engine::UUIDComponent>(copyEntity).value, originalUuid);

    second.destroy();
    EXPECT_FALSE(second.valid());
    EXPECT_FALSE(scene.findActor("Enemy").valid());
    EXPECT_TRUE(first.valid());
    EXPECT_TRUE(copy.valid());
}

TEST(Scene, FindsActorsByStableIdAndGameplayTag) {
    Engine::Scene scene;
    const auto player = scene.createActor("Player actor");
    const auto firstEnemy = scene.createActor("Enemy A");
    const auto secondEnemy = scene.createActor("Enemy B");

    player.setTag("Player");
    firstEnemy.setTag("Enemy");
    secondEnemy.setTag("Enemy");

    EXPECT_TRUE(player.hasTag("Player"));
    EXPECT_FALSE(player.hasTag("Enemy"));
    EXPECT_EQ(scene.findActor(player.id()).id(), player.id());
    EXPECT_EQ(scene.findByTag("Player").id(), player.id());
    const auto enemies = scene.findAllByTag("Enemy");
    ASSERT_EQ(enemies.size(), 2U);
    EXPECT_EQ(enemies[0].id(), firstEnemy.id());
    EXPECT_EQ(enemies[1].id(), secondEnemy.id());
    EXPECT_FALSE(scene.findByTag("Missing").valid());
}

TEST(Scene, KeepsExactlyOneMainDirectionalLightWithoutDisablingOthers) {
    Engine::Scene scene;
    Engine::LightComponent firstLight;
    firstLight.mainLight = true;
    const auto first = scene.createLightActor("Sun A", firstLight);
    const auto second = scene.createLightActor("Sun B");
    const auto firstEntity = scene.findEntity(first.id());
    const auto secondEntity = scene.findEntity(second.id());
    auto editor = scene.editor();
    EXPECT_TRUE(editor.read<Engine::LightComponent>(firstEntity).enabled);
    EXPECT_FALSE(editor.read<Engine::LightComponent>(secondEntity).mainLight);
    EXPECT_TRUE(editor.read<Engine::LightComponent>(secondEntity).enabled);
    EXPECT_TRUE(editor.read<Engine::LightComponent>(firstEntity).mainLight);

    scene.setActiveDirectionalLight(firstEntity);
    EXPECT_EQ(scene.activeDirectionalLight().id(), first.id());
    EXPECT_TRUE(editor.read<Engine::LightComponent>(firstEntity).enabled);
    EXPECT_TRUE(editor.read<Engine::LightComponent>(firstEntity).mainLight);
    EXPECT_TRUE(editor.read<Engine::LightComponent>(secondEntity).enabled);
    EXPECT_FALSE(editor.read<Engine::LightComponent>(secondEntity).mainLight);

    first.setLightEnabled(false);
    EXPECT_FALSE(scene.activeDirectionalLight().valid());
    scene.setActiveDirectionalLight(secondEntity);
    EXPECT_EQ(scene.activeDirectionalLight().id(), second.id());

    Engine::LightComponent pointLight;
    pointLight.type = Engine::LightType::Point;
    const auto point = scene.createLightActor("Point", pointLight);
    EXPECT_THROW(scene.setActiveDirectionalLight(scene.findEntity(point.id())), std::invalid_argument);
    EXPECT_THROW(scene.setActiveDirectionalLight(Engine::NullEntity), std::invalid_argument);
}

TEST(Scene, ChildrenSurviveReloadingTheSameSnapshot) {
    Engine::Scene scene;
    const auto player = scene.createActor("Player");
    const auto camera = scene.createCamera("PlayerCamera");
    camera.setParent(player, Engine::ParentMode::KeepLocal);
    ASSERT_EQ(player.children().size(), 1U);
    std::ostringstream snapshot;
    Engine::SceneSerializer::save(scene, snapshot);
    // Play mode reloads the same snapshot every time it starts and stops.
    for (int reload = 0; reload < 3; ++reload) {
        std::istringstream input{snapshot.str()};
        Engine::SceneSerializer::load(scene, input);
        const auto reloadedPlayer = scene.findActor("Player");
        ASSERT_TRUE(reloadedPlayer.valid());
        ASSERT_EQ(reloadedPlayer.children().size(), 1U) << "reload " << reload;
        EXPECT_EQ(reloadedPlayer.children().front().id(), scene.findActor("PlayerCamera").id());
    }
}

TEST(Scene, RetainsTheLastPrimaryCameraWhenDestroyed) {
    Engine::Scene scene;
    auto first = scene.createCameraActor("Main camera");
    ASSERT_TRUE(first.valid());
    first.destroy();
    EXPECT_FALSE(first.valid());
    EXPECT_TRUE(scene.findActor("Main camera").valid());

    const auto second = scene.createCameraActor("Backup camera");
    ASSERT_TRUE(second.valid());
    auto retainedFirst = scene.findActor("Main camera");
    retainedFirst.destroy();
    EXPECT_FALSE(retainedFirst.valid());
    EXPECT_TRUE(second.valid());
    EXPECT_FALSE(scene.findActor("Main camera").valid());
}

// Leaving Play Mode reloads the editor snapshot. While a live scene still
// holds a mesh asset, the snapshot must share its renderer resource, so the
// GPU geometry and textures keyed to it survive; a re-cooked file must not.
TEST(SceneSerializer, SnapshotReloadSharesLiveMeshAssetResourceUntilFileChanges) {
    const auto meshPath = std::filesystem::temp_directory_path() / "gameengine-live-mesh-asset-test.gmesh";
    std::error_code error;
    std::filesystem::remove(meshPath, error);

    Engine::Scene authoring;
    const auto cube = authoring.createCube("Cube", Engine::PBRMaterial{});
    const auto cubeEntity = authoring.findEntity(cube.id());
    const auto cubeSource = authoring.editor().read<Engine::MeshRendererComponent>(cubeEntity).mesh.source();
    ASSERT_NE(cubeSource, nullptr);
    ASSERT_TRUE(Engine::Assets::save_gmesh(meshPath, *cubeSource));
    const auto asset = Engine::Assets::load_gmesh(meshPath);
    ASSERT_NE(asset, nullptr);

    Engine::Scene editor;
    const auto actor = editor.createCube("Asset cube", Engine::PBRMaterial{});
    const auto entity = editor.findEntity(actor.id());
    editor.editor().patch<Engine::MeshRendererComponent>(entity, [&](auto& renderer) { renderer.mesh = asset; });
    std::ostringstream saved;
    Engine::SceneSerializer::save(editor, saved);
    const std::string snapshot = saved.str();
    ASSERT_NE(snapshot.find("MESH_ASSET"), std::string::npos);

    const auto loadResource = [&](Engine::Scene& scene) {
        std::istringstream input{snapshot};
        Engine::SceneSerializer::load(scene, input);
        const auto restored = scene.findEntity(scene.findActor("Asset cube").id());
        return scene.editor().read<Engine::MeshRendererComponent>(restored).mesh.resource();
    };
    Engine::Scene first;
    const auto firstResource = loadResource(first);
    ASSERT_NE(firstResource, nullptr);
    EXPECT_EQ(firstResource->sourcePath, meshPath);

    Engine::Scene second;
    EXPECT_EQ(loadResource(second), firstResource);

    // Re-cooking the asset changes its stamp: decode a new resource.
    std::filesystem::last_write_time(meshPath,
                                     std::filesystem::last_write_time(meshPath) + std::chrono::seconds{5});
    Engine::Scene third;
    const auto thirdResource = loadResource(third);
    ASSERT_NE(thirdResource, nullptr);
    EXPECT_NE(thirdResource, firstResource);
    EXPECT_NE(thirdResource->textureIdentity, firstResource->textureIdentity);
    std::filesystem::remove(meshPath, error);
}

// Mesh assets inside the project are stored relative to its asset root, so
// a moved project folder or an exported game (another machine) still finds
// them; the root comes from the GamEngine.project above the scene file.
TEST(SceneSerializer, StoresProjectMeshAssetsRelativeToTheAssetRoot) {
    const auto base = std::filesystem::temp_directory_path() / "gameengine-relative-mesh-test";
    std::error_code error;
    std::filesystem::remove_all(base, error);
    const auto project = base / "Original";
    std::filesystem::create_directories(project / "Assets" / "Models");
    std::filesystem::create_directories(project / "Assets" / "Scenes");
    std::ofstream{project / "GamEngine.project"}
        << "name = Relative\nasset_root = Assets\nstartup_scene = Assets/Scenes/Main.scene\n";

    Engine::Scene authoring;
    const auto cube = authoring.createCube("Cube", Engine::PBRMaterial{});
    const auto source =
        authoring.editor().read<Engine::MeshRendererComponent>(authoring.findEntity(cube.id())).mesh.source();
    ASSERT_NE(source, nullptr);
    const auto meshPath = project / "Assets" / "Models" / "Cube.gmesh";
    ASSERT_TRUE(Engine::Assets::save_gmesh(meshPath, *source));

    Engine::Scene scene;
    const auto actor = scene.createCube("Asset cube", Engine::PBRMaterial{});
    const auto asset = Engine::Assets::load_gmesh(meshPath);
    ASSERT_NE(asset, nullptr);
    scene.editor().patch<Engine::MeshRendererComponent>(scene.findEntity(actor.id()),
                                                        [&](auto& renderer) { renderer.mesh = asset; });
    const auto scenePath = project / "Assets" / "Scenes" / "Main.scene";
    ASSERT_NO_THROW(scene.save(scenePath));
    std::ifstream written{scenePath};
    const std::string text{std::istreambuf_iterator<char>{written}, {}};
    EXPECT_NE(text.find("MESH_ASSET 0 \"Models/Cube.gmesh\""), std::string::npos) << text;
    EXPECT_EQ(text.find(base.generic_string()), std::string::npos);

    // Move the whole project: the scene still resolves its mesh.
    const auto moved = base / "Moved";
    std::filesystem::rename(project, moved);
    Engine::Scene loaded;
    ASSERT_NO_THROW(loaded.load(moved / "Assets" / "Scenes" / "Main.scene"));
    const auto restored = loaded.findEntity(loaded.findActor("Asset cube").id());
    const auto resource = loaded.editor().read<Engine::MeshRendererComponent>(restored).mesh.resource();
    ASSERT_NE(resource, nullptr);
    EXPECT_EQ(resource->sourcePath, (moved / "Assets" / "Models" / "Cube.gmesh").lexically_normal());
    EXPECT_GT(resource->metadata.vertexCount, 0U);
    std::filesystem::remove_all(base, error);
}

// A scene naming a .gmesh that is missing (deleted, or failed to load once)
// still loads, and saving it must keep the MESH_ASSET reference: writing the
// placeholder as an empty inline MESH would lose the asset for good.
TEST(SceneSerializer, KeepsMissingMeshAssetReferenceWhenResaved) {
    const auto base = std::filesystem::temp_directory_path() / "gameengine-missing-mesh-test";
    std::error_code error;
    std::filesystem::remove_all(base, error);
    std::filesystem::create_directories(base / "Assets" / "Models");
    std::filesystem::create_directories(base / "Assets" / "Scenes");
    std::ofstream{base / "GamEngine.project"}
        << "name = Missing\nasset_root = Assets\nstartup_scene = Assets/Scenes/Main.scene\n";

    Engine::Scene authoring;
    const auto cube = authoring.createCube("Cube", Engine::PBRMaterial{});
    const auto source =
        authoring.editor().read<Engine::MeshRendererComponent>(authoring.findEntity(cube.id())).mesh.source();
    ASSERT_NE(source, nullptr);
    const auto meshPath = base / "Assets" / "Models" / "Missing.gmesh";
    ASSERT_TRUE(Engine::Assets::save_gmesh(meshPath, *source));

    Engine::Scene scene;
    const auto actor = scene.createCube("Asset cube", Engine::PBRMaterial{});
    const auto asset = Engine::Assets::load_gmesh(meshPath);
    ASSERT_NE(asset, nullptr);
    scene.editor().patch<Engine::MeshRendererComponent>(scene.findEntity(actor.id()),
                                                        [&](auto& renderer) { renderer.mesh = asset; });
    const auto scenePath = base / "Assets" / "Scenes" / "Main.scene";
    ASSERT_NO_THROW(scene.save(scenePath));
    const std::string assetLine = "MESH_ASSET 0 \"Models/Missing.gmesh\"";
    const auto readText = [&] {
        std::ifstream written{scenePath};
        return std::string{std::istreambuf_iterator<char>{written}, {}};
    };
    ASSERT_NE(readText().find(assetLine), std::string::npos);

    // The asset disappears; the scene still loads and keeps the reference.
    std::filesystem::remove(meshPath);
    Engine::Scene loaded;
    ASSERT_NO_THROW(loaded.load(scenePath));
    const auto restored = loaded.findEntity(loaded.findActor("Asset cube").id());
    const auto resource = loaded.editor().read<Engine::MeshRendererComponent>(restored).mesh.resource();
    ASSERT_NE(resource, nullptr);
    EXPECT_EQ(resource->sourcePath, meshPath.lexically_normal());
    EXPECT_EQ(resource->metadata.vertexCount, 0U);

    ASSERT_NO_THROW(loaded.save(scenePath));
    const std::string resaved = readText();
    EXPECT_NE(resaved.find(assetLine), std::string::npos) << resaved;
    EXPECT_EQ(resaved.find("MESH 0 0 0"), std::string::npos) << resaved;
    std::filesystem::remove_all(base, error);
}

TEST(SceneSerializer, RoundTripsCubeActorTransformAndMaterial) {
    const auto path = std::filesystem::temp_directory_path() / "gameengine-scene-roundtrip-test.scene";
    std::error_code error;
    std::filesystem::remove(path, error);

    Engine::PBRMaterial material;
    material.metallic = 0.6F;
    material.roughness = 0.3F;
    material.alphaMode = Engine::AlphaMode::Blend;
    Engine::Scene source;
    const auto actor = source.createCube("Serialized cube", material);
    actor.setPosition({1.0F, 2.0F, 3.0F});
    actor.setRotation({10.0F, 20.0F, 30.0F});
    actor.setScale({2.0F, 3.0F, 4.0F});
    source.editor().patch<Engine::MeshRendererComponent>(source.findEntity(actor.id()), [](auto& renderer) {
        renderer.material.shaderSource = Engine::MaterialShaderSource::ShaderGraph;
        renderer.material.shaderGraphAsset = "Shaders/AnimatedSphere.shadergraph";
        renderer.material.shaderProgram = 42;
        renderer.material.shaderProgramSpirv = "Library/ShaderGraphs/generated_42.spv";
    });
    ASSERT_NO_THROW(source.save(path));
    ASSERT_TRUE(std::filesystem::exists(path));

    Engine::Scene loaded;
    ASSERT_NO_THROW(loaded.load(path));
    std::filesystem::remove(path, error);
    const auto restored = loaded.findActor("Serialized cube");
    ASSERT_TRUE(restored.valid());
    EXPECT_FLOAT_EQ(restored.position().x(), 1.0F);
    EXPECT_FLOAT_EQ(restored.position().y(), 2.0F);
    EXPECT_FLOAT_EQ(restored.rotation().z(), 30.0F);
    EXPECT_FLOAT_EQ(restored.scale().y(), 3.0F);
    const auto entity = loaded.findEntity(restored.id());
    const auto& renderer = loaded.editor().read<Engine::MeshRendererComponent>(entity);
    ASSERT_TRUE(renderer.hasMesh());
    EXPECT_FLOAT_EQ(renderer.material.pbr.metallic, 0.6F);
    EXPECT_FLOAT_EQ(renderer.material.pbr.roughness, 0.3F);
    EXPECT_EQ(renderer.material.pbr.alphaMode, Engine::AlphaMode::Blend);
    EXPECT_EQ(renderer.material.shaderSource, Engine::MaterialShaderSource::ShaderGraph);
    EXPECT_EQ(renderer.material.shaderGraphAsset, "Shaders/AnimatedSphere.shadergraph");
    EXPECT_EQ(renderer.material.shaderProgram, 0U);
    EXPECT_TRUE(renderer.material.shaderProgramSpirv.empty());
}

namespace {
// A material's default tail as SceneSerializer writes it after the
// displacement scale/offset: the glass block (transmission, IOR, thickness,
// attenuation colour and distance, dirt, three textures and three UV
// transforms, versions 29-33 and 35+) and the specular factor (36+).
const std::string DefaultGlassFields = " 0 1.5 0 1 1 1 1 0 0 -1 -1 -1"
                                       " 0 0 0 1 1 0 0 0 0 1 1 0 0 0 0 1 1 0";
const std::string DefaultSpecularField = " 1";

std::string sceneWithMaterialTail(const std::string& header, const std::string& glassFields) {
    Engine::Scene source;
    const auto actor = source.createCube("Glass migration");
    source.editor().patch<Engine::MeshRendererComponent>(source.findEntity(actor.id()), [](auto& renderer) {
        renderer.material.pbr.displacementScale = 0.25F;
        renderer.material.pbr.displacementOffset = 0.375F;
    });
    std::ostringstream currentFormat;
    Engine::SceneSerializer::save(source, currentFormat);
    std::string text = currentFormat.str();
    const auto currentHeader = "GAMENGINE_SCENE " + std::to_string(Engine::SceneSerializer::FormatVersion);
    EXPECT_TRUE(text.starts_with(currentHeader + "\n"));
    text.replace(0, currentHeader.size(), header);
    const std::string current = " 0.25 0.375" + DefaultGlassFields + DefaultSpecularField;
    std::size_t replaced = 0;
    for (auto position = text.find(current); position != std::string::npos;
         position = text.find(current, position + 1)) {
        text.replace(position, current.size(), " 0.25 0.375" + glassFields);
        ++replaced;
    }
    EXPECT_GT(replaced, 0U);
    return text;
}
} // namespace

TEST(SceneSerializer, LoadsVersion30GlassMaterialAndResavesAsCurrentVersion) {
    const std::string glassFields = " 0.9 1.45 0.01 0.8 0.9 0.85 1 0.1 0.05 -1 -1 -1"
                                    " 0 0 0 1 1 0 1 0.5 0.25 2 2 0 0 0 0 1 1 0";
    Engine::Scene loaded;
    std::istringstream input{sceneWithMaterialTail("GAMENGINE_SCENE 30", glassFields)};
    ASSERT_NO_THROW(Engine::SceneSerializer::load(loaded, input));
    const auto restored = loaded.findActor("Glass migration");
    ASSERT_TRUE(restored.valid());
    const auto& pbr = loaded.editor().read<Engine::MeshRendererComponent>(loaded.findEntity(restored.id())).material.pbr;
    EXPECT_FLOAT_EQ(pbr.displacementOffset, 0.375F);
    EXPECT_FLOAT_EQ(pbr.transmission, 0.9F);
    EXPECT_FLOAT_EQ(pbr.ior, 1.45F);
    EXPECT_FLOAT_EQ(pbr.thickness, 0.01F);
    EXPECT_FLOAT_EQ(pbr.attenuationColor.g(), 0.9F);
    EXPECT_FLOAT_EQ(pbr.attenuationDistance, 0.1F);
    EXPECT_FLOAT_EQ(pbr.dirtIntensity, 0.05F);
    EXPECT_EQ(pbr.glassTextureTransforms[1].texCoord, 1U);
    EXPECT_FLOAT_EQ(pbr.glassTextureTransforms[1].scaleX, 2.0F);
    EXPECT_TRUE(Engine::usesGlass(pbr));

    std::ostringstream migrated;
    ASSERT_NO_THROW(Engine::SceneSerializer::save(loaded, migrated));
    const auto currentHeader = "GAMENGINE_SCENE " + std::to_string(Engine::SceneSerializer::FormatVersion);
    EXPECT_TRUE(migrated.str().starts_with(currentHeader + "\n"));
    Engine::Scene reloaded;
    std::istringstream again{migrated.str()};
    ASSERT_NO_THROW(Engine::SceneSerializer::load(reloaded, again));
    const auto& roundTrip =
        reloaded.editor()
            .read<Engine::MeshRendererComponent>(reloaded.findEntity(reloaded.findActor("Glass migration").id()))
            .material.pbr;
    EXPECT_FLOAT_EQ(roundTrip.transmission, 0.9F);
    EXPECT_FLOAT_EQ(roundTrip.attenuationDistance, 0.1F);
}

TEST(SceneSerializer, LoadsVersion34MaterialWithoutGlassFields) {
    Engine::Scene loaded;
    std::istringstream input{sceneWithMaterialTail("GAMENGINE_SCENE 34", "")};
    ASSERT_NO_THROW(Engine::SceneSerializer::load(loaded, input));
    const auto restored = loaded.findActor("Glass migration");
    ASSERT_TRUE(restored.valid());
    const auto& pbr = loaded.editor().read<Engine::MeshRendererComponent>(loaded.findEntity(restored.id())).material.pbr;
    EXPECT_FLOAT_EQ(pbr.displacementOffset, 0.375F);
    EXPECT_FLOAT_EQ(pbr.transmission, 0.0F);
    EXPECT_FALSE(Engine::usesGlass(pbr));
}

TEST(SceneSerializer, LoadsVersion35GlassAndPersistsReflectivity) {
    Engine::Scene loaded;
    std::istringstream input{sceneWithMaterialTail("GAMENGINE_SCENE 35",
                                                   " 1 1.5 0.005 1 1 1 1 0 0 -1 -1 -1"
                                                   " 0 0 0 1 1 0 0 0 0 1 1 0 0 0 0 1 1 0")};
    ASSERT_NO_THROW(Engine::SceneSerializer::load(loaded, input));
    const auto entity = loaded.findEntity(loaded.findActor("Glass migration").id());
    EXPECT_FLOAT_EQ(loaded.editor().read<Engine::MeshRendererComponent>(entity).material.pbr.specular, 1.0F);
    loaded.editor().patch<Engine::MeshRendererComponent>(entity,
                                                         [](auto& renderer) { renderer.material.pbr.specular = 2.5F; });
    std::ostringstream saved;
    ASSERT_NO_THROW(Engine::SceneSerializer::save(loaded, saved));
    Engine::Scene reloaded;
    std::istringstream again{saved.str()};
    ASSERT_NO_THROW(Engine::SceneSerializer::load(reloaded, again));
    const auto& pbr =
        reloaded.editor()
            .read<Engine::MeshRendererComponent>(reloaded.findEntity(reloaded.findActor("Glass migration").id()))
            .material.pbr;
    EXPECT_FLOAT_EQ(pbr.specular, 2.5F);
    EXPECT_FLOAT_EQ(pbr.transmission, 1.0F);
}

TEST(SceneSerializer, PersistsLightProfiles) {
    Engine::Scene source;
    Engine::LightComponent light;
    light.type = Engine::LightType::Point;
    light.profile = Engine::LightProfile::Ies;
    light.iesProfile = "Lights/wall sconce.ies";
    static_cast<void>(source.createLight("Profiled lamp", light));
    std::ostringstream saved;
    ASSERT_NO_THROW(Engine::SceneSerializer::save(source, saved));
    Engine::Scene loaded;
    std::istringstream input{saved.str()};
    ASSERT_NO_THROW(Engine::SceneSerializer::load(loaded, input));
    const auto& restored =
        loaded.editor().read<Engine::LightComponent>(loaded.findEntity(loaded.findActor("Profiled lamp").id()));
    EXPECT_EQ(restored.profile, Engine::LightProfile::Ies);
    EXPECT_EQ(restored.iesProfile, std::filesystem::path{"Lights/wall sconce.ies"});
}

TEST(SceneSerializer, RejectsInvalidGlassMaterial) {
    Engine::Scene loaded;
    std::istringstream input{sceneWithMaterialTail(
        "GAMENGINE_SCENE " + std::to_string(Engine::SceneSerializer::FormatVersion),
        " 1.5 1.5 0 1 1 1 1 0 0 -1 -1 -1 0 0 0 1 1 0 0 0 0 1 1 0 0 0 0 1 1 0 1")};
    EXPECT_THROW(Engine::SceneSerializer::load(loaded, input), std::runtime_error);
}

TEST(SceneSerializer, PreservesShaderGraphSourceWithoutAsset) {
    const auto path = std::filesystem::temp_directory_path() / "gameengine-shader-graph-source-test.scene";
    std::error_code error;
    std::filesystem::remove(path, error);

    Engine::Scene source;
    const auto actor = source.createCube("Unassigned Shader Graph");
    source.editor().patch<Engine::MeshRendererComponent>(source.findEntity(actor.id()), [](auto& renderer) {
        renderer.material.shaderSource = Engine::MaterialShaderSource::ShaderGraph;
    });
    ASSERT_NO_THROW(source.save(path));

    Engine::Scene loaded;
    ASSERT_NO_THROW(loaded.load(path));
    std::filesystem::remove(path, error);
    const auto restored = loaded.findActor("Unassigned Shader Graph");
    ASSERT_TRUE(restored.valid());
    const auto entity = loaded.findEntity(restored.id());
    const auto& renderer = loaded.editor().read<Engine::MeshRendererComponent>(entity);
    EXPECT_EQ(renderer.material.shaderSource, Engine::MaterialShaderSource::ShaderGraph);
    EXPECT_TRUE(renderer.material.shaderGraphAsset.empty());
    EXPECT_EQ(renderer.material.shaderProgram, 0U);
}

TEST(SceneSerializer, StoresTerrainSamplesInLosslessBinarySidecar) {
    const auto path = std::filesystem::temp_directory_path() / "gameengine-terrain-sidecar-test.scene";
    const auto sidecar = std::filesystem::path{path.string() + ".terrain"};
    std::error_code error;
    std::filesystem::remove(path, error);
    std::filesystem::remove(sidecar, error);

    Engine::TerrainComponent terrain{33, 64.0F, 48.0F, -20.0F, 40.0F};
    terrain.heights[17] = 12.25F;
    terrain.colors[17] = {0.25F, 0.5F, 0.75F};
    Engine::Scene source;
    static_cast<void>(source.createTerrain("Persisted terrain", terrain));
    const auto sourceActor = source.findActor("Persisted terrain");
    ASSERT_TRUE(sourceActor.valid());
    const auto sourceEntity = source.findEntity(sourceActor.id());
    ASSERT_NE(sourceEntity, Engine::NullEntity);
    const auto& persisted = source.editor().read<Engine::TerrainComponent>(sourceEntity);
    EXPECT_FLOAT_EQ(persisted.colors[17].x(), 0.25F);
    EXPECT_FLOAT_EQ(persisted.colors[17].y(), 0.5F);
    EXPECT_FLOAT_EQ(persisted.colors[17].z(), 0.75F);
    ASSERT_NO_THROW(source.save(path));
    ASSERT_TRUE(std::filesystem::exists(sidecar));
    EXPECT_LT(std::filesystem::file_size(path), 4096U);

    Engine::Scene loaded;
    ASSERT_NO_THROW(loaded.load(path));
    const auto restoredActor = loaded.findActor("Persisted terrain");
    ASSERT_TRUE(restoredActor.valid());
    const auto entity = loaded.findEntity(restoredActor.id());
    ASSERT_NE(entity, Engine::NullEntity);
    const auto& restored = loaded.editor().read<Engine::TerrainComponent>(entity);
    EXPECT_FLOAT_EQ(restored.heights[17], 12.25F);
    EXPECT_FLOAT_EQ(restored.colors[17].x(), 0.25F);
    EXPECT_FLOAT_EQ(restored.colors[17].y(), 0.5F);
    EXPECT_FLOAT_EQ(restored.colors[17].z(), 0.75F);

    std::filesystem::remove(path, error);
    std::filesystem::remove(sidecar, error);
}

TEST(SceneSerializer, RestoresTerrainMaterialLayersAfterRegeneratingGeometry) {
    Engine::Scene source;
    const auto actor = source.createTerrain("Layered terrain");
    const auto entity = source.findEntity(actor.id());
    ASSERT_NE(entity, Engine::NullEntity);
    source.editor().patch<Engine::TerrainComponent>(entity, [](auto& terrain) {
        terrain.materialLayers[0] = Engine::Mesh::Image{.width = 1, .height = 1, .rgbaPixels = {10, 20, 30, 255}};
        terrain.materialLayers[2] = Engine::Mesh::Image{.width = 1, .height = 1, .rgbaPixels = {40, 50, 60, 255}};
    });
    const auto& terrain = source.editor().read<Engine::TerrainComponent>(entity);
    source.editor().patch<Engine::MeshRendererComponent>(entity, [&](auto& renderer) {
        auto mesh = std::make_shared<Engine::Mesh>(terrain.createMesh());
        terrain.applyMaterialLayers(*mesh, renderer.material.pbr);
        renderer.mesh = std::move(mesh);
    });

    std::stringstream serialized;
    ASSERT_NO_THROW(Engine::SceneSerializer::save(source, serialized));
    Engine::Scene loaded;
    ASSERT_NO_THROW(Engine::SceneSerializer::load(loaded, serialized));
    const auto loadedEntity = loaded.findEntity(loaded.findActor("Layered terrain").id());
    const auto& restoredTerrain = loaded.editor().read<Engine::TerrainComponent>(loadedEntity);
    const auto& renderer = loaded.editor().read<Engine::MeshRendererComponent>(loadedEntity);
    ASSERT_TRUE(restoredTerrain.materialLayers[0].has_value());
    ASSERT_TRUE(restoredTerrain.materialLayers[2].has_value());
    ASSERT_TRUE(renderer.mesh);
    const auto restoredSource = renderer.mesh.source();
    ASSERT_TRUE(restoredSource);
    ASSERT_EQ(restoredSource->images.size(), 2U);
    EXPECT_EQ(renderer.material.pbr.terrainLayerTextures[0], 0);
    EXPECT_EQ(renderer.material.pbr.terrainLayerTextures[1], -1);
    EXPECT_EQ(renderer.material.pbr.terrainLayerTextures[2], 1);
    EXPECT_EQ(restoredSource->images[1].rgbaPixels[0], 40U);
}

TEST(SceneSerializer, StoresEmbeddedImagePixelsInBinarySidecar) {
    const auto path = std::filesystem::temp_directory_path() / "gameengine-image-sidecar-test.scene";
    const auto sidecar = std::filesystem::path{path.string() + ".terrain"};
    std::error_code error;
    std::filesystem::remove(path, error);
    std::filesystem::remove(sidecar, error);

    auto mesh = std::make_shared<Engine::Mesh>();
    mesh->vertices.resize(3);
    mesh->indices = {0, 1, 2};
    mesh->images.push_back({.width = 2, .height = 1, .rgbaPixels = {1, 2, 3, 4, 250, 251, 252, 253}});
    Engine::Scene source;
    static_cast<void>(source.createMesh("Image mesh", mesh));
    ASSERT_NO_THROW(source.save(path));

    Engine::Scene loaded;
    ASSERT_NO_THROW(loaded.load(path));
    const auto actor = loaded.findActor("Image mesh");
    ASSERT_TRUE(actor.valid());
    const auto entity = loaded.findEntity(actor.id());
    const auto& renderer = loaded.editor().read<Engine::MeshRendererComponent>(entity);
    const auto restoredSource = renderer.mesh.source();
    ASSERT_TRUE(restoredSource);
    ASSERT_EQ(restoredSource->images.size(), 1U);
    EXPECT_EQ(restoredSource->images[0].rgbaPixels, mesh->images[0].rgbaPixels);

    std::filesystem::remove(path, error);
    std::filesystem::remove(sidecar, error);
}

TEST(SceneSerializer, InMemorySnapshotRoundTripsTerrainAndEmbeddedImages) {
    Engine::Scene source;
    const auto terrainActor =
        source.createTerrain("Snapshot terrain", Engine::TerrainComponent{5, 4.0F, 4.0F, -1.0F, 1.0F});
    auto mesh = std::make_shared<Engine::Mesh>();
    mesh->vertices.resize(3);
    mesh->indices = {0, 1, 2};
    mesh->images.push_back({.width = 2, .height = 1, .rgbaPixels = {1, 2, 3, 4, 250, 251, 252, 253}});
    static_cast<void>(source.createMesh("Snapshot mesh", mesh));

    const auto snapshot = Engine::SceneSerializer::saveSnapshot(source);
    ASSERT_FALSE(snapshot.scene.empty());
    ASSERT_FALSE(snapshot.data.empty());
    // Terrain samples and image pixels must use the binary sidecar instead of
    // being formatted as decimal text into the in-memory scene.
    EXPECT_EQ(snapshot.scene.find("PIXELS"), std::string::npos);
    EXPECT_NE(snapshot.scene.find("IMAGE_BIN"), std::string::npos);

    Engine::Scene loaded;
    ASSERT_NO_THROW(Engine::SceneSerializer::loadSnapshot(loaded, snapshot));
    const auto loadedTerrainEntity = loaded.findEntity(loaded.findActor("Snapshot terrain").id());
    ASSERT_NE(loadedTerrainEntity, Engine::NullEntity);
    const auto sourceEntity = source.findEntity(terrainActor.id());
    ASSERT_NE(sourceEntity, Engine::NullEntity);
    const auto& restoredTerrain = loaded.editor().read<Engine::TerrainComponent>(loadedTerrainEntity);
    const auto& sourceTerrain = source.editor().read<Engine::TerrainComponent>(sourceEntity);
    EXPECT_EQ(restoredTerrain.heights, sourceTerrain.heights);
    EXPECT_EQ(restoredTerrain.colors.size(), sourceTerrain.colors.size());

    const auto loadedMeshEntity = loaded.findEntity(loaded.findActor("Snapshot mesh").id());
    ASSERT_NE(loadedMeshEntity, Engine::NullEntity);
    const auto restoredSource = loaded.editor().read<Engine::MeshRendererComponent>(loadedMeshEntity).mesh.source();
    ASSERT_TRUE(restoredSource);
    ASSERT_EQ(restoredSource->images.size(), 1U);
    EXPECT_EQ(restoredSource->images[0].rgbaPixels, mesh->images[0].rgbaPixels);
}

TEST(SceneSerializer, RejectsInvalidFilesWithoutChangingTheScene) {
    const auto path = std::filesystem::temp_directory_path() / "gameengine-invalid-scene-test.scene";
    {
        std::ofstream file{path};
        ASSERT_TRUE(file.is_open());
        file << "this is not a GameEngine scene";
    }

    Engine::Scene scene;
    const auto actor = scene.createActor("Existing actor");
    ASSERT_TRUE(actor.valid());
    EXPECT_THROW(scene.load(path), std::runtime_error);
    std::error_code error;
    std::filesystem::remove(path, error);
    EXPECT_TRUE(scene.findActor("Existing actor").valid());
}

TEST(Scene, ManagesActorParentChildRelationships) {
    Engine::Scene scene;
    const auto parent = scene.createActor("Parent");
    const auto child = parent.createChild("Child");
    const auto grandchild = scene.createChild(child, "Grandchild");

    ASSERT_TRUE(child.parent().valid());
    EXPECT_EQ(child.parent().id(), parent.id());
    ASSERT_EQ(parent.children().size(), 1U);
    EXPECT_EQ(parent.children().front().id(), child.id());
    EXPECT_EQ(child.childCount(), 1U);
    EXPECT_EQ(grandchild.parent().id(), child.id());
    EXPECT_THROW(parent.setParent(grandchild), std::invalid_argument);

    child.clearParent();
    EXPECT_FALSE(child.parent().valid());
    EXPECT_TRUE(parent.children().empty());

    auto ownedParent = scene.createActor("Owned parent");
    const auto ownedChild = ownedParent.createChild("Owned child");
    ownedParent.destroy();
    EXPECT_FALSE(ownedChild.valid());
}

TEST(Scene, CachesWorldTransformsAcrossParentChildHierarchy) {
    Engine::Scene scene;
    const auto parent = scene.createActor("Transform parent");
    const auto child = parent.createChild("Transform child");
    parent.setPosition({10.0F, 0.0F, 0.0F});
    child.setPosition({2.0F, 3.0F, 4.0F});

    scene.updateTransforms();
    const glm::vec3 firstPosition{scene.worldMatrix(child).native()[3]};
    EXPECT_FLOAT_EQ(firstPosition.x, 12.0F);
    EXPECT_FLOAT_EQ(firstPosition.y, 3.0F);
    EXPECT_FLOAT_EQ(firstPosition.z, 4.0F);

    parent.setPosition({20.0F, 1.0F, 0.0F});
    scene.updateTransforms();
    const glm::vec3 secondPosition{scene.worldMatrix(child).native()[3]};
    EXPECT_FLOAT_EQ(secondPosition.x, 22.0F);
    EXPECT_FLOAT_EQ(secondPosition.y, 4.0F);
    EXPECT_FLOAT_EQ(secondPosition.z, 4.0F);
}

TEST(Scene, ReportsOnlyWorldTransformsAffectedByDirtyHierarchyBranch) {
    Engine::Registry registry;
    const auto parent = registry.create();
    const auto child = registry.create();
    const auto unrelated = registry.create();
    registry.add<Engine::Transform>(parent);
    registry.add<Engine::Transform>(child);
    registry.add<Engine::Transform>(unrelated);
    registry.add<Engine::UUIDComponent>(parent, Engine::UUIDComponent{1});
    registry.add<Engine::UUIDComponent>(child, Engine::UUIDComponent{2});
    registry.add<Engine::UUIDComponent>(unrelated, Engine::UUIDComponent{3});
    registry.add<Engine::ParentComponent>(child, Engine::ParentComponent{1});
    Engine::TransformSystem::updateDirty(registry);

    registry.get<Engine::Transform>(parent).position = {10.0F, 0.0F, 0.0F};
    registry.markChanged<Engine::Transform>(parent);
    Engine::TransformSystem::updateDirty(registry);

    const auto changed = Engine::TransformSystem::changedWorldTransforms(registry);
    const auto contains = [&](const Engine::Entity entity) {
        for (const Engine::Entity changedEntity : changed) {
            if (changedEntity == entity)
                return true;
        }
        return false;
    };
    EXPECT_TRUE(contains(parent));
    EXPECT_TRUE(contains(child));
    EXPECT_FALSE(contains(unrelated));
}

TEST(Actor, ExposesAndSetsWorldSpaceTransforms) {
    Engine::Scene scene;
    const auto parent = scene.createActor("World parent");
    const auto child = parent.createChild("World child");
    child.addCamera();
    child.setPrimaryCamera(true);
    EXPECT_EQ(scene.primaryCamera().id(), child.id());
    parent.setPosition({10.0F, 0.0F, 0.0F});
    parent.setRotation({0.0F, 90.0F, 0.0F});
    child.setPosition({0.0F, 0.0F, -2.0F});

    EXPECT_NEAR(child.worldPosition().x(), 8.0F, 1.0e-5F);
    EXPECT_NEAR(child.forward().x(), -1.0F, 1.0e-5F);
    EXPECT_NEAR(child.right().z(), -1.0F, 1.0e-5F);
    EXPECT_NEAR(child.up().y(), 1.0F, 1.0e-5F);

    child.setWorldPosition({2.0F, 3.0F, 4.0F});
    EXPECT_NEAR(child.worldPosition().x(), 2.0F, 1.0e-5F);
    EXPECT_NEAR(child.worldPosition().y(), 3.0F, 1.0e-5F);
    EXPECT_NEAR(child.worldPosition().z(), 4.0F, 1.0e-5F);

    child.setWorldRotation({});
    EXPECT_NEAR(child.forward().z(), -1.0F, 1.0e-5F);

    child.lookAt({2.0F, 3.0F, -6.0F});
    EXPECT_NEAR(child.forward().x(), 0.0F, 1.0e-5F);
    EXPECT_NEAR(child.forward().y(), 0.0F, 1.0e-5F);
    EXPECT_NEAR(child.forward().z(), -1.0F, 1.0e-5F);
    EXPECT_NEAR(child.worldMatrix().native()[3].x, 2.0F, 1.0e-5F);
}

TEST(SceneSerializer, RebuildsWorldTransformsWhenReplacingAnExistingRegistry) {
    Engine::Scene scene;
    const auto parent = scene.createActor("Snapshot parent");
    const auto child = parent.createChild("Snapshot child");
    parent.setPosition({10.0F, 0.0F, 0.0F});
    child.setPosition({2.0F, 0.0F, 0.0F});

    std::stringstream snapshot;
    Engine::SceneSerializer::save(scene, snapshot);
    scene.updateTransforms();

    // Simulate a Play session advancing the cached transform revision.
    parent.setPosition({100.0F, 0.0F, 0.0F});
    scene.updateTransforms();

    Engine::SceneSerializer::load(scene, snapshot);
    const auto restoredChild = scene.findActor("Snapshot child");
    ASSERT_TRUE(restoredChild.valid());
    const glm::vec3 restoredChildWorld{scene.worldMatrix(restoredChild).native()[3]};
    EXPECT_FLOAT_EQ(restoredChildWorld.x, 12.0F);
    EXPECT_FLOAT_EQ(restoredChildWorld.y, 0.0F);
    EXPECT_FLOAT_EQ(restoredChildWorld.z, 0.0F);
}

TEST(Scene, ReparentingKeepsWorldTransformByDefault) {
    Engine::Scene scene;
    const auto parent = scene.createActor("Reparent parent");
    const auto child = scene.createActor("Reparent child");
    parent.setPosition({100.0F, 0.0F, 0.0F});
    child.setPosition({10.0F, 2.0F, 3.0F});

    child.setParent(parent);
    scene.updateTransforms();
    const glm::vec3 parentedPosition{scene.worldMatrix(child).native()[3]};
    EXPECT_FLOAT_EQ(parentedPosition.x, 10.0F);
    EXPECT_FLOAT_EQ(parentedPosition.y, 2.0F);
    EXPECT_FLOAT_EQ(parentedPosition.z, 3.0F);

    child.clearParent();
    scene.updateTransforms();
    const glm::vec3 unparentedPosition{scene.worldMatrix(child).native()[3]};
    EXPECT_FLOAT_EQ(unparentedPosition.x, 10.0F);
    EXPECT_FLOAT_EQ(unparentedPosition.y, 2.0F);
    EXPECT_FLOAT_EQ(unparentedPosition.z, 3.0F);
}

TEST(Scene, ReparentingCanKeepLocalTransform) {
    Engine::Scene scene;
    const auto parent = scene.createActor("Local parent");
    const auto child = scene.createActor("Local child");
    parent.setPosition({100.0F, 0.0F, 0.0F});
    child.setPosition({10.0F, 0.0F, 0.0F});

    child.setParent(parent, Engine::ParentMode::KeepLocal);
    scene.updateTransforms();
    EXPECT_FLOAT_EQ(glm::vec3{scene.worldMatrix(child).native()[3]}.x, 110.0F);
}

TEST(Scene, DefersWorldTrsDecompositionUntilRequested) {
    Engine::Registry registry;
    const auto entity = registry.create();
    auto& local = registry.add<Engine::Transform>(entity);
    local.position = {3.0F, 4.0F, 5.0F};
    local.rotation = {0.0F, 45.0F, 0.0F};
    local.scale = {2.0F, 3.0F, 4.0F};

    Engine::TransformSystem::updateDirty(registry);
    const auto& transform = registry.get<Engine::Transform>(entity);
    EXPECT_FALSE(transform.worldTrsValid);
    EXPECT_FLOAT_EQ(transform.worldPosition().x(), 3.0F);
    EXPECT_FLOAT_EQ(transform.worldPosition().y(), 4.0F);
    EXPECT_FLOAT_EQ(transform.worldPosition().z(), 5.0F);

    const auto& scale = transform.worldScale();
    EXPECT_TRUE(transform.worldTrsValid);
    EXPECT_FLOAT_EQ(scale.x(), 2.0F);
    EXPECT_FLOAT_EQ(scale.y(), 3.0F);
    EXPECT_FLOAT_EQ(scale.z(), 4.0F);
}

TEST(SceneSerializer, RoundTripsParentRelationshipAndHierarchyOrder) {
    const auto path = std::filesystem::temp_directory_path() / "gameengine-hierarchy-roundtrip-test.scene";
    std::error_code error;
    std::filesystem::remove(path, error);
    Engine::Scene source;
    const auto parent = source.createActor("Parent");
    const auto child = source.createActor("Child");
    const auto parentEntity = source.findEntity(parent.id());
    const auto childEntity = source.findEntity(child.id());
    auto editor = source.editor();
    const auto parentUuid = editor.read<Engine::UUIDComponent>(parentEntity).value;
    editor.add<Engine::ParentComponent>(childEntity, Engine::ParentComponent{parentUuid});
    editor.add<Engine::HierarchyOrderComponent>(childEntity, Engine::HierarchyOrderComponent{7});
    ASSERT_NO_THROW(source.save(path));

    Engine::Scene loaded;
    ASSERT_NO_THROW(loaded.load(path));
    std::filesystem::remove(path, error);
    const auto loadedParent = loaded.findActor("Parent");
    const auto loadedChild = loaded.findActor("Child");
    ASSERT_TRUE(loadedParent.valid());
    ASSERT_TRUE(loadedChild.valid());
    const auto loadedParentEntity = loaded.findEntity(loadedParent.id());
    const auto loadedChildEntity = loaded.findEntity(loadedChild.id());
    auto loadedEditor = loaded.editor();
    EXPECT_EQ(loadedEditor.read<Engine::ParentComponent>(loadedChildEntity).parentUuid,
              loadedEditor.read<Engine::UUIDComponent>(loadedParentEntity).value);
    EXPECT_EQ(loadedEditor.read<Engine::HierarchyOrderComponent>(loadedChildEntity).value, 7u);
}

TEST(SceneSerializer, RejectsCyclicParentRelationships) {
    const auto path = std::filesystem::temp_directory_path() / "gameengine-cyclic-hierarchy-test.scene";
    std::error_code error;
    std::filesystem::remove(path, error);
    Engine::Scene source;
    const auto first = source.createActor("First");
    const auto second = source.createActor("Second");
    const auto firstEntity = source.findEntity(first.id());
    const auto secondEntity = source.findEntity(second.id());
    auto editor = source.editor();
    const auto firstUuid = editor.read<Engine::UUIDComponent>(firstEntity).value;
    const auto secondUuid = editor.read<Engine::UUIDComponent>(secondEntity).value;
    editor.add<Engine::ParentComponent>(firstEntity, Engine::ParentComponent{secondUuid});
    editor.add<Engine::ParentComponent>(secondEntity, Engine::ParentComponent{firstUuid});
    ASSERT_NO_THROW(source.save(path));

    Engine::Scene target;
    static_cast<void>(target.createActor("Existing"));
    EXPECT_THROW(target.load(path), std::runtime_error);
    std::filesystem::remove(path, error);
    EXPECT_TRUE(target.findActor("Existing").valid());
}

TEST(Actor, UpdatesPhysicsAndCameraComponentsThroughHighLevelApi) {
    Engine::Scene scene;
    const auto actor = scene.createActor("Configurable actor");
    actor.setPosition({1.0F, 2.0F, 3.0F});
    actor.translate({-1.0F, 1.0F, 2.0F});
    actor.setScale({2.0F, 3.0F, 4.0F});
    EXPECT_FLOAT_EQ(actor.position().x(), 0.0F);
    EXPECT_FLOAT_EQ(actor.position().y(), 3.0F);
    EXPECT_FLOAT_EQ(actor.scale().z(), 4.0F);

    actor.addRigidbody();
    actor.setMass(4.0F);
    actor.setGravityEnabled(false);
    actor.setVelocity({5.0F, 0.0F, -1.0F});
    actor.addSphereCollider(2.0F);
    actor.setColliderTrigger(true);
    actor.setColliderMaterial(0.2F, 0.8F);
    actor.setOrthographicCamera(25.0F, 0.5F, 200.0F);
    ASSERT_TRUE(actor.hasRigidbody());
    ASSERT_TRUE(actor.hasCollider());
    ASSERT_TRUE(actor.hasCamera());

    const auto entity = scene.findEntity(actor.id());
    auto editor = scene.editor();
    const auto& body = editor.read<Engine::RigidbodyComponent>(entity);
    EXPECT_FLOAT_EQ(body.mass, 4.0F);
    EXPECT_FALSE(body.useGravity);
    const auto& commands = editor.read<Engine::PhysicsCommandBuffer>(entity);
    ASSERT_TRUE(commands.linearVelocity.has_value());
    EXPECT_FLOAT_EQ(commands.linearVelocity->z(), -1.0F);
    const auto& collider = editor.read<Engine::ColliderComponent>(entity);
    ASSERT_TRUE(std::holds_alternative<Engine::SphereCollider>(collider.shape));
    EXPECT_FLOAT_EQ(std::get<Engine::SphereCollider>(collider.shape).radius, 2.0F);
    EXPECT_TRUE(collider.isTrigger);
    EXPECT_FLOAT_EQ(collider.friction, 0.2F);
    EXPECT_FLOAT_EQ(collider.restitution, 0.8F);
    const auto& camera = editor.read<Engine::CameraComponent>(entity);
    EXPECT_TRUE(camera.isOrthographic());
    EXPECT_FLOAT_EQ(camera.orthographicSize, 25.0F);
    EXPECT_FLOAT_EQ(camera.nearClip, 0.5F);
    EXPECT_FLOAT_EQ(camera.farClip, 200.0F);
}

TEST(Scene, StandardFactoriesReturnActors) {
    Engine::Scene scene;
    auto mesh = std::make_shared<Engine::Mesh>();
    const auto model = scene.createMesh("Model", mesh);
    const auto camera = scene.createCamera("Camera");
    const auto light = scene.createLight("Light");

    EXPECT_TRUE(model.valid());
    EXPECT_TRUE(camera.hasCamera());
    EXPECT_TRUE(light.hasLight());
    EXPECT_EQ(scene.findActor("Model").id(), model.id());
}

} // namespace

