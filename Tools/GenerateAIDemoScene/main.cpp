// Writes MyGame/Assets/Scenes/AIDemo.scene: two squads (Ally blue, Enemy red) that patrol, meet in the
// middle of a walled yard and fight with cover, flanking and suppression. No player input needed.
//
//   GenerateAIDemoScene <out.scene>
#include "Engine/ECS/Components/AIComponents.h"
#include "Engine/ECS/Components/CharacterControllerComponent.h"
#include "Engine/ECS/Components/ScriptComponent.h"
#include "Engine/Scene/Scene.h"
#include "Engine/Scene/SceneEditor.h"
#include "Engine/Scene/SceneSerializer.h"

#include <cstdio>
#include <string>

using namespace Engine;

namespace {
Actor box(Scene& scene, const std::string& name, const Vec3 center, const Vec3 half, const Vec3 color) {
    Actor a = scene.createCube(name, PBRMaterial{.baseColor = Math::Color::from_rgb(color.x(), color.y(), color.z()),
                                                 .roughness = 0.9F});
    a.setPosition(center);
    a.setScale({half.x() * 2.0F, half.y() * 2.0F, half.z() * 2.0F});
    a.addBoxCollider({0.5F, 0.5F, 0.5F});
    return a;
}

void soldier(Scene& scene, const std::string& name, const Vec3 position, const std::uint8_t faction,
             const std::uint32_t squad, const std::string& route, const Vec3 color) {
    Actor a = scene.createCube(name, PBRMaterial{.baseColor = Math::Color::from_rgb(color.x(), color.y(), color.z()),
                                                 .roughness = 0.6F});
    a.setScale({0.6F, 1.7F, 0.6F});
    a.setPosition(position);
    const Entity e = scene.findEntity(a.id());
    CharacterControllerComponent cc;
    cc.radius = 0.35F;
    cc.height = 1.7F;
    scene.editor().add<CharacterControllerComponent>(e, cc);
    AIAgentComponent ai;
    ai.faction = faction;
    ai.squad = squad;
    ai.patrolRoute = route;
    ai.accuracy = 0.45F;
    ai.accuracy = 0.5F;
    scene.editor().add<AIAgentComponent>(e, ai);
}

void route(Scene& scene, const std::string& name, const std::vector<Vec3>& points) {
    Actor a = scene.createActor(name);
    AIPatrolRouteComponent r;
    r.points = points;
    r.waitSeconds = 1.0F;
    scene.editor().add<AIPatrolRouteComponent>(scene.findEntity(a.id()), r);
}
} // namespace

/** A playable ambush: the player walks in, four soldiers behind walls and crates take cover, peek and shoot. */
void ambush(Scene& scene, const bool ghostSector) {
    box(scene, "Ground", {0.0F, -0.5F, 0.0F}, {32.0F, 0.5F, 32.0F}, {0.45F, 0.5F, 0.4F});
    for (const float x : {-32.0F, 32.0F})
        box(scene, x < 0 ? "Wall W" : "Wall E", {x, 2.0F, 0.0F}, {0.5F, 2.0F, 32.0F}, {0.6F, 0.6F, 0.6F});
    for (const float z : {-32.0F, 32.0F})
        box(scene, z < 0 ? "Wall S" : "Wall N", {0.0F, 2.0F, z}, {32.0F, 2.0F, 0.5F}, {0.6F, 0.6F, 0.6F});
    // Front line (player side): low walls with gaps. Back line (enemy side): tall walls the soldiers hide behind.
    const Vec3 concrete{0.7F, 0.68F, 0.62F};
    const Vec3 crate{0.55F, 0.4F, 0.25F};
    int n = 0;
    for (const float x : {-22.0F, -8.0F, 8.0F, 22.0F})
        box(scene, "Low Wall " + std::to_string(++n), {x, 0.65F, -8.0F}, {3.5F, 0.65F, 0.4F}, concrete);
    for (const float x : {-24.0F, -10.0F, 4.0F, 18.0F})
        box(scene, "High Wall " + std::to_string(++n), {x, 1.5F, 6.0F}, {4.0F, 1.5F, 0.5F}, concrete);
    for (const float x : {-16.0F, 0.0F, 14.0F, 26.0F})
        box(scene, "Crates " + std::to_string(++n), {x, 0.6F, 14.0F}, {1.4F, 0.6F, 1.0F}, crate);
    box(scene, "Pillar L", {-14.0F, 2.0F, -18.0F}, {0.8F, 2.0F, 0.8F}, concrete);
    box(scene, "Pillar R", {14.0F, 2.0F, -18.0F}, {0.8F, 2.0F, 0.8F}, concrete);

    for (int i = 0; i < 4; ++i) {
        const float x = -18.0F + 12.0F * static_cast<float>(i);
        soldier(scene, "Enemy " + std::to_string(i + 1), {x, 0.0F, 10.0F + static_cast<float>(i % 2) * 6.0F},
                AIFaction::Enemy, 1, "", {0.9F, 0.2F, 0.15F});
    }
    scene.createActor("Surface");
    scene.editor().add<NavMeshSurfaceComponent>(scene.findEntity(scene.findActor("Surface").id()),
                                                NavMeshSurfaceComponent{.coverage = NavMeshCoverage::WholeScene});

    Actor player = scene.createActor("Player");
    player.setPosition({0.0F, 0.0F, -26.0F});
    player.setRotation({0.0F, 180.0F, 0.0F}); // faces +Z, towards the enemy line
    const Entity pe = scene.findEntity(player.id());
    scene.editor().add<CharacterControllerComponent>(pe, CharacterControllerComponent{});
    scene.editor().add<AIPerceivableComponent>(pe, AIPerceivableComponent{});
    Actor camera = scene.createCamera("PlayerCamera");
    scene.setParent(camera, player, ParentMode::KeepLocal);
    if (ghostSector) {
        // GhostSector's own controller, weapon and (new) health script.
        scene.editor().add<ScriptComponent>(pe, ScriptComponent{"FirstPersonController"});
        scene.editor().add<ScriptComponent>(scene.findEntity(scene.createActor("Player Health").id()),
                                            ScriptComponent{"PlayerHealth"});
        scene.editor().add<ScriptComponent>(scene.findEntity(camera.id()), ScriptComponent{"PlayerWeapon"});
        camera.setPosition({0.0F, 1.65F, 0.0F});
        camera.setRotation({0.0F, 0.0F, 0.0F});
    } else {
        scene.editor().add<ScriptComponent>(pe, ScriptComponent{"PlayerController"});
        scene.editor().add<ScriptComponent>(scene.findEntity(scene.createActor("Shooter").id()),
                                            ScriptComponent{"PlayerShooter"});
        camera.setPosition({0.0F, 1.6F, 0.0F});
        camera.setRotation({0.0F, -90.0F, 0.0F});
    }
    Actor sun = scene.createLight("Sun", LightComponent{.intensity = 0.6F});
    sun.setRotation({-50.0F, 30.0F, 0.0F});
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: GenerateAIDemoScene <out.scene> [--ambush]\n");
        return 1;
    }
    Scene scene;
    if (argc > 2 && (std::string{argv[2]} == "--ambush" || std::string{argv[2]} == "--ambush-ghostsector")) {
        ambush(scene, std::string{argv[2]} == "--ambush-ghostsector");
        SceneSerializer::save(scene, std::filesystem::path{argv[1]});
        std::printf("wrote %s\n", argv[1]);
        return 0;
    }
    box(scene, "Ground", {0.0F, -0.5F, 0.0F}, {45.0F, 0.5F, 45.0F}, {0.45F, 0.5F, 0.4F});
    // Outer wall, a central building with two doors and scattered cover.
    box(scene, "Wall N", {0.0F, 2.0F, 45.0F}, {45.0F, 2.0F, 0.5F}, {0.6F, 0.6F, 0.6F});
    box(scene, "Wall S", {0.0F, 2.0F, -45.0F}, {45.0F, 2.0F, 0.5F}, {0.6F, 0.6F, 0.6F});
    box(scene, "Wall E", {45.0F, 2.0F, 0.0F}, {0.5F, 2.0F, 45.0F}, {0.6F, 0.6F, 0.6F});
    box(scene, "Wall W", {-45.0F, 2.0F, 0.0F}, {0.5F, 2.0F, 45.0F}, {0.6F, 0.6F, 0.6F});
    box(scene, "Building Left", {-9.0F, 1.5F, 0.0F}, {5.0F, 1.5F, 1.0F}, {0.7F, 0.65F, 0.55F});
    box(scene, "Building Right", {9.0F, 1.5F, 0.0F}, {5.0F, 1.5F, 1.0F}, {0.7F, 0.65F, 0.55F});
    const Vec3 crate{0.55F, 0.4F, 0.25F};
    box(scene, "Crates 1", {-15.0F, 0.6F, -12.0F}, {1.5F, 0.6F, 0.8F}, crate);
    box(scene, "Crates 2", {14.0F, 0.6F, -14.0F}, {1.5F, 0.6F, 0.8F}, crate);
    box(scene, "Crates 3", {0.0F, 1.0F, -10.0F}, {2.0F, 1.0F, 0.8F}, crate);
    box(scene, "Crates 4", {-12.0F, 0.6F, 14.0F}, {1.5F, 0.6F, 0.8F}, crate);
    box(scene, "Crates 5", {15.0F, 0.6F, 13.0F}, {1.5F, 0.6F, 0.8F}, crate);
    box(scene, "Crates 6", {0.0F, 1.0F, 10.0F}, {2.0F, 1.0F, 0.8F}, crate);
    box(scene, "Ramp Step", {25.0F, 0.2F, 0.0F}, {3.0F, 0.2F, 3.0F}, {0.5F, 0.5F, 0.55F});

    route(scene, "Route Allies", {{-20.0F, 0.0F, -22.0F}, {-6.0F, 0.0F, -16.0F}, {10.0F, 0.0F, -20.0F}});
    route(scene, "Route Enemies", {{20.0F, 0.0F, 22.0F}, {6.0F, 0.0F, 16.0F}, {-10.0F, 0.0F, 20.0F}});
    for (int i = 0; i < 4; ++i) {
        const float o = static_cast<float>(i) * 2.2F;
        soldier(scene, "Ally " + std::to_string(i + 1), {-32.0F + o, 0.0F, -32.0F}, AIFaction::Ally, 1, "Route Allies",
                {0.2F, 0.35F, 0.9F});
        soldier(scene, "Enemy " + std::to_string(i + 1), {32.0F - o, 0.0F, 32.0F}, AIFaction::Enemy, 2, "Route Enemies",
                {0.9F, 0.2F, 0.15F});
    }
    scene.createActor("Surface");
    scene.editor().add<NavMeshSurfaceComponent>(scene.findEntity(scene.findActor("Surface").id()),
                                                NavMeshSurfaceComponent{.coverage = NavMeshCoverage::WholeScene});

    Actor sun = scene.createLight("Sun", LightComponent{.intensity = 0.6F});
    sun.setRotation({-50.0F, 30.0F, 0.0F});
    Actor camera = scene.createCamera("Overview Camera");
    camera.setPosition({0.0F, 55.0F, -62.0F});
    camera.setRotation({-40.0F, 90.0F, 0.0F}); // view yaw: 0 = +X, 90 = +Z
    SceneSerializer::save(scene, std::filesystem::path{argv[1]});
    std::printf("wrote %s\n", argv[1]);
    return 0;
}
