#include "Editor/Panels/ComponentsPanel.h"

#include "Editor/App/EditorEntityHelpers.h"
#include "Editor/EditorUi.h"
#include "Editor/Panels/AssetDragDrop.h"
#include "Editor/Panels/ConsolePanel.h"
#include "Editor/Panels/EditorSceneSession.h"
#include "Editor/UI/ComponentCard.h"
#include "Editor/UI/EditorIcons.h"
#include "Editor/UI/EditorTheme.h"
#include "Editor/UI/EditorWidgets.h"
#include "Editor/UI/PropertyGrid.h"
#include "Elements/EditorButton.h"
#include "Elements/NumericControl.h"
#include "Elements/TransformFields.h"
#include "Engine/Assets/AssetTypes.h"
#include "Engine/Assets/Content.h"
#include "Engine/Core/Camera.h"
#include "Engine/Core/Transform.h"
#include "Engine/ECS/Components/CameraComponent.h"
#include "Engine/ECS/Components/AIComponents.h"
#include "Engine/ECS/Components/CharacterControllerComponent.h"
#include "Engine/ECS/Components/DecalComponent.h"
#include "Engine/ECS/Components/DestructibleComponent.h"
#include "Engine/ECS/Components/ThermalSignatureComponent.h"
#include "Engine/ECS/Components/ColliderComponent.h"
#include "Engine/ECS/Components/ProceduralCloudComponent.h"
#include "Engine/ECS/Components/RigidbodyComponent.h"
#include "Engine/ECS/Components/ScriptComponent.h"
#include "Engine/ECS/Components/FlipbookEmitterComponent.h"
#include "Engine/ECS/Components/TerrainGrassComponent.h"
#include "Engine/ECS/Components/WaterBodyComponent.h"
#include "Engine/ECS/Components/WindComponent.h"
#include "Engine/Renderer/Geometry/ProceduralCloud.h"
#include "Engine/Renderer/MeshRenderer.h"
#include "Engine/Renderer/Renderer.h"
#include "Engine/Renderer/ShaderGraph/ShaderGraphVulkan.h"
#include "Engine/Renderer/Water/WaterSystem.h"
#include "Engine/Renderer/Lighting/LightProfiles.h"
#include "Engine/Scene/Components/LightComponent.h"
#include "Engine/Scene/SceneEditor.h"
#include "Engine/Scripting/ScriptRegistry.h"
#include "Engine/Scripting/ScriptSystem.h"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
// Shader Graph assets offered by the mesh material picker, gathered when the
// picker opens so the popup does not walk Assets on every frame.
std::vector<std::string> shaderGraphChoices;

std::vector<std::string> scanShaderGraphAssets(const std::filesystem::path& root) {
    std::vector<std::string> result;
    std::error_code error;
    const std::filesystem::recursive_directory_iterator end;
    for (std::filesystem::recursive_directory_iterator it{
             root, std::filesystem::directory_options::skip_permission_denied, error};
         !error && it != end; it.increment(error)) {
        if (!it->is_regular_file(error) || it->path().extension() != ".shadergraph")
            continue;
        result.push_back(it->path().lexically_relative(root).generic_string());
    }
    std::ranges::sort(result);
    return result;
}
} // namespace

static bool drawRemovableComponentHeader(const char* label, const char* id, bool& remove) {
    ImGui::PushID(id);
    const bool open =
        EditorUI::collapsingSectionWithAction(label, EditorUI::Icon::Trash, "Remove this component", remove);
    ImGui::PopID();
    return open;
}

bool ComponentsPanel::draw(Engine::ScenePreset& scene, Engine::Assets::Content& content,
                           const std::filesystem::path& shaderSourceDirectory,
                           const std::vector<Engine::Entity>& selection, const Engine::Entity active,
                           std::vector<Engine::Entity>& deferredWaterBodyRemovals, bool& isOpen) {
    const Engine::Entity selected = active;
    ImGui::Begin("Inspector", &isOpen);
    if (selected == Engine::NullEntity || selection.empty()) {
        ImGui::Dummy({0.0F, ImGui::GetContentRegionAvail().y * 0.18F});
        EditorUI::emptyState(
            EditorUI::Icon::Layers, "Nothing selected",
            "Pick an object in the Hierarchy or click it in the Scene View to edit its properties here.");
        if (!scene.hasUsablePrimaryCamera()) {
            ImGui::Spacing();
            ImGui::TextColored(EditorUI::colors().warning, "! Scene problem: no usable primary camera");
            ImGui::TextDisabled("The runtime is rendering with its fallback camera.");
        }
        const bool consumesMouseWheel =
            ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem) && ImGui::GetIO().MouseWheel != 0.0F;
        ImGui::End();
        return consumesMouseWheel;
    }

    // Every inspector control has a stable label, so scope their ImGui IDs to
    // the selected entity. Without this, an active text/drag control from the
    // source object is reused when a duplicate becomes selected in the same
    // panel, making the inspector appear to keep editing the original.
    ImGui::PushID(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(selected)));
    // Identity row: type icon, editable name and the ECS index. The name field
    // doubles as the title, so the object name is not repeated above it.
    const bool multiSelection = selection.size() > 1;
    {
        const EditorUI::Icon icon = EditorUI::entityIcon(scene, selected);
        const float frameHeight = ImGui::GetFrameHeight();
        ImGui::Dummy({frameHeight, frameHeight});
        const ImVec2 iconMin = ImGui::GetItemRectMin();
        ImGui::GetWindowDrawList()->AddRectFilled(iconMin, {iconMin.x + frameHeight, iconMin.y + frameHeight},
                                                  ImGui::GetColorU32(EditorUI::colors().surfaceRaised),
                                                  ImGui::GetStyle().FrameRounding);
        EditorUI::drawIcon(ImGui::GetWindowDrawList(), icon,
                           {iconMin.x + frameHeight * 0.5F, iconMin.y + frameHeight * 0.5F}, frameHeight * 0.58F,
                           ImGui::GetColorU32(EditorUI::entityIconColor(icon)));
        ImGui::SameLine(0.0F, 6.0F);
        char idLabel[32]{};
        std::snprintf(idLabel, sizeof(idLabel), "#%u", Engine::entityIndex(selected));
        const float idWidth = ImGui::CalcTextSize(idLabel).x + 14.0F + ImGui::GetStyle().ItemSpacing.x;
        if (!multiSelection && scene.editor().valid(selected) && scene.editor().has<Engine::NameComponent>(selected)) {
            const auto readScene = scene.editor();
            const auto& name = readScene.read<Engine::NameComponent>(selected).value;
            char editableName[260]{};
            std::snprintf(editableName, sizeof(editableName), "%s", name.c_str());
            ImGui::SetNextItemWidth(std::max(60.0F, ImGui::GetContentRegionAvail().x - idWidth));
            if (ImGui::InputTextWithHint("##object-name", "Object name", editableName, sizeof(editableName)) &&
                editableName[0] != '\0') {
                try {
                    scene.editor().rename(selected, editableName);
                } catch (const std::invalid_argument&) {
                    // Keep the previous name until a unique, non-empty value is entered.
                }
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
                ImGui::SetTooltip("Rename the object. Names must be unique in the scene.");
        } else {
            ImGui::AlignTextToFramePadding();
            if (multiSelection)
                ImGui::Text("%zu objects selected", selection.size());
            else
                ImGui::TextUnformatted(entityName(scene, selected));
        }
        ImGui::SameLine();
        ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(), ImGui::GetWindowContentRegionMax().x - idWidth +
                                                                  ImGui::GetStyle().ItemSpacing.x));
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + (frameHeight - ImGui::GetTextLineHeight() - 2.0F) * 0.5F);
        EditorUI::badge(idLabel, EditorUI::colors().surfaceRaised, EditorUI::colors().textSecondary);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("ECS entity index");
    }
    if (multiSelection)
        ImGui::TextDisabled("Editing the common Transform of every selected object.");
    if (!scene.hasUsablePrimaryCamera()) {
        ImGui::Spacing();
        ImGui::TextColored(EditorUI::colors().warning, "! Scene problem: no usable primary camera");
        ImGui::TextDisabled("The runtime is rendering with its fallback camera.");
        ImGui::TextDisabled("Add or repair a perspective camera with Transform, then mark it Primary.");
    }
    ImGui::Spacing();
    EditorUI::ComponentCard transformCard{"transform", "Transform", false};
    if (transformCard.begin() && scene.editor().valid(selected) && scene.editor().has<Engine::Transform>(selected)) {
        if (!multiSelection) {
            TransformFields{scene.edit(selected)}.draw();
            if (scene.editor().has<Engine::ParentComponent>(selected)) {
                ImGui::Spacing();
                if (ImGui::Button("Reset to Parent")) {
                    scene.editor().patch<Engine::Transform>(selected, [](auto& transform) {
                        transform.position = {0.0F, 0.0F, 0.0F};
                        transform.rotation = {0.0F, 0.0F, 0.0F};
                        transform.scale = {1.0F, 1.0F, 1.0F};
                    });
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Set local position and rotation to zero, and local scale to one.");
                }
            }
        } else {
            const auto transform = scene.editor().read<Engine::Transform>(selected);
            const auto apply = [&](const auto setter, const Engine::Vec3& value) {
                for (const Engine::Entity entity : selection) {
                    if (scene.editor().valid(entity) && scene.editor().has<Engine::Transform>(entity)) {
                        (scene.edit(entity).*setter)(value);
                    }
                }
            };
            ImGui::TextDisabled("Values apply to every selected object.");
            EditableField::drawSharedVec3Field(
                "Position", "##multi-position", transform.position, 0.05F, "%.2F",
                [&](const Engine::Vec3& value) { apply(&Engine::GameObject::setPosition, value); });
            EditableField::drawSharedVec3Field(
                "Rotation", "##multi-rotation", transform.rotation, 0.5F, "%.1F°",
                [&](const Engine::Vec3& value) { apply(&Engine::GameObject::setRotation, value); });
            EditableField::drawSharedVec3Field(
                "Scale", "##multi-scale", transform.scale, 0.01F, "%.2F",
                [&](const Engine::Vec3& value) { apply(&Engine::GameObject::setScale, value); });
        }
    }
    transformCard.end();
    if (multiSelection) {
        ImGui::Separator();
        ImGui::TextDisabled("Other components are shown for one object at a time.");
        const bool consumesMouseWheel =
            ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem) && ImGui::GetIO().MouseWheel != 0.0F;
        ImGui::PopID();
        ImGui::End();
        return consumesMouseWheel;
    }
    if (scene.editor().valid(selected) && scene.editor().has<Engine::MeshRenderer>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("Mesh Renderer", "mesh-renderer", remove);
        if (remove) {
            if (scene.editor().has<Engine::WaterBodyComponent>(selected)) {
                // A water archetype has no independently-removable mesh.
                // Retire the complete entity after frame submission.
                if (std::ranges::find(deferredWaterBodyRemovals, selected) == deferredWaterBodyRemovals.end()) {
                    deferredWaterBodyRemovals.push_back(selected);
                }
            } else {
                scene.editor().remove<Engine::MeshRenderer>(selected);
            }
        } else if (open) {
            const auto readScene = scene.editor();
            const auto& source = readScene.read<Engine::MeshRenderer>(selected);
            auto renderer = source;
            bool changed = false;

            ImGui::TextDisabled("Mesh");
            if (const auto resource = renderer.mesh.resource()) {
                const auto path = resource->sourcePath.generic_string();
                ImGui::TextWrapped("%s", path.empty() ? "Generated geometry" : path.c_str());
                ImGui::TextDisabled("%u vertices · %u triangles", resource->vertexCount, resource->indexCount / 3);
                if (const auto sourceMesh = renderer.mesh.source()) {
                    ImGui::TextDisabled("%zu textures · %zu source materials", sourceMesh->images.size(),
                                        sourceMesh->materials.size());
                } else {
                    ImGui::TextDisabled("Source data released after GPU upload");
                }
            } else {
                ImGui::TextColored(EditorUI::colors().error, "Missing mesh");
            }

            ImGui::Separator();
            constexpr const char* shaderTypes[] = {"Built-in", "Shader Graph"};
            int shaderType = static_cast<int>(renderer.material.shaderSource);
            if (ImGui::Combo("Shader Type##mesh-material", &shaderType, shaderTypes, std::size(shaderTypes))) {
                renderer.material.shaderSource = static_cast<Engine::MaterialShaderSource>(shaderType);
                if (renderer.material.shaderSource == Engine::MaterialShaderSource::BuiltIn) {
                    renderer.material.shaderGraphAsset.clear();
                    renderer.material.shaderProgram = {};
                    renderer.material.shaderProgramSpirv.clear();
                }
                changed = true;
            }
            if (renderer.material.shaderSource == Engine::MaterialShaderSource::BuiltIn) {
                constexpr const char* shaders[] = {"Standard PBR", "Unlit", "Hologram", "Water"};
                int shader = static_cast<int>(renderer.material.shader);
                if (ImGui::Combo("Shader##mesh-material", &shader, shaders, std::size(shaders))) {
                    renderer.material.shader = static_cast<Engine::MaterialShader>(shader);
                    changed = true;
                }
            } else {
                ImGui::TextDisabled("Shader Graph");
                const std::string graphLabel = renderer.material.shaderGraphAsset.empty()
                                                   ? "None"
                                                   : renderer.material.shaderGraphAsset.generic_string();
                const auto assignShaderGraph = [&](const std::filesystem::path& graphPath) {
                    renderer.material.shaderSource = Engine::MaterialShaderSource::ShaderGraph;
                    renderer.material.shaderGraphAsset = graphPath;
                    renderer.material.shaderProgram = {};
                    renderer.material.shaderProgramSpirv.clear();
                    changed = true;
                    const auto templatePath = shaderSourceDirectory / "Forward/forward_pbr.slang";
                    const auto generatedDirectory = content.assetRoot().parent_path() / "Library/ShaderGraphs";
                    auto candidate = renderer.material;
                    const auto result = Engine::ShaderGraphMaterialCompiler{}.resolve(candidate, content.assetRoot(),
                                                                                      templatePath, generatedDirectory);
                    if (result.succeeded()) {
                        renderer.material.shaderProgram = candidate.shaderProgram;
                        renderer.material.shaderProgramSpirv = std::move(candidate.shaderProgramSpirv);
                        return true;
                    }
                    std::string error{"Could not compile Shader Graph"};
                    for (const auto& diagnostic : result.diagnostics)
                        error += ": " + diagnostic.message;
                    Editor::ConsolePanel::error(error);
                    return false;
                };
                if (ImGui::Button(graphLabel.c_str(), {-1.0F, 0.0F})) {
                    // Scan once per opening; the popup is redrawn every
                    // frame and a recursive Assets walk is file-system I/O.
                    shaderGraphChoices = scanShaderGraphAssets(content.assetRoot());
                    ImGui::OpenPopup("Select Shader Graph##mesh-material");
                }
                if (ImGui::BeginDragDropTarget()) {
                    if (const ImGuiPayload* payload =
                            ImGui::AcceptDragDropPayload(Editor::AssetDragDrop::shaderGraphPayload)) {
                        assignShaderGraph(Editor::AssetDragDrop::shaderGraphPath(*payload));
                    }
                    ImGui::EndDragDropTarget();
                }
                if (ImGui::BeginPopup("Select Shader Graph##mesh-material")) {
                    for (const std::string& relative : shaderGraphChoices) {
                        ImGui::PushID(relative.c_str());
                        if (ImGui::Selectable(relative.c_str())) {
                            if (assignShaderGraph(relative))
                                ImGui::CloseCurrentPopup();
                        }
                        ImGui::PopID();
                    }
                    const bool found = !shaderGraphChoices.empty();
                    if (!found)
                        ImGui::TextDisabled("No .shadergraph assets in Assets.");
                    ImGui::EndPopup();
                }
                if (renderer.material.shaderProgram == 0 && !renderer.material.shaderGraphAsset.empty()) {
                    ImGui::TextColored(EditorUI::colors().warning, "Shader Graph needs compilation.");
                }
            }
            ImGui::TextDisabled("Material override");
            if (ImGui::Checkbox("Override imported material slot 0##mesh-material", &renderer.materialOverride)) {
                if (renderer.materialOverride) {
                    if (const auto sourceMesh = renderer.mesh.source(); sourceMesh && !sourceMesh->materials.empty())
                        renderer.material.pbr = sourceMesh->materials.front();
                }
                changed = true;
            }
            float baseColor[4] = {renderer.material.pbr.baseColor.r(), renderer.material.pbr.baseColor.g(),
                                  renderer.material.pbr.baseColor.b(), renderer.material.pbr.baseColor.a()};
            if (ImGui::ColorEdit4("Base Color##mesh-material", baseColor,
                                  ImGuiColorEditFlags_AlphaBar | ImGuiColorEditFlags_Float)) {
                renderer.material.pbr.baseColor =
                    Engine::Color{baseColor[0], baseColor[1], baseColor[2], baseColor[3]}.clamped();
                changed = true;
            }
            changed |= Editor::Controls::sliderFloat("Metallic##mesh-material", &renderer.material.pbr.metallic, 0.0F,
                                                     1.0F, "%.2f");
            changed |= Editor::Controls::sliderFloat("Roughness##mesh-material", &renderer.material.pbr.roughness, 0.0F,
                                                     1.0F, "%.2f");
            changed |= Editor::Controls::sliderFloat("Ambient Occlusion##mesh-material",
                                                     &renderer.material.pbr.aoStrength, 0.0F, 1.0F, "%.2f");
            changed |= ImGui::DragFloat("Normal Scale##mesh-material", &renderer.material.pbr.normalScale, 0.01F, 0.0F,
                                        10.0F, "%.2f");
            ImGui::Separator();
            ImGui::TextDisabled("Displacement");
            changed |= ImGui::DragFloat("Scale##mesh-material", &renderer.material.pbr.displacementScale, 0.001F,
                                        -10.0F, 10.0F, "%.4f m");
            changed |= ImGui::DragFloat("Offset##mesh-material", &renderer.material.pbr.displacementOffset, 0.001F,
                                        -10.0F, 10.0F, "%.4f m");
            renderer.material.pbr.displacementScale =
                std::clamp(renderer.material.pbr.displacementScale, -10.0F, 10.0F);
            renderer.material.pbr.displacementOffset =
                std::clamp(renderer.material.pbr.displacementOffset, -10.0F, 10.0F);
            ImGui::Separator();
            ImGui::TextDisabled("Glass");
            {
                auto& glass = renderer.material.pbr;
                // One-click starting points; every value stays editable below.
                const auto applyGlassPreset = [&](const float roughness, const Engine::Color tint,
                                                  const float thickness, const Engine::Color attenuation,
                                                  const float distance, const float ior,
                                                  const float reflectivity = 2.0F) {
                    glass.transmission = 1.0F;
                    glass.specular = reflectivity;
                    glass.metallic = 0.0F;
                    glass.roughness = roughness;
                    glass.baseColor = Engine::Color{tint.r(), tint.g(), tint.b(), glass.baseColor.a()};
                    glass.thickness = thickness;
                    glass.attenuationColor = attenuation;
                    glass.attenuationDistance = distance;
                    glass.ior = ior;
                    changed = true;
                };
                if (ImGui::SmallButton("Clear##glass-preset"))
                    applyGlassPreset(0.0F, Engine::Color{1.0F, 1.0F, 1.0F}, 0.005F, Engine::Color{0.86F, 0.95F, 0.9F},
                                     0.08F, 1.52F);
                ImGui::SameLine();
                if (ImGui::SmallButton("Frosted##glass-preset"))
                    applyGlassPreset(0.35F, Engine::Color{0.97F, 0.98F, 1.0F}, 0.006F, Engine::Color{1.0F, 1.0F, 1.0F},
                                     0.0F, 1.5F, 1.5F);
                ImGui::SameLine();
                if (ImGui::SmallButton("Tinted##glass-preset"))
                    applyGlassPreset(0.02F, Engine::Color{0.55F, 0.75F, 0.95F}, 0.01F,
                                     Engine::Color{0.35F, 0.6F, 0.85F}, 0.05F, 1.52F);
                ImGui::SameLine();
                if (ImGui::SmallButton("Thick block##glass-preset"))
                    applyGlassPreset(0.0F, Engine::Color{1.0F, 1.0F, 1.0F}, 0.25F, Engine::Color{0.7F, 0.9F, 0.85F},
                                     0.4F, 1.5F);
                changed |= Editor::Controls::sliderFloat("Transmission##mesh-material", &glass.transmission, 0.0F,
                                                         1.0F, "%.3f");
                if (glass.transmission > 0.0F) {
                    if (glass.metallic >= 1.0F)
                        ImGui::TextColored(EditorUI::colors().warning, "Fully metallic materials are not transmissive.");
                    changed |= ImGui::DragFloat("IOR##mesh-material", &glass.ior, 0.005F, 1.0F, 3.0F, "%.3f");
                    changed |= Editor::Controls::sliderFloat("Reflectivity##mesh-material", &glass.specular, 0.0F,
                                                             6.0F, "%.2f");
                    ImGui::TextDisabled("Reflectivity 1 is physical glass; higher values strengthen reflections.");
                    changed |=
                        ImGui::DragFloat("Thickness##mesh-material", &glass.thickness, 0.0005F, 0.0F, 10.0F, "%.4f m");
                    float attenuation[3] = {glass.attenuationColor.r(), glass.attenuationColor.g(),
                                            glass.attenuationColor.b()};
                    if (ImGui::ColorEdit3("Attenuation Color##mesh-material", attenuation, ImGuiColorEditFlags_Float)) {
                        glass.attenuationColor =
                            Engine::Color{attenuation[0], attenuation[1], attenuation[2]}.clamped();
                        changed = true;
                    }
                    changed |= ImGui::DragFloat("Attenuation Distance##mesh-material", &glass.attenuationDistance,
                                                0.005F, 0.0F, 1000.0F, "%.3f m");
                    changed |= Editor::Controls::sliderFloat("Dirt##mesh-material", &glass.dirtIntensity, 0.0F, 1.0F,
                                                             "%.2f");
                    ImGui::TextDisabled("Base Color tints transmitted light; Roughness frosts it.");
                    ImGui::TextDisabled("Thickness 0 is a thin film. Attenuation Distance 0 disables absorption.");
                }
                glass.transmission = std::clamp(glass.transmission, 0.0F, 1.0F);
                glass.ior = std::clamp(glass.ior, 1.0F, 3.0F);
                glass.thickness = std::max(glass.thickness, 0.0F);
                glass.attenuationDistance = std::max(glass.attenuationDistance, 0.0F);
                glass.dirtIntensity = std::clamp(glass.dirtIntensity, 0.0F, 1.0F);
                if (glass.transmission > 0.0F)
                    glass.specular = std::clamp(glass.specular, 0.0F, 6.0F);
            }
            ImGui::Separator();
            ImGui::TextDisabled("Emission");
            float emissive[3] = {renderer.material.pbr.emissiveColor.r(), renderer.material.pbr.emissiveColor.g(),
                                 renderer.material.pbr.emissiveColor.b()};
            if (ImGui::ColorEdit3("Emissive Color##mesh-material", emissive, ImGuiColorEditFlags_Float)) {
                renderer.material.pbr.emissiveColor = Engine::Color{emissive[0], emissive[1], emissive[2]}.clamped();
                changed = true;
            }
            changed |= ImGui::DragFloat("Emissive Intensity##mesh-material", &renderer.material.pbr.emissiveIntensity,
                                        0.1F, 0.0F, 1000.0F, "%.2f");
            renderer.material.pbr.metallic = std::clamp(renderer.material.pbr.metallic, 0.0F, 1.0F);
            renderer.material.pbr.roughness = std::clamp(renderer.material.pbr.roughness, 0.0F, 1.0F);
            renderer.material.pbr.aoStrength = std::clamp(renderer.material.pbr.aoStrength, 0.0F, 1.0F);
            renderer.material.pbr.normalScale = std::max(0.0F, renderer.material.pbr.normalScale);
            renderer.material.pbr.emissiveIntensity = std::max(0.0F, renderer.material.pbr.emissiveIntensity);

            int alphaMode = static_cast<int>(renderer.material.pbr.alphaMode);
            constexpr const char* alphaModes[] = {"Opaque", "Mask", "Blend"};
            if (ImGui::Combo("Alpha Mode##mesh-material", &alphaMode, alphaModes, 3)) {
                renderer.material.pbr.alphaMode = static_cast<Engine::AlphaMode>(alphaMode);
                changed = true;
            }
            changed |= ImGui::Checkbox("Double Sided##mesh-material", &renderer.material.pbr.doubleSided);
            if (renderer.material.pbr.alphaMode == Engine::AlphaMode::Mask) {
                changed |= Editor::Controls::sliderFloat("Alpha Cutoff##mesh-material",
                                                         &renderer.material.pbr.alphaCutoff, 0.0F, 1.0F, "%.2f");
                renderer.material.pbr.alphaCutoff = std::clamp(renderer.material.pbr.alphaCutoff, 0.0F, 1.0F);
            }
            renderer.material.synchronizeRenderStateFromPbr();

            ImGui::Separator();
            ImGui::TextDisabled("Rendering");
            changed |= ImGui::Checkbox("Cast Shadows##mesh-renderer", &renderer.castShadow);
            int cullingBatch = static_cast<int>(renderer.cullingBatch);
            if (ImGui::DragInt("Culling Batch##mesh-renderer", &cullingBatch, 1.0F, 0, 0, "%d")) {
                renderer.cullingBatch = static_cast<std::uint32_t>(std::max(0, cullingBatch));
                changed = true;
            }

            if (changed) {
                scene.editor().patch<Engine::MeshRenderer>(selected, [&](auto& component) { component = renderer; });
            }
        }
    }
    if (scene.editor().valid(selected) && scene.editor().has<Engine::WaterBodyComponent>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("Water Body", "water-body", remove);
        if (remove) {
            // The renderer submits this UI after rendering the current scene
            // snapshot. Removing the ECS components here would make that
            // submission combine a stale render snapshot with live ECS that
            // no longer contains this water body. Defer the structural change
            // until the frame has been submitted.
            if (std::ranges::find(deferredWaterBodyRemovals, selected) == deferredWaterBodyRemovals.end()) {
                deferredWaterBodyRemovals.push_back(selected);
            }
        } else if (open) {
            auto water = scene.editor().read<Engine::WaterBodyComponent>(selected);
            constexpr const char* types[] = {"Ocean", "Lake", "River"};
            const int type = static_cast<int>(water.type);
            ImGui::TextDisabled("Water type: %s", types[type]);
            ImGui::TextDisabled("Create a different Water archetype to change type.");
            bool changed = false;
            float shallow[3] = {water.shallowColor.x(), water.shallowColor.y(), water.shallowColor.z()};
            float deep[3] = {water.deepColor.x(), water.deepColor.y(), water.deepColor.z()};
            changed |= ImGui::ColorEdit3("Shallow Color##water", shallow, ImGuiColorEditFlags_Float);
            changed |= ImGui::ColorEdit3("Deep Color##water", deep, ImGuiColorEditFlags_Float);
            changed |= Editor::Controls::sliderFloat("Roughness##water", &water.roughness, 0.0F, 1.0F, "%.2f");
            changed |= Editor::Controls::sliderFloat("IOR##water", &water.ior, 1.001F, 2.5F, "%.3f");
            changed |= Editor::Controls::sliderFloat("Refraction Strength##water", &water.refractionStrength, 0.0F,
                                                     0.2F, "%.3f");
            changed |= Editor::Controls::sliderFloat("Micro Normal Strength##water", &water.normalStrength, 0.0F, 1.0F,
                                                     "%.2f");
            float absorption[3] = {water.absorptionCoefficient.x(), water.absorptionCoefficient.y(),
                                   water.absorptionCoefficient.z()};
            float scattering[3] = {water.scatteringCoefficient.x(), water.scatteringCoefficient.y(),
                                   water.scatteringCoefficient.z()};
            changed |= ImGui::DragFloat3("Absorption##water", absorption, 0.001F, 0.0F, 10.0F, "%.3f");
            changed |= ImGui::DragFloat3("Scattering##water", scattering, 0.001F, 0.0F, 10.0F, "%.3f");
            changed |= Editor::Controls::sliderFloat("Max Depth##water", &water.maxDepth, 0.01F, 200.0F, "%.2f");
            changed |= Editor::Controls::sliderFloat("Foam Intensity##water", &water.foamIntensity, 0.0F, 4.0F, "%.2f");
            changed |= Editor::Controls::sliderFloat("Foam Threshold##water", &water.foamThreshold, 0.0F, 1.0F, "%.2f");
            changed |= ImGui::Checkbox("Enable SSR##water", &water.enableSSR);
            changed |= ImGui::Checkbox("Enable Caustics##water", &water.enableCaustics);
            changed |= ImGui::Checkbox("Enable Underwater##water", &water.enableUnderwater);

            ImGui::SeparatorText("Virtual Water Execution");
            constexpr const char* executionTiers[] = {"Auto / Custom", "Simple", "Virtual Lite", "Full Virtual"};
            constexpr const char* geometryModes[] = {"Auto", "Authored Mesh", "Spline Pages", "Virtual Clipmap"};
            constexpr const char* shadingModes[] = {"Auto", "Simple", "Budgeted"};
            constexpr const char* stateModes[] = {"None", "Sparse"};
            int executionTier = static_cast<int>(water.execution.tier);
            if (ImGui::Combo("Execution Preset##water", &executionTier, executionTiers, IM_ARRAYSIZE(executionTiers))) {
                water.execution.tier = static_cast<Engine::WaterExecutionTier>(executionTier);
                changed = true;
            }
            int geometryMode = static_cast<int>(water.execution.geometry);
            int shadingMode = static_cast<int>(water.execution.shading);
            int stateMode = static_cast<int>(water.execution.state);
            if (ImGui::Combo("Geometry Mode##water", &geometryMode, geometryModes, IM_ARRAYSIZE(geometryModes))) {
                water.execution.geometry = static_cast<Engine::WaterGeometryMode>(geometryMode);
                changed = true;
            }
            if (ImGui::Combo("Shading Mode##water", &shadingMode, shadingModes, IM_ARRAYSIZE(shadingModes))) {
                water.execution.shading = static_cast<Engine::WaterShadingMode>(shadingMode);
                changed = true;
            }
            if (ImGui::Combo("Persistent State##water", &stateMode, stateModes, IM_ARRAYSIZE(stateModes))) {
                water.execution.state = static_cast<Engine::WaterStateMode>(stateMode);
                changed = true;
            }
            changed |= Editor::Controls::sliderFloat("Path Switch Margin##water", &water.execution.switchMargin, 0.0F,
                                                     1.0F, "%.2f");
            int geometryHold = static_cast<int>(water.execution.minGeometryHoldFrames);
            int shadingHold = static_cast<int>(water.execution.minShadingHoldFrames);
            if (ImGui::DragInt("Geometry Hold Frames##water", &geometryHold, 1.0F, 0, 600)) {
                water.execution.minGeometryHoldFrames = static_cast<std::uint32_t>(std::max(0, geometryHold));
                changed = true;
            }
            if (ImGui::DragInt("Shading Hold Frames##water", &shadingHold, 1.0F, 0, 120)) {
                water.execution.minShadingHoldFrames = static_cast<std::uint32_t>(std::max(0, shadingHold));
                changed = true;
            }
            changed |= ImGui::DragInt("Normal Map Index##water", &water.normalMap, 1.0F, -1, 4095);
            changed |= ImGui::DragInt("Foam Texture Index##water", &water.foamTexture, 1.0F, -1, 4095);
            changed |= ImGui::DragInt("Flow Map Index##water", &water.flowMap, 1.0F, -1, 4095);
            int waveCount = static_cast<int>(water.waveCount);
            changed |= ImGui::SliderInt("Wave Count##water", &waveCount, 0, 8);
            water.waveCount = static_cast<std::uint32_t>(waveCount);
            for (std::uint32_t index = 0; index < water.waveCount; ++index) {
                ImGui::PushID(static_cast<int>(index));
                auto& wave = water.waves[index];
                float direction[2] = {wave.direction.x(), wave.direction.y()};
                changed |= ImGui::DragFloat2("Direction", direction, 0.01F, -1.0F, 1.0F);
                wave.direction = {direction[0], direction[1]};
                // Gerstner evaluation normalizes this vector in the shader.
                // Never let the editor publish a zero direction (normalize(0)
                // is undefined and can poison the water surface with NaNs).
                if (wave.direction.length() < 1.0e-4F) {
                    wave.direction = {1.0F, 0.0F};
                    changed = true;
                }
                changed |= ImGui::DragFloat("Amplitude", &wave.amplitude, 0.005F, 0.0F, 10.0F);
                changed |= ImGui::DragFloat("Wavelength", &wave.wavelength, 0.01F, 0.01F, 1000.0F);
                changed |= ImGui::DragFloat("Speed", &wave.speed, 0.01F, -100.0F, 100.0F);
                changed |= ImGui::DragFloat("Steepness", &wave.steepness, 0.01F, 0.0F, 1.0F);
                ImGui::PopID();
            }
            if (changed) {
                water.shallowColor = {shallow[0], shallow[1], shallow[2]};
                water.deepColor = {deep[0], deep[1], deep[2]};
                water.absorptionCoefficient = {absorption[0], absorption[1], absorption[2]};
                water.scatteringCoefficient = {scattering[0], scattering[1], scattering[2]};
                scene.editor().patch<Engine::WaterBodyComponent>(selected, [&](auto& component) { component = water; });
            }
            ImGui::TextDisabled("Geometry is authored as Water Shape and generated by Virtual Water.");
        }
    }
    if (scene.editor().valid(selected) && scene.editor().has<Engine::TerrainComponent>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("Terrain", "terrain", remove);
        if (remove) {
            scene.editor().remove<Engine::TerrainComponent>(selected);
        } else if (open) {
            const auto& terrain = scene.editor().read<Engine::TerrainComponent>(selected);
            ImGui::Text("Heightmap: %u x %u", terrain.resolution, terrain.resolution);
            ImGui::Text("Size: %.1f x %.1f", terrain.width, terrain.depth);
            ImGui::Text("Height range: %.1f to %.1f", terrain.minimumHeight, terrain.maximumHeight);
            ImGui::Spacing();
            ImGui::TextWrapped(
                "Use Sculpt in the Scene View toolbar, then drag the left mouse button over the terrain.");
            if (scene.editor().has<Engine::TerrainGrassComponent>(selected)) {
                const auto& grass = scene.editor().read<Engine::TerrainGrassComponent>(selected);
                ImGui::Text("Grass instances: %zu", grass.instances.size());
                ImGui::SameLine();
                if (ImGui::SmallButton("Remove##terrain-grass")) {
                    scene.editor().remove<Engine::TerrainGrassComponent>(selected);
                } else {
                    bool castGrassShadow = grass.castShadow;
                    if (ImGui::Checkbox("Cast Shadows##terrain-grass", &castGrassShadow)) {
                        scene.editor().patch<Engine::TerrainGrassComponent>(
                            selected, [&](auto& component) { component.castShadow = castGrassShadow; });
                    }
                    if (!grass.instances.empty() && ImGui::Button("Clear grass")) {
                        auto cleared = grass;
                        cleared.instances.clear();
                        scene.editor().remove<Engine::TerrainGrassComponent>(selected);
                        scene.editor().add<Engine::TerrainGrassComponent>(selected, std::move(cleared));
                    }
                    ImGui::SameLine();
                    ImGui::TextDisabled("GPU instanced virtual shadows");
                    if (!grass.instances.empty() && ImGui::Button("Reset trampled grass")) {
                        scene.editor().patch<Engine::TerrainGrassComponent>(selected, [](auto& component) {
                            for (auto& instance : component.instances) {
                                instance.bendX = 0.0F;
                                instance.bendZ = 0.0F;
                                instance.trampled = 0.0F;
                            }
                            component.allInstancesDirty = true;
                        });
                    }
                }
            } else {
                ImGui::TextDisabled("Grass: choose Grass in Scene View and drop a model prefab.");
            }
        }
    }
    if (scene.editor().valid(selected) && scene.editor().has<Engine::LightComponent>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("Light", "light", remove);
        if (remove) {
            scene.editor().remove<Engine::LightComponent>(selected);
        } else if (open) {
            const auto source = scene.editor().read<Engine::LightComponent>(selected);
            auto light = source;
            constexpr const char* typeNames[] = {"Directional", "Point", "Spot"};
            int type = static_cast<int>(light.type);
            bool changed = false;

            ImGui::SetNextItemWidth(-1.0F);
            if (ImGui::BeginCombo("Type##light", typeNames[type])) {
                for (int index = 0; index < std::size(typeNames); ++index) {
                    if (ImGui::Selectable(typeNames[index], type == index)) {
                        type = index;
                        changed = true;
                    }
                }
                ImGui::EndCombo();
            }
            light.type = static_cast<Engine::LightType>(type);

            float color[3] = {light.color.r(), light.color.g(), light.color.b()};
            if (ImGui::ColorEdit3("Color##light", color, ImGuiColorEditFlags_Float)) {
                light.color = Engine::Color{color[0], color[1], color[2]}.clamped();
                changed = true;
            }
            changed |= ImGui::DragFloat("Intensity##light", &light.intensity, 0.05F, 0.0F, 1000.0F, "%.2f");
            if (light.type == Engine::LightType::Directional) {
                const bool wasEnabled = light.enabled;
                if (ImGui::Checkbox("Active Directional Light##light", &light.enabled)) {
                    changed = true;
                    if (light.enabled && !wasEnabled) {
                        scene.editor().setActiveDirectionalLight(selected);
                    }
                }
                ImGui::TextDisabled("Only one directional light can be active.");
            } else {
                changed |= ImGui::DragFloat("Range##light", &light.range, 0.1F, 0.1F, 1000.0F, "%.2f");
                if (light.type == Engine::LightType::Spot) {
                    changed |=
                        ImGui::DragFloat("Inner cone##light", &light.innerConeAngle, 0.25F, 0.0F, 89.0F, "%.1f deg");
                    changed |= ImGui::DragFloat("Outer cone##light", &light.outerConeAngle, 0.25F, light.innerConeAngle,
                                                89.9F, "%.1f deg");
                }
                // Photometric profile: the shape of the light around its
                // forward axis (a lampshade, sconce, IES measurement...).
                int profile = static_cast<int>(light.profile);
                if (ImGui::BeginCombo("Profile##light", Engine::lightProfileName(light.profile))) {
                    for (int index = 0; index < Engine::LightProfileCount; ++index) {
                        if (ImGui::Selectable(Engine::lightProfileName(static_cast<Engine::LightProfile>(index)),
                                              profile == index)) {
                            profile = index;
                            changed = true;
                        }
                    }
                    ImGui::EndCombo();
                }
                light.profile = static_cast<Engine::LightProfile>(profile);
                if (light.profile == Engine::LightProfile::Ies) {
                    char iesPath[512]{};
                    const std::string current = light.iesProfile.generic_string();
                    std::snprintf(iesPath, sizeof(iesPath), "%s", current.c_str());
                    if (ImGui::InputTextWithHint("IES file##light", "Lights/fixture.ies", iesPath, sizeof(iesPath),
                                                 ImGuiInputTextFlags_EnterReturnsTrue)) {
                        light.iesProfile = std::filesystem::path{iesPath}.lexically_normal();
                        changed = true;
                    }
                    ImGui::TextDisabled("Path relative to Assets. Press Enter to apply.");
                }
                if (light.profile != Engine::LightProfile::None) {
                    ImGui::TextDisabled("Profiles are measured around the light's forward axis.");
                    if (ImGui::SmallButton("Aim down##light")) {
                        scene.editor().patch<Engine::Transform>(selected, [](auto& transform) {
                            transform.rotation = {-90.0F, 0.0F, 0.0F};
                        });
                    }
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Point the light straight down, as ceiling and table lamps hang.");
                }
            }
            changed |= ImGui::Checkbox("Cast Shadows##light", &light.castShadows);
            light.intensity = std::max(0.0F, light.intensity);
            light.range = std::max(0.1F, light.range);
            light.innerConeAngle = std::clamp(light.innerConeAngle, 0.0F, 89.0F);
            light.outerConeAngle = std::clamp(light.outerConeAngle, light.innerConeAngle + 0.1F, 89.9F);

            if (changed) {
                scene.editor().patch<Engine::LightComponent>(selected, [&](auto& component) { component = light; });
            }
        }
    }

    if (scene.editor().valid(selected) && scene.editor().has<Engine::WindComponent>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("Wind", "wind", remove);
        if (remove) {
            scene.editor().remove<Engine::WindComponent>(selected);
        } else if (open) {
            auto wind = scene.editor().read<Engine::WindComponent>(selected);
            float direction[3] = {wind.direction.x(), wind.direction.y(), wind.direction.z()};
            bool changed = ImGui::Checkbox("Enabled##wind", &wind.enabled);
            changed |= ImGui::DragFloat3("Direction##wind", direction, 0.02F, -1.0F, 1.0F);
            changed |= ImGui::SliderFloat("Strength##wind", &wind.strength, 0.0F, 1.0F);
            changed |= ImGui::SliderFloat("Gust strength##wind", &wind.gustStrength, 0.0F, 0.5F);
            changed |= ImGui::SliderFloat("Frequency##wind", &wind.frequency, 0.0F, 4.0F);
            changed |= ImGui::DragFloat("Range##wind", &wind.range, 0.1F, 0.1F, 500.0F, "%.1f m");
            const Engine::Vec3 candidate{direction[0], direction[1], direction[2]};
            if (candidate.length() <= 1.0e-4F) {
                ImGui::TextDisabled("Direction must be non-zero");
            } else if (changed) {
                wind.direction = candidate;
                scene.editor().patch<Engine::WindComponent>(selected, [&](auto& component) { component = wind; });
            }
        }
    }
    if (scene.editor().valid(selected) && scene.editor().has<Engine::DecalComponent>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("Decal", "decal", remove);
        if (remove) {
            scene.editor().remove<Engine::DecalComponent>(selected);
        } else if (open) {
            auto decal = scene.editor().read<Engine::DecalComponent>(selected);
            bool changed = ImGui::Checkbox("Enabled##decal", &decal.enabled);
            constexpr std::array<const char*, 6> shapes{"Texture", "Bullet hole", "Scorch", "Blood", "Dirt", "Crack"};
            int shape = static_cast<int>(decal.shape);
            if (ImGui::Combo("Shape##decal", &shape, shapes.data(), static_cast<int>(shapes.size()))) {
                decal.shape = static_cast<Engine::DecalShape>(shape);
                changed = true;
            }
            const auto pathField = [&](const char* label, const char* hint, std::string& value) {
                char buffer[512]{};
                std::snprintf(buffer, sizeof(buffer), "%s", value.c_str());
                if (ImGui::InputTextWithHint(label, hint, buffer, sizeof(buffer), ImGuiInputTextFlags_EnterReturnsTrue)) {
                    value = std::filesystem::path{buffer}.lexically_normal().generic_string();
                    changed = true;
                }
            };
            if (decal.shape == Engine::DecalShape::Texture) {
                pathField("Albedo##decal", "Decals/poster.png", decal.albedoTexture);
                pathField("Normal map##decal", "Decals/poster_n.png", decal.normalTexture);
                ImGui::TextDisabled("Paths relative to Assets. Press Enter to apply.");
            }
            float color[3] = {decal.color.x(), decal.color.y(), decal.color.z()};
            if (ImGui::ColorEdit3("Tint##decal", color)) {
                decal.color = Engine::Vec3{color[0], color[1], color[2]};
                changed = true;
            }
            changed |= ImGui::SliderFloat("Opacity##decal", &decal.opacity, 0.0F, 1.0F);
            changed |= ImGui::SliderFloat("Roughness##decal", &decal.roughness, 0.045F, 1.0F);
            changed |= ImGui::SliderFloat("Metallic##decal", &decal.metallic, 0.0F, 1.0F);
            changed |= ImGui::SliderFloat("Relief##decal", &decal.normalStrength, 0.0F, 3.0F);
            float emissive[3] = {decal.emissiveColor.x(), decal.emissiveColor.y(), decal.emissiveColor.z()};
            if (ImGui::ColorEdit3("Emission##decal", emissive)) {
                decal.emissiveColor = Engine::Vec3{emissive[0], emissive[1], emissive[2]};
                changed = true;
            }
            changed |= ImGui::DragFloat("Emission intensity##decal", &decal.emissiveIntensity, 0.05F, 0.0F, 100.0F);
            changed |= ImGui::SliderFloat("Angle fade##decal", &decal.angleFade, -1.0F, 0.95F);
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
                ImGui::SetTooltip("Cosine to the decal's +Y below which surfaces are not painted.");
            changed |= ImGui::SliderFloat("Edge fade##decal", &decal.edgeFade, 0.0F, 1.0F);
            changed |= ImGui::DragInt("Sort order##decal", &decal.sortOrder, 0.1F, -100, 100);
            int seed = static_cast<int>(decal.seed);
            if (ImGui::DragInt("Variation seed##decal", &seed, 1.0F, 0, 65520)) {
                decal.seed = static_cast<std::uint32_t>(std::max(seed, 0));
                changed = true;
            }
            const auto channel = [&](const char* label, const Engine::DecalChannel bit) {
                bool value = (decal.channels & bit) != 0U;
                if (ImGui::Checkbox(label, &value)) {
                    decal.channels = static_cast<std::uint8_t>(value ? decal.channels | bit : decal.channels & ~bit);
                    changed = true;
                }
            };
            channel("Albedo##decal-channel", Engine::DecalChannelAlbedo);
            ImGui::SameLine();
            channel("Normal##decal-channel", Engine::DecalChannelNormal);
            ImGui::SameLine();
            channel("Rough/Metal##decal-channel", Engine::DecalChannelRoughnessMetallic);
            ImGui::SameLine();
            channel("Emission##decal-channel", Engine::DecalChannelEmissive);
            ImGui::TextDisabled("The entity's scale is the box size; the decal faces local +Y.");
            if (changed)
                scene.editor().patch<Engine::DecalComponent>(selected, [&](auto& component) { component = decal; });
        }
    }
    if (scene.editor().valid(selected) && scene.editor().has<Engine::AIAgentComponent>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("AI Agent", "ai-agent", remove);
        if (remove) {
            scene.editor().remove<Engine::AIAgentComponent>(selected);
        } else if (open) {
            auto value = scene.editor().read<Engine::AIAgentComponent>(selected);
            ImGui::TextDisabled("Runs in Play. Needs a NavMesh (built automatically around agents).");
            bool changed = ImGui::Checkbox("Enabled##ai", &value.enabled);
            int faction = value.faction;
            if (ImGui::Combo("Faction##ai", &faction, "Neutral\0Player\0Enemy\0Civilian\0Ally\0\0")) {
                value.faction = static_cast<std::uint8_t>(faction);
                changed = true;
            }
            int archetype = static_cast<int>(value.archetype);
            if (ImGui::Combo("Archetype##ai", &archetype, "Soldier\0Sentry\0Civilian\0Sniper\0\0")) {
                value.archetype = static_cast<Engine::AIArchetype>(archetype);
                changed = true;
            }
            int role = static_cast<int>(value.role);
            if (ImGui::Combo("Squad Role##ai", &role, "Auto\0Rifleman\0Assault\0Support\0Flanker\0Marksman\0Leader\0\0")) {
                value.role = static_cast<Engine::AIRolePreference>(role);
                changed = true;
            }
            int squad = static_cast<int>(value.squad);
            if (ImGui::DragInt("Squad##ai", &squad, 0.2F, 0, 100000)) {
                value.squad = static_cast<std::uint32_t>(std::max(0, squad));
                changed = true;
            }
            char route[128];
            std::snprintf(route, sizeof(route), "%s", value.patrolRoute.c_str());
            if (ImGui::InputText("Patrol Route##ai", route, sizeof(route))) {
                value.patrolRoute = route;
                changed = true;
            }
            ImGui::TextDisabled("Name of an actor with an AI Patrol Route.");
            ImGui::Separator();
            ImGui::TextDisabled("Movement");
            changed |= ImGui::DragFloat("Walk##ai", &value.walkSpeed, 0.05F, 0.2F, 6.0F, "%.2f m/s");
            changed |= ImGui::DragFloat("Run##ai", &value.runSpeed, 0.05F, 0.5F, 10.0F, "%.2f m/s");
            changed |= ImGui::DragFloat("Turn Rate##ai", &value.turnRate, 5.0F, 30.0F, 1440.0F, "%.0f deg/s");
            changed |= ImGui::DragFloat("Acceleration##ai", &value.acceleration, 0.1F, 1.0F, 60.0F, "%.1f m/s2");
            ImGui::Separator();
            ImGui::TextDisabled("Senses");
            changed |= ImGui::DragFloat("Sight Range##ai", &value.sightRange, 0.5F, 5.0F, 400.0F, "%.0f m");
            changed |= ImGui::SliderFloat("Field Of View##ai", &value.fieldOfView, 30.0F, 240.0F, "%.0f deg");
            changed |= ImGui::DragFloat("Eye Height##ai", &value.eyeHeight, 0.01F, 0.3F, 3.0F, "%.2f m");
            changed |= ImGui::SliderFloat("Hearing##ai", &value.hearing, 0.0F, 3.0F, "%.2fx");
            changed |= ImGui::DragFloat("Reaction Time##ai", &value.reactionTime, 0.01F, 0.05F, 5.0F, "%.2f s");
            changed |= ImGui::DragFloat("Memory##ai", &value.memorySeconds, 0.5F, 2.0F, 300.0F, "%.0f s");
            ImGui::Separator();
            ImGui::TextDisabled("Combat");
            changed |= ImGui::DragFloat("Health##ai", &value.health, 1.0F, 1.0F, 10000.0F, "%.0f");
            changed |= ImGui::SliderFloat("Accuracy##ai", &value.accuracy, 0.0F, 1.0F);
            changed |= ImGui::DragFloat("Damage##ai", &value.damage, 0.5F, 0.0F, 500.0F, "%.1f");
            changed |= ImGui::DragFloat("Fire Rate##ai", &value.fireRate, 0.1F, 0.5F, 30.0F, "%.1f /s");
            changed |= ImGui::DragInt("Burst Size##ai", &value.burstSize, 0.1F, 1, 30);
            changed |= ImGui::DragFloat("Weapon Range##ai", &value.weaponRange, 0.5F, 5.0F, 600.0F, "%.0f m");
            changed |= ImGui::SliderFloat("Aggression##ai", &value.aggression, 0.0F, 1.0F);
            changed |= ImGui::SliderFloat("Courage##ai", &value.courage, 0.0F, 1.0F);
            ImGui::Separator();
            ImGui::TextDisabled("Teamwork");
            changed |= ImGui::Checkbox("Can Rescue##ai", &value.canRescue);
            changed |= ImGui::DragFloat("Bleed Out##ai", &value.bleedOutSeconds, 0.5F, 0.0F, 300.0F, "%.0f s");
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
                ImGui::SetTooltip("Seconds a downed agent lives without help; 0 = dies at once.\nOnly squad members can be downed (and only while another member stands).");
            changed |= ImGui::DragFloat("Downed Health##ai", &value.downedHealth, 1.0F, 1.0F, 1000.0F, "%.0f");
            changed |= ImGui::DragFloat("Revive Time##ai", &value.reviveSeconds, 0.1F, 0.5F, 30.0F, "%.1f s");
            changed |= ImGui::SliderFloat("Revived Health##ai", &value.revivedHealthFraction, 0.05F, 1.0F);
            ImGui::Separator();
            ImGui::TextDisabled("Radio & Survival");
            changed |= ImGui::Checkbox("Radio##ai", &value.radio);
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
                ImGui::SetTooltip("Makes radio check-ins (a missed reply sends others to look) and calls region alarms.\nLeaders and sentries always carry a radio.");
            changed |= ImGui::DragFloat("Check-in Interval##ai", &value.radioCheckInterval, 1.0F, 5.0F, 600.0F, "%.0f s");
            changed |= ImGui::DragInt("Magazine##ai", &value.magazineSize, 0.2F, 0, 200);
            changed |= ImGui::DragFloat("Reload Time##ai", &value.reloadSeconds, 0.05F, 0.2F, 10.0F, "%.2f s");
            changed |= ImGui::DragFloat("Bandage Time##ai", &value.bandageSeconds, 0.1F, 0.5F, 60.0F, "%.1f s");
            value.walkSpeed = std::max(0.1F, value.walkSpeed);
            value.runSpeed = std::max(value.walkSpeed, value.runSpeed);
            value.burstSize = std::max(1, value.burstSize);
            if (changed)
                scene.editor().patch<Engine::AIAgentComponent>(selected, [&](auto& component) { component = value; });
        }
    }
    if (scene.editor().valid(selected) && scene.editor().has<Engine::AIPerceivableComponent>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("AI Perceivable", "ai-perceivable", remove);
        if (remove) {
            scene.editor().remove<Engine::AIPerceivableComponent>(selected);
        } else if (open) {
            auto value = scene.editor().read<Engine::AIPerceivableComponent>(selected);
            bool changed = ImGui::Checkbox("Enabled##perceivable", &value.enabled);
            int faction = value.faction;
            if (ImGui::Combo("Faction##perceivable", &faction, "Neutral\0Player\0Enemy\0Civilian\0Ally\0\0")) {
                value.faction = static_cast<std::uint8_t>(faction);
                changed = true;
            }
            changed |= ImGui::SliderFloat("Visibility##perceivable", &value.visibility, 0.1F, 2.0F, "%.2fx");
            ImGui::TextDisabled("Camouflage: 0.5 is seen from half the distance.");
            changed |= ImGui::SliderFloat("Noise##perceivable", &value.noise, 0.0F, 3.0F, "%.2fx");
            changed |= ImGui::DragFloat("Aim Height##perceivable", &value.aimHeight, 0.01F, 0.1F, 3.0F, "%.2f m");
            changed |= ImGui::DragFloat("Head Height##perceivable", &value.headHeight, 0.01F, 0.1F, 3.0F, "%.2f m");
            changed |= ImGui::DragFloat("Priority##perceivable", &value.priority, 0.05F, 0.1F, 10.0F, "%.2f");
            if (changed)
                scene.editor().patch<Engine::AIPerceivableComponent>(selected,
                                                                     [&](auto& component) { component = value; });
        }
    }
    if (scene.editor().valid(selected) && scene.editor().has<Engine::AIPatrolRouteComponent>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("AI Patrol Route", "ai-patrol", remove);
        if (remove) {
            scene.editor().remove<Engine::AIPatrolRouteComponent>(selected);
        } else if (open) {
            auto value = scene.editor().read<Engine::AIPatrolRouteComponent>(selected);
            bool changed = ImGui::Checkbox("Loop##patrol", &value.loop);
            changed |= ImGui::Checkbox("Ping Pong##patrol", &value.pingPong);
            changed |= ImGui::Checkbox("Jog##patrol", &value.run);
            changed |= ImGui::DragFloat("Wait##patrol", &value.waitSeconds, 0.1F, 0.0F, 120.0F, "%.1f s");
            ImGui::TextDisabled("Agents reference this actor by name (AI Agent > Patrol Route). World positions:");
            int removeIndex = -1;
            for (std::size_t i = 0; i < value.points.size(); ++i) {
                ImGui::PushID(static_cast<int>(i));
                float xyz[3] = {value.points[i].x(), value.points[i].y(), value.points[i].z()};
                ImGui::SetNextItemWidth(-60.0F);
                if (ImGui::DragFloat3("##point", xyz, 0.1F)) {
                    value.points[i] = Engine::Vec3{xyz[0], xyz[1], xyz[2]};
                    changed = true;
                }
                ImGui::SameLine();
                if (ImGui::SmallButton("Remove"))
                    removeIndex = static_cast<int>(i);
                ImGui::PopID();
            }
            if (removeIndex >= 0) {
                value.points.erase(value.points.begin() + removeIndex);
                changed = true;
            }
            if (ImGui::Button("Add Point##patrol")) {
                const Engine::Vec3 origin = scene.editor().read<Engine::Transform>(selected).position;
                const Engine::Vec3 last = value.points.empty() ? origin : value.points.back();
                value.points.push_back(Engine::Vec3{last.x() + 4.0F, last.y(), last.z()});
                changed = true;
            }
            if (changed)
                scene.editor().patch<Engine::AIPatrolRouteComponent>(selected,
                                                                     [&](auto& component) { component = value; });
        }
    }
    if (scene.editor().valid(selected) && scene.editor().has<Engine::NavMeshSurfaceComponent>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("NavMesh Surface", "navmesh-surface", remove);
        if (remove) {
            scene.editor().remove<Engine::NavMeshSurfaceComponent>(selected);
        } else if (open) {
            auto value = scene.editor().read<Engine::NavMeshSurfaceComponent>(selected);
            bool changed = ImGui::Checkbox("Enabled##navsurface", &value.enabled);
            int coverage = static_cast<int>(value.coverage);
            if (ImGui::Combo("Coverage##navsurface", &coverage, "Around Actors\0Whole Scene\0\0")) {
                value.coverage = static_cast<Engine::NavMeshCoverage>(coverage);
                changed = true;
            }
            ImGui::TextDisabled("Around Actors streams tiles near agents and players (open worlds).");
            changed |= ImGui::DragFloat("Stream Radius##navsurface", &value.streamRadius, 1.0F, 20.0F, 2000.0F, "%.0f m");
            changed |= ImGui::Checkbox("Rebuild On Change##navsurface", &value.trackChanges);
            changed |= ImGui::Checkbox("Generate Cover##navsurface", &value.generateCover);
            ImGui::Separator();
            ImGui::TextDisabled("Agent");
            auto& n = value.settings;
            changed |= ImGui::DragFloat("Radius##navsurface", &n.agentRadius, 0.01F, 0.1F, 2.0F, "%.2f m");
            changed |= ImGui::DragFloat("Height##navsurface", &n.agentHeight, 0.01F, 0.5F, 4.0F, "%.2f m");
            changed |= ImGui::DragFloat("Step Height##navsurface", &n.agentClimb, 0.01F, 0.0F, 1.5F, "%.2f m");
            changed |= ImGui::SliderFloat("Max Slope##navsurface", &n.agentMaxSlope, 5.0F, 80.0F, "%.0f deg");
            ImGui::Separator();
            ImGui::TextDisabled("Voxelisation (changing these rebuilds the mesh)");
            changed |= ImGui::DragFloat("Cell Size##navsurface", &n.cellSize, 0.01F, 0.1F, 1.0F, "%.2f m");
            changed |= ImGui::DragFloat("Cell Height##navsurface", &n.cellHeight, 0.01F, 0.05F, 0.5F, "%.2f m");
            changed |= ImGui::DragInt("Tile Cells##navsurface", &n.tileCells, 1.0F, 16, 256);
            changed |= ImGui::DragFloat("Height Error##navsurface", &n.maxHeightError, 0.01F, 0.02F, 1.0F, "%.2f m");
            n.agentRadius = std::max(0.1F, n.agentRadius);
            n.cellSize = std::max(0.1F, n.cellSize);
            n.cellHeight = std::max(0.05F, n.cellHeight);
            n.tileCells = std::clamp(n.tileCells, 16, 256);
            if (changed)
                scene.editor().patch<Engine::NavMeshSurfaceComponent>(selected,
                                                                      [&](auto& component) { component = value; });
        }
    }
    if (scene.editor().valid(selected) && scene.editor().has<Engine::NavMeshLinkComponent>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("NavMesh Link", "navmesh-link", remove);
        if (remove) {
            scene.editor().remove<Engine::NavMeshLinkComponent>(selected);
        } else if (open) {
            auto value = scene.editor().read<Engine::NavMeshLinkComponent>(selected);
            bool changed = ImGui::Checkbox("Enabled##navlink", &value.enabled);
            int kind = static_cast<int>(value.kind);
            if (ImGui::Combo("Kind##navlink", &kind, "Jump\0Climb\0Vault\0Drop\0Door\0Custom\0\0")) {
                value.kind = static_cast<Engine::AI::OffMeshKind>(kind);
                changed = true;
            }
            float start[3] = {value.start.x(), value.start.y(), value.start.z()};
            float end[3] = {value.end.x(), value.end.y(), value.end.z()};
            if (ImGui::DragFloat3("Start (local)##navlink", start, 0.05F)) {
                value.start = Engine::Vec3{start[0], start[1], start[2]};
                changed = true;
            }
            if (ImGui::DragFloat3("End (local)##navlink", end, 0.05F)) {
                value.end = Engine::Vec3{end[0], end[1], end[2]};
                changed = true;
            }
            changed |= ImGui::DragFloat("Snap Radius##navlink", &value.radius, 0.01F, 0.1F, 3.0F, "%.2f m");
            changed |= ImGui::Checkbox("Bidirectional##navlink", &value.bidirectional);
            if (changed)
                scene.editor().patch<Engine::NavMeshLinkComponent>(selected,
                                                                   [&](auto& component) { component = value; });
        }
    }
    if (scene.editor().valid(selected) && scene.editor().has<Engine::ThermalSignatureComponent>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("Thermal Signature", "thermal-signature", remove);
        if (remove) {
            scene.editor().remove<Engine::ThermalSignatureComponent>(selected);
        } else if (open) {
            auto thermal = scene.editor().read<Engine::ThermalSignatureComponent>(selected);
            bool changed = ImGui::Checkbox("Enabled##thermal", &thermal.enabled);
            changed |= ImGui::DragFloat("Temperature##thermal", &thermal.temperature, 0.25F, -50.0F, 600.0F, "%.1f C");
            changed |= ImGui::SliderFloat("Intensity##thermal", &thermal.intensity, 0.0F, 1.0F);
            ImGui::TextDisabled("Person ~33 C, engine ~80 C, fired barrel 60-200 C.");
            if (changed)
                scene.editor().patch<Engine::ThermalSignatureComponent>(selected,
                                                                        [&](auto& component) { component = thermal; });
        }
    }
    if (scene.editor().valid(selected) && scene.editor().has<Engine::FlipbookEmitterComponent>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("Flipbook Emitter", "flipbook-emitter", remove);
        if (remove) {
            scene.editor().remove<Engine::FlipbookEmitterComponent>(selected);
        } else if (open) {
            // Keep the UI editing a temporary copy. The component is committed
            // once, after all controls have been drawn, so observers receive one
            // coherent change notification per frame.
            const auto readScene = scene.editor();
            const auto& source = readScene.read<Engine::FlipbookEmitterComponent>(selected).emitter;
            auto emitter = source;

            bool changed = false;
            const auto drawParticleFloat = [](const char* label, const char* id, float* value, const float speed,
                                              const float min, const float max, const char* format) {
                ImGui::TextDisabled("%s", label);
                ImGui::SetNextItemWidth(-1.0F);
                return ImGui::DragFloat(id, value, speed, min, max, format);
            };

            changed |= drawParticleFloat("Spawn Rate", "##particle-spawn-rate", &emitter.spawnRate, 1.0F, 0.0F, 5000.0F,
                                         "%.0F particles/s");
            changed |= drawParticleFloat("Minimum Lifetime", "##particle-min-lifetime", &emitter.minLifeTime, 0.01F,
                                         0.0F, 60.0F, "%.2F s");
            changed |= drawParticleFloat("Maximum Lifetime", "##particle-max-lifetime", &emitter.maxLifeTime, 0.01F,
                                         0.0F, 60.0F, "%.2F s");
            changed |=
                drawParticleFloat("Minimum Size", "##particle-min-size", &emitter.minSize, 0.01F, 0.0F, 10.0F, "%.2F");
            changed |=
                drawParticleFloat("Maximum Size", "##particle-max-size", &emitter.maxSize, 0.01F, 0.0F, 10.0F, "%.2F");
            changed |= drawParticleFloat("Buoyancy", "##smoke-buoyancy", &emitter.buoyancy, 0.05F, 0.0F, 30.0F, "%.2F");
            changed |= drawParticleFloat("Air Drag", "##smoke-drag", &emitter.drag, 0.02F, 0.0F, 10.0F, "%.2F");
            changed |=
                drawParticleFloat("Turbulence", "##smoke-turbulence", &emitter.turbulence, 0.02F, 0.0F, 10.0F, "%.2F");
            changed |= drawParticleFloat("Collision Radius", "##smoke-collision-radius", &emitter.collisionRadius,
                                         0.005F, 0.0F, 2.0F, "%.3F");

            // The flipbook: an atlas in the project's Assets folder and the frames that play.
            {
                auto& flipbook = emitter.flipbook;
                char texture[256]{};
                std::snprintf(texture, sizeof(texture), "%s", flipbook.texture.c_str());
                ImGui::TextDisabled("Flipbook Texture");
                ImGui::SetNextItemWidth(-1.0F);
                if (ImGui::InputTextWithHint("##flipbook-texture", "Explosion01_5x5.tga", texture, sizeof(texture),
                                             ImGuiInputTextFlags_EnterReturnsTrue)) {
                    flipbook.texture = texture;
                    changed = true;
                }
                int grid[2] = {static_cast<int>(flipbook.columns), static_cast<int>(flipbook.rows)};
                ImGui::TextDisabled("Columns / Rows");
                ImGui::SetNextItemWidth(-1.0F);
                if (ImGui::DragInt2("##flipbook-grid", grid, 0.1F, 1, 32)) {
                    flipbook.columns = static_cast<std::uint32_t>(std::max(grid[0], 1));
                    flipbook.rows = static_cast<std::uint32_t>(std::max(grid[1], 1));
                    changed = true;
                }
                int frames[2] = {static_cast<int>(flipbook.firstFrame), static_cast<int>(flipbook.lastFrame)};
                ImGui::TextDisabled("First / Last Frame");
                ImGui::SetNextItemWidth(-1.0F);
                if (ImGui::DragInt2("##flipbook-frames", frames, 0.1F, 0, 1023)) {
                    flipbook.firstFrame = static_cast<std::uint32_t>(std::max(frames[0], 0));
                    flipbook.lastFrame = static_cast<std::uint32_t>(std::max(frames[1], 0));
                    changed = true;
                }
                changed |= drawParticleFloat("Brightness", "##flipbook-brightness", &flipbook.brightness, 0.01F, 0.0F,
                                             10.0F, "%.2F");
                changed |= drawParticleFloat("Fire Emission", "##flipbook-emission", &flipbook.emission, 0.05F, 0.0F,
                                             50.0F, "%.2F");
                changed |= drawParticleFloat("Ambient Influence", "##flipbook-ambient", &flipbook.ambientInfluence, 0.01F,
                                             0.0F, 1.0F, "%.2F");
                const std::uint32_t frameLimit = std::max(flipbook.columns * flipbook.rows, 1U) - 1U;
                flipbook.lastFrame = std::min(std::max(flipbook.lastFrame, flipbook.firstFrame), frameLimit);
                flipbook.firstFrame = std::min(flipbook.firstFrame, flipbook.lastFrame);
            }

            float minVelocity[3] = {emitter.minVelocity.x(), emitter.minVelocity.y(), emitter.minVelocity.z()};
            float maxVelocity[3] = {emitter.maxVelocity.x(), emitter.maxVelocity.y(), emitter.maxVelocity.z()};
            if (ImGui::DragFloat3("Min Velocity", minVelocity, 0.05F, -100.0F, 100.0F)) {
                emitter.minVelocity = {minVelocity[0], minVelocity[1], minVelocity[2]};
                changed = true;
            }
            if (ImGui::DragFloat3("Max Velocity", maxVelocity, 0.05F, -100.0F, 100.0F)) {
                emitter.maxVelocity = {maxVelocity[0], maxVelocity[1], maxVelocity[2]};
                changed = true;
            }

            float color[4] = {emitter.color.r(), emitter.color.g(), emitter.color.b(), emitter.color.a()};
            ImGui::TextDisabled("Color");
            ImGui::SetNextItemWidth(-1.0F);
            if (ImGui::ColorEdit4("##particle-color", color, ImGuiColorEditFlags_AlphaBar)) {
                emitter.color = Engine::Color{color[0], color[1], color[2], color[3]};
                changed = true;
            }

            // Enforce valid ranges even when values are entered from the keyboard.
            emitter.minLifeTime = std::max(0.0F, emitter.minLifeTime);
            emitter.maxLifeTime = std::max(emitter.minLifeTime, emitter.maxLifeTime);
            emitter.minSize = std::max(0.0F, emitter.minSize);
            emitter.maxSize = std::max(emitter.minSize, emitter.maxSize);
            emitter.spawnRate = std::max(0.0F, emitter.spawnRate);
            emitter.buoyancy = std::max(0.0F, emitter.buoyancy);
            emitter.drag = std::max(0.0F, emitter.drag);
            emitter.turbulence = std::max(0.0F, emitter.turbulence);
            emitter.collisionRadius = std::max(0.0F, emitter.collisionRadius);

            if (changed) {
                scene.editor().patch<Engine::FlipbookEmitterComponent>(
                    selected, [&](auto& component) { component.emitter = emitter; });
            }
        }
    }
    if (scene.editor().valid(selected) && scene.editor().has<Engine::ProceduralCloudComponent>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("Procedural Cloud", "procedural-cloud", remove);
        if (remove) {
            scene.editor().remove<Engine::ProceduralCloudComponent>(selected);
            // Procedural Cloud creates its renderable mesh as a companion
            // component; remove that generated renderer as part of the same
            // user-facing operation.
            if (scene.editor().has<Engine::MeshRenderer>(selected)) {
                scene.editor().remove<Engine::MeshRenderer>(selected);
            }
        } else if (open) {
            const auto readScene = scene.editor();
            auto cloud = readScene.read<Engine::ProceduralCloudComponent>(selected);
            bool changed = false;
            int seed = static_cast<int>(cloud.seed);
            int puffCount = static_cast<int>(cloud.puffCount);
            changed |= ImGui::DragInt("Seed", &seed, 1.0F, 1, 2'000'000'000);
            changed |= ImGui::SliderInt("Puff Count", &puffCount, 1, 128);
            float dimensions[3] = {cloud.dimensions.x(), cloud.dimensions.y(), cloud.dimensions.z()};
            changed |= ImGui::DragFloat3("Dimensions", dimensions, 0.1F, 0.1F, 200.0F, "%.1f");
            changed |= ImGui::DragFloat("Puff Radius", &cloud.puffRadius, 0.02F, 0.05F, 20.0F, "%.2f");
            ImGui::TextDisabled("Regenerated deterministically after each change.");
            if (changed) {
                cloud.seed = static_cast<std::uint32_t>(std::max(seed, 1));
                cloud.puffCount = static_cast<std::uint32_t>(std::clamp(puffCount, 1, 128));
                cloud.dimensions = {std::max(dimensions[0], 0.1F), std::max(dimensions[1], 0.1F),
                                    std::max(dimensions[2], 0.1F)};
                cloud.puffRadius = std::max(cloud.puffRadius, 0.05F);
                scene.editor().patch<Engine::ProceduralCloudComponent>(selected,
                                                                       [&](auto& component) { component = cloud; });
                scene.editor().patch<Engine::MeshRenderer>(selected, [&](auto& renderer) {
                    renderer.mesh = std::make_shared<Engine::Mesh>(Engine::ProceduralCloud::createMesh(cloud));
                });
            }
        }
    }
    if (scene.editor().valid(selected) && scene.editor().has<Engine::ScriptComponent>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("Script", "script", remove);
        if (remove) {
            scene.editor().remove<Engine::ScriptComponent>(selected);
        } else if (open) {
            const auto readScene = scene.editor();
            const auto& script = readScene.read<Engine::ScriptComponent>(selected);
            char className[260]{};
            std::snprintf(className, sizeof(className), "%s", script.className.c_str());
            ImGui::TextDisabled("C++ script class");
            ImGui::SetNextItemWidth(-1.0F);
            if (ImGui::InputText("##script-class", className, sizeof(className))) {
                scene.editor().patch<Engine::ScriptComponent>(selected, [&](auto& value) {
                    value.className = className;
                    value.reset();
                });
            }
            bool enabled = script.enabled;
            if (ImGui::Checkbox("Enabled##script", &enabled)) {
                scene.editor().patch<Engine::ScriptComponent>(selected, [&](auto& value) { value.enabled = enabled; });
            }
            const auto* descriptor = Engine::ScriptRegistry::instance().descriptor(script.className);
            if (descriptor == nullptr) {
                ImGui::TextWrapped(
                    "Script class is not loaded. Check the Console for script build or module load errors.");
            }
            if (descriptor != nullptr) {
                for (const auto& field : descriptor->fields) {
                    if (Engine::findScriptAttribute<Engine::ScriptHideInInspectorAttribute>(field) != nullptr)
                        continue;
                    if (const auto* space = Engine::findScriptAttribute<Engine::ScriptSpaceAttribute>(field))
                        ImGui::Dummy({0.0F, space->pixels});
                    if (const auto* header = Engine::findScriptAttribute<Engine::ScriptHeaderAttribute>(field)) {
                        ImGui::SeparatorText(header->text.c_str());
                    }
                    const auto found = script.fields.find(field.name);
                    Engine::ScriptFieldValue value = found == script.fields.end() ? field.defaultValue : found->second;
                    Engine::ScriptFieldValue edited = value;
                    bool changed = false;
                    const bool readOnly =
                        Engine::findScriptAttribute<Engine::ScriptReadOnlyAttribute>(field) != nullptr;
                    const auto* displayName = Engine::findScriptAttribute<Engine::ScriptDisplayNameAttribute>(field);
                    const char* label = displayName != nullptr ? displayName->text.c_str() : field.name.c_str();
                    ImGui::BeginDisabled(readOnly);
                    switch (field.type) {
                    case Engine::ScriptFieldType::Bool:
                        if (auto* v = std::get_if<bool>(&edited))
                            changed = ImGui::Checkbox(label, v);
                        break;
                    case Engine::ScriptFieldType::Int:
                        if (auto* v = std::get_if<int>(&edited)) {
                            if (const auto* range = Engine::findScriptAttribute<Engine::ScriptRangeAttribute>(field)) {
                                changed = ImGui::SliderInt(label, v, static_cast<int>(range->min),
                                                           static_cast<int>(range->max));
                            } else {
                                const auto* step = Engine::findScriptAttribute<Engine::ScriptStepAttribute>(field);
                                const auto* minimum = Engine::findScriptAttribute<Engine::ScriptMinAttribute>(field);
                                const auto* maximum = Engine::findScriptAttribute<Engine::ScriptMaxAttribute>(field);
                                if (minimum != nullptr || maximum != nullptr) {
                                    changed = ImGui::DragInt(
                                        label, v, step != nullptr ? static_cast<float>(step->value) : 1.0F,
                                        minimum != nullptr ? static_cast<int>(minimum->value) : INT_MIN,
                                        maximum != nullptr ? static_cast<int>(maximum->value) : INT_MAX);
                                } else
                                    changed = ImGui::DragInt(label, v,
                                                             step != nullptr ? static_cast<float>(step->value) : 1.0F);
                            }
                        }
                        break;
                    case Engine::ScriptFieldType::Float:
                        if (auto* v = std::get_if<float>(&edited)) {
                            const bool percentage =
                                Engine::findScriptAttribute<Engine::ScriptPercentageAttribute>(field) != nullptr;
                            const bool angle =
                                Engine::findScriptAttribute<Engine::ScriptAngleAttribute>(field) != nullptr;
                            float displayValue = percentage ? *v * 100.0F : *v;
                            const float displayScale = percentage ? 100.0F : 1.0F;
                            const char* format = percentage ? "%.1f%%" : (angle ? "%.1f deg" : "%.3f");
                            if (const auto* range = Engine::findScriptAttribute<Engine::ScriptRangeAttribute>(field)) {
                                changed = ImGui::SliderFloat(label, &displayValue,
                                                             static_cast<float>(range->min) * displayScale,
                                                             static_cast<float>(range->max) * displayScale, format);
                            } else {
                                const auto* step = Engine::findScriptAttribute<Engine::ScriptStepAttribute>(field);
                                const auto* minimum = Engine::findScriptAttribute<Engine::ScriptMinAttribute>(field);
                                const auto* maximum = Engine::findScriptAttribute<Engine::ScriptMaxAttribute>(field);
                                if (minimum != nullptr || maximum != nullptr) {
                                    changed = ImGui::DragFloat(
                                        label, &displayValue,
                                        (step != nullptr ? static_cast<float>(step->value) : 0.05F) * displayScale,
                                        minimum != nullptr ? static_cast<float>(minimum->value) * displayScale
                                                           : -FLT_MAX,
                                        maximum != nullptr ? static_cast<float>(maximum->value) * displayScale
                                                           : FLT_MAX,
                                        format);
                                } else
                                    changed = ImGui::DragFloat(
                                        label, &displayValue,
                                        (step != nullptr ? static_cast<float>(step->value) : 0.05F) * displayScale,
                                        0.0F, 0.0F, format);
                            }
                            *v = percentage ? displayValue / 100.0F : displayValue;
                        }
                        break;
                    case Engine::ScriptFieldType::Double: {
                        if (auto* v = std::get_if<double>(&edited)) {
                            float converted = static_cast<float>(*v);
                            changed = ImGui::DragFloat(label, &converted, 0.05F);
                            *v = converted;
                        }
                        break;
                    }
                    case Engine::ScriptFieldType::Vec3:
                        if (auto* v = std::get_if<Engine::Vec3>(&edited)) {
                            float values[3] = {v->x(), v->y(), v->z()};
                            if (ImGui::DragFloat3(label, values, 0.05F)) {
                                *v = {values[0], values[1], values[2]};
                                changed = true;
                            }
                        }
                        break;
                    case Engine::ScriptFieldType::Color:
                        if (auto* v = std::get_if<Engine::Color>(&edited)) {
                            float values[4] = {v->r(), v->g(), v->b(), v->a()};
                            if (ImGui::ColorEdit4(label, values)) {
                                *v = {values[0], values[1], values[2], values[3]};
                                changed = true;
                            }
                        }
                        break;
                    case Engine::ScriptFieldType::String: {
                        auto* v = std::get_if<std::string>(&edited);
                        char buffer[512]{};
                        if (v != nullptr) {
                            std::snprintf(buffer, sizeof(buffer), "%s", v->c_str());
                            const auto* multiline =
                                Engine::findScriptAttribute<Engine::ScriptMultilineAttribute>(field);
                            if (multiline != nullptr) {
                                if (ImGui::InputTextMultiline(label, buffer, sizeof(buffer),
                                                              {0.0F, ImGui::GetTextLineHeight() * multiline->lines})) {
                                    *v = buffer;
                                    changed = true;
                                }
                            } else if (ImGui::InputText(label, buffer, sizeof(buffer))) {
                                *v = buffer;
                                changed = true;
                            }
                        }
                        break;
                    }
                    }
                    ImGui::EndDisabled();
                    if (const auto* tooltip = Engine::findScriptAttribute<Engine::ScriptTooltipAttribute>(field);
                        tooltip != nullptr && ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("%s", tooltip->text.c_str());
                    }
                    if (changed)
                        scene.editor().patch<Engine::ScriptComponent>(
                            selected, [&](auto& component) { component.fields[field.name] = edited; });
                }
            }
        }
    }
    if (scene.editor().valid(selected) && scene.editor().has<Engine::ColliderComponent>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("Collider", "collider", remove);
        if (remove) {
            scene.editor().remove<Engine::ColliderComponent>(selected);
        } else if (open) {
            const auto collider = scene.editor().read<Engine::ColliderComponent>(selected);
            int shape = static_cast<int>(collider.shape.index());
            const char* shapeNames[] = {"Box", "Sphere", "Capsule", "Ramp", "Mesh"};
            const bool hasMesh = scene.editor().has<Engine::MeshRenderer>(selected) &&
                                 scene.editor().read<Engine::MeshRenderer>(selected).hasMesh();
            const bool hasBody = scene.editor().has<Engine::RigidbodyComponent>(selected);
            const Engine::RigidbodyType bodyType = hasBody
                                                       ? scene.editor().read<Engine::RigidbodyComponent>(selected).type
                                                       : Engine::RigidbodyType::Static;
            bool changed = false;

            ImGui::TextDisabled("Geometry");
            ImGui::SetNextItemWidth(-1.0F);
            if (ImGui::BeginCombo("Shape##collider", shapeNames[shape])) {
                for (int index = 0; index < 5; ++index) {
                    const bool unavailable = index == 4 && !hasMesh;
                    if (unavailable)
                        ImGui::BeginDisabled();
                    if (ImGui::Selectable(shapeNames[index], shape == index)) {
                        shape = index;
                        changed = true;
                    }
                    if (unavailable)
                        ImGui::EndDisabled();
                }
                ImGui::EndCombo();
            }

            auto value = collider;
            if (shape != static_cast<int>(value.shape.index())) {
                value.shape = shape == 0   ? Engine::ColliderShape{Engine::BoxCollider{}}
                              : shape == 1 ? Engine::ColliderShape{Engine::SphereCollider{}}
                              : shape == 2 ? Engine::ColliderShape{Engine::CapsuleCollider{}}
                              : shape == 3 ? Engine::ColliderShape{Engine::RampCollider{}}
                                           : Engine::ColliderShape{Engine::MeshCollider{
                                                 scene.editor().read<Engine::MeshRenderer>(selected).mesh.source()}};
            }

            ImGui::TextDisabled("Local offset");
            float offset[3] = {value.offset.x(), value.offset.y(), value.offset.z()};
            ImGui::SetNextItemWidth(-1.0F);
            if (ImGui::DragFloat3("Offset##collider", offset, 0.05F)) {
                value.offset = {offset[0], offset[1], offset[2]};
                changed = true;
            }
            std::visit(
                [&]<typename T>(T& colliderShape) {
                    using Shape = std::decay_t<T>;
                    if constexpr (std::is_same_v<Shape, Engine::BoxCollider> ||
                                  std::is_same_v<Shape, Engine::RampCollider>) {
                        float extents[3] = {colliderShape.halfExtents.x(), colliderShape.halfExtents.y(),
                                            colliderShape.halfExtents.z()};
                        ImGui::TextDisabled("Half extents");
                        ImGui::SetNextItemWidth(-1.0F);
                        if (ImGui::DragFloat3("##collider-half-extents", extents, 0.05F, 0.001F, 1000.0F)) {
                            colliderShape.halfExtents = {std::max(0.001F, extents[0]), std::max(0.001F, extents[1]),
                                                         std::max(0.001F, extents[2])};
                            changed = true;
                        }
                        if constexpr (std::is_same_v<Shape, Engine::RampCollider>) {
                            ImGui::TextDisabled("Slope rises along local +Z.");
                        }
                    } else if constexpr (std::is_same_v<Shape, Engine::SphereCollider>) {
                        changed |= ImGui::DragFloat("Radius##collider", &colliderShape.radius, 0.05F, 0.001F, 1000.0F);
                        colliderShape.radius = std::max(0.001F, colliderShape.radius);
                    } else if constexpr (std::is_same_v<Shape, Engine::CapsuleCollider>) {
                        changed |= ImGui::DragFloat("Radius##collider", &colliderShape.radius, 0.05F, 0.001F, 1000.0F);
                        changed |=
                            ImGui::DragFloat("Total Height##collider", &colliderShape.height, 0.05F, 0.001F, 1000.0F);
                        colliderShape.radius = std::max(0.001F, colliderShape.radius);
                        colliderShape.height = std::max(colliderShape.radius * 2.0F, colliderShape.height);
                    } else if constexpr (std::is_same_v<Shape, Engine::MeshCollider>) {
                        const char* mode = bodyType == Engine::RigidbodyType::Dynamic
                                               ? "Dynamic body: convex hull (bounds fallback)."
                                               : "Static body: exact triangle mesh.";
                        ImGui::TextDisabled("%s", mode);
                    }
                },
                value.shape);

            ImGui::Separator();
            ImGui::TextDisabled("Simulation");
            changed |= ImGui::Checkbox("Trigger (query only)##collider", &value.isTrigger);
            if (value.isTrigger) {
                ImGui::TextDisabled("Triggers receive queries but do not block bodies.");
            }

            ImGui::Separator();
            ImGui::TextDisabled("Material");
            changed |=
                ImGui::DragFloat("Static / dynamic friction##collider", &value.friction, 0.01F, 0.0F, 10.0F, "%.2f");
            changed |= Editor::Controls::sliderFloat("Restitution##collider", &value.restitution, 0.0F, 1.0F, "%.2f");
            value.friction = std::max(0.0F, value.friction);
            value.restitution = std::clamp(value.restitution, 0.0F, 1.0F);
            if (changed) {
                scene.editor().patch<Engine::ColliderComponent>(selected, [&](auto& component) { component = value; });
            }
        }
    }
    if (scene.editor().valid(selected) && scene.editor().has<Engine::RigidbodyComponent>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("Rigidbody", "rigidbody", remove);
        if (remove) {
            scene.editor().remove<Engine::RigidbodyComponent>(selected);
        } else if (open) {
            const auto rigidbody = scene.editor().read<Engine::RigidbodyComponent>(selected);
            auto value = rigidbody;
            int type = static_cast<int>(value.type);
            const char* typeNames[] = {"Static", "Dynamic", "Kinematic"};
            ImGui::TextDisabled("Body type");
            ImGui::SetNextItemWidth(-1.0F);
            if (ImGui::BeginCombo("Type##rigidbody", typeNames[type])) {
                for (int index = 0; index < 3; ++index) {
                    if (ImGui::Selectable(typeNames[index], type == index))
                        type = index;
                }
                ImGui::EndCombo();
            }
            value.type = static_cast<Engine::RigidbodyType>(type);
            bool changed = value.type != rigidbody.type;
            const bool dynamic = value.type == Engine::RigidbodyType::Dynamic;
            const bool kinematic = value.type == Engine::RigidbodyType::Kinematic;
            ImGui::TextDisabled(dynamic     ? "Simulated by the physics system."
                                : kinematic ? "Driven by Transform; pushes dynamic bodies."
                                            : "Fixed collision geometry.");

            ImGui::Separator();
            ImGui::TextDisabled("Motion");
            if (!dynamic)
                ImGui::BeginDisabled();
            changed |= ImGui::Checkbox("Use Gravity##rigidbody", &value.useGravity);
            changed |= ImGui::DragFloat("Mass##rigidbody", &value.mass, 0.05F, 0.001F, 100000.0F, "%.3f kg");
            changed |= ImGui::DragFloat("Linear Damping##rigidbody", &value.linearDamping, 0.01F, 0.0F, 100.0F, "%.3f");
            changed |=
                ImGui::DragFloat("Angular Damping##rigidbody", &value.angularDamping, 0.01F, 0.0F, 100.0F, "%.3f");
            changed |= ImGui::Checkbox("Lock Rotation##rigidbody", &value.fixedRotation);
            if (!dynamic)
                ImGui::EndDisabled();

            value.mass = std::max(0.001F, value.mass);
            value.linearDamping = std::max(0.0F, value.linearDamping);
            value.angularDamping = std::max(0.0F, value.angularDamping);
            if (changed) {
                scene.editor().patch<Engine::RigidbodyComponent>(selected, [&](auto& component) { component = value; });
            }
        }
    }
    if (scene.editor().valid(selected) && scene.editor().has<Engine::CharacterControllerComponent>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("Character Controller", "character", remove);
        if (remove) {
            scene.editor().remove<Engine::CharacterControllerComponent>(selected);
        } else if (open) {
            auto value = scene.editor().read<Engine::CharacterControllerComponent>(selected);
            ImGui::TextDisabled("Kinematic capsule; Transform position is the foot.");
            ImGui::Separator();
            ImGui::TextDisabled("Capsule");
            bool changed = ImGui::DragFloat("Radius##character", &value.radius, 0.01F, 0.05F, 2.0F, "%.2f m");
            changed |= ImGui::DragFloat("Height##character", &value.height, 0.01F, 0.2F, 5.0F, "%.2f m");
            changed |= ImGui::DragFloat("Crouch Height##character", &value.crouchHeight, 0.01F, 0.2F, 5.0F, "%.2f m");
            changed |= ImGui::DragFloat("Skin Width##character", &value.skinWidth, 0.001F, 0.001F, 0.5F, "%.3f m");
            ImGui::Separator();
            ImGui::TextDisabled("Movement");
            changed |= ImGui::DragFloat("Step Offset##character", &value.stepOffset, 0.01F, 0.0F, 2.0F, "%.2f m");
            changed |= ImGui::SliderFloat("Slope Limit##character", &value.slopeLimit, 0.0F, 89.0F, "%.0f deg");
            changed |= ImGui::DragFloat("Gravity Scale##character", &value.gravityScale, 0.01F, 0.0F, 10.0F, "%.2f");
            changed |= ImGui::DragFloat("Push Force##character", &value.pushForce, 1.0F, 0.0F, 10000.0F, "%.0f N");
            value.radius = std::max(0.05F, value.radius);
            value.height = std::max(value.height, 2.0F * value.radius + 0.01F);
            value.crouchHeight = std::clamp(value.crouchHeight, 2.0F * value.radius + 0.01F, value.height);
            value.skinWidth = std::max(0.001F, value.skinWidth);
            value.stepOffset = std::max(0.0F, value.stepOffset);
            value.pushForce = std::max(0.0F, value.pushForce);
            if (scene.editor().has<Engine::ColliderComponent>(selected) ||
                scene.editor().has<Engine::RigidbodyComponent>(selected))
                ImGui::TextColored({1.0F, 0.7F, 0.3F, 1.0F}, "Collider/Rigidbody are ignored on characters.");
            if (changed) {
                scene.editor().patch<Engine::CharacterControllerComponent>(selected,
                                                                           [&](auto& component) { component = value; });
            }
        }
    }
    if (scene.editor().valid(selected) && scene.editor().has<Engine::DestructibleComponent>(selected)) {
        bool remove = false;
        const bool open = drawRemovableComponentHeader("Destructible", "destructible", remove);
        if (remove) {
            scene.editor().remove<Engine::DestructibleComponent>(selected);
        } else if (open) {
            auto value = scene.editor().read<Engine::DestructibleComponent>(selected);
            ImGui::TextDisabled("Splits into chunks in Play; damage and debris persist.");
            ImGui::Separator();
            bool changed = false;
            int mode = static_cast<int>(value.mode);
            constexpr const char* modes[] = {"Voronoi (this mesh)", "Children (authored blocks)"};
            if (ImGui::Combo("Chunks##destructible", &mode, modes, 2)) {
                value.mode = static_cast<Engine::FractureMode>(mode);
                changed = true;
            }
            if (value.mode == Engine::FractureMode::Voronoi) {
                int pieces = static_cast<int>(value.pieces);
                if (ImGui::SliderInt("Pieces##destructible", &pieces, 2, 256)) {
                    value.pieces = static_cast<std::uint32_t>(pieces);
                    changed = true;
                }
                int seed = static_cast<int>(value.seed);
                if (ImGui::DragInt("Seed##destructible", &seed, 1.0F, 0, 1 << 30)) {
                    value.seed = static_cast<std::uint32_t>(std::max(seed, 0));
                    changed = true;
                }
            }
            int material = static_cast<int>(value.material);
            constexpr const char* materials[] = {"Concrete", "Brick", "Wood", "Metal", "Glass", "Custom"};
            if (ImGui::Combo("Material##destructible", &material, materials, 6)) {
                value.material = static_cast<Engine::DestructibleMaterial>(material);
                changed = true;
            }
            if (value.material == Engine::DestructibleMaterial::Custom) {
                changed |= ImGui::DragFloat("Density##destructible", &value.density, 10.0F, 1.0F, 20000.0F,
                                            "%.0f kg/m3");
                changed |= ImGui::DragFloat("Toughness##destructible", &value.toughness, 10.0F, 1.0F, 100000.0F,
                                            "%.0f HP/m3");
                changed |= ImGui::DragFloat("Bond Strength##destructible", &value.bondStrength, 1000.0F, 0.0F,
                                            1.0e7F, "%.0f Pa");
            }
            ImGui::Separator();
            changed |= ImGui::Checkbox("Anchored to Ground##destructible", &value.anchorToGround);
            if (value.anchorToGround)
                changed |= ImGui::DragFloat("Anchor Tolerance##destructible", &value.anchorTolerance, 0.005F, 0.0F,
                                            2.0F, "%.3f m");
            changed |= ImGui::DragFloat("Min Debris Size##destructible", &value.minDebrisSize, 0.005F, 0.0F, 2.0F,
                                        "%.3f m");
            changed |= ImGui::Checkbox("Persistent##destructible", &value.persistent);
            if (value.mode == Engine::FractureMode::Voronoi &&
                !scene.editor().has<Engine::MeshRenderer>(selected))
                ImGui::TextColored({1.0F, 0.7F, 0.3F, 1.0F}, "Voronoi mode needs a Mesh Renderer.");
            if (changed) {
                value.pieces = std::clamp<std::uint32_t>(value.pieces, 1U, 512U);
                value.density = std::max(value.density, 1.0F);
                value.toughness = std::max(value.toughness, 1.0F);
                value.bondStrength = std::max(value.bondStrength, 0.0F);
                scene.editor().patch<Engine::DestructibleComponent>(selected,
                                                                    [&](auto& component) { component = value; });
            }
        }
    }
    ImGui::Spacing();
    ImGui::PushStyleColor(ImGuiCol_Button, EditorUI::colors().accentMuted);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, EditorUI::withAlpha(EditorUI::colors().accent, 0.42F));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, EditorUI::withAlpha(EditorUI::colors().accent, 0.55F));
    ImGui::PushStyleColor(ImGuiCol_Text, EditorUI::colors().accentHover);
    if (EditorButton("+  Add Component", {-1.0F, ImGui::GetFrameHeight() * 1.25F}).draw()) {
        ImGui::OpenPopup("Add Component");
    }
    ImGui::PopStyleColor(4);
    // A popup retains its previous auto-fit size. Force a usable picker size
    // every frame so a popup first opened before scripts were loaded does not
    // remain a narrow menu.
    ImGui::SetNextWindowSize({520.0F, 560.0F}, ImGuiCond_Always);
    if (ImGui::BeginPopup("Add Component")) {
        // The popup deliberately knows nothing about concrete ECS types. New
        // components appear here solely by registering a descriptor.
        static char componentSearch[128]{};
        if (ImGui::IsWindowAppearing())
            ImGui::SetKeyboardFocusHere();
        EditorUI::searchBox("##component-search", "Search components...", componentSearch, sizeof(componentSearch));
        ImGui::Separator();
        ImGui::BeginChild("##add-component-results", {0.0F, 0.0F}, false);

        std::string_view previousCategory;
        bool found = false;
        for (const Editor::ComponentDescriptor& descriptor : Editor::ComponentRegistry::instance().components()) {
            if (!containsCaseInsensitive(descriptor.name.data(), componentSearch) &&
                !containsCaseInsensitive(descriptor.category.data(), componentSearch)) {
                continue;
            }
            found = true;
            if (previousCategory != descriptor.category) {
                if (!previousCategory.empty())
                    ImGui::Spacing();
                const std::string category{descriptor.category};
                ImGui::SeparatorText(category.c_str());
                previousCategory = descriptor.category;
            }
            const bool available = descriptor.canAdd && descriptor.canAdd(scene, selected);
            if (ImGui::MenuItem(descriptor.name.data(), nullptr, false, available)) {
                descriptor.add(scene, selected);
                componentSearch[0] = '\0';
                ImGui::CloseCurrentPopup();
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip("%.*s%s", static_cast<int>(descriptor.description.size()),
                                  descriptor.description.data(),
                                  available              ? ""
                                  : descriptor.singleton ? "\nOnly one instance is allowed in a scene."
                                                         : "\nAlready added to this object.");
            }
        }

        const auto& scriptRegistry = Engine::ScriptRegistry::instance();
        const bool alreadyHasScript = scene.editor().has<Engine::ScriptComponent>(selected);
        bool scriptsHeaderDrawn = false;
        for (const std::string& className : scriptRegistry.classNames()) {
            if (!containsCaseInsensitive(className.c_str(), componentSearch))
                continue;

            if (!scriptsHeaderDrawn) {
                if (found)
                    ImGui::Spacing();
                ImGui::TextDisabled("Scripts");
                scriptsHeaderDrawn = true;
            }
            found = true;
            if (ImGui::MenuItem(className.c_str(), nullptr, false, !alreadyHasScript)) {
                Engine::ScriptComponent script{className};
                scriptRegistry.syncFields(script);
                scene.editor().add<Engine::ScriptComponent>(selected, std::move(script));
                componentSearch[0] = '\0';
                ImGui::CloseCurrentPopup();
            }
            if (alreadyHasScript && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip("Only one script can be attached to an object.");
            }
        }
        if (!found)
            ImGui::TextDisabled("No matching components.");
        ImGui::EndChild();
        ImGui::EndPopup();
    }
    if (EditorButton("New C++ Script", {-1.0F, 0.0F}).draw())
        ImGui::OpenPopup("Create C++ Script");
    if (EditorUI::beginDialog("Create C++ Script", 420.0F)) {
        static char name[128]{};
        static std::string error;
        EditorUI::dialogHeader(EditorUI::Icon::Code, EditorUI::colors().accent, "New C++ Script",
                               "Creates Assets/Scripts/<Name>.h and .cpp in the current project.");
        EditorUI::fieldLabel("Class name");
        if (ImGui::IsWindowAppearing())
            ImGui::SetKeyboardFocusHere();
        ImGui::InputTextWithHint("##script-class-name", "PlayerController", name, sizeof(name));
        if (!error.empty()) {
            EditorUI::iconLabel(EditorUI::Icon::Error, EditorUI::colors().error);
            ImGui::SameLine(0.0F, 6.0F);
            ImGui::PushTextWrapPos(0.0F);
            ImGui::TextColored(EditorUI::colors().error, "%s", error.c_str());
            ImGui::PopTextWrapPos();
        }
        EditorUI::dialogFooter(2);
        if (EditorButton("Cancel", {104.0F, 0.0F}).draw() || EditorUI::dialogEscapePressed()) {
            name[0] = '\0';
            error.clear();
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(name[0] == '\0');
        if (EditorUI::primaryButton("Create", {104.0F, 0.0F}) && EditorSceneSession::createCppScript(name, error)) {
            if (!scene.editor().has<Engine::ScriptComponent>(selected))
                scene.editor().add<Engine::ScriptComponent>(selected);
            scene.editor().patch<Engine::ScriptComponent>(selected, [&](auto& script) {
                script.className = name;
                script.reset();
            });
            name[0] = '\0';
            error.clear();
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndDisabled();
        ImGui::EndPopup();
    }
    ImGui::PopID();
    const bool consumesMouseWheel =
        ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem) && ImGui::GetIO().MouseWheel != 0.0F;
    ImGui::End();
    return consumesMouseWheel;
}
#include "Engine/ECS/Components/WindComponent.h"
