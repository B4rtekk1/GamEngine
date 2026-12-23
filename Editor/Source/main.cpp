#include "Editor/App/EditorEntityHelpers.h"
#include "Editor/App/ProjectAssets.h"
#include "Editor/Build/GameBuildPipeline.h"
#include "Editor/EditorConstants.h"
#include "Editor/EditorPreferences.h"
#include "Editor/EditorState.h"
#include "Editor/EditorUi.h"
#include "Editor/Panels/AssetDragDrop.h"
#include "Editor/Panels/AssetManagerPanel.h"
#include "Editor/Panels/ComponentsPanel.h"
#include "Editor/Panels/ConsolePanel.h"
#include "Editor/Panels/EditorSceneSession.h"
#include "Editor/Panels/EditorStyle.h"
#include "Editor/Panels/HierarchyPanel.h"
#include "Editor/Panels/ProfilerPanel.h"
#include "Editor/Panels/ShaderGraphPanel.h"
#include "Editor/Panels/TerminalPanel.h"
#include "Editor/Platform/WindowsTitleBar.h"
#include "Editor/TerrainSculptState.h"
#include "Editor/UI/EditorIcons.h"
#include "Editor/UI/EditorTheme.h"
#include "Editor/UI/EditorWidgets.h"
#include "Elements/EditorButton.h"
#include "Elements/NumericControl.h"
#include "Elements/TransformFields.h"
#include "Engine/Assets/AssetTypes.h"
#include "Engine/AI/AI.h"
#include "Engine/Effects/CombatEffects.h"
#include "Engine/Destruction/Destruction.h"
#include "Engine/Application.h"
#include "Engine/ECS/Components/TerrainStreamerComponent.h"
#include "Engine/Terrain/GaeaImporter.h"
#include "Engine/Terrain/TerrainStreaming.h"
#include "Engine/Assets/Content.h"
#include "Engine/Core/Camera.h"
#include "Engine/Core/Diagnostics.h"
#include "Engine/Core/Profiler.h"
#include "Engine/Core/SceneCamera.h"
#include "Engine/Core/Time.h"
#include "Engine/Core/Transform.h"
#include "Engine/ECS/Components/CameraComponent.h"
#include "Engine/ECS/Components/ColliderComponent.h"
#include "Engine/ECS/Components/ProceduralCloudComponent.h"
#include "Engine/ECS/Components/RigidbodyComponent.h"
#include "Engine/ECS/Components/ScriptComponent.h"
#include "Engine/ECS/Components/FlipbookEmitterComponent.h"
#include "Engine/ECS/Components/TerrainGrassComponent.h"
#include "Engine/ECS/Components/WaterBodyComponent.h"
#include "Engine/Input/Input.h"
#include "Engine/Math/AABB.h"
#include "Engine/Physics/PhysicsSystem.h"
#include "Engine/Plugins/PluginManager.h"
#include "Engine/Project.h"
#include "Engine/Renderer/Geometry/ProceduralCloud.h"
#include "Engine/Renderer/MeshRenderer.h"
#include "Engine/Renderer/Renderer.h"
#include "Engine/Renderer/ShaderGraph/ShaderGraphSerializer.h"
#include "Engine/Renderer/ShaderGraph/ShaderGraphVulkan.h"
#include "Engine/Renderer/ShaderGraph/ShaderNodeFactory.h"
#include "Engine/Scene/Components/LightComponent.h"
#include "Engine/Scene/SceneEditor.h"
#include "Engine/Scene/ScenePresets.h"
#include "Engine/Scene/SceneSerializer.h"
#include "Engine/Scripting/ScriptModuleManager.h"
#include "Engine/Scripting/ScriptRegistry.h"
#include "Engine/Scripting/ScriptSystem.h"
#include "Platform/DefaultFonts.h"
#include "Platform/RuntimePaths.h"
#include "Platform/UserPaths.h"
#include "ScreenshotWriter.h"
#include "ScriptHotReload.h"
#include "ShaderHotReload.h"
#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "imgui_impl_vulkan.h"
#include "imgui_internal.h"
#include "imnodes.h"

using Editor::EntityClipboard;
using Editor::SceneHistory;

#include "EditorActivity.h"
#include "PluginBuilder.h"
#include "PluginsPanel.h"

// EditorActivity keys of the editor's own synchronous and background work.
constexpr std::string_view PlayStopActivity = "play-stop";
constexpr std::string_view RendererReloadActivity = "renderer-reload";
constexpr std::string_view ShaderReloadActivity = "shader-reload";
constexpr std::string_view ScriptBuildActivity = "script-build";
constexpr std::string_view PluginBuildActivity = "plugin-build";

#include "EditorShell.inl"
#include "EditorViewport.inl"
#include "TerrainToolsPanel.inl"

#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
[[nodiscard]] Engine::Project createOrLoadFirstRunProject() {
    const std::filesystem::path projectsDirectory = Platform::UserPaths::documents() / "GamEngine Projects";
    const std::filesystem::path firstProject = projectsDirectory / "MyFirstProject";
    const std::filesystem::path firstManifest = firstProject / "GamEngine.project";
    if (std::filesystem::is_regular_file(firstManifest))
        return Engine::Project::load(firstManifest);

    std::filesystem::path projectDirectory = firstProject;
    std::string projectName = "MyFirstProject";
    for (std::uint32_t suffix = 2; std::filesystem::exists(projectDirectory); ++suffix) {
        projectName = "MyFirstProject " + std::to_string(suffix);
        projectDirectory = projectsDirectory / projectName;
    }
    return Engine::Project::create(projectDirectory, projectName);
}

[[nodiscard]] std::filesystem::path executableDirectory() {
    const char* const basePath = SDL_GetBasePath();
    if (basePath == nullptr)
        throw std::runtime_error("Could not determine executable directory");
    return std::filesystem::path{basePath};
}

[[nodiscard]] std::optional<std::filesystem::path>
findDevelopmentBuildDirectory(const std::filesystem::path& executableDirectory) {
    for (auto directory = executableDirectory; !directory.empty(); directory = directory.parent_path()) {
        if (std::filesystem::is_regular_file(directory / "CMakeCache.txt"))
            return directory;
        if (directory == directory.root_path())
            break;
    }
    return std::nullopt;
}

[[nodiscard]] std::optional<std::filesystem::path>
findEngineShaderDirectory(const std::filesystem::path& buildDirectory) {
    for (auto directory = std::filesystem::current_path(); !directory.empty(); directory = directory.parent_path()) {
        if (std::filesystem::is_directory(directory / "Engine" / "Shaders"))
            return directory / "Engine" / "Shaders";
        if (directory == directory.root_path())
            break;
    }
    for (auto directory = buildDirectory.parent_path(); !directory.empty(); directory = directory.parent_path()) {
        if (std::filesystem::is_directory(directory / "Engine" / "Shaders"))
            return directory / "Engine" / "Shaders";
        if (directory == directory.root_path())
            break;
    }
    return std::nullopt;
}

[[nodiscard]] std::filesystem::path findShaderGraphSourceDirectory(const std::filesystem::path& editorRoot) {
    const auto bundled = editorRoot / "ShaderSources";
    if (std::filesystem::is_regular_file(bundled / "Forward/forward_pbr.slang"))
        return bundled;

    // A portable package must never fall back to the source tree it was built
    // from. A distribution-configured Editor launched from its own build
    // directory (no ShaderSources beside it, CMakeCache.txt above it) is still
    // a development run and reads the live sources.
    bool allowSourceTree = true;
#ifdef GE_DISTRIBUTION_BUILD
    allowSourceTree = findDevelopmentBuildDirectory(editorRoot).has_value();
#endif
    const auto development = std::filesystem::path{GAMEENGINE_SOURCE_DIR} / "Engine/Shaders";
    if (allowSourceTree && std::filesystem::is_regular_file(development / "Forward/forward_pbr.slang"))
        return development;

    throw std::runtime_error("Shader Graph sources are not available. Reinstall the GamEngine Editor.");
}

[[nodiscard]] std::string buildConfigurationFromExecutableDirectory(const std::filesystem::path& executableDirectory) {
    std::string name = executableDirectory.filename().string();
    std::ranges::transform(name, name.begin(),
                           [](const unsigned char character) { return static_cast<char>(std::tolower(character)); });
    if (name == "debug")
        return "Debug";
    if (name == "release")
        return "Release";
    if (name == "relwithdebinfo")
        return "RelWithDebInfo";
    if (name == "minsizerel")
        return "MinSizeRel";
    return {};
}

[[nodiscard]] bool runCmake(const std::initializer_list<std::string_view> arguments) {
    std::vector<std::string> values{"cmake"};
    values.reserve(values.size() + arguments.size());
    for (const auto argument : arguments)
        values.emplace_back(argument);
    std::vector<char*> argv;
    argv.reserve(values.size() + 1);
    for (auto& value : values)
        argv.push_back(value.data());
    argv.push_back(nullptr);

    const SDL_PropertiesID properties = SDL_CreateProperties();
    if (!properties)
        return false;
    SDL_SetPointerProperty(properties, SDL_PROP_PROCESS_CREATE_ARGS_POINTER, argv.data());
    SDL_SetNumberProperty(properties, SDL_PROP_PROCESS_CREATE_STDOUT_NUMBER, SDL_PROCESS_STDIO_APP);
    SDL_SetBooleanProperty(properties, SDL_PROP_PROCESS_CREATE_STDERR_TO_STDOUT_BOOLEAN, true);
    SDL_Process* process = SDL_CreateProcessWithProperties(properties);
    SDL_DestroyProperties(properties);
    if (!process)
        return false;
    size_t outputSize = 0;
    int exitCode = -1;
    void* output = SDL_ReadProcess(process, &outputSize, &exitCode);
    SDL_free(output);
    SDL_DestroyProcess(process);
    return exitCode == 0;
}

[[nodiscard]] bool configureScriptBuild(const std::filesystem::path& editorRoot,
                                        const std::filesystem::path& projectRoot,
                                        const std::filesystem::path& assetRoot) {
    const auto source = editorRoot / "SDK" / "GameScripts";
    const auto sdk = editorRoot / "SDK";
    const auto build = projectRoot / "Library" / "ScriptBuild";
    if (!std::filesystem::is_regular_file(source / "CMakeLists.txt") ||
        !std::filesystem::is_regular_file(sdk / "Lib" / Platform::EngineLinkLibraryFilename))
        return false;
    // Another Editor (a package, another build) made this tree with its SDK.
    if (!Editor::resetBuildTreeForSource(build, source))
        return false;
    std::error_code error;
    std::filesystem::create_directories(build, error);
    if (error)
        return false;
    // The build tree belongs to the project. Its cache is intentionally
    // retained between Editor launches; file changes only build the target.
    if (std::filesystem::is_regular_file(build / "CMakeCache.txt")) {
        const auto globVerification = build / "CMakeFiles" / "VerifyGlobs.cmake";
        std::ifstream verification{globVerification, std::ios::binary};
        const std::string contents{std::istreambuf_iterator<char>{verification}, {}};
        // Earlier SDK revisions wrote native Windows paths into this CMake
        // script. CMake then interprets \U in a user path as an escape.
        if (contents.find('\\') != std::string::npos) {
            std::filesystem::remove_all(build, error);
            if (error)
                return false;
            std::filesystem::create_directories(build, error);
            if (error)
                return false;
        }
    }
    return runCmake({"-S", source.string(), "-B", build.string(), "-DGE_PROJECT_ROOT=" + projectRoot.string(),
                     "-DGE_ASSET_ROOT=" + assetRoot.string(), "-DGE_SDK_ROOT=" + sdk.string(),
                     "-DCMAKE_BUILD_TYPE=Release"});
}

std::filesystem::path findDefaultTerminalFont() {
    constexpr std::array<const char*, 4> candidates{
        "C:/Windows/Fonts/consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    };
    const auto font = std::ranges::find_if(candidates, [](const char* path) {
        std::error_code error;
        return std::filesystem::is_regular_file(path, error);
    });
    return font == candidates.end() ? std::filesystem::path{} : *font;
}
} // namespace
class EditorUiBackend final : public Engine::EditorUiBackend {
  public:
    bool initialize(void* window, const Engine::EditorUiInitInfo& source) override {
        if (!ImGui_ImplSDL3_InitForVulkan(static_cast<SDL_Window*>(window)))
            return false;
        ImGui_ImplVulkan_InitInfo info{};
        info.ApiVersion = VK_API_VERSION_1_3;
        info.Instance = reinterpret_cast<VkInstance>(source.instance);
        info.PhysicalDevice = reinterpret_cast<VkPhysicalDevice>(source.physicalDevice);
        info.Device = reinterpret_cast<VkDevice>(source.device);
        info.QueueFamily = source.queueFamily;
        info.Queue = reinterpret_cast<VkQueue>(source.queue);
        info.DescriptorPoolSize = 128;
        info.MinImageCount = 2;
        info.ImageCount = source.imageCount;
        const VkFormat colorFormat = static_cast<VkFormat>(source.colorFormat);
        VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachmentFormats = &colorFormat;
        info.UseDynamicRendering = true;
        info.PipelineInfoMain.RenderPass = VK_NULL_HANDLE;
        info.PipelineInfoMain.PipelineRenderingCreateInfo = rendering;
        info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
        if (!ImGui_ImplVulkan_Init(&info)) {
            ImGui_ImplSDL3_Shutdown();
            return false;
        }
        return true;
    }

    void shutdown() noexcept override {
        if (ImGui::GetCurrentContext() != nullptr && ImGui::GetIO().BackendRendererUserData != nullptr)
            ImGui_ImplVulkan_Shutdown();
        if (ImGui::GetCurrentContext() != nullptr && ImGui::GetIO().BackendPlatformUserData != nullptr)
            ImGui_ImplSDL3_Shutdown();
    }

    void processEvent(const void* event) override {
        ImGui_ImplSDL3_ProcessEvent(static_cast<const SDL_Event*>(event));
    }

    bool wantsTextInput() const override {
        return ImGui::GetIO().WantTextInput;
    }

    void newFrame() override {
        auto& io = ImGui::GetIO();
        if (Engine::Input::cursorMode() == Engine::CursorMode::Locked)
            io.ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange;
        else
            io.ConfigFlags &= ~ImGuiConfigFlags_NoMouseCursorChange;
        ImGui_ImplVulkan_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();
    }

    std::uintptr_t addTexture(const std::uint64_t imageView, const std::uint32_t imageLayout) override {
        return reinterpret_cast<std::uintptr_t>(ImGui_ImplVulkan_AddTexture(reinterpret_cast<VkImageView>(imageView),
                                                                            static_cast<VkImageLayout>(imageLayout)));
    }

    void removeTexture(const std::uintptr_t texture) noexcept override {
        ImGui_ImplVulkan_RemoveTexture(reinterpret_cast<VkDescriptorSet>(texture));
    }

    void renderDrawData(const std::uint64_t commandBuffer) override {
        ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), reinterpret_cast<VkCommandBuffer>(commandBuffer));
    }
};

// NOLINTBEGIN(readability-magic-numbers)

int main(int argc, char** argv) {
    Editor::registerBuiltinComponents();
    try {
        Engine::Diagnostics::instance().initialize(Platform::UserPaths::editorLogs(),
                                                   Engine::DiagnosticApplication::Editor, "GamEngine");
        const std::filesystem::path editorRoot = executableDirectory();
        const std::filesystem::path shaderGraphSourceDirectory = findShaderGraphSourceDirectory(editorRoot);
        std::optional<std::filesystem::path> projectPath;
        std::optional<std::filesystem::path> createProjectPath;
        for (int index = 1; index < argc; ++index) {
            if (std::string_view{argv[index]} == "--project") {
                if (++index == argc)
                    throw std::runtime_error("--project requires a file path");
                projectPath = argv[index];
            } else if (std::string_view{argv[index]} == "--create-project") {
                if (++index == argc)
                    throw std::runtime_error("--create-project requires a directory path");
                createProjectPath = argv[index];
            }
        }
        if (projectPath && createProjectPath) {
            throw std::runtime_error("Use either --project or --create-project, not both");
        }
        const Editor::EditorSession previousSession = Editor::loadSession();
        Engine::Project project = createProjectPath ? Engine::Project::create(*createProjectPath)
                                  : projectPath     ? Engine::Project::load(*projectPath)
                                  : std::filesystem::is_regular_file(previousSession.projectManifest)
                                      ? Engine::Project::load(previousSession.projectManifest)
                                      : [&] {
                                            try {
                                                return Engine::Project::discover(std::filesystem::current_path());
                                            } catch (const std::runtime_error&) {
                                                return createOrLoadFirstRunProject();
                                            }
                                        }();
        Editor::ensureProjectBrdfLut(project.assetRoot(), editorRoot);
        EditorSceneSession::setProjectRoot(project.rootPath(), project.assetRoot());
        if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS)) {
            throw std::runtime_error(SDL_GetError());
        }
        SDL_Window* window = SDL_CreateWindow((project.name() + " Editor").c_str(), EditorConstants::windowWidth,
                                              EditorConstants::windowHeight, SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE);
        if (window == nullptr) {
            throw std::runtime_error(SDL_GetError());
        }
        Editor::WindowsTitleBar titleBar;
        titleBar.attach(window);

        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImNodes::CreateContext();
        ImNodes::SetImGuiContext(ImGui::GetCurrentContext());
        ImNodes::StyleColorsDark();
        ImGuiIO& imguiIo = ImGui::GetIO();
        const std::filesystem::path statePath = Platform::UserPaths::editorState();
        std::filesystem::create_directories(statePath);
        const std::string imguiIniPath = (statePath / "imgui.ini").string();
        const bool restorePersistedLayout = std::filesystem::is_regular_file(imguiIniPath);
        imguiIo.IniFilename = imguiIniPath.c_str();
        imguiIo.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
        const std::filesystem::path uiFont = Platform::defaultUiFont();
        ImFont* defaultFont = uiFont.empty() ? imguiIo.Fonts->AddFontDefault()
                                             : imguiIo.Fonts->AddFontFromFileTTF(uiFont.string().c_str(), 16.0F);
        if (defaultFont == nullptr) {
            throw std::runtime_error("Could not load ImGui font: " + uiFont.string());
        }
        const std::filesystem::path terminalFontPath = findDefaultTerminalFont();
        ImFontConfig terminalFontConfig;
        terminalFontConfig.SizePixels = 16.0F;
        ImFont* terminalFont = terminalFontPath.empty()
                                   ? imguiIo.Fonts->AddFontDefault(&terminalFontConfig)
                                   : imguiIo.Fonts->AddFontFromFileTTF(terminalFontPath.string().c_str(), 16.0F);
        EditorStyle::apply();
        imguiIo.FontGlobalScale = Editor::loadPreferences().uiScale;
        // Scale spacing and text on HiDPI displays. ImGui rasterises fonts at
        // the scaled size, so text stays sharp instead of being stretched.
        if (const float displayScale = SDL_GetWindowDisplayScale(window); displayScale > 1.0F) {
            ImGuiStyle& style = ImGui::GetStyle();
            style.ScaleAllSizes(displayScale);
            style.FontScaleDpi = displayScale;
        }
        auto shaderGraphPanel = std::make_unique<Editor::ShaderGraphPanel>();
        Engine::ShaderGraphAsset shaderGraph{.name = "Untitled Shader Graph"};
        Engine::ShaderPinId shaderGraphPinId = 1;
        shaderGraph.nodes.push_back(
            Engine::ShaderNodeFactory::create(Engine::ShaderNodeType::SurfaceOutput, 1, shaderGraphPinId));
        shaderGraphPanel->open(shaderGraph);

        Engine::ScriptModuleManager scriptModules{Engine::ScriptRegistry::instance()};
        // Declared before the scene for the same reason as scriptModules:
        // plugin scripts in the scene run plugin code while being destroyed.
        Engine::PluginManager plugins{Engine::ScriptRegistry::instance()};
        // Engine-wide plugins beside the Editor, then the project's own.
        const auto loadPlugins = [&] {
            const auto& disabled = project.disabledPlugins();
            plugins.loadAll({editorRoot / "Plugins", project.rootPath() / "Plugins"},
                            std::unordered_set<std::string>{disabled.begin(), disabled.end()});
        };
        // Scene components can call into GameScripts.dll while being destroyed.
        // Destroy the scene before unloading the module during exception unwinding.
        Engine::ScenePreset scene;
        Engine::PhysicsSystem& physicsSystem = scene.physics().system();
        // Project plugins with a Source/ folder are compiled in the
        // background like the game's scripts, then reloaded (after Play Mode).
        std::future<Editor::PluginBuilder::Result> pluginBuild;
        bool pluginReloadPending = false;
        const auto reloadPlugins = [&] {
            plugins.unloadAll(scene);
            loadPlugins();
            Editor::ConsolePanel::info("Reloaded plugins: " + std::to_string(plugins.loadedCount()) + " loaded.");
        };
        // Returns false when every project plugin is already up to date.
        const auto startPluginBuild = [&] {
            if (pluginBuild.valid())
                return true;
            auto outdated = Editor::PluginBuilder::outdated(project.rootPath());
            if (outdated.empty())
                return false;
            std::string names;
            for (const auto& plugin : outdated)
                names += (names.empty() ? "" : ", ") + plugin.name;
            Editor::ConsolePanel::info("Building plugins: " + names);
            pluginBuild = std::async(std::launch::async, [editorRoot, root = project.rootPath(), outdated] {
                return Editor::PluginBuilder::build(editorRoot, root, outdated);
            });
            return true;
        };
        std::optional<Editor::ScriptHotReload> scriptHotReload;
        std::optional<Editor::ShaderHotReload> shaderHotReload;
        std::future<Editor::GameBuildResult> gameBuild;
        bool gameBuildRunning = false;
        std::filesystem::path scriptProjectRoot = project.rootPath();
        const std::filesystem::path scriptBuildDirectory = project.rootPath() / "Library" / "ScriptBuild";
        const std::filesystem::path modulePath =
            project.rootPath() / "Library" / "ScriptModules" / Platform::ScriptModuleFilename;
        if (!scriptModules.loadInitialModule(modulePath, Engine::ScriptModuleLoadMode::HotReload)) {
            Editor::ConsolePanel::info("No compiled game scripts module yet; it will be built for this project.");
        }
        loadPlugins();
        static_cast<void>(startPluginBuild());
        // Shader hot reload still uses the source build. C++ script hot reload
        // above is deliberately independent of whether this is a package.
        const bool portableEditor = std::filesystem::is_regular_file(editorRoot / "Tools" / "Slang" /
#ifdef _WIN32
                                                                     "slangc.exe"
#else
                                                                     "slangc"
#endif
        );
        // Configuring the script build spawns cmake and waits for it. Doing
        // that before the window exists delayed every launch by seconds, so it
        // runs in the background and hot reload is enabled once it finishes.
        std::future<bool> scriptConfigure =
            std::async(std::launch::async, [editorRoot, root = project.rootPath(), assets = project.assetRoot()] {
                return configureScriptBuild(editorRoot, root, assets);
            });
        if (!portableEditor) {
            if (const auto buildDirectory = findDevelopmentBuildDirectory(editorRoot)) {
                if (const auto shaderDirectory = findEngineShaderDirectory(*buildDirectory)) {
                    shaderHotReload.emplace(*shaderDirectory, *buildDirectory,
                                            *buildDirectory / "resources" / "shaders", editorRoot / "shaders",
                                            buildConfigurationFromExecutableDirectory(editorRoot));
                } else {
                    Editor::ConsolePanel::warning("Shader hot reload is unavailable: could not locate Engine/Shaders.");
                }
            }
        }
        Engine::Assets::Content content{project.assetRoot()};
        scene.bindContent(content); // lets runtime systems (terrain streaming) resolve project-relative paths
        content.setErrorHandler([](const std::string& message) { Editor::ConsolePanel::error("Asset: " + message); });
        const auto resolveShaderGraphMaterials = [&](const std::optional<std::filesystem::path>& updatedGraph =
                                                         std::nullopt) {
            const auto forwardTemplate = shaderGraphSourceDirectory / "Forward/forward_pbr.slang";
            const auto generatedDirectory = content.assetRoot().parent_path() / "Library/ShaderGraphs";
            std::unordered_map<std::filesystem::path, std::vector<Engine::Entity>> materialsByGraph;
            scene.editor().view<Engine::MeshRenderer>(
                [&](const Engine::Entity entity, const Engine::MeshRenderer& meshRenderer) {
                    const auto graphAsset = meshRenderer.material.shaderGraphAsset.lexically_normal();
                    if (meshRenderer.material.shaderSource == Engine::MaterialShaderSource::ShaderGraph &&
                        !graphAsset.empty() && (!updatedGraph || graphAsset == *updatedGraph)) {
                        materialsByGraph[graphAsset].push_back(entity);
                    }
                });
            for (const auto& [graphAsset, entities] : materialsByGraph) {
                auto material = scene.editor().read<Engine::MeshRenderer>(entities.front()).material;
                const auto result = Engine::ShaderGraphMaterialCompiler{}.resolve(material, content.assetRoot(),
                                                                                  forwardTemplate, generatedDirectory);
                if (result.succeeded()) {
                    for (const Engine::Entity entity : entities) {
                        scene.editor().patch<Engine::MeshRenderer>(entity, [&](Engine::MeshRenderer& meshRenderer) {
                            meshRenderer.material.shaderGraphAsset = graphAsset;
                            meshRenderer.material.shaderProgram = material.shaderProgram;
                            meshRenderer.material.shaderProgramSpirv = material.shaderProgramSpirv;
                        });
                    }
                } else {
                    for (const Engine::Entity entity : entities) {
                        scene.editor().patch<Engine::MeshRenderer>(entity, [&](Engine::MeshRenderer& meshRenderer) {
                            meshRenderer.material.shaderProgram = {};
                            meshRenderer.material.shaderProgramSpirv.clear();
                        });
                    }
                    std::string error{"Could not resolve Shader Graph material"};
                    for (const auto& diagnostic : result.diagnostics)
                        error += ": " + diagnostic.message;
                    Editor::ConsolePanel::error(error);
                }
            }
        };
        shaderGraphPanel->setSavedCallback([&](const std::filesystem::path& absolutePath) {
            const auto relativePath = absolutePath.lexically_relative(content.assetRoot()).lexically_normal();
            resolveShaderGraphMaterials(relativePath);
        });
        Editor::ConsolePanel::info("Editor started for project '" + project.name() + "'.");
        const bool restoreScene =
            !projectPath && !createProjectPath && std::filesystem::is_regular_file(previousSession.scenePath);
        // Every scene the editor opens (startup, Open Scene, Open/New Project)
        // is parsed on a worker; the UI keeps running while models decode and
        // cook. pendingScenePath names the scene in flight.
        std::filesystem::path pendingScenePath = restoreScene ? previousSession.scenePath : project.startupScene();
        bool pendingSceneIsStartup = true;
        const bool loadInitialSceneAsync = std::filesystem::is_regular_file(pendingScenePath);
        if (loadInitialSceneAsync) {
            EditorSceneSession::setScenePath(pendingScenePath);
        } else {
            EditorSceneSession::clearSavedScene();
        }
        Engine::ScriptSystem scriptSystem{Engine::ScriptRegistry::instance()};
        // The editor is the visual authoring path, so shadows must be active
        // by default. Antialiasing defaults to TAA and is overridden by the
        // startup scene when that scene stores a different mode. Occlusion
        // culling is on: the editor renders large terrain/grass scenes where
        // the Hi-Z test removes the majority of off-screen casters, and the
        // hierarchy is built for VSM regardless.
        EditorUiBackend editorUiBackend;
        Engine::Renderer renderer{Engine::RenderConfig{
            .features = Engine::RenderFeatures{.shadows = true, .occlusionCulling = true}}};
        renderer.setEditorUiBackend(&editorUiBackend);
        renderer.setProjectRoot(project.rootPath());
        renderer.initializeCore(scene, window);
        SceneHistory history;
        history.reset(scene);
        struct BackgroundSceneLoad final {
            std::unique_ptr<Engine::ScenePreset> scene;
            std::optional<Engine::AntialiasingLevel> antialiasing;
        };
        std::optional<std::future<BackgroundSceneLoad>> initialSceneLoad;
        bool startInitialSceneLoad = loadInitialSceneAsync;
        bool startEmptySceneResources = !loadInitialSceneAsync;
        bool initialSceneSyncPending = false;
        bool initialSceneFirstRenderableFramePending = false;
        std::optional<std::chrono::steady_clock::time_point> initialSceneLoadStartedAt;
        const auto reportSceneLoadStage = [](const std::string_view stage,
                                             const std::chrono::steady_clock::time_point startedAt) {
            const auto elapsed = std::chrono::steady_clock::now() - startedAt;
            const auto milliseconds = std::chrono::duration<double, std::milli>{elapsed}.count();
            Editor::ConsolePanel::info("[SceneLoad] " + std::string{stage} + ": " + std::to_string(milliseconds) +
                                       " ms");
        };
        EntityClipboard clipboard;
        Engine::Entity selectedEntity = Engine::NullEntity;
        std::vector<Engine::Entity> selectedEntities;
        // These operations change ECS topology after ImGui has captured the
        // viewport descriptor, while the renderer still owns the matching
        // render snapshot. Apply them only after that frame is submitted.
        std::vector<Engine::Entity> deferredWaterBodyRemovals;
        std::vector<Engine::Entity> deferredEntityDestructions;
        const auto deferEntityDestruction = [&](const Engine::Entity entity) {
            if (entity != Engine::NullEntity &&
                std::ranges::find(deferredEntityDestructions, entity) == deferredEntityDestructions.end()) {
                deferredEntityDestructions.push_back(entity);
            }
        };
        const auto setSelection = [&](const Engine::Entity entity) {
            selectedEntities.clear();
            if (entity != Engine::NullEntity)
                selectedEntities.push_back(entity);
            selectedEntity = entity;
            renderer.setEditorSelection(selectedEntity);
        };
        const auto toggleSelection = [&](const Engine::Entity entity) {
            if (const auto found = std::ranges::find(selectedEntities, entity); found != selectedEntities.end()) {
                selectedEntities.erase(found);
                if (selectedEntity == entity)
                    selectedEntity = selectedEntities.empty() ? Engine::NullEntity : selectedEntities.back();
            } else {
                selectedEntities.push_back(entity);
                selectedEntity = entity;
            }
            renderer.setEditorSelection(selectedEntity);
        };
        constexpr auto targetFrame = EditorConstants::targetFrameMicroseconds;
        bool running = true;
        int screenshotFramesLeft = 0;
        bool rendererReloadPending = false;
        bool playing = false;
        bool paused = false;
        bool showHierarchy = true;
        bool showViewport = true;
        bool showInspector = true;
        bool showAssetManager = true;
        bool showTerrainTools = true;
        bool showConsole = true;
        bool showShaderGraph = false;
        bool showTerminal = true;
        bool showProfiler = true;
        bool showPlugins = false;
        Editor::TerminalPanel terminal{project.rootPath(), terminalFont};
        double physicsAccumulator = 0.0;
        bool showGameView = false;
        GizmoMode gizmoMode = GizmoMode::Translate;
        SelectionTool selectionTool = SelectionTool::Rectangle;
        TerrainSculptState terrainSculpt;
        std::string playSceneSnapshot;
        std::string playModeError;
        // Replacing the registry invalidates every render-facing scene snapshot.
        // Skip rendering until reloadScene has rebuilt those resources.
        bool skipRendererFrameAfterSceneRestore = false;
        const auto requestFullSceneReload = [&] {
            setSelection(Engine::NullEntity);
            rendererReloadPending = true;
            skipRendererFrameAfterSceneRestore = true;
        };
        constexpr auto autoSaveInterval = std::chrono::seconds{30};
        auto lastAutoSaveAttempt = std::chrono::steady_clock::now();
        std::uint64_t lastPersistedSceneRevision = scene.editor().mutationRevision();
        while (running) {
            const auto start = std::chrono::steady_clock::now();
            Engine::Profiler::beginFrame();
            Engine::Renderer::beginFrame();
            // A scene opened from the menu replaces the edited scene, never
            // the Play Mode copy: adopt it once Play Mode has ended.
            const bool loadedSceneReady =
                initialSceneLoad && !(playing && !pendingSceneIsStartup) &&
                initialSceneLoad->wait_for(std::chrono::seconds::zero()) == std::future_status::ready;
            // Adopting runs renderer.reloadScene() below, which can freeze the
            // editor for seconds (textures, geometry, pipeline compilation).
            // Present one frame that says so first, then adopt.
            const bool gpuPreparationAnnounced = Editor::EditorActivity::running(Editor::EditorActivity::GpuPrepareKey);
            if (loadedSceneReady && !gpuPreparationAnnounced)
                Editor::EditorActivity::begin(Editor::EditorActivity::GpuPrepareKey,
                                              "Preparing " + pendingScenePath.filename().string() + " on GPU");
            if (loadedSceneReady && gpuPreparationAnnounced) {
                try {
                    auto loaded = initialSceneLoad->get();
                    auto& loadedScene = loaded.scene;
                    if (initialSceneLoadStartedAt) {
                        reportSceneLoadStage("CPU scene load finished", *initialSceneLoadStartedAt);
                    }
                    {
                        GE_PROFILE_SCOPE("SceneLoad.Adopt");
                        const auto stageStartedAt = std::chrono::steady_clock::now();
                        Engine::SceneSerializer::replace(scene, *loadedScene);
                        requestFullSceneReload();
                        reportSceneLoadStage("Scene adopt", stageStartedAt);
                    }
                    if (loaded.antialiasing) {
                        renderer.setAntialiasingLevel(*loaded.antialiasing);
                        rendererReloadPending = true;
                    }
                    if (!pendingSceneIsStartup) {
                        // The startup scene's sky is resolved when the
                        // renderer first builds its scene resources.
                        EditorSceneSession::markSceneSaved(pendingScenePath);
                        applyLoadedSceneEnvironment(scene, renderer, content, pendingScenePath);
                        Editor::ConsolePanel::info("Loaded scene: " + pendingScenePath.string());
                    }
                    {
                        GE_PROFILE_SCOPE("SceneLoad.ShaderGraphResolve");
                        const auto stageStartedAt = std::chrono::steady_clock::now();
                        resolveShaderGraphMaterials();
                        reportSceneLoadStage("Shader graphs ready", stageStartedAt);
                    }
                    {
                        GE_PROFILE_SCOPE("SceneLoad.HistoryReset");
                        const auto stageStartedAt = std::chrono::steady_clock::now();
                        history.reset(scene);
                        reportSceneLoadStage("History reset", stageStartedAt);
                    }
                    lastPersistedSceneRevision = scene.editor().mutationRevision();
                    initialSceneSyncPending = true;
                    Editor::ConsolePanel::info("[SceneLoad] ECS ready: " + pendingScenePath.string());
                } catch (const std::exception& error) {
                    Editor::ConsolePanel::error(std::string{pendingSceneIsStartup ? "Could not load startup scene: "
                                                                                 : "Could not load scene: "} +
                                                error.what());
                    // No renderer reload follows a failed load.
                    Editor::EditorActivity::finish(Editor::EditorActivity::GpuPrepareKey);
                }
                initialSceneLoad.reset();
            }
            if (scriptConfigure.valid() &&
                scriptConfigure.wait_for(std::chrono::seconds::zero()) == std::future_status::ready) {
                if (scriptConfigure.get()) {
                    scriptHotReload.emplace(project.assetRoot() / "Scripts", modulePath, scriptBuildDirectory,
                                            "Release");
                    scriptHotReload->requestBuild();
                    Editor::ConsolePanel::info("C++ script hot reload enabled.");
                } else {
                    Editor::ConsolePanel::warning(
                        "C++ script toolchain is unavailable. Install CMake and a C++23 compiler "
                        "(MSVC on Windows, GCC or Clang on Linux), then reopen the project.");
                }
            }
            const Engine::EditorEventState events = renderer.pollEditorEvents();
            if (events.quitRequested) {
                running = false;
            }
            // Apply Scene View navigation before drawing its gizmo. Rendering
            // later in this frame then uses this exact same camera transform.
            renderer.updateEditorSceneCameraInput();
            if (events.togglePlay) {
                if (playing) {
                    Editor::EditorActivity::begin(PlayStopActivity, "Restoring editor scene");
                    // Plugin systems still see the game's scene.
                    plugins.playStop(scene);
                }
                if (EditorSceneSession::setPlayMode(!playing, scene, playSceneSnapshot, playModeError,
                                                    EditorSceneSession::antialiasingLevel(renderer))) {
                    physicsSystem.reset();
                    playing = !playing;
                    if (playing)
                        plugins.playStart(scene);
                    if (!playing)
                        static_cast<void>(Engine::Input::setCursorMode(Engine::CursorMode::Normal));
                    if (!playing)
                        resolveShaderGraphMaterials();
                    paused = false;
                    physicsAccumulator = 0.0;
                    showGameView = playing;
                    if (!playing)
                        requestFullSceneReload();
                    Editor::ConsolePanel::info(playing ? "Entered Play mode." : "Stopped Play mode.");
                } else {
                    Editor::ConsolePanel::error("Could not change Play mode: " + playModeError);
                    Editor::EditorActivity::finish(PlayStopActivity);
                    if (playing)
                        plugins.playStart(scene);
                }
            }
            if (events.togglePause && playing) {
                paused = !paused;
                physicsAccumulator = 0.0;
            }
            if (!running) {
                break;
            }

            // Antialiasing changes recreate render-target resources. Ordinary
            // scene edits are synchronized below without rebuilding the UI or
            // swapchain.
            if (rendererReloadPending) {
                // Name the rebuild unless a scene load or Play Mode exit
                // already describes it (antialiasing changes, undo/redo).
                if (!Editor::EditorActivity::running(Editor::EditorActivity::GpuPrepareKey) &&
                    !Editor::EditorActivity::running(PlayStopActivity))
                    Editor::EditorActivity::begin(RendererReloadActivity, "Rebuilding renderer resources");
                renderer.reloadScene(scene, window);
                rendererReloadPending = false;
                // The scene load's ECS adoption above requested this reload.
                if (!initialSceneLoad)
                    Editor::EditorActivity::finish(Editor::EditorActivity::GpuPrepareKey);
                Editor::EditorActivity::finish(PlayStopActivity);
                Editor::EditorActivity::finish(RendererReloadActivity);
            }

            Editor::EditorActivity::track(Editor::EditorActivity::SceneLoadKey,
                                          initialSceneLoad.has_value() || startInitialSceneLoad,
                                          "Loading " + pendingScenePath.filename().string());
            Editor::EditorActivity::track(ScriptBuildActivity, scriptHotReload && scriptHotReload->building(),
                                          "Compiling C++ scripts");
            if (pluginBuild.valid() &&
                pluginBuild.wait_for(std::chrono::seconds::zero()) == std::future_status::ready) {
                const auto result = pluginBuild.get();
                for (const auto& name : result.built)
                    Editor::ConsolePanel::info("Built plugin " + name + ".");
                for (const auto& failure : result.failures) {
                    // The tail of the CMake output holds the compiler errors.
                    constexpr std::size_t MaximumOutput = 4000;
                    const std::string& output = failure.output;
                    Editor::ConsolePanel::error("Could not build plugin " + failure.plugin + ":\n" +
                                                (output.size() > MaximumOutput
                                                     ? "..." + output.substr(output.size() - MaximumOutput)
                                                     : output));
                }
                pluginReloadPending = true;
            }
            Editor::EditorActivity::track(PluginBuildActivity, pluginBuild.valid(), "Building plugins");
            if (pluginReloadPending && !playing) {
                pluginReloadPending = false;
                reloadPlugins();
            }

            const std::uint64_t sceneStructureBeforeUi = scene.editor().structuralRevision();
            renderer.beginEditorUiFrame();
            bool antialiasingChanged = false;
            bool sceneLoaded = false;
            bool sceneSaved = false;
            bool sceneDeleted = false;
            bool playToggleRequested = false;
            bool pauseToggleRequested = false;
            bool restartRequested = false;
            bool undoRequested = false;
            bool redoRequested = false;
            bool copyRequested = false;
            bool pasteRequested = false;
            bool duplicateRequested = false;
            bool resetHistoryRequested = false;
            bool gameBuildRequested = false;
            EditorMenuActions menuActions;
            menuActions.currentGizmo = static_cast<int>(gizmoMode);
            menuActions.currentSelectionTool = static_cast<int>(selectionTool);
            menuActions.showPlugins = &showPlugins;
            if (const Engine::Entity created = drawEditorMenuBar(
                    scene, renderer, content, project, editorRoot, titleBar, antialiasingChanged, sceneLoaded,
                    sceneSaved, sceneDeleted, playing, paused, playToggleRequested, pauseToggleRequested,
                    restartRequested, history.canUndo(), history.canRedo(), clipboard.canPaste(scene), undoRequested,
                    redoRequested, copyRequested, pasteRequested, duplicateRequested, resetHistoryRequested,
                    showHierarchy, showViewport, showInspector, showAssetManager, showTerrainTools, showConsole,
                    showTerminal, showShaderGraph, showProfiler, gameBuildRequested, menuActions);
                created != Engine::NullEntity) {
                setSelection(created);
            }
            if (resetHistoryRequested) {
                history.reset(scene);
            }
            if (!menuActions.backgroundSceneLoad.empty()) {
                if (initialSceneLoad || startInitialSceneLoad) {
                    Editor::ConsolePanel::warning("A scene is still loading; try again when it has finished.");
                } else {
                    pendingScenePath = menuActions.backgroundSceneLoad;
                    pendingSceneIsStartup = false;
                    startInitialSceneLoad = true;
                }
            }
            if (menuActions.setGizmo >= 0)
                gizmoMode = static_cast<GizmoMode>(menuActions.setGizmo);
            if (menuActions.setSelectionTool >= 0)
                selectionTool = static_cast<SelectionTool>(menuActions.setSelectionTool);
            if (menuActions.frameSelectedRequested)
                frameSelectedRequest = true;
            if (menuActions.renameRequested && !playing)
                HierarchyPanel::requestRename(selectedEntity);
            if (!playing && !ImGui::GetIO().WantTextInput && ImGui::IsKeyPressed(ImGuiKey_F2, false))
                HierarchyPanel::requestRename(selectedEntity);
            if (menuActions.revealAssetsRequested)
                SDL_OpenURL(("file://" + project.assetRoot().string()).c_str());
            if (menuActions.screenshotRequested || (!ImGui::GetIO().WantTextInput && ImGui::IsKeyPressed(ImGuiKey_F12, false))) {
                if (showGameView || playing) {
                    renderer.requestHdrCapture();
                    screenshotFramesLeft = 120;
                } else {
                    Editor::ConsolePanel::warning("Screenshots capture the Game View. Switch to Game View or press Play.");
                }
            }
            if (screenshotFramesLeft > 0) {
                --screenshotFramesLeft;
                std::uint32_t shotWidth = 0, shotHeight = 0;
                std::vector<std::uint16_t> shotPixels;
                if (renderer.takeHdrCapture(shotWidth, shotHeight, shotPixels)) {
                    screenshotFramesLeft = 0;
                    const auto stamp = std::chrono::duration_cast<std::chrono::seconds>(
                                           std::chrono::system_clock::now().time_since_epoch())
                                           .count();
                    const auto shotPath = project.rootPath() / "Screenshots" / ("Screenshot_" + std::to_string(stamp) + ".png");
                    if (Editor::writeHdrScreenshot(shotPath, shotWidth, shotHeight, shotPixels))
                        Editor::ConsolePanel::info("Saved screenshot: " + shotPath.string());
                    else
                        Editor::ConsolePanel::error("Could not write screenshot: " + shotPath.string());
                } else if (screenshotFramesLeft == 0) {
                    Editor::ConsolePanel::error("Screenshot capture timed out.");
                }
            }
            if (menuActions.exitRequested)
                running = false;
            if (menuActions.openLogFolderRequested)
                SDL_OpenURL(("file://" + Platform::UserPaths::editorLogs().string()).c_str());
            if (menuActions.saveLayoutRequested) {
                ImGui::SaveIniSettingsToDisk((Platform::UserPaths::editorState() / "layout-saved.ini").string().c_str());
                Editor::ConsolePanel::info("Saved editor layout.");
            }
            if (menuActions.loadLayoutRequested) {
                const auto layoutPath = Platform::UserPaths::editorState() / "layout-saved.ini";
                if (std::filesystem::is_regular_file(layoutPath))
                    ImGui::LoadIniSettingsFromDisk(layoutPath.string().c_str());
                else
                    Editor::ConsolePanel::warning("No saved layout found. Use View > Save Layout first.");
            }
            if (menuActions.toggleFullscreenRequested ||
                (!ImGui::GetIO().WantTextInput && ImGui::IsKeyPressed(ImGuiKey_F11, false))) {
                if (SDL_Window* focused = SDL_GetKeyboardFocus())
                    SDL_SetWindowFullscreen(focused, (SDL_GetWindowFlags(focused) & SDL_WINDOW_FULLSCREEN) == 0);
            }
            if (menuActions.openProjectFolderRequested)
                SDL_OpenURL(("file://" + project.rootPath().string()).c_str());
            if (!playing) {
                if (menuActions.selectAllRequested) {
                    selectedEntities.clear();
                    scene.editor().view<>([&](const Engine::Entity entity) { selectedEntities.push_back(entity); });
                    selectedEntity = selectedEntities.empty() ? Engine::NullEntity : selectedEntities.back();
                    renderer.setEditorSelection(selectedEntity);
                }
                if (menuActions.deselectRequested)
                    setSelection(Engine::NullEntity);
                if (selectedEntity != Engine::NullEntity && scene.editor().valid(selectedEntity)) {
                    if (menuActions.cutRequested)
                        clipboard.copy(scene, selectedEntity);
                    if (menuActions.cutRequested || menuActions.deleteRequested) {
                        deferEntityDestruction(selectedEntity);
                        setSelection(Engine::NullEntity);
                    }
                }
            }
            if (gameBuildRequested && !gameBuildRunning) {
                try {
                    const auto activeScenePath = EditorSceneSession::scenePath();
                    if (activeScenePath.empty())
                        throw std::runtime_error("Save the startup scene before building the game.");
                    Engine::SceneSerializer::save(scene, activeScenePath, renderer.antialiasingLevel());
                    EditorSceneSession::markSceneSaved(activeScenePath);
                    Editor::ConsolePanel::info(std::string{"Building "} + Platform::BuildPlatform +
                                               " x64 Release game in background...");
                    const Engine::Project buildProject = project;
                    const std::filesystem::path buildEditorRoot = editorRoot;
                    gameBuildRunning = true;
                    const Editor::GameBuildSettings buildSettings{
                        .startupSceneOnly = menuActions.gameBuildStartupSceneOnly};
                    gameBuild = std::async(std::launch::async, [buildEditorRoot, buildProject, buildSettings] {
                        const Editor::GameBuildPipeline pipeline{buildEditorRoot};
                        return pipeline.build(buildProject, buildSettings);
                    });
                } catch (const std::exception& error) {
                    Editor::ConsolePanel::error("Game build failed: " + std::string{error.what()});
                }
            }
            if (gameBuildRunning && gameBuild.valid() &&
                gameBuild.wait_for(std::chrono::seconds::zero()) == std::future_status::ready) {
                const Editor::GameBuildResult build = gameBuild.get();
                gameBuildRunning = false;
                if (build.success) {
                    Editor::ConsolePanel::info("Game build complete: " + build.executable.string());
                } else {
                    for (const auto& error : build.errors)
                        Editor::ConsolePanel::error("Game build failed: " + error);
                }
            }
            if (sceneDeleted) {
                Engine::ScenePreset emptyScene;
                Engine::SceneSerializer::replace(scene, emptyScene);
                scene.plane = Engine::NullEntity;
                scene.camera = Engine::NullEntity;
                scene.particleSystem = Engine::NullEntity;
                scene.editorGameObjects.clear();
                scene.editorCubes.clear();
                scene.editorPlanes.clear();
                scene.editorSpheres.clear();
                scene.editorCapsules.clear();
                scene.editorCylinders.clear();
                scene.editorCones.clear();
                scene.editorRamps.clear();
                scene.editorLights.clear();
                scene.editorTerrains.clear();
                scene.editorClouds.clear();
                history.reset(scene);
                lastPersistedSceneRevision = scene.editor().mutationRevision();
                requestFullSceneReload();
            }
            if (!playing && undoRequested && history.undo(scene)) {
                sceneLoaded = true;
            }
            if (!playing && redoRequested && history.redo(scene)) {
                sceneLoaded = true;
            }
            if (sceneLoaded) {
                resolveShaderGraphMaterials();
                requestFullSceneReload();
            }
            if (!playing && selectedEntity != Engine::NullEntity && scene.editor().valid(selectedEntity)) {
                if (copyRequested) {
                    clipboard.copy(scene, selectedEntity);
                }
                if (pasteRequested) {
                    setSelection(clipboard.paste(scene));
                }
                if (duplicateRequested) {
                    setSelection(scene.editor().duplicate(selectedEntity));
                }
            }
            const auto setPlayMode = [&](const bool enabled) {
                if (!enabled && playing) {
                    Editor::EditorActivity::begin(PlayStopActivity, "Restoring editor scene");
                    plugins.playStop(scene);
                }
                if (!EditorSceneSession::setPlayMode(enabled, scene, playSceneSnapshot, playModeError,
                                                     EditorSceneSession::antialiasingLevel(renderer))) {
                    Editor::ConsolePanel::error("Could not change Play mode: " + playModeError);
                    Editor::EditorActivity::finish(PlayStopActivity);
                    if (playing)
                        plugins.playStart(scene);
                    return false;
                }
                if (enabled)
                    plugins.playStart(scene);
                physicsSystem.reset();
                playing = enabled;
                if (!playing)
                    static_cast<void>(Engine::Input::setCursorMode(Engine::CursorMode::Normal));
                paused = false;
                physicsAccumulator = 0.0;
                showGameView = playing;
                if (!playing) {
                    resolveShaderGraphMaterials();
                    requestFullSceneReload();
                }
                Editor::ConsolePanel::info(playing ? "Entered Play mode." : "Stopped Play mode.");
                return true;
            };
            if (playToggleRequested)
                static_cast<void>(setPlayMode(!playing));
            if (pauseToggleRequested && playing) {
                paused = !paused;
                physicsAccumulator = 0.0;
            }
            if (restartRequested && playing && setPlayMode(false))
                static_cast<void>(setPlayMode(true));
            const ImGuiViewport* viewport = ImGui::GetMainViewport();
            const ImVec2 dockSize{
                viewport->WorkSize.x,
                std::max(0.0F, viewport->WorkSize.y - static_cast<float>(EditorConstants::statusBarHeight))};
            // Keep the status bar outside the dockspace. DockSpaceOverViewport
            // uses the complete work area, which allowed docked panels to
            // continue underneath the status bar.
            ImGui::SetNextWindowPos(viewport->WorkPos);
            ImGui::SetNextWindowSize(dockSize);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0F, 0.0F});
            ImGui::Begin("##editor-dockspace", nullptr,
                         ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoSavedSettings |
                             ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus |
                             ImGuiWindowFlags_NoBackground);
            const ImGuiID dockspaceId = viewport->ID;
            ImGui::DockSpace(dockspaceId, {0.0F, 0.0F}, ImGuiDockNodeFlags_PassthruCentralNode);
            EditorStyle::configureDockLayout(dockSize, restorePersistedLayout);
            ImGui::End();
            ImGui::PopStyleVar();
            HierarchyPanel::Action hierarchyAction = HierarchyPanel::Action::None;
            Engine::Entity hierarchyActionEntity = Engine::NullEntity;
            if (showHierarchy) {
                if (const Engine::Entity clicked =
                        HierarchyPanel::draw(scene, content, selectedEntities, hierarchyAction, hierarchyActionEntity,
                                             clipboard.canPaste(scene), playing, showHierarchy);
                    clicked != Engine::NullEntity) {
                    // Ctrl toggles individual rows; Shift extends the set.
                    // The last clicked object remains the active inspector/gizmo target.
                    if (ImGui::GetIO().KeyCtrl)
                        toggleSelection(clicked);
                    else if (ImGui::GetIO().KeyShift) {
                        if (std::ranges::find(selectedEntities, clicked) == selectedEntities.end())
                            selectedEntities.push_back(clicked);
                        selectedEntity = clicked;
                        renderer.setEditorSelection(selectedEntity);
                    } else
                        setSelection(clicked);
                }
            }
            if (!playing && hierarchyAction == HierarchyPanel::Action::Paste) {
                setSelection(clipboard.paste(scene));
            } else if (!playing && hierarchyActionEntity != Engine::NullEntity &&
                       scene.editor().valid(hierarchyActionEntity)) {
                if (hierarchyAction == HierarchyPanel::Action::Delete) {
                    deferEntityDestruction(hierarchyActionEntity);
                    if (selectedEntity == hierarchyActionEntity) {
                        setSelection(Engine::NullEntity);
                    }
                } else if (hierarchyAction == HierarchyPanel::Action::Duplicate) {
                    setSelection(scene.editor().duplicate(hierarchyActionEntity));
                } else if (hierarchyAction == HierarchyPanel::Action::Copy) {
                    clipboard.copy(scene, hierarchyActionEntity);
                }
            }
            if (!playing && !ImGui::GetIO().WantTextInput && !ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
                bool gizmoModeChanged = false;
                if (ImGui::IsKeyPressed(ImGuiKey_W)) {
                    gizmoMode = GizmoMode::Translate;
                    gizmoModeChanged = true;
                }
                if (ImGui::IsKeyPressed(ImGuiKey_E)) {
                    gizmoMode = GizmoMode::Rotate;
                    gizmoModeChanged = true;
                }
                if (ImGui::IsKeyPressed(ImGuiKey_R)) {
                    gizmoMode = GizmoMode::Scale;
                    gizmoModeChanged = true;
                }
                if (gizmoModeChanged && selectedEntity != Engine::NullEntity && scene.editor().valid(selectedEntity)) {
                    renderer.setEditorSelection(selectedEntity);
                }
            }
            ViewportInteraction viewportInteraction{};
            if (showViewport) {
                viewportInteraction =
                    drawViewport(scene, content, selectedEntity, selectedEntities, renderer, renderer.gameViewport(),
                                 renderer.sceneViewport(), renderer.editorCameraYaw(), renderer.editorCameraPitch(),
                                 showGameView, gizmoMode, selectionTool, terrainSculpt, playing, paused, showViewport);
            }
            if (playing && viewportInteraction.gameViewClicked)
                static_cast<void>(Engine::Input::setCursorMode(Engine::CursorMode::Locked));
            if (showTerrainTools) {
                drawTerrainToolsPanel(scene, content, selectedEntity, renderer, terrainSculpt, playing,
                                      showTerrainTools);
            }
            for (const auto& loaded : Editor::AssetDragDrop::finishModelLoads(scene)) {
                if (loaded.entity != Engine::NullEntity) {
                    setSelection(loaded.entity);
                    Editor::ConsolePanel::info("Added model: " + loaded.path.generic_string());
                } else {
                    Editor::ConsolePanel::error("Could not add model " + loaded.path.generic_string() + ": " +
                                                loaded.error);
                }
            }
            if (viewportInteraction.createdEntity != Engine::NullEntity) {
                setSelection(viewportInteraction.createdEntity);
            }
            if (!playing && viewportInteraction.sceneClicked) {
                constexpr float viewportAspect =
                    EditorConstants::viewportWidthRatio / EditorConstants::viewportHeightRatio;
                const Engine::Entity hit =
                    pickSceneEntity(scene, physicsSystem, renderer, viewportInteraction.normalizedX,
                                    viewportInteraction.normalizedY, viewportAspect);
                if (ImGui::GetIO().KeyCtrl && hit != Engine::NullEntity)
                    toggleSelection(hit);
                else if (ImGui::GetIO().KeyShift && hit != Engine::NullEntity) {
                    if (std::ranges::find(selectedEntities, hit) == selectedEntities.end())
                        selectedEntities.push_back(hit);
                    selectedEntity = hit;
                    renderer.setEditorSelection(selectedEntity);
                } else
                    setSelection(hit);
            }
            if (!playing && viewportInteraction.selectionCommitted) {
                if (ImGui::GetIO().KeyCtrl || ImGui::GetIO().KeyShift) {
                    for (const Engine::Entity entity : viewportInteraction.selectedEntities) {
                        if (std::ranges::find(selectedEntities, entity) == selectedEntities.end())
                            selectedEntities.push_back(entity);
                    }
                    if (!selectedEntities.empty())
                        selectedEntity = selectedEntities.back();
                    renderer.setEditorSelection(selectedEntity);
                } else {
                    selectedEntities = std::move(viewportInteraction.selectedEntities);
                    selectedEntity = selectedEntities.empty() ? Engine::NullEntity : selectedEntities.back();
                    renderer.setEditorSelection(selectedEntity);
                }
            }
            const bool inspectorConsumesMouseWheel =
                showInspector && ComponentsPanel::draw(scene, content, shaderGraphSourceDirectory, selectedEntities,
                                                       selectedEntity, deferredWaterBodyRemovals, showInspector);
            if (showAssetManager) {
                if (const Engine::Entity created = AssetManagerPanel::draw(
                        scene, content, playing, showAssetManager, !project.manifestPath().empty(),
                        [&](const std::filesystem::path& relativePath) {
                            try {
                                shaderGraph = Engine::ShaderGraphSerializer::load(content.assetRoot() / relativePath);
                                shaderGraphPanel->open(shaderGraph, content.assetRoot() / relativePath);
                                showShaderGraph = true;
                            } catch (const std::exception& error) {
                                Editor::ConsolePanel::error("Could not open shader graph: " +
                                                            std::string{error.what()});
                            }
                        },
                        [&](const std::filesystem::path& deletedPath) {
                            if (deletedPath != EditorSceneSession::scenePath())
                                return;

                            EditorSceneSession::clearSavedScene();
                            Engine::ScenePreset emptyScene;
                            Engine::SceneSerializer::replace(scene, emptyScene);
                            scene.plane = Engine::NullEntity;
                            scene.camera = Engine::NullEntity;
                            scene.particleSystem = Engine::NullEntity;
                            scene.editorGameObjects.clear();
                            scene.editorCubes.clear();
                            scene.editorPlanes.clear();
                            scene.editorSpheres.clear();
                            scene.editorCapsules.clear();
                scene.editorCylinders.clear();
                scene.editorCones.clear();
                            scene.editorRamps.clear();
                            scene.editorLights.clear();
                            scene.editorTerrains.clear();
                            scene.editorClouds.clear();
                            history.reset(scene);
                            lastPersistedSceneRevision = scene.editor().mutationRevision();
                            requestFullSceneReload();
                        });
                    created != Engine::NullEntity) {
                    setSelection(created);
                }
            }
            if (showConsole)
                Editor::ConsolePanel::draw(showConsole);
            if (showTerminal)
                terminal.draw(showTerminal);
            if (showShaderGraph)
                shaderGraphPanel->draw(showShaderGraph);
            Editor::drawProfilerPanel(renderer, showProfiler);
            Editor::drawPluginsPanel(
                showPlugins, plugins, project, editorRoot / "Plugins", playing, pluginBuild.valid(),
                [&] {
                    // Rebuild changed project plugins first; they reload when done.
                    if (!startPluginBuild())
                        reloadPlugins();
                },
                [](const std::string& message) { Editor::ConsolePanel::error(message); });
            drawStatusBar(scene, selectedEntity,
                          {.selectionCount = selectedEntities.size(),
                           .playing = playing,
                           .paused = paused,
                           .unsavedChanges = EditorSceneSession::hasSavedScene() &&
                                             scene.editor().mutationRevision() != lastPersistedSceneRevision,
                           .gameBuildRunning = gameBuildRunning});
            if (!playing && selectedEntity != Engine::NullEntity && scene.editor().valid(selectedEntity) &&
                !ImGui::GetIO().WantTextInput && ImGui::IsKeyPressed(ImGuiKey_Delete)) {
                deferEntityDestruction(selectedEntity);
                setSelection(Engine::NullEntity);
            }
            if (!playing && !ImGui::GetIO().WantTextInput && ImGui::GetIO().KeyCtrl) {
                if (ImGui::GetIO().KeyShift && ImGui::IsKeyPressed(ImGuiKey_N)) {
                    selectedEntity = scene.createGameObject();
                    renderer.setEditorSelection(selectedEntity);
                }
                bool sceneRestoredByShortcut = false;
                if (ImGui::IsKeyPressed(ImGuiKey_Z) && history.undo(scene)) {
                    sceneLoaded = true;
                    sceneRestoredByShortcut = true;
                }
                if (ImGui::IsKeyPressed(ImGuiKey_Y) && history.redo(scene)) {
                    sceneLoaded = true;
                    sceneRestoredByShortcut = true;
                }
                if (sceneRestoredByShortcut) {
                    resolveShaderGraphMaterials();
                    requestFullSceneReload();
                }
                if (ImGui::IsKeyPressed(ImGuiKey_A) && !Editor::ConsolePanel::hasFocus()) {
                    selectedEntities.clear();
                    scene.editor().view<>([&](const Engine::Entity entity) { selectedEntities.push_back(entity); });
                    selectedEntity = selectedEntities.empty() ? Engine::NullEntity : selectedEntities.back();
                    renderer.setEditorSelection(selectedEntity);
                }
                if (selectedEntity != Engine::NullEntity && scene.editor().valid(selectedEntity)) {
                    if (ImGui::IsKeyPressed(ImGuiKey_X)) {
                        clipboard.copy(scene, selectedEntity);
                        deferEntityDestruction(selectedEntity);
                        setSelection(Engine::NullEntity);
                    }
                    if (ImGui::IsKeyPressed(ImGuiKey_C)) {
                        clipboard.copy(scene, selectedEntity);
                    }
                    if (ImGui::IsKeyPressed(ImGuiKey_D)) {
                        setSelection(scene.editor().duplicate(selectedEntity));
                    }
                    if (ImGui::IsKeyPressed(ImGuiKey_V)) {
                        setSelection(clipboard.paste(scene));
                    }
                }
            }
            renderer.setEditorSceneCameraInput(viewportInteraction.cameraInput && !inspectorConsumesMouseWheel);
            // A Stop click changes `playing` after drawViewport() has produced
            // its interaction state.  Do not pass that stale state to the
            // camera controller, so its relative-mouse mode is released now.
            renderer.setGameCameraInput(playing && viewportInteraction.gameCameraInput);
            renderer.setSceneViewportActive(showViewport && !showGameView && !playing);

            if (antialiasingChanged) {
                rendererReloadPending = true;
            }
            const bool sceneStructureChanged =
                !sceneLoaded && scene.editor().structuralRevision() != sceneStructureBeforeUi;
            // ImGui::Image has already captured this frame's viewport descriptor.
            // Rebuilding scene resources can release that descriptor, so defer the
            // rebuild until its draw commands have been submitted below.
            bool sceneResourceSyncPending = sceneStructureChanged || viewportInteraction.terrainGrassChanged;
            if (!sceneResourceSyncPending && viewportInteraction.terrainGeometryChanged) {
                for (const Engine::Entity terrain : viewportInteraction.terrainGeometryEntities)
                    renderer.updateMeshGeometry(terrain);
            }
            if (terrainSculpt.strokeCompleted) {
                static_cast<void>(history.capture(scene));
                terrainSculpt.strokeCompleted = false;
                terrainSculpt.completedEntity = Engine::NullEntity;
                terrainSculpt.completedDirty = {};
                terrainSculpt.heightsBeforeStroke.clear();
            }
            // A history snapshot serializes the complete scene, including
            // decoded GLB image pixels. Capture only after an actual mutation
            // and once an interactive edit has finished; SceneHistory performs
            // the revision check before touching the serializer.
            const bool editingScene = ImGui::IsAnyItemActive() || ImGui::IsMouseDown(ImGuiMouseButton_Left);
            if (!playing && !sceneLoaded && !editingScene) {
                static_cast<void>(history.capture(scene));
            }
            if (sceneSaved) {
                lastPersistedSceneRevision = scene.editor().mutationRevision();
                lastAutoSaveAttempt = std::chrono::steady_clock::now();
            }
            const auto now = std::chrono::steady_clock::now();
            const std::uint64_t currentSceneRevision = scene.editor().mutationRevision();
            if (!playing && EditorSceneSession::hasSavedScene() && currentSceneRevision != lastPersistedSceneRevision &&
                now - lastAutoSaveAttempt >= autoSaveInterval) {
                lastAutoSaveAttempt = now;
                try {
                    const std::filesystem::path path = EditorSceneSession::scenePath();
                    if (!path.parent_path().empty())
                        std::filesystem::create_directories(path.parent_path());
                    Engine::SceneSerializer::save(scene, path, EditorSceneSession::antialiasingLevel(renderer));
                    EditorSceneSession::markSceneSaved(path);
                    lastPersistedSceneRevision = currentSceneRevision;
                    Editor::ConsolePanel::info("Auto-saved scene: " + path.string());
                } catch (const std::exception& error) {
                    Editor::ConsolePanel::warning("Could not auto-save scene: " + std::string{error.what()});
                }
            }
            if (playing && !paused) {
                GE_PROFILE_SCOPE("Game Update");
                physicsAccumulator += std::clamp(Engine::Time::deltaTime(), 0.0, 0.25);
                int physicsSteps = 0;
                while (physicsAccumulator >= EditorConstants::physicsStep &&
                       physicsSteps < EditorConstants::maximumPhysicsStepsPerFrame) {
                    try {
                        GE_PROFILE_SCOPE("Physics");
                        physicsSystem.update(scene, static_cast<float>(EditorConstants::physicsStep));
                        plugins.fixedUpdate(scene, static_cast<float>(EditorConstants::physicsStep));
                    } catch (const std::exception& error) {
                        Editor::ConsolePanel::error("Physics simulation stopped: " + std::string{error.what()});
                        static_cast<void>(setPlayMode(false));
                        break;
                    }
                    physicsAccumulator -= EditorConstants::physicsStep;
                    ++physicsSteps;
                }
                if (physicsAccumulator >= EditorConstants::physicsStep) {
                    // Bound catch-up work after a stall, just like Application.
                    // Keeping whole pending steps overloads subsequent frames.
                    physicsAccumulator = std::fmod(physicsAccumulator, EditorConstants::physicsStep);
                }
                physicsSystem.interpolate(scene, static_cast<float>(physicsAccumulator / EditorConstants::physicsStep));
                if (playing) {
                    GE_PROFILE_SCOPE("Scripts");
                    scriptSystem.update(scene, static_cast<float>(Engine::Time::deltaTime()));
                    plugins.update(scene, static_cast<float>(Engine::Time::deltaTime()));
                    GE_PROFILE_SCOPE("AI");
                    Engine::AI::update(scene, static_cast<float>(Engine::Time::deltaTime()));
                    Engine::Effects::update(scene, static_cast<float>(Engine::Time::deltaTime()));
                    GE_PROFILE_SCOPE("Destruction");
                    Engine::Destruction::update(scene, static_cast<float>(Engine::Time::deltaTime()));
                    Engine::TerrainStreaming::update(scene, static_cast<float>(Engine::Time::deltaTime()));
                }
            }
            if (scriptProjectRoot != project.rootPath()) {
                renderer.setProjectRoot(project.rootPath());
                plugins.unloadAll(scene);
                loadPlugins();
                static_cast<void>(startPluginBuild());
                scriptModules.unload(scene);
                if (scriptConfigure.valid())
                    static_cast<void>(scriptConfigure.get());
                if (configureScriptBuild(editorRoot, project.rootPath(), project.assetRoot())) {
                    if (!scriptHotReload) {
                        scriptHotReload.emplace(project.assetRoot() / "Scripts",
                                                project.rootPath() / "Library/ScriptModules" /
                                                    Platform::ScriptModuleFilename,
                                                project.rootPath() / "Library/ScriptBuild", "Release");
                        scriptHotReload->requestBuild();
                    }
                } else {
                    scriptHotReload.reset();
                    Editor::ConsolePanel::warning("Could not configure game scripts for the new project.");
                }
                scriptProjectRoot = project.rootPath();
            }
            if (scriptHotReload) {
                scriptHotReload->setProject(project.assetRoot() / "Scripts",
                                            project.rootPath() / "Library/ScriptModules" /
                                                Platform::ScriptModuleFilename,
                                            project.rootPath() / "Library/ScriptBuild");
                scriptHotReload->poll(
                    scriptModules, scene, [](const std::string& message) { Editor::ConsolePanel::info(message); },
                    [](const std::string& message) { Editor::ConsolePanel::warning(message); });
            }
            if (shaderHotReload) {
                shaderHotReload->poll(
                    [&renderer] {
                        Editor::EditorActivity::begin(ShaderReloadActivity, "Recompiling shaders");
                        const bool reloaded = renderer.reloadShaders();
                        Editor::EditorActivity::finish(ShaderReloadActivity);
                        return reloaded;
                    },
                    [](const std::string& message) { Editor::ConsolePanel::info(message); },
                    [](const std::string& message) { Editor::ConsolePanel::warning(message); });
            }
            ImGui::Render();
            const bool deferSceneGpuWork = skipRendererFrameAfterSceneRestore;
            {
                GE_PROFILE_SCOPE("Renderer");
                if (!deferSceneGpuWork) {
                    renderer.renderFrame();
                }
            }
            if (!deferSceneGpuWork && (!deferredWaterBodyRemovals.empty() || !deferredEntityDestructions.empty())) {
                // `renderFrame()` has submitted every command that references
                // the old render snapshot (including ImGui::Image). Now the
                // ECS can change and the renderer can atomically rebuild its
                // render-facing snapshot before the next frame.
                for (const Engine::Entity entity : deferredEntityDestructions) {
                    if (scene.editor().valid(entity)) {
                        scene.editor().destroy(entity);
                    }
                }
                deferredEntityDestructions.clear();
                for (const Engine::Entity entity : deferredWaterBodyRemovals) {
                    if (!scene.editor().valid(entity) || !scene.editor().has<Engine::WaterBodyComponent>(entity)) {
                        continue;
                    }
                    // Water is an editor archetype. Removing it must not
                    // leave an empty Transform-only object behind.
                    scene.editor().destroy(entity);
                }
                deferredWaterBodyRemovals.clear();
                sceneResourceSyncPending = true;
            }
            if (!deferSceneGpuWork && initialSceneFirstRenderableFramePending) {
                if (initialSceneLoadStartedAt) {
                    reportSceneLoadStage("First renderable frame", *initialSceneLoadStartedAt);
                }
                initialSceneFirstRenderableFramePending = false;
                initialSceneLoadStartedAt.reset();
            }
            if (!deferSceneGpuWork) {
                if (const auto gpu = renderer.gpuProfile()) {
                    Engine::Profiler::attachGpuFrame(gpu->frameNumber, gpu->frameMilliseconds, gpu->events);
                }
            }

            if (!deferSceneGpuWork && (sceneResourceSyncPending || initialSceneSyncPending)) {
                const bool completingInitialSceneLoad = initialSceneSyncPending;
                {
                    GE_PROFILE_SCOPE("SceneLoad.RendererSynchronize");
                    const auto stageStartedAt = std::chrono::steady_clock::now();
                    renderer.synchronizeScene(scene);
                    if (completingInitialSceneLoad) {
                        reportSceneLoadStage("GPU sync finished", stageStartedAt);
                    }
                }
                // Duplicated objects do not exist in the renderer's cached
                // renderable list until synchronization completes. Reapply
                // the selection so the next frame can outline it immediately.
                if (sceneStructureChanged)
                    renderer.setEditorSelection(selectedEntity);
                initialSceneSyncPending = false;
                initialSceneFirstRenderableFramePending = completingInitialSceneLoad;
            }
            // renderer.reloadScene() runs at the next loop boundary, before
            // any further drawFrame() or incremental upload sees the restored
            // ECS snapshot.
            skipRendererFrameAfterSceneRestore = false;

            // Do not let file parsing, GLTF decoding or image decompression
            // postpone the first editor frame. The worker builds an isolated
            // Scene; only its completed registry is adopted on this thread.
            if (startInitialSceneLoad) {
                startInitialSceneLoad = false;
                initialSceneLoadStartedAt = std::chrono::steady_clock::now();
                Editor::ConsolePanel::info(std::string{pendingSceneIsStartup ? "Loading startup scene in background: "
                                                                             : "Loading scene in background: "} +
                                           pendingScenePath.string());
                initialSceneLoad.emplace(std::async(std::launch::async, [path = pendingScenePath] {
                    BackgroundSceneLoad loaded{std::make_unique<Engine::ScenePreset>(), std::nullopt};
                    Engine::SceneSerializer::load(*loaded.scene, path, loaded.antialiasing);
                    return loaded;
                }));
            }
            if (startEmptySceneResources) {
                startEmptySceneResources = false;
                renderer.initializeScene(scene);
            }

            // Deliberately exclude the editor's frame limiter from CPU time:
            // it is idle time, not work the profiler should attribute.
            Engine::Profiler::endFrame();

            // Keep the editor UI responsive without unnecessarily throttling
            // the game simulation while Play Mode is active.
            if (const auto elapsed = std::chrono::steady_clock::now() - start; !playing && elapsed < targetFrame) {
                std::this_thread::sleep_for(targetFrame - elapsed);
            }
        }
        // Background model loads reference `content`; let them finish first.
        Editor::AssetDragDrop::pendingModelLoads().clear();
        Editor::addRecentProject(project.manifestPath());
        Editor::saveSession({.projectManifest = project.manifestPath(), .scenePath = EditorSceneSession::scenePath()});
        terminal.shutdown();
        plugins.unloadAll(scene);
        scriptModules.unload(scene);
        renderer.shutdown();
        shaderGraphPanel.reset();
        ImNodes::DestroyContext();
        ImGui::DestroyContext();
        titleBar.detach();
        SDL_DestroyWindow(window);
        SDL_Quit();
        Engine::Diagnostics::instance().shutdown();
        return 0;
    } catch (const std::exception& error) {
        Engine::Diagnostics::instance().report(Engine::DiagnosticSeverity::Error, error.what(),
                                               {.subsystem = "Editor"});
        Engine::Diagnostics::instance().shutdown();
        std::fprintf(stderr, "Editor error: %s\n", error.what());
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "GamEngine Editor error", error.what(), nullptr);
        return 1;
    }
}

// NOLINTEND(readability-magic-numbers)
