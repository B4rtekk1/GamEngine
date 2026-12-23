include(FetchContent)
FetchContent_Declare(googletest GIT_REPOSITORY https://github.com/google/googletest.git GIT_TAG v1.17.0 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(googletest)

# These unit tests deliberately compile the small, dependency-free slice of
# Engine they exercise.  Splitting Engine into internal libraries is the next
# step; until then this avoids linking the renderer and its runtime setup.
add_executable(GamEngineTests
    MathTests.cpp EcsTests.cpp GeneralTests.cpp ComponentTests.cpp UiAndLayoutTests.cpp TimeTests.cpp SceneBuilderTests.cpp ScriptRegistryTests.cpp ProjectTests.cpp GPUSceneDatabaseTests.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/Core/Camera.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/Core/TaskScheduler.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/Core/Time.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/Project.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/ECS/ComponentId.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/Renderer/Geometry/Terrain.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/Renderer/Geometry/ProceduralCloud.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/Renderer/Geometry/Meshlet.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/Renderer/Culling/MeshletCulling.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/Renderer/GPUSceneDatabase.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/Renderer/Lighting/EnvironmentBaker.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/Renderer/Lighting/LightProfiles.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/UI/Canvas.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/UI/RectTransform.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/UI/UIBatch.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/UI/Vulkan/UIFontAtlas.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/UI/Vulkan/UIFontAtlasRuntime.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/Scripting/ScriptRegistry.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/Scripting/ScriptEvents.cpp)
target_sources(GamEngineTests PRIVATE ${PROJECT_SOURCE_DIR}/Engine/Source/Renderer/Lighting/ReflectionProbeCapture.cpp)
target_sources(GamEngineTests PRIVATE VsmPagePolicyTests.cpp VsmFeedbackCacheTests.cpp)
target_sources(GamEngineTests PRIVATE DecalTests.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/Renderer/Decals/DecalFrame.cpp)

# CSG carving is dependency-free geometry: test it without the renderer.
add_executable(MeshCarveTests MeshCarveTests.cpp DestructionTests.cpp FractureMemoryTests.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/Destruction/MeshCarve.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/Destruction/Fracture.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/Destruction/StructuralGraph.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/Destruction/WorldState.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/Destruction/Deformation.cpp)
target_link_libraries(MeshCarveTests PRIVATE GTest::gtest_main)
target_include_directories(MeshCarveTests PRIVATE "${PROJECT_SOURCE_DIR}/Engine/Include" ${GLM_INCLUDE_DIR})
gameengine_enable_warnings(MeshCarveTests)

# The AI core (navmesh, path following, behaviour trees, perception, tactics) is dependency free.
add_executable(NavMeshTests NavMeshTests.cpp AITests.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/AI/NavMesh.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/AI/NavMeshBuilder.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/AI/Navigation.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/AI/Perception.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/AI/Tactics.cpp ${PROJECT_SOURCE_DIR}/Engine/Source/AI/Intel.cpp)
target_link_libraries(NavMeshTests PRIVATE GTest::gtest_main)
target_include_directories(NavMeshTests PRIVATE "${PROJECT_SOURCE_DIR}/Engine/Include" ${GLM_INCLUDE_DIR})
gameengine_enable_warnings(NavMeshTests)
gameengine_enable_sanitizers(NavMeshTests)

add_executable(VsmPageCacheTests VsmPageCacheTests.cpp)
target_link_libraries(VsmPageCacheTests PRIVATE Engine GTest::gtest_main)
gameengine_enable_warnings(VsmPageCacheTests)
gameengine_enable_sanitizers(VsmPageCacheTests)
gameengine_copy_runtime_dependencies(VsmPageCacheTests)
target_link_libraries(GamEngineTests PRIVATE GTest::gtest_main)
target_include_directories(GamEngineTests PRIVATE "${PROJECT_SOURCE_DIR}/Engine/Include" ${GLM_INCLUDE_DIR} ${VMA_INCLUDE_DIR})
gameengine_enable_warnings(GamEngineTests)
gameengine_enable_sanitizers(GamEngineTests)

add_executable(TaskSchedulerTests
    TaskSchedulerTests.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/Core/TaskScheduler.cpp)
target_link_libraries(TaskSchedulerTests PRIVATE GTest::gtest_main)
target_include_directories(TaskSchedulerTests PRIVATE "${PROJECT_SOURCE_DIR}/Engine/Include")
gameengine_enable_warnings(TaskSchedulerTests)
gameengine_enable_sanitizers(TaskSchedulerTests)

add_executable(RenderGraphTests
    RenderGraphTests.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/Renderer/RenderGraph/RenderGraph.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/Renderer/Vulkan/vma_impl.cpp)
target_link_libraries(RenderGraphTests PRIVATE GTest::gtest_main Vulkan::Vulkan)
target_include_directories(RenderGraphTests PRIVATE "${PROJECT_SOURCE_DIR}/Engine/Include" ${VMA_INCLUDE_DIR})
gameengine_enable_warnings(RenderGraphTests)
gameengine_enable_sanitizers(RenderGraphTests)

add_executable(PhysicsMeshTests PhysicsMeshTests.cpp AISceneTests.cpp TerrainWorldTests.cpp MeshLodTests.cpp PhysXPhysicsTests.cpp DestructionSceneTests.cpp DestructionMaterialTests.cpp TextureCookerTests.cpp ScriptSystemTests.cpp ConsoleTests.cpp GlobalIlluminationBenchmark.cpp BistroBenchmark.cpp CameraControllerTests.cpp)
target_link_libraries(PhysicsMeshTests PRIVATE Engine GTest::gtest_main)
target_compile_definitions(PhysicsMeshTests PRIVATE GAMENGINE_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
gameengine_enable_warnings(PhysicsMeshTests)
gameengine_enable_sanitizers(PhysicsMeshTests)
gameengine_copy_runtime_dependencies(PhysicsMeshTests)
add_dependencies(PhysicsMeshTests EngineShaders BrdfLutAsset)
add_custom_command(TARGET PhysicsMeshTests POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${GAMEENGINE_SHADER_OUTPUT_DIR}" "$<TARGET_FILE_DIR:PhysicsMeshTests>/shaders"
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:PhysicsMeshTests>/Assets/BRDF"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${GAMEENGINE_GAME_ROOT}/Assets/BRDF/brdf_lut.bin" "$<TARGET_FILE_DIR:PhysicsMeshTests>/Assets/BRDF/brdf_lut.bin"
    COMMENT "Copying renderer assets for integration tests")

# Kept independent from the historical mixed component test target so the
# compiler contract remains runnable without a Vulkan or PhysX runtime.
add_executable(ShaderGraphCompilerTests
    ShaderGraphTests.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/Renderer/ShaderGraph/ShaderGraphCompiler.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/Renderer/ShaderGraph/ShaderGraphSerializer.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/Renderer/ShaderGraph/ShaderNodeFactory.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/Renderer/ShaderGraph/ShaderNodeRegistry.cpp)
target_link_libraries(ShaderGraphCompilerTests PRIVATE GTest::gtest_main)
target_include_directories(ShaderGraphCompilerTests PRIVATE "${PROJECT_SOURCE_DIR}/Engine/Include" ${GLM_INCLUDE_DIR})
gameengine_enable_warnings(ShaderGraphCompilerTests)
gameengine_enable_sanitizers(ShaderGraphCompilerTests)
include(GoogleTest)
gtest_discover_tests(VsmPageCacheTests)
add_executable(AssetImporterTests AssetImporterTests.cpp ${PROJECT_SOURCE_DIR}/Editor/Source/AssetImporter.cpp)
target_include_directories(AssetImporterTests PRIVATE "${PROJECT_SOURCE_DIR}/Editor/Include")
target_link_libraries(AssetImporterTests PRIVATE GTest::gtest_main GameEngineMiniz)
gameengine_enable_warnings(AssetImporterTests)
gameengine_enable_sanitizers(AssetImporterTests)
gtest_discover_tests(AssetImporterTests)

if(TARGET Editor AND TARGET Player)
    add_executable(GameBuildPipelineTests GameBuildPipelineTests.cpp ${PROJECT_SOURCE_DIR}/Editor/Source/Build/GameBuildPipeline.cpp)
    target_include_directories(GameBuildPipelineTests PRIVATE "${PROJECT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/Editor/Include")
    target_compile_definitions(GameBuildPipelineTests PRIVATE GE_TEST_EDITOR_ROOT="$<TARGET_FILE_DIR:Editor>")
    target_link_libraries(GameBuildPipelineTests PRIVATE Engine GTest::gtest_main)
    add_dependencies(GameBuildPipelineTests Editor)
    gameengine_enable_warnings(GameBuildPipelineTests)
    gameengine_enable_sanitizers(GameBuildPipelineTests)
    gameengine_copy_runtime_dependencies(GameBuildPipelineTests)
    gtest_discover_tests(GameBuildPipelineTests)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_library(LinuxTestModule SHARED LinuxTestModule.cpp)
    add_executable(LinuxPlatformTests LinuxPlatformTests.cpp
        ${PROJECT_SOURCE_DIR}/Platform/Linux/InotifyFileWatcher.cpp
        ${PROJECT_SOURCE_DIR}/Platform/Linux/LinuxUserPaths.cpp
        ${PROJECT_SOURCE_DIR}/Platform/Linux/PtyTerminal.cpp
        ${PROJECT_SOURCE_DIR}/Engine/Source/Scripting/DynamicLibrary.cpp)
    find_library(GAMEENGINE_TEST_PTY_LIBRARY NAMES util REQUIRED)
    target_include_directories(LinuxPlatformTests PRIVATE "${PROJECT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/Engine/Include")
    target_link_libraries(LinuxPlatformTests PRIVATE GTest::gtest_main ${GAMEENGINE_TEST_PTY_LIBRARY} ${CMAKE_DL_LIBS})
    add_dependencies(LinuxPlatformTests LinuxTestModule)
    gameengine_enable_warnings(LinuxPlatformTests)
    gameengine_enable_sanitizers(LinuxPlatformTests)
    gtest_discover_tests(LinuxPlatformTests WORKING_DIRECTORY "$<TARGET_FILE_DIR:LinuxTestModule>")
endif()

add_executable(PlayModePerformanceTests
    PlayModePerformanceTests.cpp ScriptRegistryTests.cpp ScriptSystemTests.cpp)
target_link_libraries(PlayModePerformanceTests PRIVATE Engine GTest::gtest_main)
gameengine_enable_warnings(PlayModePerformanceTests)
gameengine_enable_sanitizers(PlayModePerformanceTests)
gameengine_copy_runtime_dependencies(PlayModePerformanceTests)
gtest_discover_tests(PlayModePerformanceTests TEST_PREFIX "PlayMode.")

add_executable(TransformPerformanceTests
    TransformPerformanceTests.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/ECS/ComponentId.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/Scene/TransformSystem.cpp)
target_link_libraries(TransformPerformanceTests PRIVATE GTest::gtest_main Vulkan::Vulkan)
target_include_directories(TransformPerformanceTests PRIVATE "${PROJECT_SOURCE_DIR}/Engine/Include" ${GLM_INCLUDE_DIR} ${VMA_INCLUDE_DIR})
gameengine_enable_warnings(TransformPerformanceTests)
gameengine_enable_sanitizers(TransformPerformanceTests)
gtest_discover_tests(TransformPerformanceTests)

gtest_discover_tests(GamEngineTests)
gtest_discover_tests(NavMeshTests)
gtest_discover_tests(TaskSchedulerTests)
gtest_discover_tests(RenderGraphTests)
gtest_discover_tests(PhysicsMeshTests)
gtest_discover_tests(ShaderGraphCompilerTests)


# Plugin loading against a real plugin library built from Tests/Plugins.
add_library(TestPlugin SHARED Plugins/TestPlugin.cpp)
target_link_libraries(TestPlugin PRIVATE Engine)
gameengine_enable_warnings(TestPlugin)
add_executable(PluginManagerTests PluginManagerTests.cpp)
target_link_libraries(PluginManagerTests PRIVATE Engine GTest::gtest_main)
target_compile_definitions(PluginManagerTests PRIVATE "GE_TEST_PLUGIN_LIBRARY=\"$<TARGET_FILE:TestPlugin>\"")
add_dependencies(PluginManagerTests TestPlugin)
gameengine_enable_warnings(PluginManagerTests)
gameengine_enable_sanitizers(PluginManagerTests)
gameengine_copy_runtime_dependencies(PluginManagerTests)
gtest_discover_tests(PluginManagerTests DISCOVERY_MODE PRE_TEST)

# Neural scope weight-file reader and budget controller (no GPU needed).
add_executable(NeuralScopeTests
    NeuralScopeTests.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/Renderer/NeuralScope/NeuralScopeWeights.cpp)
target_link_libraries(NeuralScopeTests PRIVATE GTest::gtest_main)
target_include_directories(NeuralScopeTests PRIVATE "${PROJECT_SOURCE_DIR}/Engine/Include")
gameengine_enable_warnings(NeuralScopeTests)
gameengine_enable_sanitizers(NeuralScopeTests)
gtest_discover_tests(NeuralScopeTests)

# Neural scope capture / comparison on a real scene (GE_SCOPE_SCENE, GE_SCOPE_OUT, GE_SCOPE_TASK).
add_executable(NeuralScopeBenchmark NeuralScopeBenchmark.cpp)
target_link_libraries(NeuralScopeBenchmark PRIVATE Engine GTest::gtest_main)
gameengine_enable_warnings(NeuralScopeBenchmark)
gameengine_copy_runtime_dependencies(NeuralScopeBenchmark)
add_dependencies(NeuralScopeBenchmark EngineShaders BrdfLutAsset)
add_custom_command(TARGET NeuralScopeBenchmark POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${GAMEENGINE_SHADER_OUTPUT_DIR}" "$<TARGET_FILE_DIR:NeuralScopeBenchmark>/shaders"
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:NeuralScopeBenchmark>/Assets/BRDF"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${GAMEENGINE_GAME_ROOT}/Assets/BRDF/brdf_lut.bin" "$<TARGET_FILE_DIR:NeuralScopeBenchmark>/Assets/BRDF/brdf_lut.bin"
    COMMENT "Copying renderer assets for the neural scope benchmark")

add_executable(MegascansMetadataTests
    MegascansMetadataTests.cpp
    ${PROJECT_SOURCE_DIR}/Engine/Source/Assets/MegascansMetadata.cpp)
target_link_libraries(MegascansMetadataTests PRIVATE GTest::gtest_main)
target_include_directories(MegascansMetadataTests PRIVATE "${PROJECT_SOURCE_DIR}/Engine/Include" "${PROJECT_SOURCE_DIR}/Engine/Source/Assets")
gameengine_enable_warnings(MegascansMetadataTests)
gameengine_enable_sanitizers(MegascansMetadataTests)
gtest_discover_tests(MegascansMetadataTests)
