add_library(Engine SHARED
    Source/Renderer/Vulkan/PipelineCache.cpp
    Source/AI/AI.cpp Source/Effects/CombatEffects.cpp Source/AI/AISerialization.cpp Source/AI/AIAgents.cpp Source/AI/AIOverlay.cpp Source/AI/AIIntel.cpp Source/AI/Intel.cpp Source/AI/AIBehavior.cpp Source/AI/AIDebug.cpp Source/AI/AINavigation.cpp Source/AI/NavMesh.cpp Source/AI/NavMeshBuilder.cpp Source/AI/Navigation.cpp Source/AI/Perception.cpp Source/AI/Tactics.cpp
    Source/Application.cpp Source/Project.cpp Source/Assets/StbImage.cpp Source/Assets/AssetManager.cpp Source/Assets/Gtex.cpp Source/Assets/Gmesh.cpp Source/Assets/CookCache.cpp Source/Assets/TextureCooker.cpp Source/Assets/GlbLoader.cpp Source/Assets/FbxLoader.cpp Source/Assets/DdsImage.cpp Source/Assets/Content.cpp Source/Assets/MegascansMetadata.cpp
    ${GAMEENGINE_UFBX_INCLUDE_DIR}/ufbx.c
    Source/Core/Camera.cpp Source/Core/Diagnostics.cpp Source/Core/PngWriter.cpp Source/Core/Profiler.cpp Source/Core/TaskScheduler.cpp Source/Core/Time.cpp Source/ECS/ComponentId.cpp Source/ECS/Registry.cpp Source/Input/Input.cpp Source/Input/InputMap.cpp
    Source/Scene/SceneSerializer.cpp Source/Scene/SceneRegistrySerializer.cpp Source/Scene/Scene.cpp Source/Scene/Actor.cpp Source/Scene/TransformSystem.cpp Source/Scene/Prefab.cpp Source/Scene/ScenePresets.cpp
    Source/Physics/PhysXPhysicsSystem.cpp Source/Destruction/MeshCarve.cpp Source/Destruction/Destruction.cpp Source/Destruction/Fracture.cpp Source/Destruction/StructuralGraph.cpp Source/Destruction/WorldState.cpp Source/Destruction/Structures.cpp Source/Destruction/Deformation.cpp Source/Destruction/Debris.cpp Source/Scripting/Console.cpp Source/Scripting/ScriptSystem.cpp Source/Scripting/Script.cpp Source/Scripting/ScriptEvents.cpp Source/Scripting/ScriptRegistry.cpp Source/Scripting/DynamicLibrary.cpp Source/Scripting/ScriptModuleManager.cpp Source/Plugins/PluginManager.cpp
    Source/UI/Canvas.cpp Source/UI/CanvasRenderer.cpp Source/UI/UIBatch.cpp Source/UI/Vulkan/UIFontAtlas.cpp Source/UI/Vulkan/UIFontAtlasRuntime.cpp Source/UI/RectTransform.cpp Source/UI/Vulkan/UIPipeline.cpp
    Source/Renderer/shader_loader.cpp Source/Renderer/Textures/Cubemap.cpp Source/Renderer/Textures/Texture2D.cpp Source/Renderer/Textures/VirtualTexture.cpp Source/Renderer/Skybox/Skybox.cpp Source/Renderer/Skybox/SkyboxPipeline.cpp Source/Renderer/Lighting/LightingBuffer.cpp Source/Renderer/Lighting/LightProfiles.cpp Source/Renderer/Lighting/EnvironmentBaker.cpp Source/Renderer/Lighting/ImageBasedLighting.cpp Source/Renderer/Lighting/ReflectionProbeManager.cpp Source/Renderer/Lighting/ReflectionProbeCapture.cpp
    Source/Renderer/ShaderGraph/ShaderGraphCompiler.cpp Source/Renderer/ShaderGraph/ShaderGraphVulkan.cpp Source/Renderer/ShaderGraph/ShaderNodeFactory.cpp Source/Renderer/ShaderGraph/ShaderNodeRegistry.cpp Source/Renderer/ShaderGraph/ShaderGraphSerializer.cpp
    Source/Renderer/Passes/ForwardPass.cpp Source/Renderer/Passes/ShadowPass.cpp Source/Renderer/Passes/SkyPass.cpp Source/Renderer/Passes/TonemapPass.cpp Source/Renderer/Passes/BloomPass.cpp Source/Renderer/Passes/GtaoPass.cpp Source/Renderer/Passes/SsgiPass.cpp Source/Renderer/Passes/SsrPass.cpp Source/Renderer/Passes/RtReflectionPass.cpp Source/Renderer/Passes/VolumetricFogPass.cpp Source/Renderer/Passes/RainPass.cpp Source/Renderer/Passes/RainOcclusionPass.cpp Source/Renderer/Passes/DdgiPass.cpp Source/Renderer/Passes/TemporalAaPass.cpp Source/Renderer/NeuralScope/NeuralScopePass.cpp Source/Renderer/NeuralScope/NeuralScopeWeights.cpp Source/Renderer/Passes/RtContactShadowPass.cpp Source/Renderer/Passes/LocalLightShadowPass.cpp Source/Renderer/Passes/TileLightCullingPass.cpp Source/Renderer/Passes/DeferredLocalLightingPass.cpp Source/Renderer/Passes/VisibilityBufferPass.cpp Source/Renderer/Passes/DirectionalVisibilityPass.cpp Source/Renderer/RayTracing/AccelerationStructureManager.cpp Source/Renderer/RayTracing/ClusterRayTracingScene.cpp
    Source/Renderer/RenderGraph/RenderGraph.cpp
    Source/Renderer/Culling/GPUCullingPass.cpp Source/Renderer/Culling/GPUInstanceCullingPass.cpp Source/Renderer/Culling/MeshletCulling.cpp Source/Renderer/Culling/IndexedIndirectDrawCount.cpp Source/Renderer/Culling/HiZBuffer.cpp Source/Renderer/Culling/HiZPass.cpp Source/Renderer/GPUSceneDatabase.cpp
    Source/Renderer/Vulkan/buffer.cpp Source/Renderer/Vulkan/upload_context.cpp Source/Renderer/Vulkan/depth_buffer.cpp Source/Renderer/Vulkan/graphics_pipeline.cpp Source/Renderer/Vulkan/hdr_buffer.cpp Source/Renderer/Vulkan/msaa.cpp Source/Renderer/Vulkan/renderer.cpp Source/Renderer/Vulkan/renderer_scene_helpers.cpp Source/Renderer/Vulkan/CameraController.cpp Source/Renderer/Vulkan/ViewportRenderTarget.cpp Source/Renderer/Vulkan/GpuTimestampProfiler.cpp Source/Renderer/Vulkan/MemoryBudgetManager.cpp Source/Renderer/Vulkan/shadow_map.cpp Source/Renderer/Vulkan/swapchain.cpp Source/Renderer/Vulkan/vulkan_device.cpp Source/Renderer/Vulkan/vma_impl.cpp
    Source/Renderer/Particles/ParticleSystem.cpp Source/Renderer/Decals/DecalFrame.cpp Source/Renderer/Decals/DecalRenderer.cpp Source/Renderer/Geometry/Terrain.cpp Source/Terrain/TerrainWorld.cpp Source/Terrain/GaeaImporter.cpp Source/Terrain/TerrainStreaming.cpp Source/Renderer/Geometry/ProceduralCloud.cpp Source/Renderer/Geometry/Meshlet.cpp Source/Renderer/Geometry/MeshLod.cpp Source/Renderer/Water/WaterSystem.cpp Source/Renderer/Water/VirtualWaterPageBuilder.cpp Source/Renderer/Water/WaterRenderWorld.cpp Source/Renderer/Water/VirtualWaterRenderer.cpp Source/Renderer/Passes/WaterPass.cpp Source/Renderer/Passes/GlassPass.cpp
    ${PROJECT_SOURCE_DIR}/Platform/SDL/SDLInput.cpp)
set_source_files_properties(${GAMEENGINE_UFBX_INCLUDE_DIR}/ufbx.c PROPERTIES LANGUAGE CXX)

set(GE_BC7_BACKEND "auto" CACHE STRING "BC7 encoder: auto, bc7e, or compressonator")
set_property(CACHE GE_BC7_BACKEND PROPERTY STRINGS auto bc7e compressonator)
set(GE_BC7E_PROFILE "basic" CACHE STRING "BC7E quality: veryfast, fast, basic, or slow")
set_property(CACHE GE_BC7E_PROFILE PROPERTY STRINGS veryfast fast basic slow)
if(NOT GE_BC7_BACKEND MATCHES "^(auto|bc7e|compressonator)$")
    message(FATAL_ERROR "Unknown GE_BC7_BACKEND: ${GE_BC7_BACKEND}")
endif()
if(NOT GE_BC7E_PROFILE MATCHES "^(veryfast|fast|basic|slow)$")
    message(FATAL_ERROR "Unknown GE_BC7E_PROFILE: ${GE_BC7E_PROFILE}")
endif()

set(GAMEENGINE_BC7E_ENABLED 0)
set(GAMEENGINE_BC7_ENCODER "compressonator")
if(NOT GE_BC7_BACKEND STREQUAL "compressonator")
    include("${PROJECT_SOURCE_DIR}/cmake/ISPC.cmake")
    gameengine_fetch_ispc(GAMEENGINE_ISPC_EXECUTABLE)
    set(GAMEENGINE_BC7E_ENABLED 1)
endif()

if(GAMEENGINE_BC7E_ENABLED)
    include(FetchContent)
    FetchContent_Declare(Bc7eSource
        GIT_REPOSITORY https://github.com/richgel999/bc7enc_rdo.git
        GIT_TAG b9438627eef73a1157e84201b6fa6eb2ffd6d9f0
        GIT_SHALLOW TRUE
        SOURCE_SUBDIR cmake-not-used)
    FetchContent_MakeAvailable(Bc7eSource)
    set(BC7E_SOURCE "${bc7esource_SOURCE_DIR}/bc7e.ispc")
    set(BC7E_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/bc7e")
    set(BC7E_HEADER "${BC7E_OUTPUT_DIR}/bc7e_ispc.h")
    if(MSVC)
        set(BC7E_OBJECT "${BC7E_OUTPUT_DIR}/bc7e.obj")
        set(BC7E_VARIANTS "${BC7E_OUTPUT_DIR}/bc7e_sse4.obj" "${BC7E_OUTPUT_DIR}/bc7e_avx2.obj")
    else()
        set(BC7E_OBJECT "${BC7E_OUTPUT_DIR}/bc7e.o")
        set(BC7E_VARIANTS "${BC7E_OUTPUT_DIR}/bc7e_sse4.o" "${BC7E_OUTPUT_DIR}/bc7e_avx2.o")
        set(BC7E_PLATFORM_FLAGS --pic)
    endif()
    add_custom_command(OUTPUT "${BC7E_OBJECT}" "${BC7E_HEADER}"
        BYPRODUCTS ${BC7E_VARIANTS}
        COMMAND ${CMAKE_COMMAND} -E make_directory "${BC7E_OUTPUT_DIR}"
        COMMAND "${GAMEENGINE_ISPC_EXECUTABLE}" "${BC7E_SOURCE}"
            -O2 -o "${BC7E_OBJECT}" -h "${BC7E_HEADER}"
            --target=sse4.2-i32x4,avx2-i32x8 --opt=fast-math --opt=disable-assertions
            ${BC7E_PLATFORM_FLAGS}
        DEPENDS "${BC7E_SOURCE}"
        VERBATIM)
    add_custom_target(BC7ESimd DEPENDS "${BC7E_OBJECT}" "${BC7E_HEADER}")
    add_dependencies(Engine BC7ESimd)
    set_source_files_properties("${BC7E_OBJECT}" ${BC7E_VARIANTS}
        PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
    target_sources(Engine PRIVATE "${BC7E_OBJECT}" ${BC7E_VARIANTS})
    target_include_directories(Engine PRIVATE "${BC7E_OUTPUT_DIR}")
    execute_process(COMMAND git -C "${bc7esource_SOURCE_DIR}" rev-parse HEAD
        OUTPUT_VARIABLE BC7E_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    set(GAMEENGINE_BC7_ENCODER "bc7e-${BC7E_REVISION}-${GE_BC7E_PROFILE}")
endif()

if(GE_BC7E_PROFILE STREQUAL "veryfast")
    set(GAMEENGINE_BC7E_PROFILE 0)
elseif(GE_BC7E_PROFILE STREQUAL "fast")
    set(GAMEENGINE_BC7E_PROFILE 1)
elseif(GE_BC7E_PROFILE STREQUAL "basic")
    set(GAMEENGINE_BC7E_PROFILE 2)
else()
    set(GAMEENGINE_BC7E_PROFILE 3)
endif()
message(STATUS "GamEngine BC7 encoder: ${GAMEENGINE_BC7_ENCODER}")
file(GLOB_RECURSE ENGINE_PUBLIC_HEADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/Include/*.h" "${CMAKE_CURRENT_SOURCE_DIR}/Include/*.hpp")
target_sources(Engine PRIVATE FILE_SET engine_public_headers TYPE HEADERS BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/Include" FILES ${ENGINE_PUBLIC_HEADERS})
target_link_libraries(Engine PUBLIC SDL3::SDL3 Vulkan::Vulkan PRIVATE physx_lib CMP_Core GameEngineTinyExr GameEngineMeshOptimizer)
target_compile_definitions(Engine PRIVATE PX_PHYSX_STATIC_LIB
    GAMEENGINE_BC7E_ENABLED=${GAMEENGINE_BC7E_ENABLED}
    GAMEENGINE_BC7E_PROFILE=${GAMEENGINE_BC7E_PROFILE}
    GAMEENGINE_BC7_ENCODER="${GAMEENGINE_BC7_ENCODER}"
    GAMEENGINE_COMPRESSONATOR_REVISION="${GAMEENGINE_COMPRESSONATOR_REVISION}"
    GAMEENGINE_SLANGC_PATH="${GAMEENGINE_SLANGC}")
target_include_directories(Engine PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Include> ${GLM_INCLUDE_DIR} ${VMA_INCLUDE_DIR} PRIVATE "${PROJECT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/Source" "${GAMEENGINE_CGLTF_INCLUDE_DIR}" "${GAMEENGINE_MESHOPTIMIZER_INCLUDE_DIR}" "${GAMEENGINE_STB_INCLUDE_DIR}" "${GAMEENGINE_UFBX_INCLUDE_DIR}")
gameengine_enable_warnings(Engine)
gameengine_enable_pch(Engine)
gameengine_enable_optimization_flags(Engine)
target_link_libraries(Engine PRIVATE ${CMAKE_DL_LIBS})
gameengine_enable_sanitizers(Engine)
if(WIN32)
    set_target_properties(Engine PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()
# CMake discovers DLL exports by scanning individual COFF objects. MSVC /GL
# produces LTCG intermediate objects, which the export scanner cannot read.
gameengine_enable_release_ipo(Engine)
