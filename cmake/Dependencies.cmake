find_package(Vulkan 1.4 REQUIRED)
# SDL3 is normally supplied by the active package manager.  Some existing
# developer installations bundle it with Vulkan SDK; keep that only as a
# discovery fallback instead of globally assigning SDL3_DIR.
find_package(SDL3 CONFIG QUIET)
if(NOT SDL3_FOUND)
    find_package(SDL3 CONFIG REQUIRED HINTS "$ENV{VULKAN_SDK}/cmake")
endif()
include(FetchContent)

# Keep source dependencies out of the repository. FetchContent populates this
# directory during configuration, so a clean checkout only needs CMake and the
# regular toolchain prerequisites.
set(FETCHCONTENT_BASE_DIR "${CMAKE_BINARY_DIR}/thirdparty" CACHE PATH
    "Directory used for downloaded third-party dependencies")

FetchContent_Declare(cgltf
    GIT_REPOSITORY https://github.com/jkuhlmann/cgltf.git
    GIT_TAG 85cd62382dfea638278962690cf515023f33ed00
    GIT_SHALLOW FALSE
    SOURCE_SUBDIR cmake-not-used)
FetchContent_Declare(meshoptimizer
    GIT_REPOSITORY https://github.com/zeux/meshoptimizer.git
    GIT_TAG v1.2
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR cmake-not-used)
FetchContent_Declare(stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG 2c980bb59875b0d32144a71867fbdebb2f77cd20
    GIT_SHALLOW FALSE
    SOURCE_SUBDIR cmake-not-used)
FetchContent_Declare(ufbx
    GIT_REPOSITORY https://github.com/ufbx/ufbx.git
    GIT_TAG 5955c5c0b042ac2dc6f32955ab206aaec0620cfc
    GIT_SHALLOW FALSE
    SOURCE_SUBDIR cmake-not-used)
FetchContent_Declare(VulkanMemoryAllocator
    GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
    GIT_TAG v3.3.0
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR cmake-not-used)
FetchContent_MakeAvailable(cgltf meshoptimizer stb ufbx VulkanMemoryAllocator)

set(GAMEENGINE_CGLTF_INCLUDE_DIR "${cgltf_SOURCE_DIR}")
set(GAMEENGINE_MESHOPTIMIZER_INCLUDE_DIR "${meshoptimizer_SOURCE_DIR}/src")
# Only the simplifier is used (automatic mesh LOD cooking); build the
# library from its sources rather than the upstream CMake project.
file(GLOB GAMEENGINE_MESHOPTIMIZER_SOURCES CONFIGURE_DEPENDS "${meshoptimizer_SOURCE_DIR}/src/*.cpp")
add_library(GameEngineMeshOptimizer STATIC ${GAMEENGINE_MESHOPTIMIZER_SOURCES})
target_include_directories(GameEngineMeshOptimizer PUBLIC "${meshoptimizer_SOURCE_DIR}/src")
set_target_properties(GameEngineMeshOptimizer PROPERTIES POSITION_INDEPENDENT_CODE ON)
set(GAMEENGINE_STB_INCLUDE_DIR "${stb_SOURCE_DIR}")
set(GAMEENGINE_UFBX_INCLUDE_DIR "${ufbx_SOURCE_DIR}")
set(GAMEENGINE_VMA_INCLUDE_DIR "${vulkanmemoryallocator_SOURCE_DIR}/include")

set(PX_GENERATE_GPU_PROJECTS OFF CACHE BOOL "Build PhysX GPU projects" FORCE)
set(PX_GENERATE_STATIC_LIBRARIES ON CACHE BOOL "Build PhysX static libraries" FORCE)
set(PX_BUILDSNIPPETS OFF CACHE BOOL "Build PhysX snippets" FORCE)
set(PX_BUILDPVDRUNTIME OFF CACHE BOOL "Build PhysX PVD runtime" FORCE)
if(MSVC)
    set(NV_USE_STATIC_WINCRT OFF CACHE BOOL "Use static Windows CRT in PhysX" FORCE)
endif()
if(WIN32 AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(PX_OUTPUT_ARCH "x64" CACHE INTERNAL "PhysX output architecture" FORCE)
endif()
FetchContent_Declare(NVIDIA_PhysX GIT_REPOSITORY https://github.com/NVIDIA-Omniverse/PhysX.git GIT_TAG 4f2103c GIT_SHALLOW TRUE SOURCE_SUBDIR physx)
# PhysX's Linux build uses C++14; do not override it with the engine's C++23.
set(_ge_cxx_standard_before_physx "${CMAKE_CXX_STANDARD}")
set(CMAKE_CXX_STANDARD 14)
FetchContent_MakeAvailable(NVIDIA_PhysX)
set(CMAKE_CXX_STANDARD "${_ge_cxx_standard_before_physx}")
unset(_ge_cxx_standard_before_physx)
if(MSVC)
    function(gameengine_suppress_physx_c5054 directory)
        get_property(physx_targets DIRECTORY "${directory}" PROPERTY BUILDSYSTEM_TARGETS)
        foreach(physx_target IN LISTS physx_targets)
            get_target_property(physx_target_type ${physx_target} TYPE)
            if(NOT physx_target_type STREQUAL "INTERFACE_LIBRARY")
                target_compile_options(${physx_target} PRIVATE /Wv:18)
            endif()
        endforeach()
        get_property(physx_subdirectories DIRECTORY "${directory}" PROPERTY SUBDIRECTORIES)
        foreach(physx_subdirectory IN LISTS physx_subdirectories)
            gameengine_suppress_physx_c5054("${physx_subdirectory}")
        endforeach()
    endfunction()
    gameengine_suppress_physx_c5054("${nvidia_physx_SOURCE_DIR}/physx")
endif()
FetchContent_Declare(DearImGui GIT_REPOSITORY https://github.com/ocornut/imgui.git GIT_TAG docking GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(DearImGui)
add_library(DearImGui SHARED ${dearimgui_SOURCE_DIR}/imgui.cpp ${dearimgui_SOURCE_DIR}/imgui_demo.cpp ${dearimgui_SOURCE_DIR}/imgui_draw.cpp ${dearimgui_SOURCE_DIR}/imgui_tables.cpp ${dearimgui_SOURCE_DIR}/imgui_widgets.cpp ${dearimgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp ${dearimgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp)
target_include_directories(DearImGui PUBLIC ${dearimgui_SOURCE_DIR} ${dearimgui_SOURCE_DIR}/backends)
target_link_libraries(DearImGui PUBLIC SDL3::SDL3 Vulkan::Vulkan)
if(WIN32)
    set_target_properties(DearImGui PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
    target_compile_definitions(DearImGui PRIVATE "IMGUI_API=__declspec(dllexport)"
                                             INTERFACE "IMGUI_API=__declspec(dllimport)")
endif()
# The upstream CMake file expects a package-installed ImGui; this project owns
# its ImGui target, so only populate the source and build the single TU below.
FetchContent_Declare(ImNodes GIT_REPOSITORY https://github.com/Nelarius/imnodes.git GIT_TAG 2d0c280b07b2f62b120034811cc6e41251673961 GIT_SHALLOW TRUE SOURCE_SUBDIR cmake-not-used)
FetchContent_MakeAvailable(ImNodes)
add_library(GameEngineImNodes STATIC ${imnodes_SOURCE_DIR}/imnodes.cpp)
target_include_directories(GameEngineImNodes PUBLIC ${imnodes_SOURCE_DIR})
target_link_libraries(GameEngineImNodes PUBLIC DearImGui)
find_path(GLM_INCLUDE_DIR NAMES glm/glm.hpp HINTS "$ENV{VULKAN_SDK}/Include" REQUIRED)
set(VMA_INCLUDE_DIR "${GAMEENGINE_VMA_INCLUDE_DIR}" CACHE PATH
    "Vulkan Memory Allocator include directory" FORCE)

# The cooker uses only the portable block codec. Do not add Compressonator's
# top-level project: it also configures GUI/CLI tools and their dependencies.
# cmp_core's standalone CMake file uses this visual-studio folder variable.
set(PROJECT_FOLDER_SDK_LIBS "ThirdParty/Compressonator")
set(GAMEENGINE_COMPRESSONATOR_REVISION "f4b53d79ec5abbb50924f58aebb7bf2793200b94")
FetchContent_Declare(CompressonatorCore
    GIT_REPOSITORY https://github.com/GPUOpen-Tools/compressonator.git
    GIT_TAG ${GAMEENGINE_COMPRESSONATOR_REVISION}
    GIT_SHALLOW FALSE
    SOURCE_SUBDIR cmp_core)
FetchContent_MakeAvailable(CompressonatorCore)
if(UNIX AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # The AVX-512 TU uses AVX512F intrinsics. New GCC releases removed knl.
    get_target_property(_ge_avx512_options CMP_Core_AVX512 COMPILE_OPTIONS)
    list(REMOVE_ITEM _ge_avx512_options "-march=knl")
    set_property(TARGET CMP_Core_AVX512 PROPERTY COMPILE_OPTIONS "${_ge_avx512_options}")
    target_compile_options(CMP_Core_AVX512 PRIVATE -mavx512f)
    unset(_ge_avx512_options)
endif()
FetchContent_Declare(TinyEXR
    GIT_REPOSITORY https://github.com/syoyo/tinyexr.git
    GIT_TAG v1.0.7
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR cmake-not-used)
FetchContent_MakeAvailable(TinyEXR)
enable_language(C)
add_library(GameEngineMiniz STATIC ${tinyexr_SOURCE_DIR}/deps/miniz/miniz.c)
target_include_directories(GameEngineMiniz PUBLIC ${tinyexr_SOURCE_DIR}/deps/miniz)
add_library(GameEngineTinyExr STATIC ${tinyexr_SOURCE_DIR}/tinyexr.cc)
target_include_directories(GameEngineTinyExr PUBLIC ${tinyexr_SOURCE_DIR})
target_link_libraries(GameEngineTinyExr PRIVATE GameEngineMiniz)
