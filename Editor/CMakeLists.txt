add_executable(Editor
        Source/main.cpp Source/App/EditorEntityHelpers.cpp Source/Build/GameBuildPipeline.cpp Source/ComponentDescriptor.cpp Source/EditorUi.cpp Source/UI/EditorTheme.cpp Source/UI/EditorIcons.cpp Source/UI/EditorWidgets.cpp Source/UI/PropertyGrid.cpp Source/UI/ComponentCard.cpp Source/EditorPreferences.cpp
        Source/Panels/EditorStyle.cpp Source/Panels/EditorSceneSession.cpp Source/Panels/HierarchyPanel.cpp Source/Panels/ComponentsPanel.cpp Source/Panels/AssetManagerPanel.cpp Source/Panels/ShaderGraphPanel.cpp Source/Panels/ProfilerPanel.cpp Source/AssetImporter.cpp Source/Panels/ConsolePanel.cpp Source/Panels/TerminalPanel.cpp Source/Platform/WindowsTitleBar.cpp ${PROJECT_SOURCE_DIR}/Platform/Terminal/TerminalBuffer.cpp
        Include/Editor/EditorState.h)
if (WIN32)
    target_sources(Editor PRIVATE ${PROJECT_SOURCE_DIR}/Platform/Windows/Win32FileWatcher.cpp ${PROJECT_SOURCE_DIR}/Platform/Windows/ConPtyTerminal.cpp ${PROJECT_SOURCE_DIR}/Platform/Windows/WindowsUserPaths.cpp)
elseif (UNIX AND NOT APPLE)
    target_sources(Editor PRIVATE ${PROJECT_SOURCE_DIR}/Platform/Linux/InotifyFileWatcher.cpp ${PROJECT_SOURCE_DIR}/Platform/Linux/LinuxUserPaths.cpp ${PROJECT_SOURCE_DIR}/Platform/Linux/PtyTerminal.cpp)
    find_library(GAMEENGINE_PTY_LIBRARY NAMES util REQUIRED)
    target_link_libraries(Editor PRIVATE ${GAMEENGINE_PTY_LIBRARY})
endif ()
target_include_directories(Editor PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/Include" "${PROJECT_SOURCE_DIR}")
target_compile_definitions(Editor PRIVATE GAMEENGINE_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
if (GE_DISTRIBUTION_BUILD)
    target_compile_definitions(Editor PRIVATE GE_DISTRIBUTION_BUILD=1)
endif ()
target_link_libraries(Editor PRIVATE DearImGui GameEngineImNodes Engine SDL3::SDL3 Vulkan::Vulkan GameEngineMiniz)
if (WIN32)
    target_link_libraries(Editor PRIVATE Comdlg32 Shell32 dwmapi comctl32)
endif ()
gameengine_enable_warnings(Editor)
gameengine_enable_pch(Editor)
gameengine_enable_optimization_flags(Editor)
gameengine_enable_release_ipo(Editor)
gameengine_enable_sanitizers(Editor)
gameengine_copy_runtime_dependencies(Editor)
gameengine_copy_default_font(Editor)
add_dependencies(Editor EngineShaders BrdfLutAsset)
# Sync the compiled engine shaders beside the Editor (and into the game runtime
# template) on every build, not only when Editor relinks: a shader-only change
# otherwise left the Editor loading stale SPIR-V. Mirrors PlayerShaders.
set(GAMEENGINE_EDITOR_SHADER_SYNC
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:Editor>/shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${GAMEENGINE_SHADER_OUTPUT_DIR}" "$<TARGET_FILE_DIR:Editor>/shaders")
if (TARGET Player)
    list(APPEND GAMEENGINE_EDITOR_SHADER_SYNC
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:Editor>/${GAMEENGINE_RUNTIME_DIRECTORY}/shaders"
            COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${GAMEENGINE_SHADER_OUTPUT_DIR}" "$<TARGET_FILE_DIR:Editor>/${GAMEENGINE_RUNTIME_DIRECTORY}/shaders")
endif ()
add_custom_target(EditorShaders ALL
        ${GAMEENGINE_EDITOR_SHADER_SYNC}
        COMMENT "Syncing engine shaders for Editor")
add_dependencies(EditorShaders EngineShaders)
add_dependencies(Editor EditorShaders)
add_custom_command(TARGET Editor POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:Editor>/Assets/BRDF"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${GAMEENGINE_GAME_ROOT}/Assets/BRDF/brdf_lut.bin" "$<TARGET_FILE_DIR:Editor>/Assets/BRDF/brdf_lut.bin"
        COMMENT "Copying BRDF LUT for Editor")

# Keep development and portable Editors on the exact same project-script
# contract. Packaging.cmake installs this layout for a portable package; this
# post-build copy makes it available beside an Editor launched from its build
# directory as well.
add_custom_command(TARGET Editor POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:Editor>/SDK/Lib"
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:Editor>/SDK/ThirdParty"
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:Editor>/SDK/Tools"
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:Editor>/SDK/GameScripts"
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:Editor>/SDK/Plugin"
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:Editor>/Plugins"
        # Public headers only: the scripting entry headers and their includes.
        COMMAND ${CMAKE_COMMAND} "-DGE_SDK_HEADER_SOURCE=${PROJECT_SOURCE_DIR}/Engine/Include"
                "-DGE_SDK_HEADER_DESTINATION=$<TARGET_FILE_DIR:Editor>/SDK/Include"
                -P "${PROJECT_SOURCE_DIR}/cmake/CopySdkPublicHeaders.cmake"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${GLM_INCLUDE_DIR}/glm" "$<TARGET_FILE_DIR:Editor>/SDK/ThirdParty/glm"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_LINKER_FILE:Engine>" "$<TARGET_FILE_DIR:Editor>/SDK/Lib/$<TARGET_LINKER_FILE_NAME:Engine>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PROJECT_SOURCE_DIR}/Player/GameScriptsPCH.h" "$<TARGET_FILE_DIR:Editor>/SDK/GameScriptsPCH.h"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PROJECT_SOURCE_DIR}/Tools/GenerateGameScriptsModule.cmake" "$<TARGET_FILE_DIR:Editor>/SDK/Tools/GenerateGameScriptsModule.cmake"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PROJECT_SOURCE_DIR}/cmake/GameScriptsStandalone/CMakeLists.txt" "$<TARGET_FILE_DIR:Editor>/SDK/GameScripts/CMakeLists.txt"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PROJECT_SOURCE_DIR}/cmake/PluginStandalone/CMakeLists.txt" "$<TARGET_FILE_DIR:Editor>/SDK/Plugin/CMakeLists.txt"
        COMMENT "Copying C++ scripting SDK for Editor")

# A build export consumes this fixed runtime template.  Keeping it beside the
# Editor makes development and portable Editor builds follow the same contract.
if (TARGET Player)
    add_custom_command(TARGET Editor POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:Editor>/${GAMEENGINE_RUNTIME_DIRECTORY}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:Engine>" "$<TARGET_FILE_DIR:Editor>/${GAMEENGINE_RUNTIME_DIRECTORY}/$<TARGET_FILE_NAME:Engine>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:SDL3::SDL3-shared>" "$<TARGET_FILE_DIR:Editor>/${GAMEENGINE_RUNTIME_DIRECTORY}/$<TARGET_FILE_NAME:SDL3::SDL3-shared>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:Player>" "$<TARGET_FILE_DIR:Editor>/${GAMEENGINE_RUNTIME_DIRECTORY}/$<TARGET_FILE_NAME:Player>"
            COMMAND ${CMAKE_COMMAND} -E copy_directory "$<TARGET_FILE_DIR:Player>/Fonts" "$<TARGET_FILE_DIR:Editor>/${GAMEENGINE_RUNTIME_DIRECTORY}/Fonts"
            COMMAND ${CMAKE_COMMAND} -E copy_directory "$<TARGET_FILE_DIR:Player>/Licenses" "$<TARGET_FILE_DIR:Editor>/${GAMEENGINE_RUNTIME_DIRECTORY}/Licenses"
            # Exported games load the BRDF LUT beside their executable.
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:Editor>/${GAMEENGINE_RUNTIME_DIRECTORY}/Assets/BRDF"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${GAMEENGINE_GAME_ROOT}/Assets/BRDF/brdf_lut.bin" "$<TARGET_FILE_DIR:Editor>/${GAMEENGINE_RUNTIME_DIRECTORY}/Assets/BRDF/brdf_lut.bin"
            COMMENT "Copying runtime template for game builds")
    add_dependencies(Editor Player)
endif ()

if (UNIX AND NOT APPLE AND TARGET Player)
    add_custom_command(TARGET Editor POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:SDL3::SDL3-shared>" "$<TARGET_FILE_DIR:Editor>/${GAMEENGINE_RUNTIME_DIRECTORY}/$<TARGET_SONAME_FILE_NAME:SDL3::SDL3-shared>")
endif ()

if (WIN32 AND TARGET Player)
    add_custom_command(TARGET Editor POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:Player> "$<TARGET_FILE_DIR:Editor>/${GAMEENGINE_RUNTIME_DIRECTORY}"
            COMMAND_EXPAND_LISTS)
endif ()
