add_executable(Player Source/main.cpp)
# UserPaths is part of the runtime bootstrap as well as the editor.
if(WIN32)
    target_sources(Player PRIVATE ${PROJECT_SOURCE_DIR}/Platform/Windows/WindowsUserPaths.cpp)
elseif(UNIX)
    target_sources(Player PRIVATE ${PROJECT_SOURCE_DIR}/Platform/Linux/LinuxUserPaths.cpp)
endif()
# Player is a game-agnostic runtime.  GameScripts.dll is compiled by the
# standalone SDK and loaded through ScriptModuleManager at runtime.
set_target_properties(Player PROPERTIES OUTPUT_NAME GamEnginePlayer)
target_include_directories(Player PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(Player PRIVATE Engine)
gameengine_enable_warnings(Player)
gameengine_enable_pch(Player)
gameengine_enable_optimization_flags(Player)
gameengine_enable_sanitizers(Player)
gameengine_enable_release_ipo(Player)
gameengine_copy_runtime_dependencies(Player)
gameengine_copy_default_font(Player)
# A Player run from its build directory (e.g. --benchmark) loads shaders/
# beside the executable. Sync it with the compiled engine shaders on every
# build, not only when Player relinks, so a shader-only change is never
# measured against stale SPIR-V.
add_custom_target(PlayerShaders ALL
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:Player>/shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${GAMEENGINE_SHADER_OUTPUT_DIR}" "$<TARGET_FILE_DIR:Player>/shaders"
        COMMENT "Syncing engine shaders for Player")
add_dependencies(PlayerShaders EngineShaders)
add_dependencies(Player PlayerShaders)
