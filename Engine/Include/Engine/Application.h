#pragma once

#include "Engine/Assets/Content.h"
#include "Engine/Renderer/RenderConfig.h"
#include "Engine/Scene/Scene.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace Engine {
class Renderer;

/** High-level lifecycle owned by an Application. */
class Game {
  public:
    virtual ~Game() = default;

    virtual void onStart(Scene& scene) {}
    virtual void onUpdate(Scene& scene, float deltaTime) {}
    virtual void onFixedUpdate(Scene& scene, float deltaTime) {}
    virtual void onShutdown(Scene& scene) {}
};

struct ApplicationConfig final {
    std::string title = "GamEngine Application";
    std::int32_t width = 1280; // NOLINT
    std::int32_t height = 720; // NOLINT
    bool closeOnEscape = true;
    /**
     * Captures the mouse (CursorMode::Locked) on a left click in the window,
     * as the Editor's Play Mode does; Escape releases it. The capturing click
     * is not passed to the game. Turn off for games that drive the cursor
     * themselves (menus, strategy cameras).
     */
    bool lockCursorOnClick = true;
    float fixedDeltaTime = 1.0F / 60.0F; // NOLINT
    std::uint32_t maxFixedStepsPerFrame = 5;
    float maxFrameDeltaTime = 0.25F; // NOLINT
    /**
     * Let the last PhysX step of a frame run while the frame renders. Results
     * are applied at the start of the next frame, before any game code, which
     * adds one fixed step of latency to physics presentation.
     */
    bool pipelinedPhysics = false;
    std::filesystem::path assetRoot{};
    RenderConfig render{};
    /** When non-zero the loop exits after this many measured frames and writes a profiler report. */
    std::uint32_t benchmarkFrames = 0;
    std::uint32_t benchmarkWarmupFrames = 120; // NOLINT
    /** CSV destination for the benchmark report; the summary is always printed to stdout. */
    std::filesystem::path benchmarkOutput{};
    /**
     * When set, the presented image of frame `screenshotFrame` is written here
     * as a PNG; without a benchmark the application then exits.
     */
    std::filesystem::path screenshotPath{};
    std::uint32_t screenshotFrame = 240; // NOLINT
};

/** High-level application entry point. Owns the window and the render loop. */
class Application final {
  public:
    explicit Application(ApplicationConfig config = {});
    ~Application();

    Application(const Application&) = delete;
    Application& operator=(const Application&) = delete;

    [[nodiscard]] Scene& scene() noexcept {
        return scene_;
    }
    [[nodiscard]] const Scene& scene() const noexcept {
        return scene_;
    }
    [[nodiscard]] Assets::Content& content() noexcept {
        return content_;
    }
    [[nodiscard]] const Assets::Content& content() const noexcept {
        return content_;
    }

    /** Files dropped onto the window from the OS since the last call (thread-safe). */
    [[nodiscard]] static std::vector<std::filesystem::path> takeDroppedFiles();

    /** The renderer, for runtime toggles such as thermal or night vision. */
    [[nodiscard]] Renderer& renderer() noexcept;

    /** Loads the scene and creates GPU resources derived from it. */
    void loadScene(const std::filesystem::path& path);

    /** Called once per frame before rendering, when provided. */
    void setUpdateCallback(std::function<void(Scene&, float)> callback) {
        updateCallback_ = std::move(callback);
    }

    /** Attaches a non-owning high-level game lifecycle to the application. */
    void setGame(Game& game) noexcept {
        game_ = &game;
    }

    /** Requests that the main loop exits after the current frame. */
    void stop() const noexcept;
    [[nodiscard]] bool isRunning() const noexcept;

    /** Starts the main loop and returns after the window is closed. */
    void run();

  private:
    void initializeRuntime();
    void processEvents() const;
    void updateFrame(float deltaTime);
    void updatePhysics(float deltaTime);

    class Impl;
    ApplicationConfig config_;
    Scene scene_;
    Assets::Content content_;
    std::function<void(Scene&, float)> updateCallback_;
    Game* game_{};
    std::unique_ptr<Impl> impl_;
};

} // namespace Engine
