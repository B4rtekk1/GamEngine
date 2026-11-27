// Neural scope on a real scene: training-data capture, image comparison and
// GPU timing of every ScopeRenderMode.
//
//   GE_SCOPE_SCENE=<.scene> GE_SCOPE_OUT=<dir> GE_SCOPE_TASK=capture|compare ./NeuralScopeBenchmark
//
// capture: renders the full scope and the neural input view together
//   (ScopeRenderSettings::trainingCapture) along several camera paths and
//   writes one .nsc file per frame (see Tools/NeuralScope/neural_scope/engine_capture.py).
// compare: for each mode renders a held-out camera path, writes the lens at
//   fixed frames and per-mode GPU timings (timings.json).

#include "Engine/Core/Profiler.h"
#include "Engine/Renderer/Renderer.h"
#include "Engine/Scene/Scene.h"

#include <SDL3/SDL.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Engine::ScopeRenderMode;

struct Pose final {
    Engine::Vec3 position;
    float pitch = 0.0F, yaw = 0.0F;
};

// A walk along the Bistro street (x in [-22, 22]) with the rifle swaying,
// tracking and flicking. `seed` picks the segment, direction and motion style.
Pose streetPath(const int seed, const float t) {
    const float phase = float(seed) * 1.618F;
    const float direction = seed % 2 == 0 ? 1.0F : -1.0F;
    const float start = -18.0F + 36.0F * std::fmod(phase * 0.37F, 1.0F);
    const float speed = 0.005F + 0.025F * std::fmod(phase * 0.71F, 1.0F); // metres per frame
    const float x = std::clamp(start + direction * speed * t, -22.0F, 22.0F);
    const float z = 2.5F + 1.2F * std::sin(phase + t * 0.013F);
    const int style = seed % 3;
    // 0: breathing sway, 1: slow tracking pan, 2: fast flicks between targets.
    const float sway = 0.35F * std::sin(t * 0.09F + phase) + 0.15F * std::sin(t * 0.23F);
    const float pan = style == 1 ? 25.0F * std::sin(t * 0.02F + phase) : 0.0F;
    const float flick = style == 2 ? 18.0F * std::tanh(4.0F * std::sin(t * 0.05F + phase)) : 0.0F;
    const float baseYaw = (direction > 0.0F ? -90.0F : 90.0F) + 30.0F * std::sin(phase * 2.3F);
    return {Engine::Vec3{x, 1.7F + 0.05F * std::sin(t * 0.07F), z},
            -3.0F + 4.0F * std::sin(phase * 1.7F) + sway * 0.6F, baseYaw + pan + flick + sway};
}

// Any scene: wander within a few metres of an anchor (GE_SCOPE_ANCHOR="x y z",
// default the origin) while sweeping the view all around, with the same sway,
// tracking pans and flicks as the street path.
Pose orbitPath(const int seed, const float t, const Engine::Vec3 anchor) {
    const float phase = float(seed) * 1.618F;
    const float radius = 1.0F + 4.0F * std::fmod(phase * 0.53F, 1.0F);
    const float speed = 0.002F + 0.006F * std::fmod(phase * 0.71F, 1.0F); // radians per frame
    const float angle = phase * 3.1F + speed * t;
    const int style = seed % 3;
    const float sway = 0.35F * std::sin(t * 0.09F + phase) + 0.15F * std::sin(t * 0.23F);
    const float pan = style == 1 ? 25.0F * std::sin(t * 0.02F + phase) : 0.0F;
    const float flick = style == 2 ? 18.0F * std::tanh(4.0F * std::sin(t * 0.05F + phase)) : 0.0F;
    const float baseYaw = std::fmod(phase * 97.0F, 360.0F) + 0.15F * t;
    return {Engine::Vec3{anchor.x() + radius * std::cos(angle), anchor.y() + 0.05F * std::sin(t * 0.07F),
                         anchor.z() + radius * std::sin(angle)},
            -8.0F + 14.0F * std::fmod(phase * 0.29F, 1.0F) + sway * 0.6F, baseYaw + pan + flick + sway};
}

// GE_SCOPE_PATH=street (the Bistro street, default) or orbit (any scene).
Pose cameraPath(const int seed, const float t) {
    const char* path = std::getenv("GE_SCOPE_PATH");
    if (path == nullptr || std::string_view{path} != "orbit")
        return streetPath(seed, t);
    Engine::Vec3 anchor{0.0F, 1.7F, 0.0F};
    if (const char* text = std::getenv("GE_SCOPE_ANCHOR")) {
        float x = 0.0F, y = 1.7F, z = 0.0F;
        if (std::sscanf(text, "%f %f %f", &x, &y, &z) == 3)
            anchor = Engine::Vec3{x, y, z};
    }
    return orbitPath(seed, t, anchor);
}

// Drops alpha from RGBA16F.
std::vector<std::uint16_t> rgbOnly(const std::vector<std::uint16_t>& rgba) {
    std::vector<std::uint16_t> rgb(rgba.size() / 4 * 3);
    for (std::size_t i = 0, j = 0; i < rgba.size(); i += 4, j += 3) {
        rgb[j] = rgba[i];
        rgb[j + 1] = rgba[i + 1];
        rgb[j + 2] = rgba[i + 2];
    }
    return rgb;
}

// .nsc: "NSC1", u32 header bytes, JSON header, raw little-endian arrays.
class NscWriter final {
  public:
    void scalar(const std::string& key, const double value) {
        std::ostringstream text;
        text.precision(9);
        text << value;
        scalars_.emplace_back(key, text.str());
    }
    template <typename T>
    void array(const std::string& name, const std::vector<T>& data, const char* dtype,
               const std::vector<std::uint32_t>& shape) {
        std::ostringstream entry;
        entry << "\"" << name << "\":{\"offset\":" << blob_.size() << ",\"dtype\":\"" << dtype << "\",\"shape\":[";
        for (std::size_t i = 0; i < shape.size(); ++i)
            entry << (i ? "," : "") << shape[i];
        entry << "]}";
        arrays_.push_back(entry.str());
        const auto* bytes = reinterpret_cast<const char*>(data.data());
        blob_.insert(blob_.end(), bytes, bytes + data.size() * sizeof(T));
    }
    void write(const std::filesystem::path& path) const {
        std::ostringstream header;
        header << "{";
        for (const auto& [key, value] : scalars_)
            header << "\"" << key << "\":" << value << ",";
        header << "\"arrays\":{";
        for (std::size_t i = 0; i < arrays_.size(); ++i)
            header << (i ? "," : "") << arrays_[i];
        header << "}}";
        const std::string json = header.str();
        std::ofstream out(path, std::ios::binary);
        out.write("NSC1", 4);
        const auto size = static_cast<std::uint32_t>(json.size());
        out.write(reinterpret_cast<const char*>(&size), 4);
        out.write(json.data(), static_cast<std::streamsize>(json.size()));
        out.write(blob_.data(), static_cast<std::streamsize>(blob_.size()));
    }

  private:
    std::vector<std::pair<std::string, std::string>> scalars_;
    std::vector<std::string> arrays_;
    std::vector<char> blob_;
};

struct Harness final {
    // GE_SCOPE_WIDTH/HEIGHT: capture renders two scope views, which may not fit 1080p on 4 GB GPUs.
    int Width = std::getenv("GE_SCOPE_WIDTH") ? std::atoi(std::getenv("GE_SCOPE_WIDTH")) : 1920;
    int Height = std::getenv("GE_SCOPE_HEIGHT") ? std::atoi(std::getenv("GE_SCOPE_HEIGHT")) : 1080;
    SDL_Window* window = nullptr;
    Engine::Scene scene;
    std::unique_ptr<Engine::Renderer> renderer;

    explicit Harness(const std::filesystem::path& path) {
        if (!SDL_InitSubSystem(SDL_INIT_VIDEO))
            throw std::runtime_error(SDL_GetError());
        window = SDL_CreateWindow("Neural scope", Width, Height, SDL_WINDOW_VULKAN | SDL_WINDOW_HIDDEN);
        if (window == nullptr)
            throw std::runtime_error(SDL_GetError());
        scene.load(path);
        Engine::RenderConfig config{.features = Engine::RenderFeatures{.shadows = true, .occlusionCulling = true},
                                    .renderPath = Engine::RenderPath::AsyncCompute,
                                    .antialiasing = Engine::AntialiasingLevel::TAA,
                                    .shadowQuality = Engine::ShadowQuality::High,
                                    .gtaoQuality = Engine::GtaoQuality::High,
                                    .iblQuality = Engine::IblQuality::High};
        renderer = std::make_unique<Engine::Renderer>(config);
        renderer->setProjectRoot(path.parent_path().parent_path().parent_path());
        renderer->initialize(scene, window);
        if (!scene.environmentEquirectangular().empty())
            static_cast<void>(renderer->setEnvironmentEquirectangular(path.parent_path().parent_path() /
                                                                     scene.environmentEquirectangular()));
    }
    ~Harness() {
        renderer.reset();
        if (window)
            SDL_DestroyWindow(window);
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
    }
    void pose(const Pose& p) {
        auto camera = scene.primaryCamera();
        camera.setPosition(p.position);
        camera.setRotation({p.pitch, p.yaw, 0.0F});
    }
    void scope(const float magnification) {
        scene.setScope({.enabled = true, .magnification = magnification, .radius = 0.3F,
                        .resolutionScale = Engine::ScopeOverlay::ResolutionHigh});
    }
    void frame() {
        Engine::Profiler::beginFrame();
        renderer->renderFrame();
        Engine::Profiler::endFrame();
    }
    // Captures come back frames-in-flight later, in request order.
    std::deque<std::string> pending;
    void request(std::string name) {
        renderer->requestScopeCapture();
        pending.push_back(std::move(name));
    }
    template <typename Sink> void collect(Sink&& sink) {
        Engine::ScopeCapture capture;
        while (!pending.empty() && renderer->takeScopeCapture(capture)) {
            sink(pending.front(), capture);
            pending.pop_front();
        }
    }
    // Renders a few more frames so the last requests come back.
    template <typename Sink> void flush(Sink&& sink) {
        for (int i = 0; i < 6 && !pending.empty(); ++i) {
            frame();
            collect(sink);
        }
        pending.clear();
    }
};

std::string modeName(const ScopeRenderMode mode) {
    switch (mode) {
    case ScopeRenderMode::Full:
        return "full";
    case ScopeRenderMode::NeuralUpsample:
        return "upsample";
    case ScopeRenderMode::NeuralLow:
        return "low";
    case ScopeRenderMode::NeuralMedium:
        return "medium";
    case ScopeRenderMode::NeuralHigh:
        return "high";
    case ScopeRenderMode::NeuralUltra:
        return "ultra";
    }
    return "?";
}

float envFloat(const char* name, const float fallback) {
    const char* value = std::getenv(name);
    return value ? std::stof(value) : fallback;
}
int envInt(const char* name, const int fallback) {
    const char* value = std::getenv(name);
    return value ? std::atoi(value) : fallback;
}
} // namespace

TEST(NeuralScopeBenchmark, Run) {
    const char* scenePath = std::getenv("GE_SCOPE_SCENE");
    const char* outPath = std::getenv("GE_SCOPE_OUT");
    if (!scenePath || !outPath)
        GTEST_SKIP() << "Set GE_SCOPE_SCENE and GE_SCOPE_OUT";
    const std::string task = std::getenv("GE_SCOPE_TASK") ? std::getenv("GE_SCOPE_TASK") : "compare";
    const std::filesystem::path out{outPath};
    std::filesystem::create_directories(out);
    Harness harness{scenePath};
    auto& renderer = *harness.renderer;

    if (task == "capture") {
        // Sequences: camera path seed x magnification x input scale.
        const int sequences = envInt("GE_SCOPE_SEQUENCES", 12);
        const int warmup = 16, frames = envInt("GE_SCOPE_FRAMES", 40);
        const float scales[] = {0.35F, 0.5F, 0.65F};
        const float magnifications[] = {4.0F, 6.0F, 8.0F};
        for (int sequence = 0; sequence < sequences; ++sequence) {
            // Continuous spread of input scales and zoom levels (deterministic per seed).
            const float u1 = std::fmod(float(envInt("GE_SCOPE_SEED_BASE", 100) + sequence) * 0.6180339F, 1.0F);
            const float u2 = std::fmod(float(envInt("GE_SCOPE_SEED_BASE", 100) + sequence) * 0.7548777F, 1.0F);
            const float scale = std::getenv("GE_SCOPE_FIXED_SCALES") ? scales[sequence % 3] : 0.3F + 0.4F * u1;
            const float magnification =
                std::getenv("GE_SCOPE_FIXED_SCALES") ? magnifications[(sequence / 3) % 3] : 3.0F + 7.0F * u2;
            renderer.setScopeRenderSettings({.mode = ScopeRenderMode::NeuralUpsample,
                                             .inputScale = scale,
                                             .trainingCapture = true});
            harness.scope(magnification);
            const auto dir = out / ("seq_" + std::to_string(sequence));
            std::filesystem::create_directories(dir);
            // compare uses seeds < 100; GE_SCOPE_SEED_BASE=200 captures held-out validation paths.
            const int seed = envInt("GE_SCOPE_SEED_BASE", 100) + sequence;
            const auto save = [&](const std::string& name, const Engine::ScopeCapture& capture) {
                if (capture.full.empty() || capture.inputColor.empty() || capture.inputDepth.empty())
                    return;
                NscWriter writer;
                writer.scalar("exposure", capture.exposure);
                writer.scalar("projection_a", capture.projectionA);
                writer.scalar("projection_b", capture.projectionB);
                writer.scalar("camera_cut", name == "frame_00000.nsc" ? 1 : 0);
                writer.scalar("magnification", magnification);
                writer.scalar("jitter_u", capture.jitterU);
                writer.scalar("jitter_v", capture.jitterV);
                writer.scalar("jitter_delta_u", capture.jitterDeltaU);
                writer.scalar("jitter_delta_v", capture.jitterDeltaV);
                writer.array("target", rgbOnly(capture.full), "f2", {capture.lensHeight, capture.lensWidth, 3});
                writer.array("low_color", rgbOnly(capture.inputColor), "f2",
                             {capture.inputHeight, capture.inputWidth, 3});
                writer.array("low_depth_device", capture.inputDepth, "f4", {capture.inputHeight, capture.inputWidth});
                writer.array("low_velocity", capture.inputVelocity, "f2",
                             {capture.inputHeight, capture.inputWidth, 2});
                writer.write(dir / name);
            };
            for (int f = 0; f < warmup + frames; ++f) {
                harness.pose(cameraPath(seed, float(f)));
                if (f >= warmup) {
                    char name[32];
                    std::snprintf(name, sizeof(name), "frame_%05d.nsc", f - warmup);
                    harness.request(name);
                }
                harness.frame();
                harness.collect(save);
            }
            harness.flush(save);
            std::cout << "[NeuralScope] captured sequence " << sequence << " (scale " << scale << ", "
                      << magnification << "x)\n";
        }
        return;
    }

    // compare: identical held-out path for every mode.
    std::vector<ScopeRenderMode> modes{ScopeRenderMode::Full,       ScopeRenderMode::NeuralUpsample,
                                       ScopeRenderMode::NeuralLow,  ScopeRenderMode::NeuralMedium,
                                       ScopeRenderMode::NeuralHigh, ScopeRenderMode::NeuralUltra};
    const float inputScale = envFloat("GE_SCOPE_INPUT_SCALE", 0.5F);
    const float magnification = envFloat("GE_SCOPE_MAGNIFICATION", 6.0F);
    const int frames = envInt("GE_SCOPE_FRAMES", 300);
    const int seeds[] = {3, 7, 11};
    const std::vector<int> snapshotFrames{120, 200, 280};
    std::ofstream timings(out / "timings.json");
    timings << "{";
    bool firstMode = true;
    // A baseline frame without the scope prices the scope itself.
    for (int pass = -1; pass < static_cast<int>(modes.size()); ++pass) {
        const bool baseline = pass < 0;
        const ScopeRenderMode mode = baseline ? ScopeRenderMode::Full : modes[std::size_t(pass)];
        const std::string name = baseline ? "no_scope" : modeName(mode);
        renderer.setScopeRenderSettings({.mode = mode, .inputScale = inputScale});
        std::map<std::string, std::vector<float>> zones;
        std::vector<float> totals;
        const auto writeSnapshot = [&](const std::string& file, const Engine::ScopeCapture& capture) {
            NscWriter writer;
            writer.scalar("exposure", capture.exposure);
            writer.array("lens", rgbOnly(capture.lens), "f2", {capture.lensHeight, capture.lensWidth, 3});
            if (!capture.inputColor.empty())
                writer.array("low_color", rgbOnly(capture.inputColor), "f2",
                             {capture.inputHeight, capture.inputWidth, 3});
            writer.write(out / file);
        };
        for (const int seed : seeds) {
            if (baseline)
                harness.scene.setScope({});
            else
                harness.scope(magnification);
            for (int f = 0; f < frames; ++f) {
                harness.pose(cameraPath(seed, float(f)));
                const bool snapshot =
                    !baseline && std::ranges::find(snapshotFrames, f) != snapshotFrames.end();
                if (snapshot)
                    harness.request(name + "_seed" + std::to_string(seed) + "_f" + std::to_string(f) + ".nsc");
                harness.frame();
                harness.collect(writeSnapshot);
                const auto profile = renderer.gpuProfile();
                if (f < 60 || !profile)
                    continue;
                totals.push_back(profile->frameMilliseconds);
                std::map<std::string, float> frameZones;
                for (const auto& event : profile->events)
                    frameZones[std::string{Engine::Profiler::name(event.name)}] += event.endMs - event.startMs;
                for (const auto& [zone, ms] : frameZones)
                    zones[zone].push_back(ms);
            }
            harness.flush(writeSnapshot);
        }
        const auto median = [](std::vector<float> values) {
            if (values.empty())
                return 0.0F;
            std::ranges::sort(values);
            return values[values.size() / 2];
        };
        std::cout << "[NeuralScope] " << name << ": GPU frame median " << median(totals) << " ms  ("
                  << renderer.scopeRenderStatus() << ")\n";
        timings << (firstMode ? "" : ",") << "\"" << name << "\":{\"frame_ms\":" << median(totals)
                << ",\"status\":\"" << renderer.scopeRenderStatus() << "\",\"zones\":{";
        firstMode = false;
        bool firstZone = true;
        for (const auto& [zone, values] : zones) {
            // Scope zones plus the heaviest main-view zones for context.
            timings << (firstZone ? "" : ",") << "\"" << zone << "\":" << median(values);
            firstZone = false;
        }
        timings << "}}";
    }
    timings << "}\n";
}
