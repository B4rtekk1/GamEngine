#pragma once

#include "Engine/Math/Color.h"
#include "Engine/Math/Vec3.h"

#include <cstdint>
#include <string>

namespace Engine::Particles {
struct ParticleEmitter {
    Vec3 position;
    Vec3 minVelocity{-1.0F, 1.0F, -1.0F};
    Vec3 maxVelocity{1.0F, 4.0F, 1.0F};
    Color color{1.0F, 1.0F, 1.0F, 1.0F};
    float minLifeTime = 1.0F;
    float maxLifeTime = 2.0F;
    float minSize = 0.04F;
    float maxSize = 0.12F;
    float spawnRate = 200.0F;
    float accumulator = 0.0F;
};

/**
 * A one-off puff of particles (dust from a bullet hit or a blast): `count`
 * particles spawned at once around `position` with a velocity drawn per axis
 * from [minVelocity, maxVelocity]. Scene::emitParticleBurst() queues it for
 * the renderer's effects particle system, whose dynamics (drag, buoyancy,
 * turbulence) are those of dust.
 */
struct ParticleBurst {
    Vec3 position;
    Vec3 minVelocity{-0.5F, 0.0F, -0.5F};
    Vec3 maxVelocity{0.5F, 1.0F, 0.5F};
    /** HDR colour; alpha is the peak opacity of a particle. */
    Color color{0.5F, 0.48F, 0.45F, 0.35F};
    float minLifeTime = 1.5F;
    float maxLifeTime = 3.0F;
    /** Start size (billboard half-extent); particles grow to about twice this. */
    float minSize = 0.05F;
    float maxSize = 0.15F;
    unsigned count = 16;
    /** Particles start anywhere in a ball of this radius around `position` (0: the emitter's small disc). */
    float spawnRadius = 0.0F;
    /**
     * Frames of the flipbook the particles play over their life: by default the smoke
     * tail of the atlas; 0..24 plays the whole explosion, fire included.
     */
    std::uint32_t firstFrame = 12;
    std::uint32_t lastFrame = 24;
};

/**
 * A flipbook: a texture atlas of `columns` x `rows` frames (row-major, frame 0
 * top-left) that every particle plays over its lifetime, from `firstFrame` to
 * `lastFrame` (inclusive), cross-fading between neighbouring frames. The
 * frames carry their own lighting and alpha (rendered smoke, fire).
 */
struct FlipbookSettings {
    /** Asset path of the atlas, relative to the project's Assets (or Content) folder; empty: a soft puff. */
    std::string texture = "Explosion01_5x5.tga";
    std::uint32_t columns = 5;
    std::uint32_t rows = 5;
    std::uint32_t firstFrame = 0;
    std::uint32_t lastFrame = 24;
    /** Scale of the colour of the frames. */
    float brightness = 1.0F;
    /** How much the hot (orange) parts of the frames glow beyond 1.0 (HDR, feeds the bloom). */
    float emission = 4.0F;
    /** How much the sky ambient tints the frames (they are lit already). */
    float ambientInfluence = 0.35F;
};

/** Where a flipbook of a given system lives and what plays: smoke only (dust of impacts and blasts). */
inline FlipbookSettings dustFlipbook() {
    FlipbookSettings dust;
    dust.firstFrame = 12; // the fire is out: the smoke tail of the atlas
    dust.lastFrame = 24;
    dust.emission = 0.0F;
    return dust;
}

inline constexpr float DefaultFlipbookBuoyancy = 0.9F;

// NOLINTBEGIN(readability-magic-numbers)
/**
 * Particles drawn from a flipbook. The dynamics (buoyancy, drag, turbulence,
 * obstacle flow) are those of a rising, billowing cloud.
 */
struct FlipbookEmitter final : ParticleEmitter {
    float buoyancy = DefaultFlipbookBuoyancy;
    float drag = 0.68F;
    float turbulence = 0.30F;
    float collisionRadius = 0.10F;
    FlipbookSettings flipbook;

    FlipbookEmitter() {
        minVelocity = {-0.35F, 0.5F, -0.35F};
        maxVelocity = {0.35F, 1.4F, 0.35F};
        // The frames are already coloured: white leaves them as authored. Alpha is the peak opacity.
        color = {1.0F, 1.0F, 1.0F, 0.9F};
        minLifeTime = 3.0F;
        maxLifeTime = 4.5F;
        minSize = 0.7F;
        maxSize = 1.2F;
        spawnRate = 4.0F;
    }
};
// NOLINTEND(readability-magic-numbers)
} // namespace Engine::Particles
