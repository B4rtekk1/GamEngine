#pragma once

#include "Engine/Renderer/Particles/ParticleTypes.h"

namespace Engine {
/** Marks an entity as a source of flipbook particles (rendered smoke / fire atlases). */
struct FlipbookEmitterComponent final {
    Particles::FlipbookEmitter emitter;
};
} // namespace Engine
