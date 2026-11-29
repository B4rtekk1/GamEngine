#pragma once

/** @file ThermalSignatureComponent.h Heat an object shows in thermal vision. */

#include <algorithm>
#include <cmath>

namespace Engine {
/**
 * Surface temperature of an entity's meshes as seen through thermal vision
 * (Renderer::setThermalVisionSettings).
 *
 * Without this component a surface takes the environment's temperature,
 * warmed by direct sun and by its own emission; with it, the entity's
 * renderables show @ref temperature instead (a soldier ~33 C at the skin
 * of the clothing, an engine block ~80 C, a fresh barrel 60-200 C).
 * Changing it at runtime (an engine warming up) costs one instance upload.
 */
struct ThermalSignatureComponent final {
    /** Apparent surface temperature, degrees Celsius. */
    float temperature{33.0F};
    /** 0 keeps the environment model, 1 shows exactly @ref temperature. */
    float intensity{1.0F};
    bool enabled{true};

    /**
     * Value the renderer stores per instance: the blended target encoded as
     * Kelvin (so 0 means "no signature"), weighted by the intensity in the
     * fractional thousands: kelvin + 1000 * round(intensity * 1000).
     */
    [[nodiscard]] float encoded() const noexcept {
        if (!enabled || intensity <= 0.0F)
            return 0.0F;
        const float kelvin = std::clamp(temperature, -200.0F, 700.0F) + 273.15F;
        const float weight = std::clamp(intensity, 0.0F, 1.0F);
        return kelvin + 1000.0F * std::max(1.0F, std::round(weight * 1000.0F));
    }
};
} // namespace Engine
