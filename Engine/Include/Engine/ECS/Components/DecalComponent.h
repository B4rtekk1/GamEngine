#pragma once

/** @file DecalComponent.h Projected (deferred-style) surface decals. */

#include "Engine/Math/Math.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <glm/glm.hpp>
#include <string>

namespace Engine {
/**
 * Built-in procedural decal looks. They need no texture asset, so gameplay
 * can spawn impacts and scorch marks in any project; `Texture` uses the
 * component's albedo (and optional normal) image instead.
 */
enum class DecalShape : std::uint8_t {
    Texture,
    BulletHole,
    Scorch,
    Blood,
    Dirt,
    Crack,
};

/** Which material channels of the receiving surface a decal replaces. */
enum DecalChannel : std::uint8_t {
    DecalChannelAlbedo = 1U << 0U,
    DecalChannelNormal = 1U << 1U,
    DecalChannelRoughnessMetallic = 1U << 2U,
    DecalChannelEmissive = 1U << 3U,
    DecalChannelAll = DecalChannelAlbedo | DecalChannelNormal | DecalChannelRoughnessMetallic | DecalChannelEmissive,
};

/**
 * A box projector that paints onto every opaque surface inside it.
 *
 * The entity transform places a unit cube ([-0.5, 0.5] on every axis, so
 * its scale is the decal's size in metres). The decal faces local +Y: it
 * projects along -Y onto the surfaces in the box, with image U along local
 * +X and image up along local +Z. Surfaces facing away from +Y fade out
 * (see @ref angleFade), so a decal never smears down the side of a wall.
 *
 * The decal is applied to the surface before lighting, so it is lit,
 * shadowed, reflected and made wet exactly like the material under it.
 */
struct DecalComponent final {
    DecalShape shape{DecalShape::BulletHole};
    /** Project-relative albedo image (RGBA, alpha is coverage); used by DecalShape::Texture. */
    std::string albedoTexture;
    /** Optional tangent-space normal map (OpenGL convention, green up). */
    std::string normalTexture;
    /** Linear RGB tint multiplied into the albedo. */
    Vec3 color{1.0F, 1.0F, 1.0F};
    /** Overall coverage, 0..1. Animate it to fade decals in or out. */
    float opacity{1.0F};
    float roughness{0.75F};
    float metallic{0.0F};
    /** Strength of the decal's normal perturbation; 0 keeps the surface normal. */
    float normalStrength{1.0F};
    /** Linear emitted colour (for example glowing hot metal around an impact). */
    Vec3 emissiveColor{1.0F, 0.35F, 0.08F};
    /** Emission intensity; 0 disables it. */
    float emissiveIntensity{0.0F};
    /**
     * Cosine of the angle between the receiving surface and the decal's +Y
     * below which it is fully faded out. 0 accepts up to 90 degrees.
     */
    float angleFade{0.25F};
    /** Fraction of the box depth over which the decal fades at its near and far faces. */
    float edgeFade{0.25F};
    /** Decals are applied in ascending order; a higher value paints on top. */
    std::int32_t sortOrder{0};
    /** Per-decal variation of the procedural shapes. */
    std::uint32_t seed{1};
    /** Bitmask of DecalChannel values. */
    std::uint8_t channels{DecalChannelAll};
    bool enabled{true};

    [[nodiscard]] bool visible() const noexcept {
        return enabled && opacity > 0.0F && channels != 0U &&
               (shape != DecalShape::Texture || !albedoTexture.empty() || !normalTexture.empty());
    }
};

/**
 * Euler rotation (degrees, TransformComponent convention T * Rx * Ry * Rz * S)
 * that points a decal's +Y along @p normal and turns it by @p spinDegrees
 * around that normal. Use it to place an impact decal on a hit surface.
 */
[[nodiscard]] inline Vec3 decalRotationFromNormal(const Vec3& normal, const float spinDegrees = 0.0F) noexcept {
    glm::vec3 y = normal.native();
    const float length = glm::length(y);
    y = length > 1.0e-6F ? y / length : glm::vec3{0.0F, 1.0F, 0.0F};
    // Any axis not parallel to the normal yields a valid frame.
    const glm::vec3 reference = std::abs(y.y) < 0.95F ? glm::vec3{0.0F, 1.0F, 0.0F} : glm::vec3{0.0F, 0.0F, 1.0F};
    glm::vec3 x = glm::normalize(glm::cross(reference, y));
    glm::vec3 z = glm::cross(x, y);
    const float spin = glm::radians(spinDegrees);
    const glm::vec3 spunX = x * std::cos(spin) - z * std::sin(spin);
    z = glm::cross(spunX, y);
    x = spunX;
    // R = Rx * Ry * Rz has column 0 = x, column 1 = y, column 2 = z, where
    // column 2 = (sin ry, -sin rx cos ry, cos rx cos ry) and
    // column 1.x = -cos ry sin rz, column 0.x = cos ry cos rz.
    const float ry = std::asin(std::clamp(z.x, -1.0F, 1.0F));
    float rx = 0.0F;
    float rz = 0.0F;
    if (std::abs(z.x) < 0.9999F) {
        rx = std::atan2(-z.y, z.z);
        rz = std::atan2(-y.x, x.x);
    } else {
        // Gimbal lock: fold the whole remaining turn into X.
        rx = std::atan2(y.z, y.y);
    }
    return Vec3{glm::degrees(rx), glm::degrees(ry), glm::degrees(rz)};
}
} // namespace Engine
