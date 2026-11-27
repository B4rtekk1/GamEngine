#pragma once

/**
 * @file Damage.h
 * @brief Unified damage events for destructibles (DamageSystem).
 *
 * Every source of damage (bullets, explosions, melee, crushing or pushing
 * forces) is one DamageEvent. The material model decides what it does:
 * scaled by the material's factor for the damage type, it takes health from
 * the chunk it hits, spreads through the fracture graph's bonds (brittle
 * materials farther, wood along its grain), runs through the material along
 * the shot for `penetration` metres and over `radius` around the point.
 * Plastic materials (metal) dent and bend first and tear once the
 * accumulated strain or damage is too much. Health accumulates: repeated
 * small hits break what a single one does not.
 */

#include "Engine/ECS/Actor.h"
#include "Engine/Math/Vec3.h"

#include <cstdint>
#include <optional>

namespace Engine {
class Scene;
}

namespace Engine::Destruction {

enum class DamageType : std::uint8_t {
    Projectile = 0,
    Explosion = 1,
    Melee = 2,
    /** A sustained force (crushing, pushing, a vehicle): `energy` is what this frame delivers. */
    Continuous = 3,
};

struct DamageEvent final {
    DamageType type = DamageType::Projectile;
    /** World-space point of impact (explosion: the blast centre). */
    Vec3 position;
    /** Direction the damage travels (the shot, the swing, the push). */
    Vec3 direction{0.0F, 0.0F, -1.0F};
    /** Damage energy in health units (see MaterialModel.h). */
    float energy = 35.0F;
    /** Area of effect, metres (explosion: blast radius; 0: the hit point only). */
    float radius = 0.0F;
    /** Metres the damage travels into the material along `direction`, weakening behind the surface. */
    float penetration = 0.0F;
    /**
     * Impulse (N s) given to what breaks off. Explosions: its length is the
     * launch speed (m/s) at the centre instead. None: derived from the event.
     */
    std::optional<Vec3> impulse;
    /** The object that was hit, if known (raycast); otherwise found from the position and direction. */
    ObjectId target{NullObjectId};
};

struct DamageResult final {
    /** The event reached a destructible. */
    bool structural{};
    /** Chunks that broke off or shattered because of it. */
    int broken{};
    /** Chunks that lost their support and collapse as a result. */
    int collapsed{};
    /** A whole object starts to fracture (asynchronous: its pieces appear a frame or two later). */
    bool fractureStarted{};
    /** A plastic object was dented or bent. */
    bool deformed{};
};

/** Applies a damage event to the destructibles of `scene` (and throws loose bodies for explosions). */
DamageResult applyDamage(Scene& scene, const DamageEvent& event);

} // namespace Engine::Destruction
