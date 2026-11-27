#pragma once

/**
 * @file Gameplay.h
 * @brief One include for game scripts: the Script base class and the
 * gameplay-facing engine APIs it works with.
 *
 *     #include <Engine/Scripting/Gameplay.h>
 *
 *     class Spinner final : public Engine::Script {
 *       public:
 *         GE_PROPERTY(Range(0.0F, 720.0F), Tooltip("Degrees per second."))
 *         float Speed = 90.0F;
 *
 *         void onUpdate(float dt) override { rotate({0.0F, Speed * dt, 0.0F}); }
 *     };
 *
 * See docs/ScriptingApi.md for a tour of the API.
 */

#include "Engine/ECS/Actor.h"
#include "Engine/Input/Input.h"
#include "Engine/Math/Color.h"
#include "Engine/Math/Quat.h"
#include "Engine/Math/Vec2.h"
#include "Engine/Math/Vec3.h"
#include "Engine/Physics/PhysicsSystem.h"
#include "Engine/Scene/Scene.h"
#include "Engine/Scripting/Script.h"
#include "Engine/Scripting/ScriptAttributes.h"
#include "Engine/Scripting/ScriptEvents.h"
#include "Engine/Scripting/ScriptTimers.h"
