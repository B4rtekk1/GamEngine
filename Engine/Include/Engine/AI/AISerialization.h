#pragma once

/** Scene file records of the AI components (AI_AGENT, AI_PERCEIVABLE, AI_PATROL, NAV_SURFACE, NAV_LINK). */

#include "Engine/ECS/Registry.h"

#include <iosfwd>
#include <string>

namespace Engine::AI {

/** Writes one line per AI component of `entity`. */
void writeComponents(std::ostream& out, const Registry& registry, Entity entity);

/**
 * Reads the record named `token` (already extracted from the stream) into `entity`.
 * Returns false when `token` is not an AI record; throws std::runtime_error on malformed data.
 */
bool readComponent(const std::string& token, std::istream& in, Registry& registry, Entity entity);

} // namespace Engine::AI
