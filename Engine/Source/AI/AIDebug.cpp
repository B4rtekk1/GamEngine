#include "AIWorld.h"

#include "Engine/Math/Color.h"

#include <cmath>

namespace Engine::AI {

/** Accumulates a coloured triangle soup that becomes one debug mesh. */
struct DebugMesh final {
    std::vector<Vertex> vertices;
    std::vector<std::uint32_t> indices;

    void triangle(const glm::vec3& a, const glm::vec3& b, const glm::vec3& c, const glm::vec3& color) {
        const glm::vec3 n = glm::normalize(glm::cross(b - a, c - a) + glm::vec3(1e-9F));
        const auto base = static_cast<std::uint32_t>(vertices.size());
        for (const glm::vec3& p : {a, b, c}) {
            Vertex v;
            v.position = Vec3{p.x, p.y, p.z};
            v.color = Vec3{color.x, color.y, color.z};
            v.normal = Vec3{n.x, n.y, n.z};
            v.tangent = Vec4{1.0F, 0.0F, 0.0F, 1.0F};
            vertices.push_back(v);
        }
        indices.insert(indices.end(), {base, base + 1, base + 2});
    }
    /** Double sided so the overlay is visible from any angle. */
    void quad(const glm::vec3& a, const glm::vec3& b, const glm::vec3& c, const glm::vec3& d, const glm::vec3& color) {
        triangle(a, b, c, color);
        triangle(a, c, d, color);
        triangle(a, c, b, color);
        triangle(a, d, c, color);
    }
    /** A flat ribbon along a segment. */
    void ribbon(const glm::vec3& a, const glm::vec3& b, const float width, const glm::vec3& color) {
        glm::vec3 side = glm::cross(b - a, glm::vec3(0, 1, 0));
        if (glm::dot(side, side) < 1e-8F)
            return;
        side = glm::normalize(side) * (width * 0.5F);
        quad(a - side, a + side, b + side, b - side, color);
    }
    [[nodiscard]] bool empty() const {
        return indices.empty();
    }
};

namespace {

glm::vec3 areaColor(const std::uint8_t area) {
    switch (area) {
    case Area::Road: return {0.75F, 0.75F, 0.55F};
    case Area::Grass: return {0.35F, 0.85F, 0.35F};
    case Area::Mud: return {0.62F, 0.42F, 0.22F};
    case Area::Water: return {0.25F, 0.55F, 0.95F};
    case Area::Door: return {0.95F, 0.85F, 0.25F};
    case Area::Hazard: return {0.95F, 0.25F, 0.2F};
    default: return {0.18F, 0.8F, 0.55F};
    }
}

glm::vec3 modeColor(const AgentMode mode) {
    switch (mode) {
    case AgentMode::Combat: return {1.0F, 0.2F, 0.15F};
    case AgentMode::Search: return {1.0F, 0.6F, 0.1F};
    case AgentMode::Investigate: return {1.0F, 0.95F, 0.2F};
    case AgentMode::Flee: return {0.9F, 0.2F, 0.9F};
    case AgentMode::Dead: return {0.3F, 0.3F, 0.3F};
    default: return {0.2F, 0.85F, 1.0F};
    }
}

} // namespace

void AIWorld::replaceDebugActor(Actor& actor, const char* name, DebugMesh& soup) {
    if (actor.valid())
        scene.destroy(actor);
    actor = {};
    if (soup.indices.empty())
        return;
    Mesh mesh;
    mesh.vertices = std::move(soup.vertices);
    mesh.indices = std::move(soup.indices);
    mesh.recalculateLocalBounds();
    PBRMaterial material;
    material.baseColor = Math::Color::from_rgb(1.0F, 1.0F, 1.0F);
    material.roughness = 1.0F;
    material.metallic = 0.0F;
    material.baseColor = Math::Color::from_rgb(0.6F, 0.6F, 0.6F);
    material.doubleSided = false; // the soup already has both windings; the foliage pipeline is not needed
    actor = scene.createMesh(name, std::make_shared<const Mesh>(std::move(mesh)), material);
    actor.setCastShadow(false);
}

void AIWorld::updateDebug() {
    if (settings.debugFlags == 0) {
        if (debugNavActor_.valid() || debugCoverActor_.valid() || debugPathActor_.valid()) {
            DebugMesh none;
            replaceDebugActor(debugNavActor_, "__AI Debug NavMesh", none);
            replaceDebugActor(debugCoverActor_, "__AI Debug Cover", none);
            replaceDebugActor(debugPathActor_, "__AI Debug Paths", none);
        }
        return;
    }
    if (now < nextDebug_ || nav == nullptr)
        return;
    nextDebug_ = now + 0.25F;
    glm::vec3 focus{};
    bool haveFocus = false;
    for (const TargetInfo& t : targets)
        if (!t.agent) {
            focus = t.position;
            haveFocus = true;
            break;
        }
    if (!haveFocus && !agents.empty()) {
        focus = agents.begin()->second->pos;
        haveFocus = true;
    }
    if (!haveFocus)
        return;
    const float radius = 60.0F;
    const glm::vec3 lo = focus - glm::vec3(radius, 200.0F, radius);
    const glm::vec3 hi = focus + glm::vec3(radius, 200.0F, radius);

    if ((settings.debugFlags & DebugNavMesh) != 0) {
        const bool moved = glm::distance(glm::vec2(focus.x, focus.z), glm::vec2(debugFocus_.x, debugFocus_.z)) > 12.0F;
        if (nav->revision() != debugRevision_ || moved || !debugNavActor_.valid()) {
            debugRevision_ = nav->revision();
            debugFocus_ = focus;
            std::vector<glm::vec3> triangles;
            std::vector<std::uint8_t> areas;
            nav->debugTriangles(lo, hi, triangles, &areas);
            DebugMesh soup;
            for (std::size_t i = 0; i + 2 < triangles.size(); i += 3) {
                const glm::vec3 lift{0.0F, 0.07F, 0.0F};
                soup.triangle(triangles[i] + lift, triangles[i + 1] + lift, triangles[i + 2] + lift,
                              areaColor(areas[i / 3]));
            }
            // Polygon outlines make the tessellation readable.
            std::vector<PolyRef> refs;
            nav->polysInBox(lo, hi, refs);
            for (const PolyRef ref : refs) {
                const NavPoly& p = *nav->poly(ref);
                for (int e = 0; e < 4; ++e)
                    soup.ribbon(p.corner(e) + glm::vec3(0, 0.1F, 0), p.corner((e + 1) % 4) + glm::vec3(0, 0.1F, 0), 0.05F,
                                {0.02F, 0.25F, 0.15F});
            }
            replaceDebugActor(debugNavActor_, "__AI Debug NavMesh", soup);
        }
    } else if (debugNavActor_.valid()) {
        DebugMesh none;
        replaceDebugActor(debugNavActor_, "__AI Debug NavMesh", none);
    }

    if ((settings.debugFlags & DebugCover) != 0) {
        std::vector<CoverPoint*> points;
        cover.query(focus, radius, points);
        DebugMesh soup;
        for (const CoverPoint* c : points) {
            const float height = c->height == CoverHeight::High ? 1.8F : 0.8F;
            const glm::vec3 color = c->occupant != 0 ? glm::vec3(1.0F, 0.5F, 0.1F)
                                    : c->height == CoverHeight::High ? glm::vec3(0.15F, 0.45F, 1.0F)
                                                                      : glm::vec3(0.4F, 0.8F, 1.0F);
            const glm::vec3 side = glm::normalize(glm::cross(c->normal, glm::vec3(0, 1, 0))) * 0.2F;
            const glm::vec3 p = c->position;
            soup.quad(p - side, p + side, p + side + glm::vec3(0, height, 0), p - side + glm::vec3(0, height, 0), color);
            soup.ribbon(p + glm::vec3(0, 0.12F, 0), p + c->normal * 0.9F + glm::vec3(0, 0.12F, 0), 0.08F, color);
        }
        replaceDebugActor(debugCoverActor_, "__AI Debug Cover", soup);
    } else if (debugCoverActor_.valid()) {
        DebugMesh none;
        replaceDebugActor(debugCoverActor_, "__AI Debug Cover", none);
    }

    if ((settings.debugFlags & DebugPaths) != 0) {
        DebugMesh soup;
        for (const auto& [entity, agent] : agents) {
            const glm::vec3 color = modeColor(agent->mode);
            const auto& corners = agent->nav.corners();
            glm::vec3 previous = agent->pos + glm::vec3(0, 0.3F, 0);
            for (const PathPoint& corner : corners) {
                const glm::vec3 point = corner.pos + glm::vec3(0, 0.3F, 0);
                soup.ribbon(previous, point, 0.1F, color);
                previous = point;
            }
            // A pole above the agent in its mode colour, taller the more it knows.
            const glm::vec3 head = agent->pos + glm::vec3(0, 2.3F, 0);
            soup.quad(head - glm::vec3(0.12F, 0, 0), head + glm::vec3(0.12F, 0, 0),
                      head + glm::vec3(0.12F, 0.3F + agent->awareness * 0.7F, 0),
                      head - glm::vec3(0.12F, 0, 0) + glm::vec3(0, 0.3F + agent->awareness * 0.7F, 0), color);
        }
        replaceDebugActor(debugPathActor_, "__AI Debug Paths", soup);
    } else if (debugPathActor_.valid()) {
        DebugMesh none;
        replaceDebugActor(debugPathActor_, "__AI Debug Paths", none);
    }
}

} // namespace Engine::AI
