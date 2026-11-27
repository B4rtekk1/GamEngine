#include "Engine/Destruction/Deformation.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <vector>

namespace Engine::Destruction {

glm::vec3 dentDisplacement(const glm::vec3& point, const std::span<const Dent> dents) {
    glm::vec3 total{0.0F};
    for (const Dent& dent : dents) {
        const float radius = std::max(dent.radius, 1.0e-4F);
        const glm::vec3 offset = point - dent.point;
        const float squared = glm::dot(offset, offset) / (radius * radius);
        if (squared >= 1.0F)
            continue;
        const float falloff = (1.0F - squared) * (1.0F - squared);
        total += dent.direction * (dent.depth * falloff);
    }
    return total;
}

namespace {

Vertex midpoint(const Vertex& a, const Vertex& b) {
    Vertex v = a;
    v.position = Vec3{(a.position.native() + b.position.native()) * 0.5F};
    v.color = Vec3{(a.color.native() + b.color.native()) * 0.5F};
    v.texCoord = Vec2{(a.texCoord.native() + b.texCoord.native()) * 0.5F};
    v.texCoord1 = Vec2{(a.texCoord1.native() + b.texCoord1.native()) * 0.5F};
    const glm::vec3 n = a.normal.native() + b.normal.native();
    v.normal = Vec3{glm::dot(n, n) > 1.0e-12F ? glm::normalize(n) : a.normal.native()};
    const glm::vec4 t = a.tangent.native() + b.tangent.native();
    const glm::vec3 t3{t};
    v.tangent = glm::dot(t3, t3) > 1.0e-12F ? Vec4{glm::vec4{glm::normalize(t3), a.tangent.native().w}} : a.tangent;
    return v;
}

} // namespace

int tessellate(Mesh& mesh, const glm::vec3 scale, const float maxEdge, const std::size_t maxTriangles) {
    int levels = 0;
    const float limit = std::max(maxEdge, 1.0e-3F);
    for (;;) {
        const std::size_t triangles = mesh.indices.size() / 3;
        if (triangles * 4 > maxTriangles)
            break;
        float longest = 0.0F;
        for (std::size_t t = 0; t + 2 < mesh.indices.size(); t += 3)
            for (int k = 0; k < 3; ++k) {
                const glm::vec3 a = mesh.vertices[mesh.indices[t + k]].position.native() * scale;
                const glm::vec3 b = mesh.vertices[mesh.indices[t + (k + 1) % 3]].position.native() * scale;
                longest = std::max(longest, glm::distance(a, b));
            }
        if (longest <= limit)
            break;
        // One midpoint per edge (keyed by its vertex pair): neighbours stay watertight.
        std::unordered_map<std::uint64_t, std::uint32_t> midpoints;
        midpoints.reserve(mesh.indices.size());
        std::vector<std::uint32_t> indices;
        indices.reserve(mesh.indices.size() * 4);
        const auto split = [&](const std::uint32_t a, const std::uint32_t b) {
            const std::uint64_t key = (std::uint64_t{std::min(a, b)} << 32U) | std::max(a, b);
            if (const auto found = midpoints.find(key); found != midpoints.end())
                return found->second;
            const auto index = static_cast<std::uint32_t>(mesh.vertices.size());
            mesh.vertices.push_back(midpoint(mesh.vertices[a], mesh.vertices[b]));
            midpoints.emplace(key, index);
            return index;
        };
        for (std::size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
            const std::uint32_t a = mesh.indices[t];
            const std::uint32_t b = mesh.indices[t + 1];
            const std::uint32_t c = mesh.indices[t + 2];
            const std::uint32_t ab = split(a, b);
            const std::uint32_t bc = split(b, c);
            const std::uint32_t ca = split(c, a);
            indices.insert(indices.end(), {a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca});
        }
        mesh.indices = std::move(indices);
        ++levels;
    }
    if (levels > 0) {
        // The old sections, meshlets and LODs refer to the old index stream.
        mesh.renderSections.clear();
        mesh.drawRanges.clear();
        mesh.meshlets.clear();
        mesh.meshletVertices.clear();
        mesh.meshletTriangles.clear();
        mesh.meshletClusters.clear();
        mesh.lodIndices.clear();
        mesh.cookedConvex.reset();
        mesh.recalculateLocalBounds();
        mesh.markGeometryChanged();
    }
    return levels;
}

DeformedRange deform(Mesh& mesh, const glm::vec3 scale, const glm::vec3 offset, const std::span<const Dent> dents) {
    DeformedRange range{};
    if (dents.empty() || mesh.vertices.empty())
        return range;
    const glm::vec3 inverse = 1.0F / glm::max(glm::abs(scale), glm::vec3{1.0e-6F}) * glm::sign(scale);
    std::vector<bool> moved(mesh.vertices.size(), false);
    std::uint32_t first = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t last = 0;
    for (std::uint32_t i = 0; i < mesh.vertices.size(); ++i) {
        const glm::vec3 p = mesh.vertices[i].position.native() * scale + offset;
        const glm::vec3 displacement = dentDisplacement(p, dents);
        const float length = glm::length(displacement);
        if (length < 1.0e-6F)
            continue;
        mesh.vertices[i].position = Vec3{(p + displacement - offset) * inverse};
        moved[i] = true;
        first = std::min(first, i);
        last = std::max(last, i);
        range.maxDisplacement = std::max(range.maxDisplacement, length);
    }
    if (first > last)
        return range;
    // Normals of the moved vertices, from the triangles around them.
    std::vector<glm::vec3> normals(mesh.vertices.size(), glm::vec3{0.0F});
    for (std::size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
        const std::uint32_t a = mesh.indices[t];
        const std::uint32_t b = mesh.indices[t + 1];
        const std::uint32_t c = mesh.indices[t + 2];
        if (!moved[a] && !moved[b] && !moved[c])
            continue;
        const glm::vec3 pa = mesh.vertices[a].position.native() * scale;
        const glm::vec3 pb = mesh.vertices[b].position.native() * scale;
        const glm::vec3 pc = mesh.vertices[c].position.native() * scale;
        const glm::vec3 n = glm::cross(pb - pa, pc - pa); // area weighted
        for (const std::uint32_t v : {a, b, c})
            normals[v] += n;
    }
    // Normals transform with the inverse scale (back to the mesh's local space).
    for (std::uint32_t i = first; i <= last; ++i) {
        if (!moved[i])
            continue;
        const glm::vec3 n = normals[i] * glm::abs(scale);
        if (glm::dot(n, n) < 1.0e-20F)
            continue;
        const glm::vec3 normal = glm::normalize(n);
        mesh.vertices[i].normal = Vec3{normal};
        // Re-orthogonalize the tangent against the new normal.
        const glm::vec4 tangent = mesh.vertices[i].tangent.native();
        glm::vec3 t{tangent};
        t -= normal * glm::dot(normal, t);
        if (glm::dot(t, t) > 1.0e-12F)
            mesh.vertices[i].tangent = Vec4{glm::vec4{glm::normalize(t), tangent.w}};
    }
    mesh.recalculateLocalBounds();
    range.firstVertex = first;
    range.vertexCount = last - first + 1;
    return range;
}

} // namespace Engine::Destruction
