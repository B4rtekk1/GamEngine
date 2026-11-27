#include <cstdio>
#include "Engine/Destruction/MeshCarve.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <random>
#include <span>
#include <utility>

// BSP-tree CSG after Evan Wallace's csg.js, restricted to the triangles of
// the target that lie near the cutter. Working in world space keeps the
// epsilon in metres whatever the object's (non-uniform) scale is.

namespace Engine::Destruction {
namespace {

constexpr float Epsilon = 1.0e-5F;

struct CsgVertex final {
    glm::vec3 position{};
    glm::vec3 normal{};
    glm::vec3 color{1.0F};
    glm::vec2 uv{};
    glm::vec2 uv1{};
    glm::vec4 tangent{1.0F, 0.0F, 0.0F, 1.0F};
    std::uint32_t material{};
};

CsgVertex interpolate(const CsgVertex& a, const CsgVertex& b, const float t) {
    CsgVertex result;
    result.position = glm::mix(a.position, b.position, t);
    result.normal = glm::mix(a.normal, b.normal, t);
    result.color = glm::mix(a.color, b.color, t);
    result.uv = glm::mix(a.uv, b.uv, t);
    result.uv1 = glm::mix(a.uv1, b.uv1, t);
    result.tangent = glm::mix(a.tangent, b.tangent, t);
    result.material = a.material;
    return result;
}

struct CsgPlane final {
    glm::vec3 normal{};
    float w{};

    [[nodiscard]] static std::optional<CsgPlane> fromPoints(const glm::vec3& a, const glm::vec3& b,
                                                            const glm::vec3& c) {
        const glm::vec3 n = glm::cross(b - a, c - a);
        const float length = glm::length(n);
        if (!(length > 1.0e-12F))
            return std::nullopt;
        const glm::vec3 unit = n / length;
        return CsgPlane{unit, glm::dot(unit, a)};
    }
    void flip() {
        normal = -normal;
        w = -w;
    }
};

struct CsgPolygon final {
    std::vector<CsgVertex> vertices;
    CsgPlane plane;
    /** True for faces that came from the cutter: the newly exposed inside. */
    bool interior{};
    float shade{1.0F};

    void flip() {
        std::ranges::reverse(vertices);
        for (CsgVertex& vertex : vertices)
            vertex.normal = -vertex.normal;
        plane.flip();
    }
};

using Polygons = std::vector<CsgPolygon>;

enum : std::uint8_t { Coplanar = 0, Front = 1, Back = 2, Spanning = 3 };

void splitPolygon(const CsgPlane& plane, const CsgPolygon& polygon, Polygons& coplanarFront, Polygons& coplanarBack,
                  Polygons& front, Polygons& back) {
    std::uint8_t polygonType = 0;
    std::array<std::uint8_t, 64> inlineTypes{};
    std::vector<std::uint8_t> heapTypes;
    std::uint8_t* types = inlineTypes.data();
    if (polygon.vertices.size() > inlineTypes.size()) {
        heapTypes.resize(polygon.vertices.size());
        types = heapTypes.data();
    }
    for (std::size_t i = 0; i < polygon.vertices.size(); ++i) {
        const float t = glm::dot(plane.normal, polygon.vertices[i].position) - plane.w;
        const std::uint8_t type = t < -Epsilon ? Back : (t > Epsilon ? Front : Coplanar);
        polygonType |= type;
        types[i] = type;
    }
    switch (polygonType) {
    case Coplanar:
        (glm::dot(plane.normal, polygon.plane.normal) > 0.0F ? coplanarFront : coplanarBack).push_back(polygon);
        break;
    case Front:
        front.push_back(polygon);
        break;
    case Back:
        back.push_back(polygon);
        break;
    default: {
        std::vector<CsgVertex> f;
        std::vector<CsgVertex> b;
        const std::size_t count = polygon.vertices.size();
        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t j = (i + 1) % count;
            const std::uint8_t ti = types[i];
            const std::uint8_t tj = types[j];
            const CsgVertex& vi = polygon.vertices[i];
            const CsgVertex& vj = polygon.vertices[j];
            if (ti != Back)
                f.push_back(vi);
            if (ti != Front)
                b.push_back(vi);
            if ((ti | tj) == Spanning) {
                const float denominator = glm::dot(plane.normal, vj.position - vi.position);
                const float t = denominator != 0.0F
                                    ? (plane.w - glm::dot(plane.normal, vi.position)) / denominator
                                    : 0.5F;
                const CsgVertex v = interpolate(vi, vj, std::clamp(t, 0.0F, 1.0F));
                f.push_back(v);
                b.push_back(v);
            }
        }
        if (f.size() >= 3)
            front.push_back({std::move(f), polygon.plane, polygon.interior, polygon.shade});
        if (b.size() >= 3)
            back.push_back({std::move(b), polygon.plane, polygon.interior, polygon.shade});
        break;
    }
    }
}

class BspNode final {
  public:
    explicit BspNode(Polygons polygons = {}) {
        build(std::move(polygons));
    }

    void invert() {
        std::vector<BspNode*> stack{this};
        while (!stack.empty()) {
            BspNode* node = stack.back();
            stack.pop_back();
            for (CsgPolygon& polygon : node->polygons_)
                polygon.flip();
            if (node->plane_)
                node->plane_->flip();
            std::swap(node->front_, node->back_);
            if (node->front_)
                stack.push_back(node->front_.get());
            if (node->back_)
                stack.push_back(node->back_.get());
        }
    }

    /** Removes the parts of `polygons` inside this BSP. */
    [[nodiscard]] Polygons clipPolygons(const Polygons& polygons) const {
        if (!plane_)
            return polygons;
        Polygons front;
        Polygons back;
        for (const CsgPolygon& polygon : polygons)
            splitPolygon(*plane_, polygon, front, back, front, back);
        if (front_)
            front = front_->clipPolygons(front);
        if (back_)
            back = back_->clipPolygons(back);
        else
            back.clear();
        front.insert(front.end(), std::make_move_iterator(back.begin()), std::make_move_iterator(back.end()));
        return front;
    }

    /** Removes the parts of this tree's polygons inside `other`. */
    void clipTo(const BspNode& other) {
        std::vector<BspNode*> stack{this};
        while (!stack.empty()) {
            BspNode* node = stack.back();
            stack.pop_back();
            node->polygons_ = other.clipPolygons(node->polygons_);
            if (node->front_)
                stack.push_back(node->front_.get());
            if (node->back_)
                stack.push_back(node->back_.get());
        }
    }

    [[nodiscard]] Polygons allPolygons() const {
        Polygons result;
        std::vector<const BspNode*> stack{this};
        while (!stack.empty()) {
            const BspNode* node = stack.back();
            stack.pop_back();
            result.insert(result.end(), node->polygons_.begin(), node->polygons_.end());
            if (node->front_)
                stack.push_back(node->front_.get());
            if (node->back_)
                stack.push_back(node->back_.get());
        }
        return result;
    }

    void build(Polygons polygons) {
        std::vector<std::pair<BspNode*, Polygons>> work;
        work.emplace_back(this, std::move(polygons));
        while (!work.empty()) {
            auto [node, list] = std::move(work.back());
            work.pop_back();
            if (list.empty())
                continue;
            if (!node->plane_)
                node->plane_ = list.front().plane;
            Polygons front;
            Polygons back;
            for (const CsgPolygon& polygon : list)
                splitPolygon(*node->plane_, polygon, node->polygons_, node->polygons_, front, back);
            if (!front.empty()) {
                if (!node->front_)
                    node->front_ = std::make_unique<BspNode>();
                work.emplace_back(node->front_.get(), std::move(front));
            }
            if (!back.empty()) {
                if (!node->back_)
                    node->back_ = std::make_unique<BspNode>();
                work.emplace_back(node->back_.get(), std::move(back));
            }
        }
    }

    ~BspNode() {
        // Iterative teardown: a degenerate tree must not overflow the stack.
        std::vector<std::unique_ptr<BspNode>> stack;
        if (front_)
            stack.push_back(std::move(front_));
        if (back_)
            stack.push_back(std::move(back_));
        while (!stack.empty()) {
            std::unique_ptr<BspNode> node = std::move(stack.back());
            stack.pop_back();
            if (node->front_)
                stack.push_back(std::move(node->front_));
            if (node->back_)
                stack.push_back(std::move(node->back_));
        }
    }

    BspNode(const BspNode&) = delete;
    BspNode& operator=(const BspNode&) = delete;

  private:
    std::optional<CsgPlane> plane_;
    std::unique_ptr<BspNode> front_;
    std::unique_ptr<BspNode> back_;
    Polygons polygons_;
};

Polygons subtract(Polygons a, Polygons b) {
    BspNode nodeA{std::move(a)};
    BspNode nodeB{std::move(b)};
    nodeA.invert();
    nodeA.clipTo(nodeB);
    nodeB.clipTo(nodeA);
    nodeB.invert();
    nodeB.clipTo(nodeA);
    nodeB.invert();
    nodeA.build(nodeB.allPolygons());
    nodeA.invert();
    return nodeA.allPolygons();
}

Polygons intersect(Polygons a, Polygons b) {
    BspNode nodeA{std::move(a)};
    BspNode nodeB{std::move(b)};
    nodeA.invert();
    nodeB.clipTo(nodeA);
    nodeB.invert();
    nodeA.clipTo(nodeB);
    nodeB.clipTo(nodeA);
    nodeA.build(nodeB.allPolygons());
    nodeA.invert();
    return nodeA.allPolygons();
}

/** Surface attributes of the hit face, extrapolated onto the new inner faces. */
struct SurfaceReference final {
    glm::vec3 p0{};
    glm::vec3 e1{1.0F, 0.0F, 0.0F};
    glm::vec3 e2{0.0F, 1.0F, 0.0F};
    glm::vec2 uv0{}, duv1{}, duv2{};
    glm::vec2 uv10{}, duv11{}, duv12{};
    glm::vec3 color{1.0F};
    glm::vec4 tangent{1.0F, 0.0F, 0.0F, 1.0F};
    std::uint32_t material{};
    /** Plane (normal, distance) occlusion depth is measured from; w = NaN uses the reference face. */
    glm::vec4 occlusionPlane{0.0F, 0.0F, 0.0F, std::numeric_limits<float>::quiet_NaN()};

    void apply(CsgVertex& vertex, const glm::vec3& faceNormal, const float tint, const InteriorStyle& style) const {
        const float grain = style.grain;
        const glm::vec3 d = vertex.position - p0;
        const float d00 = glm::dot(e1, e1);
        const float d01 = glm::dot(e1, e2);
        const float d11 = glm::dot(e2, e2);
        const float denominator = d00 * d11 - d01 * d01;
        float v = 0.0F;
        float w = 0.0F;
        if (std::abs(denominator) > 1.0e-20F) {
            const float d20 = glm::dot(d, e1);
            const float d21 = glm::dot(d, e2);
            v = (d11 * d20 - d01 * d21) / denominator;
            w = (d00 * d21 - d01 * d20) / denominator;
        }
        vertex.uv = uv0 + duv1 * v + duv2 * w;
        vertex.uv1 = uv10 + duv11 * v + duv12 * w;
        vertex.normal = faceNormal;
        // Position hash: the same point always gets the same grain, so
        // vertices shared across split polygons agree.
        const glm::vec3 q = glm::floor(vertex.position * 4000.0F);
        const float hash = glm::fract(std::sin(glm::dot(q, glm::vec3{12.9898F, 78.233F, 37.719F})) * 43758.5453F);
        // Cavity occlusion baked into the colour: light reaches the bottom of
        // a pit only from a narrow cone (no screen-space AO resolves a 2 cm crater).
        glm::vec3 surfaceNormal = glm::cross(e1, e2);
        float length = glm::length(surfaceNormal);
        float planeDistance = 0.0F;
        if (!std::isnan(occlusionPlane.w)) {
            surfaceNormal = glm::vec3{occlusionPlane};
            length = 1.0F;
            planeDistance = occlusionPlane.w;
        }
        float occlusion = 1.0F;
        if (length > 1.0e-12F) {
            surfaceNormal /= length;
            const float below = std::isnan(occlusionPlane.w) ? glm::dot(p0 - vertex.position, surfaceNormal)
                                                             : planeDistance - glm::dot(surfaceNormal, vertex.position);
            const float t = std::clamp(below / std::max(style.occlusionDepth, 1.0e-4F), 0.0F, 1.0F);
            occlusion = 1.0F - style.occlusionStrength * t * t * (3.0F - 2.0F * t);
        }
        vertex.color = glm::clamp(color * tint * occlusion * (1.0F + grain * (hash * 2.0F - 1.0F)), glm::vec3{0.0F},
                                  glm::vec3{1.0F});
        glm::vec3 t = glm::vec3{tangent} - faceNormal * glm::dot(faceNormal, glm::vec3{tangent});
        if (glm::dot(t, t) < 1.0e-8F) {
            t = std::abs(faceNormal.y) < 0.9F ? glm::cross(glm::vec3{0.0F, 1.0F, 0.0F}, faceNormal)
                                              : glm::cross(glm::vec3{1.0F, 0.0F, 0.0F}, faceNormal);
        }
        vertex.tangent = glm::vec4{glm::normalize(t), tangent.w < 0.0F ? -1.0F : 1.0F};
        vertex.material = material;
    }
};

struct Aabb final {
    glm::vec3 min{std::numeric_limits<float>::max()};
    glm::vec3 max{std::numeric_limits<float>::lowest()};
    void add(const glm::vec3& p) {
        min = glm::min(min, p);
        max = glm::max(max, p);
    }
    [[nodiscard]] bool overlaps(const Aabb& other) const {
        return min.x <= other.max.x && max.x >= other.min.x && min.y <= other.max.y && max.y >= other.min.y &&
               min.z <= other.max.z && max.z >= other.min.z;
    }
};

float pointTriangleDistanceSquared(const glm::vec3& p, const glm::vec3& a, const glm::vec3& b, const glm::vec3& c) {
    // Ericson, Real-Time Collision Detection 5.1.5 (closest point on triangle).
    const glm::vec3 ab = b - a;
    const glm::vec3 ac = c - a;
    const glm::vec3 ap = p - a;
    const float d1 = glm::dot(ab, ap);
    const float d2 = glm::dot(ac, ap);
    glm::vec3 closest;
    if (d1 <= 0.0F && d2 <= 0.0F) {
        closest = a;
    } else {
        const glm::vec3 bp = p - b;
        const float d3 = glm::dot(ab, bp);
        const float d4 = glm::dot(ac, bp);
        const glm::vec3 cp = p - c;
        const float d5 = glm::dot(ab, cp);
        const float d6 = glm::dot(ac, cp);
        const float vc = d1 * d4 - d3 * d2;
        const float vb = d5 * d2 - d1 * d6;
        const float va = d3 * d6 - d5 * d4;
        if (d3 >= 0.0F && d4 <= d3) {
            closest = b;
        } else if (vc <= 0.0F && d1 >= 0.0F && d3 <= 0.0F) {
            closest = a + ab * (d1 / (d1 - d3));
        } else if (d6 >= 0.0F && d5 <= d6) {
            closest = c;
        } else if (vb <= 0.0F && d2 >= 0.0F && d6 <= 0.0F) {
            closest = a + ac * (d2 / (d2 - d6));
        } else if (va <= 0.0F && (d4 - d3) >= 0.0F && (d5 - d6) >= 0.0F) {
            closest = b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
        } else {
            const float denominator = 1.0F / (va + vb + vc);
            closest = a + ab * (vb * denominator) + ac * (vc * denominator);
        }
    }
    const glm::vec3 delta = p - closest;
    return glm::dot(delta, delta);
}

/** Fan-triangulates convex polygons into a mesh; positions go through `toMesh`. */
template <typename PositionMap, typename DirectionMap, typename NormalMap>
void appendPolygons(Mesh& mesh, const Polygons& polygons, const PositionMap& toMesh, const DirectionMap& tangentToMesh,
                    const NormalMap& normalToMesh) {
    for (const CsgPolygon& polygon : polygons) {
        if (polygon.vertices.size() < 3)
            continue;
        const auto base = static_cast<std::uint32_t>(mesh.vertices.size());
        for (const CsgVertex& source : polygon.vertices) {
            Vertex vertex{};
            vertex.position = Vec3{toMesh(source.position)};
            vertex.normal = Vec3{normalToMesh(source.normal)};
            vertex.color = Vec3{source.color};
            vertex.texCoord = Vec2{source.uv};
            vertex.texCoord1 = Vec2{source.uv1};
            const glm::vec3 tangent = tangentToMesh(glm::vec3{source.tangent});
            vertex.tangent = Vec4{tangent.x, tangent.y, tangent.z, source.tangent.w};
            vertex.materialIndex = source.material;
            mesh.vertices.push_back(vertex);
        }
        for (std::uint32_t i = 1; i + 1 < polygon.vertices.size(); ++i) {
            // Clipping leaves slivers; zero-area triangles break collision
            // cooking (NaN face normals) and draw nothing.
            const glm::vec3 a = polygon.vertices[0].position;
            const glm::vec3 b = polygon.vertices[i].position;
            const glm::vec3 c = polygon.vertices[i + 1].position;
            if (glm::length(glm::cross(b - a, c - a)) < 1.0e-9F)
                continue;
            mesh.indices.push_back(base);
            mesh.indices.push_back(base + i);
            mesh.indices.push_back(base + i + 1);
        }
    }
}

/** Groups triangles by material and rebuilds the render sections the renderer draws. */
void finishMesh(Mesh& mesh, const bool needsSections) {
    mesh.meshlets.clear();
    mesh.meshletVertices.clear();
    mesh.meshletTriangles.clear();
    mesh.lodIndices.clear();
    mesh.meshletClusters.clear();
    mesh.meshletClusterRoot = 0;
    mesh.drawRanges.clear();
    mesh.renderSections.clear();
    mesh.convexCollisionParts.clear();
    if (needsSections && !mesh.indices.empty()) {
        std::map<std::uint32_t, std::vector<std::uint32_t>> byMaterial;
        for (std::size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
            const std::uint32_t material = mesh.vertices[mesh.indices[t]].materialIndex;
            auto& list = byMaterial[material];
            list.insert(list.end(), mesh.indices.begin() + static_cast<std::ptrdiff_t>(t),
                        mesh.indices.begin() + static_cast<std::ptrdiff_t>(t + 3));
        }
        mesh.indices.clear();
        for (const auto& [material, indices] : byMaterial) {
            Mesh::RenderSection section{};
            section.firstIndex = static_cast<std::uint32_t>(mesh.indices.size());
            section.indexCount = static_cast<std::uint32_t>(indices.size());
            section.materialIndex = material;
            glm::vec3 low{std::numeric_limits<float>::max()};
            glm::vec3 high{std::numeric_limits<float>::lowest()};
            for (const std::uint32_t index : indices) {
                low = glm::min(low, mesh.vertices[index].position.native());
                high = glm::max(high, mesh.vertices[index].position.native());
            }
            section.localBounds = AABB{Vec3{low}, Vec3{high}};
            mesh.indices.insert(mesh.indices.end(), indices.begin(), indices.end());
            mesh.renderSections.push_back(section);
        }
    }
    mesh.recalculateLocalBounds();
    mesh.markGeometryChanged();
}

} // namespace

CutterShape makeRockCutter(const glm::vec3 centre, const glm::vec3 axisZ, const glm::vec3 radii,
                           const int subdivisions, const float jitter, const std::uint32_t seed) {
    // Icosahedron.
    const float phi = (1.0F + std::sqrt(5.0F)) * 0.5F;
    std::vector<glm::vec3> points{{-1, phi, 0}, {1, phi, 0}, {-1, -phi, 0}, {1, -phi, 0},
                                  {0, -1, phi}, {0, 1, phi}, {0, -1, -phi}, {0, 1, -phi},
                                  {phi, 0, -1}, {phi, 0, 1}, {-phi, 0, -1}, {-phi, 0, 1}};
    for (glm::vec3& point : points)
        point = glm::normalize(point);
    std::vector<std::array<std::uint32_t, 3>> faces{{0, 11, 5}, {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11},
                                                    {1, 5, 9},  {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
                                                    {3, 9, 4},  {3, 4, 2},  {3, 2, 6},   {3, 6, 8},  {3, 8, 9},
                                                    {4, 9, 5},  {2, 4, 11}, {6, 2, 10},  {8, 6, 7},  {9, 8, 1}};
    for (int level = 0; level < std::clamp(subdivisions, 0, 2); ++level) {
        std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> midpoints;
        const auto midpoint = [&](std::uint32_t a, std::uint32_t b) {
            if (a > b)
                std::swap(a, b);
            const auto [it, inserted] = midpoints.try_emplace({a, b}, 0U);
            if (inserted) {
                it->second = static_cast<std::uint32_t>(points.size());
                points.push_back(glm::normalize(points[a] + points[b]));
            }
            return it->second;
        };
        std::vector<std::array<std::uint32_t, 3>> refined;
        refined.reserve(faces.size() * 4);
        for (const auto& face : faces) {
            const std::uint32_t a = midpoint(face[0], face[1]);
            const std::uint32_t b = midpoint(face[1], face[2]);
            const std::uint32_t c = midpoint(face[2], face[0]);
            refined.push_back({face[0], a, c});
            refined.push_back({face[1], b, a});
            refined.push_back({face[2], c, b});
            refined.push_back({a, b, c});
        }
        faces = std::move(refined);
    }

    std::mt19937 random{seed};
    std::uniform_real_distribution<float> unit{-1.0F, 1.0F};
    const float amount = std::clamp(jitter, 0.0F, 0.6F);
    for (glm::vec3& point : points)
        point *= 1.0F + amount * unit(random);

    // Right-handed basis around the requested z axis, rolled at random.
    glm::vec3 z = glm::length(axisZ) > 1.0e-6F ? glm::normalize(axisZ) : glm::vec3{0.0F, 0.0F, 1.0F};
    const glm::vec3 helper = std::abs(z.y) < 0.95F ? glm::vec3{0.0F, 1.0F, 0.0F} : glm::vec3{1.0F, 0.0F, 0.0F};
    glm::vec3 x = glm::normalize(glm::cross(helper, z));
    glm::vec3 y = glm::cross(z, x);
    const float roll = unit(random) * 3.14159265F;
    const glm::vec3 rolledX = x * std::cos(roll) + y * std::sin(roll);
    y = glm::cross(z, rolledX);
    x = rolledX;

    CutterShape shape;
    shape.positions.reserve(faces.size() * 3);
    for (const auto& face : faces) {
        for (const std::uint32_t index : face) {
            const glm::vec3& p = points[index];
            shape.positions.push_back(centre + x * (p.x * radii.x) + y * (p.y * radii.y) + z * (p.z * radii.z));
        }
    }
    return shape;
}

CutterShape makeCraterCutter(const glm::vec3 surfacePoint, const glm::vec3 axis, const float radius,
                             const float spallDepth, const float channelRadius, const float channelDepth,
                             const float rimLift, const int sides, const float jitter, const float rimShade,
                             const float innerShade, const float coreShade, const std::uint32_t seed) {
    std::mt19937 random{seed};
    std::uniform_real_distribution<float> unit{-1.0F, 1.0F};
    const glm::vec3 z = glm::length(axis) > 1.0e-6F ? glm::normalize(axis) : glm::vec3{0.0F, 0.0F, 1.0F};
    const glm::vec3 helper = std::abs(z.y) < 0.95F ? glm::vec3{0.0F, 1.0F, 0.0F} : glm::vec3{1.0F, 0.0F, 0.0F};
    const glm::vec3 x = glm::normalize(glm::cross(helper, z));
    const glm::vec3 y = glm::cross(z, x);
    const int count = std::clamp(sides, 5, 24);
    const float amount = std::clamp(jitter, 0.0F, 0.6F);
    const float phase = unit(random) * 3.14159265F;

    // One ragged outline shared by the spall rings (smoothed noise): an
    // irregular bowl rather than a star. Spall is rarely round: stretch it.
    std::vector<float> outline(static_cast<std::size_t>(count));
    for (float& value : outline)
        value = unit(random);
    std::vector<float> smooth(outline.size());
    for (std::size_t i = 0; i < outline.size(); ++i) {
        const float previous = outline[(i + outline.size() - 1) % outline.size()];
        const float next = outline[(i + 1) % outline.size()];
        smooth[i] = 0.25F * previous + 0.5F * outline[i] + 0.25F * next;
    }
    std::vector<float> angles(outline.size());
    for (std::size_t i = 0; i < angles.size(); ++i)
        angles[i] = phase + 6.2831853F * (static_cast<float>(i) + 0.3F * unit(random)) / static_cast<float>(count);
    const float stretch = 1.0F + 0.3F * unit(random);

    struct Ring final {
        float radius;
        float depth;
        float noise;
        float shade;
    };
    const float core = std::clamp(channelRadius, radius * 0.05F, radius * 0.5F);
    const float bottom = std::max(channelDepth, spallDepth * 1.2F);
    // Rim (lifted above the surface), spall wall, spall floor, channel.
    const std::array<Ring, 4> rings{{{radius, -rimLift, 1.0F, rimShade},
                                     {radius * 0.55F, spallDepth * 0.55F, 0.7F, rimShade},
                                     {core * 1.8F, spallDepth, 0.4F, innerShade},
                                     {core, spallDepth + (bottom - spallDepth) * 0.45F, 0.15F, coreShade}}};
    std::vector<std::vector<glm::vec3>> points(rings.size());
    for (std::size_t r = 0; r < rings.size(); ++r) {
        for (std::size_t i = 0; i < outline.size(); ++i) {
            const float noise = smooth[i] * rings[r].noise + 0.2F * unit(random);
            const float scale = rings[r].radius * (1.0F + amount * noise);
            const float along = rings[r].depth + (r == 0 ? 0.0F : spallDepth * 0.08F * unit(random));
            points[r].push_back(surfacePoint +
                                (x * (std::cos(angles[i]) * stretch) + y * (std::sin(angles[i]) / stretch)) * scale +
                                z * along);
        }
    }
    const glm::vec3 cap = surfacePoint - z * rimLift;
    const glm::vec3 apex = surfacePoint + z * bottom + (x * unit(random) + y * unit(random)) * (core * 0.3F);
    const glm::vec3 centroid = surfacePoint + z * (spallDepth * 0.5F);

    CutterShape shape;
    const auto triangle = [&](const glm::vec3& a, const glm::vec3& b, const glm::vec3& c, const float shade) {
        // Wind outward from the axis (the shape is star-shaped around it).
        const glm::vec3 middle = (a + b + c) / 3.0F;
        const glm::vec3 axisPoint = surfacePoint + z * glm::dot(middle - surfacePoint, z);
        const glm::vec3 outward = glm::length(middle - axisPoint) > 1.0e-6F ? middle - axisPoint : middle - centroid;
        if (glm::dot(glm::cross(b - a, c - a), outward) >= 0.0F)
            shape.positions.insert(shape.positions.end(), {a, b, c});
        else
            shape.positions.insert(shape.positions.end(), {a, c, b});
        shape.shade.push_back(shade);
    };
    for (int i = 0; i < count; ++i) {
        const auto si = static_cast<std::size_t>(i);
        const auto sj = static_cast<std::size_t>((i + 1) % count);
        // The cap faces out of the surface: wind it against the axis.
        {
            const glm::vec3& a = points[0][si];
            const glm::vec3& b = points[0][sj];
            if (glm::dot(glm::cross(a - cap, b - cap), -z) >= 0.0F)
                shape.positions.insert(shape.positions.end(), {cap, a, b});
            else
                shape.positions.insert(shape.positions.end(), {cap, b, a});
            shape.shade.push_back(rimShade);
        }
        for (std::size_t r = 0; r + 1 < rings.size(); ++r) {
            const float shade = rings[r + 1].shade;
            triangle(points[r][si], points[r + 1][si], points[r + 1][sj], shade);
            triangle(points[r][si], points[r + 1][sj], points[r][sj], shade);
        }
        // Channel floor: wind against -axis at the apex.
        {
            const glm::vec3& a = points.back()[si];
            const glm::vec3& b = points.back()[sj];
            if (glm::dot(glm::cross(a - apex, b - apex), z) >= 0.0F)
                shape.positions.insert(shape.positions.end(), {apex, a, b});
            else
                shape.positions.insert(shape.positions.end(), {apex, b, a});
            shape.shade.push_back(coreShade);
        }
    }
    return shape;
}

namespace {

Polygons cutterPolygons(const CutterShape& cutter) {
    Polygons polygons;
    polygons.reserve(cutter.positions.size() / 3);
    for (std::size_t i = 0; i + 2 < cutter.positions.size(); i += 3) {
        const auto plane = CsgPlane::fromPoints(cutter.positions[i], cutter.positions[i + 1], cutter.positions[i + 2]);
        if (!plane)
            continue;
        CsgPolygon polygon;
        polygon.plane = *plane;
        polygon.interior = true;
        polygon.shade = i / 3 < cutter.shade.size() ? cutter.shade[i / 3] : 1.0F;
        for (std::size_t k = 0; k < 3; ++k) {
            CsgVertex vertex;
            vertex.position = cutter.positions[i + k];
            vertex.normal = plane->normal;
            polygon.vertices.push_back(vertex);
        }
        polygons.push_back(std::move(polygon));
    }
    return polygons;
}

Vertex toMeshVertex(const CsgVertex& source, const glm::mat4& toMesh, const glm::mat3& tangentToMesh,
                    const glm::mat3& normalToMesh) {
    Vertex vertex{};
    vertex.position = Vec3{glm::vec3{toMesh * glm::vec4{source.position, 1.0F}}};
    glm::vec3 n = normalToMesh * source.normal;
    vertex.normal = Vec3{glm::dot(n, n) > 1.0e-12F ? glm::normalize(n) : source.normal};
    vertex.color = Vec3{source.color};
    vertex.texCoord = Vec2{source.uv};
    vertex.texCoord1 = Vec2{source.uv1};
    glm::vec3 t = tangentToMesh * glm::vec3{source.tangent};
    t = glm::dot(t, t) > 1.0e-12F ? glm::normalize(t) : glm::vec3{source.tangent};
    vertex.tangent = Vec4{t.x, t.y, t.z, source.tangent.w};
    vertex.materialIndex = source.material;
    return vertex;
}

} // namespace

std::optional<CarveDelta> carveTriangles(const Mesh& source, const glm::mat4& world,
                                         std::span<const CarveStep> steps, const bool extractRemoved) {
    if (source.empty() || steps.empty())
        return std::nullopt;

    Aabb cutterBounds;
    glm::vec3 cutterCentre{};
    std::size_t cutterPoints = 0;
    for (const CarveStep& step : steps) {
        for (const glm::vec3& p : step.cutter.positions) {
            cutterBounds.add(p);
            cutterCentre += p;
            ++cutterPoints;
        }
    }
    if (cutterPoints < 12)
        return std::nullopt;
    cutterCentre /= static_cast<float>(cutterPoints);
    constexpr float Margin = 1.0e-3F;
    cutterBounds.min -= glm::vec3{Margin};
    cutterBounds.max += glm::vec3{Margin};

    const glm::mat3 linear{world};
    const glm::mat3 normalToWorld = glm::transpose(glm::inverse(linear));
    const glm::mat4 toLocal = glm::inverse(world);
    const glm::mat3 linearToLocal{toLocal};
    const glm::mat3 normalToLocal = glm::transpose(linear);
    // The neighbourhood test runs in local space: one transform of the
    // cutter's box instead of one per triangle of the whole mesh.
    Aabb localBounds;
    for (int corner = 0; corner < 8; ++corner) {
        const glm::vec3 p{(corner & 1) ? cutterBounds.max.x : cutterBounds.min.x,
                          (corner & 2) ? cutterBounds.max.y : cutterBounds.min.y,
                          (corner & 4) ? cutterBounds.max.z : cutterBounds.min.z};
        localBounds.add(glm::vec3{toLocal * glm::vec4{p, 1.0F}});
    }

    CarveDelta delta;
    const std::size_t triangleCount = source.indices.size() / 3;
    Polygons targetPolygons;
    SurfaceReference reference;
    float bestDistance = std::numeric_limits<float>::max();
    for (std::size_t t = 0; t < triangleCount; ++t) {
        const std::array<std::uint32_t, 3> index{source.indices[t * 3], source.indices[t * 3 + 1],
                                                 source.indices[t * 3 + 2]};
        if (index[0] >= source.vertices.size() || index[1] >= source.vertices.size() ||
            index[2] >= source.vertices.size())
            continue;
        Aabb local;
        for (int k = 0; k < 3; ++k)
            local.add(source.vertices[index[k]].position.native());
        if (!local.overlaps(localBounds))
            continue;
        std::array<glm::vec3, 3> p{};
        for (int k = 0; k < 3; ++k)
            p[k] = glm::vec3{world * glm::vec4{source.vertices[index[k]].position.native(), 1.0F}};
        const auto plane = CsgPlane::fromPoints(p[0], p[1], p[2]);
        if (!plane)
            continue;
        delta.removedTriangles.push_back(static_cast<std::uint32_t>(t));
        CsgPolygon polygon;
        polygon.plane = *plane;
        polygon.vertices.reserve(3);
        for (int k = 0; k < 3; ++k) {
            const Vertex& v = source.vertices[index[k]];
            CsgVertex vertex;
            vertex.position = p[k];
            const glm::vec3 n = normalToWorld * v.normal.native();
            vertex.normal = glm::dot(n, n) > 1.0e-12F ? glm::normalize(n) : plane->normal;
            vertex.color = v.color.native();
            vertex.uv = v.texCoord.native();
            vertex.uv1 = v.texCoord1.native();
            const glm::vec3 tangent = linear * glm::vec3{v.tangent.native()};
            vertex.tangent = glm::vec4{glm::dot(tangent, tangent) > 1.0e-12F ? glm::normalize(tangent) : tangent,
                                       v.tangent.w()};
            vertex.material = v.materialIndex;
            polygon.vertices.push_back(vertex);
        }
        const float distance = pointTriangleDistanceSquared(cutterCentre, p[0], p[1], p[2]);
        // The surface the shot hit: not a face exposed by an earlier crater.
        if (distance < bestDistance) {
            bestDistance = distance;
            const Vertex& a = source.vertices[index[0]];
            const Vertex& b = source.vertices[index[1]];
            const Vertex& c = source.vertices[index[2]];
            reference.p0 = p[0];
            reference.e1 = p[1] - p[0];
            reference.e2 = p[2] - p[0];
            reference.uv0 = a.texCoord.native();
            reference.duv1 = b.texCoord.native() - a.texCoord.native();
            reference.duv2 = c.texCoord.native() - a.texCoord.native();
            reference.uv10 = a.texCoord1.native();
            reference.duv11 = b.texCoord1.native() - a.texCoord1.native();
            reference.duv12 = c.texCoord1.native() - a.texCoord1.native();
            reference.color = (a.color.native() + b.color.native() + c.color.native()) / 3.0F;
            reference.tangent = polygon.vertices[0].tangent;
            reference.material = a.materialIndex;
        }
        targetPolygons.push_back(std::move(polygon));
    }
    if (targetPolygons.empty())
        return std::nullopt;
    if (steps.front().surfaceNormal) {
        // A caller-supplied surface (the original wall face) keeps the
        // occlusion depth relative to it, not to a crater wall nearby.
        const glm::vec3 n = glm::normalize(*steps.front().surfaceNormal);
        const glm::vec3 seed = std::abs(n.y) < 0.9F ? glm::vec3{0, 1, 0} : glm::vec3{1, 0, 0};
        const glm::vec3 e1 = glm::normalize(glm::cross(seed, n));
        const glm::vec3 e2 = glm::cross(n, e1);
        // Keep UV mapping from the nearest face, but measure depth from the plane.
        reference.occlusionPlane = glm::vec4{n, glm::dot(n, steps.front().surfacePoint)};
        static_cast<void>(e2);
    }

    // Clip the neighbourhood to the cutters' box first. BSP planes extend
    // forever: without this a crater would split a wall's large triangles
    // across their whole length, and every later shot would pay for those
    // slivers. Parts outside the box cannot touch a cutter and are kept.
    Polygons outsideBox;
    {
        const std::array<CsgPlane, 6> planes{{{{1.0F, 0.0F, 0.0F}, cutterBounds.max.x},
                                              {{-1.0F, 0.0F, 0.0F}, -cutterBounds.min.x},
                                              {{0.0F, 1.0F, 0.0F}, cutterBounds.max.y},
                                              {{0.0F, -1.0F, 0.0F}, -cutterBounds.min.y},
                                              {{0.0F, 0.0F, 1.0F}, cutterBounds.max.z},
                                              {{0.0F, 0.0F, -1.0F}, -cutterBounds.min.z}}};
        Polygons inside = std::move(targetPolygons);
        for (const CsgPlane& plane : planes) {
            Polygons stillInside;
            Polygons coplanar;
            for (const CsgPolygon& polygon : inside)
                splitPolygon(plane, polygon, coplanar, coplanar, outsideBox, stillInside);
            stillInside.insert(stillInside.end(), std::make_move_iterator(coplanar.begin()),
                               std::make_move_iterator(coplanar.end()));
            inside = std::move(stillInside);
        }
        targetPolygons = std::move(inside);
    }
    if (targetPolygons.empty() || targetPolygons.size() > MaxLocalCarveTriangles)
        return std::nullopt;

    // The piece the first cutter takes out (chunk breaks).
    Polygons piece;
    if (extractRemoved) {
        piece = intersect(targetPolygons, cutterPolygons(steps.front().cutter));
        for (CsgPolygon& polygon : piece) {
            if (!polygon.interior)
                continue;
            for (CsgVertex& vertex : polygon.vertices)
                reference.apply(vertex, polygon.plane.normal, steps.front().style.tint * polygon.shade,
                                steps.front().style);
            // Faces of the piece are fresh material, not cavities.
            for (CsgVertex& vertex : polygon.vertices)
                vertex.color = glm::max(vertex.color, reference.color * steps.front().style.tint * polygon.shade *
                                                          (1.0F - steps.front().style.grain));
            polygon.interior = false;
        }
    }

    bool touched = false;
    Polygons current = std::move(targetPolygons);
    for (const CarveStep& step : steps) {
        Polygons next = subtract(current, cutterPolygons(step.cutter));
        for (CsgPolygon& polygon : next) {
            if (!polygon.interior)
                continue;
            touched = true;
            for (CsgVertex& vertex : polygon.vertices)
                reference.apply(vertex, polygon.plane.normal, step.style.tint * polygon.shade, step.style);
            // Finished: a later step must not recolour these faces.
            polygon.interior = false;
        }
        current = std::move(next);
    }
    if (!touched)
        return std::nullopt;
    current.insert(current.end(), std::make_move_iterator(outsideBox.begin()),
                   std::make_move_iterator(outsideBox.end()));

    for (const CsgPolygon& polygon : current) {
        for (std::size_t i = 1; i + 1 < polygon.vertices.size(); ++i) {
            // BSP splits leave slivers; ones below ~0.01 mm^2 only cost triangles.
            const glm::vec3 a = polygon.vertices[0].position;
            const glm::vec3 b = polygon.vertices[i].position;
            const glm::vec3 c = polygon.vertices[i + 1].position;
            if (glm::length(glm::cross(b - a, c - a)) < 2.0e-8F)
                continue;
            for (const std::size_t corner : {std::size_t{0}, i, i + 1})
                delta.addedTriangles.push_back(
                    toMeshVertex(polygon.vertices[corner], toLocal, linearToLocal, normalToLocal));
        }
    }

    if (extractRemoved && piece.size() >= 4) {
        std::size_t vertexCount = 0;
        glm::vec3 centre{};
        for (const CsgPolygon& polygon : piece) {
            for (const CsgVertex& vertex : polygon.vertices) {
                centre += vertex.position;
                ++vertexCount;
            }
        }
        if (vertexCount > 0) {
            centre /= static_cast<float>(vertexCount);
            auto removed = std::make_shared<Mesh>();
            removed->materials = source.materials;
            removed->images = source.images;
            appendPolygons(
                *removed, piece, [&](const glm::vec3& p) { return p - centre; },
                [](const glm::vec3& d) { return d; }, [](const glm::vec3& n) { return n; });
            finishMesh(*removed, source.renderSections.size() > 1);
            delta.removed = std::move(removed);
            delta.removedOrigin = centre;
        }
    }
    return delta;
}

std::optional<CarveOutput> carveMesh(const Mesh& source, const glm::mat4& world, const CutterShape& cutter,
                                     const bool extractRemoved, const InteriorStyle& style) {
    const CarveStep step{cutter, style};
    auto delta = carveTriangles(source, world, std::span<const CarveStep>{&step, 1}, extractRemoved);
    if (!delta)
        return std::nullopt;
    CarveOutput output;
    auto remaining = std::make_shared<Mesh>();
    remaining->materials = source.materials;
    remaining->images = source.images;
    remaining->sourcePath.clear();
    std::vector<bool> removed(source.indices.size() / 3, false);
    for (const std::uint32_t t : delta->removedTriangles)
        removed[t] = true;
    std::vector<std::uint32_t> remap(source.vertices.size(), std::numeric_limits<std::uint32_t>::max());
    for (std::size_t t = 0; t < removed.size(); ++t) {
        if (removed[t])
            continue;
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t index = source.indices[t * 3 + k];
            if (remap[index] == std::numeric_limits<std::uint32_t>::max()) {
                remap[index] = static_cast<std::uint32_t>(remaining->vertices.size());
                remaining->vertices.push_back(source.vertices[index]);
            }
            remaining->indices.push_back(remap[index]);
        }
    }
    for (const Vertex& vertex : delta->addedTriangles) {
        remaining->indices.push_back(static_cast<std::uint32_t>(remaining->vertices.size()));
        remaining->vertices.push_back(vertex);
    }
    finishMesh(*remaining, source.renderSections.size() > 1);
    output.remaining = std::move(remaining);
    output.removed = std::move(delta->removed);
    output.removedOrigin = delta->removedOrigin;
    return output;
}

namespace {

/** Möller–Trumbore: does the ray origin + t * direction (t > 0) cross the triangle? */
bool rayCrossesTriangle(const glm::vec3& origin, const glm::vec3& direction, const glm::vec3& a, const glm::vec3& b,
                        const glm::vec3& c) {
    const glm::vec3 e1 = b - a;
    const glm::vec3 e2 = c - a;
    const glm::vec3 p = glm::cross(direction, e2);
    const float determinant = glm::dot(e1, p);
    if (std::abs(determinant) < 1.0e-12F)
        return false;
    const float inverse = 1.0F / determinant;
    const glm::vec3 s = origin - a;
    const float u = glm::dot(s, p) * inverse;
    if (u < 0.0F || u > 1.0F)
        return false;
    const glm::vec3 q = glm::cross(s, e1);
    const float v = glm::dot(direction, q) * inverse;
    if (v < 0.0F || u + v > 1.0F)
        return false;
    return glm::dot(e2, q) * inverse > 0.0F;
}

SurfaceReference referenceOf(const CsgPolygon& polygon) {
    SurfaceReference reference;
    const CsgVertex& a = polygon.vertices[0];
    const CsgVertex& b = polygon.vertices[1];
    const CsgVertex& c = polygon.vertices[2];
    reference.p0 = a.position;
    reference.e1 = b.position - a.position;
    reference.e2 = c.position - a.position;
    reference.uv0 = a.uv;
    reference.duv1 = b.uv - a.uv;
    reference.duv2 = c.uv - a.uv;
    reference.uv10 = a.uv1;
    reference.duv11 = b.uv1 - a.uv1;
    reference.duv12 = c.uv1 - a.uv1;
    reference.color = (a.color + b.color + c.color) / 3.0F;
    reference.tangent = a.tangent;
    reference.material = a.material;
    return reference;
}

/**
 * Clips a closed convex surface by the half-space dot(n, p) <= w and closes
 * the cut with a cap (an inner face). Exact and linear in the polygon count.
 */
void clipConvex(Polygons& polygons, const CsgPlane& plane) {
    constexpr float Tolerance = 1.0e-5F;
    Polygons kept;
    kept.reserve(polygons.size() + 1);
    std::vector<CsgVertex> cut;
    bool removed = false;
    std::vector<float> distance;
    for (const CsgPolygon& polygon : polygons) {
        const std::size_t count = polygon.vertices.size();
        distance.resize(count);
        bool above = false;
        bool below = false;
        for (std::size_t i = 0; i < count; ++i) {
            distance[i] = glm::dot(plane.normal, polygon.vertices[i].position) - plane.w;
            above |= distance[i] > Tolerance;
            below |= distance[i] < -Tolerance;
        }
        if (!above) {
            for (std::size_t i = 0; i < count; ++i)
                if (std::abs(distance[i]) <= Tolerance)
                    cut.push_back(polygon.vertices[i]);
            kept.push_back(polygon);
            continue;
        }
        removed = true;
        if (!below) {
            for (std::size_t i = 0; i < count; ++i)
                if (std::abs(distance[i]) <= Tolerance)
                    cut.push_back(polygon.vertices[i]);
            continue;
        }
        CsgPolygon inside{{}, polygon.plane, polygon.interior, polygon.shade};
        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t j = (i + 1) % count;
            const float di = distance[i];
            const float dj = distance[j];
            if (di <= Tolerance)
                inside.vertices.push_back(polygon.vertices[i]);
            if (std::abs(di) <= Tolerance)
                cut.push_back(polygon.vertices[i]);
            if ((di < -Tolerance && dj > Tolerance) || (di > Tolerance && dj < -Tolerance)) {
                const CsgVertex v = interpolate(polygon.vertices[i], polygon.vertices[j], di / (di - dj));
                inside.vertices.push_back(v);
                cut.push_back(v);
            }
        }
        if (inside.vertices.size() >= 3)
            kept.push_back(std::move(inside));
    }
    if (removed && cut.size() >= 3) {
        // The cut outline is convex: order it counter-clockwise around n.
        std::vector<CsgVertex> unique;
        for (const CsgVertex& v : cut) {
            const bool known = std::ranges::any_of(unique, [&](const CsgVertex& u) {
                const glm::vec3 d = u.position - v.position;
                return glm::dot(d, d) < 1.0e-10F;
            });
            if (!known)
                unique.push_back(v);
        }
        if (unique.size() >= 3) {
            glm::vec3 centre{};
            for (const CsgVertex& v : unique)
                centre += v.position;
            centre /= static_cast<float>(unique.size());
            const glm::vec3 helper = std::abs(plane.normal.x) < 0.9F ? glm::vec3{1, 0, 0} : glm::vec3{0, 1, 0};
            const glm::vec3 u = glm::normalize(glm::cross(helper, plane.normal));
            const glm::vec3 v = glm::cross(plane.normal, u);
            std::ranges::sort(unique, {}, [&](const CsgVertex& vertex) {
                return std::atan2(glm::dot(vertex.position - centre, v), glm::dot(vertex.position - centre, u));
            });
            CsgPolygon cap{std::move(unique), plane, true, 1.0F};
            for (CsgVertex& vertex : cap.vertices)
                vertex.normal = plane.normal;
            kept.push_back(std::move(cap));
        }
    }
    polygons = std::move(kept);
}

} // namespace

struct FractureSource::Impl {
    Polygons polygons;
    std::vector<Aabb> bounds;
    std::vector<PBRMaterial> materials;
    std::vector<Mesh::Image> images;
    bool needsSections{};
    bool convex{};
};

FractureSource::FractureSource(const Mesh& source, const glm::mat4& world, const bool keepImages)
    : impl_(std::make_unique<Impl>()) {
    Impl& impl = *impl_;
    impl.materials = source.materials;
    if (keepImages)
        impl.images = source.images;
    impl.needsSections = source.renderSections.size() > 1;
    const glm::mat3 linear{world};
    const glm::mat3 normalToWorld = glm::transpose(glm::inverse(linear));
    const std::size_t triangleCount = source.indices.size() / 3;
    impl.polygons.reserve(triangleCount);
    impl.bounds.reserve(triangleCount);
    for (std::size_t t = 0; t < triangleCount; ++t) {
        const std::array<std::uint32_t, 3> index{source.indices[t * 3], source.indices[t * 3 + 1],
                                                 source.indices[t * 3 + 2]};
        if (index[0] >= source.vertices.size() || index[1] >= source.vertices.size() ||
            index[2] >= source.vertices.size())
            continue;
        std::array<glm::vec3, 3> p{};
        for (int k = 0; k < 3; ++k)
            p[k] = glm::vec3{world * glm::vec4{source.vertices[index[k]].position.native(), 1.0F}};
        const auto plane = CsgPlane::fromPoints(p[0], p[1], p[2]);
        if (!plane)
            continue;
        CsgPolygon polygon;
        polygon.plane = *plane;
        Aabb box;
        for (int k = 0; k < 3; ++k) {
            const Vertex& v = source.vertices[index[k]];
            CsgVertex vertex;
            vertex.position = p[k];
            const glm::vec3 n = normalToWorld * v.normal.native();
            vertex.normal = glm::dot(n, n) > 1.0e-12F ? glm::normalize(n) : plane->normal;
            vertex.color = v.color.native();
            vertex.uv = v.texCoord.native();
            vertex.uv1 = v.texCoord1.native();
            const glm::vec3 tangent = linear * glm::vec3{v.tangent.native()};
            vertex.tangent = glm::vec4{glm::dot(tangent, tangent) > 1.0e-12F ? glm::normalize(tangent) : tangent,
                                       v.tangent.w()};
            vertex.material = v.materialIndex;
            polygon.vertices.push_back(vertex);
            box.add(p[k]);
        }
        impl.polygons.push_back(std::move(polygon));
        impl.bounds.push_back(box);
    }
    // Convex: every vertex behind every face. Concave meshes fail on the
    // first faces; very large meshes are not worth the test.
    impl.convex = !impl.polygons.empty() && impl.polygons.size() <= 4096;
    for (std::size_t i = 0; impl.convex && i < impl.polygons.size(); ++i) {
        const CsgPlane& plane = impl.polygons[i].plane;
        for (const CsgPolygon& other : impl.polygons) {
            for (const CsgVertex& vertex : other.vertices) {
                if (glm::dot(plane.normal, vertex.position) - plane.w > 1.0e-4F) {
                    impl.convex = false;
                    break;
                }
            }
            if (!impl.convex)
                break;
        }
    }
}

FractureSource::~FractureSource() = default;

bool FractureSource::convex() const noexcept {
    return impl_->convex;
}

bool FractureSource::contains(const glm::vec3& point) const {
    const Impl& impl = *impl_;
    if (impl.convex) {
        return std::ranges::all_of(impl.polygons, [&](const CsgPolygon& polygon) {
            return glm::dot(polygon.plane.normal, point) - polygon.plane.w <= 1.0e-5F;
        });
    }
    const glm::vec3 direction = glm::normalize(glm::vec3{0.5773F, 0.5774F, 0.5775F});
    int crossings = 0;
    for (const CsgPolygon& polygon : impl.polygons)
        crossings += rayCrossesTriangle(point, direction, polygon.vertices[0].position, polygon.vertices[1].position,
                                        polygon.vertices[2].position)
                         ? 1
                         : 0;
    return (crossings & 1) != 0;
}

std::optional<CarveOutput> FractureSource::extract(const CutterShape& cell, const InteriorStyle& style) const {
    const Impl& impl = *impl_;
    if (impl.polygons.empty() || cell.positions.size() < 12)
        return std::nullopt;
    Polygons cellPolygons = cutterPolygons(cell);
    if (cellPolygons.size() < 4)
        return std::nullopt;
    std::vector<CsgPlane> planes;
    Aabb cellBounds;
    glm::vec3 cellCentre{};
    for (const glm::vec3& p : cell.positions) {
        cellBounds.add(p);
        cellCentre += p;
    }
    cellCentre /= static_cast<float>(cell.positions.size());
    for (const CsgPolygon& polygon : cellPolygons) {
        const bool known = std::ranges::any_of(planes, [&](const CsgPlane& plane) {
            return glm::dot(plane.normal, polygon.plane.normal) > 0.9999F && std::abs(plane.w - polygon.plane.w) < 1.0e-5F;
        });
        if (!known)
            planes.push_back(polygon.plane);
    }
    constexpr float Margin = 1.0e-3F;
    cellBounds.min -= glm::vec3{Margin};
    cellBounds.max += glm::vec3{Margin};

    // The surface near the cell, and the face its fresh faces take their look from.
    Polygons target;
    float bestDistance = std::numeric_limits<float>::max();
    const CsgPolygon* nearest = nullptr;
    for (std::size_t i = 0; i < impl.polygons.size(); ++i) {
        if (!impl.bounds[i].overlaps(cellBounds))
            continue;
        const CsgPolygon& polygon = impl.polygons[i];
        target.push_back(polygon);
        const float distance = pointTriangleDistanceSquared(cellCentre, polygon.vertices[0].position,
                                                            polygon.vertices[1].position, polygon.vertices[2].position);
        if (distance < bestDistance) {
            bestDistance = distance;
            nearest = &polygon;
        }
    }
    if (nearest == nullptr) {
        for (const CsgPolygon& polygon : impl.polygons) {
            const float distance = pointTriangleDistanceSquared(
                cellCentre, polygon.vertices[0].position, polygon.vertices[1].position, polygon.vertices[2].position);
            if (distance < bestDistance) {
                bestDistance = distance;
                nearest = &polygon;
            }
        }
    }
    const SurfaceReference reference = referenceOf(*nearest);

    Polygons piece;
    if (target.empty()) {
        // No surface crosses the cell: all material or all air.
        if (!contains(cellCentre))
            return std::nullopt;
        piece = std::move(cellPolygons);
    } else if (impl.convex) {
        // Convex ∩ convex: clip the whole closed surface by the cell's
        // planes, capping every cut. (A subset of the faces would leave the
        // caps open: they are built from the outline of every cut face.)
        piece = impl.polygons;
        for (const CsgPlane& plane : planes) {
            clipConvex(piece, plane);
            if (piece.empty())
                return std::nullopt;
        }
    } else {
        for (const CsgPlane& plane : planes) {
            const CsgPlane outer{plane.normal, plane.w + Margin};
            Polygons inside;
            Polygons outside;
            for (const CsgPolygon& polygon : target)
                splitPolygon(outer, polygon, inside, inside, outside, inside);
            target = std::move(inside);
        }
        if (target.empty()) {
            if (!contains(cellCentre))
                return std::nullopt;
            piece = std::move(cellPolygons);
        } else {
            piece = intersect(std::move(target), std::move(cellPolygons));
        }
    }
    for (CsgPolygon& polygon : piece) {
        if (!polygon.interior)
            continue;
        for (CsgVertex& vertex : polygon.vertices)
            reference.apply(vertex, polygon.plane.normal, style.tint * polygon.shade, style);
    }

    double area = 0.0;
    glm::vec3 centre{};
    std::size_t vertexCount = 0;
    for (const CsgPolygon& polygon : piece) {
        for (std::size_t i = 1; i + 1 < polygon.vertices.size(); ++i)
            area += 0.5 * static_cast<double>(glm::length(
                              glm::cross(polygon.vertices[i].position - polygon.vertices[0].position,
                                         polygon.vertices[i + 1].position - polygon.vertices[0].position)));
        for (const CsgVertex& vertex : polygon.vertices) {
            centre += vertex.position;
            ++vertexCount;
        }
    }
    if (piece.size() < 4 || vertexCount == 0 || area < 1.0e-6)
        return std::nullopt;
    centre /= static_cast<float>(vertexCount);
    auto mesh = std::make_shared<Mesh>();
    mesh->materials = impl.materials;
    mesh->images = impl.images;
    appendPolygons(
        *mesh, piece, [&](const glm::vec3& p) { return p - centre; }, [](const glm::vec3& d) { return d; },
        [](const glm::vec3& n) { return n; });
    finishMesh(*mesh, impl.needsSections);
    CarveOutput output;
    output.removed = std::move(mesh);
    output.removedOrigin = centre;
    return output;
}

std::optional<CarveOutput> extractConvexPiece(const Mesh& source, const glm::mat4& world, const CutterShape& cell,
                                              const InteriorStyle& style) {
    return FractureSource{source, world}.extract(cell, style);
}

void finalizePieceMesh(Mesh& mesh, const bool needsSections) {
    finishMesh(mesh, needsSections);
}

} // namespace Engine::Destruction
