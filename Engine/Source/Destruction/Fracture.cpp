#include "Engine/Destruction/Fracture.h"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <chrono>
#include <set>
#include <unordered_map>

namespace Engine::Destruction {
namespace {

/** Bump when the fracture algorithm changes: old saves then no longer apply. */
constexpr std::uint64_t FractureAlgorithmVersion = 3;

/** splitmix64: identical on every platform and standard library. */
struct Random final {
    std::uint64_t state;
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31U);
    }
    /** [0, 1) */
    float unit() {
        return static_cast<float>(next() >> 40U) * (1.0F / 16777216.0F);
    }
};

struct Hasher final {
    std::uint64_t value = 0xcbf29ce484222325ULL;
    void bytes(const void* data, const std::size_t size) {
        const auto* p = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < size; ++i) {
            value ^= p[i];
            value *= 0x100000001b3ULL;
        }
    }
    template <typename T> void add(const T& item) {
        bytes(&item, sizeof(T));
    }
};

using Face = std::vector<glm::vec3>;

/** Convex polyhedron; faces are counter-clockwise seen from outside. */
struct Polyhedron final {
    std::vector<Face> faces;
    /** Id of the plane each face lies on (-1: the bounding box). */
    std::vector<int> sources;
};

Polyhedron makeBox(const glm::vec3& low, const glm::vec3& high) {
    const auto corner = [&](const int x, const int y, const int z) {
        return glm::vec3{x != 0 ? high.x : low.x, y != 0 ? high.y : low.y, z != 0 ? high.z : low.z};
    };
    Polyhedron box;
    box.faces = {
        {corner(1, 0, 0), corner(1, 1, 0), corner(1, 1, 1), corner(1, 0, 1)}, // +x
        {corner(0, 0, 0), corner(0, 0, 1), corner(0, 1, 1), corner(0, 1, 0)}, // -x
        {corner(0, 1, 0), corner(0, 1, 1), corner(1, 1, 1), corner(1, 1, 0)}, // +y
        {corner(0, 0, 0), corner(1, 0, 0), corner(1, 0, 1), corner(0, 0, 1)}, // -y
        {corner(0, 0, 1), corner(1, 0, 1), corner(1, 1, 1), corner(0, 1, 1)}, // +z
        {corner(0, 0, 0), corner(0, 1, 0), corner(1, 1, 0), corner(1, 0, 0)}, // -z
    };
    box.sources.assign(6, -1);
    return box;
}

/** Keeps the part with dot(n, p) <= d; the new face is tagged `source`. */
void clip(Polyhedron& polyhedron, const glm::vec3& n, const float d, const int source) {
    constexpr float Epsilon = 1.0e-6F;
    bool cuts = false;
    for (const Face& face : polyhedron.faces)
        for (const glm::vec3& p : face)
            cuts |= glm::dot(n, p) - d > Epsilon;
    if (!cuts)
        return;
    Polyhedron result;
    std::vector<glm::vec3> cap;
    for (std::size_t f = 0; f < polyhedron.faces.size(); ++f) {
        const Face& face = polyhedron.faces[f];
        Face kept;
        for (std::size_t i = 0; i < face.size(); ++i) {
            const glm::vec3& a = face[i];
            const glm::vec3& b = face[(i + 1) % face.size()];
            const float da = glm::dot(n, a) - d;
            const float db = glm::dot(n, b) - d;
            if (da <= Epsilon)
                kept.push_back(a);
            if (std::abs(da) <= Epsilon)
                cap.push_back(a);
            if ((da < -Epsilon && db > Epsilon) || (da > Epsilon && db < -Epsilon)) {
                const glm::vec3 p = a + (b - a) * (da / (da - db));
                kept.push_back(p);
                cap.push_back(p);
            }
        }
        if (kept.size() >= 3) {
            result.faces.push_back(std::move(kept));
            result.sources.push_back(polyhedron.sources[f]);
        }
    }
    // Cap: the cut's points, ordered counter-clockwise around n.
    std::vector<glm::vec3> unique;
    for (const glm::vec3& p : cap) {
        if (std::ranges::none_of(unique, [&](const glm::vec3& q) { return glm::distance(p, q) < 1.0e-5F; }))
            unique.push_back(p);
    }
    if (unique.size() >= 3) {
        glm::vec3 centre{};
        for (const glm::vec3& p : unique)
            centre += p;
        centre /= static_cast<float>(unique.size());
        const glm::vec3 helper = std::abs(n.x) < 0.9F ? glm::vec3{1, 0, 0} : glm::vec3{0, 1, 0};
        const glm::vec3 u = glm::normalize(glm::cross(helper, n));
        const glm::vec3 v = glm::cross(n, u);
        std::ranges::sort(unique, {}, [&](const glm::vec3& p) {
            return std::atan2(glm::dot(p - centre, v), glm::dot(p - centre, u));
        });
        result.faces.push_back(std::move(unique));
        result.sources.push_back(source);
    }
    polyhedron = std::move(result);
}

CutterShape toCutter(const Polyhedron& polyhedron) {
    CutterShape shape;
    for (const Face& face : polyhedron.faces) {
        for (std::size_t i = 1; i + 1 < face.size(); ++i)
            shape.positions.insert(shape.positions.end(), {face[0], face[i], face[i + 1]});
    }
    return shape;
}

} // namespace

MassProperties massProperties(const Mesh& mesh) {
    double volume = 0.0;
    glm::dvec3 weighted{};
    glm::dvec3 average{};
    std::size_t count = 0;
    for (std::size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
        const glm::dvec3 a{mesh.vertices[mesh.indices[t]].position.native()};
        const glm::dvec3 b{mesh.vertices[mesh.indices[t + 1]].position.native()};
        const glm::dvec3 c{mesh.vertices[mesh.indices[t + 2]].position.native()};
        const double v = glm::dot(a, glm::cross(b, c)) / 6.0;
        volume += v;
        weighted += v * (a + b + c) * 0.25;
        average += a + b + c;
        count += 3;
    }
    MassProperties result;
    result.volume = static_cast<float>(std::abs(volume));
    if (std::abs(volume) > 1.0e-12)
        result.centre = glm::vec3{weighted / volume};
    else if (count > 0)
        result.centre = glm::vec3{average / static_cast<double>(count)};
    return result;
}

namespace {

constexpr float ImpactGrid = 0.05F;

glm::vec3 roundedImpact(const glm::vec3& impact) {
    return glm::round(impact / ImpactGrid) * ImpactGrid;
}

/** Plane: points with dot(n, x) <= d are on its inner side. */
struct Plane final {
    glm::vec3 n{};
    float d{};
};

/** Does the triangle lie on (n, d) facing along n? Its area goes to `area`. */
bool onPlane(const glm::vec3& a, const glm::vec3& b, const glm::vec3& c, const glm::vec3& n, const float d,
             float* area) {
    const glm::vec3 cross = glm::cross(b - a, c - a);
    const float length = glm::length(cross);
    if (length < 1.0e-12F || glm::dot(cross / length, n) < 0.999F)
        return false;
    constexpr float Tolerance = 2.0e-3F;
    if (std::abs(glm::dot(n, a) - d) > Tolerance || std::abs(glm::dot(n, b) - d) > Tolerance ||
        std::abs(glm::dot(n, c) - d) > Tolerance)
        return false;
    if (area != nullptr)
        *area = 0.5F * length;
    return true;
}

/**
 * Convex cells partitioning the bounds. Every face that is not on the
 * bounding box carries the id of the plane it lies on; cells on both sides
 * of a plane share that id. `sites` is a representative point per cell.
 */
struct CellSet final {
    std::vector<Polyhedron> cells;
    std::vector<Plane> planes;
    std::vector<glm::vec3> sites;
    /** Pattern-specific: plane ids are unique to one pair of cells (Voronoi), which allows clustering. */
    bool pairPlanes{};
    /** Cells merged per fragment away from the impact. */
    std::uint32_t perPiece{1};
};

int addPlane(CellSet& set, const glm::vec3& n, const float d) {
    set.planes.push_back({n, d});
    return static_cast<int>(set.planes.size()) - 1;
}

/** Keeps dot(n, x) <= d (side true) or >= d (side false) of plane `id`. */
void clipBy(Polyhedron& cell, const CellSet& set, const int id, const bool inner) {
    const Plane& plane = set.planes[static_cast<std::size_t>(id)];
    if (inner)
        clip(cell, plane.n, plane.d, id);
    else
        clip(cell, -plane.n, -plane.d, id);
}

glm::vec3 faceNormal(const Face& face) {
    glm::vec3 n{};
    for (std::size_t i = 0; i < face.size(); ++i) // Newell
        n += glm::cross(face[i], face[(i + 1) % face.size()]);
    const float length = glm::length(n);
    return length > 1.0e-12F ? n / length : glm::vec3{0.0F};
}

/** Area of the intersection of two coplanar convex polygons (any winding), on the plane with normal n. */
float overlapArea(const Face& first, const Face& second, const glm::vec3& n) {
    const glm::vec3 helper = std::abs(n.x) < 0.9F ? glm::vec3{1, 0, 0} : glm::vec3{0, 1, 0};
    const glm::vec3 u = glm::normalize(glm::cross(helper, n));
    const glm::vec3 v = glm::cross(n, u);
    const auto project = [&](const Face& face) {
        std::vector<glm::vec2> polygon;
        polygon.reserve(face.size());
        for (const glm::vec3& p : face)
            polygon.emplace_back(glm::dot(p, u), glm::dot(p, v));
        float area = 0.0F;
        for (std::size_t i = 0; i < polygon.size(); ++i) {
            const glm::vec2& a = polygon[i];
            const glm::vec2& b = polygon[(i + 1) % polygon.size()];
            area += a.x * b.y - b.x * a.y;
        }
        if (area < 0.0F)
            std::ranges::reverse(polygon);
        return polygon;
    };
    std::vector<glm::vec2> subject = project(first);
    const std::vector<glm::vec2> clipper = project(second);
    // Sutherland-Hodgman: keep the part of `subject` left of every clipper edge.
    for (std::size_t e = 0; e < clipper.size() && !subject.empty(); ++e) {
        const glm::vec2 a = clipper[e];
        const glm::vec2 b = clipper[(e + 1) % clipper.size()];
        const auto side = [&](const glm::vec2& p) { return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x); };
        std::vector<glm::vec2> kept;
        for (std::size_t i = 0; i < subject.size(); ++i) {
            const glm::vec2& p = subject[i];
            const glm::vec2& q = subject[(i + 1) % subject.size()];
            const float sp = side(p);
            const float sq = side(q);
            if (sp >= 0.0F)
                kept.push_back(p);
            if ((sp >= 0.0F) != (sq >= 0.0F))
                kept.push_back(p + (q - p) * (sp / (sp - sq)));
        }
        subject = std::move(kept);
    }
    float area = 0.0F;
    for (std::size_t i = 0; i < subject.size(); ++i) {
        const glm::vec2& a = subject[i];
        const glm::vec2& b = subject[(i + 1) % subject.size()];
        area += a.x * b.y - b.x * a.y;
    }
    return 0.5F * std::abs(area);
}

struct Cell final {
    std::shared_ptr<Mesh> mesh;
    glm::vec3 centre{};
    MassProperties mass;
};

/** Area (m^2) of the cell's material triangles on plane (n, d), triangles facing along n. */
float materialArea(const Cell& cell, const glm::vec3& n, const float d) {
    const Mesh& mesh = *cell.mesh;
    float total = 0.0F;
    for (std::size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
        float area = 0.0F;
        if (onPlane(mesh.vertices[mesh.indices[t]].position.native() + cell.centre,
                    mesh.vertices[mesh.indices[t + 1]].position.native() + cell.centre,
                    mesh.vertices[mesh.indices[t + 2]].position.native() + cell.centre, n, d, &area))
            total += area;
    }
    return total;
}

struct Bounds final {
    glm::vec3 low{};
    glm::vec3 high{};
};

Bounds scaledBounds(const Mesh& mesh, const glm::vec3& scale) {
    Bounds bounds{glm::vec3{std::numeric_limits<float>::max()}, glm::vec3{std::numeric_limits<float>::lowest()}};
    for (const Vertex& vertex : mesh.vertices) {
        bounds.low = glm::min(bounds.low, vertex.position.native() * scale);
        bounds.high = glm::max(bounds.high, vertex.position.native() * scale);
    }
    return bounds;
}

glm::vec3 polyhedronCentre(const Polyhedron& polyhedron) {
    glm::vec3 sum{};
    std::size_t count = 0;
    for (const Face& face : polyhedron.faces)
        for (const glm::vec3& p : face) {
            sum += p;
            ++count;
        }
    return count > 0 ? sum / static_cast<float>(count) : sum;
}

/**
 * Cuts the material out of every cell, bonds cells across shared faces,
 * groups cells into fragments and builds the pieces. Shared by every pattern.
 */
void assemble(const Mesh& mesh, const FractureSource& source, CellSet& set, const FractureSettings& settings,
              Random& random, FractureResult& result) {
    result.cellCount = static_cast<std::uint32_t>(set.cells.size());
    const bool impact = settings.hasImpact;
    const glm::vec3 impactPoint = result.impact;
    std::vector<Cell> cells(set.cells.size());
    for (std::size_t i = 0; i < set.cells.size(); ++i) {
        if (set.cells[i].faces.size() < 4)
            continue;
        const auto piece = source.extract(toCutter(set.cells[i]), settings.interior);
        if (!piece || !piece->removed)
            continue;
        Cell& cell = cells[i];
        cell.mass = massProperties(*piece->removed);
        if (cell.mass.volume < 1.0e-7F)
            continue;
        cell.mesh = piece->removed;
        cell.centre = piece->removedOrigin;
    }

    // Faces on the same plane from opposite sides touch where their polygons overlap.
    struct FaceRef final {
        std::size_t cell;
        std::size_t face;
        bool positive; // outward normal along the plane's n
    };
    std::unordered_map<int, std::vector<FaceRef>> facesOnPlane;
    for (std::size_t i = 0; i < set.cells.size(); ++i) {
        if (!cells[i].mesh)
            continue;
        const Polyhedron& polyhedron = set.cells[i];
        for (std::size_t f = 0; f < polyhedron.faces.size(); ++f) {
            const int id = polyhedron.sources[f];
            if (id < 0)
                continue;
            const glm::vec3 n = faceNormal(polyhedron.faces[f]);
            facesOnPlane[id].push_back({i, f, glm::dot(n, set.planes[static_cast<std::size_t>(id)].n) > 0.0F});
        }
    }
    struct Contact final {
        std::size_t a, b;
        float area;
        int plane;
    };
    std::vector<Contact> contacts;
    std::vector<int> ids;
    ids.reserve(facesOnPlane.size());
    for (const auto& entry : facesOnPlane)
        ids.push_back(entry.first);
    std::ranges::sort(ids); // deterministic order
    for (const int id : ids) {
        const std::vector<FaceRef>& refs = facesOnPlane[id];
        const Plane& plane = set.planes[static_cast<std::size_t>(id)];
        for (const FaceRef& first : refs) {
            if (!first.positive)
                continue;
            const Face& faceA = set.cells[first.cell].faces[first.face];
            const float polygonA = overlapArea(faceA, faceA, plane.n);
            if (polygonA < 1.0e-8F)
                continue;
            const float fillA =
                std::min(materialArea(cells[first.cell], plane.n, plane.d) / polygonA, 1.0F);
            for (const FaceRef& second : refs) {
                if (second.positive || second.cell == first.cell)
                    continue;
                const Face& faceB = set.cells[second.cell].faces[second.face];
                const float overlap = overlapArea(faceA, faceB, plane.n);
                if (overlap < 1.0e-6F)
                    continue;
                const float polygonB = overlapArea(faceB, faceB, plane.n);
                const float fillB =
                    polygonB > 1.0e-8F
                        ? std::min(materialArea(cells[second.cell], -plane.n, -plane.d) / polygonB, 1.0F)
                        : 0.0F;
                const float area = overlap * std::min(fillA, fillB);
                if (area > 1.0e-5F)
                    contacts.push_back({std::min(first.cell, second.cell), std::max(first.cell, second.cell), area, id});
            }
        }
    }
    std::vector<std::vector<std::pair<std::size_t, float>>> adjacent(cells.size());
    for (const Contact& contact : contacts) {
        adjacent[contact.a].emplace_back(contact.b, contact.area);
        adjacent[contact.b].emplace_back(contact.a, contact.area);
    }

    // Fragments: single shards near the impact, clusters of cells farther out.
    std::vector<std::size_t> visit;
    for (std::size_t i = 0; i < cells.size(); ++i)
        if (cells[i].mesh)
            visit.push_back(i);
    if (impact)
        std::ranges::stable_sort(visit, {},
                                 [&](const std::size_t i) { return glm::distance(cells[i].centre, impactPoint); });
    std::vector<int> fragmentOf(cells.size(), -1);
    std::vector<std::vector<std::size_t>> fragments;
    // Slivers (under ~2.5 cm across) are not pieces of their own: they join a neighbour.
    constexpr float TinyVolume = 1.5e-5F;
    const auto tiny = [&](const std::size_t c) { return cells[c].mass.volume < TinyVolume; };
    const float shardRadius = std::max(settings.impactRadius, 0.05F) * 0.8F;
    const std::uint32_t perPiece = set.pairPlanes ? set.perPiece : 1U;
    for (const std::size_t start : visit) {
        if (fragmentOf[start] >= 0 || tiny(start))
            continue;
        std::uint32_t size = perPiece;
        if (impact && glm::distance(cells[start].centre, impactPoint) < shardRadius)
            size = 1;
        else if (size > 1)
            size -= static_cast<std::uint32_t>(random.next() % 2); // some variety
        const int fragment = static_cast<int>(fragments.size());
        fragments.push_back({start});
        fragmentOf[start] = fragment;
        while (fragments.back().size() < size) {
            // Grow through the largest shared face: compact, jagged clusters.
            std::size_t best = cells.size();
            float bestArea = 0.0F;
            for (const std::size_t member : fragments.back())
                for (const auto& [other, area] : adjacent[member])
                    if (fragmentOf[other] < 0 && area > bestArea &&
                        !(impact && glm::distance(cells[other].centre, impactPoint) < shardRadius)) {
                        bestArea = area;
                        best = other;
                    }
            if (best == cells.size())
                break;
            fragments.back().push_back(best);
            fragmentOf[best] = fragment;
        }
    }
    // Tiny cells join the fragment they share the most face with (repeat: a
    // tiny cell may only touch other tiny ones at first).
    for (bool changed = true; changed;) {
        changed = false;
        for (const std::size_t c : visit) {
            if (fragmentOf[c] >= 0)
                continue;
            float bestArea = -1.0F;
            int best = -1;
            for (const auto& [other, area] : adjacent[c])
                if (fragmentOf[other] >= 0 && area > bestArea) {
                    bestArea = area;
                    best = fragmentOf[other];
                }
            if (best >= 0) {
                fragments[static_cast<std::size_t>(best)].push_back(c);
                fragmentOf[c] = best;
                changed = true;
            }
        }
    }
    for (const std::size_t c : visit) {
        if (fragmentOf[c] < 0) { // isolated: a fragment after all
            fragmentOf[c] = static_cast<int>(fragments.size());
            fragments.push_back({c});
        }
    }
    // Plane between two cells of one fragment (pair planes only).
    std::unordered_map<std::uint64_t, int> innerPlane;
    for (const Contact& contact : contacts)
        if (fragmentOf[contact.a] == fragmentOf[contact.b])
            innerPlane[(std::uint64_t{contact.a} << 32U) | contact.b] = contact.plane;

    // Merge each fragment's cells, dropping the faces between them.
    const bool sections = mesh.renderSections.size() > 1;
    const float variation = std::clamp(settings.pieceVariation, 0.0F, 0.5F);
    for (std::size_t f = 0; f < fragments.size(); ++f) {
        const std::vector<std::size_t>& members = fragments[f];
        double volume = 0.0;
        glm::dvec3 weighted{};
        for (const std::size_t c : members) {
            volume += cells[c].mass.volume;
            weighted += glm::dvec3{cells[c].centre + cells[c].mass.centre} * static_cast<double>(cells[c].mass.volume);
        }
        if (volume <= 0.0)
            continue;
        const glm::vec3 centre{weighted / volume};
        // Fresh faces of every piece get their own shade: fragments do not all look alike.
        const float shade = 1.0F + variation * (random.unit() * 2.0F - 1.0F);
        FracturePiece piece;
        piece.index = static_cast<std::uint32_t>(f);
        piece.cells = static_cast<std::uint32_t>(members.size());
        piece.centre = centre;
        piece.centreOfMass = centre;
        piece.volume = static_cast<float>(volume);
        auto merged = std::make_shared<Mesh>();
        merged->materials = cells[members.front()].mesh->materials;
        merged->images = mesh.images;
        auto hull = std::make_shared<Mesh>();
        constexpr float Shrink = 0.94F;
        for (const std::size_t c : members) {
            std::vector<Plane> inner;
            std::vector<Plane> fresh; // the cell's fracture planes (outward)
            for (std::size_t face = 0; face < set.cells[c].faces.size(); ++face) {
                const int id = set.cells[c].sources[face];
                if (id < 0)
                    continue;
                const Plane& plane = set.planes[static_cast<std::size_t>(id)];
                const bool positive = glm::dot(faceNormal(set.cells[c].faces[face]), plane.n) > 0.0F;
                fresh.push_back(positive ? plane : Plane{-plane.n, -plane.d});
            }
            for (const auto& [other, area] : adjacent[c]) {
                if (fragmentOf[other] != static_cast<int>(f))
                    continue;
                const auto found = innerPlane.find((std::uint64_t{std::min(c, other)} << 32U) | std::max(c, other));
                if (found == innerPlane.end())
                    continue;
                const Plane& plane = set.planes[static_cast<std::size_t>(found->second)];
                // Outward from c: towards `other`.
                const bool positive =
                    glm::dot(plane.n, set.sites[other] - set.sites[c]) > 0.0F;
                inner.push_back(positive ? plane : Plane{-plane.n, -plane.d});
            }
            const Mesh& cellMesh = *cells[c].mesh;
            const glm::vec3 offset = cells[c].centre - centre;
            for (std::size_t t = 0; t + 2 < cellMesh.indices.size(); t += 3) {
                const std::array<std::uint32_t, 3> index{cellMesh.indices[t], cellMesh.indices[t + 1],
                                                         cellMesh.indices[t + 2]};
                const glm::vec3 a = cellMesh.vertices[index[0]].position.native() + cells[c].centre;
                const glm::vec3 b = cellMesh.vertices[index[1]].position.native() + cells[c].centre;
                const glm::vec3 d = cellMesh.vertices[index[2]].position.native() + cells[c].centre;
                if (std::ranges::any_of(inner, [&](const Plane& plane) {
                        return onPlane(a, b, d, plane.n, plane.d, nullptr);
                    }))
                    continue;
                const bool fractureFace =
                    variation > 0.0F && std::ranges::any_of(fresh, [&](const Plane& plane) {
                        return onPlane(a, b, d, plane.n, plane.d, nullptr);
                    });
                for (const std::uint32_t i : index) {
                    Vertex vertex = cellMesh.vertices[i];
                    vertex.position = Vec3{vertex.position.native() + offset};
                    if (fractureFace)
                        vertex.color = Vec3{glm::clamp(vertex.color.native() * shade, glm::vec3{0.0F}, glm::vec3{1.0F})};
                    merged->indices.push_back(static_cast<std::uint32_t>(merged->vertices.size()));
                    merged->vertices.push_back(vertex);
                }
            }
            // Collision: every cell is a convex part, shrunk about its own centre.
            auto part = std::make_shared<Mesh>();
            part->vertices = cellMesh.vertices;
            part->indices = cellMesh.indices;
            const glm::vec3 partCentre = cells[c].mass.centre;
            for (Vertex& vertex : part->vertices)
                vertex.position = Vec3{partCentre + (vertex.position.native() - partCentre) * Shrink + offset};
            part->recalculateLocalBounds();
            hull->vertices.insert(hull->vertices.end(), part->vertices.begin(), part->vertices.end());
            if (members.size() > 1 && !tiny(c))
                hull->convexCollisionParts.push_back(part);
        }
        finalizePieceMesh(*merged, sections);
        for (std::uint32_t i = 0; i < hull->vertices.size(); ++i)
            hull->indices.push_back(i);
        hull->recalculateLocalBounds();
        piece.boundsMin = merged->localBounds.min.native() + centre;
        piece.boundsMax = merged->localBounds.max.native() + centre;
        if (hull->convexCollisionParts.empty()) {
            piece.simpleHull = hull;
        } else {
            // One hull around all parts: the parts' vertices, no parts of its own.
            auto simple = std::make_shared<Mesh>();
            simple->vertices = hull->vertices;
            simple->indices = hull->indices;
            simple->localBounds = hull->localBounds;
            piece.simpleHull = std::move(simple);
        }
        piece.mesh = std::move(merged);
        piece.hull = std::move(hull);
        result.pieces.push_back(std::move(piece));
    }
    // Fragment indices (= stable save indices) are dense: piece position == index.
    std::unordered_map<std::uint64_t, float> bondArea;
    for (const Contact& contact : contacts) {
        const auto a = static_cast<std::uint32_t>(fragmentOf[contact.a]);
        const auto b = static_cast<std::uint32_t>(fragmentOf[contact.b]);
        if (a == b)
            continue;
        bondArea[(std::uint64_t{std::min(a, b)} << 32U) | std::max(a, b)] += contact.area;
    }
    for (const auto& [key, area] : bondArea)
        result.bonds.push_back(
            {static_cast<std::uint32_t>(key >> 32U), static_cast<std::uint32_t>(key & 0xffffffffU), area});
    std::ranges::sort(result.bonds, {}, [](const FractureBond& bond) { return std::pair{bond.a, bond.b}; });
}

glm::vec3 randomUnitVector(Random& random) {
    for (;;) {
        const glm::vec3 v{random.unit() * 2.0F - 1.0F, random.unit() * 2.0F - 1.0F, random.unit() * 2.0F - 1.0F};
        const float length = glm::length(v);
        if (length > 0.05F && length <= 1.0F)
            return v / length;
    }
}

/** Bisector between seeds a and b in the stretched metric |M x|: points closer to a satisfy dot(n, x) <= d. */
Plane bisector(const glm::mat3& metric, const glm::vec3& a, const glm::vec3& b) {
    // |M(x-a)|^2 <= |M(x-b)|^2  <=>  2 x^T G (b-a) <= b^T G b - a^T G a, G = M^T M.
    const glm::mat3 gram = glm::transpose(metric) * metric;
    const glm::vec3 n = gram * (b - a);
    const float d = 0.5F * (glm::dot(b, gram * b) - glm::dot(a, gram * a));
    const float length = glm::length(n);
    return {n / length, d / length};
}

CellSet voronoiCells(const FractureSource& source, const Bounds& bounds, const FractureSettings& settings,
                     const glm::vec3& impactPoint, Random& random) {
    const glm::vec3 low = bounds.low;
    const glm::vec3 high = bounds.high;
    const glm::vec3 extent = high - low;
    const std::uint32_t perPiece = std::clamp<std::uint32_t>(settings.cellsPerPiece, 1U, 8U);
    // Shards near an impact are one cell each, the other pieces perPiece cells.
    const std::uint32_t shards =
        settings.hasImpact
            ? std::min(settings.pieces, static_cast<std::uint32_t>(static_cast<float>(settings.pieces) *
                                                                   std::clamp(settings.impactShare, 0.0F, 0.9F)))
            : 0U;
    const std::uint32_t count = std::clamp<std::uint32_t>(shards + (settings.pieces - shards) * perPiece, 1U, 768U);

    // Stretched metric: a random orientation, squashed along two axes.
    const float stretch = std::clamp(settings.stretch, 0.2F, 1.0F);
    const glm::vec3 axisX = randomUnitVector(random);
    const glm::vec3 helper = std::abs(axisX.y) < 0.9F ? glm::vec3{0, 1, 0} : glm::vec3{1, 0, 0};
    const glm::vec3 axisY = glm::normalize(glm::cross(axisX, helper));
    const glm::vec3 axisZ = glm::cross(axisX, axisY);
    const glm::vec3 squash{1.0F, stretch + (1.0F - stretch) * random.unit() * 0.5F, stretch};
    // Rows of M are the scaled axes: M x = (s_i * dot(axis_i, x)).
    const glm::mat3 metric = glm::transpose(glm::mat3{axisX * squash.x, axisY * squash.y, axisZ * squash.z});
    const auto metricDistance = [&](const glm::vec3& a, const glm::vec3& b) { return glm::length(metric * (a - b)); };
    constexpr float MinSpacing = 0.06F;

    // Seeds: a share crowds the impact (dense near it), the rest spread by
    // best-candidate sampling for even sizes.
    std::vector<glm::vec3> seeds;
    seeds.reserve(count);
    if (settings.hasImpact) {
        const float radius = std::max(settings.impactRadius, 0.05F);
        for (std::uint32_t attempt = 0; seeds.size() < shards && attempt < shards * 12; ++attempt) {
            const float u = random.unit();
            const glm::vec3 candidate = impactPoint + randomUnitVector(random) * (radius * u * u + 0.01F);
            if (glm::any(glm::lessThan(candidate, low)) || glm::any(glm::greaterThan(candidate, high)) ||
                !source.contains(candidate))
                continue;
            // Seeds closer than a few centimetres make slivers.
            if (std::ranges::any_of(seeds,
                                    [&](const glm::vec3& seed) { return metricDistance(seed, candidate) < MinSpacing; }))
                continue;
            seeds.push_back(candidate);
        }
    }
    constexpr int Candidates = 6;
    constexpr int Attempts = 24;
    while (seeds.size() < count) {
        glm::vec3 best{};
        float bestDistance = -1.0F;
        int found = 0;
        for (int attempt = 0; attempt < Attempts && found < Candidates; ++attempt) {
            const glm::vec3 candidate = low + extent * glm::vec3{random.unit(), random.unit(), random.unit()};
            if (attempt < Attempts / 2 && !source.contains(candidate))
                continue;
            ++found;
            float nearest = std::numeric_limits<float>::max();
            for (const glm::vec3& seed : seeds)
                nearest = std::min(nearest, metricDistance(seed, candidate));
            if (nearest > bestDistance) {
                bestDistance = nearest;
                best = candidate;
            }
        }
        if (bestDistance < 0.0F)
            best = low + extent * glm::vec3{random.unit(), random.unit(), random.unit()};
        seeds.push_back(best);
    }

    // Cells: clip the bounds by the bisectors of the nearest seeds first; a
    // bisector farther than the cell's farthest corner cannot cut it.
    CellSet set;
    set.pairPlanes = true;
    set.perPiece = perPiece;
    set.sites = seeds;
    set.cells.resize(seeds.size());
    std::unordered_map<std::uint64_t, int> planeOfPair;
    const glm::vec3 boxLow = low - glm::vec3{0.05F};
    const glm::vec3 boxHigh = high + glm::vec3{0.05F};
    std::vector<std::size_t> order(seeds.size());
    std::vector<float> distance(seeds.size());
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        std::iota(order.begin(), order.end(), std::size_t{0});
        for (std::size_t j = 0; j < seeds.size(); ++j)
            distance[j] = metricDistance(seeds[i], seeds[j]);
        std::ranges::sort(order, {}, [&](const std::size_t j) { return distance[j]; });
        Polyhedron polyhedron = makeBox(boxLow, boxHigh);
        float radius = std::numeric_limits<float>::max();
        for (const std::size_t j : order) {
            if (j == i || distance[j] < 1.0e-6F)
                continue;
            // |G v| <= |M v| for a metric no larger than 1: the plane is at
            // least half the metric distance away.
            if (distance[j] * 0.5F > radius)
                break;
            const std::size_t a = std::min(i, j);
            const std::size_t b = std::max(i, j);
            const std::uint64_t key = (std::uint64_t{a} << 32U) | b;
            int id = 0;
            if (const auto found = planeOfPair.find(key); found != planeOfPair.end()) {
                id = found->second;
            } else {
                const Plane plane = bisector(metric, seeds[a], seeds[b]);
                id = addPlane(set, plane.n, plane.d);
                planeOfPair.emplace(key, id);
            }
            clipBy(polyhedron, set, id, i == a); // points closer to a are inside
            radius = 0.0F;
            for (const Face& face : polyhedron.faces)
                for (const glm::vec3& p : face)
                    radius = std::max(radius, glm::distance(seeds[i], p));
        }
        set.cells[i] = std::move(polyhedron);
    }
    return set;
}

/** Index of the smallest (largest: !smallest) extent axis. */
int extremeAxis(const glm::vec3& extent, const bool smallest) {
    int axis = 0;
    for (int k = 1; k < 3; ++k)
        if (smallest ? extent[k] < extent[axis] : extent[k] > extent[axis])
            axis = k;
    return axis;
}

glm::vec3 unitAxis(const int axis) {
    glm::vec3 v{0.0F};
    v[axis] = 1.0F;
    return v;
}

CellSet radialCells(const Bounds& bounds, const FractureSettings& settings, const glm::vec3& impactPoint,
                    Random& random) {
    const glm::vec3 extent = bounds.high - bounds.low;
    glm::vec3 axis = settings.impactDirection;
    axis = glm::dot(axis, axis) > 1.0e-8F ? glm::normalize(axis) : unitAxis(extremeAxis(extent, true));
    const glm::vec3 centre = settings.hasImpact ? impactPoint : (bounds.low + bounds.high) * 0.5F;
    const glm::vec3 helper = std::abs(axis.x) < 0.9F ? glm::vec3{1, 0, 0} : glm::vec3{0, 1, 0};
    const glm::vec3 e1 = glm::normalize(glm::cross(helper, axis));
    const glm::vec3 e2 = glm::cross(axis, e1);
    float reach = 0.0F;
    for (int corner = 0; corner < 8; ++corner) {
        const glm::vec3 p{(corner & 1) ? bounds.high.x : bounds.low.x, (corner & 2) ? bounds.high.y : bounds.low.y,
                          (corner & 4) ? bounds.high.z : bounds.low.z};
        const glm::vec3 r = p - centre;
        reach = std::max(reach, glm::length(r - axis * glm::dot(r, axis)));
    }
    reach = std::max(reach, 0.05F);
    const std::uint32_t rings = std::clamp<std::uint32_t>(settings.radialRings, 1U, 12U);
    const std::uint32_t sectors = std::clamp<std::uint32_t>(settings.pieces / rings, 5U, 40U);
    constexpr float Tau = 6.28318531F;
    const float offset = random.unit() * Tau;
    std::vector<float> angles(sectors);
    for (std::uint32_t s = 0; s < sectors; ++s)
        angles[s] = offset + (static_cast<float>(s) + (random.unit() - 0.5F) * 0.6F) * Tau / static_cast<float>(sectors);
    const auto direction = [&](const float angle) { return e1 * std::cos(angle) + e2 * std::sin(angle); };

    CellSet set;
    // Crack s: the plane through the axis at angles[s]; n points towards increasing angle.
    std::vector<int> crack(sectors);
    for (std::uint32_t s = 0; s < sectors; ++s) {
        const glm::vec3 n = glm::normalize(glm::cross(axis, direction(angles[s])));
        crack[s] = addPlane(set, n, glm::dot(n, centre));
    }
    const glm::vec3 margin{0.05F};
    // Ring radii grow geometrically: tiny shards at the impact, long blades at the rim.
    const float exponent = 1.7F;
    for (std::uint32_t s = 0; s < sectors; ++s) {
        const float begin = angles[s];
        float end = angles[(s + 1) % sectors];
        if (end <= begin)
            end += Tau;
        // Parallel ring boundaries in this sector (normal: its bisector, tilted a little).
        const float tilt = (random.unit() - 0.5F) * 0.3F;
        const glm::vec3 m = direction((begin + end) * 0.5F + tilt);
        std::vector<int> ring;
        for (std::uint32_t k = 0; k + 1 < rings; ++k) {
            const float t = (static_cast<float>(k + 1) + (random.unit() - 0.5F) * 0.5F) / static_cast<float>(rings);
            const float radius = reach * std::pow(std::clamp(t, 0.02F, 1.0F), exponent) * 1.05F;
            ring.push_back(addPlane(set, m, glm::dot(m, centre) + radius));
        }
        for (std::uint32_t k = 0; k < rings; ++k) {
            Polyhedron cell = makeBox(bounds.low - margin, bounds.high + margin);
            clipBy(cell, set, crack[s], false);
            clipBy(cell, set, crack[(s + 1) % sectors], true);
            if (k > 0)
                clipBy(cell, set, ring[k - 1], false);
            if (k + 1 < rings)
                clipBy(cell, set, ring[k], true);
            if (cell.faces.size() < 4)
                continue;
            // A secondary crack branching off at this ring splits the cell.
            if (k > 0 && random.unit() < settings.branchProbability) {
                const float angle = begin + (end - begin) * (0.3F + 0.4F * random.unit());
                const glm::vec3 n = glm::normalize(glm::cross(axis, direction(angle)));
                const int branch = addPlane(set, n, glm::dot(n, centre));
                Polyhedron other = cell;
                clipBy(cell, set, branch, true);
                clipBy(other, set, branch, false);
                for (Polyhedron* half : {&cell, &other}) {
                    if (half->faces.size() < 4)
                        continue;
                    set.sites.push_back(polyhedronCentre(*half));
                    set.cells.push_back(std::move(*half));
                }
                continue;
            }
            set.sites.push_back(polyhedronCentre(cell));
            set.cells.push_back(std::move(cell));
        }
    }
    return set;
}

/** Irregular slab positions over [low, high], denser around `focus` when `dense`. */
std::vector<float> slabCuts(const float low, const float high, const int count, const bool dense, const float focus,
                            const float focusRadius, Random& random) {
    std::vector<float> cuts;
    const float length = high - low;
    if (count <= 0 || length <= 0.0F)
        return cuts;
    for (int i = 1; i <= count; ++i)
        cuts.push_back(low + length * (static_cast<float>(i) + (random.unit() - 0.5F) * 0.5F) /
                                 static_cast<float>(count + 1));
    if (dense) {
        const int extra = std::max(2, count / 2);
        for (int i = 0; i < extra; ++i)
            cuts.push_back(focus + (random.unit() * 2.0F - 1.0F) * focusRadius);
    }
    std::ranges::sort(cuts);
    std::vector<float> kept;
    const float minGap = std::max(0.012F, length * 0.02F);
    for (const float cut : cuts) {
        if (cut <= low + minGap || cut >= high - minGap)
            continue;
        if (!kept.empty() && cut - kept.back() < minGap)
            continue;
        kept.push_back(cut);
    }
    return kept;
}

CellSet planarCells(const Bounds& bounds, const FractureSettings& settings, const glm::vec3& impactPoint,
                    Random& random) {
    const glm::vec3 extent = bounds.high - bounds.low;
    glm::vec3 grain = settings.grainAxis;
    grain = glm::dot(grain, grain) > 1.0e-8F ? glm::normalize(grain) : unitAxis(extremeAxis(extent, false));
    // u: the longer remaining direction of the bounds, orthogonal to the grain.
    glm::vec3 u{};
    float best = -1.0F;
    for (int k = 0; k < 3; ++k) {
        glm::vec3 candidate = unitAxis(k) - grain * glm::dot(unitAxis(k), grain);
        const float length = glm::length(candidate);
        if (length < 0.3F)
            continue;
        candidate /= length;
        const float size = std::abs(glm::dot(candidate, extent));
        if (size > best) {
            best = size;
            u = candidate;
        }
    }
    const glm::vec3 v = glm::normalize(glm::cross(grain, u));
    // Extent of the bounds along the frame.
    glm::vec3 lo{std::numeric_limits<float>::max()};
    glm::vec3 hi{std::numeric_limits<float>::lowest()};
    for (int corner = 0; corner < 8; ++corner) {
        const glm::vec3 p{(corner & 1) ? bounds.high.x : bounds.low.x, (corner & 2) ? bounds.high.y : bounds.low.y,
                          (corner & 4) ? bounds.high.z : bounds.low.z};
        const glm::vec3 local{glm::dot(p, grain), glm::dot(p, u), glm::dot(p, v)};
        lo = glm::min(lo, local);
        hi = glm::max(hi, local);
    }
    const glm::vec3 size = glm::max(hi - lo, glm::vec3{1.0e-3F});
    const float elongation = std::max(settings.grainElongation, 1.0F);
    const float pieces = static_cast<float>(std::max(settings.pieces, 2U));
    // Cross size c: (Lu / c) (Lv / c) (Lg / (E c)) = pieces.
    const float cross = std::cbrt(size.x * size.y * size.z / (elongation * pieces));
    const int columnsU = std::clamp(static_cast<int>(std::lround(size.y / cross)), 1, 24) - 1;
    const int columnsV = std::clamp(static_cast<int>(std::lround(size.z / cross)), 1, 24) - 1;
    const glm::vec3 focus{glm::dot(impactPoint, grain), glm::dot(impactPoint, u), glm::dot(impactPoint, v)};
    const bool impact = settings.hasImpact;
    const float focusRadius = std::max(settings.impactRadius, 0.05F);
    const std::vector<float> cutsU = slabCuts(lo.y, hi.y, columnsU, impact && columnsU > 0, focus.y, focusRadius, random);
    const std::vector<float> cutsV = slabCuts(lo.z, hi.z, columnsV, impact && columnsV > 0, focus.z, focusRadius, random);

    CellSet set;
    std::vector<int> planeU;
    for (const float cut : cutsU)
        planeU.push_back(addPlane(set, u, cut));
    std::vector<int> planeV;
    for (const float cut : cutsV)
        planeV.push_back(addPlane(set, v, cut));
    const glm::vec3 margin{0.05F};
    const float pieceLength = elongation * cross;
    const float tiltLimit = std::clamp(settings.splinterTilt, 0.0F, 1.2F);
    for (std::size_t i = 0; i <= cutsU.size(); ++i) {
        const float u0 = i == 0 ? lo.y : cutsU[i - 1];
        const float u1 = i == cutsU.size() ? hi.y : cutsU[i];
        for (std::size_t j = 0; j <= cutsV.size(); ++j) {
            const float v0 = j == 0 ? lo.z : cutsV[j - 1];
            const float v1 = j == cutsV.size() ? hi.z : cutsV[j];
            // Cross-grain breaks of this column, slanted: splintered ends.
            const bool near = impact && focus.y + focusRadius > u0 && focus.y - focusRadius < u1 &&
                              focus.z + focusRadius > v0 && focus.z - focusRadius < v1;
            const int breaks = std::max(0, static_cast<int>(std::lround(size.x / pieceLength)) - 1);
            std::vector<float> along = slabCuts(lo.x, hi.x, breaks, near, focus.x, focusRadius, random);
            struct Break final {
                glm::vec3 n;
                float d;
            };
            std::vector<Break> cuts;
            const glm::vec2 corners[4]{{u0, v0}, {u1, v0}, {u0, v1}, {u1, v1}};
            // Where a break plane meets the column's corner line (u, v).
            const auto at = [&](const Break& cut, const glm::vec2& corner) {
                const float ng = glm::dot(cut.n, grain);
                return (cut.d - glm::dot(cut.n, u) * corner.x - glm::dot(cut.n, v) * corner.y) / ng;
            };
            const glm::vec2 middle{(u0 + u1) * 0.5F, (v0 + v1) * 0.5F};
            for (const float t : along) {
                for (int attempt = 0; attempt < 2; ++attempt) {
                    const float tilt = attempt == 0 ? tiltLimit : 0.0F;
                    const glm::vec3 n = glm::normalize(grain + u * (std::tan(tilt) * (random.unit() * 2.0F - 1.0F)) +
                                                       v * (std::tan(tilt) * (random.unit() * 2.0F - 1.0F)));
                    const Break cut{n, glm::dot(n, grain * t + u * middle.x + v * middle.y)};
                    // Breaks must not cross inside the column (cells would overlap).
                    const bool clear =
                        cuts.empty() || std::ranges::all_of(corners, [&](const glm::vec2& corner) {
                            return at(cut, corner) > at(cuts.back(), corner) + 0.01F;
                        });
                    if (clear) {
                        cuts.push_back(cut);
                        break;
                    }
                }
            }
            std::vector<int> breakPlanes;
            for (const Break& cut : cuts)
                breakPlanes.push_back(addPlane(set, cut.n, cut.d));
            for (std::size_t k = 0; k <= breakPlanes.size(); ++k) {
                Polyhedron cell = makeBox(bounds.low - margin, bounds.high + margin);
                if (i > 0)
                    clipBy(cell, set, planeU[i - 1], false);
                if (i < planeU.size())
                    clipBy(cell, set, planeU[i], true);
                if (j > 0)
                    clipBy(cell, set, planeV[j - 1], false);
                if (j < planeV.size())
                    clipBy(cell, set, planeV[j], true);
                if (k > 0)
                    clipBy(cell, set, breakPlanes[k - 1], false);
                if (k < breakPlanes.size())
                    clipBy(cell, set, breakPlanes[k], true);
                if (cell.faces.size() < 4)
                    continue;
                set.sites.push_back(polyhedronCentre(cell));
                set.cells.push_back(std::move(cell));
            }
        }
    }
    return set;
}

void hashVector(Hasher& hasher, const glm::vec3& value) {
    for (int axis = 0; axis < 3; ++axis)
        hasher.add(static_cast<std::int32_t>(std::lround(static_cast<double>(value[axis]) * 1000.0)));
}

} // namespace

void applyMaterial(FractureSettings& settings, const MaterialDestructionModel& model) {
    settings.pattern = model.pattern;
    settings.interior.tint = model.interiorTint;
    settings.interior.grain = model.interiorGrain;
    settings.impactRadius = model.impactRadius;
    settings.impactShare = model.impactShare;
    settings.cellsPerPiece = model.cellsPerPiece;
    settings.stretch = model.stretch;
    settings.radialRings = model.radialRings;
    settings.branchProbability = model.branchProbability;
    settings.splinterTilt = model.splinterTilt;
    settings.grainElongation = model.grainElongation;
    settings.pieceVariation = model.pieceVariation;
}

std::uint64_t fractureHash(const Mesh& mesh, const glm::vec3 scale, const FractureSettings& settings) {
    Hasher hasher;
    hasher.add(FractureAlgorithmVersion);
    hasher.add(static_cast<std::uint8_t>(settings.pattern));
    hasher.add(settings.pieces);
    hasher.add(settings.seed);
    hasher.add(settings.interior.tint);
    hasher.add(settings.interior.grain);
    hasher.add(settings.pieceVariation);
    switch (settings.pattern) {
    case FracturePattern::Voronoi:
        hasher.add(settings.cellsPerPiece);
        hasher.add(settings.stretch);
        break;
    case FracturePattern::Radial:
        hasher.add(settings.radialRings);
        hasher.add(settings.branchProbability);
        hashVector(hasher, settings.impactDirection);
        break;
    case FracturePattern::Planar:
        hasher.add(settings.splinterTilt);
        hasher.add(settings.grainElongation);
        hashVector(hasher, settings.grainAxis);
        break;
    }
    hasher.add(settings.hasImpact);
    if (settings.hasImpact) {
        const glm::vec3 impact = roundedImpact(settings.impact);
        for (int axis = 0; axis < 3; ++axis)
            hasher.add(static_cast<std::int32_t>(std::lround(impact[axis] / ImpactGrid)));
        hasher.add(settings.impactRadius);
        hasher.add(settings.impactShare);
    }
    // Scale to the millimetre: float noise from a transform must not change the hash.
    for (int axis = 0; axis < 3; ++axis)
        hasher.add(static_cast<std::int64_t>(std::llround(static_cast<double>(scale[axis]) * 1000.0)));
    hasher.add(mesh.vertices.size());
    hasher.add(mesh.indices.size());
    for (const Vertex& vertex : mesh.vertices) {
        const glm::vec3 p = vertex.position.native();
        for (int axis = 0; axis < 3; ++axis)
            hasher.add(static_cast<std::int32_t>(std::lround(static_cast<double>(p[axis]) * 10000.0)));
    }
    hasher.bytes(mesh.indices.data(), mesh.indices.size() * sizeof(std::uint32_t));
    return hasher.value;
}

FractureResult fracture(const Mesh& mesh, const glm::vec3 scale, const FractureSettings& settings) {
    const auto started = std::chrono::steady_clock::now();
    FractureResult result;
    result.hash = fractureHash(mesh, scale, settings);
    result.hasImpact = settings.hasImpact;
    result.impact = roundedImpact(settings.impact);
    if (mesh.vertices.empty())
        return result;
    const glm::mat4 world = glm::scale(glm::mat4{1.0F}, scale);
    const FractureSource source{mesh, world, false};
    result.convexSource = source.convex();
    const Bounds bounds = scaledBounds(mesh, scale);
    if (glm::any(glm::lessThan(bounds.high - bounds.low, glm::vec3{1.0e-4F})))
        return result;
    Random random{0x6a09e667f3bcc909ULL ^ (static_cast<std::uint64_t>(settings.seed) * 0x9e3779b97f4a7c15ULL) ^
                  (static_cast<std::uint64_t>(settings.pattern) << 56U)};
    CellSet cells;
    switch (settings.pattern) {
    case FracturePattern::Voronoi:
        cells = voronoiCells(source, bounds, settings, result.impact, random);
        break;
    case FracturePattern::Radial:
        cells = radialCells(bounds, settings, result.impact, random);
        break;
    case FracturePattern::Planar:
        cells = planarCells(bounds, settings, result.impact, random);
        break;
    }
    assemble(mesh, source, cells, settings, random, result);
    result.milliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    return result;
}

FractureResult fractureVoronoi(const Mesh& mesh, const glm::vec3 scale, const FractureSettings& settings) {
    FractureSettings voronoi = settings;
    voronoi.pattern = FracturePattern::Voronoi;
    return fracture(mesh, scale, voronoi);
}

FractureResult fractureRadial(const Mesh& mesh, const glm::vec3 scale, const FractureSettings& settings) {
    FractureSettings radial = settings;
    radial.pattern = FracturePattern::Radial;
    return fracture(mesh, scale, radial);
}

FractureResult fracturePlanar(const Mesh& mesh, const glm::vec3 scale, const FractureSettings& settings) {
    FractureSettings planar = settings;
    planar.pattern = FracturePattern::Planar;
    return fracture(mesh, scale, planar);
}

std::vector<FractureBond> bondsFromBoxes(const std::span<const ChunkBox> boxes, const float tolerance) {
    std::vector<FractureBond> bonds;
    for (std::size_t i = 0; i < boxes.size(); ++i) {
        for (std::size_t j = i + 1; j < boxes.size(); ++j) {
            const glm::vec3 overlap = glm::min(boxes[i].max, boxes[j].max) - glm::max(boxes[i].min, boxes[j].min);
            if (glm::any(glm::lessThan(overlap, glm::vec3{-tolerance})))
                continue;
            // The contact axis is the one with the least overlap.
            int axis = 0;
            for (int k = 1; k < 3; ++k)
                if (overlap[k] < overlap[axis])
                    axis = k;
            const float u = overlap[(axis + 1) % 3];
            const float v = overlap[(axis + 2) % 3];
            if (u <= tolerance || v <= tolerance)
                continue; // only edges or corners touch
            bonds.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j), u * v});
        }
    }
    return bonds;
}

} // namespace Engine::Destruction
