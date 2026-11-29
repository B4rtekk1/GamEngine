#include "Engine/AI/NavMesh.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>

namespace Engine::AI {

// ---------------------------------------------------------------------------------------------
// NavGeometry
// ---------------------------------------------------------------------------------------------

void NavGeometry::addTriangle(const glm::vec3& a, const glm::vec3& b, const glm::vec3& c, const std::uint8_t area) {
    const auto base = static_cast<std::uint32_t>(vertices.size());
    vertices.push_back(a);
    vertices.push_back(b);
    vertices.push_back(c);
    indices.push_back(base);
    indices.push_back(base + 1);
    indices.push_back(base + 2);
    triangleAreas.resize(triangleCount() - 1, 0);
    triangleAreas.push_back(area);
}

void NavGeometry::addBox(const glm::mat4& world, const glm::vec3& half, const std::uint8_t area) {
    glm::vec3 corners[8];
    for (int i = 0; i < 8; ++i) {
        const glm::vec3 local{(i & 1) ? half.x : -half.x, (i & 2) ? half.y : -half.y, (i & 4) ? half.z : -half.z};
        corners[i] = glm::vec3(world * glm::vec4(local, 1.0F));
    }
    // Faces listed so that every triangle is counter-clockwise seen from outside (cross(b-a, c-a) points out).
    // For a negative-determinant (mirrored) transform the winding flips.
    const bool mirrored = glm::determinant(glm::mat3(world)) < 0.0F;
    static constexpr int Faces[6][4] = {
        {1, 3, 7, 5}, // +x
        {0, 4, 6, 2}, // -x
        {2, 6, 7, 3}, // +y
        {0, 1, 5, 4}, // -y
        {4, 5, 7, 6}, // +z
        {0, 2, 3, 1}, // -z
    };
    for (const auto& face : Faces) {
        const glm::vec3& a = corners[face[0]];
        const glm::vec3& b = corners[face[1]];
        const glm::vec3& c = corners[face[2]];
        const glm::vec3& d = corners[face[3]];
        if (mirrored) {
            addTriangle(a, c, b, area);
            addTriangle(a, d, c, area);
        } else {
            addTriangle(a, b, c, area);
            addTriangle(a, c, d, area);
        }
    }
}

void NavGeometry::addMesh(const glm::mat4& world, const std::span<const glm::vec3> localVertices,
                          const std::span<const std::uint32_t> localIndices, const std::uint8_t area) {
    const auto base = static_cast<std::uint32_t>(vertices.size());
    const std::size_t firstTri = triangleCount();
    for (const glm::vec3& v : localVertices)
        vertices.push_back(glm::vec3(world * glm::vec4(v, 1.0F)));
    const bool mirrored = glm::determinant(glm::mat3(world)) < 0.0F;
    for (std::size_t i = 0; i + 2 < localIndices.size(); i += 3) {
        indices.push_back(base + localIndices[i]);
        indices.push_back(base + localIndices[mirrored ? i + 2 : i + 1]);
        indices.push_back(base + localIndices[mirrored ? i + 1 : i + 2]);
    }
    triangleAreas.resize(firstTri, 0);
    triangleAreas.resize(triangleCount(), area);
}

namespace {

// ---------------------------------------------------------------------------------------------
// Heightfield
// ---------------------------------------------------------------------------------------------

struct Span {
    int smin;
    int smax;
    std::uint8_t area; ///< 0 = not walkable (solid)
};

struct Heightfield {
    int width = 0;  ///< columns along x and z
    int heightCells = 0;
    float cs = 0.0F;
    float ch = 0.0F;
    std::vector<std::vector<Span>> columns;
};

constexpr int NoHeight = 1 << 24;
constexpr int Dx[4] = {-1, 0, 1, 0};
constexpr int Dz[4] = {0, 1, 0, -1};

/** Splits a convex polygon at axis == x; out1 keeps the part with coordinate <= x. */
void dividePoly(const float* in, const int nin, float* out1, int& nout1, float* out2, int& nout2, const float x,
                const int axis) {
    float d[16];
    for (int i = 0; i < nin; ++i)
        d[i] = x - in[i * 3 + axis];
    int m = 0;
    int n = 0;
    for (int i = 0, j = nin - 1; i < nin; j = i, ++i) {
        const bool ina = d[j] >= 0.0F;
        const bool inb = d[i] >= 0.0F;
        if (ina != inb) {
            const float s = d[j] / (d[j] - d[i]);
            for (int k = 0; k < 3; ++k) {
                const float value = in[j * 3 + k] + (in[i * 3 + k] - in[j * 3 + k]) * s;
                out1[m * 3 + k] = value;
                out2[n * 3 + k] = value;
            }
            ++m;
            ++n;
            if (d[i] > 0.0F) {
                for (int k = 0; k < 3; ++k)
                    out1[m * 3 + k] = in[i * 3 + k];
                ++m;
            } else if (d[i] < 0.0F) {
                for (int k = 0; k < 3; ++k)
                    out2[n * 3 + k] = in[i * 3 + k];
                ++n;
            }
        } else {
            if (d[i] >= 0.0F) {
                for (int k = 0; k < 3; ++k)
                    out1[m * 3 + k] = in[i * 3 + k];
                ++m;
                if (d[i] != 0.0F)
                    continue;
            }
            for (int k = 0; k < 3; ++k)
                out2[n * 3 + k] = in[i * 3 + k];
            ++n;
        }
    }
    nout1 = m;
    nout2 = n;
}

void addSpan(std::vector<Span>& column, Span span, const int mergeThreshold) {
    std::size_t i = 0;
    while (i < column.size()) {
        const Span& current = column[i];
        if (current.smin > span.smax)
            break;
        if (current.smax < span.smin) {
            ++i;
            continue;
        }
        span.smin = std::min(span.smin, current.smin);
        span.smax = std::max(span.smax, current.smax);
        if (std::abs(span.smax - current.smax) <= mergeThreshold)
            span.area = std::max(span.area, current.area);
        column.erase(column.begin() + static_cast<std::ptrdiff_t>(i));
    }
    column.insert(column.begin() + static_cast<std::ptrdiff_t>(i), span);
}

void rasterizeTriangle(Heightfield& hf, const glm::vec3& a, const glm::vec3& b, const glm::vec3& c,
                       const std::uint8_t area, const int mergeThreshold) {
    const glm::vec3 tmin = glm::min(a, glm::min(b, c));
    const glm::vec3 tmax = glm::max(a, glm::max(b, c));
    const float extent = static_cast<float>(hf.width) * hf.cs;
    const float topY = static_cast<float>(hf.heightCells) * hf.ch;
    if (tmax.x < 0.0F || tmin.x >= extent || tmax.z < 0.0F || tmin.z >= extent || tmax.y < 0.0F || tmin.y > topY)
        return;
    const float inv = 1.0F / hf.cs;
    float buffer[7 * 3 * 4];
    float* in = buffer;
    float* inRow = buffer + 7 * 3;
    float* p1 = buffer + 14 * 3;
    float* p2 = buffer + 21 * 3;
    const glm::vec3 verts[3] = {a, b, c};
    for (int i = 0; i < 3; ++i) {
        in[i * 3] = verts[i].x;
        in[i * 3 + 1] = verts[i].y;
        in[i * 3 + 2] = verts[i].z;
    }
    int nvIn = 3;
    const int z0 = std::clamp(static_cast<int>(std::floor(tmin.z * inv)), -1, hf.width - 1);
    const int z1 = std::clamp(static_cast<int>(std::floor(tmax.z * inv)), 0, hf.width - 1);
    for (int z = z0; z <= z1; ++z) {
        const float cellZ = static_cast<float>(z) * hf.cs;
        int nvRow = 0;
        dividePoly(in, nvIn, inRow, nvRow, p1, nvIn, cellZ + hf.cs, 2);
        std::swap(in, p1);
        if (nvRow < 3 || z < 0)
            continue;
        float minX = inRow[0];
        float maxX = inRow[0];
        for (int i = 1; i < nvRow; ++i) {
            minX = std::min(minX, inRow[i * 3]);
            maxX = std::max(maxX, inRow[i * 3]);
        }
        int x0 = static_cast<int>(std::floor(minX * inv));
        int x1 = static_cast<int>(std::floor(maxX * inv));
        if (x1 < 0 || x0 >= hf.width)
            continue;
        x0 = std::max(x0, -1);
        x1 = std::min(x1, hf.width - 1);
        int nv2 = nvRow;
        for (int x = x0; x <= x1; ++x) {
            const float cellX = static_cast<float>(x) * hf.cs;
            int nv = 0;
            dividePoly(inRow, nv2, p1, nv, p2, nv2, cellX + hf.cs, 0);
            std::swap(inRow, p2);
            if (nv < 3 || x < 0)
                continue;
            float smin = p1[1];
            float smax = p1[1];
            for (int i = 1; i < nv; ++i) {
                smin = std::min(smin, p1[i * 3 + 1]);
                smax = std::max(smax, p1[i * 3 + 1]);
            }
            if (smax < 0.0F || smin > topY)
                continue;
            smin = std::max(smin, 0.0F);
            smax = std::min(smax, topY);
            const int ismin = std::clamp(static_cast<int>(std::floor(smin / hf.ch)), 0, hf.heightCells);
            const int ismax = std::clamp(static_cast<int>(std::ceil(smax / hf.ch)), ismin + 1, hf.heightCells + 1);
            addSpan(hf.columns[static_cast<std::size_t>(x + z * hf.width)], Span{ismin, ismax, area}, mergeThreshold);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Compact heightfield
// ---------------------------------------------------------------------------------------------

struct CompactSpan {
    int y;
    int h;
    int x;
    int z;
    std::uint8_t area;
    int con[4];
};

struct Compact {
    int width = 0;
    std::vector<int> colStart; ///< width*width + 1
    std::vector<CompactSpan> spans;
};

void filterLowHanging(Heightfield& hf, const int climb) {
    for (auto& column : hf.columns) {
        bool prevWalkable = false;
        std::uint8_t prevArea = 0;
        int prevMax = 0;
        for (Span& span : column) {
            const bool walkable = span.area != 0;
            if (!walkable && prevWalkable && std::abs(span.smax - prevMax) <= climb)
                span.area = prevArea;
            prevWalkable = walkable;
            prevArea = span.area;
            prevMax = span.smax;
        }
    }
}

void filterLedges(Heightfield& hf, const int height, const int climb) {
    const int w = hf.width;
    for (int z = 0; z < w; ++z) {
        for (int x = 0; x < w; ++x) {
            auto& column = hf.columns[static_cast<std::size_t>(x + z * w)];
            for (std::size_t i = 0; i < column.size(); ++i) {
                Span& span = column[i];
                if (span.area == 0)
                    continue;
                const int bot = span.smax;
                const int top = i + 1 < column.size() ? column[i + 1].smin : NoHeight;
                int minHeight = NoHeight;
                int accMin = bot;
                int accMax = bot;
                for (int dir = 0; dir < 4; ++dir) {
                    const int nx = x + Dx[dir];
                    const int nz = z + Dz[dir];
                    if (nx < 0 || nz < 0 || nx >= w || nz >= w) {
                        minHeight = std::min(minHeight, -climb - bot);
                        continue;
                    }
                    const auto& neighbours = hf.columns[static_cast<std::size_t>(nx + nz * w)];
                    int nbot = -climb;
                    int ntop = neighbours.empty() ? NoHeight : neighbours.front().smin;
                    if (std::min(top, ntop) - std::max(bot, nbot) > height)
                        minHeight = std::min(minHeight, nbot - bot);
                    for (std::size_t k = 0; k < neighbours.size(); ++k) {
                        nbot = neighbours[k].smax;
                        ntop = k + 1 < neighbours.size() ? neighbours[k + 1].smin : NoHeight;
                        if (std::min(top, ntop) - std::max(bot, nbot) > height) {
                            minHeight = std::min(minHeight, nbot - bot);
                            if (std::abs(nbot - bot) <= climb) {
                                accMin = std::min(accMin, nbot);
                                accMax = std::max(accMax, nbot);
                            }
                        }
                    }
                }
                if (minHeight < -climb || (accMax - accMin) > climb)
                    span.area = 0;
            }
        }
    }
}

void filterLowHeight(Heightfield& hf, const int height) {
    for (auto& column : hf.columns) {
        for (std::size_t i = 0; i < column.size(); ++i) {
            if (column[i].area == 0)
                continue;
            const int bot = column[i].smax;
            const int top = i + 1 < column.size() ? column[i + 1].smin : NoHeight;
            if (top - bot < height)
                column[i].area = 0;
        }
    }
}

Compact buildCompact(const Heightfield& hf, const int height, const int climb) {
    Compact compact;
    compact.width = hf.width;
    const int w = hf.width;
    compact.colStart.assign(static_cast<std::size_t>(w * w + 1), 0);
    for (int z = 0; z < w; ++z) {
        for (int x = 0; x < w; ++x) {
            const std::size_t c = static_cast<std::size_t>(x + z * w);
            compact.colStart[c] = static_cast<int>(compact.spans.size());
            const auto& column = hf.columns[c];
            for (std::size_t i = 0; i < column.size(); ++i) {
                if (column[i].area == 0)
                    continue;
                const int bot = column[i].smax;
                const int top = i + 1 < column.size() ? column[i + 1].smin : NoHeight;
                compact.spans.push_back(CompactSpan{bot, top - bot, x, z, column[i].area, {-1, -1, -1, -1}});
            }
        }
    }
    compact.colStart[static_cast<std::size_t>(w * w)] = static_cast<int>(compact.spans.size());
    for (int z = 0; z < w; ++z) {
        for (int x = 0; x < w; ++x) {
            const std::size_t c = static_cast<std::size_t>(x + z * w);
            for (int i = compact.colStart[c]; i < compact.colStart[c + 1]; ++i) {
                CompactSpan& span = compact.spans[static_cast<std::size_t>(i)];
                for (int dir = 0; dir < 4; ++dir) {
                    const int nx = x + Dx[dir];
                    const int nz = z + Dz[dir];
                    if (nx < 0 || nz < 0 || nx >= w || nz >= w)
                        continue;
                    const std::size_t nc = static_cast<std::size_t>(nx + nz * w);
                    for (int k = compact.colStart[nc]; k < compact.colStart[nc + 1]; ++k) {
                        const CompactSpan& other = compact.spans[static_cast<std::size_t>(k)];
                        const long long bot = std::max(span.y, other.y);
                        const long long top = std::min<long long>(static_cast<long long>(span.y) + span.h,
                                                                  static_cast<long long>(other.y) + other.h);
                        if (top - bot >= height && std::abs(other.y - span.y) <= climb) {
                            span.con[dir] = k;
                            break;
                        }
                    }
                }
            }
        }
    }
    return compact;
}

/** Marks spans closer than `radiusCells` to a boundary as unwalkable (chamfer distance transform). */
void erode(Compact& compact, const int radiusCells) {
    if (radiusCells <= 0)
        return;
    const std::size_t count = compact.spans.size();
    std::vector<int> dist(count, 1 << 20);
    for (std::size_t i = 0; i < count; ++i) {
        const CompactSpan& span = compact.spans[i];
        if (span.area == 0) {
            dist[i] = 0;
            continue;
        }
        int connected = 0;
        for (int dir = 0; dir < 4; ++dir) {
            const int n = span.con[dir];
            if (n >= 0 && compact.spans[static_cast<std::size_t>(n)].area != 0)
                ++connected;
        }
        if (connected != 4)
            dist[i] = 0;
    }
    const auto relax = [&](const std::size_t i, const int dir, const int diagDir, const int straight,
                           const int diagonal) {
        const int n = compact.spans[i].con[dir];
        if (n < 0)
            return;
        dist[i] = std::min(dist[i], dist[static_cast<std::size_t>(n)] + straight);
        const int nn = compact.spans[static_cast<std::size_t>(n)].con[diagDir];
        if (nn >= 0)
            dist[i] = std::min(dist[i], dist[static_cast<std::size_t>(nn)] + diagonal);
    };
    const int w = compact.width;
    for (int z = 0; z < w; ++z) {
        for (int x = 0; x < w; ++x) {
            const std::size_t c = static_cast<std::size_t>(x + z * w);
            for (int i = compact.colStart[c]; i < compact.colStart[c + 1]; ++i) {
                relax(static_cast<std::size_t>(i), 0, 3, 2, 3);
                relax(static_cast<std::size_t>(i), 3, 2, 2, 3);
            }
        }
    }
    for (int z = w - 1; z >= 0; --z) {
        for (int x = w - 1; x >= 0; --x) {
            const std::size_t c = static_cast<std::size_t>(x + z * w);
            for (int i = compact.colStart[c + 1] - 1; i >= compact.colStart[c]; --i) {
                relax(static_cast<std::size_t>(i), 2, 1, 2, 3);
                relax(static_cast<std::size_t>(i), 1, 0, 2, 3);
            }
        }
    }
    const int threshold = radiusCells * 2;
    for (std::size_t i = 0; i < count; ++i)
        if (dist[i] < threshold)
            compact.spans[i].area = 0;
}

// ---------------------------------------------------------------------------------------------
// Rectangle decomposition
// ---------------------------------------------------------------------------------------------

struct RectFit {
    float h[4];
    bool ok;
};

/** Fits a bilinear surface through the four corner cells and tests every cell against it. */
RectFit fitRect(const std::vector<int>& grid, const int w, const int d, const std::vector<CompactSpan>& spans,
                const float toleranceCells) {
    const auto y = [&](const int i, const int j) {
        return static_cast<float>(spans[static_cast<std::size_t>(grid[static_cast<std::size_t>(j * w + i)])].y);
    };
    const float y00 = y(0, 0);
    const float y10 = y(w - 1, 0);
    const float y01 = y(0, d - 1);
    const float y11 = y(w - 1, d - 1);
    const auto bilerp = [&](const float u, const float v) {
        const float a = y00 + (y10 - y00) * u;
        const float b = y01 + (y11 - y01) * u;
        return a + (b - a) * v;
    };
    RectFit fit{};
    fit.ok = true;
    for (int j = 0; j < d && fit.ok; ++j) {
        const float v = d > 1 ? static_cast<float>(j) / static_cast<float>(d - 1) : 0.0F;
        for (int i = 0; i < w; ++i) {
            const float u = w > 1 ? static_cast<float>(i) / static_cast<float>(w - 1) : 0.0F;
            if (std::abs(y(i, j) - bilerp(u, v)) > toleranceCells) {
                fit.ok = false;
                break;
            }
        }
    }
    const float u0 = w > 1 ? -0.5F / static_cast<float>(w - 1) : 0.0F;
    const float u1 = w > 1 ? 1.0F + 0.5F / static_cast<float>(w - 1) : 0.0F;
    const float v0 = d > 1 ? -0.5F / static_cast<float>(d - 1) : 0.0F;
    const float v1 = d > 1 ? 1.0F + 0.5F / static_cast<float>(d - 1) : 0.0F;
    fit.h[0] = bilerp(u0, v0);
    fit.h[1] = bilerp(u1, v0);
    fit.h[2] = bilerp(u0, v1);
    fit.h[3] = bilerp(u1, v1);
    return fit;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// NavMesh::buildTile
// ---------------------------------------------------------------------------------------------

NavTileData NavMesh::buildTile(const NavMeshSettings& s, const int tx, const int tz, const NavGeometry& geometry,
                               const std::span<const NavAreaBox> areaBoxes) {
    NavTileData tile;
    tile.tx = tx;
    tile.tz = tz;

    const float cs = s.cellSize;
    const float ch = s.cellHeight;
    const int radiusCells = static_cast<int>(std::ceil(s.agentRadius / cs));
    const int border = radiusCells + 3;
    const int width = s.tileCells + 2 * border;
    const float tileSize = s.tileWorldSize();
    const float originX = static_cast<float>(tx) * tileSize - static_cast<float>(border) * cs;
    const float originZ = static_cast<float>(tz) * tileSize - static_cast<float>(border) * cs;
    const float extent = static_cast<float>(width) * cs;

    // Select the triangles that touch the (bordered) tile and find the vertical range.
    std::vector<std::uint32_t> triangles;
    float minY = std::numeric_limits<float>::max();
    float maxY = std::numeric_limits<float>::lowest();
    const std::size_t triCount = geometry.triangleCount();
    for (std::size_t t = 0; t < triCount; ++t) {
        const glm::vec3& a = geometry.vertices[geometry.indices[t * 3]];
        const glm::vec3& b = geometry.vertices[geometry.indices[t * 3 + 1]];
        const glm::vec3& c = geometry.vertices[geometry.indices[t * 3 + 2]];
        const glm::vec3 lo = glm::min(a, glm::min(b, c));
        const glm::vec3 hi = glm::max(a, glm::max(b, c));
        if (hi.x < originX || lo.x > originX + extent || hi.z < originZ || lo.z > originZ + extent)
            continue;
        triangles.push_back(static_cast<std::uint32_t>(t));
        minY = std::min(minY, lo.y);
        maxY = std::max(maxY, hi.y);
    }
    if (triangles.empty())
        return tile;

    const float originY = minY - 0.05F;
    const int heightCells = std::min(static_cast<int>(std::ceil((maxY - originY) / ch)) + 4, 1 << 20);
    const int climb = static_cast<int>(std::floor(s.agentClimb / ch));
    const int agentHeight = static_cast<int>(std::ceil(s.agentHeight / ch));
    const float walkableCos = std::cos(glm::radians(s.agentMaxSlope));

    Heightfield hf;
    hf.width = width;
    hf.heightCells = heightCells;
    hf.cs = cs;
    hf.ch = ch;
    hf.columns.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(width));
    const glm::vec3 origin{originX, originY, originZ};
    for (const std::uint32_t t : triangles) {
        const glm::vec3 a = geometry.vertices[geometry.indices[t * 3]] - origin;
        const glm::vec3 b = geometry.vertices[geometry.indices[t * 3 + 1]] - origin;
        const glm::vec3 c = geometry.vertices[geometry.indices[t * 3 + 2]] - origin;
        glm::vec3 normal = glm::cross(b - a, c - a);
        const float length = glm::length(normal);
        if (length < 1e-9F)
            continue;
        normal /= length;
        const std::uint8_t requested = t < geometry.triangleAreas.size() ? geometry.triangleAreas[t] : 0;
        std::uint8_t area = 0;
        if (requested != Area::Obstacle && normal.y > walkableCos)
            area = requested == 0 ? static_cast<std::uint8_t>(Area::Ground) : requested;
        rasterizeTriangle(hf, a, b, c, area, climb);
    }

    filterLowHanging(hf, climb);
    filterLedges(hf, agentHeight, climb);
    filterLowHeight(hf, agentHeight);

    Compact compact = buildCompact(hf, agentHeight, climb);
    erode(compact, radiusCells);

    // Area volumes (after erosion so that obstacles keep their clearance).
    for (const NavAreaBox& box : areaBoxes) {
        if (box.area == Area::None || box.max.x < originX || box.min.x > originX + extent || box.max.z < originZ ||
            box.min.z > originZ + extent)
            continue;
        for (CompactSpan& span : compact.spans) {
            if (span.area == 0)
                continue;
            const float wx = originX + (static_cast<float>(span.x) + 0.5F) * cs;
            const float wz = originZ + (static_cast<float>(span.z) + 0.5F) * cs;
            const float wy = originY + static_cast<float>(span.y) * ch;
            if (wx >= box.min.x && wx <= box.max.x && wz >= box.min.z && wz <= box.max.z && wy >= box.min.y &&
                wy <= box.max.y)
                span.area = box.area;
        }
    }

    // Greedy rectangle decomposition of the tile interior.
    const int interiorMin = border;
    const int interiorMax = border + s.tileCells; // exclusive
    std::vector<int> rectOf(compact.spans.size(), -1);
    const float toleranceCells = s.maxHeightError / ch;
    std::vector<int> grid;
    struct RectInfo {
        int cx0, cz0, w, d;
    };
    std::vector<RectInfo> rects;
    const auto available = [&](const int spanIndex, const std::uint8_t area) {
        if (spanIndex < 0)
            return false;
        const CompactSpan& span = compact.spans[static_cast<std::size_t>(spanIndex)];
        return rectOf[static_cast<std::size_t>(spanIndex)] < 0 && span.area == area && span.x >= interiorMin &&
               span.x < interiorMax && span.z >= interiorMin && span.z < interiorMax;
    };

    for (int z = interiorMin; z < interiorMax; ++z) {
        for (int x = interiorMin; x < interiorMax; ++x) {
            const std::size_t c = static_cast<std::size_t>(x + z * width);
            for (int seed = compact.colStart[c]; seed < compact.colStart[c + 1]; ++seed) {
                const CompactSpan& first = compact.spans[static_cast<std::size_t>(seed)];
                if (first.area == 0 || rectOf[static_cast<std::size_t>(seed)] >= 0)
                    continue;
                const std::uint8_t area = first.area;
                grid.assign(1, seed);
                int w = 1;
                int d = 1;
                // Grow along +x.
                while (w < s.maxPolyCells) {
                    const int next = compact.spans[static_cast<std::size_t>(grid[static_cast<std::size_t>(w - 1)])].con[2];
                    if (!available(next, area))
                        break;
                    grid.push_back(next);
                    if (!fitRect(grid, w + 1, 1, compact.spans, toleranceCells).ok) {
                        grid.pop_back();
                        break;
                    }
                    ++w;
                }
                // Grow along +z, a whole row at a time.
                while (d < s.maxPolyCells) {
                    const std::size_t oldSize = grid.size();
                    bool rowOk = true;
                    for (int i = 0; i < w; ++i) {
                        const int below = grid[static_cast<std::size_t>((d - 1) * w + i)];
                        const int next = compact.spans[static_cast<std::size_t>(below)].con[1];
                        if (!available(next, area)) {
                            rowOk = false;
                            break;
                        }
                        if (i > 0 && compact.spans[static_cast<std::size_t>(grid.back())].con[2] != next) {
                            rowOk = false;
                            break;
                        }
                        grid.push_back(next);
                    }
                    if (rowOk && !fitRect(grid, w, d + 1, compact.spans, toleranceCells).ok)
                        rowOk = false;
                    if (!rowOk) {
                        grid.resize(oldSize);
                        break;
                    }
                    ++d;
                }
                const RectFit fit = fitRect(grid, w, d, compact.spans, toleranceCells + 1e6F);
                const int id = static_cast<int>(rects.size());
                rects.push_back(RectInfo{x, z, w, d});
                for (const int idx : grid)
                    rectOf[static_cast<std::size_t>(idx)] = id;

                NavPoly poly;
                const int gx0 = tx * s.tileCells + (x - border);
                const int gz0 = tz * s.tileCells + (z - border);
                poly.gx0 = gx0;
                poly.gz0 = gz0;
                poly.gx1 = gx0 + w;
                poly.gz1 = gz0 + d;
                poly.x0 = static_cast<float>(gx0) * cs;
                poly.z0 = static_cast<float>(gz0) * cs;
                poly.x1 = static_cast<float>(gx0 + w) * cs;
                poly.z1 = static_cast<float>(gz0 + d) * cs;
                for (int k = 0; k < 4; ++k)
                    poly.h[k] = originY + fit.h[k] * ch;
                float lowest = std::numeric_limits<float>::max();
                float highest = std::numeric_limits<float>::lowest();
                for (const int idx : grid) {
                    const float yy = originY + static_cast<float>(compact.spans[static_cast<std::size_t>(idx)].y) * ch;
                    lowest = std::min(lowest, yy);
                    highest = std::max(highest, yy);
                }
                for (int k = 0; k < 4; ++k) {
                    lowest = std::min(lowest, poly.h[k]);
                    highest = std::max(highest, poly.h[k]);
                }
                poly.minY = lowest;
                poly.maxY = highest;
                poly.area = area;
                poly.flags = area == Area::Water ? static_cast<std::uint16_t>(PolyFlag::Swim | PolyFlag::Walk)
                             : area == Area::Door ? static_cast<std::uint16_t>(PolyFlag::Walk | PolyFlag::Door)
                                                  : static_cast<std::uint16_t>(PolyFlag::Walk);
                tile.polys.push_back(std::move(poly));
            }
        }
    }

    // Intra-tile adjacency from the cell connections that cross rectangle borders.
    struct Interval {
        int lo;
        int hi;
    };
    std::unordered_map<std::uint64_t, Interval> portals;
    for (std::size_t i = 0; i < compact.spans.size(); ++i) {
        const int r1 = rectOf[i];
        if (r1 < 0)
            continue;
        const CompactSpan& span = compact.spans[i];
        for (int dir = 0; dir < 4; ++dir) {
            const int n = span.con[dir];
            if (n < 0)
                continue;
            const int r2 = rectOf[static_cast<std::size_t>(n)];
            if (r2 < 0 || r2 == r1)
                continue;
            const std::uint64_t key = (static_cast<std::uint64_t>(r1) << 36U) | (static_cast<std::uint64_t>(r2) << 4U) |
                                      static_cast<std::uint64_t>(dir);
            const int along = (dir % 2 == 0) ? span.z : span.x;
            const auto it = portals.find(key);
            if (it == portals.end())
                portals.emplace(key, Interval{along, along});
            else {
                it->second.lo = std::min(it->second.lo, along);
                it->second.hi = std::max(it->second.hi, along);
            }
        }
    }
    for (const auto& [key, interval] : portals) {
        const int r1 = static_cast<int>(key >> 36U);
        const int r2 = static_cast<int>((key >> 4U) & 0xFFFFFFFFU);
        const int dir = static_cast<int>(key & 15U);
        NavPoly& from = tile.polys[static_cast<std::size_t>(r1)];
        const NavPoly& to = tile.polys[static_cast<std::size_t>(r2)];
        const float lo = static_cast<float>(interval.lo - border + (dir % 2 == 0 ? tz : tx) * s.tileCells) * cs;
        const float hi = static_cast<float>(interval.hi + 1 - border + (dir % 2 == 0 ? tz : tx) * s.tileCells) * cs;
        glm::vec3 left;
        glm::vec3 right;
        switch (dir) {
        case 0:
            left = {from.x0, 0, lo};
            right = {from.x0, 0, hi};
            break;
        case 1:
            left = {lo, 0, from.z1};
            right = {hi, 0, from.z1};
            break;
        case 2:
            left = {from.x1, 0, hi};
            right = {from.x1, 0, lo};
            break;
        default:
            left = {hi, 0, from.z0};
            right = {lo, 0, from.z0};
            break;
        }
        left.y = 0.5F * (from.heightAt(left.x, left.z) + to.heightAt(left.x, left.z));
        right.y = 0.5F * (from.heightAt(right.x, right.z) + to.heightAt(right.x, right.z));
        NavLink link;
        link.to = static_cast<PolyRef>(r2);
        link.left = left;
        link.right = right;
        link.side = static_cast<std::uint8_t>(dir);
        const glm::vec3 mid = 0.5F * (left + right);
        link.cost = glm::distance(from.center(), mid) + glm::distance(mid, to.center());
        from.links.push_back(link);
    }

    tile.boundsMin = {static_cast<float>(tx) * tileSize, std::numeric_limits<float>::max(),
                      static_cast<float>(tz) * tileSize};
    tile.boundsMax = {static_cast<float>(tx + 1) * tileSize, std::numeric_limits<float>::lowest(),
                      static_cast<float>(tz + 1) * tileSize};
    for (const NavPoly& poly : tile.polys) {
        tile.boundsMin.y = std::min(tile.boundsMin.y, poly.minY);
        tile.boundsMax.y = std::max(tile.boundsMax.y, poly.maxY);
    }
    if (tile.polys.empty()) {
        tile.boundsMin.y = 0.0F;
        tile.boundsMax.y = 0.0F;
    }
    return tile;
}

} // namespace Engine::AI
