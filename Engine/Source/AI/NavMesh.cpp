#include "Engine/AI/NavMesh.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace Engine::AI {

namespace {

constexpr float Eps = 1e-3F;

std::uint32_t refSlot(const PolyRef ref) noexcept {
    return static_cast<std::uint32_t>((ref >> 24U) & 0xFFFFFFU);
}
std::uint32_t refPoly(const PolyRef ref) noexcept {
    return static_cast<std::uint32_t>(ref & 0xFFFFFFU);
}
std::uint16_t refSalt(const PolyRef ref) noexcept {
    return static_cast<std::uint16_t>(ref >> 48U);
}

bool passes(const NavFilter& filter, const NavPoly& poly) noexcept {
    return (poly.flags & filter.includeFlags) != 0 && (poly.flags & filter.excludeFlags) == 0 &&
           ((filter.areaMask >> poly.area) & 1U) != 0;
}

float minAreaCost(const NavFilter& filter) noexcept {
    float lowest = 1.0F;
    for (int a = 1; a < Area::Count; ++a)
        if (((filter.areaMask >> a) & 1U) != 0)
            lowest = std::min(lowest, filter.areaCost[a]);
    return std::max(lowest, 0.05F);
}

/** Positive when `c` lies counter-clockwise of the ray a->b in the (x,z) plane. */
float cross2(const glm::vec3& a, const glm::vec3& b, const glm::vec3& c) noexcept {
    return (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x);
}

float distSq2(const glm::vec3& a, const glm::vec3& b) noexcept {
    const float dx = a.x - b.x;
    const float dz = a.z - b.z;
    return dx * dx + dz * dz;
}

/** Portal end points seen leaving a polygon through `side` (0 -x, 1 +z, 2 +x, 3 -z) over [lo,hi]. */
void makePortal(const NavPoly& from, const NavPoly& to, const int side, const float lo, const float hi,
                glm::vec3& left, glm::vec3& right) noexcept {
    switch (side) {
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
}

} // namespace

// ---------------------------------------------------------------------------------------------
// NavMesh: tiles
// ---------------------------------------------------------------------------------------------

NavMesh::NavMesh(const NavMeshSettings& settings) : settings_(settings) {}

void NavMesh::tileBounds(const int tx, const int tz, glm::vec2& minXZ, glm::vec2& maxXZ) const noexcept {
    const float size = settings_.tileWorldSize();
    minXZ = {static_cast<float>(tx) * size, static_cast<float>(tz) * size};
    maxXZ = {static_cast<float>(tx + 1) * size, static_cast<float>(tz + 1) * size};
}

std::pair<int, int> NavMesh::tileAt(const float x, const float z) const noexcept {
    const float size = settings_.tileWorldSize();
    return {static_cast<int>(std::floor(x / size)), static_cast<int>(std::floor(z / size))};
}

const NavMesh::Tile* NavMesh::findTile(const int tx, const int tz) const noexcept {
    const auto it = tileSlots_.find(tileKey(tx, tz));
    if (it == tileSlots_.end())
        return nullptr;
    const Tile& tile = tiles_[it->second];
    return tile.active ? &tile : nullptr;
}

std::uint32_t NavMesh::slotOf(const int tx, const int tz) const noexcept {
    const auto it = tileSlots_.find(tileKey(tx, tz));
    return it == tileSlots_.end() ? std::numeric_limits<std::uint32_t>::max() : it->second;
}

bool NavMesh::hasTile(const int tx, const int tz) const noexcept {
    return findTile(tx, tz) != nullptr;
}

std::size_t NavMesh::tileCount() const noexcept {
    std::size_t count = 0;
    for (const Tile& tile : tiles_)
        count += tile.active ? 1 : 0;
    return count;
}

std::size_t NavMesh::polyCount() const noexcept {
    std::size_t count = 0;
    for (const Tile& tile : tiles_)
        if (tile.active)
            count += tile.polys.size();
    return count;
}

void NavMesh::forEachTile(const std::function<void(int, int)>& fn) const {
    for (const Tile& tile : tiles_)
        if (tile.active)
            fn(tile.tx, tile.tz);
}

void NavMesh::tilesOverlapping(const glm::vec3& min, const glm::vec3& max, std::vector<std::pair<int, int>>& out) const {
    const auto [x0, z0] = tileAt(min.x, min.z);
    const auto [x1, z1] = tileAt(max.x, max.z);
    for (int tz = z0; tz <= z1; ++tz)
        for (int tx = x0; tx <= x1; ++tx)
            if (hasTile(tx, tz))
                out.emplace_back(tx, tz);
}

PolyRef NavMesh::makeRef(const std::uint32_t slot, const std::uint32_t polyIndex) const noexcept {
    return (static_cast<PolyRef>(tiles_[slot].salt) << 48U) | (static_cast<PolyRef>(slot) << 24U) | polyIndex;
}

bool NavMesh::isValid(const PolyRef ref) const noexcept {
    if (ref == InvalidPoly)
        return false;
    const std::uint32_t slot = refSlot(ref);
    if (slot >= tiles_.size())
        return false;
    const Tile& tile = tiles_[slot];
    return tile.active && tile.salt == refSalt(ref) && refPoly(ref) < tile.polys.size();
}

const NavPoly* NavMesh::poly(const PolyRef ref) const noexcept {
    return isValid(ref) ? &tiles_[refSlot(ref)].polys[refPoly(ref)] : nullptr;
}

NavPoly* NavMesh::mutablePoly(const PolyRef ref) noexcept {
    return isValid(ref) ? &tiles_[refSlot(ref)].polys[refPoly(ref)] : nullptr;
}

void NavMesh::setPolyFlags(const PolyRef ref, const std::uint16_t flags) {
    if (NavPoly* p = mutablePoly(ref)) {
        p->flags = flags;
        ++revision_;
    }
}

void NavMesh::setPolyArea(const PolyRef ref, const std::uint8_t area) {
    if (NavPoly* p = mutablePoly(ref)) {
        p->area = area;
        ++revision_;
    }
}

void NavMesh::clear() {
    tiles_.clear();
    tileSlots_.clear();
    offMeshHolders_.clear();
    ++revision_;
}

void NavMesh::unlinkFromNeighbours(const std::uint32_t slot) {
    const Tile& self = tiles_[slot];
    static constexpr int Offsets[4][2] = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};
    for (const auto& offset : Offsets) {
        const std::uint32_t other = slotOf(self.tx + offset[0], self.tz + offset[1]);
        if (other == std::numeric_limits<std::uint32_t>::max() || !tiles_[other].active)
            continue;
        for (NavPoly& poly : tiles_[other].polys) {
            std::erase_if(poly.links, [&](const NavLink& link) { return refSlot(link.to) == slot; });
        }
    }
    // Off-mesh links that touch this tile are rebuilt after it has been replaced.
    for (auto it = offMeshHolders_.begin(); it != offMeshHolders_.end();) {
        const auto [first, second] = it->second;
        if ((first != InvalidPoly && refSlot(first) == slot) || (second != InvalidPoly && refSlot(second) == slot)) {
            const std::uint32_t id = it->first;
            for (const PolyRef holder : {first, second}) {
                if (NavPoly* p = mutablePoly(holder))
                    std::erase_if(p->links, [&](const NavLink& link) { return link.offMesh && link.offMeshId == id; });
            }
            it = offMeshHolders_.erase(it);
        } else {
            ++it;
        }
    }
}

void NavMesh::linkTilePair(const std::uint32_t slotA, const std::uint32_t slotB, const int side) {
    Tile& a = tiles_[slotA];
    Tile& b = tiles_[slotB];
    const int opposite = (side + 2) % 4;
    const float climb = settings_.agentClimb + 0.25F;
    for (std::uint32_t i = 0; i < a.polys.size(); ++i) {
        NavPoly& pa = a.polys[i];
        const bool alongZ = side % 2 == 0;
        // Only polygons that touch the shared border can connect.
        const int border = side == 2 ? (a.tx + 1) * settings_.tileCells
                           : side == 0 ? a.tx * settings_.tileCells
                           : side == 1 ? (a.tz + 1) * settings_.tileCells
                                       : a.tz * settings_.tileCells;
        const int edge = side == 2 ? pa.gx1 : side == 0 ? pa.gx0 : side == 1 ? pa.gz1 : pa.gz0;
        if (edge != border)
            continue;
        for (std::uint32_t j = 0; j < b.polys.size(); ++j) {
            NavPoly& pb = b.polys[j];
            const int otherEdge = side == 2 ? pb.gx0 : side == 0 ? pb.gx1 : side == 1 ? pb.gz0 : pb.gz1;
            if (otherEdge != border)
                continue;
            const int lo = alongZ ? std::max(pa.gz0, pb.gz0) : std::max(pa.gx0, pb.gx0);
            const int hi = alongZ ? std::min(pa.gz1, pb.gz1) : std::min(pa.gx1, pb.gx1);
            if (hi <= lo)
                continue;
            const float cs = settings_.cellSize;
            const float flo = static_cast<float>(lo) * cs;
            const float fhi = static_cast<float>(hi) * cs;
            const float mid = 0.5F * (flo + fhi);
            const float mx = alongZ ? (side == 2 ? pa.x1 : pa.x0) : mid;
            const float mz = alongZ ? mid : (side == 1 ? pa.z1 : pa.z0);
            if (std::abs(pa.heightAt(mx, mz) - pb.heightAt(mx, mz)) > climb)
                continue;
            NavLink forward;
            forward.to = makeRef(slotB, j);
            makePortal(pa, pb, side, flo, fhi, forward.left, forward.right);
            forward.side = static_cast<std::uint8_t>(side);
            const glm::vec3 portalMid = 0.5F * (forward.left + forward.right);
            forward.cost = glm::distance(pa.center(), portalMid) + glm::distance(portalMid, pb.center());
            pa.links.push_back(forward);
            NavLink backward;
            backward.to = makeRef(slotA, i);
            makePortal(pb, pa, opposite, flo, fhi, backward.left, backward.right);
            backward.side = static_cast<std::uint8_t>(opposite);
            backward.cost = forward.cost;
            pb.links.push_back(backward);
        }
    }
}

void NavMesh::setTile(NavTileData&& data) {
    std::uint32_t slot = slotOf(data.tx, data.tz);
    if (slot == std::numeric_limits<std::uint32_t>::max()) {
        slot = static_cast<std::uint32_t>(tiles_.size());
        tiles_.emplace_back();
        tileSlots_.emplace(tileKey(data.tx, data.tz), slot);
    } else if (tiles_[slot].active) {
        unlinkFromNeighbours(slot);
    }
    Tile& tile = tiles_[slot];
    tile.tx = data.tx;
    tile.tz = data.tz;
    ++tile.salt;
    if (tile.salt == 0)
        tile.salt = 1;
    tile.polys = std::move(data.polys);
    tile.boundsMin = data.boundsMin;
    tile.boundsMax = data.boundsMax;
    tile.active = true;
    for (std::uint32_t i = 0; i < tile.polys.size(); ++i)
        for (NavLink& link : tile.polys[i].links)
            if (!link.offMesh)
                link.to = makeRef(slot, static_cast<std::uint32_t>(link.to));

    static constexpr int Offsets[4][2] = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};
    for (int side = 0; side < 4; ++side) {
        const std::uint32_t other = slotOf(tile.tx + Offsets[side][0], tile.tz + Offsets[side][1]);
        if (other != std::numeric_limits<std::uint32_t>::max() && tiles_[other].active)
            linkTilePair(slot, other, side);
    }
    reconnectOffMeshNear(tile.boundsMin, tile.boundsMax);
    ++revision_;
}

void NavMesh::removeTile(const int tx, const int tz) {
    const std::uint32_t slot = slotOf(tx, tz);
    if (slot == std::numeric_limits<std::uint32_t>::max() || !tiles_[slot].active)
        return;
    unlinkFromNeighbours(slot);
    Tile& tile = tiles_[slot];
    tile.active = false;
    tile.polys.clear();
    tile.polys.shrink_to_fit();
    ++tile.salt;
    if (tile.salt == 0)
        tile.salt = 1;
    ++revision_;
}

// ---------------------------------------------------------------------------------------------
// Off-mesh links
// ---------------------------------------------------------------------------------------------

std::uint32_t NavMesh::addOffMeshLink(OffMeshLink link) {
    link.id = nextOffMeshId_++;
    offMeshLinks_.push_back(link);
    connectOffMesh(offMeshLinks_.size() - 1);
    ++revision_;
    return link.id;
}

void NavMesh::removeOffMeshLink(const std::uint32_t id) {
    disconnectOffMesh(id);
    std::erase_if(offMeshLinks_, [&](const OffMeshLink& link) { return link.id == id; });
    ++revision_;
}

void NavMesh::disconnectOffMesh(const std::uint32_t id) {
    const auto it = offMeshHolders_.find(id);
    if (it == offMeshHolders_.end())
        return;
    for (const PolyRef holder : {it->second.first, it->second.second})
        if (NavPoly* p = mutablePoly(holder))
            std::erase_if(p->links, [&](const NavLink& link) { return link.offMesh && link.offMeshId == id; });
    offMeshHolders_.erase(it);
}

void NavMesh::connectOffMesh(const std::size_t index) {
    const OffMeshLink link = offMeshLinks_[index];
    disconnectOffMesh(link.id);
    const glm::vec3 extents{link.radius, settings_.agentClimb * 2.0F + 0.6F, link.radius};
    const NavPoint a = findNearestPoly(link.start, extents);
    const NavPoint b = findNearestPoly(link.end, extents);
    if (!a.valid() || !b.valid() || a.poly == b.poly)
        return;
    const NavFilter defaults;
    const float cost = link.cost >= 0.0F ? link.cost
                                         : glm::distance(a.pos, b.pos) * defaults.areaCost[link.area % Area::Count];
    NavLink forward;
    forward.to = b.poly;
    forward.left = forward.right = a.pos;
    forward.landing = b.pos;
    forward.cost = cost;
    forward.offMesh = true;
    forward.offMeshId = link.id;
    forward.offMeshKind = link.kind;
    mutablePoly(a.poly)->links.push_back(forward);
    if (link.bidirectional) {
        NavLink backward = forward;
        backward.to = a.poly;
        backward.left = backward.right = b.pos;
        backward.landing = a.pos;
        mutablePoly(b.poly)->links.push_back(backward);
    }
    offMeshHolders_[link.id] = {a.poly, b.poly};
}

void NavMesh::reconnectOffMeshNear(const glm::vec3& min, const glm::vec3& max) {
    for (std::size_t i = 0; i < offMeshLinks_.size(); ++i) {
        const OffMeshLink& link = offMeshLinks_[i];
        const auto holders = offMeshHolders_.find(link.id);
        const bool connected = holders != offMeshHolders_.end() && isValid(holders->second.first) &&
                               isValid(holders->second.second);
        const auto inside = [&](const glm::vec3& p) {
            return p.x >= min.x - link.radius && p.x <= max.x + link.radius && p.z >= min.z - link.radius &&
                   p.z <= max.z + link.radius;
        };
        if (!connected || inside(link.start) || inside(link.end))
            connectOffMesh(i);
    }
}

// ---------------------------------------------------------------------------------------------
// Polygon queries
// ---------------------------------------------------------------------------------------------

void NavMesh::polysInBox(const glm::vec3& min, const glm::vec3& max, std::vector<PolyRef>& out) const {
    std::vector<std::pair<int, int>> tiles;
    tilesOverlapping(min, max, tiles);
    for (const auto& [tx, tz] : tiles) {
        const std::uint32_t slot = slotOf(tx, tz);
        const Tile& tile = tiles_[slot];
        if (tile.boundsMax.y < min.y || tile.boundsMin.y > max.y)
            continue;
        for (std::uint32_t i = 0; i < tile.polys.size(); ++i) {
            const NavPoly& p = tile.polys[i];
            if (p.x1 < min.x || p.x0 > max.x || p.z1 < min.z || p.z0 > max.z || p.maxY < min.y || p.minY > max.y)
                continue;
            out.push_back(makeRef(slot, i));
        }
    }
}

NavPoint NavMesh::findNearestPoly(const glm::vec3& center, const glm::vec3& half, const NavFilter& filter) const {
    std::vector<std::pair<int, int>> tiles;
    tilesOverlapping(center - glm::vec3(half.x, 1e6F, half.z), center + glm::vec3(half.x, 1e6F, half.z), tiles);
    NavPoint best;
    float bestDistance = std::numeric_limits<float>::max();
    for (const auto& [tx, tz] : tiles) {
        const std::uint32_t slot = slotOf(tx, tz);
        const Tile& tile = tiles_[slot];
        for (std::uint32_t i = 0; i < tile.polys.size(); ++i) {
            const NavPoly& p = tile.polys[i];
            if (!passes(filter, p))
                continue;
            if (p.x1 < center.x - half.x || p.x0 > center.x + half.x || p.z1 < center.z - half.z ||
                p.z0 > center.z + half.z)
                continue;
            const float cx = std::clamp(center.x, p.x0, p.x1);
            const float cz = std::clamp(center.z, p.z0, p.z1);
            const float cy = p.heightAt(cx, cz);
            const float dy = cy - center.y;
            if (std::abs(dy) > half.y)
                continue;
            const float dx = cx - center.x;
            const float dz = cz - center.z;
            const float d = dx * dx + dz * dz + 4.0F * dy * dy;
            if (d < bestDistance) {
                bestDistance = d;
                best.poly = makeRef(slot, i);
                best.pos = {cx, cy, cz};
            }
        }
    }
    return best;
}

NavPoint NavMesh::locate(const glm::vec3& pos, const float yTolerance, const NavFilter& filter) const {
    const auto [tx, tz] = tileAt(pos.x, pos.z);
    NavPoint best;
    float bestDy = std::numeric_limits<float>::max();
    // A position on a tile border may belong to the neighbour: test both.
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dx = -1; dx <= 1; ++dx) {
            const std::uint32_t slot = slotOf(tx + dx, tz + dz);
            if (slot == std::numeric_limits<std::uint32_t>::max() || !tiles_[slot].active)
                continue;
            const Tile& tile = tiles_[slot];
            for (std::uint32_t i = 0; i < tile.polys.size(); ++i) {
                const NavPoly& p = tile.polys[i];
                if (!p.containsXZ(pos.x, pos.z, Eps) || !passes(filter, p))
                    continue;
                const float h = p.heightAt(pos.x, pos.z);
                const float dy = std::abs(h - pos.y);
                if (dy <= yTolerance && dy < bestDy) {
                    bestDy = dy;
                    best.poly = makeRef(slot, i);
                    best.pos = {pos.x, h, pos.z};
                }
            }
        }
    }
    return best;
}

glm::vec3 NavMesh::closestPointOnPoly(const PolyRef ref, const glm::vec3& pos) const {
    const NavPoly* p = poly(ref);
    if (p == nullptr)
        return pos;
    const float x = std::clamp(pos.x, p->x0, p->x1);
    const float z = std::clamp(pos.z, p->z0, p->z1);
    return {x, p->heightAt(x, z), z};
}

bool NavMesh::findLink(const PolyRef from, const PolyRef to, const NavLink*& link) const noexcept {
    const NavPoly* p = poly(from);
    if (p == nullptr)
        return false;
    const NavLink* found = nullptr;
    for (const NavLink& candidate : p->links) {
        if (candidate.to != to)
            continue;
        // Prefer a walkable edge over an off-mesh hop between the same polygons.
        if (found == nullptr || (found->offMesh && !candidate.offMesh))
            found = &candidate;
    }
    link = found;
    return found != nullptr;
}

// ---------------------------------------------------------------------------------------------
// A*
// ---------------------------------------------------------------------------------------------

PathSearch::PathSearch(const NavMesh& mesh, const NavPoint& start, const NavPoint& goal, const NavFilter& filter,
                       const std::size_t maxNodes)
    : mesh_(&mesh), revision_(mesh.revision()), start_(start), goal_(goal), filter_(filter), maxNodes_(maxNodes) {
    if (!mesh.isValid(start.poly) || !mesh.isValid(goal.poly)) {
        status_ = Status::Failed;
        return;
    }
    if (start.poly == goal.poly) {
        corridor_ = {start.poly};
        cost_ = glm::distance(start.pos, goal.pos);
        status_ = Status::Succeeded;
        return;
    }
    nodes_.reserve(256);
    nodes_.push_back(Node{start.poly, start.pos, 0.0F, glm::distance(start.pos, goal.pos) * minAreaCost(filter), -1, false});
    index_.emplace(start.poly, 0);
    open_.push_back(0);
    bestNode_ = 0;
    bestH_ = glm::distance(start.pos, goal.pos);
}

void PathSearch::finish(const std::int32_t best, const bool complete) {
    corridor_.clear();
    for (std::int32_t n = best; n >= 0; n = nodes_[static_cast<std::size_t>(n)].parent)
        corridor_.push_back(nodes_[static_cast<std::size_t>(n)].poly);
    std::reverse(corridor_.begin(), corridor_.end());
    cost_ = nodes_[static_cast<std::size_t>(best)].g;
    status_ = complete ? Status::Succeeded : Status::Partial;
}

PathSearch::Status PathSearch::step(const int iterations) {
    if (status_ != Status::Running)
        return status_;
    if (mesh_->revision() != revision_ && (!mesh_->isValid(start_.poly) || !mesh_->isValid(goal_.poly))) {
        status_ = Status::Failed;
        return status_;
    }
    const float heuristicScale = minAreaCost(filter_);
    const auto cmp = [&](const std::int32_t a, const std::int32_t b) {
        return nodes_[static_cast<std::size_t>(a)].f > nodes_[static_cast<std::size_t>(b)].f;
    };
    for (int it = 0; it < iterations; ++it) {
        if (open_.empty()) {
            // Goal unreachable: hand back the closest polygon we saw.
            if (bestNode_ > 0)
                finish(bestNode_, false);
            else
                status_ = Status::Failed;
            return status_;
        }
        std::pop_heap(open_.begin(), open_.end(), cmp);
        const std::int32_t currentIndex = open_.back();
        open_.pop_back();
        if (nodes_[static_cast<std::size_t>(currentIndex)].closed)
            continue;
        nodes_[static_cast<std::size_t>(currentIndex)].closed = true;
        ++iterations_;
        const Node current = nodes_[static_cast<std::size_t>(currentIndex)];
        if (current.poly == goal_.poly) {
            finish(currentIndex, true);
            return status_;
        }
        const NavPoly* poly = mesh_->poly(current.poly);
        if (poly == nullptr)
            continue;
        for (const NavLink& link : poly->links) {
            const NavPoly* next = mesh_->poly(link.to);
            if (next == nullptr || !passes(filter_, *next))
                continue;
            glm::vec3 nextPos;
            float stepCost;
            if (link.offMesh) {
                nextPos = link.landing;
                stepCost = glm::distance(current.pos, link.left) * filter_.areaCost[poly->area] + link.cost;
            } else {
                nextPos = 0.5F * (link.left + link.right);
                stepCost = glm::distance(current.pos, nextPos) * filter_.areaCost[poly->area];
            }
            float g = current.g + stepCost;
            float h;
            if (link.to == goal_.poly) {
                g += glm::distance(nextPos, goal_.pos) * filter_.areaCost[next->area];
                h = 0.0F;
            } else {
                h = glm::distance(nextPos, goal_.pos) * heuristicScale;
            }
            const auto found = index_.find(link.to);
            if (found != index_.end()) {
                Node& existing = nodes_[static_cast<std::size_t>(found->second)];
                if (existing.closed || g >= existing.g)
                    continue;
                existing.g = g;
                existing.f = g + h;
                existing.parent = currentIndex;
                existing.pos = nextPos;
                open_.push_back(found->second);
                std::push_heap(open_.begin(), open_.end(), cmp);
            } else {
                if (nodes_.size() >= maxNodes_) {
                    if (bestNode_ > 0)
                        finish(bestNode_, false);
                    else
                        status_ = Status::Failed;
                    return status_;
                }
                const auto id = static_cast<std::int32_t>(nodes_.size());
                nodes_.push_back(Node{link.to, nextPos, g, g + h, currentIndex, false});
                index_.emplace(link.to, id);
                open_.push_back(id);
                std::push_heap(open_.begin(), open_.end(), cmp);
                const float distanceToGoal = glm::distance(nextPos, goal_.pos);
                if (distanceToGoal < bestH_) {
                    bestH_ = distanceToGoal;
                    bestNode_ = id;
                }
            }
        }
    }
    return status_;
}

NavMesh::PathResult NavMesh::findPath(const NavPoint& start, const NavPoint& goal, const NavFilter& filter) const {
    PathSearch search(*this, start, goal, filter);
    while (search.step(256) == PathSearch::Status::Running) {
    }
    PathResult result;
    result.status = search.status();
    result.corridor = search.corridor();
    result.cost = search.cost();
    return result;
}

// ---------------------------------------------------------------------------------------------
// Funnel
// ---------------------------------------------------------------------------------------------

namespace {

struct Portal {
    glm::vec3 left;
    glm::vec3 right;
};

void pushPoint(std::vector<PathPoint>& out, const glm::vec3& pos, const PolyRef poly, const std::uint8_t flags) {
    if (!out.empty() && distSq2(out.back().pos, pos) < 1e-8F && std::abs(out.back().pos.y - pos.y) < 0.05F &&
        (out.back().flags & PathFlag::OffMeshStart) == 0) {
        out.back().flags |= flags;
        return;
    }
    PathPoint point;
    point.pos = pos;
    point.poly = poly;
    point.flags = flags;
    out.push_back(point);
}

/** String pulling through `portals` (the last one is the degenerate end portal). */
void funnelSegment(const glm::vec3& start, std::span<const Portal> portals, std::span<const PolyRef> polys,
                   std::vector<PathPoint>& out, const std::size_t maxPoints) {
    glm::vec3 apex = start;
    glm::vec3 left = start;
    glm::vec3 right = start;
    std::size_t apexIndex = 0;
    std::size_t leftIndex = 0;
    std::size_t rightIndex = 0;
    const auto polyAt = [&](const std::size_t i) { return polys[std::min(i, polys.size() - 1)]; };
    for (std::size_t i = 0; i < portals.size() && out.size() < maxPoints; ++i) {
        const glm::vec3& newLeft = portals[i].left;
        const glm::vec3& newRight = portals[i].right;
        // Tighten the right side.
        if (cross2(apex, right, newRight) >= 0.0F) {
            if (distSq2(apex, right) < 1e-10F || cross2(apex, left, newRight) < 0.0F) {
                right = newRight;
                rightIndex = i;
            } else {
                pushPoint(out, left, polyAt(leftIndex), 0);
                apex = left;
                apexIndex = leftIndex;
                left = right = apex;
                leftIndex = rightIndex = apexIndex;
                i = apexIndex;
                continue;
            }
        }
        // Tighten the left side.
        if (cross2(apex, left, newLeft) <= 0.0F) {
            if (distSq2(apex, left) < 1e-10F || cross2(apex, right, newLeft) > 0.0F) {
                left = newLeft;
                leftIndex = i;
            } else {
                pushPoint(out, right, polyAt(rightIndex), 0);
                apex = right;
                apexIndex = rightIndex;
                left = right = apex;
                leftIndex = rightIndex = apexIndex;
                i = apexIndex;
                continue;
            }
        }
    }
}

} // namespace

std::vector<PathPoint> NavMesh::funnel(const glm::vec3& startPos, const glm::vec3& endPos,
                                       const std::span<const PolyRef> corridor, const std::size_t maxPoints) const {
    std::vector<PathPoint> out;
    if (corridor.empty() || !isValid(corridor.front()) || !isValid(corridor.back()))
        return out;
    const glm::vec3 start = closestPointOnPoly(corridor.front(), startPos);
    const glm::vec3 end = closestPointOnPoly(corridor.back(), endPos);
    pushPoint(out, start, corridor.front(), PathFlag::Start);

    glm::vec3 segmentStart = start;
    std::size_t begin = 0;
    std::vector<Portal> portals;
    const auto flush = [&](const std::size_t last, const glm::vec3& segmentEnd) {
        portals.clear();
        for (std::size_t k = begin; k < last; ++k) {
            const NavLink* link = nullptr;
            if (!findLink(corridor[k], corridor[k + 1], link))
                continue;
            portals.push_back({link->left, link->right});
        }
        portals.push_back({segmentEnd, segmentEnd});
        funnelSegment(segmentStart, portals, corridor.subspan(begin, last - begin + 1), out, maxPoints);
    };
    for (std::size_t i = 0; i + 1 < corridor.size(); ++i) {
        const NavLink* link = nullptr;
        if (!findLink(corridor[i], corridor[i + 1], link) || !link->offMesh)
            continue;
        flush(i, link->left);
        pushPoint(out, link->left, corridor[i], 0);
        out.back().flags |= PathFlag::OffMeshStart;
        out.back().kind = link->offMeshKind;
        out.back().offMeshId = link->offMeshId;
        PathPoint landing;
        landing.pos = link->landing;
        landing.poly = corridor[i + 1];
        landing.flags = PathFlag::OffMeshEnd;
        landing.kind = link->offMeshKind;
        landing.offMeshId = link->offMeshId;
        out.push_back(landing);
        segmentStart = link->landing;
        begin = i + 1;
    }
    flush(corridor.size() - 1, end);
    pushPoint(out, end, corridor.back(), PathFlag::End);
    return out;
}

std::vector<PathPoint> NavMesh::findStraightPath(const glm::vec3& startPos, const glm::vec3& endPos,
                                                 const std::span<const PolyRef> corridor,
                                                 const std::size_t maxPoints) const {
    return funnel(startPos, endPos, corridor, maxPoints);
}

std::vector<PathPoint> NavMesh::findStraightPath(const glm::vec3& from, const glm::vec3& to, const NavFilter& filter,
                                                 const glm::vec3& extents) const {
    const NavPoint start = findNearestPoly(from, extents, filter);
    const NavPoint goal = findNearestPoly(to, extents, filter);
    if (!start.valid() || !goal.valid())
        return {};
    const PathResult path = findPath(start, goal, filter);
    if (path.status == PathSearch::Status::Failed || path.corridor.empty())
        return {};
    return funnel(start.pos, goal.pos, path.corridor, 1U << 20);
}

// ---------------------------------------------------------------------------------------------
// Raycast / surface movement
// ---------------------------------------------------------------------------------------------

RaycastResult NavMesh::raycast(const NavPoint& start, const glm::vec3& end, const NavFilter& filter) const {
    RaycastResult result;
    result.lastPoly = start.poly;
    result.point = start.pos;
    if (!isValid(start.poly)) {
        result.hit = true;
        result.t = 0.0F;
        return result;
    }
    const float px = start.pos.x;
    const float pz = start.pos.z;
    const float dx = end.x - px;
    const float dz = end.z - pz;
    PolyRef current = start.poly;
    float previousT = 0.0F;
    const float inf = std::numeric_limits<float>::infinity();
    for (int iteration = 0; iteration < 1024; ++iteration) {
        const NavPoly& poly = *this->poly(current);
        float tx = inf;
        float tz = inf;
        int sideX = -1;
        int sideZ = -1;
        if (dx > 0.0F) {
            tx = (poly.x1 - px) / dx;
            sideX = 2;
        } else if (dx < 0.0F) {
            tx = (poly.x0 - px) / dx;
            sideX = 0;
        }
        if (dz > 0.0F) {
            tz = (poly.z1 - pz) / dz;
            sideZ = 1;
        } else if (dz < 0.0F) {
            tz = (poly.z0 - pz) / dz;
            sideZ = 3;
        }
        float tExit = std::min(tx, tz);
        if (tExit >= 1.0F) {
            result.lastPoly = current;
            result.t = 1.0F;
            result.point = {end.x, poly.heightAt(end.x, end.z), end.z};
            return result;
        }
        tExit = std::max(tExit, previousT);
        const float qx = px + dx * tExit;
        const float qz = pz + dz * tExit;
        int sides[2] = {tx <= tz ? sideX : sideZ, tx <= tz ? sideZ : sideX};
        if (std::abs(tx - tz) > 1e-5F)
            sides[1] = -1;
        const NavLink* crossing = nullptr;
        for (const int side : sides) {
            if (side < 0)
                continue;
            for (const NavLink& link : poly.links) {
                if (link.offMesh || link.side != side)
                    continue;
                const float along = (side % 2 == 0) ? qz : qx;
                const float a = (side % 2 == 0) ? link.left.z : link.left.x;
                const float b = (side % 2 == 0) ? link.right.z : link.right.x;
                if (along < std::min(a, b) - Eps || along > std::max(a, b) + Eps)
                    continue;
                const NavPoly* next = this->poly(link.to);
                if (next == nullptr || !passes(filter, *next))
                    continue;
                crossing = &link;
                break;
            }
            if (crossing != nullptr)
                break;
        }
        if (crossing != nullptr) {
            current = crossing->to;
            previousT = tExit;
            continue;
        }
        const int hitSide = sides[0];
        result.hit = true;
        result.t = tExit;
        result.lastPoly = current;
        result.point = {qx, poly.heightAt(qx, qz), qz};
        result.normal = hitSide == 0   ? glm::vec3(-1, 0, 0)
                        : hitSide == 2 ? glm::vec3(1, 0, 0)
                        : hitSide == 1 ? glm::vec3(0, 0, 1)
                                       : glm::vec3(0, 0, -1);
        return result;
    }
    result.hit = true;
    result.t = previousT;
    return result;
}

NavPoint NavMesh::moveAlongSurface(const NavPoint& start, const glm::vec3& end, const NavFilter& filter) const {
    NavPoint at = start;
    glm::vec3 target = end;
    for (int iteration = 0; iteration < 4; ++iteration) {
        const RaycastResult ray = raycast(at, target, filter);
        if (!ray.hit) {
            at.poly = ray.lastPoly;
            at.pos = ray.point;
            return at;
        }
        at.poly = ray.lastPoly;
        // Stay a hair inside the polygon so the next cast starts on it.
        const glm::vec3 back = glm::normalize(glm::vec3(target.x - at.pos.x, 0.0F, target.z - at.pos.z) + glm::vec3(1e-6F));
        at.pos = ray.point - back * 0.002F * (ray.t > 0.0F ? 1.0F : 0.0F);
        const NavPoly* p = poly(at.poly);
        if (p != nullptr) {
            at.pos.x = std::clamp(at.pos.x, p->x0, p->x1);
            at.pos.z = std::clamp(at.pos.z, p->z0, p->z1);
            at.pos.y = p->heightAt(at.pos.x, at.pos.z);
        }
        glm::vec3 remaining{target.x - at.pos.x, 0.0F, target.z - at.pos.z};
        remaining -= ray.normal * glm::dot(remaining, ray.normal);
        if (glm::dot(remaining, remaining) < 1e-8F)
            return at;
        target = {at.pos.x + remaining.x, end.y, at.pos.z + remaining.z};
    }
    return at;
}

// ---------------------------------------------------------------------------------------------
// Flood / random / boundaries
// ---------------------------------------------------------------------------------------------

void NavMesh::findPolysAround(const NavPoint& start, const float maxCost, const NavFilter& filter,
                              std::vector<FloodNode>& out) const {
    out.clear();
    if (!isValid(start.poly))
        return;
    struct Entry {
        std::int32_t node;
        float cost;
    };
    std::vector<Entry> open;
    std::unordered_map<PolyRef, std::int32_t> index;
    const auto cmp = [](const Entry& a, const Entry& b) { return a.cost > b.cost; };
    out.push_back(FloodNode{start.poly, start.pos, 0.0F, -1});
    index.emplace(start.poly, 0);
    open.push_back({0, 0.0F});
    std::vector<bool> closed(1, false);
    while (!open.empty()) {
        std::pop_heap(open.begin(), open.end(), cmp);
        const Entry entry = open.back();
        open.pop_back();
        if (closed[static_cast<std::size_t>(entry.node)])
            continue;
        closed[static_cast<std::size_t>(entry.node)] = true;
        const FloodNode current = out[static_cast<std::size_t>(entry.node)];
        const NavPoly* poly = this->poly(current.poly);
        if (poly == nullptr)
            continue;
        for (const NavLink& link : poly->links) {
            const NavPoly* next = this->poly(link.to);
            if (next == nullptr || !passes(filter, *next))
                continue;
            const glm::vec3 nextPos = link.offMesh ? link.landing : 0.5F * (link.left + link.right);
            const float cost = current.cost + (link.offMesh ? link.cost : glm::distance(current.pos, nextPos) *
                                                                             filter.areaCost[poly->area]);
            if (cost > maxCost)
                continue;
            const auto found = index.find(link.to);
            if (found == index.end()) {
                const auto id = static_cast<std::int32_t>(out.size());
                out.push_back(FloodNode{link.to, nextPos, cost, entry.node});
                closed.push_back(false);
                index.emplace(link.to, id);
                open.push_back({id, cost});
                std::push_heap(open.begin(), open.end(), cmp);
            } else if (cost < out[static_cast<std::size_t>(found->second)].cost &&
                       !closed[static_cast<std::size_t>(found->second)]) {
                FloodNode& node = out[static_cast<std::size_t>(found->second)];
                node.cost = cost;
                node.pos = nextPos;
                node.parent = entry.node;
                open.push_back({found->second, cost});
                std::push_heap(open.begin(), open.end(), cmp);
            }
        }
    }
}

NavPoint NavMesh::findRandomPoint(const NavFilter& filter, const float r1, const float r2, const float r3) const {
    double total = 0.0;
    for (const Tile& tile : tiles_)
        if (tile.active)
            for (const NavPoly& p : tile.polys)
                if (passes(filter, p))
                    total += p.areaXZ();
    if (total <= 0.0)
        return {};
    double target = static_cast<double>(r1) * total;
    for (std::uint32_t slot = 0; slot < tiles_.size(); ++slot) {
        const Tile& tile = tiles_[slot];
        if (!tile.active)
            continue;
        for (std::uint32_t i = 0; i < tile.polys.size(); ++i) {
            const NavPoly& p = tile.polys[i];
            if (!passes(filter, p))
                continue;
            target -= p.areaXZ();
            if (target <= 0.0) {
                const float x = p.x0 + (p.x1 - p.x0) * r2;
                const float z = p.z0 + (p.z1 - p.z0) * r3;
                return {makeRef(slot, i), {x, p.heightAt(x, z), z}};
            }
        }
    }
    return {};
}

NavPoint NavMesh::findRandomPointAround(const NavPoint& center, const float radius, const NavFilter& filter,
                                        float r1, float r2, float r3) const {
    std::vector<FloodNode> nodes;
    findPolysAround(center, radius * 1.6F, filter, nodes);
    if (nodes.empty())
        return {};
    const auto next = [](float v) { return v * 0.7548776662F + 0.5698402910F - std::floor(v * 0.7548776662F + 0.5698402910F); };
    for (int attempt = 0; attempt < 12; ++attempt) {
        double total = 0.0;
        for (const FloodNode& node : nodes)
            total += poly(node.poly)->areaXZ();
        double target = static_cast<double>(r1) * total;
        for (const FloodNode& node : nodes) {
            const NavPoly& p = *poly(node.poly);
            target -= p.areaXZ();
            if (target > 0.0)
                continue;
            const float x = p.x0 + (p.x1 - p.x0) * r2;
            const float z = p.z0 + (p.z1 - p.z0) * r3;
            const float dx = x - center.pos.x;
            const float dz = z - center.pos.z;
            if (dx * dx + dz * dz <= radius * radius)
                return {node.poly, {x, p.heightAt(x, z), z}};
            break;
        }
        r1 = next(r1 + 0.1234F);
        r2 = next(r2 + 0.3456F);
        r3 = next(r3 + 0.5678F);
    }
    return center;
}

void NavMesh::boundarySegments(const glm::vec3& min, const glm::vec3& max, std::vector<BoundarySegment>& out,
                               const float minLength) const {
    std::vector<PolyRef> refs;
    polysInBox(min, max, refs);
    struct Interval {
        float lo, hi;
    };
    std::vector<Interval> covered;
    for (const PolyRef ref : refs) {
        const NavPoly& p = *poly(ref);
        for (int side = 0; side < 4; ++side) {
            covered.clear();
            const bool alongZ = side % 2 == 0;
            for (const NavLink& link : p.links) {
                if (link.offMesh || link.side != side)
                    continue;
                const float a = alongZ ? link.left.z : link.left.x;
                const float b = alongZ ? link.right.z : link.right.x;
                covered.push_back({std::min(a, b), std::max(a, b)});
            }
            std::sort(covered.begin(), covered.end(), [](const Interval& a, const Interval& b) { return a.lo < b.lo; });
            const float lo = alongZ ? p.z0 : p.x0;
            const float hi = alongZ ? p.z1 : p.x1;
            float cursor = lo;
            const auto emit = [&](const float from, const float to) {
                if (to - from < minLength)
                    return;
                const float fixed = side == 0 ? p.x0 : side == 2 ? p.x1 : side == 1 ? p.z1 : p.z0;
                glm::vec3 a;
                glm::vec3 b;
                glm::vec3 normal;
                if (alongZ) {
                    a = {fixed, p.heightAt(fixed, from), from};
                    b = {fixed, p.heightAt(fixed, to), to};
                    normal = {side == 0 ? -1.0F : 1.0F, 0, 0};
                } else {
                    a = {from, p.heightAt(from, fixed), fixed};
                    b = {to, p.heightAt(to, fixed), fixed};
                    normal = {0, 0, side == 1 ? 1.0F : -1.0F};
                }
                // An unbuilt neighbour tile is "unknown", not a wall.
                const glm::vec3 outside = 0.5F * (a + b) + normal * (settings_.cellSize * 0.5F);
                const auto [otx, otz] = tileAt(outside.x, outside.z);
                if (!hasTile(otx, otz))
                    return;
                out.push_back(BoundarySegment{a, b, normal, ref});
            };
            for (const Interval& interval : covered) {
                if (interval.lo > cursor)
                    emit(cursor, std::min(interval.lo, hi));
                cursor = std::max(cursor, interval.hi);
            }
            if (cursor < hi)
                emit(cursor, hi);
        }
    }
}

float NavMesh::distanceToWall(const NavPoint& at, const float maxRadius, const NavFilter& filter) const {
    (void)filter;
    std::vector<BoundarySegment> segments;
    boundarySegments(at.pos - glm::vec3(maxRadius, 2.0F, maxRadius), at.pos + glm::vec3(maxRadius, 2.0F, maxRadius),
                     segments, 0.01F);
    float best = maxRadius * maxRadius;
    for (const BoundarySegment& s : segments) {
        const glm::vec2 a{s.a.x, s.a.z};
        const glm::vec2 b{s.b.x, s.b.z};
        const glm::vec2 p{at.pos.x, at.pos.z};
        const glm::vec2 ab = b - a;
        const float len2 = glm::dot(ab, ab);
        const float t = len2 > 0.0F ? std::clamp(glm::dot(p - a, ab) / len2, 0.0F, 1.0F) : 0.0F;
        const glm::vec2 closest = a + ab * t;
        best = std::min(best, glm::dot(p - closest, p - closest));
    }
    return std::sqrt(best);
}

void NavMesh::debugTriangles(const glm::vec3& min, const glm::vec3& max, std::vector<glm::vec3>& out,
                             std::vector<std::uint8_t>* areas) const {
    std::vector<PolyRef> refs;
    polysInBox(min, max, refs);
    for (const PolyRef ref : refs) {
        const NavPoly& p = *poly(ref);
        const glm::vec3 c0 = p.corner(0);
        const glm::vec3 c1 = p.corner(1);
        const glm::vec3 c2 = p.corner(2);
        const glm::vec3 c3 = p.corner(3);
        for (const glm::vec3& v : {c0, c2, c1, c0, c3, c2})
            out.push_back(v);
        if (areas != nullptr) {
            areas->push_back(p.area);
            areas->push_back(p.area);
        }
    }
}

} // namespace Engine::AI
