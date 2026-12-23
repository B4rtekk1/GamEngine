#include "Engine/AI/AISerialization.h"

#include "Engine/ECS/Components/AIComponents.h"

#include <iomanip>
#include <istream>
#include <ostream>
#include <stdexcept>

namespace Engine::AI {

namespace {

void put(std::ostream& out, const float value) {
    out << std::setprecision(9) << value << ' ';
}

[[noreturn]] void invalid(const char* what) {
    throw std::runtime_error(std::string("invalid scene: ") + what);
}

template <class T> T take(std::istream& in, const char* what) {
    T value{};
    if (!(in >> value))
        invalid(what);
    return value;
}

bool takeBool(std::istream& in, const char* what) {
    return take<int>(in, what) != 0;
}

float takeFinite(std::istream& in, const char* what) {
    const float value = take<float>(in, what);
    if (!(value == value) || value > 1e9F || value < -1e9F)
        invalid(what);
    return value;
}

} // namespace

void writeComponents(std::ostream& out, const Registry& registry, const Entity entity) {
    if (const auto* a = registry.tryGet<AIAgentComponent>(entity)) {
        out << "AI_AGENT " << (a->enabled ? 1 : 0) << ' ' << static_cast<int>(a->faction) << ' ' << a->squad << ' '
            << static_cast<int>(a->archetype) << ' ' << static_cast<int>(a->role) << ' ';
        for (const float v : {a->walkSpeed, a->runSpeed, a->crouchSpeed, a->turnRate, a->acceleration, a->sightRange,
                              a->fieldOfView, a->eyeHeight, a->hearing, a->reactionTime, a->memorySeconds, a->health,
                              a->accuracy, a->damage, a->fireRate})
            put(out, v);
        out << a->burstSize << ' ';
        for (const float v : {a->weaponRange, a->aggression, a->courage})
            put(out, v);
        out << std::quoted(a->patrolRoute) << '\n';
        out << "AI_RESCUE " << (a->canRescue ? 1 : 0) << ' ';
        for (const float v : {a->bleedOutSeconds, a->downedHealth, a->reviveSeconds, a->revivedHealthFraction})
            put(out, v);
        out << '\n';
        out << "AI_INTEL " << (a->radio ? 1 : 0) << ' ' << a->magazineSize << ' ';
        for (const float v : {a->radioCheckInterval, a->reloadSeconds, a->bandageSeconds})
            put(out, v);
        out << '\n';
    }
    if (const auto* p = registry.tryGet<AIPerceivableComponent>(entity)) {
        out << "AI_PERCEIVABLE " << (p->enabled ? 1 : 0) << ' ' << static_cast<int>(p->faction) << ' ';
        for (const float v : {p->visibility, p->noise, p->aimHeight, p->headHeight, p->priority})
            put(out, v);
        out << '\n';
    }
    if (const auto* r = registry.tryGet<AIPatrolRouteComponent>(entity)) {
        out << "AI_PATROL " << (r->loop ? 1 : 0) << ' ' << (r->pingPong ? 1 : 0) << ' ' << (r->run ? 1 : 0) << ' ';
        put(out, r->waitSeconds);
        out << r->points.size() << ' ';
        for (const Vec3& point : r->points) {
            put(out, point.x());
            put(out, point.y());
            put(out, point.z());
        }
        out << '\n';
    }
    if (const auto* s = registry.tryGet<NavMeshSurfaceComponent>(entity)) {
        out << "NAV_SURFACE " << (s->enabled ? 1 : 0) << ' ' << static_cast<int>(s->coverage) << ' '
            << (s->trackChanges ? 1 : 0) << ' ' << (s->generateCover ? 1 : 0) << ' ';
        put(out, s->streamRadius);
        const NavMeshSettings& n = s->settings;
        for (const float v : {n.cellSize, n.cellHeight, n.agentRadius, n.agentHeight, n.agentClimb, n.agentMaxSlope,
                              n.maxHeightError})
            put(out, v);
        out << n.tileCells << ' ' << n.maxPolyCells << '\n';
    }
    if (const auto* l = registry.tryGet<NavMeshLinkComponent>(entity)) {
        out << "NAV_LINK " << (l->enabled ? 1 : 0) << ' ' << static_cast<int>(l->kind) << ' '
            << (l->bidirectional ? 1 : 0) << ' ';
        put(out, l->radius);
        for (const float v : {l->start.x(), l->start.y(), l->start.z(), l->end.x(), l->end.y(), l->end.z()})
            put(out, v);
        out << '\n';
    }
}

bool readComponent(const std::string& token, std::istream& in, Registry& registry, const Entity entity) {
    if (token == "AI_AGENT") {
        AIAgentComponent a;
        a.enabled = takeBool(in, "AI agent enabled flag");
        a.faction = static_cast<std::uint8_t>(take<int>(in, "AI agent faction"));
        a.squad = take<std::uint32_t>(in, "AI agent squad");
        const int archetype = take<int>(in, "AI agent archetype");
        const int role = take<int>(in, "AI agent role");
        if (archetype < 0 || archetype > static_cast<int>(AIArchetype::Sniper) || role < 0 ||
            role > static_cast<int>(AIRolePreference::Leader))
            invalid("AI agent archetype or role");
        a.archetype = static_cast<AIArchetype>(archetype);
        a.role = static_cast<AIRolePreference>(role);
        for (float* v : {&a.walkSpeed, &a.runSpeed, &a.crouchSpeed, &a.turnRate, &a.acceleration, &a.sightRange,
                         &a.fieldOfView, &a.eyeHeight, &a.hearing, &a.reactionTime, &a.memorySeconds, &a.health,
                         &a.accuracy, &a.damage, &a.fireRate})
            *v = takeFinite(in, "AI agent value");
        a.burstSize = take<int>(in, "AI agent burst size");
        a.weaponRange = takeFinite(in, "AI agent weapon range");
        a.aggression = takeFinite(in, "AI agent aggression");
        a.courage = takeFinite(in, "AI agent courage");
        if (!(in >> std::quoted(a.patrolRoute)))
            invalid("AI agent patrol route");
        if (registry.has<AIAgentComponent>(entity))
            invalid("entity contains more than one AIAgentComponent");
        registry.add<AIAgentComponent>(entity, a);
        return true;
    }
    if (token == "AI_RESCUE") {
        auto* a = registry.tryGet<AIAgentComponent>(entity);
        if (a == nullptr)
            invalid("AI rescue settings without an AI agent");
        a->canRescue = takeBool(in, "AI rescue flag");
        for (float* v : {&a->bleedOutSeconds, &a->downedHealth, &a->reviveSeconds, &a->revivedHealthFraction})
            *v = takeFinite(in, "AI rescue value");
        return true;
    }
    if (token == "AI_INTEL") {
        auto* a = registry.tryGet<AIAgentComponent>(entity);
        if (a == nullptr)
            invalid("AI intel settings without an AI agent");
        a->radio = takeBool(in, "AI radio flag");
        a->magazineSize = take<int>(in, "AI magazine size");
        for (float* v : {&a->radioCheckInterval, &a->reloadSeconds, &a->bandageSeconds})
            *v = takeFinite(in, "AI intel value");
        return true;
    }
    if (token == "AI_PERCEIVABLE") {
        AIPerceivableComponent p;
        p.enabled = takeBool(in, "AI perceivable enabled flag");
        p.faction = static_cast<std::uint8_t>(take<int>(in, "AI perceivable faction"));
        for (float* v : {&p.visibility, &p.noise, &p.aimHeight, &p.headHeight, &p.priority})
            *v = takeFinite(in, "AI perceivable value");
        if (registry.has<AIPerceivableComponent>(entity))
            invalid("entity contains more than one AIPerceivableComponent");
        registry.add<AIPerceivableComponent>(entity, p);
        return true;
    }
    if (token == "AI_PATROL") {
        AIPatrolRouteComponent r;
        r.loop = takeBool(in, "AI patrol loop flag");
        r.pingPong = takeBool(in, "AI patrol ping-pong flag");
        r.run = takeBool(in, "AI patrol run flag");
        r.waitSeconds = takeFinite(in, "AI patrol wait");
        const auto count = take<std::size_t>(in, "AI patrol point count");
        if (count > 100000)
            invalid("AI patrol point count");
        r.points.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const float x = takeFinite(in, "AI patrol point");
            const float y = takeFinite(in, "AI patrol point");
            const float z = takeFinite(in, "AI patrol point");
            r.points.emplace_back(x, y, z);
        }
        if (registry.has<AIPatrolRouteComponent>(entity))
            invalid("entity contains more than one AIPatrolRouteComponent");
        registry.add<AIPatrolRouteComponent>(entity, r);
        return true;
    }
    if (token == "NAV_SURFACE") {
        NavMeshSurfaceComponent s;
        s.enabled = takeBool(in, "navmesh surface enabled flag");
        const int coverage = take<int>(in, "navmesh surface coverage");
        if (coverage < 0 || coverage > static_cast<int>(NavMeshCoverage::WholeScene))
            invalid("navmesh surface coverage");
        s.coverage = static_cast<NavMeshCoverage>(coverage);
        s.trackChanges = takeBool(in, "navmesh surface track flag");
        s.generateCover = takeBool(in, "navmesh surface cover flag");
        s.streamRadius = takeFinite(in, "navmesh stream radius");
        NavMeshSettings& n = s.settings;
        for (float* v : {&n.cellSize, &n.cellHeight, &n.agentRadius, &n.agentHeight, &n.agentClimb, &n.agentMaxSlope,
                         &n.maxHeightError})
            *v = takeFinite(in, "navmesh setting");
        n.tileCells = take<int>(in, "navmesh tile size");
        n.maxPolyCells = take<int>(in, "navmesh polygon size");
        if (n.cellSize < 0.05F || n.cellHeight < 0.02F || n.agentRadius < 0.05F || n.agentHeight < 0.5F ||
            n.tileCells < 8 || n.tileCells > 512 || n.maxPolyCells < 1 || n.agentMaxSlope < 1.0F ||
            n.agentMaxSlope > 89.0F)
            invalid("navmesh settings");
        if (registry.has<NavMeshSurfaceComponent>(entity))
            invalid("entity contains more than one NavMeshSurfaceComponent");
        registry.add<NavMeshSurfaceComponent>(entity, s);
        return true;
    }
    if (token == "NAV_LINK") {
        NavMeshLinkComponent l;
        l.enabled = takeBool(in, "navmesh link enabled flag");
        const int kind = take<int>(in, "navmesh link kind");
        if (kind < 0 || kind > static_cast<int>(OffMeshKind::Custom))
            invalid("navmesh link kind");
        l.kind = static_cast<OffMeshKind>(kind);
        l.bidirectional = takeBool(in, "navmesh link bidirectional flag");
        l.radius = takeFinite(in, "navmesh link radius");
        const float values[6] = {takeFinite(in, "navmesh link"), takeFinite(in, "navmesh link"),
                                 takeFinite(in, "navmesh link"), takeFinite(in, "navmesh link"),
                                 takeFinite(in, "navmesh link"), takeFinite(in, "navmesh link")};
        l.start = Vec3{values[0], values[1], values[2]};
        l.end = Vec3{values[3], values[4], values[5]};
        if (registry.has<NavMeshLinkComponent>(entity))
            invalid("entity contains more than one NavMeshLinkComponent");
        registry.add<NavMeshLinkComponent>(entity, l);
        return true;
    }
    return false;
}

} // namespace Engine::AI
