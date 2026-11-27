#pragma once

#include "ComponentId.h"
#include "Componentpool.h"
#include "Components/MeshRendererComponent.h"
#include "Components/RigidbodyComponent.h"
#include "Components/TerrainGrassComponent.h"
#include "Engine/Core/Transform.h"
#include "Entity.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <deque>
#include <functional>
#include <memory>
#include <ranges>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace Engine {
/**
 * @brief Owns entities and their component pools.
 *
 * Registry provides entity lifetime management and type-safe component
 * operations. Each component type is stored in its own ComponentPool.
 *
 * Entity slots are recycled with a generation counter, so stale identifiers
 * remain invalid after their slot is reused.
 */
class Registry {
  public:
    /**
     * @brief Creates a new entity.
     *
     * @return Identifier of the newly created entity.
     */
    Entity create() {
        ensureStructuralMutationAllowed();
        std::uint32_t index;
        if (!m_freeEntities.empty()) {
            index = m_freeEntities.back();
            m_freeEntities.pop_back();
        } else {
            index = m_nextEntity++;
            m_generations.push_back(0);
            m_entityPositions.push_back(InvalidEntityIndex);
            // Component masks are indexed by entity index, so a newly
            // addressable slot needs a zeroed row.
            m_componentMasks.resize(m_entityPositions.size() * m_componentMaskWords, 0);
        }
        const Entity entity = makeEntity(index, m_generations[index]);
        m_entityPositions[index] = static_cast<std::uint32_t>(m_entities.size());
        m_entities.push_back(entity);
        ++m_mutationRevision;
        ++m_structuralRevision;
        return entity;
    }
    /**
     * @brief Destroys an entity and removes all of its components.
     *
     * Calling this function with an invalid or already destroyed entity has no
     * effect.
     *
     * @param entity Entity to destroy.
     */
    void destroy(Entity entity) {
        ensureStructuralMutationAllowed();
        if (!valid(entity)) {
            return;
        }

        const bool removedRenderableTopology =
            has<Transform>(entity) && (has<MeshRendererComponent>(entity) || has<TerrainGrassComponent>(entity));
        // MeshRenderer removals reach observers through its change log;
        // grass has no incremental renderer path.
        const bool unattributedTopology = removedRenderableTopology && has<TerrainGrassComponent>(entity);

        const std::uint32_t index = entityIndex(entity);
        // Walk the entity's component mask instead of probing every registered
        // pool. Destroying an entity used to perform one type-erased virtual
        // has() per component type known to the registry.
        const std::size_t row = static_cast<std::size_t>(index) * m_componentMaskWords;
        for (std::size_t word = 0; word < m_componentMaskWords; ++word) {
            std::uint64_t bits = m_componentMasks[row + word];
            m_componentMasks[row + word] = 0;
            while (bits != 0) {
                const std::size_t type = word * 64 + std::countr_zero(bits);
                bits &= bits - 1;
                if (type >= m_componentPools.size() || !m_componentPools[type])
                    continue;
                // Destroy is a removal from every present component pool. Log
                // each one before erasing it so incremental observers receive
                // the same removal event as Registry::remove<T>().
                static_cast<void>(bumpComponentRevision(type, entity));
                m_componentPools[type]->remove(entity);
            }
        }
        const std::uint32_t denseIndex = m_entityPositions[index];
        const Entity movedEntity = m_entities.back();
        m_entities[denseIndex] = movedEntity;
        m_entityPositions[entityIndex(movedEntity)] = denseIndex;
        m_entities.pop_back();
        m_entityPositions[index] = InvalidEntityIndex;
        ++m_generations[index];
        m_freeEntities.push_back(index);
        ++m_mutationRevision;
        ++m_structuralRevision;
        if (removedRenderableTopology) {
            ++m_renderTopologyRevision;
            if (unattributedTopology)
                ++m_unattributedRenderTopologyRevision;
        }
    }

    /**
     * @brief Creates an entity with a copy of all components from @p source.
     *
     * Component pools are traversed once and components are copied directly
     * into their dense storage. Shared resources, such as mesh data, retain
     * their normal copy semantics (and therefore remain shared).
     *
     * @param source Entity to copy.
     * @return A new entity, or @ref NullEntity when @p source is invalid.
     */
    [[nodiscard]] Entity clone(Entity source) {
        if (!valid(source)) {
            return NullEntity;
        }

        const Entity target = create();
        try {
            for (auto& pool : m_componentPools) {
                if (pool && pool->clone(source, target)) {
                    setComponentBit(target, pool->componentTypeId());
                }
            }
        } catch (...) {
            destroy(target);
            throw;
        }
        if (has<Transform>(target) && (has<MeshRendererComponent>(target) || has<TerrainGrassComponent>(target))) {
            // Pool clones do not write the component change logs.
            markRenderTopologyChanged();
        }
        return target;
    }

    /**
     * @brief Checks whether an entity is currently alive.
     *
     * @param entity Entity identifier to validate.
     * @return true if the entity exists and is not @ref NullEntity.
     */
    [[nodiscard]]
    bool valid(Entity entity) const {
        const std::uint32_t index = entityIndex(entity);
        return entity != NullEntity && index < m_entityPositions.size() &&
               m_entityPositions[index] != InvalidEntityIndex && m_entityPositions[index] < m_entities.size() &&
               m_entities[m_entityPositions[index]] == entity;
    }

    /** Returns the number of live entities. */
    [[nodiscard]] std::size_t size() const noexcept {
        return m_entities.size();
    }

    /**
     * @brief Process-wide unique identifier of this registry instance.
     *
     * Runtime caches keyed by a registry must use this value rather than the
     * object address: a destroyed registry releases its address, and an
     * allocator may place a completely different registry there. Registry
     * instances are never copied, so the identifier is stable for a lifetime.
     */
    [[nodiscard]] std::uint64_t instanceId() const noexcept {
        return m_instanceId;
    }

    /** @brief Monotonically increasing revision for explicit ECS changes. */
    [[nodiscard]] std::uint64_t mutationRevision() const noexcept {
        return m_mutationRevision;
    }

    /** @brief Revision for changes that invalidate renderer component pools. */
    [[nodiscard]] std::uint64_t structuralRevision() const noexcept {
        return m_structuralRevision;
    }

    /**
     * Revision of the ECS state which changes the renderer's draw-list
     * topology.  Unlike structuralRevision(), this deliberately ignores
     * unrelated components and transform-only edits.
     */
    [[nodiscard]] std::uint64_t renderTopologyRevision() const noexcept {
        return m_renderTopologyRevision;
    }

    /** Use after a retained reference changes render-topology fields. */
    void markRenderTopologyChanged() noexcept {
        ++m_renderTopologyRevision;
        ++m_unattributedRenderTopologyRevision;
    }

    /**
     * Counts render-topology changes that the MeshRenderer and Rigidbody
     * change logs do not describe (grass, Transform add/remove, clones,
     * explicit markRenderTopologyChanged()). While it is unchanged, an
     * observer can apply topology changes per entity from those two logs.
     */
    [[nodiscard]] std::uint64_t unattributedRenderTopologyRevision() const noexcept {
        return m_unattributedRenderTopologyRevision;
    }

    /** True when the change log of T still holds every change after @p revision. */
    template <typename T> [[nodiscard]] bool componentChangeLogCovers(const std::uint64_t revision) const {
        const std::size_t type = Detail::componentTypeId<T>();
        const std::uint64_t current = type < m_componentRevisions.size() ? m_componentRevisions[type] : 0;
        if (revision >= current)
            return true;
        if (type >= m_componentChangeLogs.size() || m_componentChangeLogs[type].records.empty())
            return false;
        return revision + 1 >= m_componentChangeLogs[type].firstRevision;
    }

    /** Returns the revision of one concrete component type. */
    template <typename T> [[nodiscard]] std::uint64_t componentRevision() const noexcept {
        const std::size_t type = Detail::componentTypeId<T>();
        return type < m_componentRevisions.size() ? m_componentRevisions[type] : 0;
    }

    /**
     * Returns distinct entities whose component changed after the supplied
     * revision. Recent revisions are served from an append-only delta log;
     * an old observer scans the pool's dense revision array.
     */
    template <typename T>
    [[nodiscard]] std::vector<Entity> componentEntitiesChangedSince(const std::uint64_t revision) const {
        const std::size_t type = Detail::componentTypeId<T>();
        std::vector<Entity> changed;
        const ComponentChangeLog* log =
            type < m_componentChangeLogs.size() ? &m_componentChangeLogs[type] : nullptr;
        if (log != nullptr && !log->records.empty() && revision >= log->firstRevision - 1) {
            const auto& records = log->records;
            if (revision >= records.back().revision)
                return changed;
            const auto first = static_cast<std::size_t>(revision - log->firstRevision + 1);
            changed.reserve(records.size() - first);
            for (std::size_t index = first; index < records.size(); ++index) {
                changed.push_back(records[index].entity);
            }
            std::ranges::sort(changed);
            changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
            return changed;
        }

        // The observer predates the bounded delta log. The dense revision
        // sidecar is compact (exactly eight bytes per live component) and
        // follows the component during swap-and-pop removal.
        if (const auto* pool = findPool<T>(); pool != nullptr) {
            changed.reserve(pool->size());
            pool->forEachChangedSince(revision, [&](const Entity entity) { changed.push_back(entity); });
        }
        return changed;
    }

    /**
     * Visits component changes after @p revision without allocating a result
     * vector. The recent-log path may yield the same entity repeatedly.
     */
    template <typename T, typename Func>
    void forEachComponentChangedSince(const std::uint64_t revision, Func&& func) const {
        forEachComponentChangedSinceImpl<false, T>(revision, std::forward<Func>(func));
    }

    /**
     * Visits component changes after @p revision, skipping repeated log
     * entries for the same entity.
     *
     * Systems that only inspect current state (transforms, physics commands,
     * renderer topology) can use this overload to avoid redundant work when a
     * component was edited several times in one frame. The visited set is
     * per-thread and reused between calls.
     */
    template <typename T, typename Func>
    void forEachComponentChangedSinceUnique(const std::uint64_t revision, Func&& func) const {
        forEachComponentChangedSinceImpl<true, T>(revision, std::forward<Func>(func));
    }

    /** Number of sparse entity slots, suitable for index-addressed caches. */
    [[nodiscard]] std::size_t entityIndexCapacity() const noexcept {
        return m_entityPositions.size();
    }

    /**
     * @brief Adds and constructs a component for an entity.
     *
     * The appropriate component pool is created lazily when the component type
     * is used for the first time.
     *
     * @tparam T Component type.
     * @tparam Args Component constructor argument types.
     * @param entity Entity receiving the component.
     * @param args Arguments forwarded to the component constructor.
     * @return Reference to the newly created component.
     *
     * @pre @p entity is valid.
     * @pre The entity does not already own a component of type @p T.
     */
    template <typename T, typename... Args> T& add(Entity entity, Args&&... args) {
        ensureStructuralMutationAllowed();
        if (!valid(entity)) {
            throw std::invalid_argument("Cannot add a component to an invalid entity");
        }
        if (has<T>(entity)) {
            throw std::logic_error("Component already exists for this entity");
        }
        T& component = getOrCreatePool<T>().add(entity, std::forward<Args>(args)...);
        setComponentBit(entity, Detail::componentTypeId<T>());
        ++m_mutationRevision;
        ++m_structuralRevision;
        bumpComponentRevision<T>(entity);
        if (changesRenderTopology<T>(entity)) {
            markRenderTopologyChangedBy<T>();
        }
        return component;
    }

    /**
     * @brief Removes a component from an entity.
     *
     * If the component pool or component does not exist, the operation has no
     * effect.
     *
     * @tparam T Component type.
     * @param entity Entity losing the component.
     *
     * @pre @p entity is valid.
     */
    template <typename T> void remove(Entity entity) {
        ensureStructuralMutationAllowed();
        if (!valid(entity)) {
            throw std::invalid_argument("Cannot remove a component from an invalid entity");
        }

        if (auto* pool = findPool<T>(); pool != nullptr && pool->has(entity)) {
            pool->remove(entity);
            clearComponentBit(entity, Detail::componentTypeId<T>());
            ++m_mutationRevision;
            ++m_structuralRevision;
            bumpComponentRevision<T>(entity);
            if (changesRenderTopology<T>(entity)) {
                markRenderTopologyChangedBy<T>();
            }
        }
    }

    /** Marks a component changed after modifying a retained reference. */
    template <typename T> void markChanged(Entity entity) {
        if (!has<T>(entity)) {
            throw std::out_of_range("Cannot mark a missing component as changed");
        }
        ++m_mutationRevision;
        bumpComponentRevision<T>(entity);
    }

    /** Applies a mutation and records it for systems observing this component. */
    template <typename T, typename Func> void modify(Entity entity, Func&& func) {
        if (!has<T>(entity)) {
            throw std::out_of_range("Cannot modify a missing component");
        }
        T& component = get<T>(entity);
        const auto topologyBefore = renderTopologyState(component);
        std::invoke(std::forward<Func>(func), component);
        markChanged<T>(entity);
        if constexpr (isRenderTopologyComponent<T>()) {
            if (has<Transform>(entity) && topologyBefore != renderTopologyState(component)) {
                markRenderTopologyChangedBy<T>();
            }
        }
    }

    /**
     * @brief Checks whether an entity owns a component.
     *
     * @tparam T Component type.
     * @param entity Entity to inspect.
     * @return true if the entity is valid and owns a component of type @p T.
     */
    template <typename T>
    [[nodiscard]]
    bool has(Entity entity) const {
        if (!valid(entity)) {
            return false;
        }

        // The per-entity mask answers "never had this component type" without
        // touching the pool vector.
        const std::size_t type = Detail::componentTypeId<T>();
        if (!componentBitSet(entity, type)) {
            return false;
        }
        const auto* pool = findPool<T>();
        return pool != nullptr && pool->has(entity);
    }

    /**
     * @brief Returns a mutable component assigned to an entity.
     *
     * @tparam T Component type.
     * @param entity Entity owning the component.
     * @return Mutable reference to the component.
     *
     * @pre @p entity is valid.
     * @pre A pool for @p T exists and the entity owns the component.
     */
    template <typename T> T& get(Entity entity) {
        if (!valid(entity)) {
            throw std::out_of_range("Cannot get a component from an invalid entity");
        }

        auto* pool = findPool<T>();
        if (pool == nullptr || !pool->has(entity)) {
            throw std::out_of_range("Component does not exist for this entity");
        }
        return pool->get(entity);
    }

    /**
     * @brief Returns a read-only component assigned to an entity.
     *
     * @tparam T Component type.
     * @param entity Entity owning the component.
     * @return Constant reference to the component.
     *
     * @pre @p entity is valid.
     * @pre A pool for @p T exists and the entity owns the component.
     */
    template <typename T> const T& get(Entity entity) const {
        if (!valid(entity)) {
            throw std::out_of_range("Cannot get a component from an invalid entity");
        }

        const auto* pool = findPool<T>();
        if (pool == nullptr || !pool->has(entity)) {
            throw std::out_of_range("Component does not exist for this entity");
        }
        return pool->get(entity);
    }

    /**
     * @brief Returns a mutable component assigned to an entity, or nullptr.
     *
     * Unlike @ref get, a missing component is not an error. Use this in hot
     * paths that would otherwise combine has() and get().
     *
     * @tparam T Component type.
     * @param entity Entity owning the component.
     * @return Pointer to the component, or nullptr when the entity is invalid
     * or does not own a component of type @p T.
     */
    template <typename T> T* tryGet(Entity entity) {
        if (!valid(entity) || !componentBitSet(entity, Detail::componentTypeId<T>())) {
            return nullptr;
        }
        auto* pool = findPool<T>();
        return pool != nullptr && pool->has(entity) ? &pool->getUnchecked(entity) : nullptr;
    }

    /**
     * @brief Returns a read-only component assigned to an entity, or nullptr.
     *
     * @tparam T Component type.
     * @param entity Entity owning the component.
     * @return Pointer to the component, or nullptr when the entity is invalid
     * or does not own a component of type @p T.
     */
    template <typename T> const T* tryGet(Entity entity) const {
        if (!valid(entity) || !componentBitSet(entity, Detail::componentTypeId<T>())) {
            return nullptr;
        }
        const auto* pool = findPool<T>();
        return pool != nullptr && pool->has(entity) ? &pool->getUnchecked(entity) : nullptr;
    }

    /**
     * @brief Invokes a function for entities matching a component set.
     *
     * When component types are provided, iteration uses the dense entity list
     * of the smallest component pool and checks membership in the remaining
     * cached pools. With an empty component pack, the function is invoked once
     * for every live entity.
     *
     * Callback signatures:
     * @code
     * void(Entity);
     * void(Entity, Components&...);
     * @endcode
     *
     * @tparam Components Required component types.
     * @tparam Func Callable type.
     * @param func Function invoked for each matching entity.
     *
     */
    template <typename... Components, typename Func> void view(Func&& func) {
        ViewIterationGuard guard{*this};
        if constexpr (sizeof...(Components) == 0) {
            for (const Entity entity : m_entities) {
                std::invoke(func, entity);
            }
        } else {
            const auto pools = std::tuple{findPool<Components>()...};
            if (!allPoolsExist(pools)) {
                return;
            }

            forEachSmallestPool(pools, std::forward<Func>(func));
        }
    }

    /**
     * @brief Invokes a function for entities matching a component set.
     *
     * This overload permits read-only systems, such as scene serialization,
     * to iterate a const registry. Component arguments passed to the callback
     * are const references.
     */
    template <typename... Components, typename Func> void view(Func&& func) const {
        if constexpr (sizeof...(Components) == 0) {
            for (const Entity entity : m_entities) {
                std::invoke(func, entity);
            }
        } else {
            const auto pools = std::tuple{findPool<Components>()...};
            if (!allPoolsExist(pools)) {
                return;
            }

            forEachSmallestPool(pools, std::forward<Func>(func));
        }
    }

  private:
    template <bool Deduplicate, typename T, typename Func>
    void forEachComponentChangedSinceImpl(const std::uint64_t revision, Func&& func) const {
        const std::size_t type = Detail::componentTypeId<T>();
        const ComponentChangeLog* log =
            type < m_componentChangeLogs.size() ? &m_componentChangeLogs[type] : nullptr;
        if (log != nullptr && !log->records.empty() && revision >= log->firstRevision - 1) {
            const auto& records = log->records;
            if (revision >= records.back().revision)
                return;
            // Component revisions are consecutive, so jump directly to
            // the first unseen record instead of scanning the old prefix.
            const auto first = static_cast<std::size_t>(revision - log->firstRevision + 1);
            if constexpr (Deduplicate) {
                ChangeVisitScratch& scratch = changeVisitScratch();
                const std::uint32_t token = beginChangeVisit(scratch);
                for (std::size_t index = first; index < records.size(); ++index) {
                    const Entity entity = records[index].entity;
                    if (firstChangeVisit(scratch, token, entity))
                        std::invoke(func, entity);
                }
            } else {
                for (std::size_t index = first; index < records.size(); ++index) {
                    std::invoke(func, records[index].entity);
                }
            }
            return;
        }
        if (const auto* pool = findPool<T>(); pool != nullptr) {
            pool->forEachChangedSince(revision, std::forward<Func>(func));
        }
    }

    template <typename T> [[nodiscard]] static consteval bool isRenderTopologyComponent() {
        return std::is_same_v<T, MeshRendererComponent> || std::is_same_v<T, TerrainGrassComponent> ||
               std::is_same_v<T, RigidbodyComponent>;
    }

    template <typename T> void markRenderTopologyChangedBy() noexcept {
        ++m_renderTopologyRevision;
        if constexpr (!std::is_same_v<T, MeshRendererComponent> && !std::is_same_v<T, RigidbodyComponent>)
            ++m_unattributedRenderTopologyRevision;
    }

    template <typename T> [[nodiscard]] bool changesRenderTopology(const Entity entity) const {
        if constexpr (std::is_same_v<T, Transform>) {
            return has<MeshRendererComponent>(entity) || has<TerrainGrassComponent>(entity);
        } else if constexpr (std::is_same_v<T, RigidbodyComponent>) {
            return has<Transform>(entity) && has<MeshRendererComponent>(entity);
        } else if constexpr (isRenderTopologyComponent<T>()) {
            return has<Transform>(entity);
        } else {
            return false;
        }
    }

    struct RenderTopologyState final {
        const void* mesh{};
        std::size_t instanceCount{};
        std::size_t chunkCount{};
        std::uint64_t pipeline{};
        std::uint32_t batch{};
        bool castShadow{};
        bool materialOverride{};
        bool glass{};
        bool twoSided{};
        std::uint8_t alphaMode{};
        std::uint8_t shadowCacheMode{};
        std::uint8_t rigidbodyType{};

        [[nodiscard]] bool operator==(const RenderTopologyState&) const = default;
    };

    template <typename T> [[nodiscard]] static RenderTopologyState renderTopologyState(const T&) noexcept {
        return {};
    }

    [[nodiscard]] static RenderTopologyState renderTopologyState(const MeshRendererComponent& renderer) noexcept {
        return {
            .mesh = renderer.mesh.resource().get(),
            .pipeline = renderer.material.shaderProgram ^ (static_cast<std::uint64_t>(renderer.material.shader) << 48U),
            .batch = renderer.cullingBatch,
            .castShadow = renderer.castShadow,
            .materialOverride = renderer.materialOverride,
            // Glass draws from its own program slot, so toggling transmission
            // moves the renderable to another culling bin.
            .glass = renderer.materialOverride && usesGlass(renderer.material.pbr),
            .twoSided = renderer.materialOverride && renderer.material.pbr.doubleSided,
            .alphaMode = renderer.materialOverride ? static_cast<std::uint8_t>(renderer.material.pbr.alphaMode)
                                                   : std::uint8_t{0},
            .shadowCacheMode = static_cast<std::uint8_t>(renderer.shadowCacheMode),
        };
    }

    [[nodiscard]] static RenderTopologyState renderTopologyState(const RigidbodyComponent& body) noexcept {
        return {.rigidbodyType = static_cast<std::uint8_t>(body.type)};
    }

    [[nodiscard]] static RenderTopologyState renderTopologyState(const TerrainGrassComponent& grass) noexcept {
        return {
            .mesh = grass.mesh.get(),
            .instanceCount = grass.instances.size(),
            .chunkCount = grass.chunks.size(),
            .castShadow = grass.castShadow,
            .twoSided = grass.material.doubleSided,
            .alphaMode = static_cast<std::uint8_t>(grass.material.alphaMode),
        };
    }

    class ViewIterationGuard {
      public:
        explicit ViewIterationGuard(Registry& registry) noexcept : registry_(registry) {
            ++registry_.m_mutableViewDepth;
        }

        ~ViewIterationGuard() {
            --registry_.m_mutableViewDepth;
        }

      private:
        Registry& registry_;
    };

    void ensureStructuralMutationAllowed() const {
        if (m_mutableViewDepth != 0) {
            throw std::logic_error("Cannot change ECS structure while iterating a mutable Registry view");
        }
    }

    template <typename T> void bumpComponentRevision(const Entity entity) {
        const auto revision = bumpComponentRevision(Detail::componentTypeId<T>(), entity);
        // Keep current-state tracking alongside the sparse set, rather
        // than in a node-based Entity -> revision hash table.
        if (auto* pool = findPool<T>(); pool != nullptr && pool->has(entity)) {
            pool->setChangeRevision(entity, revision);
        }
    }

    [[nodiscard]] std::uint64_t bumpComponentRevision(const std::size_t type, const Entity entity) {
        if (m_componentRevisions.size() <= type) {
            m_componentRevisions.resize(type + 1);
        }
        if (m_componentChangeLogs.size() <= type) {
            m_componentChangeLogs.resize(type + 1);
        }
        const auto revision = ++m_componentRevisions[type];
        ComponentChangeLog& log = m_componentChangeLogs[type];
        log.records.push_back({entity, revision});
        if (log.records.size() > MaxComponentChangeLogSize)
            log.records.pop_front();
        log.firstRevision = log.records.front().revision;
        return revision;
    }

    template <typename Pools> [[nodiscard]] static bool allPoolsExist(const Pools& pools) {
        return std::apply([](auto*... pool) { return ((pool != nullptr) && ...); }, pools);
    }

    template <std::size_t Index = 0, typename Pools, typename Func>
    static void forEachPoolAt(std::size_t targetIndex, const Pools& pools, Func&& func) {
        if constexpr (Index < std::tuple_size_v<Pools>) {
            if (targetIndex == Index) {
                std::forward<Func>(func)(*std::get<Index>(pools));
                return;
            }
            forEachPoolAt<Index + 1>(targetIndex, pools, std::forward<Func>(func));
        }
    }

    template <typename Pools, typename Func> static void forEachSmallestPool(const Pools& pools, Func&& func) {
        std::size_t smallestIndex = 0;
        std::size_t smallestSize = std::get<0>(pools)->size();

        std::apply(
            [&](auto*... pool) {
                std::size_t index = 0;
                ((pool->size() < smallestSize ? (smallestSize = pool->size(), smallestIndex = index) : 0, ++index),
                 ...);
            },
            pools);

        forEachPoolAt(smallestIndex, pools, [&](const auto& drivingPool) {
            for (const Entity entity : drivingPool.entities()) {
                if (std::apply([entity](auto*... pool) { return (pool->has(entity) && ...); }, pools)) {
                    std::apply([&](auto*... pool) { std::invoke(func, entity, pool->getUnchecked(entity)...); }, pools);
                }
            }
        });
    }

    /**
     * @brief Number of 64-bit words needed for @p typeCount component bits.
     */
    [[nodiscard]] static constexpr std::size_t componentMaskWords(std::size_t typeCount) noexcept {
        return (typeCount + 63U) / 64U;
    }

    /**
     * @brief Ensures every entity row can address component type bits.
     *
     * Growing the word count changes the row stride, so existing rows are
     * re-laid-out once. This happens only when a previously unseen component
     * type is first used, never on per-entity operations.
     */
    void ensureComponentMaskLayout(std::size_t typeCount) {
        const std::size_t entityCapacity = m_entityPositions.size();
        const std::size_t requiredWords = componentMaskWords(typeCount);
        const std::size_t requiredSize = entityCapacity * requiredWords;
        if (m_componentMaskWords >= requiredWords && m_componentMasks.size() >= requiredSize) {
            return;
        }

        const std::size_t words = std::max(requiredWords, m_componentMaskWords);
        std::vector<std::uint64_t> masks(entityCapacity * words, 0);
        if (m_componentMaskWords != 0) {
            const std::size_t entityCount = std::min(entityCapacity, m_componentMasks.size() / m_componentMaskWords);
            for (std::size_t entity = 0; entity < entityCount; ++entity) {
                const auto* source = m_componentMasks.data() + entity * m_componentMaskWords;
                std::copy_n(source, m_componentMaskWords, masks.data() + entity * words);
            }
        }
        m_componentMasks = std::move(masks);
        m_componentMaskWords = words;
    }

    void setComponentBit(Entity entity, std::size_t type) noexcept {
        const std::size_t word = type >> 6U;
        assert(word < m_componentMaskWords);
        m_componentMasks[static_cast<std::size_t>(entityIndex(entity)) * m_componentMaskWords + word] |=
            std::uint64_t{1} << (type & 63U);
    }

    void clearComponentBit(Entity entity, std::size_t type) noexcept {
        const std::size_t word = type >> 6U;
        if (word >= m_componentMaskWords) {
            return;
        }
        m_componentMasks[static_cast<std::size_t>(entityIndex(entity)) * m_componentMaskWords + word] &=
            ~(std::uint64_t{1} << (type & 63U));
    }

    [[nodiscard]] bool componentBitSet(Entity entity, std::size_t type) const noexcept {
        const std::size_t word = type >> 6U;
        if (word >= m_componentMaskWords) {
            return false;
        }
        const std::size_t offset = static_cast<std::size_t>(entityIndex(entity)) * m_componentMaskWords + word;
        if (offset >= m_componentMasks.size()) {
            return false;
        }
        return (m_componentMasks[offset] & (std::uint64_t{1} << (type & 63U))) != 0;
    }

    /**
     * @brief Per-thread dedup state for the recent-change log.
     *
     * The log records one entry per mutation, so a component edited several
     * times in a frame appears repeatedly. A generation stamp per entity slot
     * removes those duplicates without allocating inside the observer.
     */
    struct ChangeVisitStamp final {
        Entity entity{NullEntity};
        std::uint32_t token{0};
    };

    struct ChangeVisitScratch final {
        std::vector<ChangeVisitStamp> stamps;
        std::uint32_t token{0};
    };

    [[nodiscard]] static ChangeVisitScratch& changeVisitScratch() {
        static thread_local ChangeVisitScratch scratch;
        return scratch;
    }

    [[nodiscard]] static std::uint32_t beginChangeVisit(ChangeVisitScratch& scratch) noexcept {
        if (++scratch.token == 0) {
            // After a wrap, old stamps could look current. Clearing is a
            // one-off pass every ~4 billion visits.
            for (ChangeVisitStamp& stamp : scratch.stamps) {
                stamp.token = 0;
            }
            scratch.token = 1;
        }
        return scratch.token;
    }

    [[nodiscard]] static bool firstChangeVisit(ChangeVisitScratch& scratch, const std::uint32_t token,
                                               const Entity entity) {
        const std::size_t index = entityIndex(entity);
        if (scratch.stamps.size() <= index) {
            scratch.stamps.resize(index + 1);
        }
        ChangeVisitStamp& stamp = scratch.stamps[index];
        if (stamp.token == token && stamp.entity == entity) {
            return false;
        }
        stamp.token = token;
        stamp.entity = entity;
        return true;
    }

    /**
     * @brief Returns the pool for a component type, creating it when needed.
     *
     * @tparam T Component type.
     * @return Reference to the component pool.
     */
    template <typename T> ComponentPool<T>& getOrCreatePool() {
        const std::size_t type = Detail::componentTypeId<T>();
        ensureComponentMaskLayout(type + 1);
        if (m_componentPools.size() <= type) {
            m_componentPools.resize(type + 1);
        }
        if (m_componentPools[type] == nullptr) {
            m_componentPools[type] = std::make_unique<ComponentPool<T>>();
        }
        return static_cast<ComponentPool<T>&>(*m_componentPools[type]);
    }

    /**
     * @brief Finds a mutable component pool.
     *
     * @tparam T Component type.
     * @return Pointer to the pool, or nullptr if it has not been created.
     */
    template <typename T> ComponentPool<T>* findPool() {
        const std::size_t type = Detail::componentTypeId<T>();
        return type < m_componentPools.size() && m_componentPools[type]
                   ? static_cast<ComponentPool<T>*>(m_componentPools[type].get())
                   : nullptr;
    }

    /**
     * @brief Finds a read-only component pool.
     *
     * @tparam T Component type.
     * @return Pointer to the pool, or nullptr if it has not been created.
     */
    template <typename T> const ComponentPool<T>* findPool() const {
        const std::size_t type = Detail::componentTypeId<T>();
        return type < m_componentPools.size() && m_componentPools[type]
                   ? static_cast<const ComponentPool<T>*>(m_componentPools[type].get())
                   : nullptr;
    }

    /**
     * @brief Identifier that will be assigned to the next created entity.
     */
    std::uint32_t m_nextEntity = 1;

    /** Generation counters prevent stale handles becoming valid after reuse. */
    std::vector<std::uint32_t> m_generations{0};

    /** Reusable sparse-set indices released by destroy(). */
    std::vector<std::uint32_t> m_freeEntities;

    static constexpr std::uint32_t InvalidEntityIndex = std::numeric_limits<std::uint32_t>::max();

    /** Dense live-entity list and sparse index for O(1) validation/removal. */
    std::vector<Entity> m_entities;
    std::vector<std::uint32_t> m_entityPositions{InvalidEntityIndex};

    /**
     * Per-entity component bitmasks: one row of m_componentMaskWords 64-bit
     * words per entity slot, addressed by component type id.
     */
    std::vector<std::uint64_t> m_componentMasks;
    std::size_t m_componentMaskWords = 0;

    /**
     * @brief Type-erased component pools indexed by component type id.
     *
     * Entries are null until the component type is used. A dense vector
     * replaces the former std::type_index hash lookup in every ECS call.
     */
    std::vector<std::unique_ptr<IComponentPool>> m_componentPools;

    std::vector<std::uint64_t> m_componentRevisions;
    struct ComponentChange {
        Entity entity{NullEntity};
        std::uint64_t revision{0};
    };
    struct ComponentChangeLog {
        std::uint64_t firstRevision{0};
        std::deque<ComponentChange> records;
    };
    static constexpr std::size_t MaxComponentChangeLogSize = 4096;
    std::vector<ComponentChangeLog> m_componentChangeLogs;

    std::uint64_t m_mutationRevision = 0;
    std::uint64_t m_structuralRevision = 0;
    std::uint64_t m_renderTopologyRevision = 0;
    std::uint64_t m_unattributedRenderTopologyRevision = 0;
    std::uint32_t m_mutableViewDepth = 0;

    static std::uint64_t allocateInstanceId() noexcept {
        static std::atomic<std::uint64_t> next{1};
        return next.fetch_add(1, std::memory_order_relaxed);
    }

    std::uint64_t m_instanceId = allocateInstanceId();
};
} // namespace Engine
