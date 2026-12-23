#pragma once

#include "Engine/Core/Camera.h"
#include "Engine/ECS/Actor.h"
#include "Engine/ECS/Components/CameraComponent.h"
#include "Engine/ECS/Components/ParticleEmitterComponent.h"
#include "Engine/ECS/Components/FlipbookEmitterComponent.h"
#include "Engine/ECS/Components/TerrainComponent.h"
#include "Engine/ECS/Components/WaterBodyComponent.h"
#include "Engine/ECS/Components/WaterShapeComponent.h"
#include "Engine/ECS/GameObject.h"
#include "Engine/ECS/Registry.h"
#include "Engine/Math/AABB.h"
#include "Engine/Physics/PhysicsSystem.h"
#include "Engine/Renderer/Geometry/Mesh.h"
#include "Engine/Renderer/Materials/PBRMaterial.h"
#include "Engine/Renderer/RenderConfig.h"
#include "Engine/Scene/Components/IdentityComponents.h"
#include "Engine/Scene/Components/LightComponent.h"
#include "Engine/Scene/Prefab.h"
#include "Engine/Scene/TransformSystem.h"
#include "Engine/UI/Canvas.h"
#include "Engine/UI/Interface.h"
#include "Engine/UI/Vulkan/UIFontAtlas.h"

#include <algorithm>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Engine {
namespace Destruction {
struct SceneAccess;
}
namespace AI {
struct SceneAccess;
}
namespace Effects {
struct SceneAccess;
}
namespace TerrainStreaming {
struct SceneAccess;
}
struct TerrainTileComponent;
class SceneSerializer;
}

namespace Engine::Assets {
class Content;
}

namespace Engine {
class Renderer;
class ScriptSystem;
class ScriptModuleManager;
class PluginManager;
class PhysicsSystem;
class SceneEditor;
class SceneView;
class Application;

// Runtime scene data. Content creation belongs to ScenePresets (or to the
// application), rather than to this data container.
class Scene {
  public:
    Scene();
    /** Releases destruction bookkeeping kept for this scene. */
    ~Scene();
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;

    /** Asset-root-relative equirectangular HDR/EXR used for global IBL. */
    [[nodiscard]] const std::filesystem::path& environmentEquirectangular() const noexcept {
        return environmentEquirectangular_;
    }
    /**
     * The scene's GI choice, saved next to the scene file. Empty for scenes
     * that never chose one; the renderer then keeps its configured default.
     */
    [[nodiscard]] const std::optional<GlobalIlluminationSettings>& globalIllumination() const noexcept {
        return globalIllumination_;
    }
    void setGlobalIllumination(std::optional<GlobalIlluminationSettings> settings) noexcept {
        globalIllumination_ = settings;
    }
    /** Exposure, grading and lens settings, saved next to the scene file. */
    [[nodiscard]] const std::optional<PostProcessSettings>& postProcess() const noexcept {
        return postProcess_;
    }
    void setPostProcess(std::optional<PostProcessSettings> settings) noexcept {
        postProcess_ = settings;
    }
    /** Runtime optical sight (see ScopeOverlay). Not saved with the scene. */
    [[nodiscard]] const ScopeOverlay& scope() const noexcept {
        return scope_;
    }
    void setScope(const ScopeOverlay& scope) noexcept {
        scope_ = scope;
    }
    /** Screen-space reflections and rain wetness, saved next to the scene file. */
    [[nodiscard]] const std::optional<SurfaceSettings>& surface() const noexcept {
        return surface_;
    }
    void setSurface(std::optional<SurfaceSettings> settings) noexcept {
        surface_ = settings;
    }
    /** Volumetric fog, saved next to the scene file. */
    [[nodiscard]] const std::optional<FogSettings>& fog() const noexcept {
        return fog_;
    }
    void setFog(std::optional<FogSettings> settings) noexcept {
        fog_ = settings;
    }
    void setEnvironmentEquirectangular(std::filesystem::path path) {
        environmentEquirectangular_ = std::move(path).lexically_normal();
    }

    /**
     * Advanced component-oriented creation API.
     *
     * Prefer createActor() for gameplay code. This overload is retained
     * for engine and editor code that needs a GameObject's component API.
     */
    [[nodiscard]] GameObject& create(std::string name) {
        if (name.empty()) {
            throw std::invalid_argument("Scene object name cannot be empty");
        }
        const std::string baseName = name;
        std::size_t suffix = 2;
        while (find(name) != nullptr) {
            name = baseName + " " + std::to_string(suffix++);
        }

        auto object = std::unique_ptr<GameObject>(new GameObject(registry_, name));
        object->spawn();
        GameObject& result = *object;
        registry_.add<NameComponent>(result.entity(), NameComponent{.value = name});
        registry_.add<UUIDComponent>(result.entity(), UUIDComponent{.value = createUUID()});
        names_[result.name()] = result.objectId();
        objects_.push_back(std::move(object));
        indexObject(result);
        return result;
    }

    /**
     * Advanced component-oriented creation API.
     *
     * New game code should prefer createActor() and the other Actor-returning
     * factories below.  This remains available for editor and engine code
     * that needs direct component access.
     */
    [[nodiscard]] GameObject& createGameObject(std::string name) {
        return create(std::move(name));
    }

    /** High-level actor creation without exposing the ECS entity handle. */
    [[nodiscard]] Actor createActor(std::string name) {
        auto& object = create(std::move(name));
        return Actor{*this, object.objectId()};
    }

    /** Creates a new actor and immediately attaches it below @p parent. */
    [[nodiscard]] Actor createChild(const Actor& parent, std::string name) {
        if (parent.scene_ != this || !parent.valid()) {
            throw std::invalid_argument("Parent actor must belong to this Scene");
        }
        Actor child = createActor(std::move(name));
        setParent(child, parent, ParentMode::KeepLocal);
        return child;
    }

    /** Duplicates an actor without exposing its ECS entity identifier. */
    [[nodiscard]] Actor duplicate(const Actor& actor) {
        if (actor.scene_ != this || !actor.valid()) {
            return {};
        }
        auto& object = duplicate(actor.object().entity());
        return Actor{*this, object.objectId()};
    }

    /** Creates a copy of an existing object with a fresh name and UUID. */
    [[nodiscard]] GameObject& duplicate(const Entity entity) {
        GameObject* source = findByEntity(entity);
        if (source == nullptr) {
            throw std::out_of_range("Scene entity is not a GameObject");
        }

        std::string name = source->name();
        if (registry_.has<NameComponent>(entity)) {
            name = registry_.get<NameComponent>(entity).value;
        }
        const std::string baseName = name;
        std::size_t suffix = 2;
        while (find(name) != nullptr) {
            name = baseName + " " + std::to_string(suffix++);
        }

        auto object = std::make_unique<GameObject>(source->clone());
        object->setName(name);
        const Entity copiedEntity = object->entity();
        registry_.modify<NameComponent>(copiedEntity, [&](auto& value) { value.value = name; });
        registry_.modify<UUIDComponent>(copiedEntity, [&](auto& value) { value.value = createUUID(); });
        names_[name] = object->objectId();
        objects_.push_back(std::move(object));
        GameObject& result = *objects_.back();
        indexObject(result);
        return result;
    }

    /** Creates a renderable actor from an already-loaded mesh. */
    [[nodiscard]] Actor createMesh(std::string name, std::shared_ptr<const Mesh> mesh,
                                   const PBRMaterial& material = {});

    /** Loads a model through Content and creates an actor in one operation. */
    [[nodiscard]] Actor createModel(std::string name, const std::filesystem::path& path,
                                    const Assets::Content& content);

    /** Loads a model using the Content service attached to this scene. */
    [[nodiscard]] Actor createModel(std::string name, const std::filesystem::path& path);

    /** Loads a model prefab and instantiates it in one operation. */
    [[nodiscard]] Actor createPrefab(std::string name, std::filesystem::path path, const PBRMaterial& material = {});

    [[nodiscard]] Actor createCube(std::string name, const PBRMaterial& material = {});

    [[nodiscard]] Actor createPrefab(std::string name, const Prefab& prefab);

    /** Creates a checkerboard terrain backed by an editable heightmap. */
    [[nodiscard]] Actor createTerrain(std::string name, TerrainComponent terrain = {});

    /**
     * Creates one streamed terrain tile (see TerrainStreaming): a static, runtime-only mesh entity.
     * `collisionMesh` may be null (no collider); it is a separate, coarser mesh than the rendered one.
     */
    [[nodiscard]] Actor createTerrainTile(std::string name, std::shared_ptr<const Mesh> mesh,
                                          std::shared_ptr<const Mesh> collisionMesh, const Vec3& position,
                                          const TerrainTileComponent& tile, bool castShadow = true);

    /**
     * Streaming support: a runtime-only box prop (a building) sharing `mesh` with its siblings.
     * `size` scales the unit mesh; `withCollider` adds a matching box collider.
     */
    [[nodiscard]] Actor createTerrainProp(std::string name, std::shared_ptr<const Mesh> mesh, const Vec3& colour,
                                          const Vec3& position, float yawDegrees, const Vec3& size, bool withCollider,
                                          const TerrainTileComponent& tile);

    /** Streaming support: adds the box collider of a prop created without one. */
    void addTerrainPropCollider(const Actor& prop);

    /** Asset root of the attached Content service (empty when none is attached). */
    [[nodiscard]] std::filesystem::path assetRoot() const;
    /** Lets runtime systems (terrain streaming) resolve project-relative paths; the content must outlive the scene use. */
    void bindContent(Assets::Content& content) noexcept {
        content_ = &content;
    }

    /** Creates a water authoring archetype.  Water is an Entity/GameObject,
     * never a second runtime object model. */
    [[nodiscard]] Actor createWaterBody(WaterBodyType type, std::string name = "Water");
    [[nodiscard]] Actor createOcean(std::string name = "Ocean") {
        return createWaterBody(WaterBodyType::Ocean, std::move(name));
    }
    [[nodiscard]] Actor createLake(std::string name = "Lake") {
        return createWaterBody(WaterBodyType::Lake, std::move(name));
    }
    [[nodiscard]] Actor createRiver(std::string name = "River") {
        return createWaterBody(WaterBodyType::River, std::move(name));
    }

    [[nodiscard]] Actor findActor(const std::string& name) noexcept {
        auto* object = find(name);
        return object == nullptr ? Actor{} : Actor{*this, object->objectId()};
    }

    /** Finds an actor by its stable runtime object identifier. */
    [[nodiscard]] Actor findActor(const ObjectId objectId) noexcept {
        return find(objectId) == nullptr ? Actor{} : Actor{*this, objectId};
    }

    /** Finds the first actor carrying @p tag, or returns an invalid Actor. */
    [[nodiscard]] Actor findByTag(const std::string_view tag) noexcept {
        for (const auto& object : objects_) {
            const Entity entity = object->entity();
            if (registry_.has<TagComponent>(entity) && registry_.get<TagComponent>(entity).value == tag) {
                return Actor{*this, object->objectId()};
            }
        }
        return {};
    }

    /** Returns all actors carrying @p tag in scene creation order. */
    [[nodiscard]] std::vector<Actor> findAllByTag(const std::string_view tag) noexcept {
        std::vector<Actor> actors;
        for (const auto& object : objects_) {
            const Entity entity = object->entity();
            if (registry_.has<TagComponent>(entity) && registry_.get<TagComponent>(entity).value == tag) {
                actors.push_back(Actor{*this, object->objectId()});
            }
        }
        return actors;
    }

    /** Returns the primary camera actor, or an invalid Actor when none is marked primary. */
    [[nodiscard]] Actor primaryCamera() noexcept;
    /** World-space camera shared by shooting and viewport diagnostics. */
    [[nodiscard]] std::optional<Camera> primaryViewCamera(float aspectOverride = 0.0F);

    /** Returns the enabled directional Main Light actor, or an invalid Actor when none is active. */
    [[nodiscard]] Actor activeDirectionalLight() noexcept;

    /** Returns this scene's gameplay-facing physics queries. */
    [[nodiscard]] Physics& physics() noexcept {
        return physics_;
    }
    [[nodiscard]] const Physics& physics() const noexcept {
        return physics_;
    }

    /** Creates a camera actor. */
    [[nodiscard]] Actor createCamera(std::string name, const CameraComponent& camera = {}) {
        auto& object = create(std::move(name));
        object.addCamera(camera);
        return Actor{*this, object.objectId()};
    }

    /** Creates a light actor. */
    [[nodiscard]] Actor createLight(std::string name, const LightComponent& light = {}) {
        auto& object = create(std::move(name));
        object.addLight(light);
        if (light.type == LightType::Directional && light.mainLight) {
            setActiveDirectionalLight(object.entity());
        }
        return Actor{*this, object.objectId()};
    }

    /** Compatibility spelling; use createCamera(). */
    [[nodiscard]] Actor createCameraActor(std::string name, const CameraComponent& camera = {}) {
        return createCamera(std::move(name), camera);
    }

    /** Compatibility spelling; use createLight(). */
    [[nodiscard]] Actor createLightActor(std::string name, const LightComponent& light = {}) {
        return createLight(std::move(name), light);
    }

    /** Renames an actor while keeping name lookup consistent. */
    void rename(const Actor& actor, std::string name) {
        if (actor.scene_ != this || !actor.valid()) {
            return;
        }
        rename(actor.object().entity(), std::move(name));
    }

    /** Renames an editor entity while keeping object and name lookup state consistent. */
    void rename(const Entity entity, std::string name) {
        auto* object = findByEntity(entity);
        if (object == nullptr) {
            throw std::out_of_range("Scene entity is not a GameObject");
        }
        if (name.empty()) {
            throw std::invalid_argument("Scene object name cannot be empty");
        }
        if (auto* existing = find(name); existing != nullptr && existing != object) {
            throw std::invalid_argument("Scene object name is already in use: " + name);
        }
        names_.erase(object->name());
        object->setName(std::move(name));
        registry_.modify<NameComponent>(object->entity(), [&](auto& component) { component.value = object->name(); });
        names_[object->name()] = object->objectId();
    }

    /** Destroys an actor through the high-level runtime API. */
    void destroy(const Actor& actor) {
        if (actor.scene_ != this || actor.objectId_ == NullObjectId) {
            return;
        }
        if (auto* object = find(actor.objectId_)) {
            destroy(object->entity());
        }
    }

    /** Attaches @p child below @p parent, rejecting self-parenting and cycles. */
    void setParent(const Actor& child, const Actor& parent, ParentMode mode = ParentMode::KeepWorld);

    /** Removes @p child's parent link. */
    void clearParent(const Actor& child, ParentMode mode = ParentMode::KeepWorld);

    [[nodiscard]] Actor parentOf(const Actor& child) noexcept;

    [[nodiscard]] std::vector<Actor> childrenOf(const Actor& parent);

    /** Resolves local transforms and returns an actor's cached world matrix. */
    [[nodiscard]] const Mat4& worldMatrix(const Actor& actor) {
        if (actor.scene_ != this || !actor.valid()) {
            throw std::invalid_argument("Actor must be a live actor in this Scene");
        }
        return TransformSystem::worldMatrix(registry_, findEntity(actor.objectId_));
    }

    /** Updates the hierarchy's cached world transforms. */
    void updateTransforms() {
        TransformSystem::updateDirty(registry_);
    }

    /**
     * Makes @p entity the sole Main Light among directional lights. This
     * selection is independent of LightComponent::enabled, so secondary
     * directional lights may remain active for future renderer paths.
     */
    void setActiveDirectionalLight(const Entity entity) {
        if (!registry_.valid(entity) || !registry_.has<LightComponent>(entity) ||
            registry_.get<LightComponent>(entity).type != LightType::Directional) {
            throw std::invalid_argument("Active light must be a directional LightComponent");
        }
        registry_.view<LightComponent>([&](const Entity candidate, LightComponent& light) {
            if (light.type != LightType::Directional)
                return;
            const bool mainLight = candidate == entity;
            if (light.mainLight != mainLight) {
                light.mainLight = mainLight;
                registry_.markChanged<LightComponent>(candidate);
            }
        });
        directionalLight_ = NullObjectId;
        if (const auto* object = findByEntity(entity))
            directionalLight_ = object->objectId();
        directionalLightComponentRevision_ = registry_.componentRevision<LightComponent>();
        directionalLightStructuralRevision_ = registry_.structuralRevision();
    }

    /** High-level scene persistence helpers. */
    void save(const std::filesystem::path& path) const;

    void load(const std::filesystem::path& path);

    /** High-level editor facade; it does not expose the underlying Registry. */
    [[nodiscard]] SceneEditor editor() noexcept;

    /** Read-only scene facade for const callers. */
    [[nodiscard]] SceneView view() const noexcept;

    /** Finds a named object, or returns nullptr when it does not exist. */
    [[nodiscard]] GameObject* find(const std::string& name) noexcept {
        const auto it = names_.find(name); // NOLINT
        if (it == names_.end()) {
            return nullptr;
        }
        return find(it->second);
    }

    /** Finds an object by its stable object identifier. */
    [[nodiscard]] GameObject* find(const ObjectId objectId) const noexcept {
        const auto it = objectById_.find(objectId);
        return it == objectById_.end() ? nullptr : it->second;
    }

    [[nodiscard]] Entity findEntity(const ObjectId objectId) const noexcept {
        const auto it = entityByObjectId_.find(objectId);
        return it == entityByObjectId_.end() ? NullEntity : it->second;
    }

    /** Finds the high-level object represented by an ECS entity. */
    [[nodiscard]] GameObject* findByEntity(const Entity entity) noexcept {
        const auto it = objectByEntity_.find(entity);
        return it == objectByEntity_.end() ? nullptr : it->second;
    }

    [[nodiscard]] const GameObject* findByEntity(const Entity entity) const noexcept {
        const auto it = objectByEntity_.find(entity);
        return it == objectByEntity_.end() ? nullptr : it->second;
    }

    /** Returns a high-level object for editor/runtime code. */
    [[nodiscard]] GameObject& edit(const Entity entity) {
        auto* object = findByEntity(entity);
        if (object == nullptr) {
            throw std::out_of_range("Scene entity is not a GameObject");
        }
        return *object;
    }

    [[nodiscard]] const GameObject& edit(const Entity entity) const {
        const auto* object = findByEntity(entity);
        if (object == nullptr) {
            throw std::out_of_range("Scene entity is not a GameObject");
        }
        return *object;
    }

    [[nodiscard]] bool valid(const Entity entity) const noexcept {
        return findByEntity(entity) != nullptr;
    }

    /**
     * Returns whether the scene has a camera that can drive the game view.
     *
     * A primary camera must also have a Transform and supported,
     * perspective settings.  The renderer can fall back safely when this
     * is false, while editor UI can expose the scene-authoring problem.
     */
    [[nodiscard]] bool hasUsablePrimaryCamera() const {
        bool found = false;
        registry_.view<CameraComponent, Transform>([&](const Entity, const CameraComponent& camera, const Transform&) {
            found = found || (camera.primary && camera.isPerspective() && camera.isValid());
        });
        return found;
    }

    void destroy(const Entity entity) {
        GameObject* target = findByEntity(entity);
        if (target == nullptr)
            return;
        // A parent owns the lifetime of its descendants. Work on a copy as
        // destroy() erases entries from objects_.
        const ObjectId objectId = target->objectId();
        for (const Actor& child : childrenOf(Actor{*this, objectId})) {
            destroy(child);
        }

        // Recursive destruction can reallocate objects_, invalidating iterators
        // but not the heap-owned GameObject these maps are keyed by.
        GameObject* ownerObject = find(objectId);
        if (ownerObject == nullptr)
            return;
        const auto slotIt = objectSlot_.find(ownerObject);
        if (slotIt == objectSlot_.end())
            return;
        const std::size_t slot = slotIt->second;

        names_.erase(ownerObject->name()); // NOLINT
        unindexObject(*ownerObject);
        // Destroy the ECS entity before removing its owning wrapper. Merely
        // detaching it would make it disappear from the hierarchy while the
        // renderer could still find and draw the live registry entity.
        ownerObject->destroy(); // NOLINT
        // Swap-and-pop keeps removal O(1). The moved element's slot is
        // repaired before the vector shrinks, so objectSlot_ never points past
        // the end. Moving the last element into its own slot is skipped to
        // avoid self-move-assignment.
        const std::size_t last = objects_.size() - 1;
        if (slot != last) {
            objects_[slot] = std::move(objects_.back());
            objectSlot_[objects_[slot].get()] = slot;
        }
        objects_.pop_back();
    }

    [[nodiscard]] std::uint64_t renderTopologyRevision() const noexcept {
        return registry_.renderTopologyRevision();
    }

    /** One rewritten range of a MeshGeometryUpload. */
    struct MeshGeometryRange final {
        std::uint32_t firstVertex{};
        std::uint32_t vertexCount{};
        /** Mesh-space bounds of what the range held before (geometry that disappeared). */
        std::optional<AABB> previousBounds;
    };
    /** A range of a mesh's vertices rewritten in place (see requestMeshGeometryUpload). */
    struct MeshGeometryUpload final {
        Entity entity{NullEntity};
        /** Covers every part: what is uploaded. */
        std::uint32_t firstVertex{};
        std::uint32_t vertexCount{};
        /**
         * The individual requests merged into the range (may be far apart):
         * what actually changed, for shadow-cache invalidation.
         */
        std::vector<MeshGeometryRange> parts;
    };

    /**
     * Queues an in-place rewrite of `entity`'s mesh vertices for the renderer.
     * The vertex count and index buffer must be unchanged (fixed-capacity
     * geometry such as carved destruction meshes); the renderer uploads only
     * the given range instead of rebuilding the scene's GPU tables.
     * Requests for the same entity within a frame merge into one upload; the
     * shadow cache is refreshed only over the requested parts.
     * `previousBounds` (mesh space): where geometry the rewrite removes was,
     * when the new vertices no longer cover it (collapsed triangles).
     */
    void requestMeshGeometryUpload(const Entity entity, const std::uint32_t firstVertex = 0,
                                   const std::uint32_t vertexCount = std::numeric_limits<std::uint32_t>::max(),
                                   const std::optional<AABB>& previousBounds = std::nullopt) {
        const MeshGeometryRange part{firstVertex, vertexCount, previousBounds};
        for (MeshGeometryUpload& pending : pendingMeshGeometryUploads_) {
            if (pending.entity != entity)
                continue;
            const std::uint64_t end =
                std::max<std::uint64_t>(std::uint64_t{pending.firstVertex} + pending.vertexCount,
                                        std::uint64_t{firstVertex} + vertexCount);
            pending.firstVertex = std::min(pending.firstVertex, firstVertex);
            pending.vertexCount = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(end - pending.firstVertex, std::numeric_limits<std::uint32_t>::max()));
            pending.parts.push_back(part);
            return;
        }
        pendingMeshGeometryUploads_.push_back({entity, firstVertex, vertexCount, {part}});
    }
    /**
     * Queues a one-off puff of particles (impact dust) for the renderer's
     * effects particle system. Bounded: past a few hundred unconsumed bursts
     * (no renderer, e.g. a dedicated server or a test) new ones are dropped.
     */
    void emitParticleBurst(const Particles::ParticleBurst& burst) {
        constexpr std::size_t MaxPendingBursts = 256;
        if (pendingParticleBursts_.size() < MaxPendingBursts && burst.count != 0)
            pendingParticleBursts_.push_back(burst);
    }
    /** Renderer side: the bursts queued by emitParticleBurst() since the last call. */
    [[nodiscard]] std::vector<Particles::ParticleBurst> takeParticleBursts() noexcept {
        return std::exchange(pendingParticleBursts_, {});
    }
    [[nodiscard]] std::size_t pendingParticleBurstCount() const noexcept {
        return pendingParticleBursts_.size();
    }

    /** Renderer side: the ranges queued by requestMeshGeometryUpload() since the last call. */
    [[nodiscard]] std::vector<MeshGeometryUpload> takeMeshGeometryUploads() noexcept {
        return std::exchange(pendingMeshGeometryUploads_, {});
    }

    [[nodiscard]] std::uint64_t structuralRevision() const noexcept {
        return registry_.structuralRevision();
    }

    /** Monotonic revision advanced by every explicit ECS mutation. */
    [[nodiscard]] std::uint64_t mutationRevision() const noexcept {
        return registry_.mutationRevision();
    }
    /** Revision of one component type; changes when any instance is added, removed or edited. */
    template <typename T> [[nodiscard]] std::uint64_t componentRevision() const noexcept {
        return registry_.componentRevision<T>();
    }

    template <typename Func> void eachObject(Func&& func) {
        for (const auto& object : objects_) {
            func(*object);
        }
    }

    template <typename Func> void eachObject(Func&& func) const {
        for (const auto& object : objects_) {
            func(*object);
        }
    }

    template <typename Func> void eachActor(Func&& func) {
        for (const auto& object : objects_) {
            func(Actor{*this, object->objectId()});
        }
    }

    /** Number of objects created through the high-level Scene API. */
    [[nodiscard]] std::size_t objectCount() const noexcept {
        return objects_.size();
    }

    [[nodiscard]] UI::Canvas& uiCanvas() noexcept {
        return canvas_;
    }
    [[nodiscard]] const UI::Canvas& uiCanvas() const noexcept {
        return canvas_;
    }
    [[nodiscard]] const UI::UIFontAtlas& uiFontAtlas() const noexcept {
        return fontAtlas_;
    }
    [[nodiscard]] UI::UIFontAtlas& uiFontAtlas() noexcept {
        return fontAtlas_;
    }
    [[nodiscard]] UI::Interface ui() noexcept {
        return UI::Interface{canvas_, fontAtlas_};
    }

    // Preset metadata can outlive a registry replacement performed by the
    // scene serializer. Resolve particle state from the current registry so
    // loading a non-particle scene cannot address an old entity id.
    [[nodiscard]] Entity particleEntity() const noexcept {
        if (particleEntity_ != NullEntity && (registry_.has<ParticleEmitterComponent>(particleEntity_) ||
                                              registry_.has<FlipbookEmitterComponent>(particleEntity_))) {
            return particleEntity_;
        }
        Entity found = NullEntity;
        registry_.view<FlipbookEmitterComponent>([&](const Entity entity, const FlipbookEmitterComponent&) {
            if (found == NullEntity) {
                found = entity;
            }
        });
        registry_.view<ParticleEmitterComponent>([&](const Entity entity, const ParticleEmitterComponent&) {
            if (found == NullEntity) {
                found = entity;
            }
        });
        return found;
    }

    [[nodiscard]] bool isParticleScene() const noexcept {
        return particleEntity() != NullEntity;
    }

    [[nodiscard]] const Particles::ParticleEmitter& particleEmitter() const noexcept {
        return particleEmitter_;
    }

  protected:
    /** Engine-only mesh creation primitive for scene presets. */
    [[nodiscard]] GameObject& createMeshObject(std::string name, std::shared_ptr<const Mesh> mesh,
                                               const PBRMaterial& material = {});

    // Scene subclasses are engine-owned content layers. They may assemble
    // entities directly; application code uses Actor instead.
    [[nodiscard]] Registry& registry() noexcept {
        return registry_;
    }
    [[nodiscard]] const Registry& registry() const noexcept {
        return registry_;
    }
    void setParticleEntity(const Entity entity) noexcept {
        particleEntity_ = entity;
    }

    void setParticleEmitter(const Particles::ParticleEmitter& emitter) noexcept {
        particleEmitter_ = emitter;
        particleScene_ = true;
    }

    void setFlipbookEmitter(const Particles::FlipbookEmitter& emitter) noexcept {
        particleEmitter_ = static_cast<Particles::ParticleEmitter>(emitter);
        particleScene_ = true;
    }

  private:
    std::vector<MeshGeometryUpload> pendingMeshGeometryUploads_;
    std::vector<Particles::ParticleBurst> pendingParticleBursts_;
    std::filesystem::path environmentEquirectangular_;
    std::optional<GlobalIlluminationSettings> globalIllumination_;
    std::optional<PostProcessSettings> postProcess_;
    ScopeOverlay scope_{};
    std::optional<SurfaceSettings> surface_;
    std::optional<FogSettings> fog_;
    friend class ScriptModuleManager;
    friend class PluginManager;
    friend class Application;
    friend class Actor;
    friend class SceneSerializer;
    friend class Renderer;
    friend class ScriptSystem;
    friend class Physics;
    friend class PhysicsSystem;
    friend struct Destruction::SceneAccess;
    friend struct AI::SceneAccess;
    friend struct Effects::SceneAccess;
    friend struct TerrainStreaming::SceneAccess;

    void rebuildObjectHandles();
    void indexObject(GameObject& object) {
        objectById_[object.objectId()] = &object;
        objectByEntity_[object.entity()] = &object;
        entityByObjectId_[object.objectId()] = object.entity();
        // Slot lookup keeps destroy() O(1); the vector is the storage of
        // record, so the index must be recorded whenever it grows.
        objectSlot_[&object] = objects_.size() - 1;
        if (registry_.has<UUIDComponent>(object.entity())) {
            entityByUuid_[registry_.get<UUIDComponent>(object.entity()).value] = object.entity();
        }
    }

    void unindexObject(const GameObject& object) {
        objectById_.erase(object.objectId());
        objectByEntity_.erase(object.entity());
        entityByObjectId_.erase(object.objectId());
        objectSlot_.erase(&object);
        if (registry_.has<UUIDComponent>(object.entity())) {
            entityByUuid_.erase(registry_.get<UUIDComponent>(object.entity()).value);
        }
    }

    void rebuildHierarchyIndex() const;

    /** Queues actor destruction while ScriptSystem is executing scripts. */
    [[nodiscard]] bool deferDestroyDuringScriptUpdate(const Actor& actor) {
        if (!deferringScriptDestruction_)
            return false;
        deferredDestroyedActors_.push_back(actor.objectId_);
        return true;
    }

    void beginScriptUpdateCommands() noexcept {
        deferringScriptDestruction_ = true;
    }

    void flushScriptUpdateCommands() {
        deferringScriptDestruction_ = false;
        auto destroyedActors = std::move(deferredDestroyedActors_);
        deferredDestroyedActors_.clear();
        for (const ObjectId objectId : destroyedActors) {
            destroy(Actor{*this, objectId});
        }
    }

    void setContent(Assets::Content& content) noexcept {
        content_ = &content;
    }

    void detachObjectHandles() noexcept {
        physics_.reset();
        primaryCamera_ = NullObjectId;
        directionalLight_ = NullObjectId;
        primaryCameraComponentRevision_ = std::numeric_limits<std::uint64_t>::max();
        primaryCameraStructuralRevision_ = std::numeric_limits<std::uint64_t>::max();
        directionalLightComponentRevision_ = std::numeric_limits<std::uint64_t>::max();
        directionalLightStructuralRevision_ = std::numeric_limits<std::uint64_t>::max();
        for (const auto& object : objects_) {
            object->detach();
        }
        objects_.clear();
        objectSlot_.clear();
        names_.clear();
        objectById_.clear();
        objectByEntity_.clear();
        entityByObjectId_.clear();
        entityByUuid_.clear();
        invalidateHierarchyIndex();
    }

    /**
     * Drops the parent -> children index. The revision watermarks must be
     * reset too: a reloaded registry (Play mode snapshot) can reach exactly
     * the same revisions, which left children() empty after the second Play.
     */
    void invalidateHierarchyIndex() const noexcept {
        childrenByParent_.clear();
        hierarchyComponentRevision_ = std::numeric_limits<std::uint64_t>::max();
        hierarchyStructuralRevision_ = std::numeric_limits<std::uint64_t>::max();
    }

    Registry registry_;
    Physics physics_;
    std::vector<std::unique_ptr<GameObject>> objects_;
    std::unordered_map<const GameObject*, std::size_t> objectSlot_;
    std::unordered_map<std::string, ObjectId> names_;
    std::unordered_map<ObjectId, GameObject*> objectById_;
    std::unordered_map<Entity, GameObject*> objectByEntity_;
    std::unordered_map<ObjectId, Entity> entityByObjectId_;
    std::unordered_map<UUID, Entity> entityByUuid_;
    mutable std::unordered_map<Entity, std::vector<Entity>> childrenByParent_;
    mutable std::uint64_t hierarchyComponentRevision_{std::numeric_limits<std::uint64_t>::max()};
    mutable std::uint64_t hierarchyStructuralRevision_{std::numeric_limits<std::uint64_t>::max()};
    UI::Canvas canvas_{UI::Canvas::Width{800}, UI::Canvas::Height{600}};
    UI::UIFontAtlas fontAtlas_;
    Particles::ParticleEmitter particleEmitter_{};
    Entity particleEntity_{NullEntity};
    Assets::Content* content_{};
    bool particleScene_ = false;
    bool deferringScriptDestruction_ = false;
    std::vector<ObjectId> deferredDestroyedActors_;
    mutable ObjectId primaryCamera_{NullObjectId};
    mutable std::uint64_t primaryCameraComponentRevision_{std::numeric_limits<std::uint64_t>::max()};
    mutable std::uint64_t primaryCameraStructuralRevision_{std::numeric_limits<std::uint64_t>::max()};
    mutable ObjectId directionalLight_{NullObjectId};
    mutable std::uint64_t directionalLightComponentRevision_{std::numeric_limits<std::uint64_t>::max()};
    mutable std::uint64_t directionalLightStructuralRevision_{std::numeric_limits<std::uint64_t>::max()};
};
} // namespace Engine

#include "Engine/Scene/SceneView.h"
