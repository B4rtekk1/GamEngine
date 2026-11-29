// Incremental render topology.
//
// A full topology sync (synchronizeSceneResources) rebuilds every renderable
// record, batch and per-instance buffer and waits for the frames in flight:
// O(scene) work plus a GPU stall for every spawned or destroyed mesh. That
// is fine for loading a scene and fatal for a dynamic one (debris, props,
// destruction).
//
// The incremental path applies per-entity deltas instead:
// - a removed (or re-keyed) entity's records become tombstones: their GPU
//   Scene instance is retired, their instance is scaled to zero and their
//   batch draws nothing. Indices of live records never move, so in-flight
//   frames and per-frame dirty uploads stay valid;
// - a new entity gets fresh records in their own batch at the end of the
//   tables, and its geometry a range in the existing geometry heap.
//   updateRenderableBuffers() then initializes them like any edited record.
// Capacity is checked up front; anything the delta cannot express (heap
// growth, new textures, Shader Graph materials, water, grass, too many
// tombstones) falls back to the full rebuild, which also compacts.
//
// Deltas come from the MeshRenderer and Rigidbody change logs. Topology
// changes outside them (Transform add/remove, grass, clones, explicit
// markRenderTopologyChanged()) bump Registry::unattributedRenderTopologyRevision()
// and force the full path.

[[nodiscard]] RenderTopologyKey renderTopologyKeyFor(const Entity entity) const {
    const MeshRenderer& renderer = registry.get<MeshRenderer>(entity);
    // Characters (players, AI agents) are moved by the controller, not by the rigid-body solver, but
    // their meshes move every frame just the same.
    const bool dynamicBody = (registry.has<RigidbodyComponent>(entity) &&
                              registry.get<RigidbodyComponent>(entity).type != RigidbodyType::Static) ||
                             registry.has<CharacterControllerComponent>(entity);
    return {
        .mesh = renderer.mesh.resource().get(),
        .pipeline = renderer.material.shaderProgram ^ (static_cast<std::uint64_t>(renderer.material.shader) << 48U),
        .cullingBatch = renderer.cullingBatch,
        .castShadow = renderer.castShadow,
        .materialOverride = renderer.materialOverride,
        .glass = renderer.materialOverride && usesGlass(renderer.material.pbr),
        .twoSided = renderer.materialOverride && renderer.material.pbr.doubleSided,
        .alphaMode = renderer.materialOverride ? static_cast<std::uint8_t>(renderer.material.pbr.alphaMode)
                                               : std::uint8_t{0},
        .shadowCacheMode = static_cast<std::uint8_t>(renderer.shadowCacheMode),
        .dynamicBody = dynamicBody,
    };
}

/** Called at the end of a full rebuild: the tables now match the registry. */
void captureRenderTopologyBaseline() {
    topologyMeshRendererRevision = registry.componentRevision<MeshRenderer>();
    topologyRigidbodyRevision = registry.componentRevision<RigidbodyComponent>();
    topologyUnattributedRevision = registry.unattributedRenderTopologyRevision();
    renderTopologyKeys.clear();
    renderTopologyKeys.reserve(sceneGpu.renderableIndices.size());
    for (const auto& [entity, indices] : sceneGpu.renderableIndices) {
        static_cast<void>(indices);
        if (registry.valid(entity) && registry.has<MeshRenderer>(entity))
            renderTopologyKeys.emplace(entity, renderTopologyKeyFor(entity));
    }
    pendingIncrementalRecords.clear();
    pendingRemovedShadowBounds.clear();
    pendingRemovedSingleCasterShadowBounds.clear();
    pendingIncrementalBlasBatches.clear();
    renderableTombstones = 0;
    ++staticSceneTopologyRevision;
}

[[nodiscard]] bool wantsRenderable(const Entity entity) const {
    if (!registry.valid(entity) || !registry.has<Transform>(entity) || !registry.has<MeshRenderer>(entity))
        return false;
    const MeshRenderer& renderer = registry.get<MeshRenderer>(entity);
    return renderer.hasRenderableMesh() && renderer.mesh.source() && renderer.mesh.resource();
}

[[nodiscard]] std::uint32_t incrementalPbrShaderSlot(const MeshRenderer& renderer, const PBRMaterial& material) const {
    const auto shaderSlot = static_cast<std::uint32_t>(materialShaderIndex(renderer.material.shader));
    if (shaderSlot != materialShaderIndex(MaterialShader::StandardPBR))
        return shaderSlot;
    if (usesGlass(material))
        return static_cast<std::uint32_t>(GlassProgramSlot);
    if (material.terrainLayered)
        return static_cast<std::uint32_t>(PbrTerrainProgramSlot);
    if (material.shadingModel == MaterialShadingModel::Foliage)
        return static_cast<std::uint32_t>(PbrFoliageProgramSlot);
    if (material.hasSpecularExtension)
        return static_cast<std::uint32_t>(PbrExtendedProgramSlot);
    if (material.normalTexture >= 0 && material.normalScale != 0.0F)
        return static_cast<std::uint32_t>(PbrNormalProgramSlot);
    return shaderSlot;
}

/** Makes `entity`'s records inert without moving any other record. */
void tombstoneRenderable(const Entity entity) {
    const auto found = sceneGpu.renderableIndices.find(entity);
    if (found == sceneGpu.renderableIndices.end())
        return;
    for (const std::size_t index : found->second) {
        RenderableRecord& record = renderables[index];
        sceneGpu.database.removeInstance(SceneGpuResources::instanceSourceKey(entity, record.sectionIndex),
                                         submittedFrameValue);
        record.renderProxy.instance = InvalidGPUSceneInstanceId;
        if (record.batchIndex < instanceBatches.size()) {
            InstanceBatch& batch = instanceBatches[record.batchIndex];
            if (batch.castShadow && record.lastWorldRevision != std::numeric_limits<std::uint64_t>::max())
                (batch.instanceCount == 1 ? pendingRemovedSingleCasterShadowBounds : pendingRemovedShadowBounds)
                    .push_back(record.worldBounds);
            auto& members = sceneGpu.batchRenderableIndices[record.batchIndex];
            std::erase(members, index);
            if (members.empty()) {
                // Nothing left to draw; the slot stays so indices are stable.
                batch.instanceCount = 0;
                batch.indexCount = 0;
                batch.lod1IndexCount = 0;
                batch.lod2IndexCount = 0;
                batch.meshletCount = 0;
                batch.castShadow = false;
            }
        }
        if (const auto cell = sceneGpu.cellRenderableIndices.find(record.spatialCell);
            cell != sceneGpu.cellRenderableIndices.end()) {
            cell->second.erase(index);
            if (cell->second.empty())
                sceneGpu.cellRenderableIndices.erase(cell);
        }
        // An instance still inside a shared batch's range draws as a point.
        if (index < instanceModels.size()) {
            instanceModels[index].scaleBase = glm::vec4{0.0F};
            markDirty(index, &RenderableRecord::transformDirtyFrames, dirtyTransforms);
        }
        record.entity = NullEntity;
        record.visible = false;
        ++renderableTombstones;
    }
    sceneGpu.renderableIndices.erase(found);
    renderTopologyKeys.erase(entity);
}

/** Geometry heap range of `mesh` under `key`; allocates and uploads a new one if needed. */
GeometryHeapAllocation incrementalGeometry(const void* key, const Mesh& mesh) {
    if (const auto found = geometryHeapAllocations.find(key); found != geometryHeapAllocations.end() &&
                                                              found->second.vertexCount == mesh.vertices.size() &&
                                                              found->second.indexCount ==
                                                                  mesh.indices.size() + mesh.lodIndices.size())
        return found->second;
    if (const auto stale = geometryHeapAllocations.find(key); stale != geometryHeapAllocations.end()) {
        retiredGeometryHeapAllocations.push_back({stale->second, submittedFrameValue});
        geometryHeapAllocations.erase(stale);
    }
    if (!geometryHeapMeshIds.contains(key))
        geometryHeapMeshIds.emplace(key, MeshId{nextGeometryHeapMeshId++});
    const auto allocate = [](std::vector<GeometryHeapRange>& freeRanges, std::uint32_t& highWater,
                             const std::uint32_t count) {
        for (auto range = freeRanges.begin(); range != freeRanges.end(); ++range) {
            if (range->count < count)
                continue;
            const std::uint32_t first = range->first;
            range->first += count;
            range->count -= count;
            if (range->count == 0U)
                freeRanges.erase(range);
            return first;
        }
        const std::uint32_t first = highWater;
        highWater += count;
        return first;
    };
    const auto vertices = static_cast<std::uint32_t>(mesh.vertices.size());
    const auto indices = static_cast<std::uint32_t>(mesh.indices.size() + mesh.lodIndices.size());
    GeometryHeapAllocation allocation{
        .firstVertex = allocate(geometryHeapFreeVertices, geometryHeapVertexHighWater, vertices),
        .vertexCount = vertices,
        .firstIndex = allocate(geometryHeapFreeIndices, geometryHeapIndexHighWater, indices),
        .indexCount = indices,
    };
    geometryHeapAllocations[key] = allocation;

    std::vector<GpuVertex> packed;
    packed.reserve(mesh.vertices.size());
    for (const Vertex& vertex : mesh.vertices)
        packed.push_back(GpuVertex::pack(vertex));
    std::vector<std::uint32_t> heapIndices;
    heapIndices.reserve(indices);
    for (const std::uint32_t index : mesh.indices)
        heapIndices.push_back(allocation.firstVertex + index);
    for (const std::uint32_t index : mesh.lodIndices)
        heapIndices.push_back(allocation.firstVertex + index);
    // Queued after all work already submitted on this queue, so frames in
    // flight (which never reference these new ranges) are unaffected.
    if (!packed.empty())
        vertexBuffer.uploadDeviceLocal(packed.data(), sizeof(GpuVertex) * packed.size(),
                                       sizeof(GpuVertex) * static_cast<VkDeviceSize>(allocation.firstVertex),
                                       commandPool, vulkanDevice.graphicsQueue());
    if (!heapIndices.empty())
        indexBuffer.uploadDeviceLocal(heapIndices.data(), sizeof(std::uint32_t) * heapIndices.size(),
                                      sizeof(std::uint32_t) * static_cast<VkDeviceSize>(allocation.firstIndex),
                                      commandPool, vulkanDevice.graphicsQueue());
    return allocation;
}

/** Appends `entity` as new records, each in its own batch. */
void appendRenderable(const Entity entity) {
    MeshRenderer& renderer = registry.get<MeshRenderer>(entity);
    const auto source = renderer.mesh.source();
    const Mesh& mesh = *source;
    const auto& resource = renderer.mesh.resource();
    const MeshAssetMetadata& metadata = resource->metadata;
    const GeometryHeapAllocation geometry = incrementalGeometry(resource.get(), mesh);
    renderer.firstIndex = geometry.firstIndex;
    resource->handle = geometryHeapMeshIds.at(resource.get());
    resource->firstVertex = geometry.firstVertex;
    resource->vertexCount = mesh.vertexCount();
    resource->firstIndex = geometry.firstIndex;
    resource->indexCount = mesh.indexCount();
    // Drawn through the indexed path until the next full rebuild adds its
    // meshlet streams.
    resource->meshletCount = 0;
    resource->firstMeshlet = 0;
    resource->bounds = metadata.bounds;

    const glm::mat4 model = registry.get<Transform>(entity).worldMatrix().native();
    const bool dynamicInstance = (registry.has<RigidbodyComponent>(entity) &&
                                  registry.get<RigidbodyComponent>(entity).type != RigidbodyType::Static) ||
                                 registry.has<CharacterControllerComponent>(entity);
    const bool overrideUsesFoliagePipeline =
        renderer.materialOverride &&
        (renderer.material.pbr.doubleSided || renderer.material.pbr.alphaMode == AlphaMode::Mask ||
         renderer.material.pbr.alphaMode == AlphaMode::Blend);
    const std::uint32_t materialTableOffset = static_cast<std::uint32_t>(materials.size());
    materials.resize(materials.size() + materialSlots);

    const auto appendRange = [&](const std::uint32_t shaderSlot, const std::uint32_t sectionIndex,
                                 const std::uint32_t firstIndex, const std::uint32_t indexCount,
                                 const AABB& rangeBounds, const bool foliage, const AlphaMode alphaMode,
                                 const bool twoSided, const bool materialFromRenderer,
                                 const std::uint32_t materialIndex, const PBRMaterial& pbr) {
        const float paddingAmount = displacementExpansion(pbr);
        AABB padded = rangeBounds;
        padded.min -= Vec3{paddingAmount, paddingAmount, paddingAmount};
        padded.max += Vec3{paddingAmount, paddingAmount, paddingAmount};
        const AABB worldBounds = padded.transformed(model);
        const std::size_t batchIndex = instanceBatches.size();
        const std::size_t recordIndex = renderables.size();
        instanceBatches.push_back(InstanceBatch{
            .mesh = resource.get(),
            .firstIndex = geometry.firstIndex + firstIndex,
            .indexCount = indexCount,
            .firstInstance = static_cast<std::uint32_t>(recordIndex),
            .instanceCount = 1,
            .shaderSlot = shaderSlot,
            .castShadow = renderer.castShadow && shaderSlot != GlassProgramSlot,
            .shadowCacheMode = renderer.shadowCacheMode,
            .twoSided = twoSided,
            .foliagePipeline = foliage,
            .displacedGeometry = paddingAmount > 1.0e-6F,
            .alphaMode = alphaMode,
            .worldBounds = worldBounds,
        });
        hasShadowCasters |= instanceBatches.back().castShadow;
        sceneGpu.batchRenderableIndices.push_back({recordIndex});
        renderables.push_back({.entity = entity,
                               .geometryLocalBounds = rangeBounds,
                               .localBounds = padded,
                               .worldBounds = worldBounds,
                               .batchIndex = batchIndex,
                               .spatialCell = SceneGpuResources::cellFor(worldBounds),
                               .firstVertex = geometry.firstVertex,
                               .vertexCount = mesh.vertexCount(),
                               .sectionIndex = sectionIndex,
                               .materialIndex = materialIndex,
                               .displacementBoundsPadding = paddingAmount,
                               .sourceDisplacementBoundsPadding = paddingAmount,
                               .materialFromRenderer = materialFromRenderer,
                               .dynamic = dynamicInstance || renderer.shadowCacheMode == ShadowCacheMode::Dynamic,
                               .materialTableOffset = materialTableOffset});
        sceneGpu.renderableIndices[entity].push_back(recordIndex);
        sceneGpu.cellRenderableIndices[renderables.back().spatialCell].insert(recordIndex);
        pendingIncrementalRecords.push_back(recordIndex);
        pendingIncrementalBlasBatches.push_back(batchIndex);
    };
    if (!metadata.sections.empty()) {
        for (std::uint32_t sectionIndex = 0; sectionIndex < metadata.sections.size(); ++sectionIndex) {
            const Mesh::RenderSection& section = metadata.sections[sectionIndex];
            const PBRMaterial& material = section.materialIndex < metadata.materials.size()
                                              ? metadata.materials[section.materialIndex]
                                              : PBRMaterial{};
            const bool fromRenderer =
                metadata.materials.empty() || (renderer.materialOverride && section.materialIndex == 0);
            const PBRMaterial& effective = fromRenderer ? renderer.material.pbr : material;
            const bool foliage = fromRenderer ? overrideUsesFoliagePipeline
                                              : (material.doubleSided || material.alphaMode == AlphaMode::Mask ||
                                                 material.alphaMode == AlphaMode::Blend);
            appendRange(incrementalPbrShaderSlot(renderer, effective), sectionIndex, section.firstIndex,
                        section.indexCount, section.localBounds, foliage, effective.alphaMode, effective.doubleSided,
                        metadata.materials.empty(), metadata.materials.empty() ? 0U : section.materialIndex,
                        effective);
        }
    } else {
        appendRange(incrementalPbrShaderSlot(renderer, renderer.material.pbr), 0, 0, metadata.indexCount,
                    metadata.bounds, overrideUsesFoliagePipeline, renderer.material.pbr.alphaMode,
                    renderer.material.pbr.doubleSided, true, 0, renderer.material.pbr);
    }
    instanceModels.resize(renderables.size());
    previousInstanceTransforms.resize(renderables.size());
    renderTopologyKeys[entity] = renderTopologyKeyFor(entity);
}

/** Retires heap ranges of mesh resources no live batch draws any more. */
void retireUnreferencedGeometry(const std::vector<const void*>& candidates) {
    if (candidates.empty())
        return;
    std::unordered_set<const void*> live;
    live.reserve(instanceBatches.size());
    for (const InstanceBatch& batch : instanceBatches)
        if (batch.instanceCount != 0)
            live.insert(batch.mesh);
    for (const void* key : candidates) {
        if (live.contains(key))
            continue;
        if (const auto found = geometryHeapAllocations.find(key); found != geometryHeapAllocations.end()) {
            retiredGeometryHeapAllocations.push_back({found->second, submittedFrameValue});
            geometryHeapAllocations.erase(found);
        }
        // Meshlet ranges only exist for meshes added by a full rebuild.
        if (const auto found = meshletHeapAllocations.find(key); found != meshletHeapAllocations.end()) {
            retiredMeshletHeapAllocations.push_back({found->second, submittedFrameValue});
            meshletHeapAllocations.erase(found);
        }
        geometryHeapMeshIds.erase(key);
        geometryHeapIdentities.erase(key);
    }
}

/** Returns retired heap ranges whose last GPU use has completed to the free lists. */
void reclaimRetiredGeometry() {
    const auto insertFreeRange = [](std::vector<GeometryHeapRange>& ranges, const GeometryHeapRange range) {
        if (range.count == 0U)
            return;
        ranges.push_back(range);
        std::sort(ranges.begin(), ranges.end(),
                  [](const auto& left, const auto& right) { return left.first < right.first; });
        std::vector<GeometryHeapRange> merged;
        merged.reserve(ranges.size());
        for (const GeometryHeapRange current : ranges) {
            if (!merged.empty() && current.first <= merged.back().first + merged.back().count)
                merged.back().count =
                    std::max(merged.back().count, current.first + current.count - merged.back().first);
            else
                merged.push_back(current);
        }
        ranges = std::move(merged);
    };
    for (auto retired = retiredGeometryHeapAllocations.begin(); retired != retiredGeometryHeapAllocations.end();) {
        if (retired->reclaimAfter > completedFrameValue) {
            ++retired;
            continue;
        }
        insertFreeRange(geometryHeapFreeVertices, {retired->allocation.firstVertex, retired->allocation.vertexCount});
        insertFreeRange(geometryHeapFreeIndices, {retired->allocation.firstIndex, retired->allocation.indexCount});
        retired = retiredGeometryHeapAllocations.erase(retired);
    }
}

/**
 * True when `entity` moves from `before` to `after` by flags alone (shadow
 * casting, shadow cache mode, dynamic body: a piece of debris starting to
 * fall or coming to rest) and each of its records is alone in its batch.
 * Such a change is applied to the records in place: no tombstone, no new
 * batch, no geometry lookup, and no step towards the compacting rebuild.
 */
[[nodiscard]] bool rekeysInPlace(const Entity entity, const RenderTopologyKey& before,
                                 const RenderTopologyKey& after) const {
    RenderTopologyKey flagsOnly = before;
    flagsOnly.castShadow = after.castShadow;
    flagsOnly.shadowCacheMode = after.shadowCacheMode;
    flagsOnly.dynamicBody = after.dynamicBody;
    if (!(flagsOnly == after))
        return false;
    const auto found = sceneGpu.renderableIndices.find(entity);
    if (found == sceneGpu.renderableIndices.end() || found->second.empty())
        return false;
    for (const std::size_t index : found->second) {
        if (index >= renderables.size() || renderables[index].waterOnly)
            return false;
        const std::size_t batch = renderables[index].batchIndex;
        if (batch >= instanceBatches.size() || instanceBatches[batch].instanceCount != 1 ||
            batch >= sceneGpu.batchRenderableIndices.size() || sceneGpu.batchRenderableIndices[batch].size() != 1)
            return false;
    }
    return true;
}

/**
 * Applies the topology changes since the last sync as per-entity deltas.
 * Returns false, having changed nothing, when only a full rebuild can.
 */
/** Why the incremental scene sync gave up (GAMENGINE_SCENE_SYNC_LOG=1 prints the source line). */
bool syncFallback(const int line) const {
    static const bool log = std::getenv("GAMENGINE_SCENE_SYNC_LOG") != nullptr;
    if (log)
        std::fprintf(stderr, "[scene-sync] incremental sync gave up at renderer_backend_topology.inl:%d\n", line);
    return false;
}

bool synchronizeSceneIncrementally() {
    GE_PROFILE_SCOPE("SceneSyncIncremental");
    if (topologyMeshRendererRevision == std::numeric_limits<std::uint64_t>::max() ||
        lastTransformRevision == std::numeric_limits<std::uint64_t>::max())
        return syncFallback(__LINE__);
    if (registry.unattributedRenderTopologyRevision() != topologyUnattributedRevision ||
        !registry.componentChangeLogCovers<MeshRenderer>(topologyMeshRendererRevision) ||
        !registry.componentChangeLogCovers<RigidbodyComponent>(topologyRigidbodyRevision))
        return syncFallback(__LINE__);
    if (registry.componentRevision<ParticleEmitterComponent>() != lastParticleEmitterRevision ||
        registry.componentRevision<FlipbookEmitterComponent>() != lastFlipbookEmitterRevision)
        return syncFallback(__LINE__);
    // Grass compacts into the second half of the instance index map, whose
    // base moves with the instance count.
    if (!sceneGpu.grassClusters.empty() || !sceneGpu.grassInstances.empty())
        return syncFallback(__LINE__);

    std::vector<Entity> changed = registry.componentEntitiesChangedSince<MeshRenderer>(topologyMeshRendererRevision);
    {
        const std::vector<Entity> bodies =
            registry.componentEntitiesChangedSince<RigidbodyComponent>(topologyRigidbodyRevision);
        changed.insert(changed.end(), bodies.begin(), bodies.end());
        std::ranges::sort(changed);
        changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
    }
    // A bulk edit is cheaper as one rebuild.
    constexpr std::size_t MaxIncrementalEntities = 512;
    if (changed.size() > MaxIncrementalEntities)
        return syncFallback(__LINE__);

    // Plan and validate before touching any state.
    struct Delta final {
        Entity entity;
        bool remove;
        bool add;
    };
    std::vector<Delta> deltas;
    std::vector<Entity> rekeys;
    std::size_t addedRecords = 0;
    std::size_t removedRecords = 0;
    std::size_t addedShadowCasters[2]{};
    std::unordered_set<const void*> plannedMeshes;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> plannedGeometry; // (vertices, indices), allocation order
    for (const Entity entity : changed) {
        const auto existing = sceneGpu.renderableIndices.find(entity);
        const bool has = existing != sceneGpu.renderableIndices.end();
        if (has) {
            for (const std::size_t index : existing->second)
                if (renderables[index].waterOnly)
                    return syncFallback(__LINE__);
        }
        const bool want = wantsRenderable(entity);
        if (want) {
            if (registry.has<WaterBodyComponent>(entity) || registry.has<TerrainGrassComponent>(entity))
                return syncFallback(__LINE__);
            const RenderTopologyKey key = renderTopologyKeyFor(entity);
            const MeshRenderer& renderer = registry.get<MeshRenderer>(entity);
            if (has) {
                const auto known = renderTopologyKeys.find(entity);
                if (known != renderTopologyKeys.end() && known->second == key)
                    continue; // Not a topology change: updateRenderableBuffers handles it.
                if (known != renderTopologyKeys.end() && rekeysInPlace(entity, known->second, key)) {
                    if (key.castShadow && !known->second.castShadow)
                        addedShadowCasters[renderer.materialOverride && renderer.material.pbr.doubleSided ? 1 : 0] +=
                            existing->second.size();
                    rekeys.push_back(entity);
                    continue;
                }
            }
            if (renderer.material.shaderSource != MaterialShaderSource::BuiltIn ||
                renderer.material.shader == MaterialShader::Water)
                return syncFallback(__LINE__);
            const auto source = renderer.mesh.source();
            const auto& resource = renderer.mesh.resource();
            if (std::max<std::size_t>(1, source->materials.size()) > materialSlots)
                return syncFallback(__LINE__);
            // New textures need the bindless texture table rebuilt.
            if (!source->images.empty()) {
                if (!meshTextureSlots.contains(source.get()))
                    return syncFallback(__LINE__);
                for (std::uint32_t image = 0; image < source->images.size(); ++image)
                    if (!textureGpuResources.contains(TextureId{resource->textureIdentity, image}))
                        return syncFallback(__LINE__);
            }
            const auto allocation = geometryHeapAllocations.find(resource.get());
            const bool resident = allocation != geometryHeapAllocations.end() &&
                                  allocation->second.vertexCount == source->vertices.size() &&
                                  allocation->second.indexCount == source->indices.size() + source->lodIndices.size();
            if (!resident && plannedMeshes.insert(resource.get()).second) {
                plannedGeometry.push_back({static_cast<std::uint32_t>(source->vertices.size()),
                                           static_cast<std::uint32_t>(source->indices.size() + source->lodIndices.size())});
            }
            const std::size_t sections = std::max<std::size_t>(1, resource->metadata.sections.size());
            addedRecords += sections;
            if (renderer.castShadow)
                addedShadowCasters[renderer.materialOverride && renderer.material.pbr.doubleSided ? 1 : 0] +=
                    sections;
        }
        if (has)
            removedRecords += existing->second.size();
        if (has || want)
            deltas.push_back({entity, has, want});
    }
    if (deltas.empty() && rekeys.empty()) {
        topologyMeshRendererRevision = registry.componentRevision<MeshRenderer>();
        topologyRigidbodyRevision = registry.componentRevision<RigidbodyComponent>();
        return true;
    }
    // Too many dead slots: compact with a full rebuild.
    const std::size_t tombstoneLimit = std::max<std::size_t>(256, renderables.size() / 4);
    if (renderableTombstones + removedRecords > tombstoneLimit)
        return syncFallback(__LINE__);

    // Capacity: every buffer the new records are written to must already fit.
    const std::size_t records = renderables.size() + addedRecords;
    const std::size_t batches = instanceBatches.size() + addedRecords;
    const std::size_t materialEntries = materials.size() + addedRecords * materialSlots;
    // Conservative: ignore free ranges, assume everything lands at the high water.
    // Replays the first-fit allocation of incrementalGeometry() on copies of the free lists, so a heap
    // whose freed ranges (retired LOD meshes, streamed-out tiles) can take the new meshes is not
    // mistaken for a full one. reclaimRetiredGeometry() runs before the real allocation and only
    // adds free ranges, so this is conservative.
    const auto simulatedHighWater = [&](std::vector<GeometryHeapRange> freeRanges, std::uint64_t highWater,
                                        const bool vertices) {
        for (const auto& planned : plannedGeometry) {
            const std::uint32_t count = vertices ? planned.first : planned.second;
            bool placed = false;
            for (auto range = freeRanges.begin(); range != freeRanges.end(); ++range) {
                if (range->count < count)
                    continue;
                range->first += count;
                range->count -= count;
                if (range->count == 0U)
                    freeRanges.erase(range);
                placed = true;
                break;
            }
            if (!placed)
                highWater += count;
        }
        return highWater;
    };
    if (vertexBuffer.handle() == VK_NULL_HANDLE || indexBuffer.handle() == VK_NULL_HANDLE ||
        sizeof(GpuVertex) * simulatedHighWater(geometryHeapFreeVertices, geometryHeapVertexHighWater, true) >
            vertexBuffer.size() ||
        sizeof(std::uint32_t) * simulatedHighWater(geometryHeapFreeIndices, geometryHeapIndexHighWater, false) >
            indexBuffer.size())
        return syncFallback(__LINE__);
    for (const Buffer& buffer : instanceBuffers)
        if (buffer.size() < sizeof(RendererInstanceData) * records)
            return syncFallback(__LINE__);
    if (antialiasingLevel == AntialiasingLevel::TAA)
        for (const Buffer& buffer : previousTransformBuffers)
            if (buffer.size() < sizeof(RendererPreviousTransformData) * records)
                return syncFallback(__LINE__);
    for (const Buffer& buffer : materialBuffers)
        if (buffer.size() < sizeof(GPUMaterialData) * materialEntries)
            return syncFallback(__LINE__);
    for (const Buffer& buffer : compactGrassInstanceBuffers)
        if (buffer.size() < sizeof(std::uint32_t) * records)
            return syncFallback(__LINE__);
    for (const Buffer& buffer : cullingObjectBuffers)
        if (buffer.size() < sizeof(Culling::GPUObjectData) * batches)
            return syncFallback(__LINE__);
    const std::size_t databaseInstances = sceneGpu.database.instances().size() + addedRecords;
    for (const RenderView* renderView : {&mainView, scopeView.get(), scopeInputView.get()}) {
        if (renderView == nullptr)
            continue;
        for (std::uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
            const VkDeviceSize indirectBytes = sizeof(VkDrawIndexedIndirectCommand) * batches * BinnedIndirectSlack;
            if (renderView->visibleInstanceBuffers[frame].size() < sizeof(std::uint32_t) * databaseInstances ||
                renderView->indirectBuffers[frame].size() < indirectBytes ||
                renderView->foliageIndirectBuffers[frame].size() < indirectBytes)
                return syncFallback(__LINE__);
        }
    }
    {
        const ShadowPageRequirements current = shadowPageRequirements();
        for (std::size_t category = 0; category < 2; ++category)
            if (current.casters[category] + addedShadowCasters[category] > shadowPageCasterCapacity[category] ||
                std::min<std::size_t>(current.instances[category] + addedShadowCasters[category],
                                      ShadowMap::MaxCasterInstancesPerPage) >
                    shadowPageInstanceCapacity[category])
                return syncFallback(__LINE__);
    }

    // Apply.
    reclaimRetiredGeometry();
    const std::size_t oldRecords = renderables.size();
    std::vector<const void*> releasedMeshes;
    bool staticChange = false;
    for (const Delta& delta : deltas) {
        if (delta.remove) {
            for (const std::size_t index : sceneGpu.renderableIndices.at(delta.entity)) {
                const RenderableRecord& record = renderables[index];
                staticChange |= !record.dynamic;
                if (record.batchIndex < instanceBatches.size())
                    releasedMeshes.push_back(instanceBatches[record.batchIndex].mesh);
            }
            tombstoneRenderable(delta.entity);
        }
    }
    for (const Delta& delta : deltas) {
        if (!delta.add)
            continue;
        appendRenderable(delta.entity);
        for (const std::size_t index : sceneGpu.renderableIndices.at(delta.entity))
            staticChange |= !renderables[index].dynamic;
    }
    for (const Entity entity : rekeys) {
        const MeshRenderer& renderer = registry.get<MeshRenderer>(entity);
        const RenderTopologyKey key = renderTopologyKeyFor(entity);
        for (const std::size_t index : sceneGpu.renderableIndices.at(entity)) {
            RenderableRecord& record = renderables[index];
            InstanceBatch& batch = instanceBatches[record.batchIndex];
            const bool casts = renderer.castShadow && batch.shaderSlot != GlassProgramSlot;
            const bool dynamic = key.dynamicBody || renderer.shadowCacheMode == ShadowCacheMode::Dynamic;
            staticChange |= !record.dynamic || !dynamic;
            if (batch.castShadow != casts) {
                // Its pages gain or lose it; it is alone in its batch, so
                // small-caster culling applies to those pages.
                if (record.lastWorldRevision != std::numeric_limits<std::uint64_t>::max())
                    pendingRemovedSingleCasterShadowBounds.push_back(record.worldBounds);
                if (casts)
                    pendingIncrementalBlasBatches.push_back(record.batchIndex); // built if it has none yet
            }
            record.dynamic = dynamic;
            batch.castShadow = casts;
            hasShadowCasters |= casts;
            batch.shadowCacheMode = renderer.shadowCacheMode;
        }
        renderTopologyKeys[entity] = key;
    }
    retireUnreferencedGeometry(releasedMeshes);

    // The instance index map is the identity for ordinary draws.
    if (renderables.size() > oldRecords) {
        std::vector<std::uint32_t> identity(renderables.size() - oldRecords);
        for (std::size_t i = 0; i < identity.size(); ++i)
            identity[i] = static_cast<std::uint32_t>(oldRecords + i);
        for (Buffer& buffer : compactGrassInstanceBuffers)
            buffer.uploadDeviceLocal(identity.data(), sizeof(std::uint32_t) * identity.size(),
                                     sizeof(std::uint32_t) * oldRecords, commandPool, vulkanDevice.graphicsQueue());
    }
    // New batch slots, tombstoned counts and the per-shader draw bins.
    refreshCullingBatchObjects();
    for (RenderView* scope : {scopeView.get(), scopeInputView.get()}) {
        if (scope == nullptr || meshletBinBudget == 0)
            continue;
        view = scope;
        uploadMeshletBinOffsets();
        view = &mainView;
    }
    rtTlasInputDirty = true;
    // With ray tracing off the list only grows; a later enable rebuilds all.
    if (pendingIncrementalBlasBatches.size() > 8192) {
        pendingIncrementalBlasBatches.clear();
        rayTracingBlasDirty = vulkanDevice.supportsRayQuery();
    }
    if (staticChange)
        ++staticSceneTopologyRevision;
    sceneViewportNeedsRender = true;
    topologyMeshRendererRevision = registry.componentRevision<MeshRenderer>();
    topologyRigidbodyRevision = registry.componentRevision<RigidbodyComponent>();
    return true;
}
