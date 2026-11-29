// A renderer topology rebuild needs decoded geometry, and editors rebuild
// it for unrelated scene edits. Keep a small LRU of decoded payloads so a
// repeated rebuild does not re-read and re-parse every .gmesh file. The
// cache is bounded well below the size of a typical scene texture set.
[[nodiscard]] static std::uint64_t decodedMeshSourceMemory(const Mesh& mesh) noexcept {
    std::uint64_t bytes = sizeof(Mesh) + mesh.vertices.capacity() * sizeof(Vertex) +
                          mesh.indices.capacity() * sizeof(std::uint32_t) +
                          mesh.lodIndices.capacity() * sizeof(std::uint32_t) +
                          mesh.drawRanges.capacity() * sizeof(Mesh::DrawRange) +
                          mesh.renderSections.capacity() * sizeof(Mesh::RenderSection) +
                          mesh.meshlets.capacity() * sizeof(Meshlet) +
                          mesh.meshletVertices.capacity() * sizeof(std::uint32_t) +
                          mesh.meshletTriangles.capacity() * sizeof(std::uint32_t) +
                          mesh.meshletClusters.capacity() * sizeof(MeshletClusterNode) +
                          mesh.materials.capacity() * sizeof(PBRMaterial) + mesh.images.capacity() * sizeof(Mesh::Image);
    for (const Mesh::Image& image : mesh.images) {
        bytes += image.rgbaPixels.capacity() * sizeof(std::uint8_t);
    }
    return bytes;
}

[[nodiscard]] std::shared_ptr<const MeshSourceData> cachedDecodedMeshSource(const MeshGpuResource& resource) {
    const auto found = decodedMeshSources.find(resource.textureIdentity);
    if (found == decodedMeshSources.end()) {
        return {};
    }
    const auto discard = [&]() -> std::shared_ptr<const MeshSourceData> {
        decodedMeshSourceBytes -= found->second.bytes;
        decodedMeshSources.erase(found);
        return {};
    };
    // A re-imported asset keeps its path but not the GPU resource identity.
    // The cheap metadata comparison also invalidates an entry if the same
    // resource was edited in place while the cache still held old geometry.
    const MeshSourceData& source = *found->second.source;
    if (source.vertexCount() != resource.metadata.vertexCount ||
        source.indexCount() != resource.metadata.indexCount) {
        return discard();
    }
    // A texture that has since been retired must be re-uploaded. Geometry
    // decoded from .gmesh carries no pixels, only the texture header, so a
    // payload without one cannot serve that upload and must be reloaded.
    for (std::size_t index = 0; index < resource.metadata.imagePaths.size(); ++index) {
        const TextureId id{resource.textureIdentity, static_cast<std::uint32_t>(index)};
        if (textureGpuResources.contains(id)) {
            continue;
        }
        if (index >= source.images.size()) {
            return discard();
        }
        const Mesh::Image& image = source.images[index];
        if (!image.gtex && !image.cooked && image.rgbaPixels.empty()) {
            return discard();
        }
    }
    found->second.lastUse = ++decodedMeshSourceClock;
    return found->second.source;
}

void evictDecodedMeshSources() {
    // The cache holds one entry per live GPU mesh, so a linear scan for the
    // least recently used entry is cheaper than maintaining an index.
    while (decodedMeshSourceBytes > DecodedMeshSourceBudget && !decodedMeshSources.empty()) {
        auto oldest = decodedMeshSources.begin();
        for (auto it = std::next(oldest); it != decodedMeshSources.end(); ++it) {
            if (it->second.lastUse < oldest->second.lastUse) {
                oldest = it;
            }
        }
        decodedMeshSourceBytes -= oldest->second.bytes;
        decodedMeshSources.erase(oldest);
    }
}

void retainDecodedMeshSource(const std::uint64_t identity, std::shared_ptr<const MeshSourceData> source) {
    if (!source) {
        return;
    }
    const std::uint64_t bytes = decodedMeshSourceMemory(*source);
    DecodedMeshSource& entry = decodedMeshSources[identity];
    decodedMeshSourceBytes -= entry.bytes;
    entry.source = std::move(source);
    entry.bytes = bytes;
    entry.lastUse = ++decodedMeshSourceClock;
    decodedMeshSourceBytes += bytes;
    evictDecodedMeshSources();
}

void restoreMeshSourceDataForUpload() {
    registry.view<MeshRenderer>([&](const Entity, MeshRenderer& renderer) {
        if (!renderer.mesh || renderer.mesh.hasSourceData())
            return;
        const auto resource = renderer.mesh.resource();
        if (!resource || resource->sourcePath.empty()) {
            throw std::runtime_error("Mesh GPU resource has no source data or reloadable asset path");
        }
        if (auto cached = cachedDecodedMeshSource(*resource)) {
            // A cached payload already carries the material table, render
            // sections and cooked texture headers from its previous upload.
            resource->sourceData = std::move(cached);
            return;
        }
        auto decoded = Assets::load_gmesh_geometry(resource->sourcePath);
        if (!decoded || decoded->empty()) {
            throw std::runtime_error("Could not stream mesh geometry for GPU resource rebuild: " +
                                     resource->sourcePath.string());
        }
        decoded->materials = resource->metadata.materials;
        decoded->renderSections = resource->metadata.sections;
        decoded->images.resize(resource->metadata.imagePaths.size());
        for (std::size_t imageIndex = 0; imageIndex < decoded->images.size(); ++imageIndex) {
            Mesh::Image& image = decoded->images[imageIndex];
            image.cookedPath = resource->metadata.imagePaths[imageIndex];
            const TextureId id{resource->textureIdentity, static_cast<std::uint32_t>(imageIndex)};
            if (!textureGpuResources.contains(id)) {
                const auto texturePath = resource->sourcePath.parent_path() / image.cookedPath;
                image.gtex = Assets::load_gtex(texturePath);
                if (!image.gtex) {
                    throw std::runtime_error("Could not read mesh texture header during GPU resource rebuild: " +
                                             texturePath.string());
                }
                image.width = image.gtex->width;
                image.height = image.gtex->height;
            }
        }
        resource->sourceData = std::move(decoded);
    });
}

void releaseUploadedMeshSourceData() {
    registry.view<MeshRenderer>([&](const Entity, MeshRenderer& renderer) {
        if (!renderer.mesh.uploaded())
            return;
        const auto& resource = renderer.mesh.resource();
        if (resource && !resource->retainSourceData && !resource->sourcePath.empty() && resource->sourceData) {
            // Retain the upload payload in the bounded LRU. The GPU resource
            // still drops its own reference below, so a large scene cannot
            // keep every decoded mesh resident at once.
            retainDecodedMeshSource(resource->textureIdentity, resource->sourceData);
        }
        renderer.mesh.releaseSourceReference();
    });
    // Drop cached asset records that no longer have external owners.
    assetManager.unload_unused();
}

void createMaterialTextures() {
    restoreMeshSourceDataForUpload();
    auto uploadBatch = uploadContext.beginBatch();
    std::size_t rawImages = 0, cookedImages = 0, gtexImages = 0;
    VkDeviceSize rawBytes = 0;
    constexpr std::array<std::uint8_t, 4> white = {255, 255, 255, 255};
    if (!fallbackMaterialTexture.valid()) {
        fallbackMaterialTexture.create(vulkanDevice.physical(), device, commandPool, vulkanDevice.graphicsQueue(), 1, 1,
                                       white, TextureColorSpace::SRGB, false, vulkanDevice.allocator());
    }
    const VkDescriptorImageInfo fallback{fallbackMaterialTexture.sampler(), fallbackMaterialTexture.imageView(),
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    if (materialTextureDescriptors.empty())
        materialTextureDescriptors.assign(MaxMaterialTextures, fallback);
    for (auto& [id, resource] : textureGpuResources) {
        (void)id;
        resource.refCount = 0;
    }
    meshTextureSlots.clear();

    struct ActiveMesh final {
        const Mesh* mesh;
        const std::vector<PBRMaterial>* materials;
        std::uint64_t owner;
    };
    std::vector<ActiveMesh> activeMeshes;
    std::unordered_set<std::uint64_t> activeOwners;
    registry.view<MeshRenderer>([&](const Entity, const MeshRenderer& renderer) {
        const auto source = renderer.mesh.source();
        const auto resource = renderer.mesh.resource();
        if (!renderer.hasRenderableMesh() || !source || !resource)
            return;
        activeMeshes.push_back({source.get(), &resource->metadata.materials, resource->textureIdentity});
        activeOwners.insert(resource->textureIdentity);
    });
    registry.view<TerrainGrassComponent>([&](const Entity, const TerrainGrassComponent& grass) {
        if (!grass.hasPrefab())
            return;
        const auto owner = (std::uint64_t{1} << 63U) |
                           (static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(grass.mesh.get())) &
                            ~(std::uint64_t{1} << 63U));
        activeMeshes.push_back({grass.mesh.get(), &grass.mesh->materials, owner});
        activeOwners.insert(owner);
    });

    auto uploadImage = [&](const Mesh::Image& image, const bool srgb, const VkSamplerAddressMode addressMode,
                           const bool compactInitialMips, Texture2D& texture) {
        if (image.cooked) {
            ++cookedImages;
            texture.createCooked(vulkanDevice.physical(), device, commandPool, vulkanDevice.graphicsQueue(),
                                 *image.cooked, vulkanDevice.allocator(), addressMode);
        } else if (image.gtex) {
            ++gtexImages;
            std::uint32_t firstResidentMip = 0;
            if (compactInitialMips) {
                while (firstResidentMip + 1 < image.gtex->mips.size() &&
                       std::max(image.gtex->mips[firstResidentMip].width, image.gtex->mips[firstResidentMip].height) >
                           1024U)
                    ++firstResidentMip;
            }
            texture.createGtex(vulkanDevice.physical(), device, commandPool, vulkanDevice.graphicsQueue(), *image.gtex,
                               firstResidentMip, vulkanDevice.allocator(), addressMode);
        } else if (image.width != 0 && image.height != 0 && !image.rgbaPixels.empty()) {
            ++rawImages;
            rawBytes += image.rgbaPixels.size();
            texture.create(vulkanDevice.physical(), device, commandPool, vulkanDevice.graphicsQueue(), image.width,
                           image.height, image.rgbaPixels, srgb ? TextureColorSpace::SRGB : TextureColorSpace::Linear,
                           true, vulkanDevice.allocator(), TexturePixelFormat::RGBA8, addressMode);
        }
    };

    std::unordered_set<std::uint64_t> processedOwners;
    for (const ActiveMesh& active : activeMeshes) {
        const Mesh& mesh = *active.mesh;
        std::uint64_t textureBytes = 0;
        for (const auto& image : mesh.images)
            if (image.gtex)
                for (const auto& mip : image.gtex->mips)
                    textureBytes += mip.size;
        const bool compactInitialMips = textureBytes > 512ULL * 1024 * 1024;
        // Cutout cards clamp their textures so mip filtering cannot pull in
        // the opposite edge. A cutout material that tiles (Bistro's leaf-
        // strewn cobblestone, for instance) must repeat instead: clamped, every
        // pixel outside [0, 1] read the same edge texel and the surface came
        // out as one flat colour. Decide from the UVs the material really uses.
        std::vector<bool> tiledMaterials;
        const auto materialTiles = [&](const std::size_t materialIndex) {
            if (tiledMaterials.empty()) {
                tiledMaterials.assign(active.materials->size(), false);
                constexpr float Slack = 0.01F;
                const auto outside = [](const Vec2& uv) {
                    return uv.x() < -Slack || uv.x() > 1.0F + Slack || uv.y() < -Slack || uv.y() > 1.0F + Slack;
                };
                for (const Vertex& vertex : mesh.vertices) {
                    if (vertex.materialIndex >= tiledMaterials.size() || tiledMaterials[vertex.materialIndex])
                        continue;
                    const PBRMaterial& material = (*active.materials)[vertex.materialIndex];
                    const auto& transform = material.textureTransforms[0];
                    const Vec2& uv = transform.texCoord == 1 ? vertex.texCoord1 : vertex.texCoord;
                    if (outside(uv) || std::abs(transform.scaleX) > 1.0F + Slack ||
                        std::abs(transform.scaleY) > 1.0F + Slack)
                        tiledMaterials[vertex.materialIndex] = true;
                }
            }
            return materialIndex < tiledMaterials.size() && tiledMaterials[materialIndex];
        };
        auto& ids = meshTextureIds[active.owner];
        if (ids.size() < mesh.images.size())
            ids.resize(mesh.images.size());
        auto& slots = meshTextureSlots[active.mesh];
        slots.resize(mesh.images.size());
        const bool ownerFirstUse = processedOwners.insert(active.owner).second;
        for (std::size_t i = 0; i < mesh.images.size(); ++i) {
            const TextureId id{active.owner, static_cast<std::uint32_t>(i)};
            auto found = textureGpuResources.find(id);
            if (found == textureGpuResources.end()) {
                if (freeMaterialTextureSlots.empty() && nextMaterialTextureSlot >= MaxMaterialTextures)
                    throw std::runtime_error("Scene exceeds the 4096-entry bindless texture capacity");
                TextureGpuResource gpu;
                if (freeMaterialTextureSlots.empty())
                    gpu.descriptorIndex = nextMaterialTextureSlot++;
                else {
                    gpu.descriptorIndex = freeMaterialTextureSlots.back();
                    freeMaterialTextureSlots.pop_back();
                }
                ids[i] = id;
                const bool srgb = std::ranges::any_of(*active.materials, [i](const PBRMaterial& material) {
                    const auto index = static_cast<std::int32_t>(i);
                    return material.baseColorTexture == index || material.emissiveTexture == index ||
                           material.dirtTexture == index;
                });
                bool alphaCard = false;
                bool tiled = false;
                for (std::size_t materialIndex = 0; materialIndex < active.materials->size(); ++materialIndex) {
                    const PBRMaterial& material = (*active.materials)[materialIndex];
                    const auto index = static_cast<std::int32_t>(i);
                    if (material.baseColorTexture != index && material.opacityTexture != index)
                        continue;
                    if (material.alphaMode == AlphaMode::Mask ||
                        material.shadingModel == MaterialShadingModel::Foliage)
                        alphaCard = true;
                    // Any tiling user of the image needs it to repeat.
                    if (materialTiles(materialIndex))
                        tiled = true;
                }
                if (tiled)
                    alphaCard = false;
                uploadImage(mesh.images[i], srgb,
                            alphaCard ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT,
                            compactInitialMips, gpu.texture);
                found = textureGpuResources.emplace(id, std::move(gpu)).first;
            }
            ids[i] = id;
            if (ownerFirstUse)
                ++found->second.refCount;
            slots[i] = found->second.descriptorIndex;
            if (found->second.texture.valid()) {
                materialTextureDescriptors[found->second.descriptorIndex] = {found->second.texture.sampler(),
                                                                             found->second.texture.imageView(),
                                                                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            } else {
                materialTextureDescriptors[found->second.descriptorIndex] = fallback;
            }
        }
    }
    // Drop only textures whose owning mesh resource disappeared. After
    // the rebuild fence above, their slots can safely serve new assets.
    for (auto it = textureGpuResources.begin(); it != textureGpuResources.end();) {
        if (it->second.refCount != 0) {
            ++it;
            continue;
        }
        materialTextureDescriptors[it->second.descriptorIndex] = fallback;
        freeMaterialTextureSlots.push_back(it->second.descriptorIndex);
        it->second.texture.destroy();
        it = textureGpuResources.erase(it);
    }
    for (auto it = meshTextureIds.begin(); it != meshTextureIds.end();) {
        if (activeOwners.contains(it->first))
            ++it;
        else
            it = meshTextureIds.erase(it);
    }
    // Decoded payloads for meshes that left the scene are no longer useful;
    // the byte budget alone would keep them until unrelated rebuilds filled
    // it up.
    for (auto it = decodedMeshSources.begin(); it != decodedMeshSources.end();) {
        if (activeOwners.contains(it->first)) {
            ++it;
            continue;
        }
        decodedMeshSourceBytes -= it->second.bytes;
        it = decodedMeshSources.erase(it);
    }
    [[maybe_unused]] const UploadTicket ticket = uploadBatch.submit();
    const auto& stats = uploadContext.statistics();
    Diagnostics::instance().report(
        DiagnosticSeverity::Info,
        "[SceneSync] MaterialTextures complete: rawImages=" + std::to_string(rawImages) +
            ", rawBytes=" + std::to_string(rawBytes) + ", cookedImages=" + std::to_string(cookedImages) +
            ", gtexImages=" + std::to_string(gtexImages) + ", uploadBytes=" + std::to_string(stats.bytesUploaded) +
            ", forcedSubmits=" + std::to_string(stats.forcedSubmits) +
            ", ringWraps=" + std::to_string(stats.ringWraps) + ", waits=" + std::to_string(stats.waits),
        {.subsystem = "Renderer"});
}

[[nodiscard]] static float displacementExpansion(const PBRMaterial& material) {
    if (material.displacementTexture < 0)
        return 0.0F;
    const float d0 = material.displacementOffset;
    const float d1 = material.displacementOffset + material.displacementScale;
    return std::max(std::abs(d0), std::abs(d1));
}

[[nodiscard]] GPUMaterialData packMaterial(const PBRMaterial& source, const Mesh& mesh,
                                           const WaterMaterial* water = nullptr,
                                           const MeshGpuResource* retainedResource = nullptr) const {
    const auto textureIndex = [&](const std::int32_t localIndex) {
        if (retainedResource != nullptr) {
            if (localIndex < 0)
                return -1;
            const TextureId id{retainedResource->textureIdentity, static_cast<std::uint32_t>(localIndex)};
            const auto found = textureGpuResources.find(id);
            return found == textureGpuResources.end() ? -1 : static_cast<std::int32_t>(found->second.descriptorIndex);
        }
        const auto slots = meshTextureSlots.find(&mesh);
        if (localIndex < 0 || slots == meshTextureSlots.end() ||
            static_cast<std::size_t>(localIndex) >= slots->second.size())
            return -1;
        return static_cast<std::int32_t>(slots->second[static_cast<std::size_t>(localIndex)]);
    };
    const auto assetName = mesh.sourcePath.stem().string();
    const bool bistro =
        assetName == "BistroExterior" || assetName == "BistroInterior" || assetName == "BistroInterior_Wine";
    const int materialFlags =
        (source.doubleSided ? 1 : 0) | (static_cast<int>(source.alphaMode) << 1) | (source.terrainLayered ? 8 : 0) |
        (source.shadingModel == MaterialShadingModel::Foliage ? 16 : 0) |
        (bistro || source.vertexColorUsage == VertexColorUsage::None ||
                 source.vertexColorUsage == VertexColorUsage::FoliageData
             ? 32
             : 0) |
        (source.hasSpecularExtension ? 64 : 0) | (source.normalConvention == NormalConvention::DirectX ? 128 : 0);
    // Already-cooked Bistro meshes share the packed Specular image
    // between AO and metallic/roughness. Its red channel is zero.
    const bool bistroPackedSpecular =
        bistro && source.aoTexture >= 0 && source.aoTexture == source.metallicRoughnessTexture;
    const bool bistroBaseAlpha =
        bistro && source.baseColorTexture >= 0 && source.opacityTexture == source.baseColorTexture;
    const auto coordinateSet = [&](const MaterialTextureSlot slot) {
        const auto& value = source.textureTransforms[static_cast<std::size_t>(slot)];
        const bool identity = value.offsetX == 0.0F && value.offsetY == 0.0F && value.scaleX == 1.0F &&
                              value.scaleY == 1.0F && value.rotation == 0.0F;
        return static_cast<int>(value.texCoord) | (identity ? 2 : 0);
    };
    const auto transform = [&](const MaterialTextureSlot slot) {
        const auto& value = source.textureTransforms[static_cast<std::size_t>(slot)];
        const float cosine = std::cos(value.rotation);
        const float sine = std::sin(value.rotation);
        return glm::vec4{cosine * value.scaleX, -sine * value.scaleY, value.offsetX, value.offsetY};
    };
    std::array<glm::vec4, 6> transformRows1{};
    for (std::size_t i = 0; i < source.textureTransforms.size(); ++i) {
        const auto& value = source.textureTransforms[i];
        const float sine = std::sin(value.rotation);
        const float cosine = std::cos(value.rotation);
        transformRows1[(i / 4) * 2][i % 4] = sine * value.scaleX;
        transformRows1[(i / 4) * 2 + 1][i % 4] = cosine * value.scaleY;
    }
    GPUMaterialData packed{
        glm::vec4{source.baseColor.r(), source.baseColor.g(), source.baseColor.b(), source.metallic},
        glm::vec4{source.roughness, source.aoStrength, source.alphaCutoff, source.baseColor.a()},
        glm::ivec4{textureIndex(source.baseColorTexture), textureIndex(source.metallicRoughnessTexture),
                   textureIndex(source.normalTexture), materialFlags},
        glm::ivec4{textureIndex(source.terrainLayerTextures[0]), textureIndex(source.terrainLayerTextures[1]),
                   textureIndex(source.terrainLayerTextures[2]), textureIndex(source.terrainLayerTextures[3])},
        glm::ivec4{textureIndex(bistroPackedSpecular ? -1 : source.aoTexture),
                   textureIndex(bistroBaseAlpha ? -1 : source.opacityTexture), textureIndex(source.translucencyTexture),
                   textureIndex(source.displacementTexture)},
        glm::vec4{source.normalScale, source.translucency, source.displacementScale, source.specular},
        glm::vec4{source.displacementScale, source.displacementOffset, 0.0F, 0.0F},
        glm::ivec4{textureIndex(source.emissiveTexture), textureIndex(source.specularTexture),
                   textureIndex(source.specularColorTexture), textureIndex(source.fuzzTexture)},
        glm::vec4{source.specularColor.r(), source.specularColor.g(), source.specularColor.b(), 1.0F},
        glm::vec4{source.emissiveColor.r(), source.emissiveColor.g(), source.emissiveColor.b(),
                  std::max(0.0F, source.emissiveIntensity)},
        glm::ivec4{coordinateSet(MaterialTextureSlot::BaseColor), coordinateSet(MaterialTextureSlot::MetallicRoughness),
                   coordinateSet(MaterialTextureSlot::Normal), coordinateSet(MaterialTextureSlot::AmbientOcclusion)},
        glm::ivec4{coordinateSet(MaterialTextureSlot::Opacity), coordinateSet(MaterialTextureSlot::Translucency),
                   coordinateSet(MaterialTextureSlot::Displacement), coordinateSet(MaterialTextureSlot::Emissive)},
        glm::ivec4{coordinateSet(MaterialTextureSlot::Specular), coordinateSet(MaterialTextureSlot::SpecularColor), 0,
                   0},
        {transform(MaterialTextureSlot::BaseColor), transform(MaterialTextureSlot::MetallicRoughness),
         transform(MaterialTextureSlot::Normal), transform(MaterialTextureSlot::AmbientOcclusion),
         transform(MaterialTextureSlot::Opacity), transform(MaterialTextureSlot::Translucency),
         transform(MaterialTextureSlot::Displacement), transform(MaterialTextureSlot::Emissive),
         transform(MaterialTextureSlot::Specular), transform(MaterialTextureSlot::SpecularColor)},
        transformRows1,
    };
    // Glass inputs. UV sets use the same encoding as the main slots (bit 0
    // UV1, bit 1 identity transform) so the shader skips the affine work.
    packed.glassParams = {std::clamp(source.transmission, 0.0F, 1.0F), std::max(source.ior, 1.0F),
                          std::max(source.thickness, 0.0F), std::clamp(source.dirtIntensity, 0.0F, 1.0F)};
    packed.glassAttenuation = {std::clamp(source.attenuationColor.r(), 0.0F, 1.0F),
                               std::clamp(source.attenuationColor.g(), 0.0F, 1.0F),
                               std::clamp(source.attenuationColor.b(), 0.0F, 1.0F),
                               std::max(source.attenuationDistance, 0.0F)};
    packed.glassTextureIndices = {textureIndex(source.transmissionTexture), textureIndex(source.thicknessTexture),
                                  textureIndex(source.dirtTexture), -1};
    for (std::size_t i = 0; i < source.glassTextureTransforms.size(); ++i) {
        const auto& uv = source.glassTextureTransforms[i];
        const bool identity = uv.offsetX == 0.0F && uv.offsetY == 0.0F && uv.scaleX == 1.0F && uv.scaleY == 1.0F &&
                              uv.rotation == 0.0F;
        const float cosine = std::cos(uv.rotation);
        const float sine = std::sin(uv.rotation);
        packed.glassTextureCoordinateSets[static_cast<glm::length_t>(i)] =
            static_cast<int>(uv.texCoord) | (identity ? 2 : 0);
        packed.glassTextureTransforms[i] = {cosine * uv.scaleX, -sine * uv.scaleY, uv.offsetX, uv.offsetY};
        packed.glassTextureRows1[i] = {sine * uv.scaleX, cosine * uv.scaleY, 0.0F, 0.0F};
    }
    if (water != nullptr) {
        const std::int32_t normalMap = textureIndex(water->normalMap);
        const std::int32_t foamTexture = textureIndex(water->foamTexture);
        const std::int32_t flowMap = textureIndex(water->flowMap);
        const std::int32_t flags =
            (water->enableSSR ? 1 : 0) | (water->enableCaustics ? 2 : 0) | (water->enableUnderwater ? 4 : 0);
        packed.waterShallowColorRoughness = {water->shallowColor.x(), water->shallowColor.y(), water->shallowColor.z(),
                                             water->roughness};
        packed.waterDeepColorIor = {water->deepColor.x(), water->deepColor.y(), water->deepColor.z(), water->ior};
        packed.waterAbsorptionRefraction = {water->absorptionCoefficient.x(), water->absorptionCoefficient.y(),
                                            water->absorptionCoefficient.z(), water->refractionStrength};
        packed.waterScatteringMaxDepth = {water->scatteringCoefficient.x(), water->scatteringCoefficient.y(),
                                          water->scatteringCoefficient.z(), water->maxVisibleDepth};
        packed.waterFoam = {water->foamIntensity, water->foamThreshold, water->normalStrength,
                            water->depthFadeDistance};
        packed.waterTextureIndices = {normalMap, foamTexture, flowMap, flags};
        packed.waterWaveCount.x = std::min(water->waveCount, 8U);
        for (std::uint32_t waveIndex = 0; waveIndex < packed.waterWaveCount.x; ++waveIndex) {
            const auto& wave = water->waves[waveIndex];
            packed.waterWaves[waveIndex] = {wave.direction.x(), wave.direction.y(), wave.amplitude, wave.wavelength};
            packed.waterWaveMotion[waveIndex] = {wave.speed, wave.steepness, 0.0F, 0.0F};
        }
    }
    return packed;
}

void createMeshBuffers() {
    auto uploadBatch = uploadContext.beginBatch();
    // A full scene reload clears the indexed Geometry Heap before it
    // reaches this function. Its meshlet offsets are tied to those
    // vertex offsets, so discard the companion heap as one generation
    // too. Ordinary topology deltas keep both heaps intact.
    if (geometryHeapAllocations.empty() && vertexBuffer.handle() == VK_NULL_HANDLE) {
        geometryHeapMeshIds.clear();
        geometryHeapIdentities.clear();
        geometryHeapFreeVertices.clear();
        geometryHeapFreeIndices.clear();
        retiredGeometryHeapAllocations.clear();
        nextGeometryHeapMeshId = 0;
        meshletBuffer.destroy();
        meshletClusterBuffer.destroy();
        meshletVertexBuffer.destroy();
        meshletTriangleBuffer.destroy();
        meshletHeapAllocations.clear();
        meshletHeapFreeRanges.clear();
        meshletClusterHeapFreeRanges.clear();
        meshletVertexHeapFreeRanges.clear();
        meshletTriangleHeapFreeRanges.clear();
        retiredMeshletHeapAllocations.clear();
        meshletHeapHighWater = 0;
        meshletClusterHeapHighWater = 0;
        meshletVertexHeapHighWater = 0;
        meshletTriangleHeapHighWater = 0;
        globalMeshletCount = 0;
    }
    // Renderable tables are reconstructed below, but geometry itself
    // is retained in the append-only Geometry Heap.  In particular,
    // do not clear GPUSceneDatabase here: existing proxies retain
    // their instance/mesh/material IDs across an ECS topology delta.
    for (const RenderableRecord& record : renderables) {
        if (!registry.has<Transform>(record.entity) || !registry.has<MeshRenderer>(record.entity) ||
            !registry.get<MeshRenderer>(record.entity).hasMesh()) {
            sceneGpu.database.removeInstance(SceneGpuResources::instanceSourceKey(record.entity, record.sectionIndex),
                                             submittedFrameValue);
        }
    }
    renderables.reserve(registry.size());
    renderables.clear();
    instanceBatches.clear();
    sceneGpu.batchRenderableIndices.clear();
    sceneGpu.cellRenderableIndices.clear();
    sceneGpu.renderableIndices.clear();
    sceneGpu.grassInstances.clear();
    sceneGpu.grassDeformations.clear();
    sceneGpu.grassInstanceGpuIndices.clear();
    sceneGpu.grassClusters.clear();
    sceneGpu.grassClusterEntities.clear();
    previousInstanceTransforms.clear();
    instanceBatches.reserve(registry.size());
    sceneGpu.batchRenderableIndices.reserve(registry.size());
    glm::vec3 sceneMinimum{std::numeric_limits<float>::max()};
    glm::vec3 sceneMaximum{std::numeric_limits<float>::lowest()};
    // Each MeshRenderer retains its own draw range, but identical
    // meshes contribute their geometry to the GPU buffers only once.
    struct MeshUploadRecord {
        uint32_t firstIndex;
        uint32_t firstVertex;
        AABB localBounds;
    };
    struct MeshUpload {
        const Mesh* mesh;
        std::uint32_t firstVertex;
        std::uint32_t firstIndex;
    };
    struct BatchKey {
        const void* mesh;
        std::uint32_t sectionIndex;
        std::uint32_t shaderSlot;
        bool foliagePipeline;
        bool castShadow;
        ShadowCacheMode shadowCacheMode;
        uint32_t cullingBatch;
        SceneGpuResources::InstanceCell spatialCell;

        bool operator==(const BatchKey& other) const noexcept {
            return mesh == other.mesh && sectionIndex == other.sectionIndex && shaderSlot == other.shaderSlot &&
                   foliagePipeline == other.foliagePipeline && castShadow == other.castShadow &&
                   shadowCacheMode == other.shadowCacheMode && cullingBatch == other.cullingBatch &&
                   spatialCell == other.spatialCell;
        }
    };
    struct BatchKeyHash {
        std::size_t operator()(const BatchKey& key) const noexcept {
            constexpr std::uint32_t hashCombineConstant = 0x9e3779b9U;
            constexpr std::uint32_t hashCombineLeftShift = 6U;
            const auto meshHash = std::hash<const void*>{}(key.mesh);
            const auto sectionHash = std::hash<std::uint32_t>{}(key.sectionIndex);
            const auto batchHash = std::hash<uint32_t>{}(key.cullingBatch);
            const auto shaderHash = std::hash<std::uint32_t>{}(key.shaderSlot);
            std::size_t hash =
                meshHash ^
                (sectionHash + batchHash + shaderHash + static_cast<std::size_t>(key.foliagePipeline) +
                 static_cast<std::size_t>(key.castShadow) + (static_cast<std::size_t>(key.shadowCacheMode) << 3U) +
                 hashCombineConstant + (meshHash << hashCombineLeftShift) + (meshHash >> 2U));
            for (const auto coordinate : key.spatialCell) {
                const auto value = std::hash<std::int64_t>{}(coordinate);
                hash ^= value + hashCombineConstant + (hash << hashCombineLeftShift) + (hash >> 2U);
            }
            return hash;
        }
    };
    std::unordered_map<BatchKey, std::size_t, BatchKeyHash> batchIndices;
    batchIndices.reserve(registry.size());
    materialSlots = 1;
    std::unordered_set<const Mesh*> uniqueMeshes;
    std::unordered_map<const Mesh*, const void*> meshResources;
    uniqueMeshes.reserve(registry.size());
    meshResources.reserve(registry.size());
    registry.view<MeshRenderer>([&](const Entity, const MeshRenderer& renderer) {
        const auto source = renderer.mesh.source();
        const auto resource = renderer.mesh.resource();
        if (!renderer.hasRenderableMesh() || !source || !resource || !uniqueMeshes.insert(source.get()).second) {
            return;
        }
        meshResources.emplace(source.get(), resource.get());
        materialSlots =
            std::max(materialSlots, static_cast<std::uint32_t>(std::max<std::size_t>(1, source->materials.size())));
    });
    registry.view<TerrainGrassComponent>([&](const Entity, const TerrainGrassComponent& grass) {
        if (!grass.hasPrefab() || !uniqueMeshes.insert(grass.mesh.get()).second)
            return;
        // Grass still owns an immutable shared Mesh directly; unlike
        // imported MeshRenderer assets it is not source-reloaded.
        meshResources.emplace(grass.mesh.get(), grass.mesh.get());
        materialSlots =
            std::max(materialSlots, static_cast<std::uint32_t>(std::max<std::size_t>(1, grass.mesh->materials.size())));
    });
    // Reclaim only ranges whose last possible GPU use has completed.
    // This runs after acquireFrameImage(), where completedFrameValue is
    // advanced from the fence for the recycled frame slot.
    const auto insertFreeRange = [](std::vector<GeometryHeapRange>& ranges, const GeometryHeapRange range) {
        if (range.count == 0U)
            return;
        ranges.push_back(range);
        std::sort(ranges.begin(), ranges.end(),
                  [](const auto& left, const auto& right) { return left.first < right.first; });
        std::vector<GeometryHeapRange> merged;
        merged.reserve(ranges.size());
        for (const GeometryHeapRange current : ranges) {
            if (!merged.empty() && current.first <= merged.back().first + merged.back().count) {
                merged.back().count =
                    std::max(merged.back().count, current.first + current.count - merged.back().first);
            } else {
                merged.push_back(current);
            }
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
    // An unloaded resource may have no remaining ECS owner. Retire
    // its physical range now, but retain it through the in-flight
    // frame. Its MeshId is deliberately not tied to either offset.
    std::unordered_set<const void*> liveGeometryResources;
    liveGeometryResources.reserve(meshResources.size());
    for (const auto& [mesh, resource] : meshResources) {
        static_cast<void>(mesh);
        liveGeometryResources.insert(resource);
    }
    // A MeshRenderer resource whose address now belongs to a different
    // identity is a new mesh: retire the released one's ranges below and
    // give the address a fresh MeshId.
    registry.view<MeshRenderer>([&](const Entity, const MeshRenderer& renderer) {
        const MeshGpuResource* const resource = renderer.mesh.resource().get();
        if (resource == nullptr || !liveGeometryResources.contains(resource))
            return;
        const auto [identity, inserted] = geometryHeapIdentities.try_emplace(resource, resource->textureIdentity);
        if (inserted || identity->second == resource->textureIdentity)
            return;
        identity->second = resource->textureIdentity;
        if (const auto stale = geometryHeapAllocations.find(resource); stale != geometryHeapAllocations.end()) {
            retiredGeometryHeapAllocations.push_back({stale->second, submittedFrameValue});
            geometryHeapAllocations.erase(stale);
        }
        if (const auto stale = meshletHeapAllocations.find(resource); stale != meshletHeapAllocations.end()) {
            retiredMeshletHeapAllocations.push_back({stale->second, submittedFrameValue});
            meshletHeapAllocations.erase(stale);
        }
        geometryHeapMeshIds.erase(resource);
    });
    std::erase_if(geometryHeapIdentities,
                  [&](const auto& entry) { return !liveGeometryResources.contains(entry.first); });
    for (auto allocation = geometryHeapAllocations.begin(); allocation != geometryHeapAllocations.end();) {
        if (liveGeometryResources.contains(allocation->first)) {
            ++allocation;
            continue;
        }
        retiredGeometryHeapAllocations.push_back({allocation->second, submittedFrameValue});
        allocation = geometryHeapAllocations.erase(allocation);
    }
    // Topology rebuilds have already retired every frame and upload that
    // could reference the old buffers. Compact only when enough device
    // memory can be returned to justify reuploading the live meshes.
    const VkDeviceSize committedGeometryBytes = vertexBuffer.size() + indexBuffer.size();
    VkDeviceSize liveGeometryBytes = 0;
    for (const auto& [key, allocation] : geometryHeapAllocations) {
        (void)key;
        liveGeometryBytes += static_cast<VkDeviceSize>(allocation.vertexCount) * sizeof(GpuVertex) +
                             static_cast<VkDeviceSize>(allocation.indexCount) * sizeof(std::uint32_t);
    }
    constexpr VkDeviceSize compactMinimumBytes = 32ULL * 1024 * 1024;
    const bool compactGeometryHeap =
        committedGeometryBytes >= compactMinimumBytes && liveGeometryBytes < committedGeometryBytes / 2;
    if (compactGeometryHeap) {
        std::uint32_t nextVertex = 0;
        std::uint32_t nextIndex = 0;
        for (auto& [key, allocation] : geometryHeapAllocations) {
            (void)key;
            allocation.firstVertex = nextVertex;
            allocation.firstIndex = nextIndex;
            nextVertex += allocation.vertexCount;
            nextIndex += allocation.indexCount;
        }
        geometryHeapVertexHighWater = nextVertex;
        geometryHeapIndexHighWater = nextIndex;
        geometryHeapFreeVertices.clear();
        geometryHeapFreeIndices.clear();
        retiredGeometryHeapAllocations.clear();
    }
    for (auto retired = retiredMeshletHeapAllocations.begin(); retired != retiredMeshletHeapAllocations.end();) {
        if (retired->reclaimAfter > completedFrameValue) {
            ++retired;
            continue;
        }
        const MeshletHeapAllocation& allocation = retired->allocation;
        insertFreeRange(meshletHeapFreeRanges, {allocation.firstMeshlet, allocation.meshletCount});
        insertFreeRange(meshletClusterHeapFreeRanges, {allocation.firstCluster, allocation.clusterCount});
        insertFreeRange(meshletVertexHeapFreeRanges, {allocation.firstVertexIndex, allocation.vertexIndexCount});
        insertFreeRange(meshletTriangleHeapFreeRanges, {allocation.firstTriangle, allocation.triangleCount});
        retired = retiredMeshletHeapAllocations.erase(retired);
    }
    for (auto allocation = meshletHeapAllocations.begin(); allocation != meshletHeapAllocations.end();) {
        if (liveGeometryResources.contains(allocation->first)) {
            ++allocation;
            continue;
        }
        retiredMeshletHeapAllocations.push_back({allocation->second, submittedFrameValue});
        allocation = meshletHeapAllocations.erase(allocation);
    }
    // Plan every final range before allocating GPU memory.  Keeping only
    // these records avoids a second, scene-sized CPU Mesh during upload.
    std::vector<MeshUpload> meshUploads;
    meshUploads.reserve(uniqueMeshes.size());
    std::unordered_map<Entity, MeshUploadRecord> rendererUploads;
    std::unordered_map<Entity, MeshUploadRecord> grassUploads;
    std::unordered_map<const void*, MeshUploadRecord> plannedUploadedMeshes;
    rendererUploads.reserve(registry.size());
    grassUploads.reserve(registry.size());
    plannedUploadedMeshes.reserve(uniqueMeshes.size());
    std::uint32_t vertexCount = geometryHeapVertexHighWater;
    std::uint32_t indexCount = geometryHeapIndexHighWater;
    const auto allocateRange = [](std::vector<GeometryHeapRange>& freeRanges, std::uint32_t& highWater,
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
        if (count > std::numeric_limits<std::uint32_t>::max() - highWater)
            throw std::runtime_error("Scene geometry exceeds 32-bit draw limits");
        const std::uint32_t first = highWater;
        highWater += count;
        return first;
    };
    const auto planUpload = [&](const Mesh* mesh) {
        const auto resourceIt = meshResources.find(mesh);
        if (resourceIt == meshResources.end() || resourceIt->second == nullptr)
            throw std::runtime_error("Mesh has no stable GPU resource identity");
        const void* const key = resourceIt->second;
        if (!geometryHeapMeshIds.contains(key)) {
            if (nextGeometryHeapMeshId == MeshId::Invalid)
                throw std::runtime_error("Geometry mesh ID space exhausted");
            geometryHeapMeshIds.emplace(key, MeshId{nextGeometryHeapMeshId++});
        }
        if (const auto found = geometryHeapAllocations.find(key); found != geometryHeapAllocations.end() &&
                                                                  found->second.vertexCount == mesh->vertices.size() &&
                                                                  found->second.indexCount ==
                                                                      mesh->indices.size() + mesh->lodIndices.size()) {
            return MeshUploadRecord{found->second.firstIndex, found->second.firstVertex, {}};
        }
        if (const auto previous = geometryHeapAllocations.find(key); previous != geometryHeapAllocations.end()) {
            retiredGeometryHeapAllocations.push_back({previous->second, submittedFrameValue});
            geometryHeapAllocations.erase(previous);
        }
        if (mesh->vertices.size() > std::numeric_limits<std::uint32_t>::max() ||
            mesh->indices.size() + mesh->lodIndices.size() > std::numeric_limits<std::uint32_t>::max()) {
            throw std::runtime_error("Scene geometry exceeds 32-bit draw limits");
        }
        const auto vertices = static_cast<std::uint32_t>(mesh->vertices.size());
        // Automatic LOD triangles follow the base indices in the same
        // allocation; indexed meshlet draws address them via material.y.
        const auto indices = static_cast<std::uint32_t>(mesh->indices.size() + mesh->lodIndices.size());
        const MeshUploadRecord record{allocateRange(geometryHeapFreeIndices, indexCount, indices),
                                      allocateRange(geometryHeapFreeVertices, vertexCount, vertices),
                                      {}};
        meshUploads.push_back({mesh, record.firstVertex, record.firstIndex});
        geometryHeapAllocations[key] = {
            .firstVertex = record.firstVertex,
            .vertexCount = vertices,
            .firstIndex = record.firstIndex,
            .indexCount = indices,
        };
        return record;
    };
    registry.view<Transform, MeshRenderer>([&](const Entity entity, const Transform&, const MeshRenderer& renderer) {
        const auto source = renderer.mesh.source();
        const MeshGpuResource* const resource = renderer.mesh.resource().get();
        if (!renderer.hasRenderableMesh() || !source || resource == nullptr)
            return;
        const Mesh* const mesh = source.get();
        MeshUploadRecord record{};
        if (optimizationFeatures.meshDeduplication) {
            if (const auto found = plannedUploadedMeshes.find(resource); found != plannedUploadedMeshes.end()) {
                record = found->second;
            } else {
                record = planUpload(mesh);
                plannedUploadedMeshes.emplace(resource, record);
            }
        } else {
            record = planUpload(mesh);
        }
        rendererUploads.emplace(entity, record);
    });
    registry.view<Transform, TerrainGrassComponent>(
        [&](const Entity entity, const Transform&, const TerrainGrassComponent& grass) {
            if (!grass.hasPrefab() || grass.instances.empty())
                return;
            const Mesh* const mesh = grass.mesh.get();
            const void* const resource = grass.mesh.get();
            MeshUploadRecord record{};
            if (const auto found = plannedUploadedMeshes.find(resource); found != plannedUploadedMeshes.end()) {
                record = found->second;
            } else {
                record = planUpload(mesh);
                plannedUploadedMeshes.emplace(resource, record);
            }
            grassUploads.emplace(entity, record);
        });
    geometryHeapVertexHighWater = vertexCount;
    geometryHeapIndexHighWater = indexCount;
    // Water contributes a transform slot to the shared scene-instance
    // buffer, but deliberately contributes no generic draw record.
    // VirtualWaterRenderer is its sole geometry owner. This retains
    // the existing shader descriptor contract while removing the ECS
    // MeshRenderer requirement.
    registry.view<Transform, WaterBodyComponent>([&](const Entity entity, const Transform&, const WaterBodyComponent&) {
        const std::size_t instanceIndex = renderables.size();
        renderables.push_back({
            .entity = entity,
            .localBounds = {{-Water::OceanExtents.back(), -2.0F, -Water::OceanExtents.back()},
                            {Water::OceanExtents.back(), 2.0F, Water::OceanExtents.back()}},
            .batchIndex = 0,
            .firstVertex = 0,
            .vertexCount = 0,
            .waterOnly = true,
        });
        sceneGpu.renderableIndices[entity].push_back(instanceIndex);
    });
    // The mesh-shader draw sets bind the vertex heap as a storage buffer.
    bool vertexHeapReallocated = false;
    if (vertexCount == 0 || indexCount == 0) {
        // The empty-scene path below keeps valid dummy bindings.
    } else {
        const auto geometryCapacity = [](const VkDeviceSize required) {
            // Small scenes keep room for runtime geometry (debris, carved
            // meshes) so incremental topology syncs rarely meet a full heap.
            constexpr VkDeviceSize minimumHeap = 8ULL * 1024 * 1024;
            if (required < minimumHeap)
                return minimumHeap;
            constexpr VkDeviceSize smallLimit = 16ULL * 1024 * 1024;
            constexpr VkDeviceSize largeLimit = 128ULL * 1024 * 1024;
            constexpr VkDeviceSize page = 32ULL * 1024 * 1024;
            if (required < smallLimit)
                return required + required / 2 + 1;
            if (required < largeLimit)
                return required + required / 4 + 1;
            return ((required + page - 1) / page) * page;
        };
        const VkDeviceSize requiredVertexBytes = sizeof(GpuVertex) * static_cast<VkDeviceSize>(vertexCount);
        const VkDeviceSize requiredIndexBytes = sizeof(std::uint32_t) * static_cast<VkDeviceSize>(indexCount);
        const bool growVertexHeap =
            compactGeometryHeap || vertexBuffer.handle() == VK_NULL_HANDLE ||
            vertexBuffer.size() < requiredVertexBytes + requiredVertexBytes / 8; // keep >= 12.5% free after a rebuild
        const bool growIndexHeap =
            compactGeometryHeap || indexBuffer.handle() == VK_NULL_HANDLE ||
            indexBuffer.size() < requiredIndexBytes + requiredIndexBytes / 8;
        // A heap that is outgrown while in use (streamed worlds) grows by at least 1.5x: every growth
        // re-uploads all live geometry, ~100 ms on a large scene, so it must be rare.
        const auto grownCapacity = [&](const Buffer& heap, const VkDeviceSize required) {
            const VkDeviceSize target = geometryCapacity(required);
            if (compactGeometryHeap || heap.handle() == VK_NULL_HANDLE)
                return target;
            return std::max(target, heap.size() + heap.size() / 2);
        };
        if (growVertexHeap) {
            vertexHeapReallocated = true;
            vertexBuffer.createDeviceLocalEmpty(
                device, grownCapacity(vertexBuffer, requiredVertexBytes),
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    (vulkanDevice.supportsRayQuery()
                         ? VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                         : 0),
                vulkanDevice.allocator(), vulkanDevice.supportsRayQuery());
        }
        if (growIndexHeap) {
            indexBuffer.createDeviceLocalEmpty(
                device, grownCapacity(indexBuffer, requiredIndexBytes),
                VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    (vulkanDevice.supportsRayQuery()
                         ? VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                         : 0),
                vulkanDevice.allocator(), vulkanDevice.supportsRayQuery());
        }
        if (growVertexHeap || growIndexHeap) {
            // A newly allocated heap has no contents from the old
            // backing allocation.  Reupload every live allocation,
            // but keep each allocation's immutable offsets.
            meshUploads.clear();
            meshUploads.reserve(uniqueMeshes.size());
            for (const Mesh* mesh : uniqueMeshes) {
                // uniqueMeshes also contains mesh components that are
                // not a draw this frame (for example an entity without
                // Transform, or an empty grass prefab). Such a mesh
                // was deliberately not passed to planUpload(), so it
                // has no heap allocation to restore.
                const auto resourceIt = meshResources.find(mesh);
                if (resourceIt == meshResources.end())
                    continue;
                const auto allocationIt = geometryHeapAllocations.find(resourceIt->second);
                if (allocationIt == geometryHeapAllocations.end())
                    continue;
                const GeometryHeapAllocation& allocation = allocationIt->second;
                meshUploads.push_back({mesh, allocation.firstVertex, allocation.firstIndex});
            }
        }
        for (const MeshUpload& upload : meshUploads) {
            constexpr std::size_t verticesPerChunk = 64U * 1024U;
            const auto ringVerticesPerChunk = static_cast<std::size_t>(uploadContext.capacity() / sizeof(GpuVertex));
            if (ringVerticesPerChunk == 0)
                throw std::runtime_error("Upload ring is too small for a packed vertex");
            const auto chunkCapacity = std::min(verticesPerChunk, ringVerticesPerChunk);
            for (std::size_t first = 0; first < upload.mesh->vertices.size(); first += chunkCapacity) {
                const auto count = std::min(chunkCapacity, upload.mesh->vertices.size() - first);
                const auto bytes = static_cast<VkDeviceSize>(count) * sizeof(GpuVertex);
                const auto slice = uploadContext.allocate(bytes, alignof(GpuVertex));
                auto* const packed = static_cast<GpuVertex*>(slice.mapped);
                for (std::size_t i = 0; i < count; ++i)
                    packed[i] = GpuVertex::pack(upload.mesh->vertices[first + i]);
                vertexBuffer.copyFromUploadRing(slice.buffer, slice.offset, bytes,
                                                sizeof(GpuVertex) *
                                                    (static_cast<VkDeviceSize>(upload.firstVertex) + first));
            }
            const auto indicesPerChunk = static_cast<std::size_t>(uploadContext.capacity() / sizeof(std::uint32_t));
            const auto uploadIndices = [&](const std::vector<std::uint32_t>& source, const std::size_t destination) {
                for (std::size_t first = 0; first < source.size(); first += indicesPerChunk) {
                    const auto count = std::min(indicesPerChunk, source.size() - first);
                    const auto bytes = static_cast<VkDeviceSize>(sizeof(std::uint32_t) * count);
                    const auto slice = uploadContext.allocate(bytes, alignof(std::uint32_t));
                    auto* const indices = static_cast<std::uint32_t*>(slice.mapped);
                    for (std::size_t i = 0; i < count; ++i)
                        indices[i] = upload.firstVertex + source[first + i];
                    indexBuffer.copyFromUploadRing(slice.buffer, slice.offset, bytes,
                                                   sizeof(std::uint32_t) * (destination + first));
                }
            };
            uploadIndices(upload.mesh->indices, upload.firstIndex);
            uploadIndices(upload.mesh->lodIndices, upload.firstIndex + upload.mesh->indices.size());
        }
    }
    // Meshlet streams intentionally use global vertex references so a
    // mesh shader can fetch the same packed vertex heap as the indexed
    // fallback. Their physical sub-allocations are reclaimable after
    // the frame fence, just like indexed geometry.
    struct MeshletUpload {
        const Mesh* mesh{};
        GeometryHeapAllocation geometry{};
        MeshletHeapAllocation allocation{};
    };
    std::vector<MeshletUpload> meshletUploads;
    std::unordered_map<const void*, std::uint32_t> firstMeshlets;
    std::unordered_map<const void*, std::uint32_t> firstMeshletClusters;
    const auto allocateMeshletRange = [](std::vector<GeometryHeapRange>& freeRanges, std::uint32_t& highWater,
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
        if (count > std::numeric_limits<std::uint32_t>::max() - highWater)
            throw std::runtime_error("Meshlet heap exceeds 32-bit shader addressing limits");
        const std::uint32_t first = highWater;
        highWater += count;
        return first;
    };
    firstMeshlets.reserve(geometryHeapAllocations.size());
    firstMeshletClusters.reserve(geometryHeapAllocations.size());
    meshletUploads.reserve(uniqueMeshes.size());
    for (const Mesh* mesh : uniqueMeshes) {
        const auto resourceIt = meshResources.find(mesh);
        if (resourceIt == meshResources.end())
            continue;
        const auto geometry = geometryHeapAllocations.find(resourceIt->second);
        if (geometry == geometryHeapAllocations.end() || mesh->meshlets.empty())
            continue;
        const auto payloadMatches = [mesh](const MeshletHeapAllocation& allocation) {
            return allocation.meshletCount == mesh->meshlets.size() &&
                   allocation.clusterCount == mesh->meshletClusters.size() &&
                   allocation.vertexIndexCount == mesh->meshletVertices.size() &&
                   allocation.triangleCount == mesh->meshletTriangles.size();
        };
        auto allocationIt = meshletHeapAllocations.find(resourceIt->second);
        const bool needsUpload = compactGeometryHeap || allocationIt == meshletHeapAllocations.end() ||
                                 !payloadMatches(allocationIt->second);
        if (needsUpload) {
            if (allocationIt != meshletHeapAllocations.end()) {
                retiredMeshletHeapAllocations.push_back({allocationIt->second, submittedFrameValue});
                meshletHeapAllocations.erase(allocationIt);
            }
            if (mesh->meshlets.size() > std::numeric_limits<std::uint32_t>::max() ||
                mesh->meshletClusters.size() > std::numeric_limits<std::uint32_t>::max() ||
                mesh->meshletVertices.size() > std::numeric_limits<std::uint32_t>::max() ||
                mesh->meshletTriangles.size() > std::numeric_limits<std::uint32_t>::max()) {
                throw std::runtime_error("Meshlet heap exceeds 32-bit shader addressing limits");
            }
            const MeshletHeapAllocation allocation{
                .firstMeshlet = allocateMeshletRange(meshletHeapFreeRanges, meshletHeapHighWater,
                                                     static_cast<std::uint32_t>(mesh->meshlets.size())),
                .meshletCount = static_cast<std::uint32_t>(mesh->meshlets.size()),
                .firstCluster = allocateMeshletRange(meshletClusterHeapFreeRanges, meshletClusterHeapHighWater,
                                                     static_cast<std::uint32_t>(mesh->meshletClusters.size())),
                .clusterCount = static_cast<std::uint32_t>(mesh->meshletClusters.size()),
                .firstVertexIndex = allocateMeshletRange(meshletVertexHeapFreeRanges, meshletVertexHeapHighWater,
                                                         static_cast<std::uint32_t>(mesh->meshletVertices.size())),
                .vertexIndexCount = static_cast<std::uint32_t>(mesh->meshletVertices.size()),
                .firstTriangle = allocateMeshletRange(meshletTriangleHeapFreeRanges, meshletTriangleHeapHighWater,
                                                      static_cast<std::uint32_t>(mesh->meshletTriangles.size())),
                .triangleCount = static_cast<std::uint32_t>(mesh->meshletTriangles.size()),
            };
            allocationIt = meshletHeapAllocations.insert_or_assign(resourceIt->second, allocation).first;
        }
        const MeshletHeapAllocation& allocation = allocationIt->second;
        firstMeshlets.emplace(resourceIt->second, allocation.firstMeshlet);
        firstMeshletClusters.emplace(resourceIt->second, allocation.firstCluster);
        if (needsUpload)
            meshletUploads.push_back({mesh, geometry->second, allocation});
    }
    globalMeshletCount = meshletHeapHighWater;
    // Same growth policy as the vertex/index heaps: generous headroom for
    // small heaps, 32 MiB pages once a heap is large. A flat 1.5x left a
    // third of the ~330 MiB meshlet heaps of a city scene empty.
    const auto heapCapacityBytes = [](const VkDeviceSize required) {
        constexpr VkDeviceSize smallLimit = 16ULL * 1024 * 1024;
        constexpr VkDeviceSize largeLimit = 128ULL * 1024 * 1024;
        constexpr VkDeviceSize page = 32ULL * 1024 * 1024;
        if (required < smallLimit)
            return required + required / 2 + 1;
        if (required < largeLimit)
            return required + required / 4 + 1;
        return ((required + page - 1) / page) * page;
    };
    const auto ensureMeshletHeap = [&](Buffer& buffer, const std::uint32_t required, const VkDeviceSize elementSize) {
        const VkDeviceSize requiredBytes = elementSize * std::max(1U, required);
        if (buffer.handle() != VK_NULL_HANDLE && buffer.size() >= requiredBytes)
            return false;
        const VkDeviceSize capacity = heapCapacityBytes(requiredBytes);
        buffer.createDeviceLocalEmpty(device, capacity - capacity % elementSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                      vulkanDevice.allocator());
        return true;
    };
    const bool meshletHeapReallocated =
        ensureMeshletHeap(meshletBuffer, meshletHeapHighWater, sizeof(Culling::GpuMeshlet)) |
        ensureMeshletHeap(meshletClusterBuffer, meshletClusterHeapHighWater, sizeof(Culling::GpuMeshletCluster)) |
        ensureMeshletHeap(meshletVertexBuffer, meshletVertexHeapHighWater, sizeof(std::uint32_t)) |
        ensureMeshletHeap(meshletTriangleBuffer, meshletTriangleHeapHighWater, sizeof(std::uint32_t));
    if (meshletHeapReallocated) {
        // A capacity increase replaces all four backing buffers. Their
        // stable offsets remain valid, but every live allocation must
        // be restored once into the enlarged heap.
        meshletUploads.clear();
        meshletUploads.reserve(uniqueMeshes.size());
        for (const Mesh* mesh : uniqueMeshes) {
            const auto resource = meshResources.find(mesh);
            const auto geometry = resource == meshResources.end() ? geometryHeapAllocations.end()
                                                                  : geometryHeapAllocations.find(resource->second);
            const auto allocation = resource == meshResources.end() ? meshletHeapAllocations.end()
                                                                    : meshletHeapAllocations.find(resource->second);
            if (geometry != geometryHeapAllocations.end() && allocation != meshletHeapAllocations.end() &&
                !mesh->meshlets.empty())
                meshletUploads.push_back({mesh, geometry->second, allocation->second});
        }
    }
    for (const MeshletUpload& upload : meshletUploads) {
        std::vector<Culling::GpuMeshlet> meshlets;
        std::vector<Culling::GpuMeshletCluster> clusters;
        std::vector<std::uint32_t> vertices;
        std::vector<std::uint32_t> triangles;
        meshlets.reserve(upload.allocation.meshletCount);
        clusters.reserve(upload.allocation.clusterCount);
        vertices.reserve(upload.allocation.vertexIndexCount);
        triangles.reserve(upload.allocation.triangleCount);
        if (!Culling::appendMeshletPayload(*upload.mesh, upload.geometry.firstVertex, meshlets, vertices, triangles) ||
            !Culling::appendMeshletClusterPayload(*upload.mesh, upload.allocation.firstMeshlet, clusters) ||
            meshlets.size() != upload.allocation.meshletCount || clusters.size() != upload.allocation.clusterCount ||
            vertices.size() != upload.allocation.vertexIndexCount ||
            triangles.size() != upload.allocation.triangleCount) {
            throw std::runtime_error("Invalid meshlet payload during GPU scene upload");
        }
        // Meshlets are cut sequentially from each render section's index
        // range (build_meshlets), so their triangles already sit, in order,
        // in the shared index heap. Record each meshlet's first index there
        // (material.y): indexed meshlet draws then read the index heap
        // instead of a second, meshlet-ordered copy of every index.
        {
            const Mesh& mesh = *upload.mesh;
            // Automatic LOD meshlets follow the full-detail ones.
            const std::uint32_t baseMeshlets = lod0_meshlet_count(mesh);
            const auto sectionsCoverMeshlets = [&] {
                if (mesh.renderSections.empty())
                    return false;
                std::uint32_t next = 0;
                for (const Mesh::RenderSection& section : mesh.renderSections) {
                    if (section.firstMeshlet != next || section.meshletCount > baseMeshlets - next)
                        return false;
                    next += section.meshletCount;
                }
                return next == baseMeshlets;
            };
            const auto assignStreamRange = [&](const std::vector<std::uint32_t>& sourceIndices,
                                               const std::uint32_t heapFirstIndex, const std::uint32_t firstMeshlet,
                                               const std::uint32_t meshletCount, const std::uint32_t firstIndex,
                                               const std::uint32_t indexCount) {
                if (meshletCount == 0)
                    return;
                const std::uint32_t baseTriangle = meshlets[firstMeshlet].range.z;
                for (std::uint32_t m = firstMeshlet; m < firstMeshlet + meshletCount; ++m) {
                    Culling::GpuMeshlet& meshlet = meshlets[m];
                    const std::uint64_t local = 3ULL * (meshlet.range.z - baseTriangle);
                    if (meshlet.range.z < baseTriangle || local + 3ULL * meshlet.range.w > indexCount)
                        throw std::runtime_error("Meshlet triangles exceed their render section");
                    const std::size_t meshIndex = firstIndex + static_cast<std::size_t>(local);
                    for (std::uint32_t triangle = 0; triangle < meshlet.range.w; ++triangle) {
                        const std::uint32_t packed = triangles[meshlet.range.z + triangle];
                        for (std::uint32_t corner = 0; corner < 3U; ++corner) {
                            const std::uint32_t vertex =
                                vertices[meshlet.range.x + ((packed >> (8U * corner)) & 0xffU)];
                            if (vertex != upload.geometry.firstVertex + sourceIndices[meshIndex + 3U * triangle + corner])
                                throw std::runtime_error("Meshlet triangle order diverges from the index buffer");
                        }
                    }
                    meshlet.material.y = heapFirstIndex + static_cast<std::uint32_t>(meshIndex);
                }
            };
            const auto assignRange = [&](const std::uint32_t firstMeshlet, const std::uint32_t meshletCount,
                                         const std::uint32_t firstIndex, const std::uint32_t indexCount) {
                assignStreamRange(mesh.indices, upload.geometry.firstIndex, firstMeshlet, meshletCount, firstIndex,
                                  indexCount);
            };
            if (sectionsCoverMeshlets()) {
                for (const Mesh::RenderSection& section : mesh.renderSections)
                    assignRange(section.firstMeshlet, section.meshletCount, section.firstIndex, section.indexCount);
            } else {
                assignRange(0U, baseMeshlets, 0U, static_cast<std::uint32_t>(mesh.indices.size()));
            }
            // Each LOD level is a contiguous run of Mesh::lodIndices, stored
            // in the index heap directly after the base indices.
            const auto lodHeapFirst = upload.geometry.firstIndex + static_cast<std::uint32_t>(mesh.indices.size());
            for (const MeshletClusterNode& node : mesh.meshletClusters) {
                if (is_meshlet_lod_node(node))
                    assignStreamRange(mesh.lodIndices, lodHeapFirst, node.firstMeshlet, node.meshletCount,
                                      node.reserved[1], node.reserved[2]);
            }
        }
        // appendMeshletPayload/ClusterPayload are also used by the
        // cooker and therefore append relative to their destination.
        // Rebase this standalone upload into the persistent heap.
        for (Culling::GpuMeshlet& meshlet : meshlets) {
            meshlet.range.x += upload.allocation.firstVertexIndex;
            meshlet.range.z += upload.allocation.firstTriangle;
        }
        for (Culling::GpuMeshletCluster& cluster : clusters)
            cluster.range.x += upload.allocation.firstCluster;
        meshletBuffer.uploadDeviceLocal(meshlets.data(), sizeof(Culling::GpuMeshlet) * meshlets.size(),
                                        sizeof(Culling::GpuMeshlet) * upload.allocation.firstMeshlet, commandPool,
                                        vulkanDevice.graphicsQueue());
        meshletClusterBuffer.uploadDeviceLocal(clusters.data(), sizeof(Culling::GpuMeshletCluster) * clusters.size(),
                                               sizeof(Culling::GpuMeshletCluster) * upload.allocation.firstCluster,
                                               commandPool, vulkanDevice.graphicsQueue());
        meshletVertexBuffer.uploadDeviceLocal(vertices.data(), sizeof(std::uint32_t) * vertices.size(),
                                              sizeof(std::uint32_t) * upload.allocation.firstVertexIndex, commandPool,
                                              vulkanDevice.graphicsQueue());
        meshletTriangleBuffer.uploadDeviceLocal(triangles.data(), sizeof(std::uint32_t) * triangles.size(),
                                                sizeof(std::uint32_t) * upload.allocation.firstTriangle, commandPool,
                                                vulkanDevice.graphicsQueue());
    }
    // Descriptors change only on heap growth, never for an ordinary
    // streamed asset upload.
    if ((meshletHeapReallocated || vertexHeapReallocated) && cullingDescriptorPool != VK_NULL_HANDLE) {
        for (std::uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame)
            refreshGPUSceneDescriptors(frame);
    }
    registry.view<Transform, MeshRenderer>([&](const Entity entity, const Transform&, MeshRenderer& renderer) {
        const auto source = renderer.mesh.source();
        if (!renderer.hasRenderableMesh() || !source) {
            return;
        }

        const Mesh* const mesh = source.get();
        const MeshAssetMetadata& metadata = renderer.mesh.resource()->metadata;
        const MeshUploadRecord& planned = rendererUploads.at(entity);
        // Geometry and meshlets are keyed by the first resource seen for a
        // source Mesh (see meshResources). Two handles to one cached model --
        // the same asset added twice, or a prefab of a model already in the
        // scene -- must both resolve through that key; looking up their own
        // resource threw std::out_of_range and aborted the scene sync.
        const void* const geometryKey = meshResources.at(mesh);
        renderer.firstIndex = planned.firstIndex;
        const std::uint32_t firstVertex = planned.firstVertex;
        const AABB localBounds = metadata.bounds;
        // Persist the GPU range on the ECS-facing handle.  The
        // draw path can therefore stop consulting MeshSourceData
        // once all batches use MeshGpuResource directly.
        if (const auto& resource = renderer.mesh.resource()) {
            resource->handle = geometryHeapMeshIds.at(geometryKey);
            resource->firstVertex = firstVertex;
            resource->vertexCount = mesh->vertexCount();
            resource->firstIndex = renderer.firstIndex;
            resource->indexCount = mesh->indexCount();
            resource->meshletCount = lod0_meshlet_count(*mesh);
            resource->firstMeshlet = firstMeshlets.contains(geometryKey) ? firstMeshlets.at(geometryKey) : 0U;
            resource->bounds = localBounds;
        }
        // Culling must use the same parent-composed matrix as the
        // instance renderer. Otherwise a child can be rendered at
        // its parent's position but culled at its local position.
        const AABB worldBounds = localBounds.transformed(worldModel(entity));
        const bool castShadow = renderer.castShadow;
        const bool overrideUsesFoliagePipeline =
            renderer.materialOverride &&
            (renderer.material.pbr.doubleSided || renderer.material.pbr.alphaMode == AlphaMode::Mask ||
             renderer.material.pbr.alphaMode == AlphaMode::Blend);
        const auto resolveShaderSlot = [&]() {
            if (const char* forced = std::getenv("GE_DEBUG_GRAPH")) { // TEMP-DEBUG
                const ShaderGraphProgram program{0x1234U, {}, forced}; // TEMP-DEBUG
                const std::uint32_t slot = view->forwardPass.registerShaderGraph(program, renderer.material.renderState); // TEMP-DEBUG
                static_cast<void>(view->lightingForwardPass.registerShaderGraph(program, renderer.material.renderState)); // TEMP-DEBUG
                return slot; // TEMP-DEBUG
            } // TEMP-DEBUG
            if (renderer.material.shaderSource == MaterialShaderSource::BuiltIn) {
                return static_cast<std::uint32_t>(materialShaderIndex(renderer.material.shader));
            }
            // An incomplete or failed Shader Graph keeps its authoring state but
            // renders with a safe built-in fallback until it cooks successfully.
            if (renderer.material.shaderProgram == 0) {
                return static_cast<std::uint32_t>(materialShaderIndex(MaterialShader::StandardPBR));
            }
            if (renderer.material.shaderProgramSpirv.empty())
                throw std::runtime_error("Shader Graph material has no cooked SPIR-V module");
            const ShaderGraphProgram program{renderer.material.shaderProgram, {}, renderer.material.shaderProgramSpirv};
            const std::uint32_t shaderSlot = view->forwardPass.registerShaderGraph(program, renderer.material.renderState);
            static_cast<void>(view->lightingForwardPass.registerShaderGraph(program, renderer.material.renderState));
            // In the single-sample editor path Scene View owns a
            // cache-compatible ForwardPass. It needs the same graph
            // pipeline registry as Game View rather than falling
            // back when an authored material is visible only there.
            if (!msaa.enabled()) {
                static_cast<void>(sceneViewportForwardPass.registerShaderGraph(program, renderer.material.renderState));
            }
            return shaderSlot;
        };
        const std::uint32_t shaderSlot = resolveShaderSlot();
        const auto pbrShaderSlot = [&](const PBRMaterial& material) -> std::uint32_t {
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
        };
        const bool virtualOcean =
            renderer.materialOverride && renderer.material.shaderSource == MaterialShaderSource::BuiltIn &&
            renderer.material.shader == MaterialShader::Water && registry.has<WaterBodyComponent>(entity) &&
            registry.get<WaterBodyComponent>(entity).type == WaterBodyType::Ocean &&
            mesh->drawRanges.size() == Water::StitchVariantCount;
        const auto appendRange = [&](const std::uint32_t rangeShaderSlot, const std::uint32_t sectionIndex,
                                     const std::uint32_t firstIndex, const std::uint32_t indexCount,
                                     const std::uint32_t firstMeshlet, const std::uint32_t meshletCount,
                                     const AABB& rangeBounds, const bool usesFoliagePipeline, const AlphaMode alphaMode,
                                     const bool twoSided, const bool forceDistinctBatch,
                                     const bool materialFromRenderer, const std::uint32_t materialIndex,
                                     const PBRMaterial& pbrMaterial) {
            AABB displacedRangeBounds = rangeBounds;
            const float paddingAmount = displacementExpansion(pbrMaterial);
            const Vec3 padding{paddingAmount, paddingAmount, paddingAmount};
            displacedRangeBounds.min -= padding;
            displacedRangeBounds.max += padding;
            const AABB rangeWorldBounds = displacedRangeBounds.transformed(worldModel(entity));
            const auto spatialCell = SceneGpuResources::cellFor(rangeWorldBounds);
            const BatchKey batchKey{
                renderer.mesh.resource().get(), sectionIndex,          rangeShaderSlot, usesFoliagePipeline, castShadow,
                renderer.shadowCacheMode,       renderer.cullingBatch, spatialCell};
            const Vec3 rangeExtent = rangeWorldBounds.max - rangeWorldBounds.min;
            const bool fitsCell = rangeExtent.x() <= SceneGpuResources::InstanceCellSize &&
                                  rangeExtent.y() <= SceneGpuResources::InstanceCellSize &&
                                  rangeExtent.z() <= SceneGpuResources::InstanceCellSize;
            // Physics-driven objects keep a dedicated draw range, so
            // crossing a cell never stretches a static spatial batch.
            const bool dynamicInstance = (registry.has<RigidbodyComponent>(entity) &&
                                          registry.get<RigidbodyComponent>(entity).type != RigidbodyType::Static) ||
                                         registry.has<CharacterControllerComponent>(entity);
            const bool canInstance = !forceDistinctBatch && !dynamicInstance &&
                                     renderer.shadowCacheMode != ShadowCacheMode::Dynamic && fitsCell &&
                                     optimizationFeatures.instancedRendering;
            auto batchIt = canInstance ? batchIndices.find(batchKey) : batchIndices.end();
            if (batchIt != batchIndices.end() &&
                instanceBatches[batchIt->second].instanceCount == SceneGpuResources::MaxInstancesPerBatch) {
                batchIndices.erase(batchIt);
                batchIt = batchIndices.end();
            }
            const bool inserted = batchIt == batchIndices.end();
            const std::size_t batchIndex = inserted ? instanceBatches.size() : batchIt->second;
            if (inserted && canInstance)
                batchIndices.emplace(batchKey, batchIndex);
            if (inserted) {
                instanceBatches.push_back(InstanceBatch{
                    .mesh = renderer.mesh.resource().get(),
                    .firstIndex = renderer.firstIndex + firstIndex,
                    .indexCount = indexCount,
                    .lod1IndexCount = 0,
                    .lod2IndexCount = 0,
                    .firstMeshlet = (firstMeshlets.contains(geometryKey) ? firstMeshlets.at(geometryKey) : 0U) +
                                    firstMeshlet,
                    .meshletCount = meshletCount,
                    .firstMeshletCluster =
                        firstMeshletClusters.contains(geometryKey) ? firstMeshletClusters.at(geometryKey) : 0U,
                    .meshletClusterRoot = firstMeshletClusters.contains(geometryKey)
                                              ? firstMeshletClusters.at(geometryKey) +
                                                    (sectionIndex < mesh->renderSections.size()
                                                         ? mesh->renderSections[sectionIndex].meshletClusterRoot
                                                         : mesh->meshletClusterRoot)
                                              : 0U,
                    .lodChain = [&]() -> std::uint32_t {
                        if (!firstMeshletClusters.contains(geometryKey) || sectionIndex >= mesh->renderSections.size())
                            return 0U;
                        const std::uint32_t root = mesh->renderSections[sectionIndex].meshletClusterRoot;
                        if (root >= mesh->meshletClusters.size())
                            return 0U;
                        const MeshletClusterNode& node = mesh->meshletClusters[root];
                        if (is_meshlet_lod_node(node) || node.reserved[0] == 0U)
                            return 0U;
                        // A batch covering only part of a section cannot swap
                        // its meshlets for a whole-section level.
                        if (meshletCount != mesh->renderSections[sectionIndex].meshletCount)
                            return 0U;
                        return firstMeshletClusters.at(geometryKey) + node.reserved[0];
                    }(),
                    .firstInstance = static_cast<uint32_t>(renderables.size()),
                    .instanceCount = 0,
                    .shaderSlot = rangeShaderSlot,
                    // Glass transmits light; it is not an opaque shadow caster.
                    .castShadow = castShadow && rangeShaderSlot != GlassProgramSlot,
                    .shadowCacheMode = renderer.shadowCacheMode,
                    // The foliage stream is drawn after opaque geometry. Route
                    // blend here until transparent draws have a sorted stream.
                    .twoSided = twoSided,
                    .foliagePipeline = usesFoliagePipeline,
                    .displacedGeometry = paddingAmount > 1.0e-6F,
                    .alphaMode = alphaMode,
                    .worldBounds = rangeWorldBounds,
                });
                sceneGpu.batchRenderableIndices.emplace_back();
            }
            InstanceBatch& batch = instanceBatches[batchIndex];
            batch.displacedGeometry = batch.displacedGeometry || paddingAmount > 1.0e-6F;
            if (batch.instanceCount == 0) {
                batch.worldBounds = rangeWorldBounds;
            } else {
                batch.worldBounds.min = Vec3{std::min(batch.worldBounds.min.x(), rangeWorldBounds.min.x()),
                                             std::min(batch.worldBounds.min.y(), rangeWorldBounds.min.y()),
                                             std::min(batch.worldBounds.min.z(), rangeWorldBounds.min.z())};
                batch.worldBounds.max = Vec3{std::max(batch.worldBounds.max.x(), rangeWorldBounds.max.x()),
                                             std::max(batch.worldBounds.max.y(), rangeWorldBounds.max.y()),
                                             std::max(batch.worldBounds.max.z(), rangeWorldBounds.max.z())};
            }
            ++batch.instanceCount;
            renderables.push_back({.entity = entity,
                                   .geometryLocalBounds = rangeBounds,
                                   .localBounds = displacedRangeBounds,
                                   .worldBounds = rangeWorldBounds,
                                   .batchIndex = batchIndex,
                                   .spatialCell = spatialCell,
                                   .firstVertex = firstVertex,
                                   .vertexCount = mesh->vertexCount(),
                                   .sectionIndex = sectionIndex,
                                   .materialIndex = materialIndex,
                                   .displacementBoundsPadding = paddingAmount,
                                   .sourceDisplacementBoundsPadding = paddingAmount,
                                   .materialFromRenderer = materialFromRenderer,
                                   .dynamic = dynamicInstance || renderer.shadowCacheMode == ShadowCacheMode::Dynamic});
            const std::size_t renderableIndex = renderables.size() - 1;
            sceneGpu.batchRenderableIndices[batchIndex].push_back(renderableIndex);
            sceneGpu.renderableIndices[entity].push_back(renderableIndex);
            sceneMinimum = glm::min(sceneMinimum, rangeWorldBounds.min.native());
            sceneMaximum = glm::max(sceneMaximum, rangeWorldBounds.max.native());
        };
        if (virtualOcean) {
            // Virtual-ocean pages are owned by VirtualWaterRenderer. Keep exactly one
            // zero-index generic record so the shared scene instance/material streams
            // retain this entity without sending its 448 pages through generic culling.
            AABB oceanBounds{
                .min = {-Water::OceanExtents.back(), -2.0F, -Water::OceanExtents.back()},
                .max = {Water::OceanExtents.back(), 2.0F, Water::OceanExtents.back()},
            };
            appendRange(shaderSlot, 0, 0, 0, 0, 0, oceanBounds, overrideUsesFoliagePipeline,
                        renderer.material.pbr.alphaMode, renderer.material.pbr.doubleSided, false, true, 0,
                        renderer.material.pbr);
        } else if (!metadata.sections.empty()) {
            for (std::uint32_t sectionIndex = 0; sectionIndex < metadata.sections.size(); ++sectionIndex) {
                const Mesh::RenderSection& section = metadata.sections[sectionIndex];
                const PBRMaterial& material = section.materialIndex < metadata.materials.size()
                                                  ? metadata.materials[section.materialIndex]
                                                  : PBRMaterial{};
                const bool usesRendererMaterial =
                    metadata.materials.empty() || (renderer.materialOverride && section.materialIndex == 0);
                const PBRMaterial& effectiveMaterial = usesRendererMaterial ? renderer.material.pbr : material;
                const bool usesFoliagePipeline = usesRendererMaterial
                                                     ? overrideUsesFoliagePipeline
                                                     : (material.doubleSided || material.alphaMode == AlphaMode::Mask ||
                                                        material.alphaMode == AlphaMode::Blend);
                appendRange(pbrShaderSlot(effectiveMaterial), sectionIndex, section.firstIndex, section.indexCount,
                            section.firstMeshlet, section.meshletCount, section.localBounds, usesFoliagePipeline,
                            effectiveMaterial.alphaMode, effectiveMaterial.doubleSided, false,
                            metadata.materials.empty(), metadata.materials.empty() ? 0U : section.materialIndex,
                            effectiveMaterial);
            }
        } else {
            appendRange(pbrShaderSlot(renderer.material.pbr), 0, 0, metadata.indexCount, 0, metadata.meshletCount,
                        localBounds, overrideUsesFoliagePipeline, renderer.material.pbr.alphaMode,
                        renderer.material.pbr.doubleSided, false, true, 0, renderer.material.pbr);
        }
    });

    // Indirect draws address a contiguous instance range. Build that
    // range after grouping, since registry iteration interleaves cells
    // and mesh types. Rebuild both lookup tables for the new indices.
    if (!renderables.empty()) {
        std::vector<RenderableRecord> ordered;
        ordered.reserve(renderables.size());
        sceneGpu.renderableIndices.clear();
        for (std::size_t batchIndex = 0; batchIndex < instanceBatches.size(); ++batchIndex) {
            auto& indices = sceneGpu.batchRenderableIndices[batchIndex];
            instanceBatches[batchIndex].firstInstance = static_cast<std::uint32_t>(ordered.size());
            for (std::size_t& index : indices) {
                const std::size_t newIndex = ordered.size();
                ordered.push_back(std::move(renderables[index]));
                sceneGpu.renderableIndices[ordered.back().entity].push_back(newIndex);
                index = newIndex;
            }
        }
        for (RenderableRecord& record : renderables) {
            if (!record.waterOnly)
                continue;
            const std::size_t newIndex = ordered.size();
            sceneGpu.renderableIndices[record.entity].push_back(newIndex);
            ordered.push_back(std::move(record));
        }
        renderables = std::move(ordered);
    }
    for (std::size_t index = 0; index < renderables.size(); ++index) {
        if (!renderables[index].waterOnly)
            sceneGpu.cellRenderableIndices[renderables[index].spatialCell].insert(index);
    }

    // Painted grass stays compact in the ECS and is expanded into
    // spatially-local GPU batches.  A single terrain-wide batch has
    // an AABB as large as the whole terrain, so frustum culling can
    // never reject it: every blade is drawn even when most grass is
    // behind the camera.  Small contiguous clusters retain instanced
    // draws while giving the GPU culler useful bounds.
    registry.view<Transform, TerrainGrassComponent>([&](const Entity entity, const Transform& terrainTransform,
                                                        TerrainGrassComponent& grass) {
        if (!grass.hasPrefab() || grass.instances.empty())
            return;
        auto& gpuIndices = sceneGpu.grassInstanceGpuIndices[entity];
        gpuIndices.assign(grass.instances.size(), std::numeric_limits<std::uint32_t>::max());
        const Mesh* mesh = grass.mesh.get();
        MeshUploadRecord upload = grassUploads.at(entity);
        upload.localBounds = {
            .min = Vec3{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                        std::numeric_limits<float>::max()},
            .max = Vec3{std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                        std::numeric_limits<float>::lowest()},
        };
        for (const Vertex& vertex : mesh->vertices) {
            upload.localBounds.min = Vec3{glm::min(upload.localBounds.min.native(), vertex.position.native())};
            upload.localBounds.max = Vec3{glm::max(upload.localBounds.max.native(), vertex.position.native())};
        }

        // Authoring changes compact legacy exceptions into fixed
        // terrain chunks once. Rendering no longer rebuilds a
        // hash table and scans the complete field every frame.
        grass.rebuildChunks();

        const float horizontalTerrainScale =
            std::max(std::abs(terrainTransform.scale.x()), std::abs(terrainTransform.scale.z()));
        const float meshHeight = upload.localBounds.max.y() - upload.localBounds.min.y();
        // The packed renderer places vertices at root + yaw *
        // (localPosition * scale).  A radius about local origin,
        // rather than the AABB center, remains valid even for a
        // mesh whose root is not centered in its local bounds.
        const glm::vec3 maxRootExtent =
            glm::max(glm::abs(upload.localBounds.min.native()), glm::abs(upload.localBounds.max.native()));
        const float meshRootRadius = glm::length(maxRootExtent);
        for (const GrassChunk& chunk : grass.chunks) {
            AABB batchBounds{};
            float largestScale = 0.0F;
            bool firstBounds = true;
            const std::size_t end = static_cast<std::size_t>(chunk.instanceOffset) + chunk.instanceCount;
            for (std::size_t grassIndex = chunk.instanceOffset; grassIndex < end; ++grassIndex) {
                const auto& item = grass.instances[grassIndex];
                const Transform local{.position = item.position,
                                      .rotation = Vec3{0.0F, item.yaw, 0.0F},
                                      .scale = Vec3{item.scale, item.scale, item.scale}};
                const glm::mat4 model = terrainTransform.matrix().native() * local.matrix().native();
                const AABB world = upload.localBounds.transformed(model);
                if (firstBounds) {
                    batchBounds = world;
                    firstBounds = false;
                } else {
                    batchBounds.min = Vec3{glm::min(batchBounds.min.native(), world.min.native())};
                    batchBounds.max = Vec3{glm::max(batchBounds.max.native(), world.max.native())};
                }
                largestScale = std::max(largestScale, item.scale);
            }
            // The angle clamp guarantees a maximum horizontal
            // reach of height * sin(60 degrees). Keep a small
            // margin for the mesh's authored width.
            const float bendExpansion = meshHeight * largestScale * horizontalTerrainScale * 0.9F;
            batchBounds.min.setX(batchBounds.min.x() - bendExpansion);
            batchBounds.min.setZ(batchBounds.min.z() - bendExpansion);
            batchBounds.max.setX(batchBounds.max.x() + bendExpansion);
            batchBounds.max.setZ(batchBounds.max.z() + bendExpansion);
            // Grass is represented exclusively by packed records;
            // it must never enter renderables/instanceBatches.
            const std::uint32_t packedOffset = static_cast<std::uint32_t>(sceneGpu.grassInstances.size());
            const float extentX = std::max(batchBounds.max.x() - batchBounds.min.x(), 1.0e-4F);
            const float extentZ = std::max(batchBounds.max.z() - batchBounds.min.z(), 1.0e-4F);
            const float extent = std::max(extentX, extentZ);
            const auto packUnorm16 = [](const float value) {
                return static_cast<std::uint32_t>(std::round(std::clamp(value, 0.0F, 1.0F) * 65535.0F));
            };
            const auto packHalf = [](const float value) { return glm::packHalf1x16(value); };
            for (std::size_t grassIndex = chunk.instanceOffset; grassIndex < end; ++grassIndex) {
                const auto& item = grass.instances[grassIndex];
                const Transform local{.position = item.position,
                                      .rotation = Vec3{0.0F, item.yaw, 0.0F},
                                      .scale = Vec3{item.scale, item.scale, item.scale}};
                const glm::mat4 model = terrainTransform.matrix().native() * local.matrix().native();
                const glm::vec3 worldPosition{model[3]};
                const std::uint32_t packedX = packUnorm16((worldPosition.x - batchBounds.min.x()) / extent);
                const std::uint32_t packedZ = packUnorm16((worldPosition.z - batchBounds.min.z()) / extent);
                // Terrain authoring stores yaw in degrees.
                const std::uint32_t packedYaw = packUnorm16(item.yaw / 360.0F);
                const std::uint32_t seed = static_cast<std::uint32_t>(grassIndex) & 0xffffU;
                sceneGpu.grassInstances.push_back({
                    .packedXZ = packedX | (packedZ << 16U),
                    .packedYRotation = packHalf(worldPosition.y) | (packedYaw << 16U),
                    .packedScaleSeed = packHalf(item.scale) | (seed << 16U),
                    // The shader resolves its cluster through
                    // this field; grassType remains in the
                    // cluster record for batching/variants.
                    .flags = static_cast<std::uint32_t>(sceneGpu.grassClusters.size()),
                });
                const auto packDeformation = [](const float bendX, const float bendZ, const float trampled) {
                    const auto snorm8 = [](const float value) {
                        return static_cast<std::uint32_t>(
                            static_cast<std::uint8_t>(std::lround(std::clamp(value, -1.0F, 1.0F) * 127.0F)));
                    };
                    const auto unorm8 = [](const float value) {
                        return static_cast<std::uint32_t>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F));
                    };
                    return snorm8(bendX) | (snorm8(bendZ) << 8U) | (unorm8(trampled) << 16U);
                };
                const std::uint32_t deformation = packDeformation(item.bendX, item.bendZ, item.trampled);
                sceneGpu.grassDeformations.push_back({deformation, deformation});
                gpuIndices[grassIndex] = static_cast<std::uint32_t>(sceneGpu.grassDeformations.size() - 1);
            }
            sceneGpu.grassClusters.push_back({
                .originExtent = {batchBounds.min.x(), batchBounds.min.z(), extent, meshRootRadius},
                .instanceRange = {packedOffset, chunk.instanceCount, 0U, grass.grassType},
                .draw = {upload.firstIndex, mesh->indexCount(), 0U,
                         glm::packHalf1x16((batchBounds.min.y() + batchBounds.max.y()) * 0.5F) |
                             (glm::packHalf1x16((batchBounds.max.y() - batchBounds.min.y()) * 0.5F) << 16U)},
                .bladeShape = {upload.localBounds.min.y(), std::max(meshHeight, 1.0e-4F), 1.0F, glm::radians(60.0F)},
            });
            sceneGpu.grassClusterEntities.push_back(entity);
            sceneMinimum = glm::min(sceneMinimum, batchBounds.min.native());
            sceneMaximum = glm::max(sceneMaximum, batchBounds.max.native());
        }
    });

    // An editor scene is allowed to be empty.  Render passes still
    // bind vertex/index/instance/material buffers even when there are
    // no draw calls, so keep one harmless dummy element in each GPU
    // buffer instead of failing scene synchronization after deleting
    // the final mesh object.
    if (vertexCount == 0 || indexCount == 0) {
        constexpr Vertex dummyVertex{};
        constexpr std::uint32_t dummyIndex = 0;
        hasShadowCasters = false;
        sceneCenter = Vec3{};
        sceneRadius = 1.0F;
        vertexBuffer.createDeviceLocal(vulkanDevice.physical(), device, &dummyVertex, sizeof(dummyVertex),
                                       VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, commandPool, vulkanDevice.graphicsQueue(),
                                       vulkanDevice.allocator());
        indexBuffer.createDeviceLocal(vulkanDevice.physical(), device, &dummyIndex, sizeof(dummyIndex),
                                      VK_BUFFER_USAGE_INDEX_BUFFER_BIT, commandPool, vulkanDevice.graphicsQueue(),
                                      vulkanDevice.allocator());
        // A mesh-free water scene still needs its renderer-owned
        // transform slots uploaded for VirtualWaterRenderer.
        if (!renderables.empty())
            createInstanceBuffer();
        [[maybe_unused]] const UploadTicket ticket = uploadBatch.submit();
        return;
    }

    hasShadowCasters = !sceneGpu.grassInstances.empty();
    for (const InstanceBatch& batch : instanceBatches) {
        if (batch.castShadow) {
            hasShadowCasters = true;
            break;
        }
    }

    const glm::vec3 center = (sceneMinimum + sceneMaximum) * 0.5F;
    const glm::vec3 halfExtent = (sceneMaximum - sceneMinimum) * 0.5F;
    sceneCenter = Vec3{center};
    sceneRadius = std::max({halfExtent.x, halfExtent.y, halfExtent.z, 1.0F});

    // Compute generation samples the same normalized height data used
    // by TerrainComponent::sampleHeight.  The first terrain is the
    // active grass domain; scenes with several terrains receive one
    // grass component/renderer domain per future extension.
    grassHeightTexture.destroy();
    grassDensityTexture.destroy();
    registry.view<TerrainComponent>([&](const Entity, const TerrainComponent& terrain) {
        if (grassHeightTexture.valid() || !terrain.valid())
            return;
        std::vector<std::uint8_t> encodedHeights(terrain.sampleCount());
        const float range = std::max(terrain.maximumHeight - terrain.minimumHeight, 1.0e-6F);
        for (std::size_t i = 0; i < encodedHeights.size(); ++i) {
            const float normalized = std::clamp((terrain.heights[i] - terrain.minimumHeight) / range, 0.0F, 1.0F);
            encodedHeights[i] = static_cast<std::uint8_t>(std::round(normalized * 255.0F));
        }
        grassHeightTexture.create(vulkanDevice.physical(), device, commandPool, vulkanDevice.graphicsQueue(),
                                  terrain.resolution, terrain.resolution, encodedHeights, TextureColorSpace::Linear,
                                  false, vulkanDevice.allocator(), TexturePixelFormat::R8);
        // Preserve existing terrain scenes: until the editor exposes a
        // paintable density layer, every valid terrain texel is a
        // candidate and the compute shader's chunk density controls
        // coverage. Roads/water can later write zero into this map.
        std::vector<std::uint8_t> density(terrain.sampleCount(), 255U);
        grassDensityTexture.create(vulkanDevice.physical(), device, commandPool, vulkanDevice.graphicsQueue(),
                                   terrain.resolution, terrain.resolution, density, TextureColorSpace::Linear, false,
                                   vulkanDevice.allocator(), TexturePixelFormat::R8);
    });
    rayTracingBlasDirty = vulkanDevice.supportsRayQuery();
    clusterGeometryDirty = true;
    const auto heapMetrics = [](const Buffer& buffer, const std::uint32_t highWater, const VkDeviceSize elementBytes,
                                const std::vector<GeometryHeapRange>& freeRanges, const VkDeviceSize liveBytes) {
        const VkDeviceSize committed = buffer.size();
        const VkDeviceSize free = committed > liveBytes ? committed - liveBytes : 0;
        VkDeviceSize largest = committed > elementBytes * highWater ? committed - elementBytes * highWater : 0;
        for (const auto& range : freeRanges)
            largest = std::max(largest, elementBytes * range.count);
        const std::uint32_t fragmentation =
            free == 0 ? 0 : static_cast<std::uint32_t>(100 * (free - std::min(free, largest)) / free);
        return std::to_string(liveBytes) + "/" + std::to_string(committed) + " free=" + std::to_string(free) +
               " largest=" + std::to_string(largest) + " fragmentation=" + std::to_string(fragmentation) + "%";
    };
    VkDeviceSize liveVertexBytes = 0;
    VkDeviceSize liveIndexBytes = 0;
    for (const auto& [key, allocation] : geometryHeapAllocations) {
        (void)key;
        liveVertexBytes += static_cast<VkDeviceSize>(allocation.vertexCount) * sizeof(GpuVertex);
        liveIndexBytes += static_cast<VkDeviceSize>(allocation.indexCount) * sizeof(std::uint32_t);
    }
    Diagnostics::instance().report(DiagnosticSeverity::Info,
                                   "[GeometryHeap] vertex live/committed=" +
                                       heapMetrics(vertexBuffer, geometryHeapVertexHighWater, sizeof(GpuVertex),
                                                   geometryHeapFreeVertices, liveVertexBytes) +
                                       ", index live/committed=" +
                                       heapMetrics(indexBuffer, geometryHeapIndexHighWater, sizeof(std::uint32_t),
                                                   geometryHeapFreeIndices, liveIndexBytes) +
                                       (compactGeometryHeap ? ", compacted" : ""),
                                   {.subsystem = "Renderer"});
    [[maybe_unused]] const UploadTicket ticket = uploadBatch.submit();
}

void createInstanceBuffer() {
    // Resource creation can happen before the first render frame, so
    // establish the same transform stage used by the frame pipeline.
    TransformSystem::updateDirty(registry);
    instanceModels.resize(renderables.size());
    // updateRenderableBuffers() initializes the current transform
    // stream and preserves the prior pose for each changed record.
    previousInstanceTransforms.resize(renderables.size());
    // All sections of an entity share its material table. Geometry is
    // sectioned for culling, not duplicated material ownership.
    std::uint32_t nextMaterialOffset = 0;
    std::unordered_map<Entity, std::uint32_t> renderableMaterialOffsets;
    for (RenderableRecord& record : renderables) {
        const auto [it, inserted] = renderableMaterialOffsets.try_emplace(record.entity, nextMaterialOffset);
        if (inserted)
            nextMaterialOffset += materialSlots;
        record.materialTableOffset = it->second;
    }
    std::unordered_map<Entity, std::uint32_t> grassMaterialOffsets;
    registry.view<TerrainGrassComponent>([&](const Entity entity, const TerrainGrassComponent& grass) {
        if (!grass.hasPrefab() || grass.instances.empty())
            return;
        grassMaterialOffsets.emplace(entity, nextMaterialOffset);
        nextMaterialOffset += materialSlots;
    });
    materials.resize(nextMaterialOffset);
    // Clusters inherit the same shared material table as their
    // owning TerrainGrassComponent. The grass shader consumes this
    // offset directly instead of assuming material zero.
    for (std::size_t cluster = 0; cluster < sceneGpu.grassClusters.size(); ++cluster) {
        const Entity owner = sceneGpu.grassClusterEntities[cluster];
        const auto material = grassMaterialOffsets.find(owner);
        if (material == grassMaterialOffsets.end()) {
            continue;
        }
        sceneGpu.grassClusters[cluster].instanceRange.z = material->second;
    }

    // updateRenderableBuffers() performs incremental writes for the
    // current frame.  A topology rebuild may have changed both the
    // number of records and the global material-table stride, so
    // reserve every target before it can issue any such write.
    const auto ensureDeviceLocalCapacity = [&](auto& buffers, const std::size_t requiredCount,
                                               const VkDeviceSize elementSize, const VkBufferUsageFlags usage) {
        const std::size_t minimumCount = std::max<std::size_t>(1, requiredCount);
        for (Buffer& buffer : buffers) {
            const std::size_t oldCapacity = static_cast<std::size_t>(buffer.size() / elementSize);
            // Headroom lets incremental topology syncs append records
            // without reallocating (renderer_backend_topology.inl).
            const std::size_t capacity =
                std::max(minimumCount * 2U + 1024U, oldCapacity + oldCapacity / 2U);
            // Restore the headroom after every rebuild, not only when the records outgrew the buffer:
            // a compacted scene that kept its old (nearly full) buffer would fall back to the next rebuild at once.
            if (buffer.handle() == VK_NULL_HANDLE || oldCapacity < minimumCount + minimumCount / 2U + 512U) {
                buffer.createDeviceLocalEmpty(device, capacity * elementSize, usage, vulkanDevice.allocator());
            }
        }
    };
    ensureDeviceLocalCapacity(instanceBuffers, instanceModels.size(), sizeof(RendererInstanceData),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    if (antialiasingLevel == AntialiasingLevel::TAA) {
        const std::size_t minimumCount = std::max<std::size_t>(1, previousInstanceTransforms.size());
        for (std::size_t frame = 0; frame < previousTransformBuffers.size(); ++frame) {
            Buffer& current = previousTransformBuffers[frame];
            const std::size_t oldCapacity =
                static_cast<std::size_t>(current.size() / sizeof(RendererPreviousTransformData));
            if (current.handle() == VK_NULL_HANDLE || oldCapacity < minimumCount + minimumCount / 2U + 512U) {
                Buffer replacement;
                const std::size_t capacity =
                    std::max(minimumCount * 2U + 1024U, oldCapacity + oldCapacity / 2U);
                replacement.createDeviceLocalEmpty(device, capacity * sizeof(RendererPreviousTransformData),
                                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vulkanDevice.allocator());
                if (current.handle() != VK_NULL_HANDLE) {
                    deferredPreviousTransformBuffers[frame].emplace_back(std::move(current));
                }
                current = std::move(replacement);
            }
        }
    }
    // Every entity owns materialSlots entries: reserve whole entities.
    ensureDeviceLocalCapacity(materialBuffers, materials.size() + std::size_t{512} * materialSlots,
                              sizeof(GPUMaterialData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    updateRenderableBuffers();
    // Packed grass has no RenderableRecord. Populate its shared
    // material ranges directly from TerrainGrassComponent instead.
    registry.view<TerrainGrassComponent>([&](const Entity entity, const TerrainGrassComponent& grass) {
        const auto offsetIt = grassMaterialOffsets.find(entity);
        if (!grass.hasPrefab() || offsetIt == grassMaterialOffsets.end())
            return;
        const Mesh& mesh = *grass.mesh;
        for (std::uint32_t slot = 0; slot < materialSlots; ++slot) {
            const PBRMaterial source = mesh.materials.empty()
                                           ? grass.material
                                           : (slot < mesh.materials.size() ? mesh.materials[slot] : PBRMaterial{});
            materials[offsetIt->second + slot] = packMaterial(source, mesh);
        }
    });
    for (std::size_t index = 0; index < instanceModels.size(); ++index) {
        const RendererInstanceData& model = instanceModels[index];
        previousInstanceTransforms[index] = {
            .previousPosition = glm::vec4{glm::vec3{model.positionMaterial}, 0.0F},
            .previousRotation = model.rotation,
            .previousScale = model.scaleBase,
        };
    }
    const bool ownsRenderableUploadBatch = !uploadContext.recording();
    if (ownsRenderableUploadBatch)
        uploadContext.begin();
    for (Buffer& buffer : instanceBuffers) {
        const VkDeviceSize required = sizeof(RendererInstanceData) * std::max<std::size_t>(1, instanceModels.size());
        if (buffer.handle() == VK_NULL_HANDLE || buffer.size() < required) {
            buffer.createDeviceLocalEmpty(device, required + required / 2U,
                                          VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                          vulkanDevice.allocator());
        }
        if (!instanceModels.empty()) {
            buffer.uploadDeviceLocal(instanceModels.data(), sizeof(RendererInstanceData) * instanceModels.size(), 0,
                                     commandPool, vulkanDevice.graphicsQueue());
        }
    }
    if (antialiasingLevel == AntialiasingLevel::TAA) {
        for (Buffer& buffer : previousTransformBuffers) {
            const VkDeviceSize required =
                sizeof(RendererPreviousTransformData) * std::max<std::size_t>(1, previousInstanceTransforms.size());
            if (buffer.handle() == VK_NULL_HANDLE || buffer.size() < required) {
                buffer.createDeviceLocalEmpty(device, required + required / 2U, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                              vulkanDevice.allocator());
            }
            if (!previousInstanceTransforms.empty()) {
                buffer.uploadDeviceLocal(previousInstanceTransforms.data(),
                                         sizeof(RendererPreviousTransformData) * previousInstanceTransforms.size(), 0,
                                         commandPool, vulkanDevice.graphicsQueue());
            }
        }
    } else {
        for (std::size_t frame = 0; frame < previousTransformBuffers.size(); ++frame) {
            Buffer& current = previousTransformBuffers[frame];
            if (current.handle() != VK_NULL_HANDLE) {
                deferredPreviousTransformBuffers[frame].emplace_back(std::move(current));
            }
        }
    }
    // Binding 6 is part of the forward/shadow descriptor contract and
    // therefore must exist before createShadowPass(). The first half
    // is an identity map for ordinary draws; compute appends compact
    // grass indices in the second half.
    const std::size_t instanceCount = std::max<std::size_t>(1, instanceModels.size());
    std::vector<std::uint32_t> instanceIndexMap(instanceCount * 2U, 0U);
    for (std::uint32_t index = 0; index < instanceCount; ++index)
        instanceIndexMap[index] = index;
    const VkDeviceSize compactGrassInstancesRequired = sizeof(std::uint32_t) * instanceIndexMap.size();
    constexpr VkBufferUsageFlags compactGrassInstancesUsage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    for (Buffer& buffer : compactGrassInstanceBuffers) {
        if (buffer.handle() == VK_NULL_HANDLE) {
            buffer.createDeviceLocal(vulkanDevice.physical(), device, instanceIndexMap.data(),
                                     compactGrassInstancesRequired, compactGrassInstancesUsage, commandPool,
                                     vulkanDevice.graphicsQueue(), vulkanDevice.allocator());
        } else if (buffer.size() >= compactGrassInstancesRequired) {
            buffer.uploadDeviceLocal(instanceIndexMap.data(), compactGrassInstancesRequired, 0, commandPool,
                                     vulkanDevice.graphicsQueue());
        } else {
            // Preserve the old allocation until its upload has
            // completed; Buffer move-assignment retires it safely.
            Buffer replacement;
            const VkDeviceSize capacity = compactGrassInstancesRequired + compactGrassInstancesRequired / 2U;
            replacement.createDeviceLocalEmpty(device, capacity, compactGrassInstancesUsage, vulkanDevice.allocator());
            replacement.uploadDeviceLocal(instanceIndexMap.data(), compactGrassInstancesRequired, 0, commandPool,
                                          vulkanDevice.graphicsQueue());
            buffer = std::move(replacement);
        }
    }
    for (Buffer& buffer : materialBuffers) {
        const VkDeviceSize required = sizeof(GPUMaterialData) * std::max<std::size_t>(1, materials.size());
        if (buffer.handle() == VK_NULL_HANDLE || buffer.size() < required) {
            buffer.createDeviceLocalEmpty(device, required + required / 2U, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                          vulkanDevice.allocator());
        }
        if (!materials.empty()) {
            buffer.uploadDeviceLocal(materials.data(), sizeof(GPUMaterialData) * materials.size(), 0, commandPool,
                                     vulkanDevice.graphicsQueue());
        }
    }
    displacedMaterialsDirty = true;
    if (ownsRenderableUploadBatch) {
        [[maybe_unused]] const UploadTicket ticket = uploadContext.submit();
    }

    // Every instance/material buffer has just received the complete
    // CPU snapshot, so no incremental upload is pending for it.
    for (RenderableRecord& record : renderables) {
        record.transformDirtyFrames = 0;
        record.materialDirtyFrames = 0;
    }
    for (auto& indices : dirtyTransforms)
        indices.clear();
    for (auto& indices : dirtyMaterials)
        indices.clear();

    createGPUSceneDatabaseBuffers();
    // All renderer uploads have consumed the decoded payload. A
    // MeshCollider owns a separate source reference until PhysX has
    // cooked it; procedural/editor meshes are explicitly pinned.
    releaseUploadedMeshSourceData();
}

[[nodiscard]] static GPUSceneInstanceRecord gpuSceneRecord(const GPUSceneDatabase::GPUInstance& instance) {
    glm::mat4 worldMatrix{1.0F};
    for (glm::length_t column = 0; column < 4; ++column) {
        for (glm::length_t row = 0; row < 4; ++row) {
            worldMatrix[column][row] = instance.worldMatrix[column * 4 + row];
        }
    }
    // A full snapshot includes retained, dead slots so their stable
    // IDs can be reused safely. Preserve the same GPU-visible inert
    // representation used by the incremental removal upload; otherwise
    // a rebuild would resurrect a slot whose stored flags still have
    // the visibility bit set.
    const std::uint32_t flags = instance.alive ? instance.flags : 0U;
    return {
        .worldMatrix = worldMatrix,
        .localBoundsMin = glm::vec4{instance.localBounds.min.native(), 0.0F},
        .localBoundsMax = glm::vec4{instance.localBounds.max.native(), 0.0F},
        .idsAndFlags = glm::uvec4{instance.meshId, instance.materialId, instance.objectId, flags},
        .displacementBoundsPadding = glm::vec4{instance.displacementBoundsPadding, 0.0F, 0.0F, 0.0F},
    };
}

[[nodiscard]] static GPUVisibilityInstanceRecord
gpuSceneVisibilityRecord(const GPUSceneDatabase::GPUInstance& instance) {
    glm::mat4 worldMatrix{1.0F};
    for (glm::length_t column = 0; column < 4; ++column) {
        for (glm::length_t row = 0; row < 4; ++row) {
            worldMatrix[column][row] = instance.worldMatrix[column * 4 + row];
        }
    }

    const glm::vec3 localCenter = (instance.localBounds.min.native() + instance.localBounds.max.native()) * 0.5F;
    const glm::vec3 localExtent = (instance.localBounds.max.native() - instance.localBounds.min.native()) * 0.5F;
    const glm::vec3 worldCenter = glm::vec3{worldMatrix * glm::vec4{localCenter, 1.0F}};
    // Transform local extent axes separately. The length of the
    // resulting conservative world AABB extent encloses it in a
    // sphere, which remains valid under rotation and non-uniform scale.
    const glm::vec3 worldExtent = glm::abs(glm::vec3{worldMatrix[0]}) * localExtent.x +
                                  glm::abs(glm::vec3{worldMatrix[1]}) * localExtent.y +
                                  glm::abs(glm::vec3{worldMatrix[2]}) * localExtent.z;
    const std::uint32_t flags = instance.alive ? instance.flags : 0U;
    return {
        .worldCenterRadius = glm::vec4{worldCenter, glm::length(worldExtent)},
        .idsAndFlags = glm::uvec4{instance.meshId, instance.materialId, instance.objectId, flags},
    };
}

[[nodiscard]] static GPUSceneMeshRecord gpuSceneRecord(const GPUSceneDatabase::GPUMesh& mesh) {
    return {
        .draw = glm::uvec4{mesh.firstIndex, mesh.indexCount, static_cast<std::uint32_t>(mesh.vertexOffset),
                           mesh.lod1IndexCount},
        .lod = glm::uvec4{mesh.lod2IndexCount, mesh.firstMeshlet, mesh.meshletCount, 0U},
        // z is the hierarchy-present flag. The meshlet culler uses
        // it to select the descendant-range traversal; the node
        // ranges themselves provide the exact bounds for each step.
        .clusters =
            glm::uvec4{mesh.firstMeshletCluster, mesh.meshletClusterRoot, mesh.meshletCount != 0U ? 1U : 0U,
                       mesh.lodChain},
    };
}

[[nodiscard]] static GPUSceneMaterialRecord gpuSceneRecord(const GPUSceneDatabase::GPUMaterial& material) {
    return {.data =
                glm::uvec4{material.materialTableOffset, material.pipelineClass, material.flags, material.shaderSlot}};
}

template <typename GPURecord, typename SourceRecord>
[[nodiscard]] static std::vector<GPURecord> makeGPUSceneSnapshot(const std::vector<SourceRecord>& source) {
    std::vector<GPURecord> snapshot;
    snapshot.reserve(source.size());
    for (const SourceRecord& record : source) {
        if constexpr (std::is_same_v<GPURecord, GPUVisibilityInstanceRecord>)
            snapshot.push_back(gpuSceneVisibilityRecord(record));
        else
            snapshot.push_back(gpuSceneRecord(record));
    }
    return snapshot;
}

template <typename GPURecord, typename SourceRecord>
void uploadGPUSceneSnapshot(Buffer& buffer, const std::vector<SourceRecord>& source) {
    if (source.empty())
        return;
    const std::vector<GPURecord> snapshot = makeGPUSceneSnapshot<GPURecord>(source);
    buffer.uploadDeviceLocal(snapshot.data(), sizeof(GPURecord) * snapshot.size(), 0, commandPool,
                             vulkanDevice.graphicsQueue());
}

template <typename GPURecord, typename SourceRecord, typename Convert>
void uploadGPUSceneDirtyIds(const Buffer& buffer, const std::vector<SourceRecord>& source,
                            std::vector<std::uint32_t> ids, Convert convert) {
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    ids.erase(std::lower_bound(ids.begin(), ids.end(), source.size(),
                               [](const std::uint32_t id, const std::size_t size) { return id < size; }),
              ids.end());
    std::vector<GPURecord> records;
    for (std::size_t first = 0; first < ids.size();) {
        std::size_t last = first + 1;
        while (last < ids.size() && ids[last] == ids[last - 1] + 1U)
            ++last;
        records.clear();
        records.reserve(last - first);
        for (std::size_t index = first; index < last; ++index)
            records.push_back(convert(source[ids[index]]));
        buffer.uploadDeviceLocal(records.data(), sizeof(GPURecord) * records.size(), sizeof(GPURecord) * ids[first],
                                 commandPool, vulkanDevice.graphicsQueue());
        first = last;
    }
}

template <typename Id>
static void appendPendingIds(std::vector<Id>& destination, std::vector<std::uint32_t>& stamps,
                             const std::uint32_t generation, const std::vector<Id>& source) {
    for (const Id id : source) {
        if (id >= stamps.size())
            stamps.resize(static_cast<std::size_t>(id) + 1U);
        if (stamps[id] == generation)
            continue;
        stamps[id] = generation;
        destination.push_back(id);
    }
}

void collectGPUSceneDatabaseChanges() {
    const GPUSceneDatabase::DirtyRanges& dirty = sceneGpu.database.dirty();
    if (dirty.instances.empty() && dirty.meshes.empty() && dirty.materials.empty() && dirty.removedInstances.empty()) {
        return;
    }
    for (auto& pending : sceneGpu.pendingDatabaseUploads) {
        appendPendingIds(pending.instances, pending.instanceStamps, pending.generation, dirty.instances);
        appendPendingIds(pending.meshes, pending.meshStamps, pending.generation, dirty.meshes);
        appendPendingIds(pending.materials, pending.materialStamps, pending.generation, dirty.materials);
        appendPendingIds(pending.removedInstances, pending.removedInstanceStamps, pending.generation,
                         dirty.removedInstances);
    }
    sceneGpu.database.clearDirty();
}

void createGPUSceneDatabaseBuffers() {
    auto uploadBatch = uploadContext.beginBatch();
    const auto& instances = sceneGpu.database.instances();
    const auto& meshes = sceneGpu.database.meshes();
    const auto& databaseMaterials = sceneGpu.database.materials();
    gpuSceneInstanceHighWater = std::max(gpuSceneInstanceHighWater, instances.size());
    gpuSceneMeshHighWater = std::max(gpuSceneMeshHighWater, meshes.size());
    gpuSceneMaterialHighWater = std::max(gpuSceneMaterialHighWater, databaseMaterials.size());
    for (std::uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
        bool replaced = false;
        const auto ensureCapacity = [&](Buffer& buffer, const std::size_t count, const std::size_t highWater,
                                        const std::size_t minimum, const VkDeviceSize recordSize) {
            const std::size_t capacity = std::max({minimum, count + count / 2U, highWater + highWater / 2U});
            const VkDeviceSize required = recordSize * capacity;
            if (buffer.handle() == VK_NULL_HANDLE || buffer.size() < required) {
                buffer.createDeviceLocalEmpty(device, required, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                              vulkanDevice.allocator(), true);
                replaced = true;
            }
        };
        ensureCapacity(gpuSceneInstanceBuffers[frame], instances.size(), gpuSceneInstanceHighWater, 4096U,
                       sizeof(GPUSceneInstanceRecord));
        ensureCapacity(gpuVisibilityInstanceBuffers[frame], instances.size(), gpuSceneInstanceHighWater, 4096U,
                       sizeof(GPUVisibilityInstanceRecord));
        ensureCapacity(gpuSceneMeshBuffers[frame], meshes.size(), gpuSceneMeshHighWater, 1024U,
                       sizeof(GPUSceneMeshRecord));
        ensureCapacity(gpuSceneMaterialBuffers[frame], databaseMaterials.size(), gpuSceneMaterialHighWater, 1024U,
                       sizeof(GPUSceneMaterialRecord));
        uploadGPUSceneSnapshot<GPUSceneInstanceRecord>(gpuSceneInstanceBuffers[frame], instances);
        uploadGPUSceneSnapshot<GPUVisibilityInstanceRecord>(gpuVisibilityInstanceBuffers[frame], instances);
        uploadGPUSceneSnapshot<GPUSceneMeshRecord>(gpuSceneMeshBuffers[frame], meshes);
        uploadGPUSceneSnapshot<GPUSceneMaterialRecord>(gpuSceneMaterialBuffers[frame], databaseMaterials);
        refreshGPUSceneRoot(frame);
        // A grown buffer is a new VkBuffer: the old one is already
        // destroyed. A topology rebuild that keeps the culling resources
        // (canReuseCullingResources) still binds the old handles in its
        // meshlet, instance, shadow and grass sets; dispatching with them
        // read freed memory and lost the device on large scenes.
        if (replaced)
            refreshGPUSceneDescriptors(frame);
        sceneGpu.pendingDatabaseUploads[frame].clear();
    }
    sceneGpu.database.clearDirty();
    recordGPUSceneUploadBarrier();
    [[maybe_unused]] const UploadTicket ticket = uploadBatch.submit();
}

void recordGPUSceneUploadBarrier() {
    if (!uploadContext.recording())
        return;
    const VkMemoryBarrier2 barrier{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                                   .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                   .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                   .dstStageMask =
                                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                                   .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT};
    const VkDependencyInfo dependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
    vkCmdPipelineBarrier2(uploadContext.graphicsCommandBuffer(), &dependency);
}

void refreshGPUSceneRoot(const std::uint32_t frame) {
    gpuSceneRoots[frame] = {
        .objects = {gpuSceneInstanceBuffers[frame].deviceAddress()},
        .materials = {gpuSceneMaterialBuffers[frame].deviceAddress()},
        .meshes = {gpuSceneMeshBuffers[frame].deviceAddress()},
        .objectCount = static_cast<std::uint32_t>(sceneGpu.database.instances().size()),
        .materialCount = static_cast<std::uint32_t>(sceneGpu.database.materials().size()),
        .meshCount = static_cast<std::uint32_t>(sceneGpu.database.meshes().size()),
    };
}

// A frame owns its own GPU-scene snapshot.  drawFrame() only reaches
// this after waiting for that frame's fence, so replacing this frame's
// mapped buffers and rewriting its descriptors cannot invalidate work
// which is still executing on the GPU for another frame.
[[nodiscard]] bool ensureGPUSceneDatabaseCapacity(const std::uint32_t frame) {
    const auto requiredBytes = [](const std::size_t count, const VkDeviceSize recordSize) {
        return recordSize * std::max<std::size_t>(1, count);
    };
    const auto grow = [&](Buffer& buffer, const VkDeviceSize required) {
        if (buffer.handle() != VK_NULL_HANDLE && buffer.size() >= required)
            return false;

        // Keep the allocation amortized, but never allocate less than
        // the complete snapshot that is about to be uploaded.
        const VkDeviceSize capacity =
            buffer.handle() == VK_NULL_HANDLE ? required + required / 2U : std::max(required, buffer.size() * 2U);
        buffer.createDeviceLocalEmpty(device, capacity, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vulkanDevice.allocator(),
                                      true);
        return true;
    };

    const bool instanceResized =
        grow(gpuSceneInstanceBuffers[frame],
             requiredBytes(sceneGpu.database.instances().size(), sizeof(GPUSceneInstanceRecord)));
    const bool visibilityResized =
        grow(gpuVisibilityInstanceBuffers[frame],
             requiredBytes(sceneGpu.database.instances().size(), sizeof(GPUVisibilityInstanceRecord)));
    const bool meshResized =
        grow(gpuSceneMeshBuffers[frame], requiredBytes(sceneGpu.database.meshes().size(), sizeof(GPUSceneMeshRecord)));
    const bool materialResized =
        grow(gpuSceneMaterialBuffers[frame],
             requiredBytes(sceneGpu.database.materials().size(), sizeof(GPUSceneMaterialRecord)));
    gpuSceneInstanceHighWater = std::max(gpuSceneInstanceHighWater, sceneGpu.database.instances().size());
    gpuSceneMeshHighWater = std::max(gpuSceneMeshHighWater, sceneGpu.database.meshes().size());
    gpuSceneMaterialHighWater = std::max(gpuSceneMaterialHighWater, sceneGpu.database.materials().size());
    refreshGPUSceneRoot(frame);
    return instanceResized || visibilityResized || meshResized || materialResized;
}

// Rebinds the GPU-scene tables in every view's sets (handles change when
// a table grows).
void refreshGPUSceneDescriptors(const std::uint32_t frame) {
    refreshViewGPUSceneDescriptors(frame);
    for (RenderView* scope : {scopeView.get(), scopeInputView.get()}) {
        if (scope == nullptr)
            continue;
        RenderView* const previous = view;
        view = scope;
        refreshViewGPUSceneDescriptors(frame);
        view = previous;
    }
}

void refreshViewGPUSceneDescriptors(const std::uint32_t frame) const {
    // These are the only descriptors that directly retain GPU-scene
    // buffers.  VkBuffer handles change when a mapped buffer grows.
    if (cullingDescriptorPool == VK_NULL_HANDLE || view->instanceCullSets[frame] == VK_NULL_HANDLE)
        return;

    const VkDescriptorBufferInfo instanceInfo{gpuVisibilityInstanceBuffers[frame].handle(), 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo visibleInfo{view->visibleInstanceBuffers[frame].handle(), 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo visibleCountInfo{view->visibleInstanceCountBuffers[frame].handle(), 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo cullingUniformInfo{view->cullingUniformBuffers[frame].handle(), 0,
                                                    sizeof(Culling::CullingUniformData)};
    const std::array<const VkDescriptorBufferInfo*, 4> instanceInfos{&instanceInfo, &visibleInfo, &visibleCountInfo,
                                                                     &cullingUniformInfo};
    std::array<VkWriteDescriptorSet, 4> instanceWrites{};
    for (std::uint32_t binding = 0; binding < instanceWrites.size(); ++binding) {
        instanceWrites[binding] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                   .dstSet = view->instanceCullSets[frame],
                                   .dstBinding = binding,
                                   .descriptorCount = 1,
                                   .descriptorType = binding == 3 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                                                  : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                   .pBufferInfo = instanceInfos[binding]};
    }
    vkUpdateDescriptorSets(device, static_cast<std::uint32_t>(instanceWrites.size()), instanceWrites.data(), 0,
                           nullptr);

    if (view->meshletCullSets[frame] != VK_NULL_HANDLE && meshletBuffer.handle() != VK_NULL_HANDLE) {
        const std::array<VkDescriptorBufferInfo, 10> meshletInfos{{
            {meshletBuffer.handle(), 0, VK_WHOLE_SIZE},
            {gpuSceneInstanceBuffers[frame].handle(), 0, VK_WHOLE_SIZE},
            {gpuSceneMeshBuffers[frame].handle(), 0, VK_WHOLE_SIZE},
            {view->visibleInstanceBuffers[frame].handle(), 0, VK_WHOLE_SIZE},
            {view->visibleInstanceCountBuffers[frame].handle(), 0, sizeof(std::uint32_t)},
            {view->visibleMeshletBuffers[frame].handle(), 0, VK_WHOLE_SIZE},
            {view->visibleMeshletCountBuffers[frame].handle(), 0, sizeof(std::uint32_t)},
            {view->meshletCullingUniformBuffers[frame].handle(), 0, sizeof(Culling::MeshletCullUniforms)},
            {}, // binding 8 is the Hi-Z image
            {meshletClusterBuffer.handle(), 0, VK_WHOLE_SIZE},
        }};
        const auto previousHiZFrame = (frame + MAX_FRAMES_IN_FLIGHT - 1U) % MAX_FRAMES_IN_FLIGHT;
        const auto& hiZBuffer = view->hiZBuffers[previousHiZFrame];
        const auto& meshletDepthFallback = msaa.enabled() ? view->hiZDepthBuffer : view->depthBuffer;
        const VkDescriptorImageInfo meshletHiZInfo =
            hiZBuffer.image() != VK_NULL_HANDLE
                ? VkDescriptorImageInfo{hiZBuffer.sampler(), hiZBuffer.fullView(),
                                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
                : VkDescriptorImageInfo{meshletDepthFallback.sampler(), meshletDepthFallback.imageView(),
                                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet meshletWrites[10]{};
        for (std::uint32_t binding = 0; binding < std::size(meshletWrites); ++binding) {
            meshletWrites[binding] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                      .dstSet = view->meshletCullSets[frame],
                                      .dstBinding = binding,
                                      .descriptorCount = 1,
                                      .descriptorType = binding == 8
                                                            ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                            : (binding == 7 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                                                            : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
                                      .pImageInfo = binding == 8 ? &meshletHiZInfo : nullptr,
                                      .pBufferInfo = binding == 8 ? nullptr : &meshletInfos[binding]};
        }
        vkUpdateDescriptorSets(device, std::size(meshletWrites), meshletWrites, 0, nullptr);
    }
    // Bindings match shadow_meshlet_refine.slang and, for the caster draw
    // set, Shadow/shadow_meshlet_mesh.slang (the entries are the refine
    // pass's command buffer). One pair per VSM stream.
    const auto writeShadowMeshletSets = [&](const VkDescriptorSet refineSet, const VkDescriptorSet drawSet,
                                            const Buffer& transforms, const Buffer& objects,
                                            const Buffer& objectCounts, const Buffer& commands,
                                            const Buffer& commandCounts, const Buffer& sectionCommands,
                                            const Buffer& taskCommands) {
        if (refineSet == VK_NULL_HANDLE || meshletBuffer.handle() == VK_NULL_HANDLE ||
            objects.handle() == VK_NULL_HANDLE)
            return;
        const std::array<VkDescriptorBufferInfo, 10> refineInfos{{
            {cullingObjectBuffers[frame].handle(), 0, VK_WHOLE_SIZE},
            {meshletBuffer.handle(), 0, VK_WHOLE_SIZE},
            {transforms.handle(), 0, VK_WHOLE_SIZE},
            {shadowPageWorkBuffers[frame].handle(), 0, VK_WHOLE_SIZE},
            {objects.handle(), 0, VK_WHOLE_SIZE},
            {objectCounts.handle(), 0, VK_WHOLE_SIZE},
            {commands.handle(), 0, VK_WHOLE_SIZE},
            {commandCounts.handle(), 0, VK_WHOLE_SIZE},
            {sectionCommands.handle(), 0, VK_WHOLE_SIZE},
            {taskCommands.handle(), 0, VK_WHOLE_SIZE},
        }};
        std::array<VkWriteDescriptorSet, 10> refineWrites{};
        for (std::uint32_t binding = 0; binding < refineWrites.size(); ++binding)
            refineWrites[binding] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                     .dstSet = refineSet,
                                     .dstBinding = binding,
                                     .descriptorCount = 1,
                                     .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                     .pBufferInfo = &refineInfos[binding]};
        vkUpdateDescriptorSets(device, static_cast<std::uint32_t>(refineWrites.size()), refineWrites.data(), 0,
                               nullptr);
        if (drawSet == VK_NULL_HANDLE || meshletVertexBuffer.handle() == VK_NULL_HANDLE ||
            meshletTriangleBuffer.handle() == VK_NULL_HANDLE || vertexBuffer.handle() == VK_NULL_HANDLE)
            return;
        const std::array<VkDescriptorBufferInfo, 6> casterInfos{{
            {meshletBuffer.handle(), 0, VK_WHOLE_SIZE},
            {meshletVertexBuffer.handle(), 0, VK_WHOLE_SIZE},
            {meshletTriangleBuffer.handle(), 0, VK_WHOLE_SIZE},
            {vertexBuffer.handle(), 0, VK_WHOLE_SIZE},
            {commands.handle(), 0, VK_WHOLE_SIZE},
            {commandCounts.handle(), 0, VK_WHOLE_SIZE},
        }};
        std::array<VkWriteDescriptorSet, 6> casterWrites{};
        for (std::uint32_t binding = 0; binding < casterWrites.size(); ++binding)
            casterWrites[binding] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                     .dstSet = drawSet,
                                     .dstBinding = binding,
                                     .descriptorCount = 1,
                                     .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                     .pBufferInfo = &casterInfos[binding]};
        vkUpdateDescriptorSets(device, static_cast<std::uint32_t>(casterWrites.size()), casterWrites.data(), 0,
                               nullptr);
    };
    writeShadowMeshletSets(shadowMeshletRefineSets[frame], shadowMeshletDrawSets[frame],
                           shadowInstanceTransformBuffers[frame], shadowMeshletObjectBuffers[frame],
                           shadowMeshletObjectCountBuffers[frame], shadowMeshletCommandBuffers[frame],
                           shadowMeshletCommandCountBuffers[frame], shadowIndirectBuffers[frame],
                           shadowMeshletTaskCommandBuffers[frame]);
    writeShadowMeshletSets(shadowTwoSidedMeshletRefineSets[frame], shadowTwoSidedMeshletDrawSets[frame],
                           shadowTwoSidedInstanceTransformBuffers[frame], shadowTwoSidedMeshletObjectBuffers[frame],
                           shadowTwoSidedMeshletObjectCountBuffers[frame], shadowTwoSidedMeshletCommandBuffers[frame],
                           shadowTwoSidedMeshletCommandCountBuffers[frame], shadowTwoSidedIndirectBuffers[frame],
                           shadowTwoSidedMeshletTaskCommandBuffers[frame]);
    if (view->meshletDispatchSets[frame] != VK_NULL_HANDLE) {
        const VkDescriptorBufferInfo meshletDispatchInfos[] = {
            {view->visibleInstanceCountBuffers[frame].handle(), 0, sizeof(std::uint32_t)},
            {view->meshletCullDispatchBuffers[frame].handle(), 0, sizeof(VkDispatchIndirectCommand)},
        };
        VkWriteDescriptorSet meshletDispatchWrites[2]{};
        for (std::uint32_t binding = 0; binding < std::size(meshletDispatchWrites); ++binding) {
            meshletDispatchWrites[binding] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                              .dstSet = view->meshletDispatchSets[frame],
                                              .dstBinding = binding,
                                              .descriptorCount = 1,
                                              .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                              .pBufferInfo = &meshletDispatchInfos[binding]};
        }
        vkUpdateDescriptorSets(device, std::size(meshletDispatchWrites), meshletDispatchWrites, 0, nullptr);
    }
    if (view->meshletIndirectSets[frame] != VK_NULL_HANDLE && meshletBuffer.handle() != VK_NULL_HANDLE &&
        gpuSceneInstanceBuffers[frame].handle() != VK_NULL_HANDLE &&
        gpuSceneMaterialBuffers[frame].handle() != VK_NULL_HANDLE) {
        const VkDescriptorBufferInfo meshletIndirectInfos[] = {
            {view->visibleMeshletBuffers[frame].handle(), 0, VK_WHOLE_SIZE},
            {view->visibleMeshletCountBuffers[frame].handle(), 0, sizeof(std::uint32_t)},
            {meshletBuffer.handle(), 0, VK_WHOLE_SIZE},
            {gpuSceneInstanceBuffers[frame].handle(), 0, VK_WHOLE_SIZE},
            {gpuSceneMaterialBuffers[frame].handle(), 0, VK_WHOLE_SIZE},
            {view->meshletIndexedIndirectBuffers[frame].handle(), 0, VK_WHOLE_SIZE},
            {view->meshletIndexedDrawCountBuffers[frame].handle(), 0, VK_WHOLE_SIZE},
        };
        VkWriteDescriptorSet meshletIndirectWrites[7]{};
        for (std::uint32_t binding = 0; binding < std::size(meshletIndirectWrites); ++binding) {
            meshletIndirectWrites[binding] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                              .dstSet = view->meshletIndirectSets[frame],
                                              .dstBinding = binding,
                                              .descriptorCount = 1,
                                              .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                              .pBufferInfo = &meshletIndirectInfos[binding]};
        }
        vkUpdateDescriptorSets(device, std::size(meshletIndirectWrites), meshletIndirectWrites, 0, nullptr);
        // Mesh-shader forward path: the bin pass mirrors the set above with
        // the entry list at binding 5; the draw set is MeshletDraw.slang.
        if (view->meshletDrawSets[frame] != VK_NULL_HANDLE && view->meshletDrawListBuffers[frame].handle() != VK_NULL_HANDLE &&
            meshletVertexBuffer.handle() != VK_NULL_HANDLE && meshletTriangleBuffer.handle() != VK_NULL_HANDLE) {
            const auto writeStorageSet = [&](const VkDescriptorSet set,
                                             const std::span<const VkDescriptorBufferInfo> infos) {
                std::array<VkWriteDescriptorSet, 8> writes{};
                for (std::uint32_t binding = 0; binding < infos.size(); ++binding)
                    writes[binding] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                       .dstSet = set,
                                       .dstBinding = binding,
                                       .descriptorCount = 1,
                                       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                       .pBufferInfo = &infos[binding]};
                vkUpdateDescriptorSets(device, static_cast<std::uint32_t>(infos.size()), writes.data(), 0, nullptr);
            };
            std::array<VkDescriptorBufferInfo, 7> binInfos{};
            std::ranges::copy(meshletIndirectInfos, binInfos.begin());
            binInfos[5] = {view->meshletDrawListBuffers[frame].handle(), 0, VK_WHOLE_SIZE};
            writeStorageSet(view->meshletDrawBinSets[frame], binInfos);
            const std::array<VkDescriptorBufferInfo, 2> commandInfos{{
                {view->meshletIndexedDrawCountBuffers[frame].handle(), 0, VK_WHOLE_SIZE},
                {view->meshletDrawCommandBuffers[frame].handle(), 0, VK_WHOLE_SIZE},
            }};
            writeStorageSet(view->meshletDrawCommandSets[frame], commandInfos);
            const std::array<VkDescriptorBufferInfo, 6> drawInfos{{
                {meshletBuffer.handle(), 0, VK_WHOLE_SIZE},
                {meshletVertexBuffer.handle(), 0, VK_WHOLE_SIZE},
                {meshletTriangleBuffer.handle(), 0, VK_WHOLE_SIZE},
                {vertexBuffer.handle(), 0, VK_WHOLE_SIZE},
                {view->meshletDrawListBuffers[frame].handle(), 0, VK_WHOLE_SIZE},
                {view->meshletIndexedDrawCountBuffers[frame].handle(), 0, VK_WHOLE_SIZE},
            }};
            writeStorageSet(view->meshletDrawSets[frame], drawInfos);
        }
    }

    const auto updateGrassSet = [&](const VkDescriptorSet set, std::initializer_list<VkBuffer> storageBuffers,
                                    const VkBuffer uniformBuffer) {
        if (set == VK_NULL_HANDLE)
            return;
        std::vector<VkDescriptorBufferInfo> infos;
        infos.reserve(storageBuffers.size() + 1U);
        for (const VkBuffer buffer : storageBuffers)
            infos.push_back({buffer, 0, VK_WHOLE_SIZE});
        infos.push_back({uniformBuffer, 0, VK_WHOLE_SIZE});
        std::vector<VkWriteDescriptorSet> writes(infos.size());
        for (std::uint32_t binding = 0; binding < writes.size(); ++binding) {
            writes[binding] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                               .dstSet = set,
                               .dstBinding = binding,
                               .descriptorCount = 1,
                               .descriptorType = binding + 1 == writes.size() ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                                                              : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                               .pBufferInfo = &infos[binding]};
        }
        vkUpdateDescriptorSets(device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
    };
    updateGrassSet(grassBuildSets[frame],
                   {gpuSceneInstanceBuffers[frame].handle(), view->visibleInstanceBuffers[frame].handle(),
                    view->visibleInstanceCountBuffers[frame].handle(), gpuSceneMeshBuffers[frame].handle(),
                    grassBinCountBuffers[frame].handle()},
                   grassIndirectUniformBuffers[frame].handle());
    updateGrassSet(grassScatterSets[frame],
                   {gpuSceneInstanceBuffers[frame].handle(), view->visibleInstanceBuffers[frame].handle(),
                    view->visibleInstanceCountBuffers[frame].handle(), grassBinOffsetBuffers[frame].handle(),
                    grassBinCursorBuffers[frame].handle(), compactGrassInstanceBuffers[frame].handle()},
                   grassIndirectUniformBuffers[frame].handle());
    updateGrassSet(grassFinalizeSets[frame],
                   {gpuSceneMeshBuffers[frame].handle(), grassBinCountBuffers[frame].handle(),
                    grassBinOffsetBuffers[frame].handle(), grassIndirectBuffers[frame].handle(),
                    grassDrawCountBuffers[frame].handle()},
                   grassIndirectUniformBuffers[frame].handle());
}

void uploadPendingGPUSceneDatabase(const std::uint32_t frame) {
    GE_PROFILE_SCOPE("GPUSceneUploadCPU");
    collectGPUSceneDatabaseChanges();
    auto& pending = sceneGpu.pendingDatabaseUploads[frame];
    if (pending.instances.empty() && pending.meshes.empty() && pending.materials.empty() &&
        pending.removedInstances.empty())
        return;
    auto uploadBatch = uploadContext.beginBatch();
    if (ensureGPUSceneDatabaseCapacity(frame)) {
        // A replacement allocation has no old contents.  Upload the
        // complete per-frame snapshot and repoint descriptors before
        // any compute or draw command can consume it.
        const auto& instances = sceneGpu.database.instances();
        const auto& meshes = sceneGpu.database.meshes();
        const auto& databaseMaterials = sceneGpu.database.materials();
        uploadGPUSceneSnapshot<GPUSceneInstanceRecord>(gpuSceneInstanceBuffers[frame], instances);
        uploadGPUSceneSnapshot<GPUVisibilityInstanceRecord>(gpuVisibilityInstanceBuffers[frame], instances);
        uploadGPUSceneSnapshot<GPUSceneMeshRecord>(gpuSceneMeshBuffers[frame], meshes);
        uploadGPUSceneSnapshot<GPUSceneMaterialRecord>(gpuSceneMaterialBuffers[frame], databaseMaterials);
        refreshGPUSceneDescriptors(frame);
        pending.clear();
        recordGPUSceneUploadBarrier();
        [[maybe_unused]] const UploadTicket ticket = uploadBatch.submit();
        return;
    }
    const auto& instances = sceneGpu.database.instances();
    // Both lists can contain the same slot after a remove/reuse cycle.
    // Convert its current state once; dead slots become inert in both records.
    std::vector<std::uint32_t> instanceIds = pending.instances;
    instanceIds.insert(instanceIds.end(), pending.removedInstances.begin(), pending.removedInstances.end());
    uploadGPUSceneDirtyIds<GPUSceneInstanceRecord>(gpuSceneInstanceBuffers[frame], instances, instanceIds,
                                                   [](const auto& instance) { return gpuSceneRecord(instance); });
    uploadGPUSceneDirtyIds<GPUVisibilityInstanceRecord>(
        gpuVisibilityInstanceBuffers[frame], instances, instanceIds,
        [](const auto& instance) { return gpuSceneVisibilityRecord(instance); });
    const auto& meshes = sceneGpu.database.meshes();
    uploadGPUSceneDirtyIds<GPUSceneMeshRecord>(gpuSceneMeshBuffers[frame], meshes, pending.meshes,
                                               [](const auto& mesh) { return gpuSceneRecord(mesh); });
    const auto& databaseMaterials = sceneGpu.database.materials();
    uploadGPUSceneDirtyIds<GPUSceneMaterialRecord>(gpuSceneMaterialBuffers[frame], databaseMaterials, pending.materials,
                                                   [](const auto& material) { return gpuSceneRecord(material); });
    pending.clear();
    recordGPUSceneUploadBarrier();
    [[maybe_unused]] const UploadTicket ticket = uploadBatch.submit();
}

template <typename T> struct DirtyRangeUploadRequest {
    const Buffer& buffer;
    const std::vector<T>& data;
    uint8_t RenderableRecord::* dirtyFrames;
    uint8_t bit;
};

template <typename T> void uploadDirtyRanges(const DirtyRangeUploadRequest<T>& request) const {
    std::size_t rangeBegin = 0;
    while (rangeBegin < renderables.size()) {
        while (rangeBegin < renderables.size() && (renderables[rangeBegin].*request.dirtyFrames & request.bit) == 0) {
            ++rangeBegin;
        }
        std::size_t rangeEnd = rangeBegin;
        while (rangeEnd < renderables.size() && (renderables[rangeEnd].*request.dirtyFrames & request.bit) != 0) {
            ++rangeEnd;
        }
        if (rangeBegin != rangeEnd) {
            request.buffer.update(request.data.data() + rangeBegin, sizeof(T) * (rangeEnd - rangeBegin),
                                  sizeof(T) * rangeBegin);
        }
        rangeBegin = rangeEnd;
    }
}

template <typename T> struct DirtyIndexUploadRequest {
    const Buffer& buffer;
    const std::vector<T>& data;
    uint8_t RenderableRecord::* dirtyFrames;
    const std::vector<std::size_t>& indices;
};

template <typename T> void uploadDirtyIndices(const DirtyIndexUploadRequest<T>& request) const {
    std::size_t rangeStart = 0;
    while (rangeStart < request.indices.size()) {
        std::size_t rangeEnd = rangeStart + 1;
        while (rangeEnd < request.indices.size() && request.indices[rangeEnd] == request.indices[rangeEnd - 1] + 1) {
            ++rangeEnd;
        }
        const std::size_t first = request.indices[rangeStart];
        request.buffer.uploadDeviceLocal(request.data.data() + first, sizeof(T) * (rangeEnd - rangeStart),
                                         sizeof(T) * first, commandPool, vulkanDevice.graphicsQueue());
        rangeStart = rangeEnd;
    }
}

void clearDirtyIndices(uint8_t RenderableRecord::* dirtyFrames, std::vector<std::size_t>& indices,
                       const uint8_t bit) const {
    for (const std::size_t index : indices) {
        renderables[index].*dirtyFrames &= static_cast<uint8_t>(~bit);
    }
    indices.clear();
}

// Each frame in flight owns a separate GPU buffer.  A scene mutation
// must therefore be uploaded once per buffer, even after the registry
// revision itself has stopped changing.
void uploadPendingRenderableBuffers() {
    GE_PROFILE_SCOPE("RenderableUploadCPU");
    if (instanceBuffers[currentFrame].handle() == VK_NULL_HANDLE) {
        return;
    }

    if (!sceneGpu.grassDeformations.empty() &&
        uploadedGrassDeformationVersions[currentFrame] != grassDeformationVersion) {
        grassDeformationBuffers[currentFrame].update(sceneGpu.grassDeformations.data(),
                                                     sizeof(GPUGrassDeformation) * sceneGpu.grassDeformations.size());
        uploadedGrassDeformationVersions[currentFrame] = grassDeformationVersion;
    }

    const uint8_t bit = frameBit(currentFrame);
    const bool hasRenderableUploads = !dirtyTransforms[currentFrame].empty() || !dirtyMaterials[currentFrame].empty();
    const bool ownsRenderableUploadBatch = hasRenderableUploads && !uploadContext.recording();
    if (ownsRenderableUploadBatch)
        uploadContext.begin();
    // The dirty list is populated for every frame-in-flight. Sort it
    // here so adjacent instance IDs become a single mapped-buffer
    // write; static instances remain entirely untouched.
    std::ranges::sort(dirtyTransforms[currentFrame]);
    uploadDirtyIndices<RendererInstanceData>({
        .buffer = instanceBuffers[currentFrame],
        .data = instanceModels,
        .dirtyFrames = &RenderableRecord::transformDirtyFrames,
        .indices = dirtyTransforms[currentFrame],
    });
    if (antialiasingLevel == AntialiasingLevel::TAA) {
        uploadDirtyIndices<RendererPreviousTransformData>({
            .buffer = previousTransformBuffers[currentFrame],
            .data = previousInstanceTransforms,
            .dirtyFrames = &RenderableRecord::transformDirtyFrames,
            .indices = dirtyTransforms[currentFrame],
        });
    }
    // Once this frame has consumed the old/current pair, future
    // frames must see a stationary pair unless the transform changes
    // again. Keep just the M uploaded IDs while their dirty bit is
    // advanced to the next frame-in-flight.
    settledTransformIndices.clear();
    for (const std::size_t index : dirtyTransforms[currentFrame]) {
        if (previousInstanceTransforms[index].settle(instanceModels[index]) &&
            antialiasingLevel == AntialiasingLevel::TAA) {
            settledTransformIndices.push_back(index);
        }
    }
    clearDirtyIndices(&RenderableRecord::transformDirtyFrames, dirtyTransforms[currentFrame], bit);
    // Requeue only changed history. Requeuing every uploaded ID keeps
    // static transforms dirty forever, including when TAA is disabled.
    for (const std::size_t index : settledTransformIndices) {
        markDirty(index, &RenderableRecord::transformDirtyFrames, dirtyTransforms);
    }
    if (!dirtyMaterials[currentFrame].empty())
        displacedMaterialsDirty = true;
    for (const std::size_t index : dirtyMaterials[currentFrame]) {
        const RenderableRecord& record = renderables[index];
        materialBuffers[currentFrame].uploadDeviceLocal(
            materials.data() + record.materialTableOffset, sizeof(GPUMaterialData) * materialSlots,
            sizeof(GPUMaterialData) * record.materialTableOffset, commandPool, vulkanDevice.graphicsQueue());
    }
    clearDirtyIndices(&RenderableRecord::materialDirtyFrames, dirtyMaterials[currentFrame], bit);
    if (ownsRenderableUploadBatch) {
        [[maybe_unused]] const UploadTicket ticket = uploadContext.submit();
    }
    uploadPendingGPUSceneDatabase(currentFrame);
}

// RendererInstanceData.scaleBase.w of every renderable of an entity with a
// ThermalSignatureComponent (Common/Thermal.slang); zero elsewhere. Only the
// few heated entities are visited, and only changed values are uploaded.
void syncThermalSignatures() {
    const auto apply = [&](const Entity entity, const float value) {
        const auto found = sceneGpu.renderableIndices.find(entity);
        if (found == sceneGpu.renderableIndices.end())
            return;
        for (const std::size_t index : found->second) {
            if (index >= instanceModels.size() || instanceModels[index].scaleBase.w == value)
                continue;
            instanceModels[index].scaleBase.w = value;
            markDirty(index, &RenderableRecord::transformDirtyFrames, dirtyTransforms);
        }
    };
    thermalSignatureScratch.clear();
    registry.view<ThermalSignatureComponent>([&](const Entity entity, const ThermalSignatureComponent& signature) {
        apply(entity, signature.encoded());
        thermalSignatureScratch.push_back(entity);
    });
    // Entities that lost the component (or were destroyed) cool back down.
    for (const Entity entity : thermalSignatureEntities)
        if (!registry.has<ThermalSignatureComponent>(entity))
            apply(entity, 0.0F);
    std::swap(thermalSignatureEntities, thermalSignatureScratch);
}

void updateRenderableBuffers() {
    GE_PROFILE_SCOPE("RenderableUpdateCPU");
    dirtyShadowObjects.clear();
    syncThermalSignatures();
    const bool shadowCacheCanContainGeometry = lastTransformRevision != std::numeric_limits<std::uint64_t>::max() &&
                                               lastMeshRendererRevision != std::numeric_limits<std::uint64_t>::max() &&
                                               lastTerrainGrassRevision != std::numeric_limits<std::uint64_t>::max() &&
                                               lastParentRevision != std::numeric_limits<std::uint64_t>::max();
    // `animated` marks bounds that change every frame without an ECS edit
    // (wind). ShadowPass refreshes those on coarse clip levels at a reduced
    // rate; see ShadowPass::AnimatedDirtyBoundsFlag.
    // `singleCaster`: the bounds are one caster drawn as its own batch, which
    // the VSM skips on clip levels where it is tiny (ShadowPass::SmallCasterCullableFlag).
    const auto appendDirtyShadowBounds = [&](const AABB& bounds, const bool animated = false,
                                             const bool singleCaster = false) {
        if (!shadowCacheCanContainGeometry) {
            return;
        }
        Culling::GPUObjectData object{};
        object.localAabbMin = {bounds.min.x(), bounds.min.y(), bounds.min.z(),
                               animated ? ShadowPass::AnimatedDirtyBoundsFlag : 0.0F};
        object.localAabbMax = {bounds.max.x(), bounds.max.y(), bounds.max.z(),
                               singleCaster ? ShadowPass::SmallCasterCullableFlag : 0.0F};
        object.model.data[0] = 1.0F;
        object.model.data[5] = 1.0F;
        object.model.data[10] = 1.0F;
        object.model.data[15] = 1.0F;
        dirtyShadowObjects.push_back(object);
    };
    const auto appendGrassShadowBounds = [&](const bool animated) {
        for (const auto& cluster : sceneGpu.grassClusters) {
            const float centerY = glm::unpackHalf1x16(cluster.draw.w & 0xffffU);
            const float halfHeight = glm::unpackHalf1x16(cluster.draw.w >> 16U);
            const float padding = halfHeight + cluster.originExtent.w;
            appendDirtyShadowBounds(
                {Vec3{cluster.originExtent.x - padding, centerY - padding, cluster.originExtent.y - padding},
                 Vec3{cluster.originExtent.x + cluster.originExtent.z + padding, centerY + padding,
                      cluster.originExtent.y + cluster.originExtent.z + padding}},
                animated);
        }
    };
    // Wind changes vertex positions without changing ECS transforms.
    const bool grassWindChanged = lastGrassShadowWindRevision != sceneFrameDataCache.windRevision;
    if (sceneFrameDataCache.hasWind || grassWindChanged)
        appendGrassShadowBounds(!grassWindChanged);
    lastGrassShadowWindRevision = sceneFrameDataCache.windRevision;
    const std::uint64_t transformRevision = registry.componentRevision<Transform>();
    const std::uint64_t meshRendererRevision = registry.componentRevision<MeshRenderer>();
    const std::uint64_t terrainGrassRevision = registry.componentRevision<TerrainGrassComponent>();
    const std::uint64_t parentRevision = registry.componentRevision<ParentComponent>();
    if (terrainGrassRevision != lastTerrainGrassRevision) {
        const auto packDeformation = [](const TerrainGrassInstance& item) {
            const auto snorm8 = [](const float value) {
                return static_cast<std::uint32_t>(
                    static_cast<std::uint8_t>(std::lround(std::clamp(value, -1.0F, 1.0F) * 127.0F)));
            };
            const auto unorm8 = [](const float value) {
                return static_cast<std::uint32_t>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F));
            };
            return snorm8(item.bendX) | (snorm8(item.bendZ) << 8U) | (unorm8(item.trampled) << 16U);
        };
        bool deformationChanged = false;
        registry.view<TerrainGrassComponent>([&](const Entity entity, const TerrainGrassComponent& grass) {
            const auto found = sceneGpu.grassInstanceGpuIndices.find(entity);
            if (found == sceneGpu.grassInstanceGpuIndices.end())
                return;
            const auto updateOne = [&](const std::size_t sourceIndex) {
                if (sourceIndex >= found->second.size() || sourceIndex >= grass.instances.size())
                    return;
                const std::uint32_t gpuIndex = found->second[sourceIndex];
                if (gpuIndex >= sceneGpu.grassDeformations.size())
                    return;
                GPUGrassDeformation& destination = sceneGpu.grassDeformations[gpuIndex];
                const std::uint32_t current = packDeformation(grass.instances[sourceIndex]);
                if (destination.packedCurrent == current)
                    return;
                destination.packedPrevious = destination.packedCurrent;
                destination.packedCurrent = current;
                deformationChanged = true;
            };
            if (grass.allInstancesDirty) {
                for (std::size_t index = 0; index < grass.instances.size(); ++index)
                    updateOne(index);
            } else {
                for (const std::size_t index : grass.dirtyInstances)
                    updateOne(index);
            }
        });
        if (deformationChanged) {
            ++grassDeformationVersion;
            if (!sceneFrameDataCache.hasWind)
                appendGrassShadowBounds(false);
        }
    }
    // Shadow pages under casters an incremental topology sync removed.
    for (const AABB& bounds : pendingRemovedShadowBounds)
        appendDirtyShadowBounds(bounds);
    pendingRemovedShadowBounds.clear();
    for (const AABB& bounds : pendingRemovedSingleCasterShadowBounds)
        appendDirtyShadowBounds(bounds, false, true);
    pendingRemovedSingleCasterShadowBounds.clear();
    if (transformRevision == lastTransformRevision && meshRendererRevision == lastMeshRendererRevision &&
        terrainGrassRevision == lastTerrainGrassRevision && parentRevision == lastParentRevision &&
        pendingIncrementalRecords.empty()) {
        uploadPendingRenderableBuffers();
        return;
    }

    auto& changedBatches = changedRenderableBatches;
    changedBatches.clear();
    auto& changedIndices = changedRenderableIndices;
    changedIndices.clear();
    constexpr std::uint8_t transformChange = 1U;
    constexpr std::uint8_t rendererChange = 2U;
    if (renderableChangeMarks.size() != renderables.size()) {
        renderableChangeMarks.assign(renderables.size(), 0);
        renderableChangeKinds.assign(renderables.size(), 0);
        renderableChangeEpoch = 0;
    }
    if (lastTransformRevision == std::numeric_limits<std::uint64_t>::max() ||
        lastMeshRendererRevision == std::numeric_limits<std::uint64_t>::max()) {
        for (std::size_t index = 0; index < renderables.size(); ++index) {
            changedIndices.push_back(index);
        }
    } else {
        ++renderableChangeEpoch;
        if (renderableChangeEpoch == 0) {
            std::fill(renderableChangeMarks.begin(), renderableChangeMarks.end(), 0);
            renderableChangeEpoch = 1;
        }
        const auto addIndex = [&](const std::size_t index, const std::uint8_t kind) {
            if (renderableChangeMarks[index] != renderableChangeEpoch) {
                renderableChangeMarks[index] = renderableChangeEpoch;
                renderableChangeKinds[index] = kind;
                changedIndices.push_back(index);
            } else {
                renderableChangeKinds[index] |= kind;
            }
        };
        const auto addChangedEntity = [&](const Entity entity, const std::uint8_t kind) {
            const auto it = sceneGpu.renderableIndices.find(entity);
            if (it == sceneGpu.renderableIndices.end())
                return;
            for (const std::size_t index : it->second)
                addIndex(index, kind);
        };
        // Every world change since the last sync, including those another
        // caller (physics) resolved earlier this frame.
        bool complete = true;
        const auto changes =
            TransformSystem::worldTransformChangesSince(registry, renderableWorldTransformSerial, complete);
        if (!complete) {
            for (std::size_t index = 0; index < renderables.size(); ++index)
                addIndex(index, transformChange);
        } else {
            for (const auto& change : changes)
                addChangedEntity(change.entity, transformChange);
        }
        registry.forEachComponentChangedSinceUnique<MeshRenderer>(
            lastMeshRendererRevision, [&](const Entity entity) { addChangedEntity(entity, rendererChange); });
        // Records an incremental topology sync appended: initialize them
        // (instance, material table, GPU Scene proxy) like a fresh edit.
        for (const std::size_t index : pendingIncrementalRecords)
            if (index < renderables.size() && renderables[index].entity != NullEntity)
                addIndex(index, static_cast<std::uint8_t>(transformChange | rendererChange));
    }
    pendingIncrementalRecords.clear();
    renderableWorldTransformSerial = TransformSystem::worldTransformSerial(registry);

    const Registry& readRegistry = registry;
    const auto worldModel = [&](const Entity entity) {
        return readRegistry.get<Transform>(entity).worldMatrix().native();
    };
    bool displacementChanged = false;
    {
        GE_PROFILE_SCOPE("RenderableRecordsCPU");
        for (const std::size_t index : changedIndices) {
            const Entity entity = renderables[index].entity;
            RenderableRecord& record = renderables[index];
            if (!readRegistry.has<Transform>(entity)) {
                sceneGpu.database.removeInstance(SceneGpuResources::instanceSourceKey(entity, record.sectionIndex),
                                                 submittedFrameValue);
                record.renderProxy.instance = InvalidGPUSceneInstanceId;
                continue;
            }
            const auto& transform = readRegistry.get<Transform>(entity);
            if (record.waterOnly) {
                const bool transformChanged =
                    lastTransformRevision == std::numeric_limits<std::uint64_t>::max() ||
                    (!optimizationFeatures.transformCaching || record.lastWorldRevision != transform.worldRevision());
                if (transformChanged) {
                    const glm::mat4 model = worldModel(entity);
                    glm::vec3 scale{};
                    glm::quat rotation{};
                    glm::vec3 translation{};
                    if (!decomposeAffineTrs(model, scale, rotation, translation)) {
                        scale = {1.0F, 1.0F, 1.0F};
                        rotation = {};
                        translation = glm::vec3{model[3]};
                    }
                    RendererInstanceData& instance = instanceModels[index];
                    previousInstanceTransforms[index] = {
                        .previousPosition = glm::vec4{glm::vec3{instance.positionMaterial}, 0.0F},
                        .previousRotation = instance.rotation,
                        .previousScale = instance.scaleBase,
                    };
                    instance.positionMaterial = glm::vec4{translation, 0.0F};
                    instance.rotation = {rotation.x, rotation.y, rotation.z, rotation.w};
                    instance.scaleBase = {scale, instance.scaleBase.w};
                    record.lastWorldRevision = transform.worldRevision();
                    rtTlasInputDirty = true;
                    markDirty(index, &RenderableRecord::transformDirtyFrames, dirtyTransforms);
                }
                continue;
            }
            if (!readRegistry.has<MeshRenderer>(entity)) {
                sceneGpu.database.removeInstance(SceneGpuResources::instanceSourceKey(entity, record.sectionIndex),
                                                 submittedFrameValue);
                record.renderProxy.instance = InvalidGPUSceneInstanceId;
                continue;
            }
            const bool hasTransformChange = lastTransformRevision == std::numeric_limits<std::uint64_t>::max() ||
                                            renderableChangeKinds[index] & transformChange;
            const bool hasRendererChange = lastMeshRendererRevision == std::numeric_limits<std::uint64_t>::max() ||
                                           renderableChangeKinds[index] & rendererChange;
            const MeshRenderer* renderer = &readRegistry.get<MeshRenderer>(entity);
            glm::mat4 model = worldModel(entity);
            const auto shadowBounds = [&](const glm::mat4& instanceModel) {
                return record.localBounds.transformed(instanceModel);
            };
            bool transformChanged = hasTransformChange &&
                                    (hasRendererChange || !optimizationFeatures.transformCaching ||
                                     record.lastTransformEntity != entity ||
                                     record.lastWorldRevision != transform.worldRevision());
            // Hierarchy updates can advance world revisions without changing
            // an object's actual pose. Do not reupload it.
            if (transformChanged && !hasRendererChange && optimizationFeatures.transformCaching &&
                record.renderProxy.instance != InvalidGPUSceneInstanceId) {
                const auto& previous = sceneGpu.database.instances()[record.renderProxy.instance].worldMatrix;
                if (std::equal(previous.begin(), previous.end(), &model[0][0]))
                    transformChanged = false;
            }
            if (!transformChanged) {
                record.lastWorldRevision = transform.worldRevision();
                record.lastTransformEntity = entity;
            }
            if (transformChanged) {
                // Only shadow-casting opaque batches enter the RT TLAS (see the
                // TLAS input gather in renderer_backend_frame.inl). Moving
                // anything else (tracers, decals, VFX meshes) must not force a
                // full TLAS input rebuild every frame.
                if (record.batchIndex >= instanceBatches.size() ||
                    (instanceBatches[record.batchIndex].castShadow &&
                     instanceBatches[record.batchIndex].alphaMode == AlphaMode::Opaque))
                    rtTlasInputDirty = true;
                // Preserve history only for an instance whose pose is
                // changing. The dirty upload below carries both poses to
                // every frame-in-flight, so velocity always observes the
                // immediately preceding transform without an O(N) pass.
                RendererPreviousTransformData& previousTransform = previousInstanceTransforms[index];
                RendererInstanceData& rendererInstance = instanceModels[index];
                previousTransform = {
                    .previousPosition = glm::vec4{glm::vec3{rendererInstance.positionMaterial}, 0.0F},
                    .previousRotation = rendererInstance.rotation,
                    .previousScale = rendererInstance.scaleBase,
                };
                const bool hadWorldTransform = record.lastWorldRevision != std::numeric_limits<std::uint64_t>::max();
                const AABB previousShadowBounds = hadWorldTransform ? record.worldBounds : AABB{};
                glm::vec3 decomposedScale{};
                glm::quat decomposedRotation{};
                glm::vec3 decomposedTranslation{};
                if (!decomposeAffineTrs(model, decomposedScale, decomposedRotation, decomposedTranslation)) {
                    decomposedScale = {1.0F, 1.0F, 1.0F};
                    decomposedRotation = {};
                    decomposedTranslation = glm::vec3{model[3]};
                }
                rendererInstance.positionMaterial =
                    glm::vec4{decomposedTranslation, std::bit_cast<float>(record.materialTableOffset)};
                rendererInstance.rotation =
                    glm::vec4{decomposedRotation.x, decomposedRotation.y, decomposedRotation.z, decomposedRotation.w};
                // w carries the thermal signature (syncThermalSignatures).
                rendererInstance.scaleBase = glm::vec4{decomposedScale, rendererInstance.scaleBase.w};
                record.lastWorldRevision = transform.worldRevision();
                record.lastTransformEntity = entity;
                // One transformed AABB serves the record, its spatial cell and
                // the shadow invalidation (shadowBounds(model) is the same box).
                record.worldBounds = record.localBounds.transformed(model);
                sceneGpu.moveRenderableToCell(index, SceneGpuResources::cellFor(record.worldBounds));
                if (record.batchIndex < instanceBatches.size() && instanceBatches[record.batchIndex].castShadow) {
                    const bool singleCaster = instanceBatches[record.batchIndex].instanceCount == 1;
                    if (hadWorldTransform)
                        appendDirtyShadowBounds(previousShadowBounds, false, singleCaster);
                    appendDirtyShadowBounds(record.worldBounds, false, singleCaster);
                }
                markDirty(index, &RenderableRecord::transformDirtyFrames, dirtyTransforms);
                markDirty(index, &RenderableRecord::cullingDirtyFrames, dirtyCullingObjects);
                changedBatches.push_back(record.batchIndex);
            }
            bool materialChanged = false;
            if (hasRendererChange) {
                const auto sourceMesh = renderer->mesh.source();
                if (sourceMesh) {
                    const Mesh& mesh = *sourceMesh;
                    for (std::uint32_t slot = 0; slot < materialSlots; ++slot) {
                        const PBRMaterial source =
                            mesh.materials.empty() || (renderer->materialOverride && slot == 0)
                                ? renderer->material.pbr
                                : (slot < mesh.materials.size() ? mesh.materials[slot] : PBRMaterial{});
                        const WaterMaterial* const water =
                            renderer->materialOverride && slot == 0 &&
                                    renderer->material.shaderSource == MaterialShaderSource::BuiltIn &&
                                    renderer->material.shader == MaterialShader::Water
                                ? &renderer->material.water
                                : nullptr;
                        const GPUMaterialData material = packMaterial(source, mesh, water);
                        GPUMaterialData& destination = materials[record.materialTableOffset + slot];
                        if (!optimizationFeatures.materialCaching || !sameMaterial(destination, material)) {
                            displacementChanged |=
                                destination.displacementParams.x != material.displacementParams.x ||
                                destination.displacementParams.y != material.displacementParams.y ||
                                destination.auxiliaryTextureIndices.w != material.auxiliaryTextureIndices.w;
                            destination = material;
                            materialChanged = true;
                        }
                    }
                } else if (record.materialFromRenderer || (renderer->materialOverride && record.materialIndex == 0)) {
                    // Imported geometry can be released; texture identity and
                    // the authored material survive, so live glass edits
                    // repack the whole record from the retained resource.
                    const auto resource = renderer->mesh.resource();
                    if (resource && usesGlass(renderer->material.pbr)) {
                        Mesh retainedMesh;
                        retainedMesh.sourcePath = resource->sourcePath;
                        const GPUMaterialData updated =
                            packMaterial(renderer->material.pbr, retainedMesh, nullptr, resource.get());
                        GPUMaterialData& glassDestination =
                            materials[record.materialTableOffset + (record.materialFromRenderer ? record.materialIndex : 0)];
                        if (!sameMaterial(glassDestination, updated)) {
                            displacementChanged |= glassDestination.displacementParams != updated.displacementParams;
                            glassDestination = updated;
                            materialChanged = true;
                        }
                    }
                    // Displacement stays editable on its retained material record.
                    const std::uint32_t slot = record.materialFromRenderer ? record.materialIndex : 0;
                    GPUMaterialData& destination = materials[record.materialTableOffset + slot];
                    const float scale = renderer->material.pbr.displacementScale;
                    const float offset = renderer->material.pbr.displacementOffset;
                    if (destination.displacementParams.x != scale || destination.displacementParams.y != offset) {
                        displacementChanged = true;
                        destination.displacementParams.x = scale;
                        destination.displacementParams.y = offset;
                        destination.extensionScalars.z = scale;
                        materialChanged = true;
                    }
                }
                if (sourceMesh && !record.materialFromRenderer && record.materialIndex < sourceMesh->materials.size()) {
                    record.sourceDisplacementBoundsPadding =
                        displacementExpansion(sourceMesh->materials[record.materialIndex]);
                }
                const float newPadding =
                    (record.materialFromRenderer || (renderer->materialOverride && record.materialIndex == 0))
                        ? displacementExpansion(renderer->material.pbr)
                        : record.sourceDisplacementBoundsPadding;
                if (newPadding != record.displacementBoundsPadding) {
                    rtTlasInputDirty = true;
                    const AABB previousBounds = shadowBounds(model);
                    record.displacementBoundsPadding = newPadding;
                    record.localBounds = record.geometryLocalBounds;
                    const Vec3 padding{newPadding, newPadding, newPadding};
                    record.localBounds.min -= padding;
                    record.localBounds.max += padding;
                    record.worldBounds = record.localBounds.transformed(model);
                    sceneGpu.moveRenderableToCell(index, SceneGpuResources::cellFor(record.worldBounds));
                    if (record.batchIndex < instanceBatches.size() && instanceBatches[record.batchIndex].castShadow) {
                        appendDirtyShadowBounds(previousBounds);
                        appendDirtyShadowBounds(record.worldBounds);
                    }
                    markDirty(index, &RenderableRecord::cullingDirtyFrames, dirtyCullingObjects);
                    changedBatches.push_back(record.batchIndex);
                }
            }
            if (materialChanged) {
                if (record.batchIndex < instanceBatches.size() && instanceBatches[record.batchIndex].castShadow) {
                    appendDirtyShadowBounds(shadowBounds(model));
                }
                markDirty(index, &RenderableRecord::materialDirtyFrames, dirtyMaterials);
            }

            {
                const InstanceBatch& batch = instanceBatches[record.batchIndex];
                const GPUSceneDatabase::GPUMesh mesh{
                    .firstIndex = batch.firstIndex,
                    // Mesh ranges are immutable; visibility is per instance.
                    .indexCount = record.sectionIndex < renderer->mesh.resource()->metadata.sections.size()
                                      ? renderer->mesh.resource()->metadata.sections[record.sectionIndex].indexCount
                                      : renderer->mesh.resource()->metadata.indexCount,
                    .vertexOffset = 0,
                    .lod1IndexCount = batch.lod1IndexCount,
                    .lod2IndexCount = batch.lod2IndexCount,
                    .firstMeshlet = batch.firstMeshlet,
                    .meshletCount = batch.meshletCount,
                    .firstMeshletCluster = batch.firstMeshletCluster,
                    .meshletClusterRoot = batch.meshletClusterRoot,
                    .lodChain = batch.lodChain,
                };
                const GPUSceneDatabase::GPUMaterial material{
                    .materialTableOffset = record.materialTableOffset,
                    .pipelineClass = batch.foliagePipeline ? 1U : 0U,
                    .flags = batch.castShadow ? 1U : 0U,
                    .shaderSlot = batch.shaderSlot,
                };
                const auto worldMatrix = [&model] {
                    std::array<float, 16> matrix{};
                    for (glm::length_t column = 0; column < 4; ++column) {
                        for (glm::length_t row = 0; row < 4; ++row) {
                            matrix[column * 4 + row] = model[column][row];
                        }
                    }
                    return matrix;
                }();
                record.visible = true;
                const std::uint32_t instanceFlags =
                    (record.visible ? 1U : 0U) | (batch.foliagePipeline ? 2U : 0U) | (batch.twoSided ? 8U : 0U);
                const bool proxyUninitialized = record.renderProxy.instance == InvalidGPUSceneInstanceId;
                if (proxyUninitialized) {
                    const std::uint64_t meshKey =
                        static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(batch.mesh)) ^
                        (static_cast<std::uint64_t>(record.sectionIndex) << 32U);
                    record.renderProxy.mesh = sceneGpu.database.upsertMesh(meshKey, mesh);
                    record.renderProxy.material = sceneGpu.database.upsertMaterial(
                        (static_cast<std::uint64_t>(record.materialTableOffset) << 32U) |
                            static_cast<std::uint64_t>(record.sectionIndex),
                        material);
                    const std::uint64_t instanceKey = SceneGpuResources::instanceSourceKey(entity, record.sectionIndex);
                    record.renderProxy.instance = sceneGpu.database.upsertInstance(
                        instanceKey, {
                                         .worldMatrix = worldMatrix,
                                         .localBounds = record.localBounds,
                                         .displacementBoundsPadding = record.displacementBoundsPadding,
                                         .meshId = record.renderProxy.mesh,
                                         .materialId = record.renderProxy.material,
                                         .objectId = static_cast<std::uint32_t>(index),
                                         .flags = instanceFlags,
                                     });
                } else {
                    sceneGpu.database.updateInstanceObjectId(record.renderProxy.instance,
                                                             static_cast<std::uint32_t>(index));
                    // A transform-only update deliberately does no hashing,
                    // lookup or write to the mesh/material tables.
                    if (transformChanged || hasRendererChange) {
                        sceneGpu.database.updateInstanceTransform(record.renderProxy.instance, worldMatrix,
                                                                  record.localBounds, record.displacementBoundsPadding);
                    }
                    if (hasRendererChange) {
                        sceneGpu.database.updateMesh(record.renderProxy.mesh, mesh);
                        sceneGpu.database.updateMaterial(record.renderProxy.material, material);
                        sceneGpu.database.updateInstanceFlags(record.renderProxy.instance, instanceFlags);
                    }
                }
            }
        }
    }
    if (gpuObjects.size() == instanceBatches.size() && !changedBatches.empty()) {
        GE_PROFILE_SCOPE("RenderableBoundsCPU");
        std::ranges::sort(changedBatches);
        changedBatches.erase(std::ranges::unique(changedBatches).begin(), changedBatches.end());
        for (const std::size_t batchIndex : changedBatches) {
            if (batchIndex >= sceneGpu.batchRenderableIndices.size())
                continue;
            AABB bounds{};
            bool initialized = false;
            bool displacedGeometry = false;
            for (std::size_t index : sceneGpu.batchRenderableIndices[batchIndex]) {
                const RenderableRecord& record = renderables[index];
                if (!record.visible || !readRegistry.has<Transform>(record.entity))
                    continue;
                displacedGeometry |= record.displacementBoundsPadding > 1.0e-6F;
                const AABB& worldBounds = record.worldBounds;
                if (!initialized) {
                    bounds = worldBounds;
                    initialized = true;
                } else {
                    bounds.min = Vec3{std::min(bounds.min.x(), worldBounds.min.x()),
                                      std::min(bounds.min.y(), worldBounds.min.y()),
                                      std::min(bounds.min.z(), worldBounds.min.z())};
                    bounds.max = Vec3{std::max(bounds.max.x(), worldBounds.max.x()),
                                      std::max(bounds.max.y(), worldBounds.max.y()),
                                      std::max(bounds.max.z(), worldBounds.max.z())};
                }
            }
            if (instanceBatches[batchIndex].displacedGeometry != displacedGeometry) {
                instanceBatches[batchIndex].displacedGeometry = displacedGeometry;
                rayTracingBlasDirty = vulkanDevice.supportsRayQuery();
                clusterGeometryDirty = true;
                rtTlasInputDirty = true;
            }
            if (!initialized)
                continue;
            instanceBatches[batchIndex].worldBounds = bounds;
            auto& object = gpuObjects[batchIndex];
            object.indexCount = instanceBatches[batchIndex].indexCount;
            object.localAabbMin = {bounds.min.x(), bounds.min.y(), bounds.min.z(), 0.0F};
            object.localAabbMax = {bounds.max.x(), bounds.max.y(), bounds.max.z(), 0.0F};
            object.model = {};
            object.model.data[0] = 1.0F;
            object.model.data[5] = 1.0F;
            object.model.data[10] = 1.0F;
            object.model.data[15] = 1.0F;
        }
        for (Buffer& buffer : cullingObjectBuffers) {
            if (buffer.handle() == VK_NULL_HANDLE)
                continue;
            std::size_t rangeStart = 0;
            while (rangeStart < changedBatches.size()) {
                std::size_t rangeEnd = rangeStart + 1;
                while (rangeEnd < changedBatches.size() && changedBatches[rangeEnd] == changedBatches[rangeEnd - 1] + 1)
                    ++rangeEnd;
                const std::size_t first = changedBatches[rangeStart];
                buffer.update(gpuObjects.data() + first, sizeof(Culling::GPUObjectData) * (rangeEnd - rangeStart),
                              sizeof(Culling::GPUObjectData) * first);
                rangeStart = rangeEnd;
            }
        }
    }
    // The previous vertex position uses the current height parameters.
    // Discard TAA history when they change until previous material data is available.
    if (displacementChanged)
        view->temporalAaPass.reset();
    uploadPendingRenderableBuffers();
    registry.view<TerrainGrassComponent>([](const Entity, const TerrainGrassComponent& grass) {
        grass.clearDirtyInstances();
        grass.allInstancesDirty = false;
    });
    lastTransformRevision = transformRevision;
    lastMeshRendererRevision = meshRendererRevision;
    lastTerrainGrassRevision = terrainGrassRevision;
    lastParentRevision = parentRevision;
}

[[nodiscard]] bool canUseHiZOcclusionCulling() const noexcept {
    return optimizationFeatures.gpuCulling && optimizationFeatures.occlusionCulling &&
           (!msaa.enabled() || vulkanDevice.supportsConservativeDepthResolve());
}

void updateCullingUniformBuffer(const uint32_t frame) const {
    // Empty editor scenes intentionally do not allocate culling
    // resources. The render passes already skip zero-object draws,
    // so there is no uniform buffer to update in that case.
    if (view->cullingUniformBuffers[frame].handle() == VK_NULL_HANDLE)
        return;
    constexpr float hizDepthBias = 0.0025F;
    constexpr float hizAabbExpansion = 0.01F;
    const auto previousHiZFrame = (frame + MAX_FRAMES_IN_FLIGHT - 1U) % MAX_FRAMES_IN_FLIGHT;
    const auto& hiZBuffer = view->hiZBuffers[previousHiZFrame];
    Culling::CullingUniformData data{};
    if (!viewCamera()) {
        throw std::runtime_error("Camera must be initialized before culling");
    }
    const glm::mat4 viewProjection =
        viewCamera()->projectionMatrix().native() * viewCamera()->viewMatrix().native();
    std::memcpy(data.viewProjection.data, &viewProjection, sizeof(viewProjection));
    std::memcpy(data.occlusionViewProjection.data, &view->hiZViewProjections[previousHiZFrame],
                sizeof(view->hiZViewProjections[previousHiZFrame]));
    const auto frustumPlanes = extractFrustumPlanes(viewProjection);
    for (std::size_t i = 0; i < frustumPlanes.size(); ++i)
        std::memcpy(&data.frustumPlanes[i], &frustumPlanes[i], sizeof(frustumPlanes[i]));
    data.cameraPosition = {viewCamera()->position().x(), viewCamera()->position().y(),
                           viewCamera()->position().z(), 1.0F};
    data.objectCount = static_cast<uint32_t>(gpuObjects.size());
    data.maxDrawCount = data.objectCount;
    data.hizMipCount = hiZBuffer.mipCount();
    data.enableOcclusionCulling = canUseHiZOcclusionCulling() ? 1U : 0U;
    data.viewportWidth = static_cast<float>(viewExtent().width);
    data.viewportHeight = static_cast<float>(viewExtent().height);
    data.depthBias = hizDepthBias;
    data.aabbExpansion = hizAabbExpansion;
    // Never reject objects using an uninitialized hierarchy.
    data.cameraCut = view->hiZValid[previousHiZFrame] ? 0u : 1u;
    data.shadowPass = 0;
    data.enableFrustumCulling = optimizationFeatures.gpuCulling ? 1u : 0u;
    data.drawCategory = 0;
    std::ranges::copy(drawBinOffsets[0], data.binOffsets);
    view->cullingUniformBuffers[frame].update(&data, sizeof(data));
    data.drawCategory = 1;
    std::ranges::copy(drawBinOffsets[1], data.binOffsets);
    view->foliageCullingUniformBuffers[frame].update(&data, sizeof(data));
}

void updateMeshletCullingUniformBuffer(const uint32_t frame) const {
    if (view->meshletCullingUniformBuffers[frame].handle() == VK_NULL_HANDLE || !viewCamera())
        return;
    Culling::MeshletCullUniforms data{};
    const auto previousHiZFrame = (frame + MAX_FRAMES_IN_FLIGHT - 1U) % MAX_FRAMES_IN_FLIGHT;
    const glm::mat4 viewProjection =
        viewCamera()->projectionMatrix().native() * viewCamera()->viewMatrix().native();
    std::memcpy(data.viewProjection.data, &viewProjection, sizeof(viewProjection));
    std::memcpy(data.occlusionViewProjection.data, &view->hiZViewProjections[previousHiZFrame],
                sizeof(view->hiZViewProjections[previousHiZFrame]));
    const auto planes = extractFrustumPlanes(viewProjection);
    for (std::size_t index = 0; index < planes.size(); ++index)
        std::memcpy(&data.frustumPlanes[index], &planes[index], sizeof(planes[index]));
    data.cameraX = viewCamera()->position().x();
    data.cameraY = viewCamera()->position().y();
    data.cameraZ = viewCamera()->position().z();
    data.meshletCount = globalMeshletCount;
    data.viewportWidth = static_cast<float>(viewExtent().width);
    data.viewportHeight = static_cast<float>(viewExtent().height);
    data.depthBias = 0.0025F;
    data.hiZMipCount = view->hiZValid[previousHiZFrame] ? view->hiZBuffers[previousHiZFrame].mipCount() : 0U;
    data.enableOcclusionCulling = canUseHiZOcclusionCulling() ? 1U : 0U;
    data.cameraCut = view->hiZValid[previousHiZFrame] ? 0U : 1U;
    data.lodErrorPixels =
        optimizationFeatures.automaticMeshLod ? std::max(optimizationFeatures.meshLodErrorPixels, 0.0F) : 0.0F;
    view->meshletCullingUniformBuffers[frame].update(&data, sizeof(data));
}

void updateSceneCullingUniformBuffer(const uint32_t frame) const {
    if (sceneCullingUniformBuffers[frame].handle() == VK_NULL_HANDLE)
        return;
    Culling::CullingUniformData data{};
    const Camera sceneCamera = secondaryViewCamera();
    const glm::mat4 viewProjection = sceneCamera.projectionMatrix().native() * sceneCamera.viewMatrix().native();
    std::memcpy(data.viewProjection.data, &viewProjection, sizeof(viewProjection));
    std::memcpy(data.occlusionViewProjection.data, &viewProjection, sizeof(viewProjection));
    const auto frustumPlanes = extractFrustumPlanes(viewProjection);
    for (std::size_t i = 0; i < frustumPlanes.size(); ++i)
        std::memcpy(&data.frustumPlanes[i], &frustumPlanes[i], sizeof(frustumPlanes[i]));
    data.cameraPosition = {sceneCamera.position().x(), sceneCamera.position().y(), sceneCamera.position().z(), 1.0F};
    data.objectCount = static_cast<uint32_t>(gpuObjects.size());
    data.maxDrawCount = data.objectCount;
    // Virtual Water uses these dimensions to convert a page's NDC
    // bounds to pixels. Leaving them zero rejected every Scene View
    // page as sub-pixel, even though frustum culling accepted it.
    data.viewportWidth = static_cast<float>(sceneViewportTarget.extent().width);
    data.viewportHeight = static_cast<float>(sceneViewportTarget.extent().height);
    data.hizMipCount = 0;
    data.enableOcclusionCulling = 0;
    data.enableFrustumCulling = optimizationFeatures.gpuCulling ? 1U : 0U;
    data.cameraCut = 1;
    data.shadowPass = 0;
    data.drawCategory = 0;
    std::ranges::copy(drawBinOffsets[0], data.binOffsets);
    sceneCullingUniformBuffers[frame].update(&data, sizeof(data));
    data.drawCategory = 1;
    std::ranges::copy(drawBinOffsets[1], data.binOffsets);
    sceneFoliageCullingUniformBuffers[frame].update(&data, sizeof(data));
}

void updateShadowCullingUniformBuffer(const uint32_t frame) const {
    if (shadowCullingUniformBuffers[frame].handle() == VK_NULL_HANDLE)
        return;
    constexpr float hizAabbExpansion = 0.01F;
    Culling::CullingUniformData data{};
    const glm::mat4 lightViewProjection = lightSpaceMatrix().native();
    std::memcpy(data.viewProjection.data, &lightViewProjection, sizeof(lightViewProjection));
    std::memcpy(data.occlusionViewProjection.data, &lightViewProjection, sizeof(lightViewProjection));
    const auto frustumPlanes = extractFrustumPlanes(lightViewProjection);
    for (std::size_t i = 0; i < frustumPlanes.size(); ++i)
        std::memcpy(&data.frustumPlanes[i], &frustumPlanes[i], sizeof(frustumPlanes[i]));
    const Vec3 shadowCamera =
        sceneViewportActive ? cameraController.editorPosition() : viewCamera()->position();
    data.cameraPosition = {shadowCamera.x(), shadowCamera.y(), shadowCamera.z(), 1.0F};
    data.objectCount = static_cast<uint32_t>(gpuObjects.size());
    data.maxDrawCount = shadowCullingPasses[frame].maxDrawCount();
    // Shadow culling uses only the light frustum. Camera Hi-Z cannot safely
    // reject casters which are invisible to the camera but visible to the light.
    data.enableOcclusionCulling = 0;
    data.aabbExpansion = hizAabbExpansion;
    data.cameraCut = 1;
    data.shadowPass = 1;
    data.enableFrustumCulling = optimizationFeatures.gpuCulling ? 1u : 0u;
    // Each category has its own page stride (renderer_backend_gpu_resources).
    data.drawCategory = 0;
    data.maxShadowInstances = shadowPageInstanceCapacity[0];
    shadowCullingUniformBuffers[frame].update(&data, sizeof(data));
    data.drawCategory = 1;
    data.maxDrawCount = shadowTwoSidedCullingPasses[frame].maxDrawCount();
    data.maxShadowInstances = shadowPageInstanceCapacity[1];
    shadowTwoSidedCullingUniformBuffers[frame].update(&data, sizeof(data));
}

void createUniformBuffers() {
    // Device-local when possible; see createCullingResources().
    for (Buffer& buffer : view->uniformBuffers) {
        buffer.createHostVisibleDeviceLocal(device, sizeof(UniformBufferObject), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                            vulkanDevice.allocator());
    }
}

void createSceneUniformBuffers() {
    // The secondary view (Scene View / optical sight) owns its camera uniforms.
    for (Buffer& buffer : sceneUniformBuffers) {
        buffer.createHostVisibleDeviceLocal(device, sizeof(UniformBufferObject), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                            vulkanDevice.allocator());
    }
}

VkPipeline createComputePipeline(const char* shaderPath, VkPipelineLayout layout) const {
    const auto shader = Vkutil::loadShaderModule(device, assetManager, shaderPath);
    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = shader.get();
    stage.pName = "main";
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = stage;
    info.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(device, PipelineCache::get(device), 1, &info, nullptr, &pipeline) != VK_SUCCESS) {
        throw std::runtime_error("Could not create Hi-Z compute pipeline");
    }
    return pipeline;
}
