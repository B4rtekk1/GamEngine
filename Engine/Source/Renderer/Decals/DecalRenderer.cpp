#include "Engine/Renderer/Decals/DecalRenderer.h"

#include "Engine/Assets/AssetManager.h"
#include "Engine/Core/Diagnostics.h"
#include "Engine/Core/Transform.h"
#include "Engine/ECS/Registry.h"
#include "Engine/Renderer/Passes/ShadowPass.h"

#include <array>
#include <limits>
#include <stdexcept>

namespace Engine {
static_assert(ShadowPass::DecalTextureCount == Decals::MaxDecalTextures);

DecalRenderer::~DecalRenderer() {
    destroy();
}

void DecalRenderer::create(const VkPhysicalDevice physicalDevice, const VkDevice device, const VmaAllocator allocator,
                           const VkCommandPool commandPool, const VkQueue queue, const std::uint32_t frameCount) {
    destroy();
    physicalDevice_ = physicalDevice;
    device_ = device;
    allocator_ = allocator;
    commandPool_ = commandPool;
    queue_ = queue;
    decalBuffers_.resize(frameCount);
    gridBuffers_.resize(frameCount);
    gridParams_.assign(frameCount, glm::vec4{0.0F});
    const std::vector<std::uint32_t> emptyGrid(Decals::GridBufferWords, 0U);
    for (std::uint32_t frame = 0; frame < frameCount; ++frame) {
        // Every forward pixel inside the grid reads these: keep them in
        // device-local memory the CPU can still write.
        decalBuffers_[frame].createHostVisibleDeviceLocal(device, sizeof(Decals::GpuDecal) * Decals::MaxDecals,
                                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, allocator);
        gridBuffers_[frame].createHostVisibleDeviceLocal(device, sizeof(std::uint32_t) * Decals::GridBufferWords,
                                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, allocator);
        const Decals::GpuDecal empty{};
        decalBuffers_[frame].update(&empty, sizeof(empty));
        gridBuffers_[frame].update(emptyGrid.data(), sizeof(std::uint32_t) * emptyGrid.size());
    }
    constexpr std::array<std::uint8_t, 4> white{255, 255, 255, 255};
    fallback_.create(physicalDevice, device, commandPool, queue, 1, 1, white, TextureColorSpace::SRGB, false,
                     allocator);
}

void DecalRenderer::destroy() noexcept {
    for (Buffer& buffer : decalBuffers_)
        buffer.destroy();
    for (Buffer& buffer : gridBuffers_)
        buffer.destroy();
    decalBuffers_.clear();
    gridBuffers_.clear();
    gridParams_.clear();
    for (Slot& slot : slots_) {
        slot.texture.destroy();
        slot.key.clear();
        slot.lastUsed = 0;
    }
    slotByKey_.clear();
    failedKeys_.clear();
    fallback_.destroy();
    device_ = VK_NULL_HANDLE;
}

std::int32_t DecalRenderer::resolveTexture(const std::string& path, const bool srgb, Assets::AssetManager& assets) {
    if (path.empty())
        return -1;
    const std::string key = (srgb ? "srgb:" : "linear:") + path;
    if (const auto found = slotByKey_.find(key); found != slotByKey_.end()) {
        slots_[found->second].lastUsed = updateSerial_;
        return static_cast<std::int32_t>(found->second);
    }
    if (failedKeys_.contains(key))
        return -1;

    // A free slot, else the least recently used one not drawn this frame.
    std::uint32_t chosen = std::numeric_limits<std::uint32_t>::max();
    std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
    for (std::uint32_t index = 0; index < slots_.size(); ++index) {
        if (slots_[index].key.empty()) {
            chosen = index;
            break;
        }
        if (slots_[index].lastUsed != updateSerial_ && slots_[index].lastUsed < oldest) {
            oldest = slots_[index].lastUsed;
            chosen = index;
        }
    }
    if (chosen == std::numeric_limits<std::uint32_t>::max())
        return -1;

    const auto handle = assets.loadTexture(path);
    const Assets::TextureAsset* asset = handle.get();
    if (asset == nullptr || (asset->width == 0 && !asset->cooked && !asset->gtex)) {
        failedKeys_.insert(key);
        Diagnostics::instance().report(DiagnosticSeverity::Warning, "[Decals] Could not load decal image " + path);
        return -1;
    }
    // Frames in flight may still sample the slot being replaced, and every
    // descriptor set is rewritten afterwards: retire them all first.
    if (!texturesChanged_) {
        if (vkDeviceWaitIdle(device_) != VK_SUCCESS)
            throw std::runtime_error("Could not idle the device to update decal images");
        texturesChanged_ = true;
    }
    Slot& slot = slots_[chosen];
    if (!slot.key.empty())
        slotByKey_.erase(slot.key);
    slot.texture.destroy();
    slot.texture.createFromAsset(physicalDevice_, device_, commandPool_, queue_, *asset,
                                 srgb ? TextureColorSpace::SRGB : TextureColorSpace::Linear, allocator_);
    slot.key = key;
    slot.lastUsed = updateSerial_;
    slotByKey_.emplace(key, chosen);
    return static_cast<std::int32_t>(chosen);
}

bool DecalRenderer::update(const Registry& registry, Assets::AssetManager& assets, const std::uint32_t frame,
                           const glm::vec3& centre) {
    if (!created() || frame >= decalBuffers_.size())
        return false;
    ++updateSerial_;
    texturesChanged_ = false;
    instances_.clear();
    registry.view<Transform, DecalComponent>([&](const Entity, const Transform& transform, const DecalComponent& decal) {
        if (!decal.visible())
            return;
        Decals::DecalInstance instance;
        instance.world = transform.worldMatrix().native();
        instance.decal = &decal;
        if (decal.shape == DecalShape::Texture) {
            instance.albedoSlot = resolveTexture(decal.albedoTexture, true, assets);
            instance.normalSlot = resolveTexture(decal.normalTexture, false, assets);
            if (instance.albedoSlot < 0 && instance.normalSlot < 0)
                return;
        }
        instances_.push_back(instance);
    });
    Decals::buildDecalFrame(instances_, centre, frame_);
    lastDecalCount_ = static_cast<std::uint32_t>(frame_.decals.size());
    gridParams_[frame] = frame_.gridParams;
    if (!frame_.decals.empty()) {
        decalBuffers_[frame].update(frame_.decals.data(), sizeof(Decals::GpuDecal) * frame_.decals.size());
        gridBuffers_[frame].update(frame_.grid.data(), sizeof(std::uint32_t) * frame_.grid.size());
    }
    return texturesChanged_;
}

void DecalRenderer::bind(const ShadowPass& descriptors) const {
    if (!created() || descriptors.descriptorSetLayout() == VK_NULL_HANDLE)
        return;
    std::array<VkDescriptorImageInfo, Decals::MaxDecalTextures> images{};
    const VkDescriptorImageInfo fallback{fallback_.sampler(), fallback_.imageView(),
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    for (std::uint32_t index = 0; index < images.size(); ++index) {
        const Slot& slot = slots_[index];
        images[index] = slot.texture.valid() ? VkDescriptorImageInfo{slot.texture.sampler(), slot.texture.imageView(),
                                                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
                                             : fallback;
    }
    for (std::uint32_t frame = 0; frame < decalBuffers_.size(); ++frame)
        descriptors.setDecals(frame, decalBuffers_[frame].handle(), gridBuffers_[frame].handle(), images);
}
} // namespace Engine
