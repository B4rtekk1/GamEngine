#include "Engine/Renderer/Vulkan/vulkan_device.h"

#include "Engine/Core/Diagnostics.h"
#include "Engine/Renderer/Materials/MaterialBuffer.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace Engine {
namespace {
constexpr std::size_t kRequiredDeviceExtensionCount = 1;
constexpr std::array<const char*, kRequiredDeviceExtensionCount> kRequiredDeviceExtensions = {
    VK_KHR_SWAPCHAIN_EXTENSION_NAME,
};

constexpr int kDiscreteGpuScoreBonus = 10'000;
constexpr int kIntegratedGpuScoreBonus = 1'000;
constexpr std::array<float, 3> kQueuePriorities = {1.0F, 1.0F, 1.0F};
} // namespace

VulkanDevice::~VulkanDevice() {
    destroy();
}

void VulkanDevice::create(VkInstance instance, VkSurfaceKHR surface) {
    if (instance == VK_NULL_HANDLE) {
        throw std::invalid_argument("Vulkan instance is null");
    }
    if (surface == VK_NULL_HANDLE) {
        throw std::invalid_argument("Vulkan surface is null");
    }
    if (device_ != VK_NULL_HANDLE || physicalDevice_ != VK_NULL_HANDLE) {
        throw std::logic_error("Vulkan device already created");
    }
    surface_ = surface;

    try {
        selectPhysicalDevice(instance);
        createLogicalDevice();

        VmaAllocatorCreateInfo allocatorInfo{};
        allocatorInfo.vulkanApiVersion = VK_API_VERSION_1_3;
        allocatorInfo.physicalDevice = physicalDevice_;
        allocatorInfo.device = device_;
        allocatorInfo.instance = instance;
        // VMA must allocate memory with DEVICE_ADDRESS support before a
        // VkBuffer created with SHADER_DEVICE_ADDRESS_BIT can expose an address.
        allocatorInfo.flags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
        if (memoryBudgetExtensionSupported_) {
            allocatorInfo.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
        }
        if (vmaCreateAllocator(&allocatorInfo, &allocator_) != VK_SUCCESS) {
            throw std::runtime_error("Could not create VMA allocator");
        }
        memoryBudgetManager_.initialize(physicalDevice_, allocator_);
    } catch (...) {
        destroy();
        throw;
    }
}

void VulkanDevice::destroy() noexcept {
    memoryBudgetManager_.reset();
    if (allocator_ != VK_NULL_HANDLE) {
        vmaDestroyAllocator(allocator_);
        allocator_ = VK_NULL_HANDLE;
    }
    if (device_ != VK_NULL_HANDLE) {
        vkDestroyDevice(device_, nullptr);
    }

    presentQueue_ = VK_NULL_HANDLE;
    graphicsQueue_ = VK_NULL_HANDLE;
    computeQueue_ = VK_NULL_HANDLE;
    transferQueue_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
    physicalDevice_ = VK_NULL_HANDLE;
    surface_ = VK_NULL_HANDLE;
    queueFamilies_ = {};
    depthResolveMode_ = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
    memoryBudgetExtensionSupported_ = false;
    meshShaderExtensionSupported_ = false;
    meshShaderSupported_ = false;
    accelerationStructureExtensionSupported_ = false;
    rayQueryExtensionSupported_ = false;
    deferredHostOperationsExtensionSupported_ = false;
    rayQuerySupported_ = false;
    fragmentQueuesSupported_ = false;
}

QueueFamilyIndices VulkanDevice::findQueueFamilies(VkPhysicalDevice candidate) const {
    QueueFamilyIndices indices;

    uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(candidate, &queueFamilyCount, nullptr);

    std::vector<VkQueueFamilyProperties> families(queueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(candidate, &queueFamilyCount, families.data());

    std::optional<uint32_t> dedicatedCompute;
    std::optional<uint32_t> generalCompute;
    std::optional<uint32_t> dedicatedTransfer;
    std::optional<uint32_t> nonGraphicsTransfer;

    for (uint32_t i = 0; i < queueFamilyCount; i++) {
        const VkQueueFamilyProperties& family = families[i];
        if (family.queueCount == 0) {
            continue;
        }

        if ((family.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0 && !indices.graphics.has_value()) {
            indices.graphics = i;
        }

        if ((family.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
            if ((family.queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0 && !dedicatedCompute.has_value()) {
                dedicatedCompute = i;
            }
            if (!generalCompute.has_value()) {
                generalCompute = i;
            }
        }
        if ((family.queueFlags & VK_QUEUE_TRANSFER_BIT) != 0) {
            const bool hasGraphics = (family.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
            const bool hasCompute = (family.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
            if (!hasGraphics && !hasCompute && !dedicatedTransfer.has_value()) {
                dedicatedTransfer = i;
            }
            if (!hasGraphics && !nonGraphicsTransfer.has_value()) {
                nonGraphicsTransfer = i;
            }
        }

        VkBool32 supportsPresent = VK_FALSE;
        if (const VkResult result = vkGetPhysicalDeviceSurfaceSupportKHR(candidate, i, surface_, &supportsPresent);
            result == VK_SUCCESS && supportsPresent == VK_TRUE) {
            indices.present = i;
        }
    }

    if (!indices.graphics.has_value()) {
        return indices;
    }

    // Prefer a compute-only family. If none exists, request a second queue
    // from the graphics family; queue family and queue index are distinct.
    if (dedicatedCompute.has_value()) {
        indices.compute = dedicatedCompute;
        indices.dedicatedComputeFamily = true;
        indices.asyncCompute = dedicatedCompute != indices.graphics;
    } else {
        const uint32_t graphicsFamily = indices.graphics.value();
        if ((families[graphicsFamily].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
            indices.compute = graphicsFamily;
            if (families[graphicsFamily].queueCount > 1) {
                indices.computeIndex = 1;
                indices.asyncCompute = true;
            }
        } else if (generalCompute.has_value()) {
            indices.compute = generalCompute;
            indices.asyncCompute = generalCompute != indices.graphics;
        }
    }

    // A Vulkan graphics queue is normally also compute-capable. Retain a
    // defined fallback for unusual devices that expose no compute queue.
    if (!indices.compute.has_value()) {
        indices.compute = indices.graphics;
    }
    if (dedicatedTransfer.has_value()) {
        indices.transfer = dedicatedTransfer;
        indices.dedicatedTransferFamily = true;
        indices.asyncTransfer = dedicatedTransfer != indices.graphics;
    } else if (nonGraphicsTransfer.has_value()) {
        indices.transfer = nonGraphicsTransfer;
        indices.asyncTransfer = nonGraphicsTransfer != indices.graphics;
    } else {
        indices.transfer = indices.graphics;
        const uint32_t graphicsFamily = indices.graphics.value();
        uint32_t nextIndex = 1;
        if (indices.compute == indices.graphics) {
            nextIndex = std::max(nextIndex, indices.computeIndex + 1);
        }
        if (families[graphicsFamily].queueCount > nextIndex) {
            indices.transferIndex = nextIndex;
            indices.asyncTransfer = true;
        }
    }
    return indices;
}

bool VulkanDevice::supportsRequiredExtensions(VkPhysicalDevice candidate) {
    uint32_t extensionCount = 0;
    if (vkEnumerateDeviceExtensionProperties(candidate, nullptr, &extensionCount, nullptr) != VK_SUCCESS) {
        return false;
    }

    std::vector<VkExtensionProperties> available(extensionCount);
    if (vkEnumerateDeviceExtensionProperties(candidate, nullptr, &extensionCount, available.data()) != VK_SUCCESS) {
        return false;
    }

    for (const auto& requiredExtension : kRequiredDeviceExtensions) {
        bool found = false;
        for (const auto& [extensionName, specVersion] : available) {
            if (std::strcmp(extensionName, requiredExtension) == 0) {
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }

    return true;
}

bool VulkanDevice::isSuitable(VkPhysicalDevice candidate) const {
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(candidate, &properties);
    if (properties.apiVersion < VK_API_VERSION_1_3) {
        return false;
    }
    VkPhysicalDeviceVulkan13Features features13{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features features12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features features11{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceFeatures2 features2{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features2.pNext = &features11;
    features11.pNext = &features12;
    features12.pNext = &features13;
    vkGetPhysicalDeviceFeatures2(candidate, &features2);
    if (features13.dynamicRendering != VK_TRUE || features13.synchronization2 != VK_TRUE ||
        features12.timelineSemaphore != VK_TRUE || features12.drawIndirectCount != VK_TRUE ||
        features12.shaderFloat16 != VK_TRUE || features12.bufferDeviceAddress != VK_TRUE ||
        features11.shaderDrawParameters != VK_TRUE || features2.features.multiDrawIndirect != VK_TRUE ||
        features2.features.shaderInt16 != VK_TRUE || features2.features.independentBlend != VK_TRUE ||
        features2.features.shaderSampledImageArrayDynamicIndexing != VK_TRUE ||
        features2.features.textureCompressionBC != VK_TRUE) {
        return false;
    }
    if (features12.descriptorIndexing != VK_TRUE || features12.runtimeDescriptorArray != VK_TRUE ||
        features12.descriptorBindingPartiallyBound != VK_TRUE ||
        features12.descriptorBindingVariableDescriptorCount != VK_TRUE ||
        features12.shaderSampledImageArrayNonUniformIndexing != VK_TRUE) {
        return false;
    }
    if (properties.limits.maxPerStageDescriptorSampledImages < MaxMaterialTextures) {
        return false;
    }
    if (!findQueueFamilies(candidate).complete()) {
        return false;
    }

    if (!supportsRequiredExtensions(candidate)) {
        return false;
    }

    return hasAdequateSwapchain(candidate);
}

bool VulkanDevice::hasAdequateSwapchain(VkPhysicalDevice candidate) const {
    uint32_t formatCount = 0;
    if (vkGetPhysicalDeviceSurfaceFormatsKHR(candidate, surface_, &formatCount, nullptr) != VK_SUCCESS ||
        formatCount == 0) {
        return false;
    }

    uint32_t presentModeCount = 0;
    return vkGetPhysicalDeviceSurfacePresentModesKHR(candidate, surface_, &presentModeCount, nullptr) == VK_SUCCESS &&
           presentModeCount > 0;
}

int VulkanDevice::scoreDevice(const VkPhysicalDevice candidate) {
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(candidate, &properties);

    int score = 0;

    if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
        score += kDiscreteGpuScoreBonus;
    } else if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
        score += kIntegratedGpuScoreBonus;
    }

    score += static_cast<int>(properties.limits.maxImageDimension2D);
    return score;
}

void VulkanDevice::selectPhysicalDevice(const VkInstance candidate) {
    uint32_t deviceCount = 0;
    if (vkEnumeratePhysicalDevices(candidate, &deviceCount, nullptr) != VK_SUCCESS || deviceCount == 0) {
        throw std::runtime_error("GPU does not support Vulkan");
    }

    std::vector<VkPhysicalDevice> candidates(deviceCount);
    if (vkEnumeratePhysicalDevices(candidate, &deviceCount, candidates.data()) != VK_SUCCESS) {
        throw std::runtime_error("GPU does not support Vulkan");
    }

    int bestScore = std::numeric_limits<int>::min();
    VkPhysicalDevice bestDevice = VK_NULL_HANDLE;

    for (const VkPhysicalDevice device : candidates) {
        if (!isSuitable(device)) {
            continue;
        }

        if (const int score = scoreDevice(device); score > bestScore) {
            bestScore = score;
            bestDevice = device;
        }
    }

    if (bestDevice == VK_NULL_HANDLE) {
        throw std::runtime_error("GPU does not support the required queues and swapchain");
    }

    physicalDevice_ = bestDevice;
    uint32_t extensionCount = 0;
    vkEnumerateDeviceExtensionProperties(physicalDevice_, nullptr, &extensionCount, nullptr);
    std::vector<VkExtensionProperties> extensions(extensionCount);
    vkEnumerateDeviceExtensionProperties(physicalDevice_, nullptr, &extensionCount, extensions.data());
    memoryBudgetExtensionSupported_ = std::ranges::any_of(extensions, [](const VkExtensionProperties& extension) {
        return std::strcmp(extension.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
    });
    meshShaderExtensionSupported_ = std::ranges::any_of(extensions, [](const VkExtensionProperties& extension) {
        return std::strcmp(extension.extensionName, VK_EXT_MESH_SHADER_EXTENSION_NAME) == 0;
    });
    accelerationStructureExtensionSupported_ =
        std::ranges::any_of(extensions, [](const VkExtensionProperties& extension) {
            return std::strcmp(extension.extensionName, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) == 0;
        });
    rayQueryExtensionSupported_ = std::ranges::any_of(extensions, [](const VkExtensionProperties& extension) {
        return std::strcmp(extension.extensionName, VK_KHR_RAY_QUERY_EXTENSION_NAME) == 0;
    });
    deferredHostOperationsExtensionSupported_ =
        std::ranges::any_of(extensions, [](const VkExtensionProperties& extension) {
            return std::strcmp(extension.extensionName, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) == 0;
        });
    if (meshShaderExtensionSupported_) {
        VkPhysicalDeviceMeshShaderFeaturesEXT meshFeatures{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
        };
        VkPhysicalDeviceFeatures2 features{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &meshFeatures,
        };
        vkGetPhysicalDeviceFeatures2(physicalDevice_, &features);
        meshShaderSupported_ = meshFeatures.meshShader == VK_TRUE;
    }
    // Ray query is deliberately all-or-nothing: acceleration structures
    // require deferred host operations, and enabling a partial extension
    // set would make logical-device creation fail on otherwise valid GPUs.
    if (accelerationStructureExtensionSupported_ && rayQueryExtensionSupported_ &&
        deferredHostOperationsExtensionSupported_) {
        VkPhysicalDeviceRayQueryFeaturesKHR rayQueryFeatures{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
        };
        VkPhysicalDeviceAccelerationStructureFeaturesKHR accelerationStructureFeatures{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
            .pNext = &rayQueryFeatures,
        };
        VkPhysicalDeviceFeatures2 features{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &accelerationStructureFeatures,
        };
        vkGetPhysicalDeviceFeatures2(physicalDevice_, &features);
        rayQuerySupported_ =
            accelerationStructureFeatures.accelerationStructure == VK_TRUE && rayQueryFeatures.rayQuery == VK_TRUE;
    }
    const auto hasExtension = [&extensions](const char* name) {
        return std::ranges::any_of(extensions, [name](const VkExtensionProperties& extension) {
            return std::strcmp(extension.extensionName, name) == 0;
        });
    };
    // Slang declares both the EXT and the NV invocation-reorder capability
    // for HitObject code, so the DDGI path needs both extensions.
    if (rayQuerySupported_ && hasExtension(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME) &&
        hasExtension(VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
        hasExtension(VK_NV_PARTITIONED_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
        hasExtension(VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME) &&
        hasExtension(VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME)) {
        VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV reorderNv{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV,
        };
        VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT reorder{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_EXT,
            .pNext = &reorderNv,
        };
        VkPhysicalDevicePartitionedAccelerationStructureFeaturesNV partitioned{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PARTITIONED_ACCELERATION_STRUCTURE_FEATURES_NV,
            .pNext = &reorder,
        };
        VkPhysicalDeviceClusterAccelerationStructureFeaturesNV clusters{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV,
            .pNext = &partitioned,
        };
        VkPhysicalDeviceRayTracingPipelineFeaturesKHR pipeline{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
            .pNext = &clusters,
        };
        VkPhysicalDeviceFeatures2 features{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &pipeline,
        };
        vkGetPhysicalDeviceFeatures2(physicalDevice_, &features);
        clusterRayTracingSupported_ =
            features.features.shaderInt64 == VK_TRUE && pipeline.rayTracingPipeline == VK_TRUE &&
            pipeline.rayTracingPipelineTraceRaysIndirect == VK_TRUE && clusters.clusterAccelerationStructure == VK_TRUE &&
            partitioned.partitionedAccelerationStructure == VK_TRUE && reorder.rayTracingInvocationReorder == VK_TRUE &&
            reorderNv.rayTracingInvocationReorder == VK_TRUE;
    }
    if (rayQuerySupported_ && hasExtension(VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME)) {
        VkPhysicalDeviceOpacityMicromapFeaturesEXT micromap{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT,
        };
        VkPhysicalDeviceFeatures2 features{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &micromap,
        };
        vkGetPhysicalDeviceFeatures2(physicalDevice_, &features);
        opacityMicromapSupported_ = micromap.micromap == VK_TRUE && features.features.shaderInt64 == VK_TRUE;
    }
    // Cooperative vectors (tensor-core MLP inference inside shaders) for the
    // neural scope. Slang's CoopVec code also needs the Vulkan memory model
    // and replicated composites. The FP16 x FP16 -> FP16 combination must be
    // listed for the exact input/matrix/bias/result types the shader uses.
    if (hasExtension(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME) &&
        hasExtension(VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME)) {
        VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT replicated{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT,
        };
        VkPhysicalDeviceCooperativeVectorFeaturesNV coopVec{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV,
            .pNext = &replicated,
        };
        VkPhysicalDeviceVulkan12Features features12{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            .pNext = &coopVec,
        };
        VkPhysicalDeviceFeatures2 features{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &features12,
        };
        vkGetPhysicalDeviceFeatures2(physicalDevice_, &features);
        VkPhysicalDeviceCooperativeVectorPropertiesNV coopVecProperties{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_PROPERTIES_NV,
        };
        VkPhysicalDeviceProperties2 properties{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &coopVecProperties,
        };
        vkGetPhysicalDeviceProperties2(physicalDevice_, &properties);
        bool fp16Combination = false;
        const auto getCombinations = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeVectorPropertiesNV>(
            vkGetInstanceProcAddr(candidate, "vkGetPhysicalDeviceCooperativeVectorPropertiesNV"));
        if (getCombinations != nullptr) {
            uint32_t count = 0;
            getCombinations(physicalDevice_, &count, nullptr);
            std::vector<VkCooperativeVectorPropertiesNV> combinations(
                count, VkCooperativeVectorPropertiesNV{.sType = VK_STRUCTURE_TYPE_COOPERATIVE_VECTOR_PROPERTIES_NV});
            getCombinations(physicalDevice_, &count, combinations.data());
            fp16Combination = std::ranges::any_of(combinations, [](const VkCooperativeVectorPropertiesNV& c) {
                return c.inputType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                       c.inputInterpretation == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                       c.matrixInterpretation == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                       c.biasInterpretation == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                       c.resultType == VK_COMPONENT_TYPE_FLOAT16_KHR;
                // c.transpose only says whether the matrix may also be used
                // transposed (the shader multiplies untransposed); NVIDIA
                // lists FP16 with transpose = VK_TRUE.
            });
        }
        cooperativeVectorSupported_ = coopVec.cooperativeVector == VK_TRUE &&
                                      replicated.shaderReplicatedComposites == VK_TRUE &&
                                      features12.vulkanMemoryModel == VK_TRUE &&
                                      features12.vulkanMemoryModelDeviceScope == VK_TRUE &&
                                      (coopVecProperties.cooperativeVectorSupportedStages &
                                       VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                                      fp16Combination;
    }
    queueFamilies_ = findQueueFamilies(physicalDevice_);
    VkPhysicalDeviceDepthStencilResolveProperties depthResolveProperties{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES,
    };
    VkPhysicalDeviceProperties2 properties2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &depthResolveProperties,
    };
    vkGetPhysicalDeviceProperties2(physicalDevice_, &properties2);
    if ((depthResolveProperties.supportedDepthResolveModes & VK_RESOLVE_MODE_MAX_BIT) != 0) {
        depthResolveMode_ = VK_RESOLVE_MODE_MAX_BIT;
    }
}

void VulkanDevice::createLogicalDevice() {
    if (physicalDevice_ == VK_NULL_HANDLE || !queueFamilies_.complete()) {
        throw std::logic_error("GPU does not exist");
    }

    std::map<uint32_t, uint32_t> requestedQueueCounts;
    const auto requireQueue = [&requestedQueueCounts](const uint32_t family, const uint32_t index) {
        auto& count = requestedQueueCounts[family];
        count = std::max(count, index + 1);
    };
    requireQueue(queueFamilies_.graphics.value(), queueFamilies_.graphicsIndex);
    requireQueue(queueFamilies_.present.value(), queueFamilies_.presentIndex);
    requireQueue(queueFamilies_.compute.value(), queueFamilies_.computeIndex);
    requireQueue(queueFamilies_.transfer.value(), queueFamilies_.transferIndex);

    std::vector<VkDeviceQueueCreateInfo> queueCreateInfos;
    queueCreateInfos.reserve(requestedQueueCounts.size());

    for (const auto& [family, count] : requestedQueueCounts) {
        VkDeviceQueueCreateInfo queueInfo{};
        queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueInfo.queueFamilyIndex = family;
        queueInfo.queueCount = count;
        queueInfo.pQueuePriorities = kQueuePriorities.data();
        queueCreateInfos.push_back(queueInfo);
    }

    VkPhysicalDeviceVulkan13Features features13{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    features13.dynamicRendering = VK_TRUE;
    features13.synchronization2 = VK_TRUE;
    // Mandatory in Vulkan 1.3. Raster forward shading keeps helper lanes out
    // of the hybrid reflections' queue (IsHelperLane).
    features13.shaderDemoteToHelperInvocation = VK_TRUE;
    VkPhysicalDeviceVulkan12Features features12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    features12.timelineSemaphore = VK_TRUE;
    features12.drawIndirectCount = VK_TRUE;
    features12.shaderFloat16 = VK_TRUE;
    features12.bufferDeviceAddress = VK_TRUE;
    features12.descriptorIndexing = VK_TRUE;
    features12.runtimeDescriptorArray = VK_TRUE;
    features12.descriptorBindingPartiallyBound = VK_TRUE;
    features12.descriptorBindingVariableDescriptorCount = VK_TRUE;
    features12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    features12.pNext = &features13;
    VkPhysicalDeviceVulkan11Features features11{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    features11.shaderDrawParameters = VK_TRUE;
    features11.pNext = &features12;
    VkPhysicalDeviceFeatures2 features2{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceFeatures availableCoreFeatures{};
    vkGetPhysicalDeviceFeatures(physicalDevice_, &availableCoreFeatures);
    features2.features.multiDrawIndirect = VK_TRUE;
    features2.features.shaderInt16 = VK_TRUE;
    // MRT passes mask attachments differently; the depth prepass writes
    // velocity and view normals while leaving HDR colour untouched.
    features2.features.independentBlend = VK_TRUE;
    features2.features.shaderSampledImageArrayDynamicIndexing = VK_TRUE;
    features2.features.textureCompressionBC = VK_TRUE;
    // Anisotropic filtering is optional in Vulkan. Enable it when the
    // selected GPU exposes it; texture samplers query the same capability.
    features2.features.samplerAnisotropy = availableCoreFeatures.samplerAnisotropy;
    // The visibility-buffer prepass reads SV_PrimitiveID in its fragment
    // stage, which SPIR-V compilers declare with the Geometry capability.
    features2.features.geometryShader = availableCoreFeatures.geometryShader;
    // Raster forward shading appends the reflections it hands on to the
    // ray-traced pass with one wave-aggregated atomic.
    features2.features.fragmentStoresAndAtomics = availableCoreFeatures.fragmentStoresAndAtomics;
    {
        VkPhysicalDeviceSubgroupProperties subgroup{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                               .pNext = &subgroup};
        vkGetPhysicalDeviceProperties2(physicalDevice_, &properties);
        fragmentQueuesSupported_ = availableCoreFeatures.fragmentStoresAndAtomics == VK_TRUE &&
                                   (subgroup.supportedStages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0 &&
                                   (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT) != 0 &&
                                   (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0 &&
                                   (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0;
    }
    features2.pNext = &features11;

    VkPhysicalDeviceMeshShaderFeaturesEXT enabledMeshFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
    };
    if (meshShaderSupported_) {
        VkPhysicalDeviceMeshShaderFeaturesEXT availableMeshFeatures{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
        };
        VkPhysicalDeviceFeatures2 availableFeatures{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &availableMeshFeatures,
        };
        vkGetPhysicalDeviceFeatures2(physicalDevice_, &availableFeatures);
        enabledMeshFeatures.meshShader = availableMeshFeatures.meshShader;
        // Task shaders are useful for a later amplification stage, but mesh
        // shaders and compute-driven meshlet culling do not require them.
    }
    VkPhysicalDeviceAccelerationStructureFeaturesKHR enabledAccelerationStructureFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
    };
    VkPhysicalDeviceRayQueryFeaturesKHR enabledRayQueryFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
    };
    if (rayQuerySupported_) {
        enabledAccelerationStructureFeatures.accelerationStructure = VK_TRUE;
        enabledRayQueryFeatures.rayQuery = VK_TRUE;
    }
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR enabledRayTracingPipelineFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
        .rayTracingPipeline = VK_TRUE,
        .rayTracingPipelineTraceRaysIndirect = VK_TRUE,
    };
    VkPhysicalDeviceClusterAccelerationStructureFeaturesNV enabledClusterFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV,
        .clusterAccelerationStructure = VK_TRUE,
    };
    VkPhysicalDevicePartitionedAccelerationStructureFeaturesNV enabledPartitionedFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PARTITIONED_ACCELERATION_STRUCTURE_FEATURES_NV,
        .partitionedAccelerationStructure = VK_TRUE,
    };
    VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT enabledReorderFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_EXT,
        .rayTracingInvocationReorder = VK_TRUE,
    };
    VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV enabledReorderNvFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV,
        .rayTracingInvocationReorder = VK_TRUE,
    };
    if (clusterRayTracingSupported_ || opacityMicromapSupported_)
        features2.features.shaderInt64 = VK_TRUE;
    VkPhysicalDeviceOpacityMicromapFeaturesEXT enabledMicromapFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT,
        .micromap = VK_TRUE,
    };

    // Keep a single canonical feature chain.  Optional feature structs
    // are linked only after their extension set and feature bits passed
    // probing during physical-device selection.
    void** nextFeature = &features13.pNext;
    if (meshShaderSupported_) {
        *nextFeature = &enabledMeshFeatures;
        nextFeature = &enabledMeshFeatures.pNext;
    }
    if (rayQuerySupported_) {
        *nextFeature = &enabledAccelerationStructureFeatures;
        enabledAccelerationStructureFeatures.pNext = &enabledRayQueryFeatures;
        nextFeature = &enabledRayQueryFeatures.pNext;
    }
    if (clusterRayTracingSupported_) {
        *nextFeature = &enabledRayTracingPipelineFeatures;
        enabledRayTracingPipelineFeatures.pNext = &enabledClusterFeatures;
        enabledClusterFeatures.pNext = &enabledPartitionedFeatures;
        enabledPartitionedFeatures.pNext = &enabledReorderFeatures;
        enabledReorderFeatures.pNext = &enabledReorderNvFeatures;
        nextFeature = &enabledReorderNvFeatures.pNext;
    }
    if (opacityMicromapSupported_) {
        *nextFeature = &enabledMicromapFeatures;
        nextFeature = &enabledMicromapFeatures.pNext;
    }
    VkPhysicalDeviceCooperativeVectorFeaturesNV enabledCoopVecFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV,
        .cooperativeVector = VK_TRUE,
    };
    VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT enabledReplicatedFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT,
        .shaderReplicatedComposites = VK_TRUE,
    };
    if (cooperativeVectorSupported_) {
        features12.vulkanMemoryModel = VK_TRUE;
        features12.vulkanMemoryModelDeviceScope = VK_TRUE;
        *nextFeature = &enabledCoopVecFeatures;
        enabledCoopVecFeatures.pNext = &enabledReplicatedFeatures;
        nextFeature = &enabledReplicatedFeatures.pNext;
    }
    std::vector<const char*> enabledExtensions(kRequiredDeviceExtensions.begin(), kRequiredDeviceExtensions.end());
    if (memoryBudgetExtensionSupported_) {
        enabledExtensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    }
    if (meshShaderSupported_) {
        enabledExtensions.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
    }
    if (rayQuerySupported_) {
        enabledExtensions.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        enabledExtensions.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        enabledExtensions.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
    }
    if (clusterRayTracingSupported_) {
        enabledExtensions.push_back(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
        enabledExtensions.push_back(VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        enabledExtensions.push_back(VK_NV_PARTITIONED_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        enabledExtensions.push_back(VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME);
        enabledExtensions.push_back(VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME);
    }
    if (opacityMicromapSupported_)
        enabledExtensions.push_back(VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME);
    if (cooperativeVectorSupported_) {
        enabledExtensions.push_back(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME);
        enabledExtensions.push_back(VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME);
    }
    VkDeviceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    createInfo.queueCreateInfoCount = static_cast<uint32_t>(queueCreateInfos.size());
    createInfo.pQueueCreateInfos = queueCreateInfos.data();
    createInfo.pNext = &features2;
    createInfo.enabledExtensionCount = static_cast<uint32_t>(enabledExtensions.size());
    createInfo.ppEnabledExtensionNames = enabledExtensions.data();

    const VkResult result = vkCreateDevice(physicalDevice_, &createInfo, nullptr, &device_);
    if (result != VK_SUCCESS) {
        throw std::runtime_error("GPU does not support the requested logical device creation (VkResult " +
                                 std::to_string(static_cast<int>(result)) + ")");
    }

    vkGetDeviceQueue(device_, queueFamilies_.graphics.value(), queueFamilies_.graphicsIndex, &graphicsQueue_);

    vkGetDeviceQueue(device_, queueFamilies_.present.value(), queueFamilies_.presentIndex, &presentQueue_);

    vkGetDeviceQueue(device_, queueFamilies_.compute.value(), queueFamilies_.computeIndex, &computeQueue_);
    vkGetDeviceQueue(device_, queueFamilies_.transfer.value(), queueFamilies_.transferIndex, &transferQueue_);

    Diagnostics::instance().report(
        DiagnosticSeverity::Info,
        "Vulkan queues: Graphics: family=" + std::to_string(queueFamilies_.graphics.value()) +
            " index=" + std::to_string(queueFamilies_.graphicsIndex) + "; Compute: family=" +
            std::to_string(queueFamilies_.compute.value()) + " index=" + std::to_string(queueFamilies_.computeIndex) +
            "; Transfer: family=" + std::to_string(queueFamilies_.transfer.value()) +
            " index=" + std::to_string(queueFamilies_.transferIndex) +
            "; Async compute: " + (queueFamilies_.asyncCompute ? "YES" : "NO") +
            "; Async transfer: " + (queueFamilies_.asyncTransfer ? "YES" : "NO") +
            "; Dedicated transfer family: " + (queueFamilies_.dedicatedTransferFamily ? "YES" : "NO") +
            "; Dedicated compute family: " + (queueFamilies_.dedicatedComputeFamily ? "YES" : "NO"),
        {.subsystem = "Vulkan"});
}
} // namespace Engine
