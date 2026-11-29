void initWindow() const {
    if (!window) {
        throw std::invalid_argument("Renderer requires an application-owned SDL window");
    }
}

void initVulkanCore() {
    const char* basePath = SDL_GetBasePath();
    assetManager.set_asset_root(basePath ? std::filesystem::path(basePath) : std::filesystem::path{});
    Assets::register_default_asset_loaders(assetManager);
    assetManager.set_error_handler([](const std::string& message) { std::cerr << "[Assets] " << message << '\n'; });
    createInstance();
    setupDebugMessenger();
    createSurface();
    vulkanDevice.create(instance, surface);
    device = vulkanDevice.logical();
    pipelineCache.create(vulkanDevice.physical(), device,
                         (projectRoot.empty() ? assetManager.asset_root() : projectRoot) / "Library" / "Vulkan");
    loadShadowTraceDecision((projectRoot.empty() ? assetManager.asset_root() : projectRoot) / "Library" / "Vulkan");
    if (vulkanDevice.supportsRayQuery())
        accelerationStructures.create(vulkanDevice.physical(), device, vulkanDevice.allocator());
    gpuTimestampProfiler.create(vulkanDevice.physical(), device);
    waitForDrawableExtent();
    createSwapChain();
    createCommandPool();
    const bool useAsyncTransfer = renderPath == RenderPath::AsyncCompute && vulkanDevice.hasAsyncTransferQueue();
    uploadContext.create(device, useAsyncTransfer ? vulkanDevice.transferQueue() : vulkanDevice.graphicsQueue(),
                         useAsyncTransfer ? vulkanDevice.transferQueueFamily() : vulkanDevice.graphicsQueueFamily(),
                         vulkanDevice.graphicsQueue(), vulkanDevice.graphicsQueueFamily(),
                         renderPath == RenderPath::AsyncCompute ? vulkanDevice.computeQueueFamily()
                                                                : vulkanDevice.graphicsQueueFamily(),
                         vulkanDevice.allocator());
    UploadContext::setCurrent(&uploadContext);
    createCommandBuffers();
    createSyncObjects();
    createEditorUiResources(false);
}

void createImageBasedLighting() {
    // SDL's base path is the executable directory. Development
    // projects use Assets, while packaged builds use Content.
    const auto runtimeRoot = projectRoot.empty() ? assetManager.asset_root() : projectRoot;
    const auto contentDirectory = runtimeRoot / "Content";
    const auto assetDirectory =
        std::filesystem::is_directory(contentDirectory) ? contentDirectory : runtimeRoot / "Assets";
    const auto hdrEnvironment = assetDirectory / "Environment.hdr";
    const auto exrEnvironment = assetDirectory / "Environment.exr";
    const auto sceneEnvironment = scene.environmentEquirectangular();
    auto sceneEnvironmentPath = sceneEnvironment;
    // Older scenes stored the source tree's "Assets/" prefix. The
    // serialized environment path is asset-root-relative, so accept
    // that legacy form while resolving both development and packaged
    // layouts.
    if (!sceneEnvironmentPath.empty() && sceneEnvironmentPath.is_relative()) {
        const auto first = sceneEnvironmentPath.begin();
        if (first != sceneEnvironmentPath.end() &&
            (first->generic_string() == "Assets" || first->generic_string() == "Content")) {
            sceneEnvironmentPath = sceneEnvironmentPath.lexically_relative(*first);
        }
    }
    const auto environmentPath = !environmentEquirectangularPath.empty() ? environmentEquirectangularPath
                                 : sceneEnvironmentPath.empty()
                                     ? (std::filesystem::exists(hdrEnvironment)   ? hdrEnvironment
                                        : std::filesystem::exists(exrEnvironment) ? exrEnvironment
                                                                                  : std::filesystem::path{})
                                 : sceneEnvironmentPath.is_absolute() ? sceneEnvironmentPath
                                                                      : assetDirectory / sceneEnvironmentPath;
    const IblBuildKey key = iblBuildKey(environmentPath, runtimeRoot / "Library");
    if (builtIblKey == key && imageBasedLighting.descriptors()[0].imageView != VK_NULL_HANDLE)
        return;
    imageBasedLighting.create(vulkanDevice.physical(), device, commandPool, vulkanDevice.graphicsQueue(),
                              vulkanDevice.allocator(), environmentPath, runtimeRoot / "Library",
                              iblQualitySettings(iblQuality));
    builtIblKey = key;
}

[[nodiscard]] IblBuildKey iblBuildKey(const std::filesystem::path& environment,
                                      const std::filesystem::path& library) const {
    std::error_code error;
    const auto modified = environment.empty() ? std::filesystem::file_time_type{}
                                              : std::filesystem::last_write_time(environment, error);
    return {environment.lexically_normal(), error ? std::filesystem::file_time_type{} : modified,
            library.lexically_normal(), iblQuality};
}

void initSceneResources() {
    const auto timeInitialization = [](const std::string_view stage, const auto& initialize) {
        const auto startedAt = std::chrono::steady_clock::now();
        initialize();
        SDL_PumpEvents();
        const auto elapsed = std::chrono::steady_clock::now() - startedAt;
        const auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
        Diagnostics::instance().report(DiagnosticSeverity::Info,
                                       "[GPUInit] " + std::string{stage} + ": " + std::to_string(milliseconds) + " ms",
                                       {.subsystem = "Renderer"});
    };

    timeInitialization("Depth", [&] {
        GE_PROFILE_SCOPE("Renderer.RenderTargets");
        view->depthBuffer.initialize(vulkanDevice.physical(), device, vulkanDevice.allocator());
        const VkSampleCountFlagBits requestedSamples =
            antialiasingLevel == AntialiasingLevel::MSAA4x   ? VK_SAMPLE_COUNT_4_BIT
            : antialiasingLevel == AntialiasingLevel::MSAA2x ? VK_SAMPLE_COUNT_2_BIT
                                                             : VK_SAMPLE_COUNT_1_BIT;
        msaa.initialize(vulkanDevice.physical(), device, requestedSamples, vulkanDevice.allocator());
        view->hdrBuffer.create(vulkanDevice.physical(), device, viewExtent(), vulkanDevice.allocator(),
                     VK_FILTER_LINEAR, HdrBuffer::Format, true); // storage: deferred local lights
        view->hdrBufferInitialized = false;
        view->opaqueSceneColor.create(vulkanDevice.physical(), device, viewExtent(), vulkanDevice.allocator());
        view->opaqueSceneColorInitialized = false;
        msaa.create(viewExtent(), HdrBuffer::Format);
        createDepthResources();
    });
    timeInitialization("GTAO", [&] {
        GE_PROFILE_SCOPE("Renderer.GTAO");
        createGtaoPass();
        createSsgiPass();
        createSsrPass();
    });
    timeInitialization("Material textures", [&] {
        GE_PROFILE_SCOPE("Renderer.MaterialTextures");
        createMaterialTextures();
    });
    timeInitialization("IBL", [&] {
        GE_PROFILE_SCOPE("Renderer.IBL");
        createImageBasedLighting();
    });
    timeInitialization("Mesh buffers", [&] {
        GE_PROFILE_SCOPE("Renderer.MeshUpload");
        createMeshBuffers();
    });
    lastRenderTopologyRevision = registry.renderTopologyRevision();
    lastParticleEmitterRevision = registry.componentRevision<ParticleEmitterComponent>();
    lastFlipbookEmitterRevision = registry.componentRevision<FlipbookEmitterComponent>();
    timeInitialization("Instance buffer", [&] {
        GE_PROFILE_SCOPE("Renderer.InstanceBuffers");
        createInstanceBuffer();
    });
    captureRenderTopologyBaseline();
    timeInitialization("Uniform buffers", [&] {
        GE_PROFILE_SCOPE("Renderer.UniformBuffers");
        createUniformBuffers();
    });
    timeInitialization("Scene uniform buffers", [&] {
        GE_PROFILE_SCOPE("Renderer.UniformBuffers");
        createSceneUniformBuffers();
    });
    timeInitialization("Culling", [&] {
        GE_PROFILE_SCOPE("Renderer.Culling");
        createCullingResources();
    });
    timeInitialization("Shadows", [&] {
        GE_PROFILE_SCOPE("Renderer.Shadows");
        createShadowPass();
    });
    timeInitialization("Scene descriptors", [&] {
        GE_PROFILE_SCOPE("Renderer.Pipelines");
        createSceneDescriptorPass();
    });
    timeInitialization("Forward pipelines", [&] {
        GE_PROFILE_SCOPE("Renderer.Pipelines");
        createForwardPass();
    });
    timeInitialization("Sky", [&] {
        GE_PROFILE_SCOPE("Renderer.Pipelines");
        createSkyPass();
    });
    timeInitialization("Framebuffers", [&] {
        GE_PROFILE_SCOPE("Renderer.Pipelines");
        createFramebuffers();
    });
    timeInitialization("Scene viewport", [&] {
        GE_PROFILE_SCOPE("Renderer.Pipelines");
        createSceneViewportResources();
    });
    timeInitialization("Particles", [&] {
        GE_PROFILE_SCOPE("Renderer.Pipelines");
        createParticleResources();
    });
    timeInitialization("Scene sky", [&] {
        GE_PROFILE_SCOPE("Renderer.Pipelines");
        createSceneSkyPass();
    });
    timeInitialization("TAA", [&] {
        GE_PROFILE_SCOPE("Renderer.PostProcess");
        createTemporalAaPass();
    });
    timeInitialization("Bloom", [&] {
        GE_PROFILE_SCOPE("Renderer.PostProcess");
        createBloomPass();
    });
    timeInitialization("Tonemap", [&] {
        GE_PROFILE_SCOPE("Renderer.PostProcess");
        createTonemapPass();
    });
    timeInitialization("UI resources", [&] {
        GE_PROFILE_SCOPE("Renderer.EditorResources");
        createUIResources();
    });
    timeInitialization("Editor viewport textures", [&] {
        GE_PROFILE_SCOPE("Renderer.EditorResources");
        refreshEditorViewportTextures();
    });
    // Shader modules no longer need their source text after pipeline
    // creation. Release cache-only asset records before the main loop.
    assetManager.unload_unused();
}

// ---------- INSTANCE / DEBUG ----------

static std::vector<const char*> getRequiredExtensions(const bool useValidation) {
    Uint32 sdlExtensionCount = 0;
    const char* const* sdlExtensions = SDL_Vulkan_GetInstanceExtensions(&sdlExtensionCount);
    if (sdlExtensions == nullptr) {
        throw std::runtime_error(std::string("SDL_Vulkan_GetInstanceExtensions error: ") + SDL_GetError());
    }
    std::vector<const char*> extensions(sdlExtensions, sdlExtensions + sdlExtensionCount);

    // GPU capture labels are useful in Release too. Enable the
    // optional extension independently of validation layers.
    uint32_t availableExtensionCount = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &availableExtensionCount, nullptr);
    std::vector<VkExtensionProperties> availableExtensions(availableExtensionCount);
    vkEnumerateInstanceExtensionProperties(nullptr, &availableExtensionCount, availableExtensions.data());
    const bool debugUtilsAvailable =
        std::ranges::any_of(availableExtensions, [](const VkExtensionProperties& extension) {
            return std::strcmp(extension.extensionName, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0;
        });
    if (useValidation || debugUtilsAvailable) {
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    return extensions;
}

static bool checkValidationLayerSupport() {
    uint32_t layerCount;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
    std::vector<VkLayerProperties> availableLayers(layerCount);
    vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data());

    for (const char* layerName : validationLayers) {
        bool layerFound = false;
        for (const auto& layerProperties : availableLayers) {
            if (strcmp(layerName, layerProperties.layerName) == 0) {
                layerFound = true;
                break;
            }
        }
        if (!layerFound)
            return false;
    }
    return true;
}

static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
                                                    VkDebugUtilsMessageTypeFlagsEXT messageType,
                                                    const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
                                                    void* pUserData) {
    if (messageSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        std::fprintf(stderr, "TEMP-DEBUG VK: %s\n", pCallbackData && pCallbackData->pMessage ? pCallbackData->pMessage : ""); // TEMP-DEBUG
        for (std::uint32_t l = 0; pCallbackData && l < pCallbackData->cmdBufLabelCount; ++l) std::fprintf(stderr, "  LABEL[%u] %s\n", l, pCallbackData->pCmdBufLabels[l].pLabelName); // CLAUDE-DIAG
        const auto severity = messageSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT
                                  ? DiagnosticSeverity::Error
                                  : DiagnosticSeverity::Warning;
        Diagnostics::instance().report(severity,
                                       std::string{"[Vulkan] "} +
                                           (pCallbackData != nullptr && pCallbackData->pMessage != nullptr
                                                ? pCallbackData->pMessage
                                                : "Validation layer returned an empty message."),
                                       {.subsystem = "Vulkan"});
    }
    return VK_FALSE;
}

static void populateDebugMessengerCreateInfo(VkDebugUtilsMessengerCreateInfoEXT& createInfo) {
    createInfo = {};
    createInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    createInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
                                 VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                 VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    createInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                             VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                             VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    createInfo.pfnUserCallback = debugCallback;
}

void createInstance() {
    const bool validationSupported = checkValidationLayerSupport();
    const bool useValidation = enableValidationLayers && validationSupported;

    if (!validationSupported) {
        std::cerr << "Validation layers are incorrect\n";
    }

    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "Vulkan SDL Cube";
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.pEngineName = "No Engine";
    appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;

    const auto extensions = getRequiredExtensions(useValidation);
    createInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    createInfo.ppEnabledExtensionNames = extensions.data();

    VkDebugUtilsMessengerCreateInfoEXT debugCreateInfo{};
    if (useValidation) {
        createInfo.enabledLayerCount = static_cast<uint32_t>(validationLayers.size());
        createInfo.ppEnabledLayerNames = validationLayers.data();
        populateDebugMessengerCreateInfo(debugCreateInfo);
        createInfo.pNext = &debugCreateInfo;
    } else {
        createInfo.enabledLayerCount = 0;
        createInfo.pNext = nullptr;
    }

    if (vkCreateInstance(&createInfo, nullptr, &instance) != VK_SUCCESS) {
        throw std::runtime_error("Could not create VkInstance");
    }
}

// These parameters mirror the Vulkan extension function signature.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
static VkResult CreateDebugUtilsMessengerEXT(VkInstance instance, const VkDebugUtilsMessengerCreateInfoEXT* pCreateInfo,
                                             const VkAllocationCallbacks* pAllocator,
                                             VkDebugUtilsMessengerEXT* pDebugMessenger) {
    auto func = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
    if (func != nullptr) {
        return func(instance, pCreateInfo, pAllocator, pDebugMessenger);
    }
    return VK_ERROR_EXTENSION_NOT_PRESENT;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// These parameters mirror the Vulkan extension function signature.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
static void DestroyDebugUtilsMessengerEXT(VkInstance instance, VkDebugUtilsMessengerEXT debugMessenger,
                                          const VkAllocationCallbacks* pAllocator) {
    if (const auto func = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
        func != nullptr) {
        func(instance, debugMessenger, pAllocator);
    }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

void setupDebugMessenger() {
    if (!enableValidationLayers || !checkValidationLayerSupport()) {
        return;
    }
    VkDebugUtilsMessengerCreateInfoEXT createInfo;
    populateDebugMessengerCreateInfo(createInfo);
    if (CreateDebugUtilsMessengerEXT(instance, &createInfo, nullptr, &debugMessenger) != VK_SUCCESS) {
        std::cerr << "Could not create debug messenger.\n";
    }
}

void createSurface() {
    if (!SDL_Vulkan_CreateSurface(window, instance, nullptr, &surface)) {
        throw std::runtime_error(std::string("Could not create VkSurfaceKHR: ") + SDL_GetError());
    }
}

void createSwapChain() {
    swapchain.create(window, surface, vulkanDevice);
}

[[nodiscard]] bool hasDrawableExtent() const {
    int width = 0;
    int height = 0;
    if (!SDL_GetWindowSizeInPixels(window, &width, &height) || width <= 0 || height <= 0) {
        return false;
    }

    // During minimization SDL and the Vulkan surface can be briefly
    // out of sync.  The surface's currentExtent is authoritative;
    // it may be zero even while SDL still reports the old size.
    VkSurfaceCapabilitiesKHR capabilities{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(vulkanDevice.physical(), surface, &capabilities) != VK_SUCCESS) {
        return false;
    }
    return capabilities.currentExtent.width == UINT32_MAX ||
           (capabilities.currentExtent.width > 0 && capabilities.currentExtent.height > 0);
}

void waitForDrawableExtent() const {
    while (!hasDrawableExtent()) {
        SDL_Event event;
        SDL_WaitEvent(&event);
    }
}

void createDepthResources() {
    const std::array depthFamilies{vulkanDevice.graphicsQueueFamily(), vulkanDevice.computeQueueFamily()};
    const std::span<const std::uint32_t> sharingFamilies =
        vulkanDevice.hasAsyncComputeQueue() && depthFamilies[0] != depthFamilies[1]
            ? std::span<const std::uint32_t>(depthFamilies)
            : std::span<const std::uint32_t>{};
    view->depthBuffer.create(viewExtent(), msaa.sampleCount(), VK_FORMAT_UNDEFINED, sharingFamilies);
    if (view == &mainView)
        sceneViewportDepthBuffer.initialize(vulkanDevice.physical(), device, vulkanDevice.allocator());
    view->hiZDepthBuffer.initialize(vulkanDevice.physical(), device, vulkanDevice.allocator());
    if (msaa.enabled()) {
        view->hiZDepthBuffer.create(viewExtent(), VK_SAMPLE_COUNT_1_BIT, view->depthBuffer.format(), sharingFamilies);
    }
}

void destroyDepthResources() {
    sceneViewportDepthBuffer.destroy();
    view->hiZDepthBuffer.destroy();
    view->depthBuffer.destroy();
}

void createGtaoPass() {
    const std::array gtaoFamilies{vulkanDevice.graphicsQueueFamily(), vulkanDevice.computeQueueFamily()};
    const std::span<const std::uint32_t> sharingFamilies =
        vulkanDevice.hasAsyncComputeQueue() && gtaoFamilies[0] != gtaoFamilies[1]
            ? std::span<const std::uint32_t>(gtaoFamilies)
            : std::span<const std::uint32_t>{};
    view->gtaoPass.create(vulkanDevice.physical(), device, commandPool, vulkanDevice.graphicsQueue(), viewExtent(),
                    vulkanDevice.allocator(), assetManager, gtaoQualitySettings(gtaoQuality), sharingFamilies);
}

// SSGI exists at the swapchain size whatever its quality, so Forward's
// descriptor always names a live, black-initialized image even while the
// trace is switched off or unsupported (MSAA has no view normals).
void createSsgiPass() {
    const std::array ssgiFamilies{vulkanDevice.graphicsQueueFamily(), vulkanDevice.computeQueueFamily()};
    const std::span<const std::uint32_t> sharingFamilies =
        vulkanDevice.hasAsyncComputeQueue() && ssgiFamilies[0] != ssgiFamilies[1]
            ? std::span<const std::uint32_t>(ssgiFamilies)
            : std::span<const std::uint32_t>{};
    view->ssgiPass.create(vulkanDevice.physical(), device, viewExtent(), vulkanDevice.allocator(), assetManager,
                    sharingFamilies);
}

// Like SSGI, SSR exists at the swapchain size whether or not it traces, so
// Forward's descriptors always name live images. MSAA resolves its depth
// into hiZDepthBuffer, the single-sample copy the pyramid can sample.
void createSsrPass() {
    const std::array families{vulkanDevice.graphicsQueueFamily(), vulkanDevice.computeQueueFamily()};
    const DepthBuffer& depth = msaa.enabled() ? view->hiZDepthBuffer : view->depthBuffer;
    view->ssrPass.create({.physicalDevice = vulkanDevice.physical(),
                    .device = device,
                    .allocator = vulkanDevice.allocator(),
                    .assets = &assetManager,
                    .extent = viewExtent(),
                    .depthView = depth.imageView(),
                    .depthSampler = depth.sampler(),
                    .colorView = view->hdrBuffer.imageView(),
                    .colorSampler = view->hdrBuffer.sampler(),
                    .sharingFamilies = vulkanDevice.hasAsyncComputeQueue() && families[0] != families[1]
                                           ? std::span<const std::uint32_t>(families)
                                           : std::span<const std::uint32_t>{}});
    // The hybrid reflections' queue sits beside SSR in the scene set; it
    // traces only where ray queries exist and fragment shaders can append.
    view->rtReflectionPass.create(device, viewExtent(), vulkanDevice.allocator(),
                                  vulkanDevice.supportsRayQuery() && vulkanDevice.supportsFragmentQueues());
}

// Rain wetness and SSR parameters of the frame UBO (Forward PBR).
void applySurfaceUniforms(UniformBufferObject& data) const {
    const SurfaceSettings& surface = surfaceSettings;
    data.wetnessParams = glm::vec4{std::clamp(surface.wetness, 0.0F, 1.0F),
                                   std::clamp(surface.puddleCoverage, 0.0F, 1.0F),
                                   1.0F / std::max(surface.puddleScale, 0.05F), std::max(surface.rainRipples, 0.0F)};
    data.ssrParams = glm::vec4{std::max(surface.ssrIntensity, 0.0F), std::clamp(surface.ssrMaxRoughness, 0.01F, 1.0F),
                               static_cast<float>(std::clamp<std::uint32_t>(surface.ssrMaxSteps, 8U, 256U)),
                               std::max(surface.ssrThickness, 0.01F)};
    data.rainParams = glm::vec4{std::clamp(surface.rainIntensity, 0.0F, 1.0F),
                                std::clamp(surface.rippleFrequency, 0.0F, 8.0F),
                                std::clamp(surface.rippleSize, 0.05F, 2.0F), 0.0F};
    data.rainOcclusion = rainOcclusionParams;
    data.decalGrid = decalRenderer.gridParams(currentFrame);
}

// Thermal vision for the Game View and the sight (Common/Thermal.slang).
void applyThermalUniforms(UniformBufferObject& data) const {
    // Goggles keep the main view an ordinary picture; only the lens view is thermal.
    const bool goggles = thermalVisionSettings.frame == ThermalFrame::Goggles;
    if (!thermalActiveThisFrame || (goggles && view == &mainView)) {
        data.thermalParams = glm::vec4{0.0F};
        data.thermalParams2 = glm::vec4{0.0F};
        return;
    }
    const ThermalVisionSettings& thermal = thermalVisionSettings;
    data.thermalParams =
        glm::vec4{1.0F, thermal.ambientTemperature, thermal.skyTemperature, std::max(thermal.solarHeating, 0.0F)};
    data.thermalParams2 = glm::vec4{std::max(thermal.emissiveHeating, 0.0F), thermal.waterTemperature,
                                    thermal.vegetationOffset, 0.0F};
}

// Decal records, grid and images of every frame slot (DecalRenderer).
void bindDecals(const ShadowPass& descriptors) {
    if (descriptors.descriptorSetLayout() == VK_NULL_HANDLE)
        return;
    if (!decalRenderer.created())
        decalRenderer.create(vulkanDevice.physical(), device, vulkanDevice.allocator(), commandPool,
                             vulkanDevice.graphicsQueue(), MAX_FRAMES_IN_FLIGHT);
    decalRenderer.bind(descriptors);
}

// After DecalRenderer changed its image table (the device is idle).
void rebindDecals() {
    bindDecals(mainView.shadowPass);
    if (scopeView)
        bindDecals(scopeView->shadowPass);
    if (scopeInputView)
        bindDecals(scopeInputView->shadowPass);
    bindDecals(sceneDescriptorPass);
}

void createRtContactShadowPass() {
    if (!vulkanDevice.supportsRayQuery() || msaa.enabled())
        return;
    const float scale = std::clamp(rtContactShadowSettings.resolutionScale, 0.25F, 1.0F);
    const VkExtent2D fullExtent = viewExtent();
    const VkExtent2D targetExtent{std::max(1u, static_cast<std::uint32_t>(float(fullExtent.width) * scale)),
                                  std::max(1u, static_cast<std::uint32_t>(float(fullExtent.height) * scale))};
    if (view->rtContactShadowPass.resultView(0) != VK_NULL_HANDLE &&
        view->rtContactShadowPass.extent().width == targetExtent.width &&
        view->rtContactShadowPass.extent().height == targetExtent.height)
        return;
    // A resolution change replaces descriptors/images shared by both
    // in-flight slots. This happens only after a UI setting change or
    // resize, so retire all old users before destroying them.
    if (view->rtContactShadowPass.resultView(0) != VK_NULL_HANDLE && vkDeviceWaitIdle(device) != VK_SUCCESS)
        throw std::runtime_error("Could not idle device to resize RT contact shadows");
    std::array<VkBuffer, MAX_FRAMES_IN_FLIGHT> buffers{};
    for (std::uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame)
        buffers[frame] = view->uniformBuffers[frame].handle();
    view->rtContactShadowPass.create(vulkanDevice.physical(), device, targetExtent, vulkanDevice.allocator(), assetManager,
                               buffers);
}

void bindLocalShadowMask(const ShadowPass& descriptors) {
    if (descriptors.descriptorSetLayout() == VK_NULL_HANDLE)
        return;
    // The rain occlusion map is a binding of the same scene sets.
    if (!rainOcclusion.created())
        rainOcclusion.create(vulkanDevice.physical(), device, vulkanDevice.allocator(), assetManager);
    for (std::uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame)
        descriptors.setRainOcclusion(frame, rainOcclusion.descriptor());
    for (std::uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame)
    {
        descriptors.setLocalShadowMask(frame, {view->localLightShadowPass.resultSampler(frame),
                                               view->localLightShadowPass.resultView(frame),
                                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        descriptors.setTileLights(frame, view->tileLightCulling.lists(frame));
    }
}

// Stochastic local lighting (MegaLights-style) is opt-in with
// GAMENGINE_MEGALIGHTS=1; without it its targets are never allocated.
static bool megaLightsRequested() noexcept {
    static const bool requested = [] {
        const char* value = std::getenv("GAMENGINE_MEGALIGHTS");
        return value != nullptr && std::string_view{value} == "1";
    }();
    return requested;
}

void createLocalLightShadowPass() {
    const VkExtent2D extent = viewExtent();
    if (view->localLightShadowPass.resultView(0) != VK_NULL_HANDLE && view->localLightShadowPass.extent().width == extent.width &&
        view->localLightShadowPass.extent().height == extent.height)
        return;
    // Both frame slots' masks are replaced; retire their users first.
    if (view->localLightShadowPass.resultView(0) != VK_NULL_HANDLE && vkDeviceWaitIdle(device) != VK_SUCCESS)
        throw std::runtime_error("Could not idle device to resize local light shadows");
    std::array<VkBuffer, MAX_FRAMES_IN_FLIGHT> buffers{};
    for (std::uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame)
        buffers[frame] = view->uniformBuffers[frame].handle();
    view->localLightShadowPass.create(vulkanDevice.physical(), device, extent, vulkanDevice.allocator(), assetManager,
                                buffers, vulkanDevice.supportsRayQuery() && !msaa.enabled(),
                                vulkanDevice.supportsClusterRayTracing() && !msaa.enabled());
    // Same extent and lifetime: built from the same single-sample depth.
    view->tileLightCulling.create(device, extent, vulkanDevice.allocator(), assetManager, buffers, !msaa.enabled());
    // The single-sample lighting pass hands its local lights to this pass.
    if (msaa.enabled())
        view->deferredLocalLighting.destroy();
    else
        view->deferredLocalLighting.create(vulkanDevice.physical(), device, extent, vulkanDevice.allocator(), assetManager,
                                     buffers, megaLightsRequested());
    view->localShadowMaskInitialized.fill(false);
    bindLocalShadowMask(view->shadowPass);
    if (view == &mainView)
        bindLocalShadowMask(sceneDescriptorPass);
}

void createDirectionalVisibilityPass() {
    if (msaa.enabled())
        return;
    const VkExtent2D targetExtent = viewExtent();
    if (view->directionalVisibilityPass.resultView(0) != VK_NULL_HANDLE &&
        view->directionalVisibilityPass.extent().width == targetExtent.width &&
        view->directionalVisibilityPass.extent().height == targetExtent.height)
        return;
    if (view->directionalVisibilityPass.resultView(0) != VK_NULL_HANDLE && vkDeviceWaitIdle(device) != VK_SUCCESS)
        throw std::runtime_error("Could not idle device to resize directional visibility");
    std::array<VkBuffer, MAX_FRAMES_IN_FLIGHT> frames{};
    std::array<VkBuffer, MAX_FRAMES_IN_FLIGHT> pages{};
    for (std::uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
        frames[frame] = view->uniformBuffers[frame].handle();
        // A secondary view samples the main view's virtual pages.
        pages[frame] = mainView.shadowPass.pageTableBuffer(frame);
    }
    view->directionalVisibilityPass.create(vulkanDevice.physical(), device, targetExtent, vulkanDevice.allocator(),
                                     assetManager, physicalShadowPagePool, frames, pages);
}

void bindGtaoTexture(ShadowPass& descriptors) {
    const VkDescriptorImageInfo gtao{view->gtaoPass.resultSampler(), view->gtaoPass.resultView(),
                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    for (std::uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame)
        descriptors.setGtaoTexture(frame, gtao);
}

// The DDGI pass exists on every device: without cluster ray tracing it only
// owns zeroed volume uniforms, which tell Forward that no probes are valid.
void createDdgiPass() {
    if (ddgiPass.volumeBuffer(0) != VK_NULL_HANDLE)
        return;
    const std::array families{vulkanDevice.graphicsQueueFamily(), vulkanDevice.computeQueueFamily()};
    const std::span<const std::uint32_t> sharingFamilies =
        vulkanDevice.hasAsyncComputeQueue() && families[0] != families[1] ? std::span<const std::uint32_t>(families)
                                                                          : std::span<const std::uint32_t>{};
    clusterGeometryDirty = true;
    if (vulkanDevice.supportsClusterRayTracing()) {
        try {
            ddgiPass.create(vulkanDevice.physical(), device, vulkanDevice.allocator(), assetManager, true,
                            view->shadowPass.descriptorSetLayout(), sharingFamilies);
            clusterScene.create(vulkanDevice.physical(), device, vulkanDevice.allocator(), assetManager,
                                view->shadowPass.descriptorSetLayout());
            return;
        } catch (const std::exception& error) {
            Diagnostics::instance().report(DiagnosticSeverity::Warning,
                                           std::string{"DDGI is unavailable: "} + error.what(),
                                           {.subsystem = "Renderer"});
            clusterScene.destroy();
        }
    }
    ddgiPass.create(vulkanDevice.physical(), device, vulkanDevice.allocator(), assetManager, false, VK_NULL_HANDLE,
                    sharingFamilies);
}

void bindDdgiResources(ShadowPass& descriptors) {
    const bool live = ddgiPass.available();
    const VkDescriptorImageInfo fallback{fallbackMaterialTexture.sampler(), fallbackMaterialTexture.imageView(),
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo irradiance =
        live ? VkDescriptorImageInfo{ddgiPass.irradianceAtlas().sampler(), ddgiPass.irradianceAtlas().imageView(),
                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
             : fallback;
    const VkDescriptorImageInfo distance =
        live ? VkDescriptorImageInfo{ddgiPass.distanceAtlas().sampler(), ddgiPass.distanceAtlas().imageView(),
                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
             : fallback;
    for (std::uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame)
        descriptors.setDdgiResources(frame, irradiance, distance, ddgiPass.volumeBuffer(frame),
                                     sizeof(DdgiPass::VolumeData));
}

void bindSsgiTexture(ShadowPass& descriptors) {
    const VkDescriptorImageInfo ssgi{view->ssgiPass.resultSampler(), view->ssgiPass.resultView(),
                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    for (std::uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame)
        descriptors.setSsgiTexture(frame, ssgi);
}

void bindSsrTextures(ShadowPass& descriptors) {
    const VkDescriptorImageInfo depth{view->ssrPass.pyramid().sampler(), view->ssrPass.pyramid().fullView(),
                                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo radiance{view->ssrPass.radianceSampler(), view->ssrPass.radianceView(),
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    for (std::uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
        descriptors.setSsrTextures(frame, depth, radiance);
        descriptors.setRtReflectionQueue(frame, view->rtReflectionPass.requests(), view->rtReflectionPass.queue(),
                                         view->rtReflectionPass.claims());
    }
}

void bindLocalLights(const ShadowPass& descriptors) {
    for (std::uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame)
        descriptors.setLocalLights(frame, localLightBuffers[frame].handle());
}

void bindContactShadowFallback(ShadowPass& descriptors) {
    const VkDescriptorImageInfo white{fallbackMaterialTexture.sampler(), fallbackMaterialTexture.imageView(),
                                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    for (std::uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame)
        descriptors.setContactShadowTexture(frame, white);
}

void createShadowPass() {
    std::vector<VkBuffer> buffers;
    std::vector<VkBuffer> gpuMaterialBuffers;
    std::vector<VkBuffer> gpuInstanceBuffers;
    std::vector<VkBuffer> gpuPreviousTransformBuffers;
    std::vector<VkBuffer> gpuInstanceIndexBuffers;
    std::vector<VkBuffer> gpuGrassInstanceBuffers;
    std::vector<VkBuffer> gpuGrassClusterBuffers;
    std::vector<VkBuffer> gpuGrassDeformationBuffers;
    std::vector<VkBuffer> clusterRangeBuffers;
    std::vector<VkBuffer> clusterIndexBuffers;
    std::vector<VkBuffer> reflectionBuffers;
    buffers.reserve(view->uniformBuffers.size());
    gpuMaterialBuffers.reserve(materialBuffers.size());
    gpuInstanceBuffers.reserve(instanceBuffers.size());
    gpuPreviousTransformBuffers.reserve(previousTransformBuffers.size());
    gpuInstanceIndexBuffers.reserve(compactGrassInstanceBuffers.size());
    gpuGrassInstanceBuffers.reserve(generatedGrassInstanceBuffers.size());
    gpuGrassClusterBuffers.reserve(grassClusterBuffers.size());
    gpuGrassDeformationBuffers.reserve(grassDeformationBuffers.size());
    clusterRangeBuffers.reserve(view->clusteredLightRangeBuffers.size());
    clusterIndexBuffers.reserve(view->clusteredLightIndexBuffers.size());
    reflectionBuffers.reserve(reflectionProbeBuffers.size());
    for (const Buffer& buffer : view->uniformBuffers) {
        buffers.push_back(buffer.handle());
    }
    for (const Buffer& buffer : materialBuffers) {
        gpuMaterialBuffers.push_back(buffer.handle());
    }
    for (const Buffer& buffer : instanceBuffers)
        gpuInstanceBuffers.push_back(buffer.handle());
    for (std::size_t i = 0; i < previousTransformBuffers.size(); ++i)
        gpuPreviousTransformBuffers.push_back(previousTransformBuffers[i].handle() != VK_NULL_HANDLE
                                                  ? previousTransformBuffers[i].handle()
                                                  : instanceBuffers[i].handle());
    for (const Buffer& buffer : compactGrassInstanceBuffers)
        gpuInstanceIndexBuffers.push_back(buffer.handle());
    for (std::size_t i = 0; i < generatedGrassInstanceBuffers.size(); ++i)
        gpuGrassInstanceBuffers.push_back(generatedGrassInstanceBuffers[i].handle() != VK_NULL_HANDLE
                                              ? generatedGrassInstanceBuffers[i].handle()
                                              : instanceBuffers[i].handle());
    for (std::size_t i = 0; i < grassClusterBuffers.size(); ++i)
        gpuGrassClusterBuffers.push_back(grassClusterBuffers[i].handle() != VK_NULL_HANDLE
                                             ? grassClusterBuffers[i].handle()
                                             : instanceBuffers[i].handle());
    for (std::size_t i = 0; i < grassDeformationBuffers.size(); ++i)
        gpuGrassDeformationBuffers.push_back(grassDeformationBuffers[i].handle() != VK_NULL_HANDLE
                                                 ? grassDeformationBuffers[i].handle()
                                                 : instanceBuffers[i].handle());
    for (const Buffer& buffer : view->clusteredLightRangeBuffers)
        clusterRangeBuffers.push_back(buffer.handle());
    for (const Buffer& buffer : view->clusteredLightIndexBuffers)
        clusterIndexBuffers.push_back(buffer.handle());
    for (const Buffer& buffer : reflectionProbeBuffers)
        reflectionBuffers.push_back(buffer.handle());
    if (view->shadowPass.descriptorSetLayout() == VK_NULL_HANDLE) {
        view->shadowPass.setRayTracingStages(vulkanDevice.supportsClusterRayTracing());
        view->shadowPass.setMeshShaderStages(vulkanDevice.supportsMeshShaders());
        ensureMeshletDrawLayout();
        view->shadowPass.setMeshletDrawLayout(meshletDrawDescriptorSetLayout);
        view->shadowPass.create(vulkanDevice.physical(), device, physicalShadowPagePool, buffers, gpuMaterialBuffers,
                          gpuInstanceBuffers, gpuPreviousTransformBuffers, gpuInstanceIndexBuffers,
                          gpuGrassInstanceBuffers, gpuGrassClusterBuffers, gpuGrassDeformationBuffers,
                          clusterRangeBuffers, clusterIndexBuffers, reflectionBuffers, materialTextureDescriptors,
                          imageBasedLighting.descriptors(), sizeof(UniformBufferObject), vulkanDevice.allocator(),
                          assetManager);
    } else {
        view->shadowPass.updateDescriptors(buffers, gpuMaterialBuffers, gpuInstanceBuffers, gpuPreviousTransformBuffers,
                                     gpuInstanceIndexBuffers, gpuGrassInstanceBuffers, gpuGrassClusterBuffers,
                                     gpuGrassDeformationBuffers, clusterRangeBuffers, clusterIndexBuffers,
                                     reflectionBuffers, materialTextureDescriptors, imageBasedLighting.descriptors(),
                                     sizeof(UniformBufferObject));
    }
    // A secondary view (the optical sight) looks from the main view's camera
    // position: it samples the main view's VSM pages, never allocating or
    // rasterizing its own (the physical atlas keeps a single writer).
    if (view != &mainView)
        view->shadowPass.sharePageTables(mainView.shadowPass);
    bindGtaoTexture(view->shadowPass);
    bindSsgiTexture(view->shadowPass);
    bindSsrTextures(view->shadowPass);
    bindLocalLights(view->shadowPass);
    createDdgiPass();
    bindDdgiResources(view->shadowPass);
    bindContactShadowFallback(view->shadowPass);
    createDirectionalVisibilityPass();
    createRtContactShadowPass();
    createLocalLightShadowPass();
    bindLocalShadowMask(view->shadowPass);
    bindDecals(view->shadowPass);
}

void createSceneDescriptorPass() {
    std::vector<VkBuffer> buffers;
    std::vector<VkBuffer> gpuMaterialBuffers;
    std::vector<VkBuffer> gpuInstanceBuffers;
    std::vector<VkBuffer> gpuPreviousTransformBuffers;
    std::vector<VkBuffer> gpuInstanceIndexBuffers;
    std::vector<VkBuffer> gpuGrassInstanceBuffers;
    std::vector<VkBuffer> gpuGrassClusterBuffers;
    std::vector<VkBuffer> gpuGrassDeformationBuffers;
    std::vector<VkBuffer> clusterRangeBuffers;
    std::vector<VkBuffer> clusterIndexBuffers;
    std::vector<VkBuffer> reflectionBuffers;
    buffers.reserve(sceneUniformBuffers.size());
    gpuMaterialBuffers.reserve(materialBuffers.size());
    gpuInstanceBuffers.reserve(instanceBuffers.size());
    gpuPreviousTransformBuffers.reserve(previousTransformBuffers.size());
    gpuInstanceIndexBuffers.reserve(compactGrassInstanceBuffers.size());
    gpuGrassInstanceBuffers.reserve(generatedGrassInstanceBuffers.size());
    gpuGrassClusterBuffers.reserve(grassClusterBuffers.size());
    gpuGrassDeformationBuffers.reserve(grassDeformationBuffers.size());
    clusterRangeBuffers.reserve(sceneClusteredLightRangeBuffers.size());
    clusterIndexBuffers.reserve(sceneClusteredLightIndexBuffers.size());
    reflectionBuffers.reserve(reflectionProbeBuffers.size());
    for (const Buffer& buffer : sceneUniformBuffers)
        buffers.push_back(buffer.handle());
    for (const Buffer& buffer : materialBuffers)
        gpuMaterialBuffers.push_back(buffer.handle());
    for (const Buffer& buffer : instanceBuffers)
        gpuInstanceBuffers.push_back(buffer.handle());
    for (std::size_t i = 0; i < previousTransformBuffers.size(); ++i)
        gpuPreviousTransformBuffers.push_back(previousTransformBuffers[i].handle() != VK_NULL_HANDLE
                                                  ? previousTransformBuffers[i].handle()
                                                  : instanceBuffers[i].handle());
    for (const Buffer& buffer : compactGrassInstanceBuffers)
        gpuInstanceIndexBuffers.push_back(buffer.handle());
    for (std::size_t i = 0; i < generatedGrassInstanceBuffers.size(); ++i)
        gpuGrassInstanceBuffers.push_back(generatedGrassInstanceBuffers[i].handle() != VK_NULL_HANDLE
                                              ? generatedGrassInstanceBuffers[i].handle()
                                              : instanceBuffers[i].handle());
    for (std::size_t i = 0; i < grassClusterBuffers.size(); ++i)
        gpuGrassClusterBuffers.push_back(grassClusterBuffers[i].handle() != VK_NULL_HANDLE
                                             ? grassClusterBuffers[i].handle()
                                             : instanceBuffers[i].handle());
    for (std::size_t i = 0; i < grassDeformationBuffers.size(); ++i)
        gpuGrassDeformationBuffers.push_back(grassDeformationBuffers[i].handle() != VK_NULL_HANDLE
                                                 ? grassDeformationBuffers[i].handle()
                                                 : instanceBuffers[i].handle());
    for (const Buffer& buffer : sceneClusteredLightRangeBuffers)
        clusterRangeBuffers.push_back(buffer.handle());
    for (const Buffer& buffer : sceneClusteredLightIndexBuffers)
        clusterIndexBuffers.push_back(buffer.handle());
    for (const Buffer& buffer : reflectionProbeBuffers)
        reflectionBuffers.push_back(buffer.handle());
    if (sceneDescriptorPass.descriptorSetLayout() == VK_NULL_HANDLE) {
        sceneDescriptorPass.setMeshShaderStages(vulkanDevice.supportsMeshShaders());
        ensureMeshletDrawLayout();
        sceneDescriptorPass.setMeshletDrawLayout(meshletDrawDescriptorSetLayout);
        sceneDescriptorPass.create(vulkanDevice.physical(), device, physicalShadowPagePool, buffers, gpuMaterialBuffers,
                                   gpuInstanceBuffers, gpuPreviousTransformBuffers, gpuInstanceIndexBuffers,
                                   gpuGrassInstanceBuffers, gpuGrassClusterBuffers, gpuGrassDeformationBuffers,
                                   clusterRangeBuffers, clusterIndexBuffers, reflectionBuffers,
                                   materialTextureDescriptors, imageBasedLighting.descriptors(),
                                   sizeof(UniformBufferObject), vulkanDevice.allocator(), assetManager);
    } else {
        sceneDescriptorPass.updateDescriptors(
            buffers, gpuMaterialBuffers, gpuInstanceBuffers, gpuPreviousTransformBuffers, gpuInstanceIndexBuffers,
            gpuGrassInstanceBuffers, gpuGrassClusterBuffers, gpuGrassDeformationBuffers, clusterRangeBuffers,
            clusterIndexBuffers, reflectionBuffers, materialTextureDescriptors, imageBasedLighting.descriptors(),
            sizeof(UniformBufferObject));
    }
    bindGtaoTexture(sceneDescriptorPass);
    bindSsgiTexture(sceneDescriptorPass);
    bindSsrTextures(sceneDescriptorPass);
    bindLocalLights(sceneDescriptorPass);
    bindDdgiResources(sceneDescriptorPass);
    bindContactShadowFallback(sceneDescriptorPass);
    bindLocalShadowMask(sceneDescriptorPass);
    bindDecals(sceneDescriptorPass);
}

void createForwardPass() {
    ensureMeshletDrawLayout();
    // The visibility-buffer prepass replaces its masked HDR target with the
    // triangle ids (single-sample mesh-shader path only).
    const bool visibilityIds = visibilityBufferRequested() && !msaa.enabled() &&
                               meshletDrawDescriptorSetLayout != VK_NULL_HANDLE;
    view->forwardPass.create(device, visibilityIds ? VisibilityBufferPass::IdFormat : HdrBuffer::Format,
                       view->depthBuffer.format(), msaa.sampleCount(),
                       msaa.enabled() ? view->hiZDepthBuffer.format() : VK_FORMAT_UNDEFINED,
                       msaa.enabled() ? vulkanDevice.depthResolveMode() : VK_RESOLVE_MODE_NONE,
                       view->shadowPass.descriptorSetLayout(), assetManager, VK_IMAGE_LAYOUT_UNDEFINED, false,
                       !msaa.enabled() ? VK_FORMAT_R16G16_SFLOAT : VK_FORMAT_UNDEFINED,
                       !msaa.enabled() ? VK_FORMAT_R16G16_SNORM : VK_FORMAT_UNDEFINED, false, true, true,
                       VK_FORMAT_UNDEFINED, meshletDrawDescriptorSetLayout);
    // A recreated pass starts out assuming displacement; re-check the table.
    displacedMaterialsDirty = true;
    // TAA velocity is written exactly once, by the depth prepass. The
    // lighting pass used to clear a full-resolution RG16F target and
    // recompute the same motion vectors for every opaque fragment, which
    // doubled velocity bandwidth in the heaviest pass of the frame.
    view->lightingForwardPass.create(device, HdrBuffer::Format, view->depthBuffer.format(), msaa.sampleCount(),
                               msaa.enabled() ? view->hiZDepthBuffer.format() : VK_FORMAT_UNDEFINED,
                               msaa.enabled() ? vulkanDevice.depthResolveMode() : VK_RESOLVE_MODE_NONE,
                               view->shadowPass.descriptorSetLayout(), assetManager, VK_IMAGE_LAYOUT_UNDEFINED, false,
                               VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, true, false, true,
                               msaa.enabled() ? VK_FORMAT_UNDEFINED : DeferredLocalLightingPass::SurfaceFormat,
                               meshletDrawDescriptorSetLayout);
    view->waterPass.create(
        device, HdrBuffer::Format, view->depthBuffer.format(), msaa.sampleCount(),
        msaa.enabled() ? view->hiZDepthBuffer.format() : VK_FORMAT_UNDEFINED,
        msaa.enabled() ? vulkanDevice.depthResolveMode() : VK_RESOLVE_MODE_NONE, view->shadowPass.descriptorSetLayout(),
        assetManager, antialiasingLevel == AntialiasingLevel::TAA,
        {view->opaqueSceneColor.sampler(), view->opaqueSceneColor.imageView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {(msaa.enabled() ? view->hiZDepthBuffer : view->depthBuffer).sampler(),
         (msaa.enabled() ? view->hiZDepthBuffer : view->depthBuffer).imageView(), VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL});
    // Glass composites single-sampled: under MSAA it draws into the resolved
    // HDR target and reads the resolved depth.
    const DepthBuffer& glassDepth = msaa.enabled() ? view->hiZDepthBuffer : view->depthBuffer;
    view->glassPass.destroy();
    view->glassPassInfo = GlassPass::CreateInfo{.physicalDevice = vulkanDevice.physical(),
                      .device = device,
                      .allocator = vulkanDevice.allocator(),
                      .assets = &assetManager,
                      .sceneLayout = view->shadowPass.descriptorSetLayout(),
                      .extent = viewExtent(),
                      .depthFormat = glassDepth.format(),
                      .sceneDepthView = glassDepth.imageView(),
                      .sceneDepthSampler = glassDepth.sampler()};
}

void createSceneViewportForwardPass() {
    // Scene View renders into its own single-sample color/depth targets even
    // when the game view uses MSAA. Its prepass writes depth and the view
    // normals directional visibility reads; lighting then tests against that
    // depth with the resolved-shadow programs.
    sceneViewportDepthPrepass.create(device, HdrBuffer::Format, sceneViewportDepthBuffer.format(),
                                     VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_UNDEFINED, VK_RESOLVE_MODE_NONE,
                                     sceneDescriptorPass.descriptorSetLayout(), assetManager,
                                     VK_IMAGE_LAYOUT_UNDEFINED, false, VK_FORMAT_R16G16_SFLOAT,
                                     VK_FORMAT_R16G16_SNORM, false, true, false);
    sceneViewportForwardPass.create(
        device, HdrBuffer::Format, sceneViewportDepthBuffer.format(), VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_UNDEFINED,
        VK_RESOLVE_MODE_NONE, sceneDescriptorPass.descriptorSetLayout(), assetManager,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, true, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, true);
    displacedMaterialsDirty = true;
    createSceneDirectionalVisibilityPass();
}

// Extent-dependent: rebuilt with the Scene View target, and with the scene
// descriptor pass whose page tables it reads.
void createSceneDirectionalVisibilityPass() {
    std::array<VkBuffer, MAX_FRAMES_IN_FLIGHT> frames{};
    std::array<VkBuffer, MAX_FRAMES_IN_FLIGHT> pages{};
    for (std::uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
        frames[frame] = sceneUniformBuffers[frame].handle();
        pages[frame] = sceneDescriptorPass.pageTableBuffer(frame);
    }
    sceneDirectionalVisibilityPass.create(vulkanDevice.physical(), device, sceneViewportTarget.extent(),
                                          vulkanDevice.allocator(), assetManager, physicalShadowPagePool, frames,
                                          pages);
}

void destroySceneViewportForwardPass() noexcept {
    sceneDirectionalVisibilityPass.destroy();
    sceneViewportDepthPrepass.destroy();
    sceneViewportForwardPass.destroy();
}

/** Dust: heavy drag, a faint lift and plenty of turbulence, so a puff billows and hangs. */
static Particles::FlipbookEmitter dustDynamics() {
    Particles::FlipbookEmitter dust;
    dust.flipbook = Particles::dustFlipbook();
    dust.spawnRate = 0.0F; // bursts only
    dust.buoyancy = 0.08F;
    dust.drag = 1.8F;
    dust.turbulence = 0.9F;
    dust.collisionRadius = 0.1F;
    return dust;
}

/**
 * Binds the atlas of a flipbook to a particle system: loaded from the project's assets on first use
 * (cached by path), a 1x1 white texture (soft puffs) while it is missing. The descriptor sets are
 * rewritten, so the device must be idle for systems that already drew.
 */
void bindParticleFlipbook(Particles::ParticleSystem& system, const std::string& path) {
    if (!particleFlipbookFallback.valid()) {
        constexpr std::array<std::uint8_t, 4> white = {255, 255, 255, 255};
        particleFlipbookFallback.create(vulkanDevice.physical(), device, commandPool, vulkanDevice.graphicsQueue(), 1, 1,
                                        white, TextureColorSpace::SRGB, false, vulkanDevice.allocator());
    }
    const Texture2D* atlas = nullptr;
    if (!path.empty()) {
        auto found = particleFlipbookTextures.find(path);
        if (found == particleFlipbookTextures.end()) {
            Texture2D loaded;
            const auto runtimeRoot = projectRoot.empty() ? assetManager.asset_root() : projectRoot;
            const auto contentDirectory = runtimeRoot / "Content";
            const auto assetDirectory =
                std::filesystem::is_directory(contentDirectory) ? contentDirectory : runtimeRoot / "Assets";
            std::filesystem::path relative{path};
            if (relative.is_relative() && relative.begin() != relative.end()) {
                const std::string first = relative.begin()->generic_string();
                if (first == "Assets" || first == "Content")
                    relative = relative.lexically_relative(*relative.begin());
            }
            const auto full = relative.is_absolute() ? relative : assetDirectory / relative;
            const auto handle = assetManager.loadTexture(full);
            const Assets::TextureAsset* asset = handle.get();
            if (asset != nullptr && (asset->width != 0 || asset->cooked || asset->gtex)) {
                loaded.createFromAsset(vulkanDevice.physical(), device, commandPool, vulkanDevice.graphicsQueue(), *asset,
                                       TextureColorSpace::SRGB, vulkanDevice.allocator());
            } else {
                Diagnostics::instance().report(DiagnosticSeverity::Warning,
                                               "Could not load the particle flipbook " + full.string(),
                                               {.subsystem = "Particles"});
            }
            found = particleFlipbookTextures.emplace(path, std::move(loaded)).first;
        }
        if (found->second.valid())
            atlas = &found->second;
    }
    const Texture2D& bound = atlas != nullptr ? *atlas : particleFlipbookFallback;
    system.setFlipbookTexture(bound.imageView(), bound.sampler(), atlas != nullptr);
}

void createParticleResources() {
    if (!dustParticleSystem) {
        dustParticleSystem = std::make_unique<Particles::ParticleSystem>(
            device, vulkanDevice.allocator(), vulkanDevice.graphicsQueue(), commandPool, 32768);
        dustParticleSystem->setEmitter(dustDynamics());
        bindParticleFlipbook(*dustParticleSystem, dustParticleSystem->flipbook().texture);
    }
    const bool sceneParticles = scene.isParticleScene() && scene.particleEntity() != NullEntity &&
                                (registry.has<ParticleEmitterComponent>(scene.particleEntity()) ||
                                 registry.has<FlipbookEmitterComponent>(scene.particleEntity()));

    if (sceneParticles && !particleSystem) {
        particleSystem = std::make_unique<Particles::ParticleSystem>(device, vulkanDevice.allocator(),
                                                                     vulkanDevice.graphicsQueue(), commandPool, 32768);
        if (registry.has<FlipbookEmitterComponent>(scene.particleEntity())) {
            auto emitter = registry.get<FlipbookEmitterComponent>(scene.particleEntity()).emitter;
            if (registry.has<Transform>(scene.particleEntity())) {
                emitter.position = registry.get<Transform>(scene.particleEntity()).position;
            }
            particleSystem->setEmitter(emitter);
            sceneParticleFlipbook = emitter.flipbook.texture;
        } else if (registry.has<ParticleEmitterComponent>(scene.particleEntity())) {
            auto emitter = registry.get<ParticleEmitterComponent>(scene.particleEntity()).emitter;
            if (registry.has<Transform>(scene.particleEntity())) {
                emitter.position = registry.get<Transform>(scene.particleEntity()).position;
            }
            particleSystem->setEmitter(emitter);
        } else {
            Particles::ParticleEmitter emitter;
            emitter.spawnRate = 0;
            particleSystem->setEmitter(emitter);
        }
        bindParticleFlipbook(*particleSystem, particleSystem->flipbook().texture);
        sceneParticleFlipbook = particleSystem->flipbook().texture;
    }

    GraphicsPipelineOptions options{};
    options.colorFormat = HdrBuffer::Format;
    options.dynamicRendering = true;
    options.depthFormat = view->depthBuffer.format();
    options.samples = msaa.sampleCount();
    options.additionalColorFormat =
        antialiasingLevel == AntialiasingLevel::TAA ? VK_FORMAT_R16G16_SFLOAT : VK_FORMAT_UNDEFINED;
    options.shader = antialiasingLevel == AntialiasingLevel::TAA ? "shaders/particle_billboard.spv"
                                                                 : "shaders/particle_billboard_no_velocity.spv";
    options.assetManager = &assetManager;
    options.cullMode = VK_CULL_MODE_NONE;
    options.depthWriteEnable = VK_FALSE;
    options.depthTestEnable = VK_TRUE;
    options.alphaBlendEnable = VK_TRUE;
    // Every ParticleSystem defines the same set layout: one pipeline draws them all.
    options.descriptorSetLayouts = {dustParticleSystem->descriptorSetLayout()};
    options.vertexBindings = {{0, sizeof(float) * 4, VK_VERTEX_INPUT_RATE_VERTEX}};
    options.vertexAttributes = {
        {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32_SFLOAT, sizeof(float) * 2},
    };
    particlePipeline.create(device, options);

    // Dynamic rendering makes this pipeline independent from the
    // target used by the Game or Scene View.
    options.dynamicRendering = true;
    // The Scene View uses a single color attachment. The Game View may have
    // a velocity attachment for TAA, so do not inherit that format here.
    options.additionalColorFormat = VK_FORMAT_UNDEFINED;
    options.thirdColorFormat = VK_FORMAT_UNDEFINED;
    options.shader = "shaders/particle_billboard_no_velocity.spv";
    sceneParticlePipeline.create(device, options);

    if (particleComputePipeline == VK_NULL_HANDLE) {
        VkPushConstantRange pushConstants{};
        pushConstants.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pushConstants.offset = 0;
        pushConstants.size = sizeof(Particles::ParticleSimulationData);
        VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        const auto descriptorSetLayout = dustParticleSystem->descriptorSetLayout();
        layout.setLayoutCount = 1;
        layout.pSetLayouts = &descriptorSetLayout;
        layout.pushConstantRangeCount = 1;
        layout.pPushConstantRanges = &pushConstants;
        if (vkCreatePipelineLayout(device, &layout, nullptr, &particleComputePipelineLayout) != VK_SUCCESS) {
            throw std::runtime_error("Could not create particle compute pipeline layout");
        }
        particleComputePipeline =
            createComputePipeline("shaders/particle_simulation.spv", particleComputePipelineLayout);
    }
}

void reconfigureAntialiasing(const AntialiasingLevel requestedLevel) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    if (!sceneResourcesInitialized) {
        antialiasingLevel = requestedLevel;
        return;
    }

    // A minimized window reports a zero drawable extent. Waiting here
    // prevents recreating HDR attachments with that transient size.
    waitForDrawableExtent();
    antialiasingLevel = requestedLevel;
    view->taaSampleIndex = 0;

    // Retire only frames and uploads which can reference these
    // attachments; do not idle unrelated queues during live resize.
    waitForGlobalResourceRebuild();

    // These descriptor sets bind packed grass buffers, which are
    // recreated together with culling resources below.
    view->virtualWaterRenderer.destroy();
    view->forwardPass.destroy();
    view->lightingForwardPass.destroy();
    view->waterPass.destroy();
    view->glassPass.destroy();
    view->directionalVisibilityPass.destroy();
    // The visibility resolve layout embeds shadowPass's set layout.
    view->visibilityBuffer.destroy();
    view->rtReflectionPass.destroyPipeline();
    // The DDGI trace pipeline layout embeds the forward set layout.
    clusterScene.destroy();
    ddgiPass.destroy();
    view->shadowPass.destroy();
    sceneDescriptorPass.destroy();
    destroyCullingResources();
    destroyEditorUiResources();
    canvasRenderer.destroy();
    tonemapPass.destroy();
    view->temporalAaPass.destroy();
    bloomPass.destroy();
    view->gtaoPass.destroy();
    view->ssgiPass.destroy();
    view->ssrPass.destroy();
    view->rtReflectionPass.destroy();
    view->volumetricFogPass.destroy();
    view->rainPass.destroy();
    destroyVelocityResources();

    view->skyPass.destroy();
    sceneSkyPass.destroy();
    destroySceneViewportResources();

    particlePipeline.destroy();
    sceneParticlePipeline.destroy();

    msaa.destroy();
    view->hdrBuffer.destroy();
    view->hdrBufferInitialized = false;
    view->opaqueSceneColor.destroy();
    view->opaqueSceneColorInitialized = false;
    destroyDepthResources();

    const VkSampleCountFlagBits requestedSamples =
        antialiasingLevel == AntialiasingLevel::MSAA4x   ? VK_SAMPLE_COUNT_4_BIT
        : antialiasingLevel == AntialiasingLevel::MSAA2x ? VK_SAMPLE_COUNT_2_BIT
                                                         : VK_SAMPLE_COUNT_1_BIT;
    msaa.initialize(vulkanDevice.physical(), device, requestedSamples, vulkanDevice.allocator());
    view->hdrBuffer.create(vulkanDevice.physical(), device, viewExtent(), vulkanDevice.allocator(),
                     VK_FILTER_LINEAR, HdrBuffer::Format, true); // storage: deferred local lights
    view->hdrBufferInitialized = false;
    view->opaqueSceneColor.create(vulkanDevice.physical(), device, viewExtent(), vulkanDevice.allocator());
    view->opaqueSceneColorInitialized = false;
    msaa.create(viewExtent(), HdrBuffer::Format);
    createDepthResources();
    createGtaoPass();
    createSsgiPass();
    createSsrPass();
    configuredGtaoQuality = gtaoQuality;

    // Instance buffers outlive swapchain attachments, so changing
    // AA mode must explicitly add/remove the TAA-only history stream.
    for (Buffer& buffer : previousTransformBuffers)
        buffer.destroy();
    if (antialiasingLevel == AntialiasingLevel::TAA) {
        const bool ownsPreviousTransformUploadBatch = !uploadContext.recording();
        if (ownsPreviousTransformUploadBatch)
            uploadContext.begin();
        for (Buffer& buffer : previousTransformBuffers) {
            buffer.createDeviceLocalEmpty(device,
                                          sizeof(RendererPreviousTransformData) *
                                              std::max<std::size_t>(1, previousInstanceTransforms.size()),
                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vulkanDevice.allocator());
            if (!previousInstanceTransforms.empty()) {
                buffer.uploadDeviceLocal(previousInstanceTransforms.data(),
                                         sizeof(RendererPreviousTransformData) * previousInstanceTransforms.size(), 0,
                                         commandPool, vulkanDevice.graphicsQueue());
            }
        }
        if (ownsPreviousTransformUploadBatch) {
            [[maybe_unused]] const UploadTicket ticket = uploadContext.submit();
        }
    }

    createCullingResources();
    createShadowPass();
    createSceneDescriptorPass();
    createForwardPass();
    createSkyPass();
    createFramebuffers();
    createSceneViewportResources();
    createParticleResources();
    createSceneSkyPass();
    createTemporalAaPass();
    createBloomPass();
    createTonemapPass();
    createUIResources();
    createEditorUiResources();
    sceneViewportCacheValid = false;
    sceneViewportImageInitialized = false;
    sceneViewportNeedsRender = true;
}

void createSkyPass() const {
    // The sky is drawn inside the lighting forward pass, which has no velocity
    // attachment (velocity is written once, by the depth prepass).
    std::vector<VkBuffer> buffers;
    buffers.reserve(view->uniformBuffers.size());
    for (const Buffer& buffer : view->uniformBuffers) {
        buffers.push_back(buffer.handle());
    }
    view->skyPass.create(vulkanDevice.physical(), device, commandPool, vulkanDevice.graphicsQueue(), HdrBuffer::Format,
                   view->depthBuffer.format(), msaa.sampleCount(), buffers, sizeof(UniformBufferObject), assetManager,
                   vulkanDevice.allocator());
    view->skyPass.setEnvironment(imageBasedLighting.environmentDescriptor());
}

void createSceneSkyPass() {
    std::vector<VkBuffer> buffers;
    buffers.reserve(sceneUniformBuffers.size());
    for (const Buffer& buffer : sceneUniformBuffers)
        buffers.push_back(buffer.handle());
    sceneSkyPass.create(vulkanDevice.physical(), device, commandPool, vulkanDevice.graphicsQueue(), HdrBuffer::Format,
                        view->depthBuffer.format(), msaa.sampleCount(), buffers, sizeof(UniformBufferObject), assetManager,
                        vulkanDevice.allocator());
    sceneSkyPass.setEnvironment(imageBasedLighting.environmentDescriptor());
}

void createTonemapPass() const {
    const bool temporal = antialiasingLevel == AntialiasingLevel::TAA;
    tonemapPass.create(vulkanDevice.physical(), device, vulkanDevice.allocator(), swapchain.format(),
                       viewExtent(), swapchain.imageViews(), view->hdrBuffer.imageView(), view->hdrBuffer.sampler(),
                       bloomPass.resultView(), assetManager, view->temporalAaPass.historyViews(),
                       temporal ? view->temporalAaPass.historyDepthViews() : std::array<VkImageView, 2>{},
                       msaa.enabled() ? VK_NULL_HANDLE : view->velocityBuffer.imageView());
}

void createBloomPass() {
    bloomPass.create(vulkanDevice.physical(), device, viewExtent(), vulkanDevice.allocator(), assetManager);
}

void createTemporalAaPass() {
    if (antialiasingLevel != AntialiasingLevel::TAA)
        return;
    view->temporalAaPass.create(vulkanDevice.physical(), device, viewExtent(), vulkanDevice.allocator(),
                          view->hdrBuffer.imageView(), view->hdrBuffer.sampler(), view->velocityBuffer.imageView(),
                          view->velocityBuffer.sampler(), (msaa.enabled() ? view->hiZDepthBuffer : view->depthBuffer).imageView(),
                          (msaa.enabled() ? view->hiZDepthBuffer : view->depthBuffer).sampler(),
                          view->virtualWaterRenderer.velocityView(), view->virtualWaterRenderer.velocitySampler(),
                          view->virtualWaterRenderer.metaView(), view->virtualWaterRenderer.metaSampler(),
                          view->virtualWaterRenderer.surfaceView(), view->virtualWaterRenderer.surfaceSampler(), assetManager);
}

void createUIResources() {
    const VkExtent2D extent = viewExtent();
    scene.uiCanvas().resize(UI::Canvas::Width{extent.width}, UI::Canvas::Height{extent.height});

    if (!fpsFontTexture.valid()) {
        // Keep the font atlas on the same asynchronous upload path as
        // scene textures.  In particular, UI initialization must not
        // fall back to a queue-wide idle while a scene is loading.
        auto uploadBatch = uploadContext.beginBatch();
        const auto& atlas = scene.uiFontAtlas();
        fpsFontTexture.create(vulkanDevice.physical(), device, commandPool, vulkanDevice.graphicsQueue(), atlas.width(),
                              atlas.height(), atlas.pixels(), TextureColorSpace::Linear, false,
                              vulkanDevice.allocator(), TexturePixelFormat::R8);
        [[maybe_unused]] const UploadTicket ticket = uploadBatch.submit();
    }

    canvasRenderer.create(vulkanDevice.physical(), device, swapchain.format(), extent, swapchain.imageViews(),
                          MAX_FRAMES_IN_FLIGHT, assetManager, fpsFontTexture.imageView(), fpsFontTexture.sampler(),
                          vulkanDevice.allocator());
}

void createEditorUiResources(const bool addViewportTextures = true) {
    if (!editorUiBackend)
        return;
    const EditorUiInitInfo info{reinterpret_cast<std::uint64_t>(instance),
                                reinterpret_cast<std::uint64_t>(vulkanDevice.physical()),
                                reinterpret_cast<std::uint64_t>(device),
                                reinterpret_cast<std::uint64_t>(vulkanDevice.graphicsQueue()),
                                vulkanDevice.graphicsQueueFamily(),
                                static_cast<std::uint32_t>(swapchain.imageCount()),
                                static_cast<std::uint32_t>(swapchain.format())};
    if (!editorUiBackend->initialize(window, info))
        throw std::runtime_error("Could not initialize editor UI backend");
    if (!addViewportTextures) {
        editorUiActive = true;
        return;
    }
    gameViewportDescriptor = reinterpret_cast<VkDescriptorSet>(editorUiBackend->addTexture(
        reinterpret_cast<std::uint64_t>(view->hdrBuffer.imageView()), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
    if (antialiasingLevel == AntialiasingLevel::TAA) {
        const auto historyViews = view->temporalAaPass.historyViews();
        for (std::size_t index = 0; index < historyViews.size(); ++index) {
            gameViewportTemporalDescriptors[index] = reinterpret_cast<VkDescriptorSet>(editorUiBackend->addTexture(
                reinterpret_cast<std::uint64_t>(historyViews[index]), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
        }
    }
    // The tonemapped Game View: exposure, grading and the display curve, as
    // the Player presents it. The raw HDR descriptors above stay as fallback
    // until the first display image has been drawn.
    gameViewportDisplayDescriptor = reinterpret_cast<VkDescriptorSet>(editorUiBackend->addTexture(
        reinterpret_cast<std::uint64_t>(tonemapPass.displayView()), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
    // The image starts in UNDEFINED layout. Publish it only after a
    // render has transitioned it to SHADER_READ_ONLY_OPTIMAL.
    sceneViewportDescriptor = VK_NULL_HANDLE;
    editorUiActive = true;
}

void destroyEditorUiResources() noexcept {
    if (editorUiActive) {
        if (gameViewportDescriptor != VK_NULL_HANDLE) {
            editorUiBackend->removeTexture(reinterpret_cast<std::uintptr_t>(gameViewportDescriptor));
        }
        for (const VkDescriptorSet descriptor : gameViewportTemporalDescriptors) {
            if (descriptor != VK_NULL_HANDLE)
                editorUiBackend->removeTexture(reinterpret_cast<std::uintptr_t>(descriptor));
        }
        if (sceneViewportDescriptor != VK_NULL_HANDLE) {
            editorUiBackend->removeTexture(reinterpret_cast<std::uintptr_t>(sceneViewportDescriptor));
        }
        if (gameViewportDisplayDescriptor != VK_NULL_HANDLE)
            editorUiBackend->removeTexture(reinterpret_cast<std::uintptr_t>(gameViewportDisplayDescriptor));
    }
    if (editorUiBackend)
        editorUiBackend->shutdown();
    gameViewportDescriptor = sceneViewportDescriptor = gameViewportDisplayDescriptor = VK_NULL_HANDLE;
    gameViewportTemporalDescriptors.fill(VK_NULL_HANDLE);
    editorUiActive = false;
}

// Scene reload replaces the image displayed by the editor. Rebind
// its descriptors before the next UI command buffer is recorded.
void refreshEditorViewportTextures() {
    if (!editorUiActive) {
        return;
    }
    if (gameViewportDescriptor != VK_NULL_HANDLE) {
        editorUiBackend->removeTexture(reinterpret_cast<std::uintptr_t>(gameViewportDescriptor));
    }
    for (const VkDescriptorSet descriptor : gameViewportTemporalDescriptors) {
        if (descriptor != VK_NULL_HANDLE)
            editorUiBackend->removeTexture(reinterpret_cast<std::uintptr_t>(descriptor));
    }
    gameViewportTemporalDescriptors.fill(VK_NULL_HANDLE);
    if (sceneViewportDescriptor != VK_NULL_HANDLE) {
        editorUiBackend->removeTexture(reinterpret_cast<std::uintptr_t>(sceneViewportDescriptor));
    }
    if (gameViewportDisplayDescriptor != VK_NULL_HANDLE)
        editorUiBackend->removeTexture(reinterpret_cast<std::uintptr_t>(gameViewportDisplayDescriptor));
    // The tonemapped Game View: exposure, grading and the display curve, as
    // the Player presents it. The raw HDR descriptors above stay as fallback
    // until the first display image has been drawn.
    gameViewportDisplayDescriptor = reinterpret_cast<VkDescriptorSet>(editorUiBackend->addTexture(
        reinterpret_cast<std::uint64_t>(tonemapPass.displayView()), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
    gameViewportDescriptor = reinterpret_cast<VkDescriptorSet>(editorUiBackend->addTexture(
        reinterpret_cast<std::uint64_t>(view->hdrBuffer.imageView()), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
    if (antialiasingLevel == AntialiasingLevel::TAA) {
        const auto historyViews = view->temporalAaPass.historyViews();
        for (std::size_t index = 0; index < historyViews.size(); ++index) {
            gameViewportTemporalDescriptors[index] = reinterpret_cast<VkDescriptorSet>(editorUiBackend->addTexture(
                reinterpret_cast<std::uint64_t>(historyViews[index]), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
        }
    }
    sceneViewportDescriptor = VK_NULL_HANDLE;
}
