void cleanup() {
    if (this->cleanedUp) {
        return;
    }
    this->cleanedUp = true;

    if (device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device);
        gpuRetirementQueue.collectAll();
        destroyScopeView();
        cleanupSwapChain();

        view->skyPass.destroy();
        sceneSkyPass.destroy();
        particlePipeline.destroy();
        sceneParticlePipeline.destroy();
        vkDestroyPipeline(device, particleComputePipeline, nullptr);
        vkDestroyPipelineLayout(device, particleComputePipelineLayout, nullptr);
        particleComputePipeline = VK_NULL_HANDLE;
        particleComputePipelineLayout = VK_NULL_HANDLE;
        particleSystem.reset();
        dustParticleSystem.reset();
        particleFlipbookTextures.clear();
        particleFlipbookFallback.destroy();
        sceneParticleFlipbook.clear();
        destroySceneViewportForwardPass();
        sceneViewportVelocity.destroy();
        sceneViewportNormals.destroy();
        view->forwardPass.destroy();
        view->virtualWaterRenderer.destroy();
        sceneVirtualWaterRenderer.destroy();
        view->lightingForwardPass.destroy();
        view->waterPass.destroy();
        view->glassPass.destroy();
        sceneGlassPass.destroy();
        view->gtaoPass.destroy();
        view->ssgiPass.destroy();
        view->ssrPass.destroy();
        view->rtReflectionPass.destroy();
        view->volumetricFogPass.destroy();
        view->rainPass.destroy();
        rainOcclusion.destroy();
        decalRenderer.destroy();
        for (Buffer& capture : scopeCaptureBuffers)
            capture.destroy();
        scopeCaptureCapacity.fill(0);
        for (Buffer& capture : hdrCaptureBuffers)
            capture.destroy();
        for (Buffer& capture : frameCaptureBuffers)
            capture.destroy();
        view->rtContactShadowPass.destroy();
        view->localLightShadowPass.destroy();
        view->tileLightCulling.destroy();
        view->deferredLocalLighting.destroy();
        view->visibilityBuffer.destroy();
        view->rtReflectionPass.destroyPipeline();
        view->directionalVisibilityPass.destroy();
        accelerationStructures.destroy();
        rtReflectionGeometryTable.destroy();
        for (Buffer& table : rtReflectionMaterialTables)
            table.destroy();
        // The DDGI trace pipeline layout embeds the forward set layout.
        clusterScene.destroy();
        ddgiPass.destroy();
        view->shadowPass.destroy();
        sceneDescriptorPass.destroy();
        // Cubemap owns samplers, views, images and memory; the BRDF
        // LUT is VMA-backed.  Release all IBL resources while both
        // the logical device and allocator still exist.  Otherwise
        // the member Cubemap destructors run after vkDestroyDevice().
        imageBasedLighting.destroy();
        builtIblKey.reset();
        physicalShadowPagePool.destroy();
        destroyCullingResources();
        if (meshletDrawDescriptorSetLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, meshletDrawDescriptorSetLayout, nullptr);
            meshletDrawDescriptorSetLayout = VK_NULL_HANDLE;
        }
        indexBuffer.destroy();
        vertexBuffer.destroy();
        meshletTriangleBuffer.destroy();
        meshletVertexBuffer.destroy();
        meshletBuffer.destroy();
        meshletClusterBuffer.destroy();
        for (Buffer& buffer : instanceBuffers) {
            buffer.destroy();
        }
        for (Buffer& buffer : previousTransformBuffers) {
            buffer.destroy();
        }
        for (auto& retiredBuffers : deferredPreviousTransformBuffers) {
            retiredBuffers.clear();
        }
        for (Buffer& buffer : compactGrassInstanceBuffers) {
            buffer.destroy();
        }
        for (Buffer& buffer : grassClusterBuffers) {
            buffer.destroy();
        }
        for (Buffer& buffer : materialBuffers) {
            buffer.destroy();
        }
        for (Buffer& buffer : gpuSceneInstanceBuffers)
            buffer.destroy();
        for (Buffer& buffer : gpuVisibilityInstanceBuffers)
            buffer.destroy();
        for (Buffer& buffer : gpuSceneMeshBuffers)
            buffer.destroy();
        for (Buffer& buffer : gpuSceneMaterialBuffers)
            buffer.destroy();
        for (Buffer& buffer : view->visibleInstanceBuffers)
            buffer.destroy();
        for (Buffer& buffer : view->visibleInstanceCountBuffers)
            buffer.destroy();
        for (Buffer& buffer : view->meshletCullDispatchBuffers)
            buffer.destroy();
        for (Buffer& buffer : view->visibleMeshletBuffers)
            buffer.destroy();
        for (Buffer& buffer : view->visibleMeshletCountBuffers)
            buffer.destroy();
        for (Buffer& buffer : view->meshletIndexedIndirectBuffers)
            buffer.destroy();
        for (Buffer& buffer : view->meshletIndexedDrawCountBuffers)
            buffer.destroy();
        for (Buffer& buffer : view->meshletCullingUniformBuffers)
            buffer.destroy();
        for (Buffer& uniformBuffer : view->uniformBuffers) {
            uniformBuffer.destroy();
        }
        for (Buffer& uniformBuffer : sceneUniformBuffers) {
            uniformBuffer.destroy();
        }
        for (Buffer& reflectionProbeBuffer : reflectionProbeBuffers) {
            reflectionProbeBuffer.destroy();
        }
        fpsFontTexture.destroy();
        for (auto& [id, resource] : textureGpuResources) {
            (void)id;
            resource.texture.destroy();
        }
        textureGpuResources.clear();
        meshTextureIds.clear();
        meshTextureSlots.clear();
        freeMaterialTextureSlots.clear();
        materialTextureDescriptors.clear();
        fallbackMaterialTexture.destroy();
        grassHeightTexture.destroy();
        grassDensityTexture.destroy();
        uploadContext.destroy();
        gpuTimestampProfiler.destroy();

        for (VkSemaphore semaphore : imageAvailableSemaphores) {
            if (semaphore != VK_NULL_HANDLE) {
                vkDestroySemaphore(device, semaphore, nullptr);
            }
        }
        for (VkFence fence : inFlightFences) {
            if (fence != VK_NULL_HANDLE) {
                vkDestroyFence(device, fence, nullptr);
            }
        }

        imageAvailableSemaphores.clear();
        inFlightFences.clear();

        if (renderGraphTimeline != VK_NULL_HANDLE) {
            vkDestroySemaphore(device, renderGraphTimeline, nullptr);
            renderGraphTimeline = VK_NULL_HANDLE;
        }
        if (renderGraphComputeTimeline != VK_NULL_HANDLE) {
            vkDestroySemaphore(device, renderGraphComputeTimeline, nullptr);
            renderGraphComputeTimeline = VK_NULL_HANDLE;
        }
        if (renderGraphTransferTimeline != VK_NULL_HANDLE) {
            vkDestroySemaphore(device, renderGraphTransferTimeline, nullptr);
            renderGraphTransferTimeline = VK_NULL_HANDLE;
        }
        for (auto& buffers : view->renderGraphCommandBuffers)
            buffers.clear();
        for (auto& buffers : view->presentationGraphCommandBuffers)
            buffers.clear();
        view->postViewportGraphicsCommandBuffers.clear();
        if (transferCommandPool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device, transferCommandPool, nullptr);
            transferCommandPool = VK_NULL_HANDLE;
        }
        if (asyncComputeCommandPool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device, asyncComputeCommandPool, nullptr);
            asyncComputeCommandPool = VK_NULL_HANDLE;
        }

        if (commandPool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device, commandPool, nullptr);
            commandPool = VK_NULL_HANDLE;
        }

        pipelineCache.destroy();
        vulkanDevice.destroy();
        device = VK_NULL_HANDLE;
    }

    if (instance != VK_NULL_HANDLE && debugMessenger != VK_NULL_HANDLE) {
        DestroyDebugUtilsMessengerEXT(instance, debugMessenger, nullptr);
        debugMessenger = VK_NULL_HANDLE;
    }

    if (instance != VK_NULL_HANDLE && surface != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(instance, surface, nullptr);
        surface = VK_NULL_HANDLE;
    }
    if (instance != VK_NULL_HANDLE) {
        vkDestroyInstance(instance, nullptr);
        instance = VK_NULL_HANDLE;
    }

    // The application, not the renderer, owns the SDL window and SDL lifetime.
    window = nullptr;
}
