import Culling.CullingTypes;
import Common.SceneData;

[[vk::binding(0, 0)]] StructuredBuffer<CullingObjectData> objects;
[[vk::binding(1, 0)]] RWStructuredBuffer<IndexedDrawCommand> commands;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> drawCounts;
[[vk::binding(3, 0)]] Sampler2D hiZTexture;
[[vk::binding(4, 0)]] ConstantBuffer<CullingUniformData> culling;
// Shadow culling uses these bindings to build one compact caster list per
// clip level, then consumes the relevant list for each virtual page.
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> candidateObjectIndices;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> candidateCounts;
// Three uints per clip level, matching VkDispatchIndirectCommand.
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> candidateDispatchArguments;
struct ShadowPageWork
{
    float4x4 viewProjection;
    uint drawSlot;
    uint clipLevel;
    // These fields are deliberately carried through culling even though that
    // pass only needs the matrix. The graphics pass and the later page-table
    // commit consume the same GPU work-list entry, so a physical tile can
    // never be confused with a stale virtual mapping.
    uint physicalPage;
    uint virtualPage;
};
[[vk::binding(8, 0)]] StructuredBuffer<ShadowPageWork> shadowPageWork;
// ShadowPass::SmallCasterTexels (2) of ShadowMap::VirtualResolution (8192), as
// a clip-space extent (clip spans 2 per level). ShadowPass::preparePages applies
// the same test to the casters' dirty bounds, so a caster skipped on a level
// never has to refresh that level's pages when it moves.
static const float SMALL_CASTER_CLIP_EXTENT = 2.0 * 2.0 / 8192.0;
// Shadow-only output.  A page owns one fixed-capacity slice; commands point
// directly into that slice with firstInstance, so VS needs no ID indirection.
struct ShadowInstanceTransform { float4 row0; float4 row1; float4 row2; };
[[vk::binding(9, 0)]] StructuredBuffer<RendererInstanceData> rendererInstances;
[[vk::binding(10, 0)]] StructuredBuffer<uint> rendererInstanceIndices;
[[vk::binding(11, 0)]] RWStructuredBuffer<ShadowInstanceTransform> shadowTransforms;
[[vk::binding(12, 0)]] RWStructuredBuffer<uint> shadowTransformCounts;
[[vk::binding(13, 0)]] RWStructuredBuffer<uint> shadowMaterialOffsets;
// Parallel to shadowTransforms.  A transform index alone is page-local and
// cannot be used to recover the meshlet range of the original instance.
struct ShadowVisibleInstance { uint sourceInstanceId; uint shadowTransformIndex; };
[[vk::binding(14, 0)]] RWStructuredBuffer<ShadowVisibleInstance> shadowVisibleInstances;
// Per page: objects whose meshlets shadow_meshlet_refine culls against the
// page instead of drawing the whole section. x: object index, y: first
// page-local transform, z: the (emptied) section command slot to restore if
// the page's meshlet command budget runs out.
[[vk::binding(15, 0)]] RWStructuredBuffer<uint4> shadowMeshletObjects;
[[vk::binding(16, 0)]] RWStructuredBuffer<uint> shadowMeshletObjectCounts;

struct CullingPushConstants
{
    float4x4 viewProjectionOverride;
    uint drawSlot;
    uint sourceCount;
    uint candidateLevel;
    // 0: direct object input, 1: emit clip-level candidates,
    // 2: consume the candidate list for a virtual-shadow page,
    // 6: emit the candidates of several clip levels at once.
    uint mode;
    uint shaderFilter;
    uint pageWorkOffset;
    uint pageWorkCount;
};

[[vk::push_constant]] ConstantBuffer<CullingPushConstants> pushConstants;

ShadowInstanceTransform makeShadowTransform(RendererInstanceData instance)
{
    const float4 q = instance.rotation;
    const float3 s = instance.scaleBase.xyz;
    ShadowInstanceTransform result;
    // These are rows of the affine transform for the row-vector convention
    // used by the graphics shaders: dot(rowN, float4(localPosition, 1)).
    result.row0 = float4(s.x * (1.0 - 2.0 * (q.y*q.y + q.z*q.z)),
                         s.y * (2.0 * (q.x*q.y - q.z*q.w)),
                         s.z * (2.0 * (q.x*q.z + q.y*q.w)), instance.positionMaterial.x);
    result.row1 = float4(s.x * (2.0 * (q.x*q.y + q.z*q.w)),
                         s.y * (1.0 - 2.0 * (q.x*q.x + q.z*q.z)),
                         s.z * (2.0 * (q.y*q.z - q.x*q.w)), instance.positionMaterial.y);
    result.row2 = float4(s.x * (2.0 * (q.x*q.z - q.y*q.w)),
                         s.y * (2.0 * (q.y*q.z + q.x*q.w)),
                         s.z * (1.0 - 2.0 * (q.x*q.x + q.y*q.y)), instance.positionMaterial.z);
    return result;
}

void appendDraw(bool visible, CullingObjectData objectData, uint objectIndex, uint drawSlot,
                bool emitShadowTransforms)
{
    // Reserve one contiguous range per wave.  Calling this from every active
    // lane is important: wave operations must not be nested in divergent flow.
    const uint visibleInWave = WaveActiveCountBits(visible);
    uint waveBase = 0;
    if (WaveIsFirstLane() && visibleInWave != 0)
        InterlockedAdd(drawCounts[drawSlot], visibleInWave, waveBase);
    waveBase = WaveReadLaneFirst(waveBase);
    if (!visible)
        return;

    const uint destinationIndex = waveBase + WavePrefixCountBits(visible);
    if (destinationIndex >= culling.maxDrawCount)
        return;

    IndexedDrawCommand command;
    command.indexCount = objectData.indexCount;
    if (objectData.lod1IndexCount != 0)
    {
        // Bounds are stored in object-local space, while the culling camera is
        // in world space. Compare positions in the same space so LOD choice is
        // independent of the object's transform.
        float3 localCenter = (objectData.localAabbMin.xyz + objectData.localAabbMax.xyz) * 0.5;
        float3 worldCenter = mul(float4(localCenter, 1.0), objectData.model).xyz;
        // Shadow clipmaps are camera-centred. The same distance thresholds
        // are conservative for a page and avoid forcing expensive LOD0 into
        // coarse shadow levels.
        const float3 cameraDelta = worldCenter - culling.cameraPosition.xyz;
        const float distanceToCameraSq = dot(cameraDelta, cameraDelta);
        if (distanceToCameraSq >= objectData.lod2DistanceSq && objectData.lod2IndexCount != 0)
            command.indexCount = objectData.lod2IndexCount;
        else if (distanceToCameraSq >= objectData.lod1DistanceSq)
            command.indexCount = objectData.lod1IndexCount;
    }
    command.instanceCount = objectData.instanceCount;
    command.firstIndex = objectData.firstIndex;
    command.vertexOffset = int(objectData.vertexOffset);
    command.firstInstance = objectData.firstInstance;
    if (emitShadowTransforms)
    {
        uint transformBase = 0;
        InterlockedAdd(shadowTransformCounts[drawSlot], objectData.instanceCount, transformBase);
        // Keep every page's destination range independent, allowing all page
        // rows of the 2D culling dispatch to compact concurrently.
        if (transformBase + objectData.instanceCount <= culling.maxShadowInstances)
        {
            const uint destination = drawSlot * culling.maxShadowInstances + transformBase;
            for (uint instanceOffset = 0; instanceOffset < objectData.instanceCount; ++instanceOffset)
            {
                const uint source = rendererInstanceIndices[objectData.firstInstance + instanceOffset];
                const RendererInstanceData instance = rendererInstances[source];
                shadowTransforms[destination + instanceOffset] = makeShadowTransform(instance);
                shadowMaterialOffsets[destination + instanceOffset] = asuint(instance.positionMaterial.w);
                shadowVisibleInstances[destination + instanceOffset] =
                    ShadowVisibleInstance(source, destination + instanceOffset);
            }
            command.firstInstance = destination;
            // Only the LOD0 indices are covered by the object's meshlets.
            if (objectData.meshletCount != 0 && command.indexCount == objectData.indexCount)
            {
                uint meshletObject;
                InterlockedAdd(shadowMeshletObjectCounts[drawSlot], 1u, meshletObject);
                if (meshletObject < culling.maxDrawCount)
                {
                    shadowMeshletObjects[drawSlot * culling.maxDrawCount + meshletObject] =
                        uint4(objectIndex, destination, destinationIndex, 0u);
                    command.instanceCount = 0;
                }
            }
        }
        else
        {
            // High bit selects the source scene streams in the shadow VS.
            // Preserve the complete batch without growing per-page scratch.
            command.firstInstance = objectData.firstInstance | 0x80000000u;
        }
    }
    commands[drawSlot * culling.maxDrawCount + destinationIndex] = command;
}

void appendBinnedDraw(bool visible, CullingObjectData objectData)
{
    // Visibility/LOD/Hi-Z are evaluated once per object. Select the smallest
    // still-pending bin in the wave and remove it after compaction. Unlike a
    // fixed 0..31 scan, this iterates only over bins represented in the wave.
    // It also preserves the existing one-dispatch/one-command-stream ABI.
    bool pending = visible && objectData.shader < 32;
    while (WaveActiveAnyTrue(pending))
    {
        const uint bin = WaveActiveMin(pending ? objectData.shader : 0xffffffff);
        const bool inBin = pending && objectData.shader == bin;
        const uint visibleInWave = WaveActiveCountBits(inBin);
        uint waveBase = 0;
        if (WaveIsFirstLane() && visibleInWave != 0)
            InterlockedAdd(drawCounts[bin], visibleInWave, waveBase);
        waveBase = WaveReadLaneFirst(waveBase);
        // Update before the early exits below; otherwise a full destination
        // range could leave the wave spinning on the same bin.
        pending = pending && !inBin;
        if (!inBin)
            continue;

        const uint destinationIndex = waveBase + WavePrefixCountBits(inBin);
        const uint binStart = cullingBinOffset(culling, bin);
        if (destinationIndex >= cullingBinOffset(culling, bin + 1u) - binStart)
            continue;

        IndexedDrawCommand command;
        command.indexCount = objectData.indexCount;
        if (objectData.lod1IndexCount != 0)
        {
            float3 localCenter = (objectData.localAabbMin.xyz + objectData.localAabbMax.xyz) * 0.5;
            float3 worldCenter = mul(float4(localCenter, 1.0), objectData.model).xyz;
            const float3 cameraDelta = worldCenter - culling.cameraPosition.xyz;
            const float distanceToCameraSq = dot(cameraDelta, cameraDelta);
            if (distanceToCameraSq >= objectData.lod2DistanceSq && objectData.lod2IndexCount != 0)
                command.indexCount = objectData.lod2IndexCount;
            else if (distanceToCameraSq >= objectData.lod1DistanceSq)
                command.indexCount = objectData.lod1IndexCount;
        }
        command.instanceCount = objectData.instanceCount;
        command.firstIndex = objectData.firstIndex;
        command.vertexOffset = int(objectData.vertexOffset);
        command.firstInstance = objectData.firstInstance;
        commands[binStart + destinationIndex] = command;

    }
}

void appendCandidate(bool visible, uint objectIndex, uint level)
{
    const uint visibleInWave = WaveActiveCountBits(visible);
    uint waveBase = 0;
    if (WaveIsFirstLane() && visibleInWave != 0)
        InterlockedAdd(candidateCounts[level], visibleInWave, waveBase);
    waveBase = WaveReadLaneFirst(waveBase);
    if (!visible)
        return;

    const uint destinationIndex = waveBase + WavePrefixCountBits(visible);
    if (destinationIndex < culling.maxDrawCount)
        candidateObjectIndices[level * culling.maxDrawCount + destinationIndex] = objectIndex;
}

bool outsideFrustum(float4 clipPositions[8])
{
    bool outsideLeft = true;
    bool outsideRight = true;
    bool outsideBottom = true;
    bool outsideTop = true;
    bool outsideNear = true;
    bool outsideFar = true;

    for (uint i = 0; i < 8; ++i)
    {
        float4 clip = clipPositions[i];
        // A bound intersecting the eye/near plane cannot be classified by
        // homogeneous clip comparisons alone. Keep it conservatively: the
        // rasterizer will perform the exact clipping.
        if (clip.w <= 0.00001 || clip.z <= 0.0)
            return false;
        outsideLeft = outsideLeft && clip.x < -clip.w;
        outsideRight = outsideRight && clip.x > clip.w;
        outsideBottom = outsideBottom && clip.y < -clip.w;
        outsideTop = outsideTop && clip.y > clip.w;
        outsideNear = outsideNear && clip.z < 0.0;
        outsideFar = outsideFar && clip.z > clip.w;
    }
    return outsideLeft || outsideRight || outsideBottom ||
           outsideTop || outsideNear || outsideFar;
}

// Converts a local AABB into a conservative world-space center/extent pair.
// Transforming the three local extent axes separately works for arbitrary
// affine transforms (including rotations and non-uniform scale).
bool worldAabbOutsideFrustum(CullingObjectData objectData, float boundsPadding)
{
    const float3 localMinimum = objectData.localAabbMin.xyz - boundsPadding;
    const float3 localMaximum = objectData.localAabbMax.xyz + boundsPadding;
    const float3 localCenter = (localMinimum + localMaximum) * 0.5;
    const float3 localExtent = (localMaximum - localMinimum) * 0.5;
    const float3 worldCenter = mul(float4(localCenter, 1.0), objectData.model).xyz;
    const float3 worldExtent =
        abs(mul(float4(localExtent.x, 0.0, 0.0, 0.0), objectData.model).xyz) +
        abs(mul(float4(0.0, localExtent.y, 0.0, 0.0), objectData.model).xyz) +
        abs(mul(float4(0.0, 0.0, localExtent.z, 0.0), objectData.model).xyz);
    for (uint planeIndex = 0; planeIndex < 6; ++planeIndex)
    {
        const float4 plane = culling.frustumPlanes[planeIndex];
        if (dot(plane.xyz, worldCenter) + plane.w + dot(abs(plane.xyz), worldExtent) < 0.0)
            return true;
    }
    return false;
}

bool occlusionTest(float4 clipPositions[8])
{
    float2 minimumNdc = 1.0;
    float2 maximumNdc = -1.0;
    float nearestObjectDepth = 1.0;

    for (uint i = 0; i < 8; ++i)
    {
        float4 clip = clipPositions[i];
        if (clip.w <= 0.00001 || clip.z <= 0.0)
            return false;

        float3 ndc = clip.xyz / clip.w;
        // The previous depth image covers only its own viewport. If any part
        // of the bound was offscreen, it may be visible after a camera turn.
        if (any(ndc.xy < -1.0) || any(ndc.xy > 1.0) || ndc.z > 1.0)
            return false;
        minimumNdc = min(minimumNdc, ndc.xy);
        maximumNdc = max(maximumNdc, ndc.xy);
        nearestObjectDepth = min(nearestObjectDepth, ndc.z);
    }

    minimumNdc = clamp(minimumNdc, -1.0, 1.0);
    maximumNdc = clamp(maximumNdc, -1.0, 1.0);
    // The camera projection already flips Y for Vulkan, so NDC maps to the
    // depth image without another flip (matches the velocity shaders).
    float2 minimumUv = minimumNdc * 0.5 + 0.5;
    float2 maximumUv = maximumNdc * 0.5 + 0.5;
    minimumUv = clamp(minimumUv, 0.0, 1.0);
    maximumUv = clamp(maximumUv, 0.0, 1.0);

    float2 rectanglePixels = (maximumUv - minimumUv) *
                             float2(culling.viewportWidth, culling.viewportHeight);
    float maximumExtent = max(rectanglePixels.x, rectanglePixels.y);
    float selectedMipFloat = ceil(log2(max(maximumExtent, 1.0)));
    uint selectedMip = uint(clamp(selectedMipFloat, 0.0,
                                  float(culling.hiZMipCount - 1)));

    uint mipWidth;
    uint mipHeight;
    uint mipCount;
    hiZTexture.GetDimensions(selectedMip, mipWidth, mipHeight, mipCount);
    int2 mipSize = int2(mipWidth, mipHeight);
    int2 minimumTexel = int2(floor(minimumUv * float2(mipSize)));
    int2 maximumTexel = int2(floor(maximumUv * float2(mipSize)));
    minimumTexel = clamp(minimumTexel, int2(0), mipSize - 1);
    maximumTexel = clamp(maximumTexel, int2(0), mipSize - 1);

    // The selected mip makes the projected rectangle at most about 2x2
    // texels.  Sampling its corners is consequently conservative for the
    // max-depth hierarchy and gives a fixed four-fetch cost per object.
    float regionDepth = hiZTexture.Load(int3(minimumTexel, int(selectedMip))).r;
    regionDepth = max(regionDepth, hiZTexture.Load(int3(maximumTexel.x, minimumTexel.y, int(selectedMip))).r);
    regionDepth = max(regionDepth, hiZTexture.Load(int3(minimumTexel.x, maximumTexel.y, int(selectedMip))).r);
    regionDepth = max(regionDepth, hiZTexture.Load(int3(maximumTexel, int(selectedMip))).r);

    return nearestObjectDepth > regionDepth + culling.depthBias;
}

[numthreads(64, 1, 1)]
[shader("compute")]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    if (pushConstants.mode == 4)
    {
        if (dispatchThreadId.x == 0)
        {
            const uint argumentOffset = pushConstants.candidateLevel * 3;
            candidateDispatchArguments[argumentOffset] =
                (candidateCounts[pushConstants.candidateLevel] + 63) / 64;
            candidateDispatchArguments[argumentOffset + 1] = pushConstants.pageWorkCount;
            candidateDispatchArguments[argumentOffset + 2] = 1;
        }
        return;
    }
    const bool batchedShadowPages = pushConstants.mode == 5;
    // Binding 8 always contains at least one inert entry for non-shadow uses.
    const ShadowPageWork pageWork = shadowPageWork[batchedShadowPages
        ? pushConstants.pageWorkOffset + dispatchThreadId.y : 0];
    const uint sourceIndex = dispatchThreadId.x;
    uint sourceCount = pushConstants.sourceCount;
    const uint candidateLevel = batchedShadowPages ? pageWork.clipLevel : pushConstants.candidateLevel;
    if (pushConstants.mode == 2 || batchedShadowPages)
        sourceCount = min(sourceCount, candidateCounts[candidateLevel]);
    bool visible = false;
    uint objectIndex = 0;
    CullingObjectData objectData = (CullingObjectData)0;

    if (sourceIndex < sourceCount) {
        objectIndex = (pushConstants.mode == 2 || batchedShadowPages)
            ? candidateObjectIndices[candidateLevel * culling.maxDrawCount + sourceIndex]
            : sourceIndex;
        if (objectIndex < culling.objectCount) {
            objectData = objects[objectIndex];
            visible = objectData.indexCount != 0 && objectData.instanceCount != 0 &&
                      !(culling.shadowPass != 0 && objectData.castShadow == 0) &&
                      !(culling.drawCategory != 2 && objectData.twoSided != culling.drawCategory) &&
                      (pushConstants.shaderFilter == 0xffffffff ||
                       objectData.shader == pushConstants.shaderFilter);
        }
    }

    // Mode 6 builds the candidate lists of several clip levels in one pass:
    // shadowPageWork[pageWorkOffset + i] holds level i's matrix and clipLevel.
    // Each object is loaded and transformed to world space once.
    if (pushConstants.mode == 6)
    {
        const float boundsPadding = max(culling.aabbExpansion,
            length(objectData.localAabbMax.xyz - objectData.localAabbMin.xyz) *
            (objectData.instanceCount == 1 ? 0.05 : 0.02));
        float4 worldCorners[8];
        for (uint i = 0; i < 8; ++i)
            worldCorners[i] = mul(float4(lerp(objectData.localAabbMin.xyz - boundsPadding,
                                              objectData.localAabbMax.xyz + boundsPadding,
                                              UNIT_AABB_CORNERS[i]), 1.0), objectData.model);
        for (uint entry = 0; entry < pushConstants.pageWorkCount; ++entry)
        {
            const ShadowPageWork level = shadowPageWork[pushConstants.pageWorkOffset + entry];
            bool levelVisible = visible;
            if (levelVisible && culling.enableFrustumCulling != 0)
            {
                float4 clipPositions[8];
                for (uint i = 0; i < 8; ++i)
                    clipPositions[i] = mul(worldCorners[i], level.viewProjection);
                levelVisible = !outsideFrustum(clipPositions);
            }
            // A single caster (its own batch) smaller than a couple of texels
            // of this level adds nothing visible to its pages: skip it. The
            // test uses the unpadded box, which the CPU's dirty box encloses.
            if (levelVisible && objectData.instanceCount == 1)
            {
                float2 lowest = float2(1.0e30, 1.0e30);
                float2 highest = float2(-1.0e30, -1.0e30);
                for (uint i = 0; i < 8; ++i)
                {
                    const float4 world = mul(float4(lerp(objectData.localAabbMin.xyz, objectData.localAabbMax.xyz,
                                                         UNIT_AABB_CORNERS[i]), 1.0), objectData.model);
                    const float4 clip = mul(world, level.viewProjection);
                    const float2 xy = clip.xy / clip.w;
                    lowest = min(lowest, xy);
                    highest = max(highest, xy);
                }
                const float2 size = highest - lowest;
                levelVisible = max(size.x, size.y) >= SMALL_CASTER_CLIP_EXTENT;
            }
            appendCandidate(levelVisible, objectIndex, level.clipLevel);
        }
        return;
    }

    if (visible && culling.enableFrustumCulling != 0)
    {

    // A larger guard band for singleton draws makes their Hi-Z result robust
    // at shallow angles, while still allowing them to benefit from occlusion.
    const float boundsScale = objectData.instanceCount == 1 ? 0.05 : 0.02;
    const float boundsPadding = max(culling.aabbExpansion,
                                    length(objectData.localAabbMax.xyz - objectData.localAabbMin.xyz) * boundsScale);
    // Virtual-shadow candidate passes supply a per-clip/page matrix through
    // push constants. Its planes are not available in the uniform buffer, so
    // retain the homogeneous-corner test on that path.
    if (culling.shadowPass != 0)
    {
        const float3 localMinimum = objectData.localAabbMin.xyz - boundsPadding;
        const float3 localMaximum = objectData.localAabbMax.xyz + boundsPadding;
        float4 clipPositions[8];
        for (uint i = 0; i < 8; ++i)
        {
            const float3 localPosition = lerp(localMinimum, localMaximum, UNIT_AABB_CORNERS[i]);
            const float4 worldPosition = mul(float4(localPosition, 1.0), objectData.model);
            clipPositions[i] = mul(worldPosition, batchedShadowPages
                ? pageWork.viewProjection : pushConstants.viewProjectionOverride);
        }
        visible = !outsideFrustum(clipPositions);
    }
    else
    {
        visible = !worldAabbOutsideFrustum(objectData, boundsPadding);

        // Only the objects reaching Hi-Z need projected corners.
        if (visible && culling.enableOcclusionCulling != 0 && culling.cameraCut == 0)
        {
            const float3 localMinimum = objectData.localAabbMin.xyz - boundsPadding;
            const float3 localMaximum = objectData.localAabbMax.xyz + boundsPadding;
            float4 clipPositions[8];
            for (uint i = 0; i < 8; ++i)
            {
                const float3 localPosition = lerp(localMinimum, localMaximum, UNIT_AABB_CORNERS[i]);
                const float4 worldPosition = mul(float4(localPosition, 1.0), objectData.model);
                clipPositions[i] = mul(worldPosition, culling.occlusionViewProjection);
            }
            visible = !occlusionTest(clipPositions);
        }
    }
    }

    // mode is a dispatch-wide push constant, hence every active lane enters
    // exactly one compaction routine and its wave operations stay uniform.
    if (pushConstants.mode == 1)
        appendCandidate(visible, objectIndex, pushConstants.candidateLevel);
    else if (pushConstants.mode == 3)
        appendBinnedDraw(visible, objectData);
    else
        appendDraw(visible, objectData, objectIndex,
                   batchedShadowPages ? pageWork.drawSlot : pushConstants.drawSlot,
                   batchedShadowPages && culling.shadowPass != 0 && culling.maxShadowInstances != 0);
}
