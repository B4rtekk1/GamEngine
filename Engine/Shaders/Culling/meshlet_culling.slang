// Fine-grained visibility is instance-relative: GpuMeshlet bounds and cones
// are in mesh local space, while the camera and frustum planes are world space.

struct GpuMeshlet { uint4 range; float4 bounds; float4 cone; uint4 material; };
struct GPUSceneInstanceRecord { float4x4 worldMatrix; float4 localBoundsMin; float4 localBoundsMax; uint4 idsAndFlags; float4 displacementBoundsPadding; };
struct GPUSceneMeshRecord { uint4 draw; uint4 lod; uint4 clusters; }; // clusters: first, root, count, LOD chain + 1
// Automatic LOD nodes (MeshLod.h) reuse this record: cone.x is the level's
// mesh-space geometric error, cone.z the chain length (asuint, first node
// only) and range.zw the level's meshlets.
struct GpuMeshletCluster { float4 bounds; float4 cone; uint4 range; };
// meshletId packs the first meshlet in its low 24 bits and the length of a
// run of adjacent meshlets, minus one, in the high 8 bits.
struct VisibleMeshlet { uint instanceId; uint meshletId; };
static const uint VisibleMeshletRunShift = 24u;
static const uint VisibleMeshletIdMask = (1u << VisibleMeshletRunShift) - 1u;
static const uint VisibleMeshletMaxRun = 256u;
struct MeshletCullUniforms { float4x4 viewProjection; float4x4 occlusionViewProjection; float3 cameraPosition; uint meshletCount; float4 frustumPlanes[6]; float viewportWidth; float viewportHeight; float depthBias; uint hiZMipCount; uint enableOcclusionCulling; uint cameraCut; uint excludeFoliagePipeline; float lodErrorPixels; };

[[vk::binding(0, 0)]] StructuredBuffer<GpuMeshlet> meshlets;
[[vk::binding(1, 0)]] StructuredBuffer<GPUSceneInstanceRecord> instances;
[[vk::binding(2, 0)]] StructuredBuffer<GPUSceneMeshRecord> meshes;
[[vk::binding(3, 0)]] StructuredBuffer<uint> visibleInstances;
[[vk::binding(4, 0)]] StructuredBuffer<uint> visibleInstanceCount;
[[vk::binding(5, 0)]] RWStructuredBuffer<VisibleMeshlet> visibleMeshlets;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> visibleCount;
[[vk::binding(7, 0)]] ConstantBuffer<MeshletCullUniforms> culling;
[[vk::binding(8, 0)]] Sampler2D hiZTexture;
[[vk::binding(9, 0)]] StructuredBuffer<GpuMeshletCluster> clusters;

// One workgroup owns one coarse-visible instance.  Cache its basis-vector
// lengths once; every meshlet in the group uses the same world transform.
groupshared float4 instanceScale;
groupshared uint clusterVisible;
// Hierarchy nodes below the root are tested once per instance, not once per
// meshlet: sections are split to ~32 meshlets, so the root is usually a leaf
// or the parent of a few leaves, and every meshlet of a leaf used to repeat
// the same frustum, cone and Hi-Z test (the root's included).
static const uint HierarchyRootIsLeaf = 0u;
static const uint HierarchyLeafChildren = 1u; // leaves = the root's children
static const uint HierarchyDeep = 2u;         // descend per meshlet
static const uint MaxLeafChildren = 8u;       // build_meshlet_cluster_hierarchy maxChildren
groupshared uint hierarchyMode;
groupshared uint leafCount;
groupshared uint leafVisibleBits;
groupshared uint leafFirstMeshlet[MaxLeafChildren];
// Meshlet range drawn for this instance: the section's full-detail meshlets
// or one of its automatic LOD levels.
groupshared uint drawFirstMeshlet;
groupshared uint drawMeshletCount;
groupshared uint drawLodLevel;
static const uint MaxLodLevels = 16u; // MeshLod.cpp MaxLodLevels

bool rangeContains(uint first, uint count, uint value) {
    return value >= first && value - first < count;
}

bool outsideFrustum(float3 center, float radius) {
    for (uint plane = 0; plane < 6; ++plane)
        if (dot(culling.frustumPlanes[plane].xyz, center) + culling.frustumPlanes[plane].w < -radius) return true;
    return false;
}

// Conservative projected sphere rectangle. The near-facing sphere point is
// used for depth; objects crossing the near plane remain visible.
bool sphereOccluded(float3 center, float radius) {
    if (culling.enableOcclusionCulling == 0u || culling.cameraCut != 0u || culling.hiZMipCount == 0u)
        return false;
    const float4 clip = mul(float4(center, 1.0), culling.occlusionViewProjection);
    if (clip.w <= radius || clip.z <= 0.0) return false;
    const float2 ndc = clip.xy / clip.w;
    // Scale by the projection's per-axis focal length: radius / w alone is
    // smaller than the projected sphere whenever the FOV is below 90 degrees.
    const float4x4 m = culling.occlusionViewProjection;
    const float2 focal = float2(length(float3(m[0].x, m[1].x, m[2].x)),
                                length(float3(m[0].y, m[1].y, m[2].y)));
    const float2 radiusNdc = radius * focal / max(clip.w - radius, 1.0e-4);
    // A sphere crossing the previous viewport edge has no complete depth
    // coverage there, even when it enters the current view after a turn.
    if (any(ndc - radiusNdc < -1.0) || any(ndc + radiusNdc > 1.0) ||
        clip.z + radius > clip.w) return false;
    // The projection already flips Y for Vulkan; NDC maps to UV directly.
    const float2 minimumUv = saturate((ndc - radiusNdc) * 0.5 + 0.5);
    const float2 maximumUv = saturate((ndc + radiusNdc) * 0.5 + 0.5);
    const float extent = max(maximumUv.x - minimumUv.x, maximumUv.y - minimumUv.y) *
                         max(culling.viewportWidth, culling.viewportHeight);
    const uint mip = uint(clamp(ceil(log2(max(extent, 1.0))), 0.0, float(culling.hiZMipCount - 1u)));
    uint width, height, mipCount;
    hiZTexture.GetDimensions(mip, width, height, mipCount);
    const int2 size = int2(width, height);
    const int2 lo = clamp(int2(floor(minimumUv * float2(size))), int2(0), size - 1);
    const int2 hi = clamp(int2(floor(maximumUv * float2(size))), int2(0), size - 1);
    float depth = hiZTexture.Load(int3(lo, int(mip))).r;
    depth = max(depth, hiZTexture.Load(int3(hi.x, lo.y, int(mip))).r);
    depth = max(depth, hiZTexture.Load(int3(lo.x, hi.y, int(mip))).r);
    depth = max(depth, hiZTexture.Load(int3(hi, int(mip))).r);
    const float nearestDepth = max(0.0, (clip.z - radius) / clip.w);
    return nearestDepth > depth + culling.depthBias;
}

bool sphereTooSmall(float3 center, float radius) {
    const float4 clip = mul(float4(center, 1.0), culling.viewProjection);
    if (clip.w <= radius || clip.z <= 0.0) return false;
    // Do not descend into a hierarchy node that cannot cover a pixel.  The
    // threshold deliberately remains below one pixel to avoid visible LOD
    // popping while still pruning distant Megascans aggressively.
    const float projectedRadius = radius / max(clip.w - radius, 1.0e-4) *
                                  0.5 * max(culling.viewportWidth, culling.viewportHeight);
    return projectedRadius < 0.5;
}

// `cone.w` is the cosine of the normal cone's half angle. The view direction
// differs across the bounding sphere by up to asin(radius / distance), so a
// test using only the centre direction rejects visible geometry near the
// camera. Every point faces away only beyond 90 degrees plus both angles.
bool worldConeVisible(float3 axis, float cosCone, float3 center, float radius) {
    if (cosCone < -1.0) return true;
    const float3 toCamera = culling.cameraPosition - center;
    const float distance = length(toCamera);
    if (distance <= radius) return true;
    const float sinCone = sqrt(saturate(1.0 - cosCone * cosCone));
    const float sinView = radius / distance;
    const float cosView = sqrt(saturate(1.0 - sinView * sinView));
    // cos(cone + view) <= 0: no direction sees only back faces.
    if (cosCone * cosView - sinCone * sinView <= 0.0) return true;
    return dot(axis, toCamera / distance) > -(sinCone * cosView + cosCone * sinView);
}

// Cones are baked in mesh space; only a uniform scale preserves their angle.
bool coneVisible(float4 cone, float4x4 world, float3 center, float radius, bool uniformScale) {
    if (cone.w < -1.0 || !uniformScale) return true;
    return worldConeVisible(normalize(mul(float4(cone.xyz, 0.0), world).xyz), cone.w, center, radius);
}

// Frustum, then the ALU-only cone, then the Hi-Z texture reads.
bool nodeVisible(GpuMeshletCluster node, GPUSceneInstanceRecord instance, bool uniformScale) {
    const float3 center = mul(float4(node.bounds.xyz, 1.0), instance.worldMatrix).xyz;
    const float radius = (node.bounds.w + instance.displacementBoundsPadding.x) * instanceScale.w;
    return !outsideFrustum(center, radius) &&
           (((instance.idsAndFlags.w & 10u) != 0u) ||
            coneVisible(node.cone, instance.worldMatrix, center, radius, uniformScale)) &&
           !sphereOccluded(center, radius);
}

// Coarsest automatic LOD level whose projected error stays below the
// configured pixel threshold. Errors grow monotonically along the chain, so
// the walk stops at the first level that would be visible. The distance is
// measured to the nearest point of the section's bounding sphere, which is
// conservative for every meshlet of every level (LOD vertices are a subset of
// the section's vertices). A camera inside the sphere always gets full detail.
uint selectLod(GPUSceneMeshRecord mesh, GPUSceneInstanceRecord instance, GpuMeshletCluster root,
               out uint firstMeshlet, out uint meshletCount) {
    firstMeshlet = mesh.lod.y;
    meshletCount = mesh.lod.z;
    if (culling.lodErrorPixels <= 0.0 || mesh.clusters.w == 0u) return 0u;
    const float3 center = mul(float4(root.bounds.xyz, 1.0), instance.worldMatrix).xyz;
    const float radius = (root.bounds.w + instance.displacementBoundsPadding.x) * instanceScale.w;
    const float distance = length(center - culling.cameraPosition) - radius;
    if (distance <= 1.0e-3) return 0u;
    const float4x4 m = culling.viewProjection;
    const float2 focal = float2(length(float3(m[0].x, m[1].x, m[2].x)),
                                length(float3(m[0].y, m[1].y, m[2].y)));
    const float pixelsPerUnit = max(focal.x * culling.viewportWidth, focal.y * culling.viewportHeight) * 0.5 *
                                instanceScale.w / distance;
    const uint firstNode = mesh.clusters.w - 1u;
    const uint levels = min(asuint(clusters[firstNode].cone.z), MaxLodLevels);
    uint selected = 0u;
    [loop] for (uint level = 0u; level < levels; ++level) {
        const GpuMeshletCluster node = clusters[firstNode + level];
        if (node.cone.x * pixelsPerUnit > culling.lodErrorPixels || node.range.w == 0u) break;
        firstMeshlet = node.range.z;
        meshletCount = node.range.w;
        selected = level + 1u;
    }
    return selected;
}

// Descend only through the branch that owns meshletId. Child and descendant
// ranges are contiguous in the baked hierarchy, therefore this work is
// bounded by hierarchy depth rather than meshlet count. Every visited node is
// a coarse frustum/cone/Hi-Z rejection opportunity before fine culling.
bool clusterPathVisible(GPUSceneMeshRecord mesh, uint meshletId,
                        GPUSceneInstanceRecord instance, bool uniformScale) {
    if (mesh.clusters.z == 0u || !rangeContains(mesh.lod.y, mesh.lod.z, meshletId)) return true;

    uint nodeId = mesh.clusters.y;
    [loop] for (uint depth = 0u; depth < 32u; ++depth) {
        const GpuMeshletCluster node = clusters[nodeId];
        // The workgroup already tested the root.
        if (depth != 0u && !nodeVisible(node, instance, uniformScale)) return false;
        if (node.range.y == 0u) return true;

        uint childId = 0xffffffffu;
        [unroll] for (uint child = 0u; child < 8u; ++child) {
            if (child >= node.range.y) break;
            const uint candidateId = node.range.x + child;
            const GpuMeshletCluster candidate = clusters[candidateId];
            if (rangeContains(candidate.range.z, candidate.range.w, meshletId)) {
                childId = candidateId;
                break;
            }
        }
        // CPU upload validates the hierarchy. Retaining a candidate on an
        // invalid branch is conservative and avoids a false reject on corrupt
        // streamed data.
        if (childId == 0xffffffffu) return true;
        nodeId = childId;
    }
    return true;
}

[numthreads(64, 1, 1)]
[shader("compute")]
void main(uint3 groupId : SV_GroupID, uint3 threadId : SV_GroupThreadID) {
    // Rows of 32768 groups (InstanceRow in meshlet_build_dispatch.slang).
    const uint visibleIndex = groupId.y * 32768u + groupId.x;
    if (visibleIndex >= visibleInstanceCount[0]) return;
    const uint instanceId = visibleInstances[visibleIndex];
    const GPUSceneInstanceRecord instance = instances[instanceId];
    // Bit 1 marks foliage-pipeline instances; their indexed stream draws them.
    if (culling.excludeFoliagePipeline != 0u && (instance.idsAndFlags.w & 2u) != 0u) return;
    const GPUSceneMeshRecord mesh = meshes[instance.idsAndFlags.x];

    if (threadId.x == 0) {
        const float3 axisX = mul(float4(1.0, 0.0, 0.0, 0.0), instance.worldMatrix).xyz;
        const float3 axisY = mul(float4(0.0, 1.0, 0.0, 0.0), instance.worldMatrix).xyz;
        const float3 axisZ = mul(float4(0.0, 0.0, 1.0, 0.0), instance.worldMatrix).xyz;
        const float scaleX = length(axisX), scaleY = length(axisY), scaleZ = length(axisZ);
        instanceScale = float4(scaleX, scaleY, scaleZ, max(scaleX, max(scaleY, scaleZ)));
    }
    GroupMemoryBarrierWithGroupSync();

    // Test the hierarchy root once before expanding. Fine culling descends
    // through the remaining branch for each candidate meshlet below.
    // A cone cutoff is not invariant under non-uniform scale. Skipping
    // the optional backface test in that case is conservative.
    const bool uniformScale = abs(instanceScale.x - instanceScale.y) < 1.0e-5 &&
                              abs(instanceScale.x - instanceScale.z) < 1.0e-5 &&
                              instance.displacementBoundsPadding.x <= 1.0e-6;
    const bool sectionHasHierarchy = mesh.clusters.z != 0u && mesh.lod.z != 0u;
    if (threadId.x == 0) {
        clusterVisible = 1u;
        hierarchyMode = HierarchyRootIsLeaf;
        leafCount = 0u;
        leafVisibleBits = 0u;
        drawFirstMeshlet = mesh.lod.y;
        drawMeshletCount = mesh.lod.z;
        drawLodLevel = 0u;
        if (sectionHasHierarchy) {
            const GpuMeshletCluster root = clusters[mesh.clusters.y];
            clusterVisible = nodeVisible(root, instance, uniformScale) ? 1u : 0u;
            uint lodFirst, lodCount;
            drawLodLevel = clusterVisible != 0u ? selectLod(mesh, instance, root, lodFirst, lodCount) : 0u;
            if (drawLodLevel != 0u) {
                drawFirstMeshlet = lodFirst;
                drawMeshletCount = lodCount;
            }
            // A coarse level is small and has no hierarchy of its own: its
            // meshlets go straight to fine culling below.
            if (drawLodLevel == 0u && root.range.y != 0u) {
                hierarchyMode = HierarchyDeep;
                if (root.range.y <= MaxLeafChildren && clusters[root.range.x].range.y == 0u) {
                    hierarchyMode = HierarchyLeafChildren;
                    leafCount = root.range.y;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (clusterVisible == 0u) return;
    const bool hasHierarchy = sectionHasHierarchy && drawLodLevel == 0u;
    const uint firstDrawMeshlet = drawFirstMeshlet;
    const uint drawCount = drawMeshletCount;
    if (hierarchyMode == HierarchyLeafChildren) {
        // One lane per leaf. Siblings are contiguous and, like their
        // meshlet ranges, in meshlet order.
        if (threadId.x < leafCount) {
            const GpuMeshletCluster root = clusters[mesh.clusters.y];
            const GpuMeshletCluster leaf = clusters[root.range.x + threadId.x];
            leafFirstMeshlet[threadId.x] = leaf.range.z;
            // A sibling that is not a leaf keeps its subtree conservatively.
            if (leaf.range.y != 0u || nodeVisible(leaf, instance, uniformScale))
                InterlockedOr(leafVisibleBits, 1u << threadId.x);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    uint capacity, stride;
    visibleMeshlets.GetDimensions(capacity, stride);

    // Use rounds rather than a lane-strided loop so every active lane enters
    // each wave operation, including the final partial round.
    const uint meshletRounds = (drawCount + 63u) / 64u;
    for (uint round = 0; round < meshletRounds; ++round) {
        const uint localMeshlet = round * 64u + threadId.x;
        const uint meshletId = firstDrawMeshlet + localMeshlet;
        bool visible = localMeshlet < drawCount && meshletId < culling.meshletCount;
        GpuMeshlet meshlet = (GpuMeshlet)0;
        float3 worldCenter = 0.0;

        if (visible && hasHierarchy) {
            if (hierarchyMode == HierarchyLeafChildren) {
                uint leaf = 0u;
                for (uint candidate = 1u; candidate < leafCount; ++candidate)
                    if (leafFirstMeshlet[candidate] <= meshletId) leaf = candidate;
                visible = (leafVisibleBits & (1u << leaf)) != 0u;
            } else if (hierarchyMode == HierarchyDeep) {
                visible = clusterPathVisible(mesh, meshletId, instance, uniformScale);
            }
        }
        if (visible) {
            meshlet = meshlets[meshletId];
            worldCenter = mul(float4(meshlet.bounds.xyz, 1.0), instance.worldMatrix).xyz;
            const float radius = (meshlet.bounds.w + instance.displacementBoundsPadding.x) * instanceScale.w;
            visible = !outsideFrustum(worldCenter, radius) &&
                      ((instance.idsAndFlags.w & 10u) != 0u ||
                       coneVisible(meshlet.cone, instance.worldMatrix, worldCenter, radius, uniformScale)) &&
                      !sphereOccluded(worldCenter, radius);
        }

        // Merge runs of consecutive visible meshlets whose triangles are also
        // contiguous in the index heap (material.y is a meshlet's first
        // index there): one indexed draw then covers the run.
        // A cluster-culled scene otherwise emits one tiny draw per meshlet,
        // and the front end spends more time on those than culling saves.
        const uint lane = WaveGetLaneIndex();
        const uint previousLane = max(lane, 1u) - 1u;
        const uint indexEnd = meshlet.material.y + meshlet.range.w * 3u;
        const bool previousVisible = WaveReadLaneAt(visible, previousLane);
        const uint previousMeshletId = WaveReadLaneAt(meshletId, previousLane);
        const uint previousIndexEnd = WaveReadLaneAt(indexEnd, previousLane);
        const bool continuesRun = visible && lane != 0u && previousVisible &&
                                  previousMeshletId + 1u == meshletId &&
                                  previousIndexEnd == meshlet.material.y &&
                                  culling.meshletCount <= VisibleMeshletIdMask;
        const bool runStart = visible && !continuesRun;
        const uint4 breaks = WaveActiveBallot(!continuesRun);
        // First run break after this lane; the workgroup bounds waves to 64 lanes.
        const uint nextLane = lane + 1u;
        const uint lowBreaks = nextLane >= 32u ? 0u : breaks.x & ~((1u << nextLane) - 1u);
        const uint highBreaks = nextLane <= 32u ? breaks.y
                              : nextLane >= 64u ? 0u
                                                : breaks.y & ~((1u << (nextLane - 32u)) - 1u);
        const uint runEnd = lowBreaks != 0u ? firstbitlow(lowBreaks)
                          : highBreaks != 0u ? 32u + firstbitlow(highBreaks)
                                             : WaveGetLaneCount();
        const uint runLength = min(runEnd - lane, VisibleMeshletMaxRun);

        // Reserve one contiguous range per wave, rather than one atomic per
        // visible run. All lanes execute the wave operations uniformly.
        const uint visibleInWave = WaveActiveCountBits(runStart);
        uint waveBase = 0;
        if (WaveIsFirstLane() && visibleInWave != 0)
            InterlockedAdd(visibleCount[0], visibleInWave, waveBase);
        waveBase = WaveReadLaneFirst(waveBase);
        if (runStart) {
            const uint destination = waveBase + WavePrefixCountBits(runStart);
            if (destination < capacity)
                visibleMeshlets[destination] =
                    VisibleMeshlet(instanceId, meshletId | ((runLength - 1u) << VisibleMeshletRunShift));
        }
    }
}
