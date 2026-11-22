// Rain occlusion map (Passes/RainOcclusionPass): a top-down height map
// around the camera. Every texel stores the height of the highest surface
// above that patch of ground, so a point is out in the rain exactly when no
// geometry lies above it (Common/WetSurface.slang rainExposure).
//
// Built rarely (when the camera leaves its region or the scene changes) by
// rasterising every triangle of the GPU scene straight from the meshlet
// payload, with an atomic max per texel. A 3x3 morphological opening then
// removes occluders narrower than about three texels: string-light cables,
// poles and lamp heads must not leave dry stripes across a wet street.
import Weather.RainOcclusionCommon;

struct GPUSceneInstanceRecord { float4x4 worldMatrix; float4 localBoundsMin; float4 localBoundsMax; uint4 idsAndFlags; float4 displacementBoundsPadding; };
struct GPUSceneMeshRecord { uint4 draw; uint4 lod; uint4 clusters; };
struct GpuMeshlet { uint4 range; float4 bounds; float4 cone; uint4 material; };
// GpuVertex, 32 bytes (Common/MeshletDraw.slang MeshletPackedVertex).
struct PackedVertex { float3 position; uint tangentFrame; uint texCoord; uint texCoord1; uint color; uint materialIndex; };

[[vk::binding(0, 0)]] StructuredBuffer<GPUSceneInstanceRecord> instances;
[[vk::binding(1, 0)]] StructuredBuffer<GPUSceneMeshRecord> meshes;
[[vk::binding(2, 0)]] StructuredBuffer<GpuMeshlet> meshlets;
[[vk::binding(3, 0)]] StructuredBuffer<uint> meshletVertices;
[[vk::binding(4, 0)]] StructuredBuffer<uint> meshletTriangles;
[[vk::binding(5, 0)]] StructuredBuffer<PackedVertex> vertices;
// Final map (also the raster target) and the opening's intermediate.
[[vk::binding(6, 0), vk::image_format("r32ui")]] RWTexture2D<uint> heights;
[[vk::binding(7, 0), vk::image_format("r32ui")]] RWTexture2D<uint> eroded;

// Must match RainOcclusionPass::PushConstants.
struct RainOcclusionParams
{
    float2 origin;     // world XZ of texel (0, 0)'s corner
    float texelSize;   // metres
    uint resolution;   // texels per side
    uint instanceCount;
    uint meshletCount; // global meshlet payload size
    uint2 padding;
};
[[vk::push_constant]] ConstantBuffer<RainOcclusionParams> params;

static const uint InstanceFlagVisible = 1u;
static const uint InstanceFlagFoliage = 2u; // masked leaves let the rain through
// Triangles larger than this many texels are still drawn, one thread each.
static const uint ThreadsPerGroup = 64u;

void writeHeight(int2 texel, float height)
{
    if (all(texel >= 0) && all(texel < int(params.resolution)))
        InterlockedMax(heights[texel], rainOcclusionEncode(height));
}

// A triangle projected onto the map, ready for per-texel coverage tests.
struct MapTriangle
{
    float2 a, b, c;
    float3 heights;
    float inverseArea;
    int2 first;
    int2 last;
};

// Projects a triangle; false when it misses the map or has no area. Thin
// or edge-on triangles (walls, poles) cover no texel centre, so their
// corners (and every triangle's centroid, for sub-texel ones) are written
// directly.
bool setupTriangle(float3 p0, float3 p1, float3 p2, out MapTriangle t)
{
    t = (MapTriangle)0;
    t.a = (p0.xz - params.origin) / params.texelSize;
    t.b = (p1.xz - params.origin) / params.texelSize;
    t.c = (p2.xz - params.origin) / params.texelSize;
    t.heights = float3(p0.y, p1.y, p2.y);
    const float2 lo = min(t.a, min(t.b, t.c));
    const float2 hi = max(t.a, max(t.b, t.c));
    const float size = float(params.resolution);
    if (any(hi < 0.0) || any(lo >= size))
        return false;
    const float area = (t.b.x - t.a.x) * (t.c.y - t.a.y) - (t.b.y - t.a.y) * (t.c.x - t.a.x);
    writeHeight(int2(floor((t.a + t.b + t.c) / 3.0)), (p0.y + p1.y + p2.y) / 3.0);
    if (abs(area) < 1.0e-4)
    {
        writeHeight(int2(floor(t.a)), p0.y);
        writeHeight(int2(floor(t.b)), p1.y);
        writeHeight(int2(floor(t.c)), p2.y);
        return false;
    }
    t.inverseArea = 1.0 / area;
    t.first = int2(max(floor(lo), 0.0));
    t.last = int2(min(ceil(hi), size - 1.0));
    return true;
}

void rasterTexel(MapTriangle t, int2 texel)
{
    const float2 p = float2(texel) + 0.5;
    const float w0 = ((t.b.x - p.x) * (t.c.y - p.y) - (t.b.y - p.y) * (t.c.x - p.x)) * t.inverseArea;
    const float w1 = ((t.c.x - p.x) * (t.a.y - p.y) - (t.c.y - p.y) * (t.a.x - p.x)) * t.inverseArea;
    const float w2 = 1.0 - w0 - w1;
    if (w0 < -1.0e-3 || w1 < -1.0e-3 || w2 < -1.0e-3)
        return;
    InterlockedMax(heights[texel], rainOcclusionEncode(dot(float3(w0, w1, w2), t.heights)));
}

[numthreads(8, 8, 1)]
[shader("compute")]
void clearMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= params.resolution))
        return;
    heights[id.xy] = 0u;
    eroded[id.xy] = 0u;
}

// One workgroup per GPU-scene instance and meshlet slice (groupId.z): a
// large object spreads its meshlets over RasterSlices groups instead of one
// group walking them all. Lanes share each meshlet's triangles.
static const uint RasterSlices = 32u; // RainOcclusionPass RasterSlices
// Triangles covering more texels than this are rasterised by the whole group.
static const int SmallTriangleTexels = 48;
groupshared MapTriangle largeTriangles[64];
groupshared uint largeCount;
[numthreads(64, 1, 1)]
[shader("compute")]
void rasterMain(uint3 groupId : SV_GroupID, uint3 threadId : SV_GroupThreadID)
{
    const uint instanceId = groupId.y * 32768u + groupId.x;
    if (instanceId >= params.instanceCount)
        return;
    const GPUSceneInstanceRecord instance = instances[instanceId];
    const uint flags = instance.idsAndFlags.w;
    if ((flags & InstanceFlagVisible) == 0u || (flags & InstanceFlagFoliage) != 0u)
        return;
    const float4x4 world = instance.worldMatrix;
    // Conservative world XZ bounds of the instance against the map.
    const float3 localCenter = (instance.localBoundsMin.xyz + instance.localBoundsMax.xyz) * 0.5;
    const float3 localExtent = (instance.localBoundsMax.xyz - instance.localBoundsMin.xyz) * 0.5;
    const float3 worldCenter = mul(float4(localCenter, 1.0), world).xyz;
    const float3 worldExtent = abs(mul(float4(localExtent.x, 0.0, 0.0, 0.0), world).xyz) +
                               abs(mul(float4(0.0, localExtent.y, 0.0, 0.0), world).xyz) +
                               abs(mul(float4(0.0, 0.0, localExtent.z, 0.0), world).xyz);
    const float extent = float(params.resolution) * params.texelSize;
    if (any(worldCenter.xz + worldExtent.xz < params.origin) ||
        any(worldCenter.xz - worldExtent.xz > params.origin + extent))
        return;

    // Full-detail meshlets only; automatic LOD levels would add nothing.
    const GPUSceneMeshRecord mesh = meshes[instance.idsAndFlags.x];
    const uint firstMeshlet = mesh.lod.y;
    const uint meshletCount = mesh.lod.z;
    [loop] for (uint local = groupId.z; local < meshletCount; local += RasterSlices)
    {
        const uint meshletId = firstMeshlet + local;
        if (meshletId >= params.meshletCount)
            break;
        const GpuMeshlet meshlet = meshlets[meshletId];
        // Small triangles: one lane each. Large ones (ground, roofs) would
        // keep a single lane busy for thousands of texels while the rest of
        // the group idles, so the whole group shares their texels.
        [loop] for (uint chunk = 0u; chunk < meshlet.range.w; chunk += ThreadsPerGroup)
        {
            if (threadId.x == 0u)
                largeCount = 0u;
            GroupMemoryBarrierWithGroupSync();
            const uint triangle = chunk + threadId.x;
            MapTriangle t;
            if (triangle < meshlet.range.w)
            {
                const uint packed = meshletTriangles[meshlet.range.z + triangle];
                float3 corners[3];
                [unroll] for (uint corner = 0u; corner < 3u; ++corner)
                {
                    const uint vertex = meshletVertices[meshlet.range.x + ((packed >> (8u * corner)) & 0xffu)];
                    corners[corner] = mul(float4(vertices[vertex].position, 1.0), world).xyz;
                }
                if (setupTriangle(corners[0], corners[1], corners[2], t))
                {
                    const int2 span = t.last - t.first + 1;
                    if (span.x * span.y <= SmallTriangleTexels)
                    {
                        [loop] for (int y = t.first.y; y <= t.last.y; ++y)
                            [loop] for (int x = t.first.x; x <= t.last.x; ++x)
                                rasterTexel(t, int2(x, y));
                    }
                    else
                    {
                        uint slot;
                        InterlockedAdd(largeCount, 1u, slot);
                        largeTriangles[slot] = t;
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
            [loop] for (uint index = 0u; index < largeCount; ++index)
            {
                const MapTriangle large = largeTriangles[index];
                const int2 span = large.last - large.first + 1;
                const uint texels = uint(span.x * span.y);
                [loop] for (uint texel = threadId.x; texel < texels; texel += ThreadsPerGroup)
                    rasterTexel(large, large.first + int2(int(texel % uint(span.x)), int(texel / uint(span.x))));
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
}

// Opening, part 1: 3x3 minimum (heights -> eroded). An empty texel (0) is
// open sky and wins, so features narrower than three texels vanish.
[numthreads(8, 8, 1)]
[shader("compute")]
void erodeMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= params.resolution))
        return;
    uint value = 0xffffffffu;
    [unroll] for (int y = -1; y <= 1; ++y)
        [unroll] for (int x = -1; x <= 1; ++x)
        {
            const int2 texel = clamp(int2(id.xy) + int2(x, y), 0, int(params.resolution) - 1);
            value = min(value, heights[texel]);
        }
    eroded[id.xy] = value;
}

// Opening, part 2: 3x3 maximum (eroded -> heights) restores the extent of
// everything that survived the erosion.
[numthreads(8, 8, 1)]
[shader("compute")]
void dilateMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= params.resolution))
        return;
    uint value = 0u;
    [unroll] for (int y = -1; y <= 1; ++y)
        [unroll] for (int x = -1; x <= 1; ++x)
        {
            const int2 texel = clamp(int2(id.xy) + int2(x, y), 0, int(params.resolution) - 1);
            value = max(value, eroded[texel]);
        }
    heights[id.xy] = value;
}
