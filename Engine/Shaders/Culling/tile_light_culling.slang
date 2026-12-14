// Per-tile local light lists bounded by the depth buffer (Forward+). After
// the depth prepass, each 16x16 pixel tile takes the view-space box between
// its nearest and farthest opaque depth and keeps the lights whose range
// sphere reaches that box. A log-depth cluster spans a whole depth slice of
// a 64-pixel tile, so most of its lights could not reach any of its pixels;
// forward shading walked them all. Unordered lists: forward shading does
// not depend on the order.
import Common.SceneData;

[[vk::binding(0, 0)]] Sampler2D depthTexture;
[[vk::binding(1, 0)]] ConstantBuffer<RendererFrameData> frame;
[[vk::binding(2, 0)]] StructuredBuffer<LocalLightData> localLights;
// Per tile, TileLightStride entries: the count, then the light indices.
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> tileLights;

groupshared uint tileMinDepth;
groupshared uint tileMaxDepth;
groupshared uint tileCount;
// 2.5D culling: one bit per depth slice between the tile's near and far
// depth that holds at least one of its pixels. A tile across a depth
// discontinuity (a lamp post in front of a far facade) spans a long empty
// gap, and the lights of that gap reach none of its pixels.
groupshared uint tileDepthMask;
groupshared uint tileList[MaxTileLights];

float3 viewPositionAt(float2 uv, float depth)
{
    const float4 position = mul(float4(uv * 2.0 - 1.0, depth, 1.0), frame.inverseProjection);
    return position.xyz / position.w;
}

static const uint DepthSlices = 32u;

uint depthSlice(float distance, float nearDistance, float slicesPerMetre)
{
    return uint(clamp((distance - nearDistance) * slicesPerMetre, 0.0, float(DepthSlices - 1u)));
}

// Distance past which the light's irradiance stays under LocalLightCutoff
// with the attenuation every shading path uses,
//   intensity * (1 - d/R)^2 / max(d^2, LocalLightSourceRadiusSquared),
// so shading would skip it anyway (n.l, shadow, profile and cone only lower it).
float effectiveLightRadius(float range, float intensity)
{
    if (intensity <= 0.0)
        return 0.0;
    const float rootIntensity = sqrt(intensity);
    const float rootCutoff = sqrt(LocalLightCutoff);
    const float outside = rootIntensity / (rootIntensity / range + rootCutoff);
    const float sourceRadius = sqrt(LocalLightSourceRadiusSquared);
    if (outside >= sourceRadius)
        return min(outside, range);
    return max(range * (1.0 - sourceRadius * rootCutoff / rootIntensity), 0.0);
}

// Sphere-cone test (W. Wronski): true when the tile's bounding sphere lies
// wholly outside the spot's cone. `axis` is the beam direction in view space.
bool outsideSpotCone(float3 apex, float3 axis, float outerCos, float range, float3 centre, float radius)
{
    axis = normalize(axis);
    const float3 toCentre = centre - apex;
    const float lengthSquared = dot(toCentre, toCentre);
    const float alongAxis = dot(toCentre, axis);
    const float sine = sqrt(saturate(1.0 - outerCos * outerCos));
    const float closest = outerCos * sqrt(max(lengthSquared - alongAxis * alongAxis, 0.0)) - alongAxis * sine;
    return closest > radius || alongAxis > radius + range || alongAxis < -radius;
}

[numthreads(TileLightPixelSize, TileLightPixelSize, 1)]
[shader("compute")]
void main(uint3 groupId : SV_GroupID, uint3 threadId : SV_GroupThreadID, uint groupIndex : SV_GroupIndex)
{
    if (groupIndex == 0u)
    {
        tileMinDepth = 0x7f7fffffu;
        tileMaxDepth = 0u;
        tileCount = 0u;
        tileDepthMask = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint width, height;
    depthTexture.GetDimensions(width, height);
    const int2 pixel = int2(groupId.xy * TileLightPixelSize + threadId.xy);
    float depth = 1.0;
    if (pixel.x < int(width) && pixel.y < int(height))
    {
        // Positive floats order like their bit patterns.
        depth = depthTexture.Load(int3(pixel, 0)).x;
        if (depth < 0.999999)
        {
            InterlockedMin(tileMinDepth, asuint(depth));
            InterlockedMax(tileMaxDepth, asuint(depth));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    const uint tilesX = (width + TileLightPixelSize - 1u) / TileLightPixelSize;
    const uint tileBase = (groupId.y * tilesX + groupId.x) * TileLightStride;
    if (tileMinDepth > tileMaxDepth)
    {
        // Sky only: nothing is shaded here.
        if (groupIndex == 0u)
            tileLights[tileBase] = 0u;
        return;
    }

    // View-space box of the tile's pixels between its depth bounds.
    const float2 uvMin = float2(groupId.xy * TileLightPixelSize) / float2(width, height);
    const float2 uvMax = min(float2((groupId.xy + 1u) * TileLightPixelSize) / float2(width, height), 1.0);
    const float nearDepth = asfloat(tileMinDepth);
    const float farDepth = asfloat(tileMaxDepth);
    float3 boxMin = 1e30;
    float3 boxMax = -1e30;
    [unroll] for (uint corner = 0u; corner < 8u; ++corner)
    {
        const float2 uv = float2((corner & 1u) != 0u ? uvMax.x : uvMin.x, (corner & 2u) != 0u ? uvMax.y : uvMin.y);
        const float3 position = viewPositionAt(uv, (corner & 4u) != 0u ? farDepth : nearDepth);
        boxMin = min(boxMin, position);
        boxMax = max(boxMax, position);
    }
    // Depth is planar, so every near corner has the same view z.
    const float nearDistance = -boxMax.z;
    const float slicesPerMetre = float(DepthSlices) / max(-boxMin.z - nearDistance, 1e-4);
    if (depth < 0.999999)
    {
        const float distance = -viewPositionAt((float2(pixel) + 0.5) / float2(width, height), depth).z;
        InterlockedOr(tileDepthMask, 1u << depthSlice(distance, nearDistance, slicesPerMetre));
    }
    GroupMemoryBarrierWithGroupSync();
    const uint depthMask = tileDepthMask;
    // Bounding sphere of the box, for the spot cone test.
    const float3 tileCentre = 0.5 * (boxMin + boxMax);
    const float tileRadius = 0.5 * length(boxMax - boxMin);

    for (uint lightIndex = groupIndex; lightIndex < frame.localLightCount;
         lightIndex += TileLightPixelSize * TileLightPixelSize)
    {
        const LocalLightData light = localLights[lightIndex];
        const float3 center = mul(float4(light.positionRange.xyz, 1.0), frame.view).xyz;
        const float reach = effectiveLightRadius(light.positionRange.w, light.colorIntensity.w);
        const float3 offset = clamp(center, boxMin, boxMax) - center;
        if (dot(offset, offset) >= reach * reach)
            continue;
        const uint first = depthSlice(-center.z - reach, nearDistance, slicesPerMetre);
        const uint last = depthSlice(-center.z + reach, nearDistance, slicesPerMetre);
        const uint lightMask = (0xffffffffu >> (31u - last)) & (0xffffffffu << first);
        if ((lightMask & depthMask) == 0u)
            continue;
        if (light.parameters.y > 1.5 &&
            outsideSpotCone(center, mul(float4(light.directionOuterCos.xyz, 0.0), frame.view).xyz,
                            light.directionOuterCos.w, reach, tileCentre, tileRadius))
            continue;
        uint slot;
        InterlockedAdd(tileCount, 1u, slot);
        if (slot < MaxTileLights)
            tileList[slot] = lightIndex;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint count = min(tileCount, MaxTileLights);
    for (uint entry = groupIndex; entry < count; entry += TileLightPixelSize * TileLightPixelSize)
        tileLights[tileBase + 1u + entry] = tileList[entry];
    if (groupIndex == 0u)
        tileLights[tileBase] = count;
}
