// Volumetric fog, step 1: density and in-scattered light per froxel.
//
// Each froxel is evaluated at one point, jittered in depth every frame, and
// blended with its reprojected history, so a single sample per froxel
// converges to the integral over the cell. Light comes from:
//  - the sun, through the directional virtual shadow map (one tap);
//  - every local light in range, culled once per 4x4x4 group, with
//    forward shading's falloff, profile and spot cone;
//  - the sky irradiance, as isotropic ambient.
// Output: rgb in-scattered radiance times the scattering coefficient,
// a extinction (1/m).
import Common.SceneData;
import Common.ShadowSampling;
import Common.VolumetricFog;

[[vk::binding(1, 0)]] ConstantBuffer<RendererFrameData> frame;
[[vk::binding(0, 0)]] Sampler2DShadow shadowMap;
[[vk::binding(9, 0)]] Sampler2D shadowDepthMap;
[[vk::binding(17, 0)]] Sampler2DShadow linearShadowMap;
[[vk::binding(4, 0)]] StructuredBuffer<uint4> shadowPageTable;
[[vk::binding(10, 0)]] SamplerCube irradianceMap;
[[vk::binding(24, 0)]] StructuredBuffer<LocalLightData> localLights;

[[vk::binding(0, 1), vk::image_format("rgba16f")]] RWTexture3D<float4> scattering;
[[vk::binding(1, 1)]] Sampler3D history;

// Smooth 3D value noise for drifting density variation.
float fogHash(float3 p)
{
    p = frac(p * 0.3183099 + 0.1);
    p *= 17.0;
    return frac(p.x * p.y * p.z * (p.x + p.y + p.z));
}

float fogValueNoise(float3 p)
{
    const float3 cell = floor(p);
    const float3 f = frac(p);
    const float3 u = f * f * (3.0 - 2.0 * f);
    return lerp(lerp(lerp(fogHash(cell), fogHash(cell + float3(1, 0, 0)), u.x),
                     lerp(fogHash(cell + float3(0, 1, 0)), fogHash(cell + float3(1, 1, 0)), u.x), u.y),
                lerp(lerp(fogHash(cell + float3(0, 0, 1)), fogHash(cell + float3(1, 0, 1)), u.x),
                     lerp(fogHash(cell + float3(0, 1, 1)), fogHash(cell + float3(1, 1, 1)), u.x), u.y),
                u.z);
}

// Local lights whose range reaches the box around the group's 64 samples, one
// bit per light. The light clusters span 64x64 pixels and a whole log-depth
// slice, so most entries of a cluster's list miss any one froxel; testing
// every light once per group (64 lanes share them) is cheaper than walking
// the list in each of its froxels.
static const uint MaxGroupLights = 1024u;
static const uint GroupLightWords = MaxGroupLights / 32u;
groupshared uint groupLights[GroupLightWords];

void cullGroupLights(uint3 groupId, uint groupIndex, uint lightCount)
{
    const float3 size = float3(fogParams.size.xyz);
    const float3 first = float3(groupId * 4u);
    const float2 uvMin = (first.xy + 0.5) / size.xy;
    const float2 uvMax = (first.xy + 3.5) / size.xy;
    const float nearDepth = fogDepthFromSlice((first.z + fogParams.grid.w) / size.z);
    const float farDepth = fogDepthFromSlice((first.z + 3.0 + fogParams.grid.w) / size.z);
    // Samples lie on camera rays, so the box of the eight corner samples holds them all.
    const float3x3 viewToWorld = float3x3(frame.inverseView[0].xyz, frame.inverseView[1].xyz, frame.inverseView[2].xyz);
    float3 boxMin = 1.0e30;
    float3 boxMax = -1.0e30;
    [unroll] for (uint corner = 0u; corner < 4u; ++corner)
    {
        const float2 uv = float2((corner & 1u) != 0u ? uvMax.x : uvMin.x, (corner & 2u) != 0u ? uvMax.y : uvMin.y);
        const float3 ray = mul(fogViewPosition(uv, 1.0, frame.inverseProjection), viewToWorld);
        boxMin = min(boxMin, min(ray * nearDepth, ray * farDepth));
        boxMax = max(boxMax, max(ray * nearDepth, ray * farDepth));
    }
    // Rounding slack: a sample may sit a hair outside the corners' box.
    const float slack = 1.0e-4 * farDepth + 1.0e-3;
    boxMin += frame.inverseView[3].xyz - slack;
    boxMax += frame.inverseView[3].xyz + slack;
    for (uint lightIndex = groupIndex; lightIndex < lightCount; lightIndex += 64u)
    {
        const float4 positionRange = localLights[lightIndex].positionRange;
        const float3 offset = positionRange.xyz - clamp(positionRange.xyz, boxMin, boxMax);
        if (dot(offset, offset) < positionRange.w * positionRange.w)
            InterlockedOr(groupLights[lightIndex >> 5u], 1u << (lightIndex & 31u));
    }
}

[numthreads(4, 4, 4)]
[shader("compute")]
void main(uint3 id : SV_DispatchThreadID, uint3 groupId : SV_GroupID, uint groupIndex : SV_GroupIndex)
{
    const uint lightCount = fogParams.intensity.y > 0.0 ? min(frame.localLightCount, MaxGroupLights) : 0u;
    if (groupIndex < GroupLightWords)
        groupLights[groupIndex] = 0u;
    GroupMemoryBarrierWithGroupSync();
    cullGroupLights(groupId, groupIndex, lightCount);
    GroupMemoryBarrierWithGroupSync();

    const uint3 size = fogParams.size.xyz;
    if (any(id >= size))
        return;
    const float2 uv = (float2(id.xy) + 0.5) / float2(size.xy);
    const float slice = (float(id.z) + fogParams.grid.w) / float(size.z);
    const float depth = fogDepthFromSlice(slice);
    const float3 viewPosition = fogViewPosition(uv, depth, frame.inverseProjection);
    const float3 worldPosition = mul(float4(viewPosition, 1.0), frame.inverseView).xyz;
    const float3 rayDirection = normalize(worldPosition - frame.cameraPosition.xyz);

    // Density: exponential height fog, varied by drifting noise.
    float extinction = fogParams.albedoDensity.w *
                       exp(-max(worldPosition.y - fogParams.height.x, 0.0) * fogParams.height.y);
    if (fogParams.height.w > 0.0)
    {
        const float time = frame.windGustFrequencyTime.z;
        const float3 drift = float3(0.35, 0.05, 0.2) * time;
        const float n = fogValueNoise(worldPosition * 0.18 + drift) * 0.65 +
                        fogValueNoise(worldPosition * 0.47 - drift * 1.7) * 0.35;
        extinction *= max(1.0 + fogParams.height.w * (n * 2.0 - 1.0) * 1.5, 0.0);
    }
    const float g = fogParams.height.z;

    float3 light = 0.0;
    if (extinction > 1.0e-6)
    {
        // Sky: uniform radiance E / pi, the phase function integrates to one.
        light += irradianceMap.SampleLevel(float3(0.0, 1.0, 0.0), 0.0).rgb * (fogParams.intensity.z / FOG_PI);

        // Sun.
        if (frame.lightDirectionIntensity.w > 0.0 && fogParams.intensity.x > 0.0)
        {
            const float3 lightDirection = normalize(-frame.lightDirectionIntensity.xyz);
            float visibility = 1.0;
            if (frame.shadowEnabled != 0u)
            {
                // Fog needs no texel-accurate level: the first clip level that
                // contains the point, no finer than its distance warrants.
                uint level = min(uint(max(log2(depth * 0.25), 0.0)), SHADOW_CLIP_LEVELS - 1u);
                [loop] for (; level < SHADOW_CLIP_LEVELS - 1u; ++level)
                {
                    const float4 clip = mul(float4(worldPosition, 1.0), frame.shadowClipMatrices[level]);
                    if (all(abs(clip.xy / clip.w) < 0.98))
                        break;
                }
                // Only pages a visible surface requested are resident. Air
                // between buildings often projects onto pages nobody asked
                // for at this level; treating those as lit made the
                // directional light shine through roofs into narrow streets.
                // Fall back to coarser levels exactly like surface receivers
                // (sampleVirtualShadow); only a point no level covers is lit.
                [loop] for (; level < SHADOW_CLIP_LEVELS; ++level)
                {
                    bool resident;
                    float clipEdge, blockerCount, penumbraRadius;
                    uint2 virtualPage;
                    // Air has no surface: offset along the light instead of a normal.
                    const float shadow = sampleVirtualShadowLevel(
                        shadowMap, linearShadowMap, shadowDepthMap, worldPosition, lightDirection, lightDirection,
                        frame.shadowClipMatrices[level], frame.shadowClipConstants[level], level, shadowPageTable,
                        0u, id.xy, 0u, false, resident, clipEdge, blockerCount, penumbraRadius, virtualPage, true);
                    if (resident)
                    {
                        visibility = 1.0 - shadow;
                        break;
                    }
                }
            }
            light += frame.lightColor.rgb * frame.lightDirectionIntensity.w * visibility * fogParams.intensity.x *
                     fogHenyeyGreenstein(dot(rayDirection, lightDirection), g);
        }

        // Local lights that reach this group.
        if (lightCount != 0u)
        {
            float3 local = 0.0;
            for (uint word = 0u; word * 32u < lightCount; ++word)
            {
            uint remaining = groupLights[word];
            [loop] while (remaining != 0u)
            {
                const uint lightIndex = word * 32u + firstbitlow(remaining);
                remaining &= remaining - 1u;
                const LocalLightData lamp = localLights[lightIndex];
                const float3 toLight = lamp.positionRange.xyz - worldPosition;
                const float distanceSquared = dot(toLight, toLight);
                const float radius = lamp.positionRange.w;
                if (distanceSquared <= 1.0e-8 || distanceSquared >= radius * radius)
                    continue;
                const float inverseDistance = rsqrt(distanceSquared);
                const float3 lightDirection = toLight * inverseDistance;
                const float rangeFactor = saturate(1.0 - distanceSquared * inverseDistance / radius);
                float attenuation = rangeFactor * rangeFactor / max(distanceSquared, LocalLightSourceRadiusSquared);
                attenuation *= localLightProfile(lamp, -lightDirection);
                if (lamp.parameters.y > 1.5) // Spot
                    attenuation *= smoothstep(lamp.directionOuterCos.w, lamp.parameters.x,
                                              dot(normalize(-lamp.directionOuterCos.xyz), lightDirection));
                if (attenuation <= 0.0)
                    continue;
                local += lamp.colorIntensity.rgb * (lamp.colorIntensity.w * attenuation) *
                         fogHenyeyGreenstein(dot(rayDirection, lightDirection), g);
            }
            }
            light += local * fogParams.intensity.y;
        }
    }

    float4 result = float4(light * fogParams.albedoDensity.rgb * extinction, extinction);

    // Temporal reprojection: the froxel's point in last frame's grid.
    if (fogParams.grid.z > 0.5)
    {
        const float3 previousView = mul(float4(worldPosition, 1.0), frame.previousView).xyz;
        const float4 previousClip = mul(float4(previousView, 1.0), frame.previousProjection);
        if (previousClip.w > 1.0e-4 && -previousView.z > 0.0)
        {
            const float3 previous = float3(previousClip.xy / previousClip.w * 0.5 + 0.5,
                                           fogSliceFromDepth(-previousView.z));
            if (all(previous.xy > 0.0) && all(previous.xy < 1.0))
                result = lerp(result, history.SampleLevel(previous, 0.0), fogParams.intensity.w);
        }
    }
    if (any(isnan(result)) || any(isinf(result)))
        result = float4(0.0, 0.0, 0.0, extinction);
    scattering[id] = result;
}
