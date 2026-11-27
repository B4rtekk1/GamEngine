// Ray-traced half of the hybrid reflections (RtReflectionPass).
//
// The screen-space trace runs first, inline in the raster forward programs
// or in the visibility-buffer reflection pass, and queues whatever share of
// a pixel it could not resolve (Common/RayTracedReflectionQueue.slang). One
// thread per queued pixel traces the same mirror ray with an inline ray
// query against the classic triangle TLAS and adds
// weight * confidence * (traced - fallback), so the probe/sky fallback only
// remains where both the screen and the scene miss.
//
// A hit lit on screen reuses that lighting: when the hit point is the
// visible surface of its own pixel, the previous frame's lit colour (the
// SSR radiance, blurred by the roughness cone as SSR blurs it) carries every
// light, shadow and bounce the forward pass computed. Off-screen and
// occluded hits are shaded here: the sun with a ray-traced shadow, the
// first 32 local lights unshadowed (as DDGI's probe rays do), the sky
// irradiance and, for metals, the prefiltered sky.
//
// Set 0 is the forward scene set, set 1 the pass's own. A ray that misses
// changes nothing: the fallback already holds the local probe or sky, and the
// TLAS lacks masked, displaced and non-shadow-casting geometry, which a sky
// lookup would see through.
import Common.SceneData;
import Common.VertexFrame;
import Common.HiZTrace;
import Common.RayTracedReflectionQueue;

[[vk::binding(1, 0)]] ConstantBuffer<RendererFrameData> frame;
[[vk::binding(2, 0)]] StructuredBuffer<MaterialData> materials;
[[vk::binding(10, 0)]] SamplerCube irradianceMap;
[[vk::binding(11, 0)]] SamplerCube prefilteredEnvironmentMap;
[[vk::binding(13, 0)]] Sampler2D materialTextures[];
[[vk::binding(27, 0)]] Sampler2D ssrClosestDepth;
[[vk::binding(28, 0)]] Sampler2D ssrRadiance;

[[vk::binding(0, 1), vk::image_format("rgba16f")]] RWTexture2D<float4> hdrOutput;
[[vk::binding(1, 1)]] RaytracingAccelerationStructure sceneTlas;
// The global geometry heap: GpuVertex records and indices that already
// include the global vertex offset (the BLAS inputs).
[[vk::binding(2, 1)]] ByteAddressBuffer rtVertices;
[[vk::binding(3, 1)]] StructuredBuffer<uint> rtIndices;
// First index of every BLAS geometry; a TLAS instance's hit group offset is
// the base of its BLAS's run, the geometry index selects the section.
[[vk::binding(4, 1)]] StructuredBuffer<uint> rtGeometryFirstIndex;
// Material table base per GPU scene instance (the TLAS custom index).
[[vk::binding(5, 1)]] StructuredBuffer<uint> rtInstanceMaterialBase;

struct RtReflectionConstants
{
    // Materials rougher than this keep the SSR/probe result (fades from 60%).
    float maxRoughness;
    // Ray length in metres.
    float maxDistance;
};
[[vk::push_constant]] ConstantBuffer<RtReflectionConstants> reflectionConstants;

// forward_pbr.slang's PBR debug view.
static const uint PBR_DEBUG_SSR_CONFIDENCE = 11u;
static const uint VertexStride = 32u; // sizeof(GpuVertex)
static const float RtPi = 3.14159265359;
static const uint RtRayFlags = RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_FORCE_OPAQUE;
static const uint RtShadowFlags =
    RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_FORCE_OPAQUE;

struct RtVertex
{
    float3 position;
    float3 normal;
    float2 uv0;
    float2 uv1;
    float3 color;
    uint material;
};

RtVertex loadRtVertex(uint index)
{
    const uint offset = index * VertexStride;
    RtVertex v;
    v.position = asfloat(rtVertices.Load3(offset));
    v.normal = decodeVertexNormal(rtVertices.Load(offset + 12u));
    const uint uv0 = rtVertices.Load(offset + 16u);
    const uint uv1 = rtVertices.Load(offset + 20u);
    v.uv0 = float2(f16tof32(uv0 & 0xffffu), f16tof32(uv0 >> 16u));
    v.uv1 = float2(f16tof32(uv1 & 0xffffu), f16tof32(uv1 >> 16u));
    const uint color = rtVertices.Load(offset + 24u);
    v.color = float3(color & 255u, (color >> 8u) & 255u, (color >> 16u) & 255u) / 255.0;
    v.material = rtVertices.Load(offset + 28u);
    return v;
}

bool sunOccluded(float3 origin, float3 direction)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0;
    ray.TMax = 1.0e4;
    RayQuery<RtShadowFlags> query;
    query.TraceRayInline(sceneTlas, RtShadowFlags, 0x01, ray);
    query.Proceed();
    return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

float4 sampleMaterial(int textureIndex, MaterialData material, uint slot, float2 uv0, float2 uv1, float lod)
{
    return materialTextures[NonUniformResourceIndex(textureIndex)].SampleLevel(
        materialTextureUv(material, slot, uv0, uv1), lod);
}

// The committed hit of a reflection ray query.
struct RtHit
{
    uint instanceId;
    uint geometryBase;
    uint geometryIndex;
    uint primitiveIndex;
    float2 barycentrics;
    float3x4 objectToWorld;
    float3x4 worldToObject;
};

// Radiance leaving the hit towards the reflecting pixel.
float3 shadeHit(RtHit hit, float3 rayDirection, float hitDistance, float3 hitPosition, float coneRoughness)
{
    const uint firstIndex = rtGeometryFirstIndex[hit.geometryBase + hit.geometryIndex];
    const uint triangle = firstIndex + hit.primitiveIndex * 3u;
    const RtVertex a = loadRtVertex(rtIndices[triangle]);
    const RtVertex b = loadRtVertex(rtIndices[triangle + 1u]);
    const RtVertex c = loadRtVertex(rtIndices[triangle + 2u]);
    const float2 barycentrics = hit.barycentrics;
    const float3 w = float3(1.0 - barycentrics.x - barycentrics.y, barycentrics.x, barycentrics.y);

    // Positions transform with the object-to-world matrix, normals with the
    // transpose of its inverse (rows of world-to-object), which stays
    // perpendicular under non-uniform and mirrored scale.
    const float3x4 objectToWorld = hit.objectToWorld;
    const float3x4 worldToObject = hit.worldToObject;
    const float3x3 normalMatrix = float3x3(worldToObject[0].xyz, worldToObject[1].xyz, worldToObject[2].xyz);
    float3 geometricNormal = cross(mul(objectToWorld, float4(b.position - a.position, 0.0)),
                                   mul(objectToWorld, float4(c.position - a.position, 0.0)));
    geometricNormal = dot(geometricNormal, geometricNormal) > 1.0e-20 ? normalize(geometricNormal) : -rayDirection;
    if (dot(geometricNormal, rayDirection) > 0.0)
        geometricNormal = -geometricNormal;
    float3 normal = mul(a.normal * w.x + b.normal * w.y + c.normal * w.z, normalMatrix);
    normal = dot(normal, normal) > 1.0e-20 ? normalize(normal) : geometricNormal;
    // Two-sided and mirrored assets may carry normals facing away from the ray.
    if (dot(normal, geometricNormal) < 0.0)
        normal = -normal;

    const MaterialData material = materials[rtInstanceMaterialBase[hit.instanceId] + a.material];
    const float2 uv0 = a.uv0 * w.x + b.uv0 * w.y + c.uv0 * w.z;
    const float2 uv1 = a.uv1 * w.x + b.uv1 * w.y + c.uv1 * w.z;
    // A coarse mip by distance and the reflecting lobe: the reflection is
    // seen through a cone, and an incoherent full-resolution fetch would
    // alias and thrash the texture cache.
    const float lod = clamp(log2(1.0 + hitDistance) + 6.0 * coneRoughness, 0.0, 10.0);
    const float3 vertexColor = (material.textureIndices.w & 32) != 0 || a.color.r < 0.0
                                   ? 1.0
                                   : a.color * w.x + b.color * w.y + c.color * w.z;
    float3 albedo = material.baseColorMetallic.rgb * vertexColor;
    if (material.textureIndices.x >= 0)
        albedo *= sampleMaterial(material.textureIndices.x, material, 0, uv0, uv1, lod).rgb;
    float metallic = material.baseColorMetallic.a;
    float roughness = material.roughnessAmbientOcclusion.x;
    if (material.textureIndices.y >= 0)
    {
        const float4 metallicRoughness = sampleMaterial(material.textureIndices.y, material, 1, uv0, uv1, lod);
        metallic *= metallicRoughness.b;
        roughness *= metallicRoughness.g;
    }
    metallic = saturate(metallic);
    roughness = clamp(roughness, 0.045, 1.0);
    const float3 diffuseAlbedo = albedo * (1.0 - metallic);
    const float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);

    float3 direct = 0.0;
    if (frame.lightDirectionIntensity.w > 0.0)
    {
        const float3 lightDirection = normalize(-frame.lightDirectionIntensity.xyz);
        const float nDotL = dot(normal, lightDirection);
        if (nDotL > 0.0 && dot(geometricNormal, lightDirection) > 0.0 &&
            !sunOccluded(hitPosition + geometricNormal * (0.01 + 1.0e-3 * hitDistance), lightDirection))
            direct += frame.lightColor.rgb * frame.lightDirectionIntensity.w * nDotL;
    }
    for (uint light = 0u; light < min(frame.localLightCount, 32u); ++light)
    {
        const LocalLightData local = frame.localLights[light];
        const float3 toLight = local.positionRange.xyz - hitPosition;
        const float distanceSquared = dot(toLight, toLight);
        const float radius = local.positionRange.w;
        if (distanceSquared <= 1e-8 || distanceSquared >= radius * radius)
            continue;
        const float inverseDistance = rsqrt(distanceSquared);
        const float3 direction = toLight * inverseDistance;
        const float rangeFactor = saturate(1.0 - distanceSquared * inverseDistance / radius);
        float attenuation = rangeFactor * rangeFactor / max(distanceSquared, LocalLightSourceRadiusSquared);
        attenuation *= localLightProfile(local, -direction);
        if (local.parameters.y > 1.5)
            attenuation *= smoothstep(local.directionOuterCos.w, local.parameters.x,
                                      dot(normalize(-local.directionOuterCos.xyz), direction));
        direct += local.colorIntensity.rgb * local.colorIntensity.w * max(dot(normal, direction), 0.0) * attenuation;
    }
    // Sky light: irradiance for the diffuse lobe, the prefiltered sky along
    // the hit's own mirror direction for the specular one (Schlick at the
    // viewing angle; enough for a reflection of a reflection).
    const uint mipCount = max(uint(frame.clusterZScaleBiasEnvironmentMipRtContact.z), 1u);
    const float3 secondaryDirection = reflect(rayDirection, normal);
    const float nDotV = saturate(dot(normal, -rayDirection));
    const float3 fresnel = f0 + (max(1.0 - roughness, f0) - f0) * pow(1.0 - nDotV, 5.0);
    const float3 skySpecular =
        prefilteredEnvironmentMap.SampleLevel(secondaryDirection, roughness * float(mipCount - 1u)).rgb * fresnel;
    const float3 skyDiffuse = irradianceMap.SampleLevel(normal, 0.0).rgb * diffuseAlbedo;

    float3 emissive = material.emissiveColorIntensity.rgb * material.emissiveColorIntensity.w;
    if (material.extensionTextureIndices.x >= 0 && any(emissive > 0.0))
        emissive *= sampleMaterial(material.extensionTextureIndices.x, material, 7, uv0, uv1, lod).rgb;
    return diffuseAlbedo * direct / RtPi + skyDiffuse + skySpecular + emissive;
}

[numthreads(RtReflectionThreads, 1, 1)]
[shader("compute")]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= min(rtReflectionQueue[RtReflectionQueueCount], rtReflectionQueue[RtReflectionQueueCapacity]))
        return;
    const RtReflectionRequest request = loadRtReflectionRequest(id.x);
    uint width, height, mips;
    ssrClosestDepth.GetDimensions(0, width, height, mips);
    const float2 size = float2(width, height);
    if (any(request.pixel >= uint2(width, height)))
        return;
    // The same ray as the Hi-Z trace.
    const float2 pixelCentre = float2(request.pixel) + 0.5;
    const float depth = ssrClosestDepth.Load(int3(int2(request.pixel), 0)).r;
    const float3 originView = hizViewFromScreen(pixelCentre / size, depth, frame.inverseProjection);
    const float3 worldPosition = mul(float4(originView, 1.0), frame.inverseView).xyz;
    const float3 viewDirection = normalize(frame.cameraPosition.xyz - worldPosition);
    const float3 reflection = reflect(-viewDirection, request.normal);

    const float maxRoughness = max(reflectionConstants.maxRoughness, 1.0e-3);
    const float roughnessFade = 1.0 - smoothstep(0.6 * maxRoughness, maxRoughness, request.roughness);
    if (roughnessFade <= 0.0)
        return;

    // The reconstructed position carries the depth quantisation of its
    // distance; leave it along the normal by more than that.
    const float viewDistance = -originView.z;
    RayDesc ray;
    ray.Origin = worldPosition + request.normal * (0.01 + 2.0e-3 * viewDistance);
    ray.Direction = reflection;
    ray.TMin = 0.0;
    ray.TMax = max(reflectionConstants.maxDistance, 1.0);
    RayQuery<RtRayFlags> query;
    query.TraceRayInline(sceneTlas, RtRayFlags, 0xff, ray);
    query.Proceed();
    if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
        return;
    const float hitDistance = query.CommittedRayT();
    RtHit hit;
    hit.instanceId = query.CommittedInstanceID();
    hit.geometryBase = query.CommittedInstanceContributionToHitGroupIndex();
    hit.geometryIndex = query.CommittedGeometryIndex();
    hit.primitiveIndex = query.CommittedPrimitiveIndex();
    hit.barycentrics = query.CommittedTriangleBarycentrics();
    hit.objectToWorld = query.CommittedObjectToWorld3x4();
    hit.worldToObject = query.CommittedWorldToObject3x4();
    const float3 hitPosition = ray.Origin + reflection * hitDistance;

    // Lighting the forward pass already computed: the hit is the visible
    // surface of the pixel it projects to.
    float3 radiance = 0.0;
    float screenWeight = 0.0;
    const float4 hitClip = mul(mul(float4(hitPosition, 1.0), frame.view), frame.projection);
    float2 previousUv = 0.0;
    float coneRadius = 0.0;
    if (hitClip.w > 1.0e-4)
    {
        const float2 hitUv = hitClip.xy / hitClip.w * 0.5 + 0.5;
        if (all(hitUv > 0.0) && all(hitUv < 1.0))
        {
            const int2 texel = clamp(int2(hitUv * size), int2(0, 0), int2(size) - 1);
            const float sceneDepth = ssrClosestDepth.Load(int3(texel, 0)).r;
            const float sceneDistance = -hizViewFromScreen(hitUv, sceneDepth, frame.inverseProjection).z;
            const float hitViewDistance = hitClip.w;
            const float allowed = 0.05 + 0.01 * hitViewDistance;
            const float depthMatch = 1.0 - smoothstep(0.5 * allowed, allowed, abs(sceneDistance - hitViewDistance));
            const float4 previousClip =
                mul(mul(float4(hitPosition, 1.0), frame.previousView), frame.previousProjection);
            if (depthMatch > 0.0 && sceneDepth < 0.99999 && previousClip.w > 1.0e-4)
            {
                previousUv = previousClip.xy / previousClip.w * 0.5 + 0.5;
                const float2 fade = 0.025 * float2(size.y / size.x, 1.0);
                const float2 border = smoothstep(float2(0.0, 0.0), fade, previousUv) *
                                      (1.0 - smoothstep(1.0 - fade, float2(1.0, 1.0), previousUv));
                screenWeight = depthMatch * border.x * border.y;
                // SSR's cone footprint: roughness^2 times the on-screen travel.
                coneRadius = request.roughness * request.roughness * length((hitUv - pixelCentre / size) * size);
            }
        }
    }
    if (screenWeight > 0.0)
    {
        const float rotation = hizInterleavedGradientNoise(pixelCentre, frame.temporalSampleIndex) * 6.2831853;
        radiance = screenWeight * min(hizSampleBlurred(ssrRadiance, size, previousUv, coneRadius, rotation), 65000.0);
    }
    if (screenWeight < 1.0)
        radiance += (1.0 - screenWeight) *
                    min(shadeHit(hit, reflection, hitDistance, hitPosition, request.roughness), 65000.0);
    if (any(isnan(radiance)))
        return;

    // Fade out towards the end of the ray, where a miss would pop to the fallback.
    const float distanceFade = 1.0 - smoothstep(0.8 * ray.TMax, ray.TMax, hitDistance);
    const float confidence = roughnessFade * distanceFade;
    // Debug view: SSR lerps red (traced, missed) to green (hit); the ray
    // traced share turns the remainder cyan. request.weight.g carries
    // 1 - ssrConfidence there.
    const float3 change = frame.pbrDebugView == PBR_DEBUG_SSR_CONFIDENCE
                              ? request.weight.g * confidence * float3(-0.6, 0.6, 0.6)
                              : request.weight * confidence * (radiance - request.fallback);
    const float4 color = hdrOutput[request.pixel];
    hdrOutput[request.pixel] = float4(clamp(color.rgb + change, 0.0, 65000.0), color.a);
}
