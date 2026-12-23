// Falling rain (Passes/RainPass): thin streaks in a box that follows the
// Game View camera, plus splash crowns where drops hit the ground. Nothing is
// simulated or stored: instance i is drop i (or splash i - dropCount), whose
// world position is a hash of i advanced by time and wrapped into the box, so
// drops stay fixed in the world while the camera moves through them.
// Streaks are depth tested against the opaque scene and lit like the fog:
// sky ambient plus every local light of the fragment's light cluster, so
// rain glows in the cone of each street lamp.
//
// The rain occlusion map (Passes/RainOcclusionPass) keeps both out from under
// roofs, awnings and balconies, and gives splashes the height of the surface
// the rain actually lands on.
import Common.SceneData;
import Weather.RainOcclusionCommon;

[[vk::binding(1, 0)]] ConstantBuffer<RendererFrameData> frame;
[[vk::binding(3, 0)]] StructuredBuffer<ClusterLightRange> clusterRanges;
[[vk::binding(7, 0)]] StructuredBuffer<uint> clusterLightIndices;
[[vk::binding(10, 0)]] SamplerCube irradianceMap;
[[vk::binding(24, 0)]] StructuredBuffer<LocalLightData> localLights;
[[vk::binding(29, 0)]] Sampler2D<uint> rainOcclusionMap;

// Must match RainPass::PushConstants.
struct RainParams
{
    // x: box half width (m), y: box half height (m), z: fall speed (m/s), w: streak length (m).
    float4 box;
    // x: streak width (m), y: opacity, z: time (s), w: brightness.
    float4 look;
    // x: streak instance count, y: splash radius (m), z: splash lifetime (s), w: splash opacity.
    float4 splash;
};
[[vk::push_constant]] ConstantBuffer<RainParams> rain;

static const float RAIN_PI = 3.14159265359;
// Splashes land in this radius around the camera; further ones are sub-pixel.
static const float SplashRadius = 9.0;
// Each splash slot fires once per period, at a new random spot.
static const float SplashPeriod = 0.55;

float rainHash(uint n)
{
    n = (n << 13u) ^ n;
    n = n * (n * n * 15731u + 789221u) + 1376312589u;
    return float(n & 0x7fffffffu) / float(0x7fffffff);
}

struct RainVertex
{
    float4 position : SV_Position;
    // Streak: x -1..1 across, y 0 head .. 1 tail. Splash: x -1..1 across, y 0 ground .. 1 top.
    [[vk::location(1)]] float2 streak;
    [[vk::location(2)]] float alpha;
    // 0 for a streak; 1 + age (0..1) for a splash.
    [[vk::location(3)]] float kind;
    // Splash shape seed in [0, 1).
    [[vk::location(4)]] float variant;
    // Incident light (sky ambient + clustered local lights), lit per vertex:
    // a drop spans a few centimetres of light falloff, while lighting every
    // fragment of 24k overlapping streaks (and their helper lanes) was most
    // of this pass's ALU work.
    [[vk::location(5)]] float3 light;
};

RainVertex hidden()
{
    RainVertex output = (RainVertex)0;
    output.position = float4(0.0, 0.0, -1.0, 1.0); // clipped
    return output;
}

float3 incidentLight(float3 worldPosition, float2 pixel)
{
    float3 light = irradianceMap.SampleLevel(float3(0.0, 1.0, 0.0), 0.0).rgb * (1.0 / RAIN_PI);
    if (frame.localLightCount != 0u)
    {
        const float depth = max(-mul(float4(worldPosition, 1.0), frame.view).z, frame.clusteredViewportNearFar.z);
        const uint2 grid = (uint2(frame.clusteredViewportNearFar.xy) + ClusterTilePixelSize - 1u) / ClusterTilePixelSize;
        const uint slice = min(uint(max(log2(depth) * frame.clusterZScaleBiasEnvironmentMipRtContact.x +
                                            frame.clusterZScaleBiasEnvironmentMipRtContact.y,
                                        0.0)),
                               23u);
        const uint2 tile = min(uint2(pixel) / ClusterTilePixelSize, grid - 1u);
        const ClusterLightRange range = clusterRanges[(slice * grid.y + tile.y) * grid.x + tile.x];
        for (uint i = 0u; i < range.lightCount; ++i)
        {
            const uint lightIndex = clusterLightIndices[range.lightOffset + i];
            if (lightIndex >= frame.localLightCount)
                continue;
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
            light += lamp.colorIntensity.rgb * (lamp.colorIntensity.w * attenuation);
        }
    }
    if (frame.lightDirectionIntensity.w > 0.0)
        light += frame.lightColor.rgb * frame.lightDirectionIntensity.w * 0.25;
    return light;
}

// Lights the vertex at the screen pixel it projects to (clamped to the
// viewport for corners that fall outside it).
float3 vertexLight(float4 clipPosition, float3 worldPosition)
{
    const float2 viewport = frame.clusteredViewportNearFar.xy;
    const float2 ndc = clipPosition.w > 1.0e-6 ? clipPosition.xy / clipPosition.w : float2(0.0, 0.0);
    const float2 pixel = clamp((ndc * 0.5 + 0.5) * viewport, 0.0, viewport - 1.0);
    return incidentLight(worldPosition, pixel);
}

RainVertex streakVertex(uint vertexIndex, uint dropIndex)
{
    const float3 camera = frame.cameraPosition.xyz;
    const float halfWidth = rain.box.x;
    const float halfHeight = rain.box.y;
    const float time = rain.look.z;
    const uint seed = dropIndex * 3u;
    // Every drop differs a little: real rain mixes drizzle and large drops.
    const float size = rainHash(seed + 11u);
    const float lengthScale = 0.7 + 0.6 * size;
    const float widthScale = 0.75 + 0.5 * rainHash(seed + 13u);
    // Wind slants the fall; gusts shift every drop alike.
    const float3 wind = frame.windDirectionStrength.xyz * frame.windDirectionStrength.w;
    const float speed = rain.box.z * (0.8 + 0.35 * size);
    const float3 velocity = float3(wind.x * 2.0, -speed, wind.z * 2.0);

    // World-fixed drop, wrapped into the box around the camera.
    float3 drop = float3(rainHash(seed), rainHash(seed + 1u), rainHash(seed + 2u) * 0.5 + rainHash(seed + 7u) * 0.5);
    drop = float3(drop.x * 2.0 * halfWidth, drop.y * 2.0 * halfHeight, drop.z * 2.0 * halfWidth) + velocity * time;
    const float3 extent = float3(2.0 * halfWidth, 2.0 * halfHeight, 2.0 * halfWidth);
    const float3 local = frac((drop - camera) / extent + 0.5) - 0.5;
    const float3 head = camera + local * extent;

    // No rain under roofs: the drop has landed on whatever is above it.
    const float occluder = rainOccluderHeight(rainOcclusionMap, frame.rainOcclusion, head.xz);
    const float sheltered = smoothstep(-0.3, 0.05, head.y - occluder);
    if (sheltered <= 0.0)
        return hidden();

    const float3 direction = normalize(velocity);
    const float3 tail = head - direction * (rain.box.w * lengthScale);
    const float3 toCamera = camera - head;
    const float distance = max(length(toCamera), 1.0e-3);
    float3 side = cross(direction, toCamera / distance);
    side = length(side) > 1.0e-4 ? normalize(side) : float3(1.0, 0.0, 0.0);
    // Never thinner than about one pixel: thin far streaks fade instead of aliasing.
    const float pixelAngle = 2.0 / (abs(frame.projection[1][1]) * frame.clusteredViewportNearFar.y);
    const float designWidth = rain.look.x * widthScale;
    const float width = max(designWidth, distance * pixelAngle * 1.2);

    // Two triangles: corner c of the quad from the vertex index.
    const uint corner = vertexIndex % 6u;
    const float2 corners[6] = {float2(-1, 0), float2(1, 0), float2(1, 1), float2(-1, 0), float2(1, 1), float2(-1, 1)};
    const float2 c = corners[corner];
    const float3 world = lerp(head, tail, c.y) + side * (c.x * width * 0.5);

    RainVertex output;
    output.position = mul(mul(float4(world, 1.0), frame.view), frame.projection);
    output.streak = c;
    output.kind = 0.0;
    output.variant = 0.0;
    output.light = vertexLight(output.position, world);
    // Fade near the camera (no drops through the lens), at the box edges
    // (wrapping must not pop) and by the width the pixel floor added.
    const float edge = saturate((0.5 - max(abs(local.x), abs(local.z))) * 8.0) *
                       saturate((0.5 - abs(local.y)) * 8.0);
    const float brightness = 0.7 + 0.5 * rainHash(seed + 17u);
    output.alpha = rain.look.y * brightness * edge * sheltered * smoothstep(0.4, 1.5, distance) *
                   (designWidth / width);
    return output;
}

RainVertex splashVertex(uint vertexIndex, uint splashIndex)
{
    const float3 camera = frame.cameraPosition.xyz;
    const float time = rain.look.z;
    const float lifetime = rain.splash.z;
    const uint seed = splashIndex * 7u + 0x9e37u;
    const float cycle = time / SplashPeriod + rainHash(seed);
    const float age = frac(cycle) * SplashPeriod / lifetime;
    if (age >= 1.0)
        return hidden();
    // A new random landing spot every cycle.
    const uint slot = seed + uint(floor(cycle)) * 101u;
    const float angle = rainHash(slot + 1u) * 2.0 * RAIN_PI;
    const float radius = sqrt(rainHash(slot + 2u)) * SplashRadius;
    const float2 xz = camera.xz + float2(cos(angle), sin(angle)) * radius;

    // The rain lands on the highest surface: the ground in the open, the roof
    // above it otherwise. Steps and edges get no splash.
    const float ground = rainOccluderHeight(rainOcclusionMap, frame.rainOcclusion, xz);
    if (ground < -1.0e29)
        return hidden();
    const float texel = frame.rainOcclusion.z;
    const float slopeX = rainOccluderHeight(rainOcclusionMap, frame.rainOcclusion, xz + float2(texel, 0.0)) -
                         rainOccluderHeight(rainOcclusionMap, frame.rainOcclusion, xz - float2(texel, 0.0));
    const float slopeZ = rainOccluderHeight(rainOcclusionMap, frame.rainOcclusion, xz + float2(0.0, texel)) -
                         rainOccluderHeight(rainOcclusionMap, frame.rainOcclusion, xz - float2(0.0, texel));
    if (abs(slopeX) > 0.1 || abs(slopeZ) > 0.1)
        return hidden();

    // Upright quad turned towards the camera.
    const float3 base = float3(xz.x, ground + 0.005, xz.y);
    float3 toCamera = camera - base;
    toCamera.y = 0.0;
    const float distance = length(camera - base);
    const float3 right = length(toCamera) > 1.0e-4 ? normalize(float3(-toCamera.z, 0.0, toCamera.x))
                                                   : float3(1.0, 0.0, 0.0);
    const float size = rain.splash.y * (0.7 + 0.6 * rainHash(slot + 3u));
    const uint corner = vertexIndex % 6u;
    const float2 corners[6] = {float2(-1, 0), float2(1, 0), float2(1, 1), float2(-1, 0), float2(1, 1), float2(-1, 1)};
    const float2 c = corners[corner];
    const float3 world = base + right * (c.x * size) + float3(0.0, c.y * size * 1.4, 0.0);

    RainVertex output;
    output.position = mul(mul(float4(world, 1.0), frame.view), frame.projection);
    output.streak = c;
    output.kind = 1.0 + age;
    output.variant = rainHash(slot + 5u);
    output.light = vertexLight(output.position, world);
    // Sub-pixel splashes fade out with distance rather than flicker.
    output.alpha = rain.splash.w * smoothstep(SplashRadius, SplashRadius * 0.6, distance) *
                   smoothstep(0.3, 1.0, distance);
    return output;
}

[shader("vertex")]
RainVertex vertexMain(uint vertexIndex : SV_VertexID, uint instanceIndex : SV_InstanceID)
{
    const uint dropCount = uint(rain.splash.x);
    return instanceIndex < dropCount ? streakVertex(vertexIndex, instanceIndex)
                                     : splashVertex(vertexIndex, instanceIndex - dropCount);
}

// Crown of a drop hitting standing water: a jagged rim that rises and
// spreads, a thin ring on the ground and a few droplets thrown up on
// ballistic arcs. `p`: x -1..1 across, y 0 ground .. 1 top; `age` 0..1.
float splashCoverage(float2 p, float age, float variant)
{
    // No two crowns alike: the rim's jaggedness and the droplet arcs vary.
    const float spread = (0.3 + 0.65 * sqrt(age)) * (0.8 + 0.4 * variant);
    const float wallHeight = (0.5 - 0.38 * age) * (0.6 + 0.4 * cos(p.x * (15.0 + 12.0 * variant) + variant * 6.3));
    const float rim = 1.0 - smoothstep(0.04, 0.14, abs(abs(p.x) - spread));
    const float wall = rim * (1.0 - smoothstep(wallHeight * 0.7, wallHeight, p.y));
    const float ring = (1.0 - smoothstep(0.015, 0.05, p.y)) * (1.0 - smoothstep(spread - 0.1, spread + 0.05, abs(p.x)));
    float droplets = 0.0;
    [unroll] for (int i = 0; i < 4; ++i)
    {
        const float side = i < 2 ? -1.0 : 1.0;
        const float jitter = frac(variant * (3.7 + float(i) * 1.9));
        const float reach = (0.35 + 0.4 * jitter) * (0.4 + 1.1 * age);
        const float lift = (0.6 + 0.7 * jitter) * (age * 2.2 - age * age * 1.9);
        const float2 centre = float2(side * reach, 0.08 + lift);
        droplets = max(droplets, 1.0 - smoothstep(0.035, 0.07, length((p - centre) * float2(1.0, 0.8))));
    }
    const float fade = (1.0 - age) * (1.0 - age);
    return max(max(wall, ring * 0.5), droplets) * fade;
}

[shader("fragment")]
float4 fragmentMain(RainVertex input) : SV_Target0
{
    float coverage;
    float glint;
    if (input.kind < 0.5)
    {
        // Soft edges across the streak, brighter towards the leading drop,
        // with a bright core where the drop refracts the light behind it.
        const float across = 1.0 - abs(input.streak.x);
        const float along = 1.0 - input.streak.y;
        coverage = across * across * (0.3 + 0.7 * along * along) * input.alpha;
        glint = 1.0 + 0.8 * across * across * across * along;
    }
    else
    {
        coverage = splashCoverage(input.streak, input.kind - 1.0, input.variant) * input.alpha;
        glint = 1.0;
    }
    if (coverage <= 1.0e-4)
        discard;
    // A drop refracts and reflects the light around it: a quarter-sphere
    // worth of the incident light reaches the eye.
    return float4(min(input.light * rain.look.w * glint, 64.0), coverage);
}
