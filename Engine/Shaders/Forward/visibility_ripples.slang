// Raindrop ripple prepass of the visibility-buffer resolve (VisibilityBufferPass).
//
// The resolve programs (forward_pbr.slang, FORWARD_VISIBILITY_RESOLVE) load
// the ripple slope of their pixel from this target instead of summing the
// 18 drops of Common/WetSurface.slang themselves: inlined, that loop raised
// the register count of every resolved pixel, puddle or not (~0.4 ms of the
// resolve at 1080p on Bistro), and any branch around it made the compiler
// schedule the whole resolve worse still. Here it runs in a small program,
// only for pixels that can be part of a puddle, and writes zero elsewhere.
import Common.SceneData;
import Common.WetSurface;
import Weather.RainOcclusionCommon;

[[vk::binding(0, 0)]] ConstantBuffer<RendererFrameData> frame;
// Depth prepass outputs: depth and the octahedral view-space geometric
// normal (depth_velocity.slang encodeOct), the same normal whose world Y
// decides `upFacing` in forward shading.
[[vk::binding(1, 0)]] Sampler2D depthTexture;
[[vk::binding(2, 0)]] Sampler2D<float2> viewNormals;
[[vk::binding(3, 0), vk::image_format("rg16f")]] RWTexture2D<float2> rippleSlopes;
// RainOcclusionPass: drops never land under a roof.
[[vk::binding(4, 0)]] Sampler2D<uint> rainOcclusionMap;

float3 decodeViewNormal(float2 e)
{
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0)
        n.xy = (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    return normalize(n);
}

// Neighbouring pixels are reached by the same few drops, so each wave (an
// 8x4 pixel block at 32 lanes) finds them once: its lanes hash one drop cell
// each around the wave's puddle pixels and keep the drops whose ring crosses
// their bounds; the pixels then sum that short list instead of nine cells
// per grid each. Wave operations only: a groupshared list per 8x8 group cost
// several times what it saved (barriers between the group's two waves).
static const uint GridCount = 2u;
// Cells a wave searches per grid. A wave across a depth edge can span more;
// its pixels then sum their own nine cells.
static const int MaxWaveCells = 96;

[numthreads(8, 8, 1)]
[shader("compute")]
void main(uint3 id : SV_DispatchThreadID)
{
    uint width, height;
    rippleSlopes.GetDimensions(width, height);
    const int2 pixel = int2(id.xy);
    const bool inside = id.x < width && id.y < height;
    float2 worldXZ = 0.0;
    float2 fade = 0.0; // per grid
    if (inside)
    {
        const float depth = depthTexture.Load(int3(pixel, 0)).x;
        const float2 uv = (float2(pixel) + 0.5) / float2(width, height);
        const float4 view = mul(float4(uv * 2.0 - 1.0, depth, 1.0), frame.inverseProjection);
        const float3 worldPosition = mul(float4(view.xyz / view.w, 1.0), frame.inverseView).xyz;
        const float3 worldNormal = mul(float4(decodeViewNormal(viewNormals.Load(int3(pixel, 0)).xy), 0.0),
                                       frame.inverseView).xyz;
        worldXZ = worldPosition.xz;
        // Same footprint as forward_pbr.slang's puddle roughness.
        const float3 toCamera = frame.cameraPosition.xyz - worldPosition;
        const float distance = length(toCamera);
        const float pixelAngle = 2.0 / max(abs(frame.projection[1][1]) * float(height), 1.0);
        const float footprint = wetPixelFootprint(distance, pixelAngle, dot(worldNormal, toCamera) / max(distance, 1e-4));
        const float2 gridFade = wetRippleGridFades(footprint, frame.rainParams);
        // Forward shading makes a puddle where geometricNormal.y > 0.55 and the
        // puddle mask exceeds threshold - 0.04. Test a superset of both, so a
        // reconstructed position or a quantised normal never leaves a puddle
        // pixel without its ripples; abs() also covers flipped two-sided faces.
        const float threshold = 1.0 - saturate(frame.wetnessParams.y);
        if (abs(worldNormal.y) > 0.45 && gridFade.x > 0.0 &&
            wetPuddleNoise(worldPosition.xz * frame.wetnessParams.z) > threshold - 0.06 &&
            rainExposure(rainOcclusionMap, frame.rainOcclusion, worldPosition, worldNormal) > 0.0)
            fade = gridFade;
    }
    float2 slope = float2(0.0, 0.0);
    if (WaveActiveAnyTrue(fade.x > 0.0))
    {
        float density, rate;
        wetRippleRates(frame.rainParams, density, rate);
        // Numbered by active lane: waves need not be full on every GPU.
        const uint lanes = WaveActiveCountBits(true);
        const uint lane = WavePrefixCountBits(true);
        [unroll] for (uint grid = 0u; grid < GridCount; ++grid)
        {
            const bool active = fade[grid] > 0.0;
            const float seed = grid == 0u ? 0.0 : 11.0;
            const float time = frame.windGustFrequencyTime.z * (grid == 0u ? 1.0 : 1.27);
            const float2 position = wetRippleGridPosition(worldXZ, frame.rainParams, grid);
            const float2 low = WaveActiveMin(active ? position : float2(1.0e30));
            const float2 high = WaveActiveMax(active ? position : float2(-1.0e30));
            if (low.x > high.x)
                continue;
            // Every cell whose drop can reach the bounds is at most one away.
            const float2 firstCell = floor(low) - 1.0;
            const float2 cells = floor(high) + 2.0 - firstCell;
            float2 sum = float2(0.0, 0.0);
            if (cells.x * cells.y > float(MaxWaveCells))
            {
                if (active)
                    sum = wetRippleLayer(position, time, seed, density, rate, true);
            }
            else
            {
                const uint columns = uint(cells.x);
                const uint cellCount = columns * uint(cells.y);
                const float2 local = position - firstCell;
                for (uint base = 0u; base < cellCount; base += lanes)
                {
                    const uint index = base + lane;
                    const float2 cell = float2(float(index % columns), float(index / columns));
                    const WetDrop drop = wetDropAt(firstCell + cell, time, seed, density, rate);
                    const float2 centre = cell + drop.centre;
                    const float2 nearest = max(max(low - firstCell - centre, centre - (high - firstCell)), 0.0);
                    const float2 farthest = max(centre - (low - firstCell), high - firstCell - centre);
                    // The crests span front - 0.06 -+ 1 / 9, widened by rounding slack.
                    const float outer = drop.front - 0.06 + 1.0 / 9.0 + 1.0e-3;
                    const float inner = drop.front - 0.06 - 1.0 / 9.0 - 1.0e-3;
                    const bool reaches = index < cellCount && drop.strength > 0.0 &&
                                         dot(nearest, nearest) < outer * outer &&
                                         (inner <= 0.0 || dot(farthest, farthest) > inner * inner);
                    uint4 kept = WaveActiveBallot(reaches);
                    [unroll] for (uint word = 0u; word < 4u; ++word)
                    {
                        while (kept[word] != 0u)
                        {
                            const uint source = word * 32u + firstbitlow(kept[word]);
                            kept[word] &= kept[word] - 1u;
                            const float4 shared = WaveReadLaneAt(float4(centre, drop.front, drop.strength), source);
                            sum += wetDropSlope(local - shared.xy, shared.z, shared.w);
                        }
                    }
                }
            }
            if (active)
                slope += (grid == 0u ? 1.0 : 0.7) * fade[grid] * sum;
        }
    }
    if (inside)
        rippleSlopes[pixel] = slope;
}
