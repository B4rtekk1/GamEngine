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

[numthreads(8, 8, 1)]
[shader("compute")]
void main(uint3 id : SV_DispatchThreadID)
{
    uint width, height;
    rippleSlopes.GetDimensions(width, height);
    if (id.x >= width || id.y >= height)
        return;
    const int2 pixel = int2(id.xy);
    float2 slope = float2(0.0, 0.0);
    const float depth = depthTexture.Load(int3(pixel, 0)).x;
    const float2 uv = (float2(pixel) + 0.5) / float2(width, height);
    const float4 view = mul(float4(uv * 2.0 - 1.0, depth, 1.0), frame.inverseProjection);
    const float3 worldPosition = mul(float4(view.xyz / view.w, 1.0), frame.inverseView).xyz;
    const float3 worldNormal = mul(float4(decodeViewNormal(viewNormals.Load(int3(pixel, 0)).xy), 0.0),
                                   frame.inverseView).xyz;
    // Forward shading makes a puddle where geometricNormal.y > 0.55 and the
    // puddle mask exceeds threshold - 0.04. Test a superset of both, so a
    // reconstructed position or a quantised normal never leaves a puddle
    // pixel without its ripples; abs() also covers flipped two-sided faces.
    const float threshold = 1.0 - saturate(frame.wetnessParams.y);
    if (abs(worldNormal.y) > 0.45 &&
        wetPuddleNoise(worldPosition.xz * frame.wetnessParams.z) > threshold - 0.06 &&
        rainExposure(rainOcclusionMap, frame.rainOcclusion, worldPosition, worldNormal) > 0.0)
    {
        // Same footprint as forward_pbr.slang's puddle roughness.
        const float3 toCamera = frame.cameraPosition.xyz - worldPosition;
        const float distance = length(toCamera);
        const float pixelAngle = 2.0 / max(abs(frame.projection[1][1]) * float(height), 1.0);
        const float footprint = wetPixelFootprint(distance, pixelAngle, dot(worldNormal, toCamera) / max(distance, 1e-4));
        slope = wetRippleSlopeLod(worldPosition.xz, frame.windGustFrequencyTime.z, frame.rainParams, footprint, true);
    }
    rippleSlopes[pixel] = slope;
}
