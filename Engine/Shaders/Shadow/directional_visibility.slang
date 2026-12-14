import Common.SceneData;
import Common.ShadowSampling;

[[vk::binding(0, 0)]] Sampler2DShadow shadowMap;
[[vk::binding(1, 0)]] Sampler2DShadow linearShadowMap;
[[vk::binding(2, 0)]] Sampler2D shadowDepthMap;
[[vk::binding(3, 0)]] StructuredBuffer<uint4> shadowPageTable;
[[vk::binding(4, 0)]] Sampler2D depthTexture;
[[vk::binding(5, 0)]] Sampler2D viewNormalTexture;
[[vk::binding(6, 0)]] ConstantBuffer<RendererFrameData> frame;
// Match DirectionalVisibilityPass's storage image without optional format features.
[[vk::binding(7, 0), vk::image_format("r32f")]] RWTexture2D<float> visibility;
// Half resolution pre-pass (DIRECTIONAL_VISIBILITY_HALF) and its consumer
// (DIRECTIONAL_VISIBILITY_UPSAMPLE): x visibility (or packed debug colour) of
// the top-left pixel of each 2x2 quad, y that pixel's linear view depth
// (0 for sky).
[[vk::binding(8, 0), vk::image_format("rg32f")]] RWTexture2D<float2> halfVisibility;

float3 decodeOct(float2 e)
{
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0)
        n.xy = (1.0 - abs(n.yx)) * select(n.xy >= 0.0, 1.0, -1.0);
    return normalize(n);
}

// Sun visibility of one full resolution pixel (1 lit, 0 shadowed), or its
// packed debug colour.
float evaluateVisibility(uint2 id, uint width, uint height, float depth)
{
    const float2 uv = (float2(id.xy) + 0.5) / float2(width, height);
    const float4 homogeneousView = mul(float4(uv * 2.0 - 1.0, depth, 1.0), frame.inverseProjection);
    const float4 viewPosition = homogeneousView / homogeneousView.w;
    // Reconstruct the actual surface footprint. Reusing the centre depth
    // assumes a camera-facing plane and underestimates grazing receivers,
    // selecting fine levels that the depth-driven marker never requested.
    // Quad partners match fragment derivatives, including the viewport edge.
    const uint2 rightPixel = uint2(min(id.x ^ 1u, width - 1u), id.y);
    const uint2 downPixel = uint2(id.x, min(id.y ^ 1u, height - 1u));
    const float rightDepth = depthTexture.Load(int3(rightPixel, 0)).r;
    const float downDepth = depthTexture.Load(int3(downPixel, 0)).r;
    // The unprojection is linear before the divide: a partner differs from
    // this pixel by one NDC axis step and its depth. Likewise the view to
    // world transform is affine, so only the view-space offset is rotated.
    const float4 viewRight = homogeneousView +
        frame.inverseProjection[0] * (2.0 * (float(rightPixel.x) - float(id.x)) / float(width)) +
        frame.inverseProjection[2] * ((rightDepth < 0.999999 ? rightDepth : depth) - depth);
    const float4 viewDown = homogeneousView +
        frame.inverseProjection[1] * (2.0 * (float(downPixel.y) - float(id.y)) / float(height)) +
        frame.inverseProjection[2] * ((downDepth < 0.999999 ? downDepth : depth) - depth);
    const float3x3 viewToWorld = float3x3(frame.inverseView[0].xyz, frame.inverseView[1].xyz,
                                          frame.inverseView[2].xyz);
    const float3 worldPosition = mul(viewPosition, frame.inverseView).xyz;
    const float3 worldRight = worldPosition + mul(viewRight.xyz / viewRight.w - viewPosition.xyz, viewToWorld);
    const float3 worldDown = worldPosition + mul(viewDown.xyz / viewDown.w - viewPosition.xyz, viewToWorld);
    const float3 viewNormal = decodeOct(viewNormalTexture.Load(int3(int2(id), 0)).xy);
    const float3 worldNormal = normalize(mul(float4(viewNormal, 0.0), frame.inverseView).xyz);
    const float3 lightDirection = normalize(-frame.lightDirectionIntensity.xyz);
    ShadowSampleDebug debug;
    const float shadow = sampleVirtualShadow(shadowMap, linearShadowMap, shadowDepthMap,
        worldPosition, worldNormal, lightDirection, frame,
        shadowPageTable,
        frame.shadowQuality, id.xy, frame.temporalSampleIndex,
        frame.temporalShadowJitter != 0, worldRight, worldDown, debug);
    // Forward reads the debug colour from here (unpackShadowDebugColor).
    return frame.shadowDebugView != SHADOW_DEBUG_OFF
        ? packShadowDebugColor(shadowDebugColor(frame.shadowDebugView, debug))
        : saturate(1.0 - shadow);
}

float linearViewDepth(float depth)
{
    // Only the z row of the inverse projection matters for view z.
    const float4 position = mul(float4(0.0, 0.0, depth, 1.0), frame.inverseProjection);
    return -position.z / position.w;
}

#if defined(DIRECTIONAL_VISIBILITY_HALF)
// One pixel per 2x2 quad: the sun filter is the cost of this pass, and lit
// or shadowed interiors are smooth enough to interpolate; the upsample
// evaluates the remaining pixels where that is not true.
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint halfWidth, halfHeight, width, height;
    halfVisibility.GetDimensions(halfWidth, halfHeight);
    visibility.GetDimensions(width, height);
    if (id.x >= halfWidth || id.y >= halfHeight) return;
    const uint2 pixel = min(id.xy * 2u, uint2(width, height) - 1u);
    const float depth = depthTexture.Load(int3(int2(pixel), 0)).r;
    if (depth >= 0.999999 || frame.shadowEnabled == 0)
    {
        halfVisibility[id.xy] = float2(1.0, 0.0);
        return;
    }
    halfVisibility[id.xy] = float2(evaluateVisibility(pixel, width, height, depth), linearViewDepth(depth));
}
#elif defined(DIRECTIONAL_VISIBILITY_UPSAMPLE)
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint width, height, halfWidth, halfHeight;
    visibility.GetDimensions(width, height);
    halfVisibility.GetDimensions(halfWidth, halfHeight);
    if (id.x >= width || id.y >= height) return;
    const int2 pixel = int2(id.xy);
    const float depth = depthTexture.Load(int3(pixel, 0)).r;
    if (depth >= 0.999999 || frame.shadowEnabled == 0)
    {
        visibility[pixel] = 1.0;
        return;
    }
    // The quad's own representative was evaluated exactly.
    if (all((id.xy & 1u) == 0u) && frame.shadowDebugView == SHADOW_DEBUG_OFF)
    {
        visibility[pixel] = halfVisibility[id.xy >> 1u].x;
        return;
    }
    if (frame.shadowDebugView == SHADOW_DEBUG_OFF)
    {
        // Bilinear footprint of the representatives (which sit at even
        // pixels), weighted by depth agreement.
        const float viewDepth = linearViewDepth(depth);
        const float tolerance = 0.02 * viewDepth + 0.02;
        const int2 base = (pixel >> 1);
        const float2 fraction = float2(pixel & 1) * 0.5;
        float weightSum = 0.0;
        float valueSum = 0.0;
        float lowest = 1.0;
        float highest = 0.0;
        [unroll] for (uint k = 0u; k < 4u; ++k)
        {
            const int2 offset = int2(k & 1u, k >> 1u);
            const int2 texel = min(base + offset, int2(halfWidth, halfHeight) - 1);
            const float2 sample = halfVisibility[texel];
            const float bilinear = (offset.x != 0 ? fraction.x : 1.0 - fraction.x) *
                                   (offset.y != 0 ? fraction.y : 1.0 - fraction.y);
            if (bilinear <= 0.0 || sample.y <= 0.0 || abs(sample.y - viewDepth) > tolerance)
                continue;
            weightSum += bilinear;
            valueSum += bilinear * sample.x;
            lowest = min(lowest, sample.x);
            highest = max(highest, sample.x);
        }
        // Interpolate inside smooth regions only: at a shadow edge or where no
        // representative shares this surface, evaluate the pixel itself.
        if (weightSum >= 0.5 && highest - lowest <= 0.05)
        {
            visibility[pixel] = valueSum / weightSum;
            return;
        }
    }
    visibility[pixel] = evaluateVisibility(id.xy, width, height, depth);
}
#else
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint width, height;
    visibility.GetDimensions(width, height);
    if (id.x >= width || id.y >= height) return;
    const int2 pixel = int2(id.xy);
    const float depth = depthTexture.Load(int3(pixel, 0)).r;
    if (depth >= 0.999999 || frame.shadowEnabled == 0)
    {
        visibility[pixel] = 1.0;
        return;
    }
    visibility[pixel] = evaluateVisibility(id.xy, width, height, depth);
}
#endif
