// Rain occlusion map encoding and lookup, shared by the map builder
// (Weather/rain_occlusion.slang), wet surfaces (Forward/forward_pbr.slang,
// Forward/visibility_ripples.slang) and the falling rain (Weather/rain.slang).
//
// A texel stores the height of the highest surface above it as the bits of a
// positive float, so unsigned atomic max orders heights correctly. Zero means
// no geometry at all (open sky). RendererFrameData.rainOcclusion holds the
// map placement: xy world XZ of texel (0, 0), z texel size (m), w resolution
// (0 while no map is valid; everything is then out in the rain).

static const float RainOcclusionHeightOffset = 8192.0;

uint rainOcclusionEncode(float height)
{
    return asuint(clamp(height + RainOcclusionHeightOffset, 1.0, 2.0 * RainOcclusionHeightOffset));
}

float rainOcclusionDecode(uint value)
{
    return asfloat(value) - RainOcclusionHeightOffset;
}

// Highest occluder at a world XZ position, or -infinity outside the map /
// over open sky.
float rainOccluderHeight(Sampler2D<uint> map, float4 placement, float2 worldXZ)
{
    if (placement.w <= 0.0)
        return -1.0e30;
    const int2 texel = int2(floor((worldXZ - placement.xy) / placement.z));
    if (any(texel < 0) || any(texel >= int(placement.w)))
        return -1.0e30;
    const uint value = map.Load(int3(texel, 0));
    return value == 0u ? -1.0e30 : rainOcclusionDecode(value);
}

// How much rain reaches a surface point: 1 under open sky, 0 under a roof,
// awning or balcony, with a soft drip edge. Vertical surfaces step off along
// their normal first, so a facade samples the air in front of it (wet unless
// an eave overhangs it) instead of the roof it belongs to.
float rainExposure(Sampler2D<uint> map, float4 placement, float3 worldPosition, float3 normal)
{
    if (placement.w <= 0.0)
        return 1.0;
    const float texel = placement.z;
    const float2 xz = worldPosition.xz + normal.xz * (1.5 * texel);
    // Bilinear blend of the per-texel verdicts softens the drip line.
    const float2 p = (xz - placement.xy) / texel - 0.5;
    if (any(p < 0.0) || any(p > placement.w - 2.0))
        return 1.0;
    const int2 base = int2(floor(p));
    const float2 f = p - float2(base);
    float verdict[4];
    [unroll] for (int i = 0; i < 4; ++i)
    {
        const uint value = map.Load(int3(base + int2(i & 1, i >> 1), 0));
        // A surface is its own texel's highest point (minus a slope/bump
        // tolerance); anything clearly above it shelters it.
        // An empty texel is open sky.
        const float below = value == 0u ? 1.0e30 : worldPosition.y - rainOcclusionDecode(value);
        verdict[i] = smoothstep(-0.6, -0.25, below);
    }
    return lerp(lerp(verdict[0], verdict[1], f.x), lerp(verdict[2], verdict[3], f.x), f.y);
}
