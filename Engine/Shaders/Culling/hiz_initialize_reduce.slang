// First two levels of a depth pyramid in one dispatch: each thread owns one
// level-1 texel, copies the depth texels it covers into level 0 and writes
// their reduction to level 1. The separate copy dispatch wrote level 0 and
// the first reduce read it straight back; this reads the depth once and
// drops one dispatch and its barrier.
//
// HIZ_REDUCE_MIN=1: closest surface (SSR / glass trace pyramid), else the
// farthest (occlusion culling). The covered range matches hiz_reduce.slang
// and glass_depth_reduce.slang: exactly the source texels inside the
// destination texel's UV range, up to 3x3 on odd sizes.
[[vk::binding(0, 0)]] Sampler2D sourceDepth;
// [0] level 0, [1] level 1.
[[vk::binding(1, 0)]] RWTexture2D<float> levels[2];

[numthreads(8, 8, 1)]
[shader("compute")]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    uint width0, height0, width1, height1;
    levels[0].GetDimensions(width0, height0);
    levels[1].GetDimensions(width1, height1);
    if (any(dispatchThreadId.xy >= uint2(width1, height1)))
        return;
    const int2 size0 = int2(width0, height0);
    const int2 size1 = int2(width1, height1);
    const int2 texel = int2(dispatchThreadId.xy);
    const int2 first = (texel * size0) / size1;
    const int2 last = min(((texel + 1) * size0 + size1 - 1) / size1 - 1, size0 - 1);
#if defined(HIZ_REDUCE_MIN)
    float reduced = 1.0;
#else
    float reduced = 0.0;
#endif
    for (int y = first.y; y <= last.y; ++y)
    {
        for (int x = first.x; x <= last.x; ++x)
        {
            const float depth = sourceDepth.Load(int3(x, y, 0)).r;
            // Neighbouring ranges share an edge on odd sizes; both write the same value.
            levels[0][int2(x, y)] = depth;
#if defined(HIZ_REDUCE_MIN)
            reduced = min(reduced, depth);
#else
            reduced = max(reduced, depth);
#endif
        }
    }
    levels[1][texel] = reduced;
}
