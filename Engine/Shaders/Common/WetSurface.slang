// Rain wetness (frame.wetnessParams): porous materials darken and every
// surface smooths; puddles of standing water collect on upward-facing ground
// and turn it into a flat dielectric mirror, optionally rippled by raindrops.
// Shared by forward shading and the visibility-buffer ripple prepass
// (Forward/visibility_ripples.slang), which must produce identical slopes.

float wetHash(float2 p)
{
    p = frac(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return frac(p.x * p.y);
}

float wetValueNoise(float2 p)
{
    const float2 cell = floor(p);
    const float2 f = frac(p);
    const float2 u = f * f * (3.0 - 2.0 * f);
    return lerp(lerp(wetHash(cell), wetHash(cell + float2(1.0, 0.0)), u.x),
                lerp(wetHash(cell + float2(0.0, 1.0)), wetHash(cell + float2(1.0, 1.0)), u.x), u.y);
}

// Low-frequency puddle mask in [0, 1]; world XZ divided by the puddle size.
float wetPuddleNoise(float2 p)
{
    return wetValueNoise(p) * 0.6 + wetValueNoise(p * 2.37 + 17.1) * 0.3 + wetValueNoise(p * 5.11 - 3.7) * 0.1;
}

// Horizontal slope (d height / dx, d height / dz) of expanding raindrop
// rings. Every cell of a unit grid holds one drop that lands at a random
// time and place each cycle; a ring travels up to 0.9 cells, so the 3x3
// neighbourhood is summed and rings cross cell borders. `density` is the
// share of cells whose drop falls this cycle.
//
// `skipIdle` lets a small, branch-friendly program (the visibility ripple
// prepass) skip drops that cannot reach `p` and the cosine outside the crest
// train. The sum is identical either way. Keep it false inside large shaders:
// any branch here made the NVIDIA compiler schedule the whole visibility
// resolve worse, +0.2 to +1.2 ms at 1080p on Bistro.
static const float WetRippleReach = 0.9 + 1.0 / 9.0 - 0.06;

float2 wetRippleLayer(float2 p, float time, float seed, float density, float rate, bool skipIdle = false)
{
    const float2 cell = floor(p);
    const float2 local = p - cell;
    float2 slope = float2(0.0, 0.0);
    [unroll] for (int y = -1; y <= 1; ++y)
    {
        [unroll] for (int x = -1; x <= 1; ++x)
        {
            // Drops land in [0.15, 0.85] of their cell and their crests reach
            // at most WetRippleReach (front 0.9, envelope zero beyond 1 / 9).
            const float2 landingMin = float2(x, y) + 0.15;
            const float2 outside = max(max(landingMin - local, local - (landingMin + 0.7)), 0.0);
            if (skipIdle && dot(outside, outside) >= WetRippleReach * WetRippleReach)
                continue;
            const float2 neighbour = cell + float2(x, y);
            const float phase = wetHash(neighbour + seed);
            const float cycle = time * rate + phase;
            // A new random landing spot and a new chance to fall every cycle.
            const float2 cycleSeed = neighbour + seed + floor(cycle) * 7.31;
            // Branch-free unless skipIdle (see above).
            const float falls = wetHash(cycleSeed + 19.3) > density ? 0.0 : 1.0;
            const float age = frac(cycle);
            const float2 centre = float2(x, y) + 0.15 + 0.7 * float2(wetHash(cycleSeed + 3.1), wetHash(cycleSeed + 7.7));
            const float2 delta = local - centre;
            const float radius = length(delta);
            const float front = age * 0.9;
            // A train of two crests behind the front, fading as the ring grows.
            const float offset = radius - front;
            const float crest = 1.0 - abs(offset + 0.06) * 9.0;
            if (skipIdle && (crest <= 0.0 || falls == 0.0))
                continue;
            const float envelope = saturate(crest) * (1.0 - age) * (1.0 - age);
            const float wave = cos(offset * 55.0) * envelope * falls;
            slope += delta * (radius > 1.0e-4 ? wave / radius : 0.0);
        }
    }
    return slope;
}

// Slope of both raindrop grids at a world XZ position. `rainParams` is
// RendererFrameData.rainParams (x intensity, y frequency, z ripple size);
// `time` is windGustFrequencyTime.z.
float2 wetRippleSlope(float2 worldXZ, float time, float4 rainParams, bool skipIdle = false)
{
    // Frequency raises both how many drop sites are hit per cycle and how
    // fast the cycles run.
    const float frequency = max(rainParams.y, 0.0);
    const float density = saturate((0.25 + 0.75 * rainParams.x) * frequency);
    const float rate = 1.1 * max(sqrt(frequency), 0.1);
    // Two overlapping drop grids: rippleSize apart and 0.6 of it.
    const float2 p = worldXZ / max(rainParams.z, 0.05);
    return wetRippleLayer(p, time, 0.0, density, rate, skipIdle) +
           0.7 * wetRippleLayer(p * 1.7 + 0.37, time * 1.27, 11.0, density, rate, skipIdle);
}
