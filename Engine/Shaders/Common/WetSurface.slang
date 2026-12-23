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

// One landed drop of a grid: `centre` is relative to its cell, the crest
// train sits around `front`, and its amplitude is `strength`, zero when no
// drop falls in the cell this cycle.
struct WetDrop
{
    float2 centre;
    float front;
    float strength;
};

WetDrop wetDropAt(float2 cell, float time, float seed, float density, float rate)
{
    const float cycle = time * rate + wetHash(cell + seed);
    const float2 cycleSeed = cell + seed + floor(cycle) * 7.31;
    const float age = frac(cycle);
    WetDrop drop;
    drop.centre = 0.15 + 0.7 * float2(wetHash(cycleSeed + 3.1), wetHash(cycleSeed + 7.7));
    drop.front = age * 0.9;
    drop.strength = wetHash(cycleSeed + 19.3) > density ? 0.0 : (1.0 - age) * (1.0 - age);
    return drop;
}

// The drop's slope at `delta` from its landing spot, as wetRippleLayer sums it.
float2 wetDropSlope(float2 delta, float front, float strength)
{
    const float radius = length(delta);
    const float offset = radius - front;
    const float crest = 1.0 - abs(offset + 0.06) * 9.0;
    if (crest <= 0.0 || radius <= 1.0e-4)
        return float2(0.0, 0.0);
    return delta * (cos(offset * 55.0) * saturate(crest) * strength / radius);
}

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
            // The crests of this cycle lie between front - 0.06 -+ 1 / 9 from
            // a landing spot inside the box above: no spot of it can reach `p`
            // when the nearest is beyond them or the farthest inside. This
            // needs only the phase; the spot and the chance to fall cost
            // three more hashes and a square root.
            if (skipIdle)
            {
                const float crestCentre = frac(cycle) * 0.9 - 0.06;
                const float outer = crestCentre + 1.0 / 9.0 + 1.0e-4;
                const float inner = crestCentre - 1.0 / 9.0 - 1.0e-4;
                const float2 farthest = max(abs(local - landingMin), abs(local - (landingMin + 0.7)));
                if (outer <= 0.0 || dot(outside, outside) >= outer * outer ||
                    (inner > 0.0 && dot(farthest, farthest) <= inner * inner))
                    continue;
            }
            // A new random landing spot and a new chance to fall every cycle.
            const float2 cycleSeed = neighbour + seed + floor(cycle) * 7.31;
            // Branch-free unless skipIdle (see above).
            const float falls = wetHash(cycleSeed + 19.3) > density ? 0.0 : 1.0;
            if (skipIdle && falls == 0.0)
                continue;
            const float age = frac(cycle);
            const float2 centre = float2(x, y) + 0.15 + 0.7 * float2(wetHash(cycleSeed + 3.1), wetHash(cycleSeed + 7.7));
            const float2 delta = local - centre;
            const float radius = length(delta);
            const float front = age * 0.9;
            // A train of two crests behind the front, fading as the ring grows.
            const float offset = radius - front;
            const float crest = 1.0 - abs(offset + 0.06) * 9.0;
            if (skipIdle && crest <= 0.0)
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

// Ripple level of detail. The rings repeat every 2 pi / 55 drop cells (about
// 3.4 cm at the default 0.3 m ripple size), finer than a pixel a few metres
// down a street at grazing angles; summed there they only alias into
// sparkle that TAA cannot settle, at the full cost of the drop loop. Each
// grid fades out while the pixel grows from half its ring wavelength to a
// whole one, and the slope variance no longer resolved widens the puddle's
// GGX lobe instead (wetRippleLodAlphaSquared), as specular AA does for
// normal maps.

// World size of a pixel on the surface: the geometric mean of its two axes,
// the one along the view stretched by 1 / n.v. `pixelAngle` is the view
// angle of one pixel, 2 / (projection[1][1] * height).
float wetPixelFootprint(float distance, float pixelAngle, float nDotV)
{
    return distance * pixelAngle * rsqrt(max(abs(nDotV), 0.05));
}

// 1 while a pixel spans at most half a ring wavelength of a grid with drop
// cells `cellSize` metres apart, 0 from a whole wavelength on.
float wetRippleGridFade(float footprint, float cellSize)
{
    const float wavelength = cellSize * (6.28318530718 / 55.0);
    return saturate(2.0 - 2.0 * footprint / wavelength);
}

// Weight of the coarse and the fine grid at this footprint. The coarse one
// has the longer wavelength, so both are zero when it is.
float2 wetRippleGridFades(float footprint, float4 rainParams)
{
    const float size = max(rainParams.z, 0.05);
    return float2(wetRippleGridFade(footprint, size), wetRippleGridFade(footprint, size / 1.7));
}

// Position in drop cells of the coarse (0) or fine (1) grid.
float2 wetRippleGridPosition(float2 worldXZ, float4 rainParams, uint grid)
{
    const float2 p = worldXZ / max(rainParams.z, 0.05);
    return grid == 0u ? p : p * 1.7 + 0.37;
}

// Share of cells hit per cycle, and cycles per second.
void wetRippleRates(float4 rainParams, out float density, out float rate)
{
    const float frequency = max(rainParams.y, 0.0);
    density = saturate((0.25 + 0.75 * rainParams.x) * frequency);
    rate = 1.1 * max(sqrt(frequency), 0.1);
}

// wetRippleSlope with each grid faded by the pixel footprint (metres). With
// skipIdle a grid that has faded out is not evaluated at all.
float2 wetRippleSlopeLod(float2 worldXZ, float time, float4 rainParams, float footprint, bool skipIdle = false)
{
    const float frequency = max(rainParams.y, 0.0);
    const float density = saturate((0.25 + 0.75 * rainParams.x) * frequency);
    const float rate = 1.1 * max(sqrt(frequency), 0.1);
    const float size = max(rainParams.z, 0.05);
    const float2 p = worldXZ / size;
    const float coarse = wetRippleGridFade(footprint, size);
    const float fine = wetRippleGridFade(footprint, size / 1.7);
    float2 slope = float2(0.0, 0.0);
    if (!skipIdle || coarse > 0.0)
        slope += coarse * wetRippleLayer(p, time, 0.0, density, rate, skipIdle);
    if (!skipIdle || fine > 0.0)
        slope += (0.7 * fine) * wetRippleLayer(p * 1.7 + 0.37, time * 1.27, 11.0, density, rate, skipIdle);
    return slope;
}

// Mean squared slope of one drop grid at full density, measured over space
// and time (the rings are sparse: most of the surface is still water).
static const float WetRippleMeanSquaredSlope = 0.0049;

// GGX alpha^2 to add to a puddle for the ripple slope the pixel no longer
// resolves; `strength` is the normal scale the slope is applied with
// (0.16 * wetnessParams.w in forward shading).
float wetRippleLodAlphaSquared(float footprint, float4 rainParams, float strength)
{
    const float frequency = max(rainParams.y, 0.0);
    const float density = saturate((0.25 + 0.75 * rainParams.x) * frequency);
    const float size = max(rainParams.z, 0.05);
    const float coarseLost = 1.0 - wetRippleGridFade(footprint, size);
    const float fineLost = 1.0 - wetRippleGridFade(footprint, size / 1.7);
    // The fine grid is summed at 0.7 of the coarse one's amplitude.
    return WetRippleMeanSquaredSlope * density * strength * strength * (coarseLost * coarseLost + 0.49 * fineLost * fineLost);
}
