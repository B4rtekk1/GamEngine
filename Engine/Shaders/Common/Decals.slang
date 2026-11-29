// Projected decals (Engine/Renderer/Decals/DecalFrame.h, DecalComponent).
//
// A decal is a box: every opaque surface inside it takes the decal's albedo,
// normal, roughness/metallic and emission before it is lit, so the decal is
// shadowed, reflected and made wet exactly like the material under it. The
// CPU bins the boxes into a camera-centred world XZ grid (frame.decalGrid);
// a pixel walks only the decals listed in its own cell.
import Common.SceneData;

static const uint MaxDecalTextures = 64u;

static const uint DECAL_SHAPE_TEXTURE = 0u;
static const uint DECAL_SHAPE_BULLET_HOLE = 1u;
static const uint DECAL_SHAPE_SCORCH = 2u;
static const uint DECAL_SHAPE_BLOOD = 3u;
static const uint DECAL_SHAPE_DIRT = 4u;
static const uint DECAL_SHAPE_CRACK = 5u;

static const uint DECAL_CHANNEL_ALBEDO = 1u;
static const uint DECAL_CHANNEL_NORMAL = 2u;
static const uint DECAL_CHANNEL_ROUGHNESS_METALLIC = 4u;
static const uint DECAL_CHANNEL_EMISSIVE = 8u;

// Mirrors Engine::Decals::GpuDecal.
struct DecalData
{
    // Rows of the affine world-to-decal transform; the box is [-0.5, 0.5]^3.
    float4 worldToDecal[3];
    // rgb linear tint, a opacity.
    float4 colorOpacity;
    // x roughness, y metallic, z normal strength, w angle-fade cosine.
    float4 surface;
    // xyz world decal +Y (the way it faces), w edge fade.
    float4 projection;
    // x albedo slot, y normal slot (-1: none), z shape, w channel mask.
    int4 textures;
    // rgb emission, w procedural seed.
    float4 emissiveSeed;
};

[[vk::binding(33, 0)]] StructuredBuffer<DecalData> decals;
[[vk::binding(34, 0)]] Sampler2D decalTextures[MaxDecalTextures];
// (offset, count) per grid cell, then the decal indices the offsets address.
[[vk::binding(35, 0)]] StructuredBuffer<uint> decalGrid;

// One decal's look at a point, before its opacity and fades.
struct DecalSample
{
    float3 albedo;
    float alpha;
    // Tangent-space slope (decal X, decal Z) of the decal's relief.
    float2 slope;
    float roughness;
    float emission;
};

float decalHash(float2 p)
{
    p = frac(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return frac(p.x * p.y);
}

float2 decalHash2(float2 p)
{
    const float n = decalHash(p);
    return float2(n, decalHash(p + n + 17.17));
}

float decalNoise(float2 p)
{
    const float2 i = floor(p);
    const float2 f = frac(p);
    const float2 u = f * f * (3.0 - 2.0 * f);
    return lerp(lerp(decalHash(i), decalHash(i + float2(1.0, 0.0)), u.x),
                lerp(decalHash(i + float2(0.0, 1.0)), decalHash(i + float2(1.0, 1.0)), u.x), u.y);
}

float decalFbm(float2 p)
{
    float sum = 0.0;
    float amplitude = 0.5;
    [unroll] for (uint octave = 0u; octave < 4u; ++octave)
    {
        sum += decalNoise(p) * amplitude;
        p = p * 2.07 + float2(13.1, 7.3);
        amplitude *= 0.5;
    }
    return sum;
}

// Distance to the nearest cell edge of a jittered Voronoi pattern (F2 - F1).
float decalVoronoiEdge(float2 p, float seed)
{
    const float2 cell = floor(p);
    float first = 8.0;
    float second = 8.0;
    [unroll] for (int y = -1; y <= 1; ++y)
        [unroll] for (int x = -1; x <= 1; ++x)
        {
            const float2 neighbour = cell + float2(x, y);
            const float2 site = neighbour + decalHash2(neighbour + seed);
            const float d = length(site - p);
            if (d < first)
            {
                second = first;
                first = d;
            }
            else if (d < second)
            {
                second = d;
            }
        }
    return second - first;
}

// p in [-1, 1]^2 across the decal; `seed` varies every shape.
DecalSample bulletHole(float2 p, float seed, float roughness)
{
    const float r = length(p);
    const float angle = atan2(p.y, p.x);
    const float2 direction = r > 1.0e-4 ? p / r : float2(0.0, 0.0);
    const float jag = decalNoise(float2(angle * 2.5 + seed, seed * 0.37));
    const float hole = 0.15 * (0.8 + 0.45 * jag);
    const float crater = 0.42 * (0.85 + 0.3 * decalNoise(float2(angle * 4.0 - seed, 3.1)));

    DecalSample s;
    // Radial chips and cracks out of the crater.
    const float spokes = pow(saturate(decalNoise(float2(angle * 9.0 + seed * 1.7, r * 1.5))), 6.0) *
                         saturate(1.0 - r) * step(hole, r);
    // Powder burn: a soot halo that frays at its edge.
    const float soot = saturate(1.0 - smoothstep(0.2, 0.95, r + (decalFbm(p * 3.0 + seed) - 0.5) * 0.35)) * 0.65;
    const float craterMask = 1.0 - smoothstep(crater * 0.85, crater, r);
    const float holeMask = 1.0 - smoothstep(hole * 0.8, hole, r);
    // Torn rim catches light slightly brighter than the soot around it.
    const float rim = smoothstep(hole, hole * 1.25, r) * (1.0 - smoothstep(hole * 1.25, crater, r));
    s.albedo = lerp(float3(0.045, 0.04, 0.035), float3(0.11, 0.1, 0.09), rim * 0.6);
    s.albedo = lerp(s.albedo, float3(0.005, 0.005, 0.005), holeMask);
    s.alpha = saturate(max(max(soot, craterMask * 0.9), max(holeMask, spokes * 0.8)));
    // A bowl: the slope tilts towards the centre inside the crater; the rim
    // is thrown up just outside it.
    const float bowl = craterMask * (1.0 - holeMask) * (1.0 - (r - hole) / max(crater - hole, 1.0e-3));
    const float lip = smoothstep(crater * 0.8, crater, r) * (1.0 - smoothstep(crater, crater * 1.25, r));
    s.slope = -direction * (bowl * 1.4 - lip * 0.6) + direction.yx * float2(-1.0, 1.0) * spokes * 0.4;
    s.roughness = lerp(roughness, 0.95, holeMask);
    // Fresh impacts glow at the very edge of the hole.
    s.emission = holeMask * 0.25 + (1.0 - smoothstep(hole, hole * 1.6, r)) * (1.0 - holeMask);
    return s;
}

DecalSample scorch(float2 p, float seed, float roughness)
{
    const float r = length(p);
    const float angle = atan2(p.y, p.x);
    const float frayed = r + (decalFbm(p * 2.2 + seed) - 0.5) * 0.55 +
                         (decalNoise(float2(angle * 7.0 + seed, 0.0)) - 0.5) * 0.25;
    DecalSample s;
    const float core = 1.0 - smoothstep(0.05, 0.75, frayed);
    s.alpha = saturate((1.0 - smoothstep(0.45, 1.0, frayed)) * 0.95);
    s.albedo = lerp(float3(0.06, 0.045, 0.035), float3(0.012, 0.01, 0.009), core);
    s.slope = (decalFbm(p * 9.0 + seed) - 0.5).xx * 0.3;
    s.roughness = lerp(roughness, 1.0, 0.8);
    // Embers survive in the centre of a fresh blast.
    s.emission = pow(core, 3.0) * decalNoise(p * 12.0 + seed);
    return s;
}

DecalSample blood(float2 p, float seed, float roughness)
{
    // A main pool and satellite droplets as metaballs.
    float field = 0.55 / max(dot(p, p) * 3.0 + 0.05, 1.0e-3) * (0.7 + 0.6 * decalFbm(p * 3.0 + seed));
    [unroll] for (uint i = 0u; i < 7u; ++i)
    {
        const float2 h = decalHash2(float2(seed, float(i) * 3.17));
        const float2 centre = (h * 2.0 - 1.0) * 0.8;
        const float size = 0.0025 + 0.012 * decalHash(h + 1.3);
        field += size / max(dot(p - centre, p - centre), 1.0e-4);
    }
    DecalSample s;
    const float coverage = smoothstep(0.9, 1.25, field);
    s.alpha = coverage * (1.0 - smoothstep(0.85, 1.0, length(p)));
    const float thickness = saturate((field - 1.0) * 0.5);
    s.albedo = lerp(float3(0.16, 0.006, 0.004), float3(0.06, 0.002, 0.002), thickness);
    // Surface tension rounds each drop's edge.
    s.slope = (1.0 - thickness) * coverage * normalize(p + 1.0e-4) * 0.25;
    s.roughness = lerp(0.12, roughness, 0.15 * (1.0 - thickness));
    s.emission = 0.0;
    return s;
}

DecalSample dirt(float2 p, float seed, float roughness)
{
    const float n = decalFbm(p * 2.5 + seed);
    const float grain = decalNoise(p * 24.0 + seed);
    DecalSample s;
    s.alpha = saturate((n - 0.35) * 2.2) * (1.0 - smoothstep(0.55, 1.0, length(p))) * (0.75 + 0.25 * grain);
    s.albedo = lerp(float3(0.12, 0.09, 0.06), float3(0.07, 0.055, 0.04), grain);
    s.slope = (float2(decalNoise(p * 18.0 + seed), decalNoise(p * 18.0 - seed)) - 0.5) * 0.35;
    s.roughness = lerp(roughness, 1.0, 0.7);
    s.emission = 0.0;
    return s;
}

DecalSample crack(float2 p, float seed, float roughness)
{
    const float r = length(p);
    // Larger cells near the impact centre fracture into finer ones outwards.
    const float scale = lerp(3.0, 7.0, r);
    const float edge = decalVoronoiEdge(p * scale + decalFbm(p * 4.0 + seed) * 0.6, seed);
    const float width = lerp(0.12, 0.03, r);
    const float line = 1.0 - smoothstep(width * 0.5, width, edge);
    const float falloff = 1.0 - smoothstep(0.4, 1.0, r + (decalNoise(p * 5.0 + seed) - 0.5) * 0.4);
    DecalSample s;
    s.alpha = line * falloff;
    s.albedo = float3(0.03, 0.028, 0.026);
    // Each crack is a narrow groove across its edge direction.
    const float2 gradient = float2(decalVoronoiEdge(p * scale + float2(0.01, 0.0), seed) - edge,
                                   decalVoronoiEdge(p * scale + float2(0.0, 0.01), seed) - edge) * 100.0;
    s.slope = -gradient * line * 0.15;
    s.roughness = lerp(roughness, 1.0, 0.5);
    s.emission = 0.0;
    return s;
}

// Mip level of a decal texture: the image texels one screen pixel covers.
float decalTextureLod(uint slot, float uvPerPixel)
{
    uint width, height;
    decalTextures[NonUniformResourceIndex(slot)].GetDimensions(width, height);
    return log2(max(uvPerPixel * float(max(width, height)), 1.0e-4));
}

DecalSample sampleDecal(DecalData decal, float2 uv, float uvPerPixel)
{
    const uint shape = uint(decal.textures.z);
    const float seed = decal.emissiveSeed.w;
    const float roughness = decal.surface.x;
    // Procedural shapes work in p = [-1, 1]^2 with +y towards the image's
    // bottom (decal -Z); their slopes flip to the (decal X, decal Z) frame.
    const float2 p = uv * 2.0 - 1.0;
    if (shape != DECAL_SHAPE_TEXTURE)
    {
        DecalSample procedural;
        if (shape == DECAL_SHAPE_BULLET_HOLE)
            procedural = bulletHole(p, seed, roughness);
        else if (shape == DECAL_SHAPE_SCORCH)
            procedural = scorch(p, seed, roughness);
        else if (shape == DECAL_SHAPE_BLOOD)
            procedural = blood(p, seed, roughness);
        else if (shape == DECAL_SHAPE_DIRT)
            procedural = dirt(p, seed, roughness);
        else
            procedural = crack(p, seed, roughness);
        procedural.slope.y = -procedural.slope.y;
        return procedural;
    }

    DecalSample s;
    s.albedo = 1.0;
    s.alpha = 1.0;
    s.slope = 0.0;
    s.roughness = roughness;
    s.emission = 1.0;
    if (decal.textures.x >= 0)
    {
        const uint slot = uint(decal.textures.x);
        const float4 texel = decalTextures[NonUniformResourceIndex(slot)].SampleLevel(
            uv, decalTextureLod(slot, uvPerPixel));
        s.albedo = texel.rgb;
        s.alpha = texel.a;
    }
    if (decal.textures.y >= 0)
    {
        const uint slot = uint(decal.textures.y);
        const float2 mapped = decalTextures[NonUniformResourceIndex(slot)].SampleLevel(
            uv, decalTextureLod(slot, uvPerPixel)).rg * 2.0 - 1.0;
        s.slope = mapped;
        // A normal-only decal paints its relief wherever the map is not flat.
        if (decal.textures.x < 0)
            s.alpha = saturate(length(mapped) * 4.0);
    }
    return s;
}

// The decal surface state the PBR shading continues with.
struct DecalSurface
{
    float3 albedo;
    float roughness;
    float metallic;
    float3 normal;
    float3 emissive;
};

// Applies every decal of this point's grid cell, in paint order.
// `metresPerPixel` is the world size of one screen pixel at the point.
void applyDecals(RendererFrameData frame, float3 worldPosition, float3 geometricNormal, float metresPerPixel,
                        inout DecalSurface surface)
{
    if (frame.decalGrid.w < 0.5)
        return;
    const float cellsPerAxis = frame.decalGrid.w;
    const float2 cell = floor((worldPosition.xz - frame.decalGrid.xy) / frame.decalGrid.z);
    if (any(cell < 0.0) || any(cell >= cellsPerAxis))
        return;
    const uint axis = uint(cellsPerAxis);
    const uint cellIndex = uint(cell.y) * axis + uint(cell.x);
    const uint referenceBase = axis * axis * 2u;
    const uint offset = decalGrid[cellIndex * 2u];
    const uint count = decalGrid[cellIndex * 2u + 1u];
    const float4 position = float4(worldPosition, 1.0);
    [loop] for (uint i = 0u; i < count; ++i)
    {
        const DecalData decal = decals[decalGrid[referenceBase + offset + i]];
        const float3 local = float3(dot(decal.worldToDecal[0], position), dot(decal.worldToDecal[1], position),
                                    dot(decal.worldToDecal[2], position));
        if (any(abs(local) > 0.5))
            continue;
        // Fade on surfaces turned away from the decal, so it never smears
        // down the side of a wall or onto the back of a thin object.
        const float facing = dot(geometricNormal, decal.projection.xyz);
        const float angleFade = smoothstep(decal.surface.w, lerp(decal.surface.w, 1.0, 0.35), facing);
        if (angleFade <= 0.0)
            continue;
        const float edge = decal.projection.w;
        const float depthFade = edge > 0.0 ? 1.0 - smoothstep(1.0 - edge, 1.0, abs(local.y) * 2.0) : 1.0;
        // Image U along decal +X, image up along decal +Z.
        const float2 uv = float2(local.x + 0.5, 0.5 - local.z);
        const float3 axisX = decal.worldToDecal[0].xyz;
        const float uvPerPixel = metresPerPixel * length(axisX);
        const DecalSample s = sampleDecal(decal, uv, uvPerPixel);
        const float alpha = saturate(s.alpha * decal.colorOpacity.a) * angleFade * depthFade;
        if (alpha <= 1.0e-3)
            continue;
        const uint channels = uint(decal.textures.w);
        if ((channels & DECAL_CHANNEL_ALBEDO) != 0u)
            surface.albedo = lerp(surface.albedo, s.albedo * decal.colorOpacity.rgb, alpha);
        if ((channels & DECAL_CHANNEL_ROUGHNESS_METALLIC) != 0u)
        {
            surface.roughness = lerp(surface.roughness, s.roughness, alpha);
            surface.metallic = lerp(surface.metallic, decal.surface.y, alpha);
        }
        if ((channels & DECAL_CHANNEL_NORMAL) != 0u && decal.surface.z > 0.0 && any(s.slope != 0.0))
        {
            // Tilt the surface's own normal by the decal relief, along the
            // decal's axes projected onto the surface.
            const float3 tangent = normalize(axisX - surface.normal * dot(surface.normal, axisX));
            const float3 bitangent = cross(surface.normal, tangent) * -1.0;
            surface.normal = normalize(surface.normal +
                                       (tangent * s.slope.x + bitangent * s.slope.y) * (decal.surface.z * alpha));
        }
        if ((channels & DECAL_CHANNEL_EMISSIVE) != 0u)
            surface.emissive += decal.emissiveSeed.rgb * (s.emission * alpha);
    }
}
