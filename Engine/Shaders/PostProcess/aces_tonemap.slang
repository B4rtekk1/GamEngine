// Final camera and display transform: lens effects on the scene-referred HDR
// image (motion blur, depth of field, chromatic aberration), exposure, white
// balance and grading, the AgX or ACES display curve, vignette and dither.
struct TonemapVertexOutput
{
    float4 position : SV_Position;
    [[vk::location(0)]] float2 uv;
};

[shader("vertex")]
TonemapVertexOutput vertexMain(uint vertexIndex : SV_VertexID)
{
    TonemapVertexOutput output;
    float2 position = float2((vertexIndex << 1) & 2, vertexIndex & 2);
    output.uv = position;
    output.position = float4(position * 2.0 - 1.0, 0.0, 1.0);
    return output;
}

[[vk::binding(0, 0)]]
Sampler2D hdrImage;
[[vk::binding(1, 0)]]
Sampler2D bloomImage;
// Screen motion in UV, including the TAA jitter delta (under one pixel).
[[vk::binding(2, 0)]]
Sampler2D velocityImage;
// Linear view depth of the displayed frame (the TAA resolve writes it).
[[vk::binding(3, 0)]]
Sampler2D depthImage;
// 1x1 adapted scene luminance from auto_exposure.
[[vk::binding(4, 0)]]
Sampler2D exposureImage;

// Optical sight picture-in-picture: the narrow scope camera's HDR image,
// square, covering the lens diameter (valid when scopePicture is 1).
[[vk::binding(5, 0)]]
Sampler2D scopeImage;

struct TonemapSettings
{
    // Exposure compensation in stops, added to the metered exposure.
    float exposure;
    float applyGamma;
    // Contrast-adaptive sharpening strength in [0, 1] for moving pixels;
    // zero disables it.
    float sharpness;
    // 1 when exposureImage holds a metered luminance.
    float autoExposure;
    // 0: AgX, 1: luminance-preserving ACES.
    float tonemapper;
    float contrast;
    float saturation;
    float temperature;
    float tint;
    float vignette;
    float chromaticAberration;
    // Shutter fraction; 0 disables motion blur (also without velocity).
    float motionBlur;
    // 1 when depth of field is enabled and depthImage is valid.
    float depthOfField;
    float focusDistance;
    float aperture;
    float maxBlurPixels;
    // Weight of the summed bloom mip chain (BloomPass).
    float bloom;
    // Optical sight: magnification inside the lens (0 disables), lens radius
    // as a fraction of the screen height, 1 to draw the reticle.
    float scopeMagnification;
    float scopeRadius;
    float scopeReticle;
    // 1 when scopeImage holds this frame's scope view.
    float scopePicture;
    // Eye position against the exit pupil: lateral offset in lens radii
    // (x right, y up) and the eye relief error 0..1.
    float scopeEyeOffsetX;
    float scopeEyeOffsetY;
    float scopeEyeRelief;
    // Lens centre from the screen centre, in screen heights (x right, y down):
    // where the weapon's axis meets the screen.
    float scopeCentreX;
    float scopeCentreY;
    // Imaging sensor that replaces the display transform. sensorMode: 0 off;
    // 1..5 thermal vision (Common/Thermal.slang encodes the source) with the
    // white hot, black hot, ironbow, green hot or rainbow palette; 6 / 7 night vision
    // (image intensifier) with a green or white phosphor.
    // Thermal: param0/param1 the displayed range (C), param2 detail enhancement;
    // it also reuses focusDistance as the imager's vertical lines (0 = native),
    // aperture as the zoom that narrows the field of view and maxBlurPixels as
    // the frame shape (0 none, 1 rounded rectangle, 2 circle).
    // Night vision: param0 gain (EV), param1 halo strength, param2 tube mask.
    float sensorMode;
    float sensorParam0;
    float sensorParam1;
    float sensorNoise;
    float sensorParam2;
    // Frame counter that animates the sensor noise.
    float sensorTime;
};

[[vk::push_constant]]
ConstantBuffer<TonemapSettings> settings;

// Effects compiled into this pipeline (TonemapPass::Feature). The fragment
// shader is register bound: code of effects that are off cost every pixel
// half of the pass even though it never ran.
static const uint TonemapFeatureOptics = 1u;     // optical sight, thermal and night vision
static const uint TonemapFeatureMotionBlur = 2u;
static const uint TonemapFeatureDepthOfField = 4u;
static const uint TonemapFeatureSharpen = 8u;
[[vk::constant_id(0)]] const uint TonemapFeatures = 15u;

bool tonemapHas(uint feature)
{
    return (TonemapFeatures & feature) != 0u;
}

struct TonemapFragmentInput
{
    float4 position : SV_Position;
    [[vk::location(0)]] float2 uv;
};

struct TonemapFragmentOutput
{
    [[vk::location(0)]] float4 color : SV_Target;
};

static const float MiddleGrey = 0.18;
static const float3 LuminanceWeights = float3(0.2126, 0.7152, 0.0722);

float luminance(float3 color)
{
    return dot(color, LuminanceWeights);
}

float3 acesFilm(float3 color)
{
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((color * (a * color + b)) /
                 (color * (c * color + d) + e), 0.0, 1.0);
}

// Applying a curve independently to R, G and B drives very bright coloured
// emitters toward white.  Compress scene luminance instead, then rescale the
// original linear colour; bloom can stay HDR while neon retains its hue.
float3 acesFilmLuminancePreserving(float3 color)
{
    const float sceneLuminance = luminance(color);
    if (sceneLuminance <= 1.0e-5)
        return 0.0;

    const float mappedLuminance = acesFilm(float3(sceneLuminance)).x;
    return color * (mappedLuminance / sceneLuminance);
}

// AgX (Troy Sobotka), in Benjamin Wrensch's polynomial fit. The inset
// matrix mixes a little of every channel into the others before the log
// curve, so saturated light that overexposes desaturates smoothly to white
// instead of clipping to a flat, garish primary. Returns linear sRGB.
float3 agxContrast(float3 x)
{
    const float3 x2 = x * x;
    const float3 x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

// With `displayEncoded` the result stays in AgX's display encoding instead:
// the closing pow(2.2) and a following manual pow(1 / 2.2) gamma cancel.
float3 agx(float3 color, bool displayEncoded)
{
    const float3x3 inset = float3x3(
        0.842479062253094, 0.0423282422610123, 0.0423756549057051,
        0.0784335999999992, 0.878468636469772, 0.0784336,
        0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    const float3x3 outset = float3x3(
        1.19687900512017, -0.0528968517574562, -0.0529716355144438,
        -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
        -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    const float minEv = -12.47393;
    const float maxEv = 4.026069;
    float3 encoded = mul(max(color, 0.0), inset);
    encoded = clamp(log2(max(encoded, 1.0e-10)), minEv, maxEv);
    encoded = (encoded - minEv) / (maxEv - minEv);
    encoded = agxContrast(encoded);
    // Base AgX is deliberately flat; on its own it left sunlit and shadowed
    // surfaces too close together. This look adds contrast around middle grey
    // (0.18 encodes to ~0.5, so the metered exposure is unchanged) and
    // restores some of the saturation the inset removed, like Blender's
    // "Punchy" look without its overall darkening.
    const float lookPivot = 0.5;
    const float lookContrast = 1.35;
    const float lookSaturation = 1.25;
    encoded = lookPivot * pow(max(encoded, 0.0) / lookPivot, lookContrast);
    const float encodedLuma = dot(encoded, LuminanceWeights);
    encoded = encodedLuma + lookSaturation * (encoded - encodedLuma);
    const float3 display = saturate(mul(encoded, outset));
    return displayEncoded ? display : pow(display, 2.2);
}

float3 compressHdr(float3 color) { return color / (1.0 + color); }
float3 expandHdr(float3 color) { return color / max(1.0 - color, 1.0e-4); }

// AMD CAS-style sharpening on the cross neighbourhood. The weight falls off
// where the local range is already near black or white, so edges do not
// ring and flat areas are left untouched. Runs in a Reinhard-compressed
// space so bright HDR texels cannot dominate it.
float3 sharpenedHdr(int2 pixel, float sharpness)
{
    uint width, height;
    hdrImage.GetDimensions(width, height);
    const int2 lastPixel = int2(width, height) - 1;
    const float3 c = compressHdr(max(hdrImage.Load(int3(pixel, 0)).rgb, 0.0));
    const float3 n = compressHdr(max(hdrImage.Load(int3(clamp(pixel + int2(0, -1), 0, lastPixel), 0)).rgb, 0.0));
    const float3 s = compressHdr(max(hdrImage.Load(int3(clamp(pixel + int2(0, 1), 0, lastPixel), 0)).rgb, 0.0));
    const float3 w = compressHdr(max(hdrImage.Load(int3(clamp(pixel + int2(-1, 0), 0, lastPixel), 0)).rgb, 0.0));
    const float3 e = compressHdr(max(hdrImage.Load(int3(clamp(pixel + int2(1, 0), 0, lastPixel), 0)).rgb, 0.0));
    const float3 minimum = min(c, min(min(n, s), min(w, e)));
    const float3 maximum = max(c, max(max(n, s), max(w, e)));
    const float3 amplitude = sqrt(saturate(min(minimum, 1.0 - maximum) / max(maximum, 1.0e-5)));
    const float3 weight = -amplitude * lerp(0.125, 0.2, sharpness);
    const float3 sharpened = (c + (n + s + w + e) * weight) / (1.0 + 4.0 * weight);
    // The negative weights extrapolate past the cross neighbourhood: a bright
    // texel among dark ones would saturate to 1.0, which expandHdr maps to a
    // 1e4 white dot. Staying inside the local range removes the overshoot.
    return expandHdr(clamp(sharpened, minimum, maximum));
}

float interleavedGradientNoise(float2 pixel)
{
    return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}

// Circle of confusion in pixels. A thin lens blurs in proportion to
// |1/focus - 1/depth|; scaling by the focus distance makes `aperture` the
// blur of the far background as a fraction of maxBlurPixels.
float circleOfConfusion(float depth)
{
    const float focus = max(settings.focusDistance, 0.05);
    const float defocus = abs(1.0 - focus / max(depth, 1.0e-3));
    return min(defocus * settings.aperture, 1.0) * settings.maxBlurPixels;
}

// Gather depth of field on a 24-tap Vogel disc. A tap contributes where its
// own blur disc reaches this pixel; a tap behind the receiver is limited to
// the receiver's blur, so an out-of-focus background never smears over a
// sharp foreground silhouette.
float3 depthOfField(float2 uv, float2 texel, float noise)
{
    // The TAA resolve stores moving pixels with a negative sign.
    const float centreDepth = abs(depthImage.SampleLevel(uv, 0.0).r);
    const float centreCoc = circleOfConfusion(centreDepth);
    const float3 centre = hdrImage.SampleLevel(uv, 0.0).rgb;
    // Foreground taps can blur over a sharp pixel, so search the full radius.
    const float searchRadius = settings.maxBlurPixels * min(settings.aperture, 1.0);
    if (searchRadius < 0.5)
        return centre;
    float3 sum = centre;
    float weightSum = 1.0;
    const uint TapCount = 24u;
    const float goldenAngle = 2.39996323;
    [loop] for (uint tap = 0u; tap < TapCount; ++tap)
    {
        const float radius = sqrt((float(tap) + 0.5) / float(TapCount)) * max(centreCoc, searchRadius * 0.5);
        const float angle = (float(tap) + noise) * goldenAngle;
        const float2 offset = float2(cos(angle), sin(angle)) * radius;
        const float2 tapUv = uv + offset * texel;
        const float tapDepth = abs(depthImage.SampleLevel(tapUv, 0.0).r);
        float tapCoc = circleOfConfusion(tapDepth);
        if (tapDepth > centreDepth)
            tapCoc = min(tapCoc, centreCoc);
        const float weight = saturate(tapCoc - radius + 1.0);
        sum += hdrImage.SampleLevel(tapUv, 0.0).rgb * weight;
        weightSum += weight;
    }
    return sum / weightSum;
}

// Blur along this pixel's motion over the open-shutter interval. Taps are
// centred on the pixel, so a moving object smears both ways like a real
// exposure and the image does not shift.
float3 motionBlur(float2 uv, float2 motionUv, float noise)
{
    const uint TapCount = 10u;
    float3 sum = 0.0;
    [loop] for (uint tap = 0u; tap < TapCount; ++tap)
    {
        const float t = (float(tap) + noise) / float(TapCount) - 0.5;
        sum += hdrImage.SampleLevel(uv + motionUv * t, 0.0).rgb;
    }
    return sum / float(TapCount);
}

// Radial colour split towards the frame edge, as a cheap lens would.
// Scope view seen through the eyepiece: slight barrel distortion and lateral
// colour towards the rim, like a real ocular. `offset` is in lens radii.
// The scope view's half edge spans ScopeOverscan lens radii, so the reads
// out to ~1.05 radii at the rim stay inside it (ScopeOverscan in
// renderer_backend_frame.inl must match).
static const float ScopeOverscan = 1.06;
float3 sampleScopePicture(float2 offset)
{
    const float r2 = dot(offset, offset);
    const float2 distorted = offset * (1.0 + 0.045 * r2);
    const float fringe = 0.006 * r2;
    const float toUv = 0.5 / ScopeOverscan;
    const float2 centre = distorted * toUv + 0.5;
    const float2 red = distorted * (1.0 + fringe) * toUv + 0.5;
    const float2 blue = distorted * (1.0 - fringe) * toUv + 0.5;
    return float3(scopeImage.SampleLevel(red, 0.0).r, scopeImage.SampleLevel(centre, 0.0).g,
                  scopeImage.SampleLevel(blue, 0.0).b);
}

// Lens rim, inner edge darkening and a duplex crosshair, in display space.
// `offset` is measured in screen heights from the screen centre.
float3 applyScope(float3 color, float2 offset, float distance, float pixelSize)
{
    const float radius = settings.scopeRadius;
    const float rim = 4.0 * pixelSize;
    // Thin dark ring just outside the glass, anti-aliased.
    const float ring = 1.0 - smoothstep(rim, rim + pixelSize, abs(distance - radius - rim));
    color *= 1.0 - 0.85 * ring;
    if (distance >= radius)
        return color;
    // Eyepiece falloff towards the edge of the glass.
    const float edge = saturate((radius - distance) / (radius * 0.18));
    color *= lerp(0.15, 1.0, edge * edge * (3.0 - 2.0 * edge));
    // Scope shadow (eye relief): only the part of the field whose light passes
    // through the eye's pupil is seen. An eye off the axis moves the visible
    // circle away from it, so the dark crescent grows on the side the eye moved
    // towards; an eye too near or too far shrinks the circle and softens it.
    const float relief = settings.scopeEyeRelief;
    const float2 eyeOffset = float2(settings.scopeEyeOffsetX, -settings.scopeEyeOffsetY);
    if (relief > 0.0 || any(eyeOffset != 0.0))
    {
        const float pupil = lerp(1.04, 0.3, relief);
        const float softness = lerp(0.06, 0.35, relief);
        const float fromPupil = length(offset / radius + eyeOffset);
        color *= 1.0 - smoothstep(pupil - softness, pupil, fromPupil);
    }
    if (settings.scopeReticle > 0.5)
    {
        // Thick posts in the outer half, a fine cross through the centre.
        const float thick = distance > radius * 0.5 ? 2.5 * pixelSize : 0.6 * pixelSize;
        const float line = min(abs(offset.x), abs(offset.y));
        const float coverage = 1.0 - smoothstep(thick, thick + pixelSize, line);
        color *= 1.0 - coverage;
    }
    return color;
}

float3 chromaticAberration(float2 uv, float3 centre)
{
    const float2 fromCentre = uv - 0.5;
    const float2 shift = fromCentre * dot(fromCentre, fromCentre) * settings.chromaticAberration * 0.05;
    return float3(hdrImage.SampleLevel(uv + shift, 0.0).r, centre.g, hdrImage.SampleLevel(uv - shift, 0.0).b);
}

// White balance as a von Kries-style channel scale normalised to keep
// luminance: temperature trades blue for red, tint trades magenta for green.
float3 whiteBalance(float3 color)
{
    const float3 scale = float3(1.0 + 0.2 * settings.temperature - 0.05 * settings.tint,
                                1.0 + 0.15 * settings.tint,
                                1.0 - 0.2 * settings.temperature - 0.05 * settings.tint);
    return color * (scale / max(luminance(scale), 1.0e-4));
}

float3 grade(float3 color)
{
    color = whiteBalance(color);
    // Contrast around middle grey in log space, as a film grade would; it
    // leaves the exposed middle grey exactly where the meter put it.
    // pow is two quarter-rate instructions per channel; skip the identity.
    if (settings.contrast != 1.0)
        color = MiddleGrey * pow(max(color, 0.0) / MiddleGrey, settings.contrast);
    const float grey = luminance(color);
    return max(lerp(float3(grey), color, settings.saturation), 0.0);
}

// Must match ThermalEncodeOffset in Common/Thermal.slang.
static const float ThermalEncodeOffset = 50.0;

float thermalHash(float2 p)
{
    p = frac(p * float2(443.897, 441.423));
    p += dot(p, p.yx + 19.19);
    return frac((p.x + p.y) * p.x);
}

// Display-encoded (sRGB) colour of a normalised temperature.
float3 thermalPalette(float t, float palette)
{
    t = saturate(t);
    if (palette < 1.5)
        return t.xxx;
    if (palette < 2.5)
        return (1.0 - t).xxx;
    if (palette < 3.5)
    {
        // Ironbow: black, deep blue, magenta, orange, yellow, white.
        const float3 c0 = float3(0.0, 0.0, 0.0);
        const float3 c1 = float3(0.13, 0.0, 0.45);
        const float3 c2 = float3(0.65, 0.0, 0.6);
        const float3 c3 = float3(0.95, 0.35, 0.05);
        const float3 c4 = float3(1.0, 0.85, 0.1);
        const float3 c5 = float3(1.0, 1.0, 0.95);
        const float x = t * 5.0;
        if (x < 1.0) return lerp(c0, c1, x);
        if (x < 2.0) return lerp(c1, c2, x - 1.0);
        if (x < 3.0) return lerp(c2, c3, x - 2.0);
        if (x < 4.0) return lerp(c3, c4, x - 3.0);
        return lerp(c4, c5, x - 4.0);
    }
    if (palette < 4.5)
        // Green phosphor that saturates to white at the hot end.
        return lerp(float3(0.0, 0.03, 0.0), float3(0.35, 1.0, 0.3), t) + smoothstep(0.85, 1.0, t) * float3(0.5, 0.0, 0.5);
    // Rainbow: cold blue, green, yellow, hot red.
    const float3 r0 = float3(0.0, 0.02, 0.45);
    const float3 r1 = float3(0.0, 0.25, 1.0);
    const float3 r2 = float3(0.0, 0.85, 0.25);
    const float3 r3 = float3(1.0, 0.92, 0.0);
    const float3 r4 = float3(1.0, 0.05, 0.0);
    const float x = t * 4.0;
    if (x < 1.0) return lerp(r0, r1, x);
    if (x < 2.0) return lerp(r1, r2, x - 1.0);
    if (x < 3.0) return lerp(r2, r3, x - 2.0);
    return lerp(r3, r4, x - 3.0);
}

// Display-encoded (sRGB) sensor image -> the target: vignette, sight
// overlay and the output encoding, as the normal display path does.
float4 finishSensorImage(float3 display, float2 screenUv, float2 resolution, bool inLens, float2 fromLensCentre,
                         float lensDistance, float noise)
{
    const bool encodedOutput = settings.applyGamma > 0.5 && settings.tonemapper < 0.5;
    float3 color = encodedOutput ? display : pow(max(display, 0.0), 2.2);
    if (settings.vignette > 0.0 && !inLens)
    {
        const float2 fromCentre = (screenUv - 0.5) * float2(resolution.x / resolution.y, 1.0);
        const float falloff = saturate(1.0 - dot(fromCentre, fromCentre) * settings.vignette);
        color *= encodedOutput ? pow(falloff, 2.0 / 2.2) : falloff * falloff;
    }
    if (settings.scopeMagnification > 0.0)
        color = applyScope(color, fromLensCentre, lensDistance, 1.0 / resolution.y);
    // Eyepiece / display opening of a thermal optic.
    if (settings.sensorMode > 0.5 && settings.sensorMode < 5.5 && !inLens && settings.maxBlurPixels > 0.5)
    {
        const float2 p = (screenUv - 0.5) * float2(resolution.x / resolution.y, 1.0);
        float distance;
        if (settings.maxBlurPixels < 1.5)
        {
            // Rounded rectangle inset from the screen edge.
            const float2 halfSize = float2(0.5 * resolution.x / resolution.y, 0.5) * 0.9;
            const float corner = 0.12;
            const float2 q = abs(p) - (halfSize - corner);
            distance = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - corner;
        }
        else
        {
            distance = length(p) - 0.46;
        }
        color *= 1.0 - smoothstep(-0.004, 0.004, distance);
    }
    if (settings.applyGamma > 0.5 && !encodedOutput)
        color = pow(color, float3(1.0 / 2.2));
    return float4(saturate(color + (noise - 0.5) / 255.0), 1.0);
}

// Gen-3 image intensifier: amplified scene luminance through a saturating
// tube, photon scintillation that grows as the scene gets darker, halos
// around bright lights and a phosphor colour. `scene` is linear HDR.
float3 nightVisionImage(float3 scene, float3 bloom, float exposure, float2 pixel, float2 screenUv, float2 resolution)
{
    const float gain = exp2(settings.sensorParam0);
    const float3 amplified = (scene + bloom * (settings.bloom + settings.sensorParam1)) * exposure * gain;
    // Tubes respond to near infrared too: weight red up, as foliage and
    // skin reflect it strongly.
    const float photons = dot(amplified, float3(0.45, 0.45, 0.10));
    float signal = 1.0 - exp(-photons * 1.4);
    // Scintillation: shot noise is relatively strongest in the dark.
    const float grain = thermalHash(pixel + settings.sensorTime * float2(31.0, 17.0)) - 0.5;
    const float sparkle = step(0.9985, thermalHash(pixel * 1.37 + settings.sensorTime * float2(7.0, 43.0)));
    signal += settings.sensorNoise * (grain * (0.05 + 0.25 * (1.0 - signal)) + sparkle * 0.35);
    signal = saturate(signal);
    // Phosphor: P43 green or P45 white, both with a dark floor that is never black.
    const float3 phosphor = settings.sensorMode < 6.5 ? float3(0.42, 1.0, 0.32) : float3(0.86, 0.94, 1.0);
    float3 display = lerp(phosphor * 0.035, phosphor, pow(signal, 0.8)) + smoothstep(0.92, 1.0, signal) * 0.25;
    // The round field of view of a monocular tube, with its soft rim.
    if (settings.sensorParam2 > 0.0)
    {
        const float2 fromCentre = (screenUv - 0.5) * float2(resolution.x / resolution.y, 1.0);
        const float radius = length(fromCentre);
        const float tube = 1.0 - smoothstep(0.44, 0.47, radius);
        const float edge = lerp(1.0, smoothstep(0.47, 0.25, radius) * 0.35 + 0.65, settings.sensorParam2);
        display *= lerp(1.0, tube * edge, settings.sensorParam2);
    }
    return display;
}

// Temperature (C) the imager reads at `uv`, with digital detail enhancement:
// the local contrast against a small blur is amplified, which also draws
// the faint halo real uncooled sensors show around hot objects.
float thermalSample(float2 uv, float2 texel, bool enhance)
{
    const float centre = hdrImage.SampleLevel(uv, 0.0).g - ThermalEncodeOffset;
    if (!enhance || settings.sensorParam2 <= 0.0)
        return centre;
    float blur = 0.0;
    [unroll] for (int y = -1; y <= 1; ++y)
        [unroll] for (int x = -1; x <= 1; ++x)
            blur += hdrImage.SampleLevel(uv + float2(x, y) * texel * 2.0, 0.0).g;
    blur = blur / 9.0 - ThermalEncodeOffset;
    return centre + (centre - blur) * settings.sensorParam2;
}

[shader("fragment")]
TonemapFragmentOutput fragmentMain(TonemapFragmentInput input)
{
    TonemapFragmentOutput output;
    uint width, height;
    hdrImage.GetDimensions(width, height);
    const float2 resolution = float2(width, height);
    const float2 texel = 1.0 / resolution;
    const float noise = interleavedGradientNoise(input.position.xy);

    // Optical sight. Inside the lens: the scope camera's own image (true
    // picture-in-picture), or a digital crop when it is unavailable. Outside
    // the lens the frame is the untouched main view.
    const float aspect = resolution.x / resolution.y;
    const float2 lensCentre = float2(settings.scopeCentreX, settings.scopeCentreY);
    const float2 lensUv = 0.5 + lensCentre / float2(aspect, 1.0);
    const float2 fromLensCentre = (input.uv - 0.5) * float2(aspect, 1.0) - lensCentre;
    const float lensDistance = length(fromLensCentre);
    const bool scoped = tonemapHas(TonemapFeatureOptics) && settings.scopeMagnification > 0.0;
    const bool inLens = scoped && lensDistance < settings.scopeRadius;
    const bool lensPicture = inLens && settings.scopePicture > 0.5;
    // Digital crop of the main image: the fallback lens content, and where
    // the main view's bloom is read for the lens either way.
    const float2 cropUv = inLens ? lensUv + (input.uv - lensUv) / settings.scopeMagnification : input.uv;
    const float2 uv = lensPicture ? input.uv : cropUv;
    const int2 pixel = int2(uv * resolution);

    // Thermal goggles (scopeReticle 2): two round thermal displays in a black,
    // concave housing; everything outside the housing is the ordinary picture.
    const bool goggles = tonemapHas(TonemapFeatureOptics) && settings.scopeReticle > 1.5 && settings.sensorMode > 0.5;
    if (goggles && settings.scopePicture > 0.5)
    {
        const float2 p = (input.uv - 0.5) * float2(aspect, 1.0);
        const float radius = settings.scopeRadius;
        const float separation = settings.scopeEyeOffsetX;
        const float2 halfSize = float2(separation + radius + 0.05, radius + 0.05);
        // Top and bottom edges bow inwards towards the middle (concave).
        const float xn = saturate(abs(p.x) / halfSize.x);
        const float2 edge = abs(p) - float2(halfSize.x, halfSize.y - 0.04 * (1.0 - xn * xn));
        const float corner = 0.06;
        const float2 q = edge + corner;
        const float housing = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - corner;
        if (housing < 0.0)
        {
            float3 display = float3(0.0, 0.0, 0.0);
            const float2 local = p - float2(p.x < 0.0 ? -separation : separation, 0.0);
            const float distance = length(local);
            if (distance < radius)
            {
                float2 offset = local / radius;
                // The imager's pixel grid: `lines` across the display's diameter.
                if (settings.scopeEyeOffsetY > 0.5)
                {
                    const float cells = 0.5 * settings.scopeEyeOffsetY;
                    offset = (floor(offset * cells) + 0.5) / cells;
                }
                if (settings.sensorMode > 5.5)
                {
                    // Image intensifier fed by the lens view's lit scene.
                    float lensExposure = exp2(settings.exposure);
                    if (settings.autoExposure > 0.5)
                        lensExposure *= MiddleGrey / max(exposureImage.Load(int3(0, 0, 0)).r, 1.0e-6);
                    display = nightVisionImage(sampleScopePicture(offset), float3(0.0, 0.0, 0.0), lensExposure,
                                               input.position.xy, input.uv, resolution);
                }
                else
                {
                    const float celsius = sampleScopePicture(offset).g - ThermalEncodeOffset;
                    float level = (celsius - settings.sensorParam0) / max(settings.sensorParam1 - settings.sensorParam0, 0.5);
                    const float grain = thermalHash(input.position.xy + settings.sensorTime * float2(17.0, 59.0)) - 0.5;
                    const float column = thermalHash(float2(floor(input.position.x), 7.0)) - 0.5;
                    level += (grain * 0.06 + column * 0.015) * settings.sensorNoise;
                    display = thermalPalette(level, settings.sensorMode);
                }
                // Eyepiece falloff and a soft edge.
                const float edgeFade = 1.0 - smoothstep(radius - 0.004, radius, distance);
                display *= edgeFade * (1.0 - 0.4 * smoothstep(0.7, 1.0, distance / radius));
            }
            output.color = finishSensorImage(display, input.uv, resolution, true, float2(0.0, 0.0), 0.0, noise);
            return output;
        }
    }
    const bool thermal = tonemapHas(TonemapFeatureOptics) && !goggles && settings.sensorMode > 0.5 &&
                         settings.sensorMode < 5.5;
    const bool nightVision = tonemapHas(TonemapFeatureOptics) && !goggles && settings.sensorMode > 5.5;
    float2 motionUv = 0.0;
    float motionPixels = 0.0;
    if (tonemapHas(TonemapFeatureMotionBlur | TonemapFeatureSharpen) && !thermal && !nightVision &&
        (settings.sharpness > 0.0 || settings.motionBlur > 0.0))
    {
        uint velocityWidth, velocityHeight;
        velocityImage.GetDimensions(velocityWidth, velocityHeight);
        motionUv = velocityImage.Load(int3(pixel * int2(velocityWidth, velocityHeight) / int2(width, height), 0)).xy;
        motionPixels = length(motionUv * resolution);
    }

    float3 scene;
    // Motion below two pixels is mostly TAA jitter and is left sharp.
    const float blurPixels = motionPixels * settings.motionBlur;
    if (thermal)
    {
        // Imager output: temperatures mapped to the palette; no exposure,
        // bloom, grading or lens blur. The sight's own image is a thermal
        // view too (its frame data carries the same mode).
        // The imager samples a coarse grid and sees a narrower cone than the
        // camera: snap to its pixels, then zoom about the centre. The lens
        // of a sight is its own optic and keeps the scope's field of view.
        float2 sensorUv = input.uv;
        float2 lensSample = fromLensCentre;
        if (settings.focusDistance > 0.5)
        {
            const float lines = settings.focusDistance;
            sensorUv = (floor(sensorUv * float2(lines * aspect, lines)) + 0.5) / float2(lines * aspect, lines);
            lensSample = (floor(lensSample * lines) + 0.5) / lines;
        }
        if (!inLens)
            sensorUv = 0.5 + (sensorUv - 0.5) / max(settings.aperture, 1.0);
        const float2 thermalUv = inLens ? uv : sensorUv;
        const float celsius = lensPicture ? sampleScopePicture(lensSample / settings.scopeRadius).g - ThermalEncodeOffset
                                          : thermalSample(thermalUv, texel, true);
        float level = (celsius - settings.sensorParam0) / max(settings.sensorParam1 - settings.sensorParam0, 0.5);
        // Uncooled microbolometer noise: temporal grain and fixed column bands.
        const float grain = thermalHash(input.position.xy + settings.sensorTime * float2(17.0, 59.0)) - 0.5;
        const float column = thermalHash(float2(floor(input.position.x), 7.0)) - 0.5;
        level += (grain * 0.06 + column * 0.015) * settings.sensorNoise;
        output.color = finishSensorImage(thermalPalette(level, settings.sensorMode), input.uv, resolution, inLens,
                                         fromLensCentre, lensDistance, noise);
        return output;
    }
    else if (tonemapHas(TonemapFeatureMotionBlur) && !inLens && settings.motionBlur > 0.0 && blurPixels > 2.0)
    {
        // Cap the streak so a camera cut cannot smear the whole frame.
        const float maxStreakPixels = 48.0;
        scene = motionBlur(uv, motionUv * settings.motionBlur * min(1.0, maxStreakPixels / blurPixels), noise);
    }
    else if (tonemapHas(TonemapFeatureDepthOfField) && !inLens && settings.depthOfField > 0.5)
    {
        scene = depthOfField(uv, texel, noise);
    }
    else
    {
        // Ramp in between one and two pixels of motion: the jitter delta
        // alone stays below one pixel, so a static image is never sharpened.
        const float motionSharpness = tonemapHas(TonemapFeatureSharpen) && !inLens
                                          ? settings.sharpness * saturate(motionPixels - 1.0)
                                          : 0.0;
        if (lensPicture)
            scene = sampleScopePicture(fromLensCentre / settings.scopeRadius);
        else
            scene = motionSharpness > 0.0 ? sharpenedHdr(pixel, motionSharpness) : hdrImage.SampleLevel(uv, 0.0).rgb;
        if (settings.chromaticAberration > 0.0 && !inLens)
            scene = chromaticAberration(uv, scene);
    }

    float exposure = exp2(settings.exposure);
    if (settings.autoExposure > 0.5)
        exposure *= MiddleGrey / max(exposureImage.Load(int3(0, 0, 0)).r, 1.0e-6);
    if (nightVision)
    {
        output.color = finishSensorImage(
            nightVisionImage(scene, bloomImage.SampleLevel(cropUv, 0.0).rgb, exposure, input.position.xy, input.uv,
                             resolution),
            input.uv, resolution, inLens, fromLensCentre, lensDistance, noise);
        return output;
    }
    float3 color = (scene + bloomImage.SampleLevel(cropUv, 0.0).rgb * settings.bloom) * exposure;
    color = grade(color);
    const bool manualGamma = settings.applyGamma > 0.5;
    const bool agxEncoded = manualGamma && settings.tonemapper < 0.5;
    color = settings.tonemapper < 0.5 ? agx(color, agxEncoded) : acesFilmLuminancePreserving(color);
    // The display target is normalized; clipping now happens only after the
    // display curve rather than as a side effect of it.
    color = saturate(color);

    // Natural (cos^4-like) falloff, applied in display-linear light.
    if (settings.vignette > 0.0 && !inLens)
    {
        const float2 fromCentre = (input.uv - 0.5) * float2(resolution.x / resolution.y, 1.0);
        const float falloff = saturate(1.0 - dot(fromCentre, fromCentre) * settings.vignette);
        // Display-encoded AgX takes the gain through the same gamma.
        color *= agxEncoded ? pow(falloff, 2.0 / 2.2) : falloff * falloff;
    }

    if (scoped)
        color = applyScope(color, fromLensCentre, lensDistance, 1.0 / resolution.y);

    if (manualGamma && !agxEncoded)
        color = pow(color, float3(1.0 / 2.2));
    // One display-space LSB decorrelates smooth post-process gradients from
    // 8-bit swapchain quantization without producing visible grain.
    color = saturate(color + (noise - 0.5) / 255.0);
    output.color = float4(color, 1.0);
    return output;
}
