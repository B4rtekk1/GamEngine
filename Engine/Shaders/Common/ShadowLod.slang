// Shared geometric LOD policy for virtual shadow page marking and sampling.
// Keep this in one module so both passes make the same decision at the same
// footprint thresholds.

static const uint SHADOW_QUALITY_LOW = 0;
static const uint SHADOW_QUALITY_MEDIUM = 1;
static const uint SHADOW_QUALITY_HIGH = 2;
static const uint SHADOW_QUALITY_ULTRA = 3;
static const uint VIRTUAL_PAGES_PER_AXIS = 32;
static const uint PAGE_RESOLUTION = 256;
static const uint VIRTUAL_RESOLUTION = VIRTUAL_PAGES_PER_AXIS * PAGE_RESOLUTION;

// Texels covered by one screen pixel, as the square root of the pixel's area
// in shadow space. The longer axis alone made grazing receivers (the ground a
// few metres ahead, where shadows fall) pick levels ~3 steps too coarse,
// because a pixel there is stretched ~8x along the view direction.
float shadowTexelFootprintFromGradients(float2 uvDxLeft, float2 uvDxRight,
                                        float2 uvDyUp, float2 uvDyDown)
{
    const float alongX = max(length(uvDxLeft), length(uvDxRight));
    const float alongY = max(length(uvDyUp), length(uvDyDown));
    return sqrt(alongX * alongY) * float(VIRTUAL_RESOLUTION);
}

float shadowTexelFootprintThreshold(const uint shadowQuality)
{
    if (shadowQuality == SHADOW_QUALITY_ULTRA) return 3.0;
    if (shadowQuality == SHADOW_QUALITY_HIGH) return 2.0;
    return shadowQuality == SHADOW_QUALITY_MEDIUM ? 1.5 : 1.0;
}
