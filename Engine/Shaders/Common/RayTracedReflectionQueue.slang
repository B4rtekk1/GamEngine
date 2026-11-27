// Queue of the hybrid reflections' ray-traced half (RtReflectionPass,
// Forward/rt_reflections.slang).
//
// Screen-space reflections run first, wherever they are traced: inline in
// the raster forward programs (forward_pbr.slang) or in the visibility-buffer
// reflection pass (visibility_ssr.slang). Whatever share of a pixel's
// reflection the Hi-Z trace could not resolve (the ray left the screen,
// passed behind a surface, faced the camera, faded at a border) is appended
// here with weight * (1 - ssrConfidence) and the probe/sky `fallback`, and
// the ray-traced pass adds weight * (1 - ssr) * rt * (traced - fallback).
// The pixel then holds lerp(lerp(fallback, traced, rt), ssr, ssrConfidence):
// screen space where it is valid, the ray-traced hit behind it, the
// probe/sky where both miss.
//
// The bindings belong to the forward scene set (ShadowPass), which both the
// fragment and the compute stages bind.

// Bit 8 of `screenSpaceEffects`: the ray-traced half traces this frame.
static const uint SCREEN_SPACE_EFFECTS_RT_REFLECTIONS = 256u;

// Five words per request (see packRtReflectionRequest).
[[vk::binding(30, 0)]] RWByteAddressBuffer rtReflectionRequests;
// [0..2] the ray-traced pass's VkDispatchIndirectCommand, [3] the number of
// queued requests, [4] the request capacity.
[[vk::binding(31, 0)]] RWStructuredBuffer<uint> rtReflectionQueue;
// Raster forward only: per pixel, the frame stamp of the fragment that
// queued it. Depth LESS_OR_EQUAL with a bias may shade an edge pixel twice;
// only its first fragment queues.
[[vk::binding(32, 0)]] RWStructuredBuffer<uint> rtReflectionClaims;

static const uint RtReflectionThreads = 128u;
static const uint RtReflectionRequestBytes = 20u;
static const uint RtReflectionQueueCount = 3u;
static const uint RtReflectionQueueCapacity = 4u;
// Below this residual weight a ray would change the pixel by less than one
// 8-bit step of the displayed reflection.
static const float RT_REFLECTION_MIN_RESIDUAL = 1.0 / 64.0;

struct RtReflectionRequest
{
    uint2 pixel;
    // Share of the specular response the pass may replace.
    float3 weight;
    // The probe/sky reflection the pixel's colour holds under `weight`.
    float3 fallback;
    // Shading normal and perceptual roughness of the reflecting surface.
    float3 normal;
    float roughness;
};

float2 rtOctEncode(float3 n)
{
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    if (n.z < 0.0)
        n.xy = (1.0 - abs(n.yx)) * select(n.xy >= 0.0, 1.0, -1.0);
    return n.xy;
}

float3 rtOctDecode(float2 e)
{
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0)
        n.xy = (1.0 - abs(n.yx)) * select(n.xy >= 0.0, 1.0, -1.0);
    return normalize(n);
}

// Word 0: x (13 bits) | y (13 bits) | roughness (6 bits); words 1-3: weight
// and fallback as halves; word 4: the octahedral normal as two snorm16.
void storeRtReflectionRequest(uint slot, RtReflectionRequest request)
{
    // Halves top out at 65504; the HDR target already clamps to 65000.
    const float3 weight = clamp(request.weight, -65000.0, 65000.0);
    const float3 fallback = min(request.fallback, 65000.0);
    const uint roughness = uint(round(saturate(request.roughness) * 63.0));
    const int2 normal = int2(round(clamp(rtOctEncode(request.normal), -1.0, 1.0) * 32767.0));
    const uint4 head = uint4((request.pixel.x & 0x1fffu) | ((request.pixel.y & 0x1fffu) << 13u) | (roughness << 26u),
                             f32tof16(weight.r) | (f32tof16(weight.g) << 16u),
                             f32tof16(weight.b) | (f32tof16(fallback.r) << 16u),
                             f32tof16(fallback.g) | (f32tof16(fallback.b) << 16u));
    const uint address = slot * RtReflectionRequestBytes;
    rtReflectionRequests.Store4(address, head);
    rtReflectionRequests.Store(address + 16u, (uint(normal.x) & 0xffffu) | (uint(normal.y) << 16u));
}

RtReflectionRequest loadRtReflectionRequest(uint slot)
{
    const uint address = slot * RtReflectionRequestBytes;
    const uint4 head = rtReflectionRequests.Load4(address);
    const uint packedNormal = rtReflectionRequests.Load(address + 16u);
    RtReflectionRequest request;
    request.pixel = uint2(head.x & 0x1fffu, (head.x >> 13u) & 0x1fffu);
    request.roughness = float(head.x >> 26u) / 63.0;
    request.weight = float3(f16tof32(head.y & 0xffffu), f16tof32(head.y >> 16u), f16tof32(head.z & 0xffffu));
    request.fallback = float3(f16tof32(head.z >> 16u), f16tof32(head.w & 0xffffu), f16tof32(head.w >> 16u));
    const int2 normal = int2(int(packedNormal << 16u) >> 16, int(packedNormal) >> 16);
    request.normal = rtOctDecode(float2(normal) / 32767.0);
    return request;
}

// Appends the lanes with `queued` set: one atomic per wave, issued by the
// first queuing lane (never a helper lane, whose atomics have no effect),
// grows the ray-traced pass's dispatch to cover them. Requests beyond the
// capacity are dropped and keep their fallback.
void queueRtReflection(bool queued, RtReflectionRequest request)
{
    const uint count = WaveActiveCountBits(queued);
    if (count == 0u)
        return;
    // The first queuing lane leads. No lane index: slangc declares the
    // fragment stage's SubgroupLocalInvocationId without the Flat decoration.
    const uint prefix = WavePrefixCountBits(queued);
    const bool leader = queued && prefix == 0u;
    uint base = 0u;
    if (leader)
    {
        InterlockedAdd(rtReflectionQueue[RtReflectionQueueCount], count, base);
        InterlockedMax(rtReflectionQueue[0],
                       (min(base + count, rtReflectionQueue[RtReflectionQueueCapacity]) + RtReflectionThreads - 1u) /
                           RtReflectionThreads);
    }
    base = WaveActiveMax(leader ? base : 0u);
    const uint slot = base + prefix;
    if (queued && slot < rtReflectionQueue[RtReflectionQueueCapacity])
        storeRtReflectionRequest(slot, request);
}

// Raster forward: true for the first fragment of `pixel` this frame. Frame
// stamps only grow, so the maximum is the latest frame that claimed it.
bool claimRtReflectionPixel(uint2 pixel, uint width, uint frameStamp)
{
    uint previous = 0u;
    InterlockedMax(rtReflectionClaims[pixel.y * width + pixel.x], frameStamp, previous);
    return previous < frameStamp;
}
