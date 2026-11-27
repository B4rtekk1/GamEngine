// Neural scope (PiP) reconstruction, RXNS-style: the MLP runs inline in this
// compute shader, one network evaluation per output pixel, with weights read
// straight from a storage buffer. No external runtime, no extra submits.
//
//   cheap scope camera (low res, unshadowed)  ->  features  ->  MLP  ->  residual + learned history blend
//
// Compile-time variant parameters (cmake/Shaders.cmake builds one SPIR-V per tier):
//   NS_HIDDEN          hidden width, multiple of 16
//   NS_HIDDEN_LAYERS   number of hidden layers (>= 1); layer count = NS_HIDDEN_LAYERS + 1
//   NS_USE_COOPVEC     1: VK_NV_cooperative_vector (tensor cores), weights in InferencingOptimal layout
//                      0: scalar FP32 fallback, row-major FP16 weights staged in groupshared memory
//   NS_NETWORK         0: no network at all (TAA-style upsample) - the cheapest budget tier
//
// Everything that depends on the frame (low-res size, lens size, scale factor,
// exposure, jitter) is a push constant, so the same pipeline follows dynamic
// resolution without recompilation.

import PostProcess.NeuralScopeCommon;

#ifndef NS_HIDDEN
#define NS_HIDDEN 32
#endif
#ifndef NS_HIDDEN_LAYERS
#define NS_HIDDEN_LAYERS 2
#endif
#ifndef NS_USE_COOPVEC
#define NS_USE_COOPVEC 1
#endif
#ifndef NS_NETWORK
#define NS_NETWORK 1
#endif

// --- Resources ------------------------------------------------------------
[[vk::binding(0, 0)]] Sampler2D lowColor;       // cheap camera HDR (linear)
[[vk::binding(1, 0)]] Sampler2D lowDepth;       // cheap camera device depth
[[vk::binding(2, 0)]] Sampler2D lowVelocity;    // cheap camera velocity (UV, engine TAA convention)
[[vk::binding(3, 0)]] Sampler2D historyColor;   // previous lens output (linear HDR), clamp-to-edge bilinear
[[vk::binding(4, 0)]] Sampler2D historyDepth;   // previous lens nearest view depth (R16F)
[[vk::binding(5, 0)]] RWTexture2D<float4> outColor;
[[vk::binding(6, 0)]] RWTexture2D<float> outDepth;
// Weights + biases.  CoopVec: driver-optimal matrices (converted at load time).
// Scalar: the .nsw row-major blob.  Offsets come from the push constants.
[[vk::binding(7, 0)]] ByteAddressBuffer weights;
// 1x1 adapted scene luminance of the tonemapper (auto exposure), GENERAL layout.
[[vk::binding(8, 0)]] Sampler2D exposureImage;

[[vk::push_constant]] ConstantBuffer<NeuralScopeSettings> settings;

// --- Spatial context in groupshared memory ---------------------------------
// An 8x8 lens tile needs at most 13x13 low-res texels when the cheap camera is
// at <= lens resolution (scale <= 1, enforced on the CPU): the 5x5 context
// window (which contains the 3x3 neighbourhood and the bilinear footprint)
// around up to 9 distinct nearest texels. Every texel is fetched once per group
// instead of up to 25 times per pixel. Channels are split into separate arrays
// so neighbouring lanes hit neighbouring banks.
#define NS_TILE 8
#define NS_LDS_DIM 14
#define NS_LDS_MARGIN 2
groupshared float ldsR[NS_LDS_DIM * NS_LDS_DIM];
groupshared float ldsG[NS_LDS_DIM * NS_LDS_DIM];
groupshared float ldsB[NS_LDS_DIM * NS_LDS_DIM];
groupshared float ldsZ[NS_LDS_DIM * NS_LDS_DIM];

#if NS_NETWORK && !NS_USE_COOPVEC
// Conservative size of the row-major blob: matrices 64-byte and biases 16-byte aligned.
static const uint NS_LAYERS = NS_HIDDEN_LAYERS + 1;
static const uint NS_WEIGHT_HALVES = NS_INPUT * NS_HIDDEN + (NS_HIDDEN_LAYERS - 1) * NS_HIDDEN * NS_HIDDEN +
                                     NS_HIDDEN * NS_OUTPUT_PADDED + NS_HIDDEN * NS_HIDDEN_LAYERS + NS_OUTPUT_PADDED;
static const uint NS_WEIGHT_WORDS = NS_WEIGHT_HALVES / 2 + NS_LAYERS * 24 + 16;
groupshared uint ldsWeights[NS_WEIGHT_WORDS];
#endif

// settings.exposure > 0: fixed exposure. < 0: auto exposure with that
// (negated) compensation factor, metered like aces_tonemap.slang does.
float frameExposure() {
    if (settings.exposure > 0.0)
        return settings.exposure;
    return -settings.exposure * 0.18 / max(exposureImage.Load(int3(0, 0, 0)).r, 1.0e-6);
}

float viewDepth(float deviceDepth) {
    // Same projection convention as temporal_aa.slang (RH_ZO, reversed constants).
    return abs(settings.projectionB / min(deviceDepth + settings.projectionA, -1e-6));
}

uint ldsIndex(int2 texel, int2 origin) {
    const int2 local = clamp(texel - origin, int2(0), int2(NS_LDS_DIM - 1));
    return uint(local.y * NS_LDS_DIM + local.x);
}

float3 ldsColor(uint i) {
    return float3(ldsR[i], ldsG[i], ldsB[i]);
}

// --- Network evaluation ----------------------------------------------------
// The network's 16 (padded) outputs; see O_* in NeuralScopeCommon.slang.
struct NetworkOutput {
    float values[NS_OUTPUT_PADDED];
};

// Outputs of the network-free upsample: bilinear base, blend ~0.9, clipped history.
NetworkOutput networkFreeOutput() {
    NetworkOutput result;
    [ForceUnroll]
    for (int i = 0; i < NS_OUTPUT_PADDED; ++i)
        result.values[i] = 0.0;
    result.values[O_KERNEL + 9] = NS_UPSAMPLE_KERNEL_BASE_LOGIT;
    result.values[O_BLEND] = NS_UPSAMPLE_BLEND_LOGIT;
    result.values[O_RECTIFY] = NS_UPSAMPLE_RECTIFY_LOGIT;
    return result;
}
#if NS_NETWORK && NS_USE_COOPVEC
// Elementwise ReLU. Written per component so Slang emits plain composite
// construction instead of a replicated constant (which would require
// VK_EXT_shader_replicated_composites on top of cooperative vectors).
CoopVec<half, N> relu<let N : int>(CoopVec<half, N> v) {
    [ForceUnroll]
    for (int i = 0; i < N; ++i)
        v[i] = max(v[i], half(0.0));
    return v;
}

NetworkOutput evaluateNetwork(float features[NS_INPUT]) {
    // Pack the features. The pad lanes (55..63) are zero; their weight columns are zero too.
    CoopVec<half, NS_INPUT> x;
    [ForceUnroll]
    for (int i = 0; i < NS_INPUT; ++i)
        x[i] = half(features[i]);

    // Layer 0: [NS_HIDDEN x 64] * x + b. All threads of the wave use the same
    // matrix, so the driver maps this onto tensor-core MMA with the lanes'
    // vectors as columns.
    CoopVec<half, NS_HIDDEN> h = coopVecMatMulAdd<half, NS_HIDDEN>(
        x, CoopVecComponentType::Float16,
        weights, settings.weightOffset[0], CoopVecComponentType::Float16,
        weights, settings.biasOffset[0], CoopVecComponentType::Float16,
        CoopVecMatrixLayout::InferencingOptimal, false, 0);
    h = relu(h);

    [ForceUnroll]
    for (int layer = 1; layer < NS_HIDDEN_LAYERS; ++layer) {
        h = coopVecMatMulAdd<half, NS_HIDDEN>(
            h, CoopVecComponentType::Float16,
            weights, settings.weightOffset[layer], CoopVecComponentType::Float16,
            weights, settings.biasOffset[layer], CoopVecComponentType::Float16,
            CoopVecMatrixLayout::InferencingOptimal, false, 0);
        h = relu(h);
    }

    // Output layer (linear): 16 padded rows, 15 used.
    const CoopVec<half, NS_OUTPUT_PADDED> o = coopVecMatMulAdd<half, NS_OUTPUT_PADDED>(
        h, CoopVecComponentType::Float16,
        weights, settings.weightOffset[NS_HIDDEN_LAYERS], CoopVecComponentType::Float16,
        weights, settings.biasOffset[NS_HIDDEN_LAYERS], CoopVecComponentType::Float16,
        CoopVecMatrixLayout::InferencingOptimal, false, 0);
    NetworkOutput result;
    [ForceUnroll]
    for (int i = 0; i < NS_OUTPUT_PADDED; ++i)
        result.values[i] = float(o[i]);
    return result;
}

#elif NS_NETWORK
// Scalar fallback for GPUs without cooperative vectors. Weights live in LDS
// (staged once per group), accumulation is FP32, activations are rounded to
// FP16 between layers so the result matches the CoopVec path and the exporter's
// reference_fp16() check.
float weightAt(uint byteOffset) {
    const uint word = ldsWeights[byteOffset >> 2];
    return f16tof32((byteOffset & 2u) != 0 ? (word >> 16) : (word & 0xffffu));
}

void denseLayer<let IN : int, let OUT : int>(float input[IN], out float result[OUT], uint layer, bool activate) {
    const uint w = settings.weightOffset[layer];
    const uint b = settings.biasOffset[layer];
    [ForceUnroll]
    for (int o = 0; o < OUT; ++o) {
        float acc = weightAt(b + uint(o) * 2u);
        const uint row = w + uint(o * IN) * 2u;
        [ForceUnroll]
        for (int i = 0; i < IN; i += 2) {
            const uint pair = ldsWeights[(row + uint(i) * 2u) >> 2]; // rows are 4-byte aligned (IN % 16 == 0)
            acc = mad(f16tof32(pair & 0xffffu), input[i], acc);
            acc = mad(f16tof32(pair >> 16), input[i + 1], acc);
        }
        result[o] = f16tof32(f32tof16(activate ? max(acc, 0.0) : acc));
    }
}

NetworkOutput evaluateNetwork(float features[NS_INPUT]) {
    float x[NS_INPUT];
    [ForceUnroll]
    for (int i = 0; i < NS_INPUT; ++i)
        x[i] = f16tof32(f32tof16(features[i]));
    float h[NS_HIDDEN];
    denseLayer<NS_INPUT, NS_HIDDEN>(x, h, 0, true);
    [ForceUnroll]
    for (int layer = 1; layer < NS_HIDDEN_LAYERS; ++layer) {
        float next[NS_HIDDEN];
        denseLayer<NS_HIDDEN, NS_HIDDEN>(h, next, uint(layer), true);
        h = next;
    }
    float o[NS_OUTPUT_PADDED];
    denseLayer<NS_HIDDEN, NS_OUTPUT_PADDED>(h, o, NS_HIDDEN_LAYERS, false);
    NetworkOutput result;
    result.values = o;
    return result;
}
#endif

// --- Main --------------------------------------------------------------------
[numthreads(NS_TILE, NS_TILE, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID, uint3 groupId : SV_GroupID, uint groupIndex : SV_GroupIndex) {
    const int2 lowSize = int2(settings.lowWidth, settings.lowHeight);
    const float2 lowSizeF = float2(lowSize);
    const float2 outSizeF = float2(settings.outWidth, settings.outHeight);
    const float2 jitter = float2(settings.jitterU, settings.jitterV);
    const float exposure = frameExposure();

    // 1. Cooperative load of the low-res footprint (encoded colour + linear depth).
    const float2 groupUv = (float2(groupId.xy * NS_TILE) + 0.5) / outSizeF;
    const int2 origin = int2(floor((groupUv - jitter) * lowSizeF)) - NS_LDS_MARGIN;
    for (uint i = groupIndex; i < NS_LDS_DIM * NS_LDS_DIM; i += NS_TILE * NS_TILE) {
        const int2 texel = clamp(origin + int2(i % NS_LDS_DIM, i / NS_LDS_DIM), int2(0), lowSize - 1);
        const float3 c = nsEncode(lowColor.Load(int3(texel, 0)).rgb, exposure);
        ldsR[i] = c.r;
        ldsG[i] = c.g;
        ldsB[i] = c.b;
        ldsZ[i] = max(viewDepth(lowDepth.Load(int3(texel, 0)).r), 1e-4);
    }
#if NS_NETWORK && !NS_USE_COOPVEC
    for (uint word = groupIndex; word < min(settings.weightBytes / 4u, NS_WEIGHT_WORDS); word += NS_TILE * NS_TILE)
        ldsWeights[word] = weights.Load(word * 4u);
#endif
    GroupMemoryBarrierWithGroupSync();

    const uint2 pixel = dispatchId.xy;
    if (any(pixel >= uint2(settings.outWidth, settings.outHeight)))
        return; // after the barrier: every lane took part in the loads

    // 2. Geometry of this lens pixel in the cheap image.
    const float2 uv = (float2(pixel) + 0.5) / outSizeF;
    const float2 lowPos = (uv - jitter) * lowSizeF;
    const float2 lowFloor = floor(lowPos);
    const float2 subpixel = lowPos - lowFloor - 0.5;
    const int2 nearest = clamp(int2(lowFloor), int2(0), lowSize - 1);

    // Bilinear base in encoded space from LDS (edge-clamped like the texture would be).
    const float2 bilinearPos = lowPos - 0.5;
    const int2 b0 = int2(floor(bilinearPos));
    const float2 t = bilinearPos - float2(b0);
    const float3 c00 = ldsColor(ldsIndex(b0, origin));
    const float3 c10 = ldsColor(ldsIndex(b0 + int2(1, 0), origin));
    const float3 c01 = ldsColor(ldsIndex(b0 + int2(0, 1), origin));
    const float3 c11 = ldsColor(ldsIndex(b0 + int2(1, 1), origin));
    const float3 base = lerp(lerp(c00, c10, t.x), lerp(c01, c11, t.x), t.y);

    // 3. 3x3 neighbourhood: colour deltas, depth structure, clip box, nearest depth.
    float features[NS_INPUT];
    float3 samples9[9];
    float3 boxMin = 1.0;
    float3 boxMax = 0.0;
    float3 sum9 = 0.0;
    float3 squares9 = 0.0;
    float depths[9];
    float nearDepth = 1e30;
    int2 nearOffset = int2(0);
    [ForceUnroll]
    for (int k = 0; k < 9; ++k) {
        const int2 offset = int2(k % 3 - 1, k / 3 - 1);
        const uint li = ldsIndex(nearest + offset, origin); // clamped texel stored in LDS == replicate padding
        const float3 c = ldsColor(li);
        features[F_NEIGHBOURS + k * 3 + 0] = c.r - base.r;
        features[F_NEIGHBOURS + k * 3 + 1] = c.g - base.g;
        features[F_NEIGHBOURS + k * 3 + 2] = c.b - base.b;
        samples9[k] = c;
        boxMin = min(boxMin, c);
        boxMax = max(boxMax, c);
        sum9 += c;
        squares9 += c * c;
        depths[k] = ldsZ[li];
        if (depths[k] < nearDepth) { // strict: first minimum wins (matches torch.min)
            nearDepth = depths[k];
            nearOffset = offset;
        }
    }
    // Variance clipping box (FSR 2): mean +- gamma * sigma, inside min/max.
    const float3 mean9 = sum9 / 9.0;
    const float3 sigma9 = sqrt(max(squares9 / 9.0 - mean9 * mean9, 0.0));
    const float3 clipMin = max(boxMin, mean9 - NS_CLIP_GAMMA * sigma9);
    const float3 clipMax = min(boxMax, mean9 + NS_CLIP_GAMMA * sigma9);

    // 5x5 context: local lighting level and texture contrast.
    float3 contextSum = 0.0;
    float lumaSum = 0.0;
    float lumaSquares = 0.0;
    [ForceUnroll]
    for (int k = 0; k < 25; ++k) {
        const float3 c = ldsColor(ldsIndex(nearest + int2(k % 5 - 2, k / 5 - 2), origin));
        const float luma = nsLuma(c);
        contextSum += c;
        lumaSum += luma;
        lumaSquares += luma * luma;
    }
    const float3 contextMean = contextSum / 25.0;
    const float lumaMean = lumaSum / 25.0;
    const float contextStd = sqrt(max(lumaSquares / 25.0 - lumaMean * lumaMean, 0.0));

    const float centreDepth = depths[4];
    [ForceUnroll]
    for (int k = 0, slot = 0; k < 9; ++k) {
        if (k == 4)
            continue;
        features[F_REL_DEPTH + slot] = clamp(log2(depths[k] / centreDepth), -1.0, 1.0);
        ++slot;
    }

    // 4. Reprojection of the previous lens output + disocclusion confidence.
    const int2 velocityTexel = clamp(nearest + nearOffset, int2(0), lowSize - 1);
    const float2 motion = lowVelocity.Load(int3(velocityTexel, 0)).xy + float2(settings.jitterDeltaU, settings.jitterDeltaV);
    const float2 historyUv = uv - motion;
    const bool inBounds = all(historyUv >= 0.0) && all(historyUv <= 1.0) && settings.historyValid > 0.0;
    float3 history = base;
    float3 historyRaw = base;
    float historySamples = 0.0;
    float confidence = 0.0;
    if (inBounds) {
        const float4 previous = historyColor.SampleLevel(historyUv, 0.0);
        historyRaw = nsEncode(previous.rgb, exposure);
        historySamples = previous.a;
        // Variance clip; the network sees both and decides how far to trust the raw one.
        history = clamp(historyRaw, clipMin, clipMax);
        const float prevDepth = historyDepth.SampleLevel(historyUv, 0.0).r;
        const float tolerance = settings.depthTolerance * max(max(nearDepth, prevDepth), 1e-4);
        confidence = saturate(2.0 - abs(nearDepth - prevDepth) / tolerance);
    }

    features[F_BASE + 0] = base.r;
    features[F_BASE + 1] = base.g;
    features[F_BASE + 2] = base.b;
    features[F_LOG_DEPTH] = (log2(max(centreDepth, 1e-3)) + 4.0) / 16.0;
    features[F_SUBPIXEL + 0] = subpixel.x;
    features[F_SUBPIXEL + 1] = subpixel.y;
    features[F_HISTORY + 0] = history.r - base.r;
    features[F_HISTORY + 1] = history.g - base.g;
    features[F_HISTORY + 2] = history.b - base.b;
    features[F_CONFIDENCE] = confidence;
    features[F_MOTION] = log2(1.0 + length(motion * outSizeF)) / 6.0;
    features[F_SCALE] = lowSizeF.x / outSizeF.x;
    features[F_CONTEXT_MEAN + 0] = contextMean.r - base.r;
    features[F_CONTEXT_MEAN + 1] = contextMean.g - base.g;
    features[F_CONTEXT_MEAN + 2] = contextMean.b - base.b;
    features[F_CONTEXT_STD] = contextStd;
    features[F_HISTORY_RAW + 0] = historyRaw.r - base.r;
    features[F_HISTORY_RAW + 1] = historyRaw.g - base.g;
    features[F_HISTORY_RAW + 2] = historyRaw.b - base.b;
    features[F_HISTORY_AGE] = historySamples > 0.0 ? log2(max(historySamples, 1.0)) / 5.0 : 0.0;
    [ForceUnroll]
    for (uint pad = NS_FEATURE_COUNT; pad < NS_INPUT; ++pad)
        features[pad] = 0.0;

    // 5. Network + resolve (mirrors neural_scope/model.py::resolve).
#if NS_NETWORK
    const NetworkOutput net = evaluateNetwork(features);
#else
    const NetworkOutput net = networkFreeOutput();
#endif
    // Kernel prediction: softmax weights over the 9 jittered samples and the bilinear base.
    float kernelMax = net.values[O_KERNEL];
    [ForceUnroll]
    for (int k = 1; k < 10; ++k)
        kernelMax = max(kernelMax, net.values[O_KERNEL + k]);
    float3 weighted = 0.0;
    float weightSum = 0.0;
    [ForceUnroll]
    for (int k = 0; k < 10; ++k) {
        const float w = exp(net.values[O_KERNEL + k] - kernelMax);
        weighted += w * (k < 9 ? samples9[k] : base);
        weightSum += w;
    }
    const float3 delta = float3(net.values[O_DELTA], net.values[O_DELTA + 1], net.values[O_DELTA + 2]);
    const float3 current = clamp(weighted / weightSum + delta * settings.detailStrength, 0.0, NS_E_MAX);
    const float blend = (1.0 / (1.0 + exp(-net.values[O_BLEND]))) * confidence * settings.historyMax;
    const float rectify = 1.0 / (1.0 + exp(-net.values[O_RECTIFY]));
    const float3 rectified = lerp(history, historyRaw, rectify);
    const float3 resolved = lerp(current, rectified, blend);
    // FSR-style accumulated sample count, read back next frame as F_HISTORY_AGE.
    const float samples = min(1.0 + blend * historySamples, NS_MAX_SAMPLES);

    outColor[pixel] = float4(nsDecode(resolved, exposure), samples);
    outDepth[pixel] = nearDepth;
}
