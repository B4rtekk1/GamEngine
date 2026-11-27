// Neural scope reconstruction: shared constants, colour encoding and the
// per-pixel feature layout.
//
// FEATURE CONTRACT: this file is the GPU twin of
// Tools/NeuralScope/neural_scope/features.py.  Any change to the order,
// scaling or meaning of a feature must be made in both places and must bump
// NS_FEATURE_VERSION (the .nsw loader rejects mismatching weight files).

static const uint NS_FEATURE_VERSION = 3;
static const uint NS_FEATURE_COUNT = 55;
static const uint NS_INPUT = 64;          // 55 features + 9 zero pad (4 x 16)
static const uint NS_OUTPUT_PADDED = 16;  // 15 live outputs, padded to a 16-row tile

// Output channels (config.O_*).
static const uint O_KERNEL = 0;   // 10: logits over the 3x3 samples (row-major) + the bilinear base
static const uint O_DELTA = 10;   // 3: colour residual
static const uint O_BLEND = 13;   // history blend logit
static const uint O_RECTIFY = 14; // clipped -> unclipped history logit
static const uint NS_MAX_LAYERS = 8;

// Feature slots.
static const uint F_BASE = 0;        // 3: encoded bilinear upsample
static const uint F_NEIGHBOURS = 3;  // 27: 3x3 encoded neighbours - base (row-major, rgb interleaved)
static const uint F_REL_DEPTH = 30;  // 8: clamp(log2(z_i / z_centre), -1, 1), centre skipped
static const uint F_LOG_DEPTH = 38;  // 1: (log2(z_centre) + 4) / 16
static const uint F_SUBPIXEL = 39;   // 2: output pixel offset from nearest low-res texel centre
static const uint F_HISTORY = 41;    // 3: variance-clipped warped history - base
static const uint F_CONFIDENCE = 44; // 1: disocclusion confidence
static const uint F_MOTION = 45;     // 1: log2(1 + |motion px|) / 6
static const uint F_SCALE = 46;      // 1: low width / output width
static const uint F_CONTEXT_MEAN = 47; // 3: 5x5 encoded mean - base
static const uint F_CONTEXT_STD = 50;  // 1: 5x5 std of encoded luma
static const uint F_HISTORY_RAW = 51;  // 3: unclipped warped history - base
static const uint F_HISTORY_AGE = 54;  // 1: log2(accumulated samples) / 5, 0 if no history

// Variance clipping (FSR 2): mean +- gamma * sigma of the 3x3, inside its min/max.
static const float NS_CLIP_GAMMA = 1.25;
// Cap of the accumulated-sample count kept in the history alpha.
static const float NS_MAX_SAMPLES = 32.0;

// Outputs of the network-free upsample (and the network's initial output).
static const float NS_UPSAMPLE_KERNEL_BASE_LOGIT = 8.0;
static const float NS_UPSAMPLE_BLEND_LOGIT = 2.2;
static const float NS_UPSAMPLE_RECTIFY_LOGIT = -4.0;

static const float NS_MAX_HDR = 65000.0;
static const float NS_E_MAX = 0.999;

// Push constants (exactly 128 bytes, the guaranteed Vulkan minimum).
// Mirrored by NeuralScopePass::Settings.
struct NeuralScopeSettings {
    uint lowWidth, lowHeight, outWidth, outHeight;
    float projectionA, projectionB;
    float exposure;                   // > 0 fixed; < 0 auto exposure, -compensation (see frameExposure)
    uint weightBytes;                 // scalar path: bytes of the row-major blob copied to LDS
    float jitterU, jitterV;           // current cheap-camera jitter (UV)
    float jitterDeltaU, jitterDeltaV; // physical motion = raw velocity + jitterDelta
    float depthTolerance, historyMax, detailStrength;
    float historyValid;               // 0 after a camera cut or scope (re)activation
    uint weightOffset[NS_MAX_LAYERS]; // per-layer byte offsets inside the weight buffer
    uint biasOffset[NS_MAX_LAYERS];
};

// Reinhard per channel, then a square root: bounded [0, 1), invertible and
// roughly perceptual (dark night scenes keep their shadow detail).
float3 nsEncode(float3 color, float exposure) {
    const float3 x = clamp(color, 0.0, NS_MAX_HDR) * exposure;
    return sqrt(max(x / (1.0 + x), 1e-8)); // same floor as features.encode
}

float3 nsDecode(float3 encoded, float exposure) {
    const float3 clamped = clamp(encoded, 0.0, NS_E_MAX);
    const float3 e = clamped * clamped;
    return e / (1.0 - e) / exposure;
}

float nsLuma(float3 encoded) {
    return dot(encoded, float3(0.2126, 0.7152, 0.0722));
}
