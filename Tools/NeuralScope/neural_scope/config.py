"""Network and feature configuration shared by training, export and the engine.

The feature layout (FEATURE_VERSION) is a contract with
Engine/Shaders/PostProcess/NeuralScopeCommon.slang.  Change both together and
bump the version, otherwise the engine refuses the weight file.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

# --- Feature contract -------------------------------------------------------
# v3 (FSR/DLSS-inspired): jittered cheap view, variance-clipped history,
# accumulated sample count in the history alpha, and a kernel-predicting
# output (weights over the 3x3 samples) plus a small colour residual.
FEATURE_VERSION = 3
# 55 live features padded to 64 = 4 x 16 (tensor-core friendly K dimension).
FEATURE_COUNT = 55
INPUT_DIM = 64

# Output channels.
O_KERNEL = slice(0, 10)    # logits: 9 neighbours (row-major) + the bilinear base
O_DELTA = slice(10, 13)    # colour residual (encoded space) for lighting the cheap view lacks
O_BLEND = 13               # history blend logit
O_RECTIFY = 14             # clipped -> unclipped history logit
OUTPUT_DIM = 15
# The last matrix is padded to 16 rows so every matrix stays a multiple of 16
# in both dimensions (CoopVec "InferencingOptimal" layouts are tiled by 16).
OUTPUT_PADDED = 16

# Feature slots (keep in sync with NeuralScopeCommon.slang).
F_BASE = slice(0, 3)          # bilinear upsample of the encoded cheap colour
F_NEIGHBOURS = slice(3, 30)   # 3x3 encoded neighbours minus base, row-major, rgb interleaved
F_REL_DEPTH = slice(30, 38)   # clamp(log2(z_i / z_centre), -1, 1) for the 8 outer neighbours
F_LOG_DEPTH = 38              # (log2(z_centre) + 4) / 16
F_SUBPIXEL = slice(39, 41)    # output pixel offset from the nearest jittered texel centre, [-0.5, 0.5)
F_HISTORY = slice(41, 44)     # variance-clipped warped history minus base
F_CONFIDENCE = 44             # disocclusion confidence [0, 1]
F_MOTION = 45                 # log2(1 + |motion| in output pixels) / 6
F_SCALE = 46                  # low-res width / output width (<= 1)
F_CONTEXT_MEAN = slice(47, 50)  # 5x5 encoded mean minus base (local lighting level)
F_CONTEXT_STD = 50            # 5x5 std of encoded luma (local contrast / texture)
F_HISTORY_RAW = slice(51, 54)   # unclipped warped history minus base
F_HISTORY_AGE = 54            # log2(accumulated samples of the reprojected history) / 5, 0 if none
# Learned context (model.ContextUNet, arch "unet"): 8 channels of a small U-Net
# over the cheap view, bilinearly sampled at the output pixel. They occupy 8 of
# the 9 padding slots, so the per-pixel MLP keeps its 64-wide input; plain MLP
# models see zeros there.
F_LEARNED = slice(55, 63)
CONTEXT_CHANNELS = F_LEARNED.stop - F_LEARNED.start
# The U-Net pools three times from half the cheap-view resolution: canvases are
# aligned to this many cheap-view texels so training sees the engine's grid.
CONTEXT_ALIGN = 16

# Variance clipping (FSR 2 style): mean +- gamma * sigma of the 3x3, inside its min/max.
CLIP_GAMMA = 1.25
# Accumulated-sample cap stored in the history alpha (FSR's max accumulation).
MAX_SAMPLES = 32.0

# Initial / network-free outputs: bilinear base only, blend ~0.9, clipped history.
UPSAMPLE_KERNEL_BASE_LOGIT = 8.0
UPSAMPLE_BLEND_LOGIT = 2.2
UPSAMPLE_RECTIFY_LOGIT = -4.0


@dataclass(frozen=True)
class NetConfig:
    """Hidden width must be a multiple of 16; any number of hidden layers >= 1."""

    hidden: int = 32
    hidden_layers: int = 2
    # "mlp": per-pixel MLP only. "unet": ContextUNet features + the same MLP.
    arch: str = "mlp"

    def __post_init__(self) -> None:
        if self.arch not in ("mlp", "unet"):
            raise ValueError("arch must be 'mlp' or 'unet'")
        if self.hidden % 16 != 0 or self.hidden <= 0:
            raise ValueError("hidden width must be a positive multiple of 16")
        if not 1 <= self.hidden_layers <= 7:
            # The shader passes per-layer offsets in push constants (8 layers max).
            raise ValueError("hidden_layers must be in [1, 7]")

    @property
    def layer_count(self) -> int:
        return self.hidden_layers + 1

    @property
    def variant_name(self) -> str:
        """Matches the SPIR-V variant suffix built by cmake/Shaders.cmake."""
        name = f"h{self.hidden}_l{self.hidden_layers}"
        return name if self.arch == "mlp" else name + "_unet"

    def to_dict(self) -> dict:
        return asdict(self)


# Quality tiers the engine's budget controller can pick from.  All tiers share
# the same feature layout, so each is a separately trained weight file.
TIERS: dict[str, NetConfig] = {
    "low": NetConfig(hidden=16, hidden_layers=2),
    "medium": NetConfig(hidden=32, hidden_layers=2),
    "high": NetConfig(hidden=64, hidden_layers=2),
    "ultra": NetConfig(hidden=64, hidden_layers=3),
}


@dataclass
class ResolveParams:
    """Runtime knobs mirrored by NeuralScopePass::Settings."""

    depth_tolerance: float = 0.02   # relative view-depth tolerance of the disocclusion test
    history_max: float = 0.95       # upper bound of the learned history weight
    detail_strength: float = 1.0    # scales the network residual (0 = TAA-style upsample)
