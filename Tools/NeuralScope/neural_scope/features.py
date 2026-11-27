"""Reference implementation of the per-pixel feature builder (feature contract v3).

The GPU twin is Engine/Shaders/PostProcess/neural_scope_reconstruct.slang:
training and inference must see exactly the same features, so every
convention here is mirrored in the shader:

* Colour is encoded as E = sqrt(x / (1 + x)), x = max(c, 0) * exposure
  (Reinhard per channel, then a square root): bounded [0, 1), invertible and
  roughly perceptual, so dark night scenes keep their shadow detail.
* A low-res texel t shows uv = (t + 0.5) / lowSize + jitter (the engine's TAA
  convention for its projection jitter).
* Motion: physical = raw velocity + jitterDelta, previous uv = uv - physical.
* Neighbourhood lookups clamp to the image edge.

Batching: every sample of a batch may come from a different capture (lens
size, cheap-view size). The low-res inputs are crops ("canvases") of the full
cheap view, padded by edge replication to a common size; per-sample tensors
give each canvas's origin and the full sizes, so all maths stays batched.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .config import (
    CLIP_GAMMA, FEATURE_COUNT, INPUT_DIM, MAX_SAMPLES, F_BASE, F_NEIGHBOURS, F_REL_DEPTH, F_LOG_DEPTH, F_SUBPIXEL,
    F_HISTORY, F_CONFIDENCE, F_MOTION, F_SCALE, F_CONTEXT_MEAN, F_CONTEXT_STD, F_HISTORY_RAW, F_HISTORY_AGE,
    ResolveParams,
)

MAX_HDR = 65000.0
E_MAX = 0.999
LUMA = (0.2126, 0.7152, 0.0722)


def encode(color: torch.Tensor, exposure: torch.Tensor) -> torch.Tensor:
    x = color.clamp(0.0, MAX_HDR) * exposure.view(-1, 1, 1, 1)
    # The floor keeps the gradient finite at black (d sqrt / dx is infinite at 0,
    # and inf * 0 = NaN once it flows back through the recurrent history).
    return torch.sqrt((x / (1.0 + x)).clamp_min(1e-8))


def decode(encoded: torch.Tensor, exposure: torch.Tensor) -> torch.Tensor:
    e = encoded.clamp(0.0, E_MAX) ** 2
    return e / (1.0 - e) / exposure.view(-1, 1, 1, 1)


@dataclass
class Crop:
    """Output-resolution window the features are evaluated for (same size for the whole batch)."""

    x: int
    y: int
    width: int
    height: int


@dataclass
class FrameBatch:
    """One time step of a batch (B samples). Sizes are (width, height) in pixels."""

    low_color: torch.Tensor      # [B,3,hc,wc] cheap view (linear HDR), a canvas cut from the full image
    low_depth: torch.Tensor      # [B,1,hc,wc] linear view depth (> 0)
    low_velocity: torch.Tensor   # [B,2,hc,wc] raw engine velocity (UV)
    low_origin: torch.Tensor     # [B,2] canvas origin in the full cheap view (texels)
    low_size: torch.Tensor       # [B,2] full cheap-view size
    out_origin: torch.Tensor     # [B,2] output crop origin in the full lens image
    out_size: torch.Tensor       # [B,2] full lens size
    exposure: torch.Tensor       # [B]
    jitter: torch.Tensor         # [B,2] UV
    jitter_delta: torch.Tensor   # [B,2] UV
    history_valid: torch.Tensor  # [B] 0 on the first frame / camera cuts


@dataclass
class FeatureOutput:
    features: torch.Tensor      # [B,64,ch,cw]
    base: torch.Tensor          # [B,3,ch,cw]    encoded bilinear upsample
    neighbours: torch.Tensor    # [B,9,3,ch,cw]  encoded 3x3 samples (kernel candidates)
    history: torch.Tensor       # [B,3,ch,cw]    encoded, variance-clipped, warped history
    history_raw: torch.Tensor   # [B,3,ch,cw]    encoded, unclipped, warped history
    history_samples: torch.Tensor  # [B,1,ch,cw] accumulated samples of the warped history (0: none)
    confidence: torch.Tensor    # [B,1,ch,cw]
    history_grid: torch.Tensor  # [B,ch,cw,2]    grid_sample coords of t-1 inside the crop
    depth: torch.Tensor         # [B,1,ch,cw]    nearest view depth (next frame's history depth)
    low_pos: torch.Tensor | None = None  # [B,ch,cw,2] output pixel centres in canvas texels (learned context)


def _windows(image: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    """size x size edge-clamped neighbourhood of `image` [B,C,h,w] at flat texels `index` [B,N] -> [B,k,C,N]."""
    b, c, h, w = image.shape
    r, k = size // 2, size * size
    patches = F.unfold(F.pad(image, (r, r, r, r), mode="replicate"), kernel_size=size)  # [B, C*k, h*w]
    patches = patches.view(b, c, k, h * w).permute(0, 2, 1, 3).reshape(b, k * c, h * w)
    return torch.gather(patches, 2, index.unsqueeze(1).expand(-1, k * c, -1)).view(b, k, c, -1)


def _luma(x: torch.Tensor, dim: int) -> torch.Tensor:
    shape = [1] * x.dim()
    shape[dim] = 3
    return (x * torch.tensor(LUMA, device=x.device).view(shape)).sum(dim)


# Feature channels that depend on the history (the rest depend only on the frame).
DYNAMIC_CHANNELS = list(range(F_HISTORY.start, F_HISTORY.stop)) + [F_CONFIDENCE] + \
    list(range(F_HISTORY_RAW.start, F_HISTORY_RAW.stop)) + [F_HISTORY_AGE]


@dataclass
class StaticFeatures:
    """Everything that depends only on the frame (batched over any number of frames)."""

    features: torch.Tensor      # [N,64,ch,cw], dynamic channels zero
    base: torch.Tensor          # [N,3,ch,cw]
    neighbours: torch.Tensor    # [N,9,3,ch,cw]
    clip_lo: torch.Tensor       # [N,3,ch,cw] variance clip box
    clip_hi: torch.Tensor
    history_uv: torch.Tensor    # [N,ch,cw,2] where each pixel was last frame
    in_screen: torch.Tensor     # [N,1,ch,cw]
    depth: torch.Tensor         # [N,1,ch,cw] nearest view depth
    exposure: torch.Tensor      # [N]
    low_pos: torch.Tensor       # [N,ch,cw,2] output pixel centres in canvas texels

    def step(self, index: slice) -> "StaticFeatures":
        return StaticFeatures(*(getattr(self, f)[index] for f in self.__dataclass_fields__))


def build_static(frame: FrameBatch, crop: Crop) -> StaticFeatures:
    device = frame.low_color.device
    b, _, hc, wc = frame.low_color.shape
    ch, cw, n = crop.height, crop.width, crop.height * crop.width
    canvas = torch.tensor([wc, hc], device=device, dtype=torch.float32)
    v2 = lambda t: t.view(b, 1, 1, 2).float()

    # Output pixel centres (full-lens UV) of every sample's crop.
    ys, xs = torch.meshgrid(torch.arange(ch, device=device, dtype=torch.float32),
                            torch.arange(cw, device=device, dtype=torch.float32), indexing="ij")
    pixel = torch.stack([xs, ys], dim=-1).unsqueeze(0) + 0.5                   # [1,ch,cw,2]
    uv = (pixel + v2(frame.out_origin)) / v2(frame.out_size)                    # [B,ch,cw,2]

    # The jittered cheap view: texel t shows uv = (t + 0.5) / size + jitter.
    low_pos = (uv - v2(frame.jitter)) * v2(frame.low_size)                     # full cheap-view texels
    low_floor = torch.floor(low_pos)
    subpixel = low_pos - low_floor - 0.5
    nearest = torch.minimum(torch.maximum(low_floor, torch.zeros_like(low_floor)), v2(frame.low_size) - 1.0)
    nearest = (nearest - v2(frame.low_origin)).clamp(min=0.0)
    nearest = torch.minimum(nearest, canvas - 1.0).long()
    flat = (nearest[..., 1] * wc + nearest[..., 0]).view(b, n)

    encoded = encode(frame.low_color, frame.exposure)
    canvas_pos = low_pos - v2(frame.low_origin)
    base = F.grid_sample(encoded, canvas_pos / canvas * 2.0 - 1.0, mode="bilinear", padding_mode="border",
                         align_corners=False)                                   # [B,3,ch,cw]
    base_flat = base.view(b, 1, 3, n)

    colour25 = _windows(encoded, flat, 5)                                       # [B,25,3,N]
    colour9 = colour25[:, [6, 7, 8, 11, 12, 13, 16, 17, 18]]                   # inner 3x3, row-major
    depth9 = _windows(frame.low_depth.clamp_min(1e-4), flat, 3)[:, :, 0]       # [B,9,N]
    velocity9 = _windows(frame.low_velocity, flat, 3)                           # [B,9,2,N]

    context_mean = colour25.mean(dim=1)
    luma25 = _luma(colour25, 2)
    context_std = (luma25.pow(2).mean(dim=1) - luma25.mean(dim=1).pow(2)).clamp_min(0.0).sqrt()

    centre_depth = depth9[:, 4]
    outer = torch.cat([depth9[:, :4], depth9[:, 5:]], dim=1)
    rel_depth = torch.log2(outer / centre_depth.unsqueeze(1)).clamp(-1.0, 1.0)
    log_depth = (torch.log2(centre_depth.clamp_min(1e-3)) + 4.0) / 16.0

    # Nearest-depth dilation of the motion vector (first minimum wins, like the shader loop).
    near_depth, near_index = depth9.min(dim=1)
    velocity = torch.gather(velocity9, 1, near_index.view(b, 1, 1, n).expand(-1, 1, 2, -1))[:, 0]
    velocity = velocity + frame.jitter_delta.view(b, 2, 1).float()
    velocity = velocity.permute(0, 2, 1).reshape(b, ch, cw, 2)
    history_uv = uv - velocity
    in_screen = ((history_uv >= 0.0) & (history_uv <= 1.0)).all(dim=-1).float().view(b, 1, ch, cw)

    # Variance clipping (FSR 2): mean +- gamma * sigma of the 3x3, inside its min/max.
    mean9 = colour9.mean(dim=1)
    sigma9 = (colour9.pow(2).mean(dim=1) - mean9.pow(2)).clamp_min(0.0).sqrt()
    lo = torch.maximum(colour9.min(dim=1).values, mean9 - CLIP_GAMMA * sigma9).view(b, 3, ch, cw)
    hi = torch.minimum(colour9.max(dim=1).values, mean9 + CLIP_GAMMA * sigma9).view(b, 3, ch, cw)
    motion = torch.log2(1.0 + (velocity * v2(frame.out_size)).norm(dim=-1)) / 6.0

    scale = (frame.low_size[:, 0].float() / frame.out_size[:, 0].float()).view(b, 1, 1, 1).expand(b, 1, ch, cw)
    zeros = lambda c: torch.zeros(b, c, ch, cw, device=device)
    feats = torch.cat([
        base,                                                    # F_BASE
        (colour9 - base_flat).reshape(b, 27, ch, cw),             # F_NEIGHBOURS
        rel_depth.view(b, 8, ch, cw),                             # F_REL_DEPTH
        log_depth.view(b, 1, ch, cw),                             # F_LOG_DEPTH
        subpixel.permute(0, 3, 1, 2),                             # F_SUBPIXEL
        zeros(3), zeros(1),                                       # F_HISTORY, F_CONFIDENCE (dynamic)
        motion.unsqueeze(1),                                      # F_MOTION
        scale,                                                    # F_SCALE
        context_mean.view(b, 3, ch, cw) - base,                   # F_CONTEXT_MEAN
        context_std.view(b, 1, ch, cw),                           # F_CONTEXT_STD
        zeros(3), zeros(1),                                       # F_HISTORY_RAW, F_HISTORY_AGE (dynamic)
        zeros(INPUT_DIM - FEATURE_COUNT),                         # padding
    ], dim=1)
    assert feats.shape[1] == INPUT_DIM and FEATURE_COUNT == 55
    return StaticFeatures(feats, base, colour9.view(b, 9, 3, ch, cw), lo, hi, history_uv, in_screen,
                          near_depth.view(b, 1, ch, cw), frame.exposure.float(), canvas_pos)


def build_dynamic(static: StaticFeatures, frame_out_origin: torch.Tensor, frame_out_size: torch.Tensor,
                  history_valid: torch.Tensor, history: torch.Tensor, history_depth: torch.Tensor,
                  params: ResolveParams) -> tuple[torch.Tensor, FeatureOutput]:
    """History-dependent features. Returns the 8 dynamic channels (DYNAMIC_CHANNELS order) and the
    full FeatureOutput (its `features` = static features with the dynamic channels filled in)."""
    b, _, ch, cw = static.base.shape
    device = static.base.device
    v2 = lambda t: t.view(b, 1, 1, 2).float()
    # Training sees only a crop of the previous output; outside it acts as off-screen.
    crop_size = torch.tensor([cw, ch], device=device, dtype=torch.float32)
    history_grid = (static.history_uv * v2(frame_out_size) - v2(frame_out_origin)) / crop_size * 2.0 - 1.0
    in_crop = ((history_grid >= -1.0) & (history_grid <= 1.0)).all(dim=-1).float().view(b, 1, ch, cw)
    in_bounds = static.in_screen * in_crop * history_valid.view(b, 1, 1, 1)

    sampled = F.grid_sample(history, history_grid, mode="bilinear", padding_mode="border", align_corners=False)
    hist_depth = F.grid_sample(history_depth, history_grid, mode="bilinear", padding_mode="border",
                               align_corners=False)
    hist_encoded = encode(sampled[:, 0:3], static.exposure)
    hist_samples = sampled[:, 3:4] * in_bounds
    hist_raw = torch.where(in_bounds > 0.0, hist_encoded, static.base)
    hist_clipped = torch.where(in_bounds > 0.0,
                               torch.maximum(torch.minimum(hist_encoded, static.clip_hi), static.clip_lo), static.base)

    tolerance = params.depth_tolerance * torch.maximum(torch.maximum(static.depth, hist_depth),
                                                       torch.full_like(hist_depth, 1e-4))
    confidence = (2.0 - (static.depth - hist_depth).abs() / tolerance).clamp(0.0, 1.0) * in_bounds
    age = torch.log2(hist_samples.clamp_min(1.0)) / 5.0 * (hist_samples > 0)
    dynamic = torch.cat([hist_clipped - static.base, confidence, hist_raw - static.base, age], dim=1)
    feats = static.features.clone()
    feats[:, DYNAMIC_CHANNELS] = dynamic
    return dynamic, FeatureOutput(feats, static.base, static.neighbours, hist_clipped, hist_raw, hist_samples,
                                  confidence, history_grid, static.depth, static.low_pos)


def build_features(frame: FrameBatch, history: torch.Tensor, history_depth: torch.Tensor, crop: Crop,
                   params: ResolveParams) -> FeatureOutput:
    """history: [B,4,ch,cw] previous output (linear rgb + accumulated samples), crop-sized."""
    static = build_static(frame, crop)
    _, output = build_dynamic(static, frame.out_origin, frame.out_size, frame.history_valid, history,
                              history_depth, params)
    return output


def warp(image: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Bilinear reprojection of a crop-sized image with FeatureOutput.history_grid."""
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=False)


def full_frame_batch(frame, device, history_valid: bool) -> tuple[FrameBatch, Crop]:
    """A whole capture frame (dataset.Frame) as a batch of one, the crop covering the lens."""
    h, w = frame.low_color.shape[-2:]
    out_h, out_w = frame.target.shape[-2:]
    one = lambda x: x.unsqueeze(0).to(device).float()
    size = lambda a, b: torch.tensor([[a, b]], device=device, dtype=torch.float32)
    batch = FrameBatch(one(frame.low_color), one(frame.low_depth), one(frame.low_velocity), size(0, 0), size(w, h),
                       size(0, 0), size(out_w, out_h), frame.exposure.view(1).to(device).float(),
                       one(frame.jitter_uv), one(frame.jitter_delta_uv),
                       torch.tensor([1.0 if history_valid else 0.0], device=device))
    return batch, Crop(0, 0, out_w, out_h)
