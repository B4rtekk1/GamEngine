"""Temporal neural shader, v3: a per-pixel MLP that predicts how to *combine*
samples (DLSS-style kernel prediction), not the colour itself.

The network is evaluated once per output pixel (1x1 convolutions here, one
CoopVec MLP per thread in the shader):

    x[64] -> Linear(64,H) -> ReLU -> [Linear(H,H) -> ReLU] * (L-1) -> Linear(H,16)

Outputs (config.O_*):
  0..9   kernel logits over the 3x3 jittered samples and the bilinear base:
         current = softmax-weighted sum. With a jittered cheap view the right
         weights pick the sample that landed nearest this output pixel, so
         detail accumulates over time instead of being smeared by bilinear.
  10..12 small colour residual for lighting the cheap view lacks (fog, GI).
  13     history blend logit, 14 history rectification logit (clipped ->
         unclipped history, see features.build_features).
  15     padding (exactly zero) so the last matrix is 16-row tile aligned.

Why weights instead of colours: a weighted average of real samples cannot
invent detail and is bounded by its inputs, so it is far more stable frame to
frame (v1/v2 regressed colours directly and flickered at 2x the network-free
upsample). The residual handles what no combination of samples contains.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (CONTEXT_ALIGN, CONTEXT_CHANNELS, F_LEARNED, INPUT_DIM, MAX_SAMPLES, O_BLEND, O_DELTA, O_KERNEL,
                     O_RECTIFY, OUTPUT_DIM, OUTPUT_PADDED, UPSAMPLE_BLEND_LOGIT, UPSAMPLE_KERNEL_BASE_LOGIT,
                     UPSAMPLE_RECTIFY_LOGIT, NetConfig, ResolveParams)
from .features import DYNAMIC_CHANNELS, E_MAX, FeatureOutput, FrameBatch, encode


class NeuralScopeNet(nn.Module):
    # Per-pixel MLP only; NeuralScopeUNetNet adds learned context features.
    uses_context = False

    def __init__(self, config: NetConfig):
        super().__init__()
        self.config = config
        layers: list[nn.Module] = []
        width_in = INPUT_DIM
        for _ in range(config.hidden_layers):
            layers += [nn.Conv2d(width_in, config.hidden, 1), nn.ReLU(inplace=True)]
            width_in = config.hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(width_in, OUTPUT_DIM, 1)
        # Start as the network-free upsample (bilinear base, blend ~0.9, clipped
        # history): the most stable starting point; training then adds detail.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[O_KERNEL.stop - 1] = UPSAMPLE_KERNEL_BASE_LOGIT
            self.head.bias[O_BLEND] = UPSAMPLE_BLEND_LOGIT
            self.head.bias[O_RECTIFY] = UPSAMPLE_RECTIFY_LOGIT

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(features))

    # Training fast path: the first layer is linear, so W x = W x_static + W[:, dyn] x_dyn.
    # The static part is evaluated once for all frames of a window; each recurrent
    # step only adds the 8 history-dependent channels. Same function as forward().
    def static_preactivation(self, static_features: torch.Tensor, learned: torch.Tensor | None = None) -> torch.Tensor:
        first = self.body[0]
        pre = F.conv2d(static_features, first.weight, first.bias)
        if learned is not None:
            pre = pre + F.conv2d(learned, first.weight[:, F_LEARNED])
        return pre

    def context_features(self, frame: FrameBatch, low_pos: torch.Tensor) -> torch.Tensor | None:
        return None

    def predict(self, features: torch.Tensor, frame: FrameBatch, low_pos: torch.Tensor) -> torch.Tensor:
        """Raw outputs for complete features (validation / inference)."""
        return self(features)

    def forward_split(self, preactivation: torch.Tensor, dynamic: torch.Tensor) -> torch.Tensor:
        weight = self.body[0].weight[:, DYNAMIC_CHANNELS]
        x = torch.relu(preactivation + F.conv2d(dynamic, weight))
        return self.head(self.body[2:](x))

    def linear_layers(self) -> list[nn.Conv2d]:
        """Matrices in evaluation order (used by the exporter)."""
        return [m for m in self.body if isinstance(m, nn.Conv2d)] + [self.head]


class ContextUNet(nn.Module):
    """Small U-Net over the cheap view; its output is learned per-pixel context.

    It runs at half the cheap-view resolution (the per-pixel MLP already sees the
    full-resolution 3x3 neighbourhood) with three levels, 1/2, 1/4 and 1/8 of the
    cheap view, so each output texel sees ~70 cheap-view texels: edges, lighting
    gradients and structure that no 3x3 / 5x5 window contains.

        in 6 -> avgpool2 -> E1 [3x3 6->16, 3x3 16->16] --------------------- cat -> D1 [3x3 48->16] -> 1x1 16->8
                            avgpool2 -> E2 [3x3 16->32, 3x3 32->32] ---- cat -> D2 [3x3 64->32] -^ (bilinear x2)
                                        avgpool2 -> E3 [3x3 32->32, 3x3 32->32] -^ (bilinear x2)

    Inputs per cheap-view texel: encoded colour (3), log depth (1), motion in
    cheap-view texels / 8 (2). Convolutions clamp to the image edge (replicate),
    like texture reads with clamp-to-edge in a compute shader. The head starts
    at zero, so a fresh model behaves exactly like the plain MLP.
    """

    INPUTS = 6

    def __init__(self, width: int = 16, outputs: int = CONTEXT_CHANNELS):
        super().__init__()
        conv = lambda i, o: nn.Conv2d(i, o, 3, padding=1, padding_mode="replicate")
        relu = lambda: nn.ReLU(inplace=True)
        w1, w2 = width, 2 * width
        self.e1 = nn.Sequential(conv(self.INPUTS, w1), relu(), conv(w1, w1), relu())
        self.e2 = nn.Sequential(conv(w1, w2), relu(), conv(w2, w2), relu())
        self.e3 = nn.Sequential(conv(w2, w2), relu(), conv(w2, w2), relu())
        self.d2 = nn.Sequential(conv(2 * w2, w2), relu())
        self.d1 = nn.Sequential(conv(w1 + w2, w1), relu())
        self.head = nn.Conv2d(w1, outputs, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def inputs(frame: FrameBatch) -> torch.Tensor:
        b = frame.low_color.shape[0]
        colour = encode(frame.low_color, frame.exposure)
        log_depth = (torch.log2(frame.low_depth.clamp_min(1e-3)) + 4.0) / 16.0
        motion = (frame.low_velocity * frame.low_size.view(b, 2, 1, 1).float() / 8.0).clamp(-4.0, 4.0)
        return torch.cat([colour, log_depth, motion], dim=1)

    def forward(self, frame: FrameBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (context [B,C,H/2,W/2] over the padded canvas, padded canvas size [2] in texels (w, h))."""
        x = self.inputs(frame)
        h, w = x.shape[-2:]
        ph, pw = -h % CONTEXT_ALIGN, -w % CONTEXT_ALIGN
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        s1 = self.e1(F.avg_pool2d(x, 2))
        s2 = self.e2(F.avg_pool2d(s1, 2))
        s3 = self.e3(F.avg_pool2d(s2, 2))
        up = lambda t, like: F.interpolate(t, size=like.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.d2(torch.cat([up(s3, s2), s2], dim=1))
        u1 = self.d1(torch.cat([up(u2, s1), s1], dim=1))
        size = torch.tensor([w + pw, h + ph], device=x.device, dtype=torch.float32)
        return self.head(u1), size

    def sample(self, frame: FrameBatch, low_pos: torch.Tensor) -> torch.Tensor:
        """Context at the output pixels: low_pos [B,ch,cw,2] canvas texels -> [B,C,ch,cw]."""
        context, size = self(frame)
        grid = low_pos / size * 2.0 - 1.0
        return F.grid_sample(context, grid, mode="bilinear", padding_mode="border", align_corners=False)


class NeuralScopeUNetNet(NeuralScopeNet):
    """ContextUNet features in the F_LEARNED slots of the same per-pixel MLP."""

    uses_context = True

    def __init__(self, config: NetConfig):
        super().__init__(config)
        self.context = ContextUNet()

    def context_features(self, frame: FrameBatch, low_pos: torch.Tensor) -> torch.Tensor:
        return self.context.sample(frame, low_pos)

    def predict(self, features: torch.Tensor, frame: FrameBatch, low_pos: torch.Tensor) -> torch.Tensor:
        features = features.clone()
        features[:, F_LEARNED] = self.context_features(frame, low_pos)
        return self(features)

    def linear_layers(self) -> list[nn.Conv2d]:
        return super().linear_layers()


def build_model(config: NetConfig) -> NeuralScopeNet:
    return NeuralScopeUNetNet(config) if config.arch == "unet" else NeuralScopeNet(config)


def network_free_output(like: torch.Tensor) -> torch.Tensor:
    """Raw outputs of the engine's NS_NETWORK=0 variant (shape [B,OUTPUT_DIM,H,W])."""
    b, _, h, w = like.shape
    raw = torch.zeros(b, OUTPUT_DIM, h, w, device=like.device)
    raw[:, O_KERNEL.stop - 1] = UPSAMPLE_KERNEL_BASE_LOGIT
    raw[:, O_BLEND] = UPSAMPLE_BLEND_LOGIT
    raw[:, O_RECTIFY] = UPSAMPLE_RECTIFY_LOGIT
    return raw


def resolve(raw: torch.Tensor, feats: FeatureOutput, params: ResolveParams) -> tuple[torch.Tensor, torch.Tensor]:
    """Network output -> (encoded colour, accumulated samples). Mirrored in the shader."""
    kernel = torch.softmax(raw[:, O_KERNEL], dim=1)                               # [B,10,H,W]
    candidates = torch.cat([feats.neighbours, feats.base.unsqueeze(1)], dim=1)    # [B,10,3,H,W]
    current = (kernel.unsqueeze(2) * candidates).sum(dim=1)
    current = (current + raw[:, O_DELTA] * params.detail_strength).clamp(0.0, E_MAX)
    blend = torch.sigmoid(raw[:, O_BLEND:O_BLEND + 1]) * feats.confidence * params.history_max
    rectify = torch.sigmoid(raw[:, O_RECTIFY:O_RECTIFY + 1])
    history = feats.history + (feats.history_raw - feats.history) * rectify
    colour = current + (history - current) * blend
    # FSR-style accumulated sample count, stored in the history alpha.
    samples = (1.0 + blend * feats.history_samples).clamp(max=MAX_SAMPLES)
    return colour, samples


__all__ = ["NeuralScopeNet", "NeuralScopeUNetNet", "ContextUNet", "build_model", "resolve", "network_free_output",
           "OUTPUT_PADDED"]
