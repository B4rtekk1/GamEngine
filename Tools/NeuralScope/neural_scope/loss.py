"""Losses for sharpness and temporal stability (all in encoded colour space).

Encoded space (sqrt(x / (1 + x)), see features.encode) behaves roughly like a
display transform, so an L1 there weights dark and bright regions
perceptually instead of letting a few HDR highlights dominate. The square
root matters for night scenes: with plain x / (1 + x) most of Bistro at night
sat below 0.05 and its errors barely registered.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class LossWeights:
    l1: float = 1.0
    gradient: float = 0.5      # edge/detail sharpness
    ssim: float = 0.0          # local structure (off: 6% of step time, gradient loss covers edges)
    # Flicker / shimmering. 0.5 (v1) left held-out flicker at 2x the
    # network-free upsample; 2.0 (v2/v3) still let it grow during training.
    temporal: float = 4.0
    luma_temporal: float = 1.0  # extra weight on luminance flicker (most visible)
    # Where the ground truth is static every output change is pure flicker:
    # those pixels weigh up to 1 + static_boost times more (see temporal_loss).
    static_boost: float = 2.0
    # Second temporal difference: punishes the bright/dark/bright alternation
    # that projection jitter causes when history is not used well.
    oscillation: float = 2.0


def _gradients(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return x[..., :, 1:] - x[..., :, :-1], x[..., 1:, :] - x[..., :-1, :]


def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1 between image gradients: punishes the blur an L1-only model converges to."""
    pdx, pdy = _gradients(pred)
    tdx, tdy = _gradients(target)
    return (pdx - tdx).abs().mean() + (pdy - tdy).abs().mean()


def ssim_loss(pred: torch.Tensor, target: torch.Tensor, window: int = 7) -> torch.Tensor:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    pad = window // 2
    mu_p = F.avg_pool2d(pred, window, 1, pad, count_include_pad=False)
    mu_t = F.avg_pool2d(target, window, 1, pad, count_include_pad=False)
    var_p = F.avg_pool2d(pred * pred, window, 1, pad, count_include_pad=False) - mu_p ** 2
    var_t = F.avg_pool2d(target * target, window, 1, pad, count_include_pad=False) - mu_t ** 2
    cov = F.avg_pool2d(pred * target, window, 1, pad, count_include_pad=False) - mu_p * mu_t
    ssim = ((2 * mu_p * mu_t + c1) * (2 * cov + c2)) / ((mu_p ** 2 + mu_t ** 2 + c1) * (var_p + var_t + c2))
    return (1.0 - ssim).clamp(0.0, 2.0).mean()


def _luma(x: torch.Tensor) -> torch.Tensor:
    return 0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]


STATIC_TAU = 0.01  # ground-truth luma change (encoded) below which a pixel counts as static


def _weighted(diff: torch.Tensor, weight: torch.Tensor, luma_weight: float) -> torch.Tensor:
    denom = weight.sum().clamp_min(1.0)
    colour = (diff.abs() * weight).sum() / (denom * 3.0)
    luma = (_luma(diff).abs() * weight).sum() / denom
    return colour + luma_weight * luma


def temporal_loss(pred: torch.Tensor, pred_prev_warped: torch.Tensor, target: torch.Tensor,
                  target_prev_warped: torch.Tensor, confidence: torch.Tensor, luma_weight: float,
                  static_boost: float = 0.0) -> torch.Tensor:
    """Frame-to-frame change of the output must match the change of ground truth.

    Comparing *differences* (not pred_t vs warp(pred_t-1)) keeps legitimate
    changes such as moving shadows or muzzle flashes, but punishes shimmer the
    network adds on its own.  Disoccluded pixels (confidence 0) are excluded.
    Pixels whose ground truth does not change weigh up to 1 + static_boost
    times more: any change there is flicker by definition.
    """
    target_change = target - target_prev_warped
    diff = (pred - pred_prev_warped) - target_change
    static = torch.exp(-_luma(target_change).abs() / STATIC_TAU).detach()
    weight = confidence.detach() * (1.0 + static_boost * static)
    return _weighted(diff, weight, luma_weight)


def oscillation_loss(pred: torch.Tensor, pred_prev: torch.Tensor, pred_prev2: torch.Tensor, target: torch.Tensor,
                     target_prev: torch.Tensor, target_prev2: torch.Tensor, confidence: torch.Tensor,
                     luma_weight: float) -> torch.Tensor:
    """Second temporal difference (all inputs aligned to frame t) vs the ground truth's.

    x_t - 2 x_t-1 + x_t-2 is near zero for steady or smoothly changing pixels
    and large for alternation, which is what jittered reconstruction produces
    when it trusts the current samples too much.
    """
    diff = (pred - 2.0 * pred_prev + pred_prev2) - (target - 2.0 * target_prev + target_prev2)
    return _weighted(diff, confidence.detach(), luma_weight)


def frame_loss(pred: torch.Tensor, target: torch.Tensor, w: LossWeights) -> torch.Tensor:
    loss = w.l1 * (pred - target).abs().mean() + w.gradient * gradient_loss(pred, target)
    if w.ssim > 0.0:
        loss = loss + w.ssim * ssim_loss(pred, target)
    return loss
