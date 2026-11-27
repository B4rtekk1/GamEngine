#!/usr/bin/env python3
"""Evaluates checkpoints on held-out engine sequences (full lens frames, recurrent like the engine).

    python validate.py --data <val dir> runs/medium.pt ...

Every sequence is unrolled from its first frame with the network's own output
as history. Metrics are computed inside the eyepiece circle only, skipping the
first `--warmup` frames (history still filling):
  psnr      PSNR in encoded (display-like) colour vs the full render
  l1        mean absolute error, encoded colour
  flicker   mean |(out_t - warp(out_t-1)) - (gt_t - warp(gt_t-1))|, the temporal loss term
Baselines: bilinear upsample of the cheap view, and the engine's network-free
upsample (NS_NETWORK=0).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from neural_scope.config import NetConfig, ResolveParams
from neural_scope.dataset import SequenceDataset
from neural_scope.features import build_features, decode, encode, full_frame_batch, warp
from neural_scope.model import build_model, network_free_output, resolve


def load_sequences(root: Path, limit: int | None = None) -> list:
    data = SequenceDataset(root, 2, cache=0)
    sequences = data.sequences[:limit] if limit else data.sequences
    from neural_scope.dataset import Frame

    def half(f):  # FP16 in RAM; full_frame_batch converts back to FP32 on the GPU
        return Frame(f.low_color.half(), f.low_depth, f.low_velocity.half(), f.target.half(), f.exposure,
                     f.jitter_uv, f.jitter_delta_uv, f.camera_cut)
    return [[half(data._get(p)) for p in files] for files in sequences]


def lens_mask(h: int, w: int, device) -> torch.Tensor:
    ys = (torch.arange(h, device=device) + 0.5) / h - 0.5
    xs = (torch.arange(w, device=device) + 0.5) / w - 0.5
    return (ys[:, None] ** 2 + xs[None, :] ** 2) < 0.24


@torch.no_grad()
def evaluate(predict, sequences, device, warmup: int = 4) -> dict[str, float]:
    """predict(feats, frame_batch) -> (encoded colour [1,3,H,W], samples [1,1,H,W])."""
    params = ResolveParams()
    sums = {"psnr": 0.0, "l1": 0.0, "flicker": 0.0}
    count = flick_count = 0
    for frames in sequences:
        out_h, out_w = frames[0].target.shape[-2:]
        mask = lens_mask(out_h, out_w, device)
        history = torch.zeros(1, 4, out_h, out_w, device=device)
        history_depth = torch.ones(1, 1, out_h, out_w, device=device)
        prev_pred = prev_target = None
        for t, f in enumerate(frames):
            batch, crop = full_frame_batch(f, device, history_valid=t > 0 and not f.camera_cut)
            feats = build_features(batch, history, history_depth, crop, params)
            pred, samples = predict(feats, batch)
            target = encode(f.target.unsqueeze(0).to(device).float(), batch.exposure)
            if t >= warmup:
                err = (pred - target)[0][:, mask]
                sums["psnr"] += float(-10.0 * torch.log10((err ** 2).mean().clamp_min(1e-12)))
                sums["l1"] += float(err.abs().mean())
                count += 1
                if prev_pred is not None:
                    diff = (pred - warp(prev_pred, feats.history_grid)) - (target - warp(prev_target, feats.history_grid))
                    weight = feats.confidence[0, 0] * mask
                    sums["flicker"] += float((diff.abs().mean(1)[0] * weight).sum() / weight.sum().clamp_min(1))
                    flick_count += 1
            history = torch.cat([decode(pred, batch.exposure), samples], dim=1)
            history_depth = feats.depth
            prev_pred, prev_target = pred, target
    return {"psnr": sums["psnr"] / max(count, 1), "l1": sums["l1"] / max(count, 1),
            "flicker": sums["flicker"] / max(flick_count, 1)}


def evaluate_model(model, sequences, device, warmup: int = 4) -> dict[str, float]:
    params = ResolveParams()
    was_training = model.training
    model.eval()
    result = evaluate(lambda feats, batch: resolve(model.predict(feats.features, batch, feats.low_pos), feats, params),
                      sequences, device, warmup)
    model.train(was_training)
    return result


def baselines(sequences, device, warmup: int = 4) -> dict[str, dict[str, float]]:
    params = ResolveParams()

    def bilinear(feats, batch):
        h, w = feats.base.shape[-2:]
        image = F.interpolate(encode(batch.low_color, batch.exposure), size=(h, w), mode="bilinear",
                              align_corners=False)
        return image, torch.ones(1, 1, h, w, device=device)

    def upsample_only(feats, _):
        return resolve(network_free_output(feats.base), feats, params)

    return {"bilinear (cheap view)": evaluate(bilinear, sequences, device, warmup),
            "upsample only (no network)": evaluate(upsample_only, sequences, device, warmup)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("checkpoints", nargs="*", type=Path)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sequences = load_sequences(args.data, args.limit)
    print(f"{len(sequences)} held-out sequences, {sum(map(len, sequences))} frames, device {device}")
    print(f"{'model':32s} {'PSNR dB':>8s} {'L1':>8s} {'flicker':>8s}")
    for name, r in baselines(sequences, device, args.warmup).items():
        print(f"{name:32s} {r['psnr']:8.2f} {r['l1']:8.4f} {r['flicker']:8.4f}", flush=True)
    for path in args.checkpoints:
        ckpt = torch.load(path, map_location=device)
        model = build_model(NetConfig(**ckpt["config"])).to(device)
        model.load_state_dict(ckpt["state_dict"])
        r = evaluate_model(model, sequences, device, args.warmup)
        print(f"{path.stem + ' (' + model.config.variant_name + ')':32s} {r['psnr']:8.2f} {r['l1']:8.4f} "
              f"{r['flicker']:8.4f}", flush=True)


if __name__ == "__main__":
    main()
