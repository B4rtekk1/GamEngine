#!/usr/bin/env python3
"""Trains the neural scope reconstruction network (recurrent, truncated BPTT, batched).

    python train.py --data captures/bistro captures/sponza --val-data captures/val --tier medium \
                    --iters 3000 --batch 16 --out runs/medium.pt

Every step unrolls `--seq-len` frames for `--batch` windows at once: frame t
consumes the network's own output of frame t-1 as history, exactly as the
engine does at runtime, so the learned history weights see their own errors.

Speed: windows come from a multi-worker DataLoader that only reads the crops
it needs (memory-mapped captures), the whole batch is one set of tensor ops
on the GPU, and the network is evaluated per pixel as 1x1 convolutions.
An exponential moving average of the weights is what gets validated and saved.
"""

from __future__ import annotations

import argparse
import math
import copy
import random
import time
from pathlib import Path

import torch

import validate
from neural_scope.config import CONTEXT_ALIGN, TIERS, NetConfig, ResolveParams
from neural_scope.dataset import WindowDataset, collate_windows
from neural_scope.features import Crop, FrameBatch, build_dynamic, build_static, decode, encode, warp
from neural_scope.loss import LossWeights, frame_loss, oscillation_loss, temporal_loss
from neural_scope.model import build_model, resolve


def lens_mask(out_origin: torch.Tensor, out_size: torch.Tensor, ch: int, cw: int) -> torch.Tensor:
    """[B,1,ch,cw]: pixels inside the eyepiece circle (only those are rendered and shown)."""
    device = out_origin.device
    ys = torch.arange(ch, device=device, dtype=torch.float32).view(1, ch, 1) + 0.5
    xs = torch.arange(cw, device=device, dtype=torch.float32).view(1, 1, cw) + 0.5
    u = (xs + out_origin[:, 0].view(-1, 1, 1)) / out_size[:, 0].view(-1, 1, 1) - 0.5
    v = (ys + out_origin[:, 1].view(-1, 1, 1)) / out_size[:, 1].view(-1, 1, 1) - 0.5
    return (u * u + v * v < 0.25).float().unsqueeze(1)


def unroll(model, batch: dict, params: ResolveParams, weights: LossWeights, device,
           burn_in: int = 0) -> tuple[torch.Tensor, float]:
    """Unrolls a batch of windows. The first `burn_in` frames run without gradients or loss:
    they only build a mature history (many accumulated samples), as in the game, so the
    trained frames see the history distribution the engine produces after long accumulation."""
    g = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    b, steps, _, ch, cw = g["target"].shape
    crop = Crop(0, 0, cw, ch)
    mask = lens_mask(g["out_origin"], g["out_size"], ch, cw)
    history = torch.zeros(b, 4, ch, cw, device=device)
    history_depth = torch.ones(b, 1, ch, cw, device=device)
    prev_pred = prev_target = None
    # Frame t-2 aligned to frame t-1 (for the second temporal difference) and its confidence.
    prev2_pred = prev2_target = prev_confidence = None
    total = torch.zeros((), device=device)
    psnr = 0.0
    # Frame-only features are computed per step (all 16 frames of a window at once do not
    # fit 4 GB); the first layer's static part is added to the 8 history channels.
    trained = steps - burn_in

    def frame(t: int) -> FrameBatch:
        s = g["scalars"][:, t]
        return FrameBatch(g["low_color"][:, t].float(), g["low_depth"][:, t], g["low_velocity"][:, t].float(),
                          g["low_origin"], g["low_size"], g["out_origin"], g["out_size"], s[:, 0], s[:, 1:3],
                          s[:, 3:5], s[:, 5])

    for t in range(steps):
        burning = t < burn_in
        current = frame(t)
        with torch.no_grad():
            static = build_static(current, crop)
        if burning:
            with torch.no_grad():
                dynamic, feats = build_dynamic(static, g["out_origin"], g["out_size"], g["scalars"][:, t, 5],
                                               history, history_depth, params)
                pre = model.static_preactivation(static.features, model.context_features(current, static.low_pos))
                colour, samples = resolve(model.forward_split(pre, dynamic), feats, params)
                target = encode(g["target"][:, t].float(), static.exposure)
                pred, tgt = colour * mask, target * mask
                history = torch.cat([decode(colour, static.exposure), samples], dim=1)
                history_depth = feats.depth
                confidence = feats.confidence * mask
                if prev_pred is not None:
                    prev2_pred = warp(prev_pred, feats.history_grid)
                    prev2_target = warp(prev_target, feats.history_grid)
                prev_confidence = confidence
                prev_pred, prev_target = pred, tgt
            continue
        dynamic, feats = build_dynamic(static, g["out_origin"], g["out_size"], g["scalars"][:, t, 5], history,
                                       history_depth, params)
        pre = model.static_preactivation(static.features, model.context_features(current, static.low_pos))
        colour, samples = resolve(model.forward_split(pre, dynamic), feats, params)
        target = encode(g["target"][:, t].float(), static.exposure)
        pred, tgt = colour * mask, target * mask
        loss = frame_loss(pred, tgt, weights)
        confidence = feats.confidence * mask
        next_prev2 = None
        if prev_pred is not None:
            pred_prev = warp(prev_pred, feats.history_grid)
            target_prev = warp(prev_target, feats.history_grid)
            loss = loss + weights.temporal * temporal_loss(pred, pred_prev, tgt, target_prev, confidence,
                                                           weights.luma_temporal, weights.static_boost)
            if prev2_pred is not None and weights.oscillation > 0.0:
                both = confidence * warp(prev_confidence, feats.history_grid)
                loss = loss + weights.oscillation * oscillation_loss(
                    pred, pred_prev, warp(prev2_pred, feats.history_grid), tgt, target_prev,
                    warp(prev2_target, feats.history_grid), both, weights.luma_temporal)
            next_prev2 = (pred_prev, target_prev)
        # The first frame has no history and is dominated by the base; weight it less.
        total = total + loss * (0.25 if t == 0 else 1.0)
        with torch.no_grad():
            mse = ((pred - tgt) ** 2).sum() / (mask.sum() * 3).clamp_min(1)
            psnr += float(-10.0 * torch.log10(mse.clamp_min(1e-10))) / trained
        history = torch.cat([decode(colour, static.exposure), samples], dim=1)
        history_depth = feats.depth
        # Frame t-1 aligned to frame t becomes next step's "t-2 aligned to t-1".
        prev2_pred, prev2_target = next_prev2 if next_prev2 is not None else (None, None)
        prev_confidence = confidence
        prev_pred, prev_target = pred, tgt
    return total / trained, psnr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, nargs="+", required=True, help="capture roots (sequence directories inside)")
    ap.add_argument("--val-data", type=Path, help="held-out captures; keeps the best checkpoint")
    ap.add_argument("--tier", choices=TIERS.keys(), default="medium")
    ap.add_argument("--hidden", type=int, help="override tier width (multiple of 16)")
    ap.add_argument("--hidden-layers", type=int, help="override tier depth")
    ap.add_argument("--arch", choices=("mlp", "unet"), default="mlp",
                    help="unet: learned ContextUNet features feed the same per-pixel MLP")
    ap.add_argument("--margin", type=int, help="cheap-view texels around each crop (default 4 mlp, 24 unet)")
    ap.add_argument("--seq-len", type=int, default=8, help="trained frames per window")
    ap.add_argument("--burn-in", type=int, default=8, help="history-building frames before them (no gradient)")
    ap.add_argument("--crop", type=int, default=160)
    ap.add_argument("--batch", type=int, default=16, help="sequence windows per step (one batched unroll)")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--minutes", type=float,
                    help="train for this wall-clock budget instead of --iters (LR schedule follows elapsed time)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--temporal-weight", type=float, default=LossWeights.temporal)
    ap.add_argument("--oscillation-weight", type=float, default=LossWeights.oscillation)
    ap.add_argument("--static-boost", type=float, default=LossWeights.static_boost)
    ap.add_argument("--score-flicker-weight", type=float, default=4.0,
                    help="checkpoint selection: validation l1 + this * flicker")
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--val-sequences", type=int, default=12)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ema", type=float, default=0.995, help="weight EMA decay (validated and saved)")
    ap.add_argument("--init", type=Path, help="start from this checkpoint (same architecture)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tier = TIERS[args.tier]
    config = NetConfig(hidden=args.hidden or tier.hidden, hidden_layers=args.hidden_layers or tier.hidden_layers,
                       arch=args.arch)
    # The U-Net sees ~70 cheap-view texels: give it real context around the crop
    # and the engine's pooling grid (CONTEXT_ALIGN-aligned canvas origins).
    margin = args.margin if args.margin is not None else (24 if config.arch == "unet" else WindowDataset.MARGIN)
    align = CONTEXT_ALIGN if config.arch == "unet" else 1

    data = WindowDataset(args.data, args.burn_in + args.seq_len, args.crop, seed=args.seed, margin=margin,
                         align=align)
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch, num_workers=args.workers,
                                         collate_fn=collate_windows, pin_memory=device.type == "cuda",
                                         persistent_workers=args.workers > 0,
                                         prefetch_factor=4 if args.workers > 0 else None)
    params = ResolveParams()
    weights = LossWeights(temporal=args.temporal_weight, oscillation=args.oscillation_weight,
                          static_boost=args.static_boost)
    model = build_model(config).to(device)
    if args.init:
        # An MLP checkpoint may initialise a unet model (its context starts at zero).
        missing, unexpected = model.load_state_dict(torch.load(args.init, map_location=device)["state_dict"],
                                                    strict=False)
        if unexpected or any(not k.startswith("context.") for k in missing):
            raise SystemExit(f"--init does not match: missing {missing}, unexpected {unexpected}")
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    budget = args.minutes * 60.0 if args.minutes else None
    if budget:
        # Same shape as OneCycle (5% warm-up, cosine decay) over elapsed time.
        def time_lr(fraction: float) -> float:
            if fraction < 0.05:
                return args.lr * (0.04 + 0.96 * fraction / 0.05)
            return args.lr * (1e-4 + (1.0 - 1e-4) * 0.5 * (1.0 + math.cos(math.pi * min((fraction - 0.05) / 0.95, 1.0))))
        args.iters = 10 ** 9

        class _TimeSchedule:
            def step(self) -> None:
                lr = time_lr((time.time() - started) / budget)
                for group in optimiser.param_groups:
                    group["lr"] = lr

            def get_last_lr(self) -> list[float]:
                return [optimiser.param_groups[0]["lr"]]

        schedule = _TimeSchedule()
        for group in optimiser.param_groups:
            group["lr"] = time_lr(0.0)
    else:
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=args.lr, total_steps=args.iters,
                                                       pct_start=0.05)
    val_sequences = validate.load_sequences(args.val_data, args.val_sequences) if args.val_data else []
    print(f"training {config.variant_name} on {device}, params={sum(p.numel() for p in model.parameters())}, "
          f"{len(data.sequences)} sequences / {data.frames} frames, batch {args.batch} x ({args.burn_in} burn-in + "
          f"{args.seq_len}) frames, "
          f"crop {args.crop}, margin {margin}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save(path: Path) -> None:
        torch.save({"config": config.to_dict(), "state_dict": ema.state_dict(), "params": vars(params)}, path)

    best = None
    smoothed = None
    skipped = 0
    started = time.time()
    batches = iter(loader)
    for it in range(1, args.iters + 1):
        last = budget is not None and time.time() - started >= budget
        loss, psnr = unroll(model, next(batches), params, weights, device, burn_in=args.burn_in)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not (torch.isfinite(loss) and torch.isfinite(norm)):
            # Never let one bad batch poison the weights; report it instead.
            skipped += 1
            print(f"it {it:6d}: non-finite loss/gradient, step skipped ({skipped} so far)", flush=True)
            schedule.step()
            continue
        optimiser.step()
        schedule.step()
        with torch.no_grad():
            decay = min(args.ema, (1.0 + it) / (10.0 + it))
            for e, p in zip(ema.parameters(), model.parameters()):
                e.lerp_(p, 1.0 - decay)
        value = loss.item()
        smoothed = value if smoothed is None else 0.95 * smoothed + 0.05 * value
        if it % 25 == 0 or it == 1 or last:
            rate = it / (time.time() - started)
            total = "time" if budget else str(args.iters)
            print(f"it {it:6d}/{total}  loss {value:.4f}  smoothed {smoothed:.4f}  psnr {psnr:5.2f}  "
                  f"lr {schedule.get_last_lr()[0]:.2e}  {rate:4.1f} it/s  {time.time() - started:6.1f}s", flush=True)
        if val_sequences and (it % args.val_every == 0 or it == args.iters or last):
            r = validate.evaluate_model(ema, val_sequences, device)
            r["score"] = r["l1"] + args.score_flicker_weight * r["flicker"]
            improved = best is None or r["score"] < best["score"]
            if improved:
                best = dict(r, it=it)
                save(args.out)
            print(f"VAL it {it:6d}  psnr {r['psnr']:.2f} dB  l1 {r['l1']:.4f}  flicker {r['flicker']:.4f}  "
                  f"score {r['score']:.4f}{'  * best' if improved else ''}", flush=True)
        if last:
            break
    if not val_sequences:
        save(args.out)
    else:
        print(f"best: it {best['it']}  psnr {best['psnr']:.2f} dB  l1 {best['l1']:.4f}  flicker {best['flicker']:.4f}")
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
