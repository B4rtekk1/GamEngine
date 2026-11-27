#!/usr/bin/env python3
"""Renders what the models produce on held-out sequences: lens images and flicker maps.

    python visualize.py --data <val dir> --out <dir> runs/medium.pt [runs/other.pt ...]

For one sequence per scene it unrolls every model like the engine does and writes
  <scene>.png  rows: full render (ground truth), cheap input (nearest), bilinear,
               network-free upsample, each checkpoint; columns: the whole lens at
               frame --frame and a 3x zoom of its centre
  <scene>_flicker.png  per-pixel flicker heat map averaged over the sequence:
               |(out_t - warp(out_t-1)) - (gt_t - warp(gt_t-1))|, bright = flickers
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from neural_scope.config import NetConfig, ResolveParams
from neural_scope.dataset import SequenceDataset, sequence_directories
from neural_scope.features import build_features, decode, encode, full_frame_batch, warp
from neural_scope.model import build_model, network_free_output, resolve


def tonemap(linear: np.ndarray, exposure: float) -> np.ndarray:
    x = np.clip(np.nan_to_num(linear), 0, 65000) * exposure
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.power(np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0, 1), 1 / 2.2)


@torch.no_grad()
def run(predict, frames, device, frame_index):
    params = ResolveParams()
    out_h, out_w = frames[0].target.shape[-2:]
    history = torch.zeros(1, 4, out_h, out_w, device=device)
    history_depth = torch.ones(1, 1, out_h, out_w, device=device)
    flicker = torch.zeros(out_h, out_w, device=device)
    count = 0
    prev = prev_gt = None
    image = None
    for t, f in enumerate(frames):
        batch, crop = full_frame_batch(f, device, history_valid=t > 0)
        feats = build_features(batch, history, history_depth, crop, params)
        pred, samples = predict(feats, batch)
        gt = encode(f.target.unsqueeze(0).to(device).float(), batch.exposure)
        if prev is not None and t >= 4:
            diff = (pred - warp(prev, feats.history_grid)) - (gt - warp(prev_gt, feats.history_grid))
            flicker += diff.abs().mean(1)[0] * feats.confidence[0, 0]
            count += 1
        if t == frame_index:
            image = decode(pred, batch.exposure)[0].permute(1, 2, 0).cpu().numpy()
        history = torch.cat([decode(pred, batch.exposure), samples], dim=1)
        history_depth = feats.depth
        prev, prev_gt = pred, gt
    return image, (flicker / max(count, 1)).cpu().numpy()


def labelled(image: np.ndarray, text: str, size: int) -> Image.Image:
    tile = Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)
    draw = ImageDraw.Draw(tile)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    draw.rectangle([0, 0, size, 22], fill=(0, 0, 0))
    draw.text((6, 3), text, fill=(255, 255, 255), font=font)
    return tile


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frame", type=int, default=30)
    ap.add_argument("--size", type=int, default=360)
    ap.add_argument("checkpoints", nargs="*", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = ResolveParams()
    models = []
    for path in args.checkpoints:
        ckpt = torch.load(path, map_location=device)
        model = build_model(NetConfig(**ckpt["config"])).to(device).eval()
        model.load_state_dict(ckpt["state_dict"])
        models.append((path.stem, model))
    # One sequence per scene directory.
    scenes = {}
    for directory in sequence_directories(args.data):
        scenes.setdefault(directory.parent.name, directory)
    for scene, directory in scenes.items():
        data = SequenceDataset(directory.parent, 2, cache=0)
        files = next(files for files in data.sequences if files[0].parent == directory)
        frames = [data._get(p) for p in files]
        f = frames[args.frame]
        exposure = float(f.exposure)
        h, w = f.target.shape[-2:]
        rows = [("Full render (target)", f.target.permute(1, 2, 0).numpy(), None)]
        low = F.interpolate(f.low_color.unsqueeze(0), size=(h, w), mode="nearest")[0].permute(1, 2, 0).numpy()
        rows.append(("Cheap input (nearest)", low, None))

        def bilinear(feats, batch):
            image = F.interpolate(encode(batch.low_color, batch.exposure), size=(h, w), mode="bilinear",
                                  align_corners=False)
            return image, torch.ones(1, 1, h, w, device=device)

        candidates = [("Bilinear", bilinear),
                      ("Upsample (no network)", lambda feats, _: resolve(network_free_output(feats.base), feats, params))]
        candidates += [(name, lambda feats, batch, m=m: resolve(m.predict(feats.features, batch, feats.low_pos), feats, params)) for name, m in models]
        for name, predict in candidates:
            image, flicker = run(predict, frames, device, args.frame)
            rows.append((name, image, flicker))
        s = args.size
        z0, z1 = h // 3, 2 * h // 3
        sheet = Image.new("RGB", (2 * s, s * len(rows)), (16, 16, 16))
        for i, (name, image, _) in enumerate(rows):
            display = tonemap(image, exposure)
            sheet.paste(labelled(display, name, s), (0, i * s))
            sheet.paste(labelled(display[z0:z1, z0:z1], "3x zoom", s), (s, i * s))
        sheet.save(args.out / f"{scene}.png")
        maps = [(name, flicker) for name, _, flicker in rows if flicker is not None]
        scale = max(float(np.percentile(m, 99.5)) for _, m in maps) or 1.0
        heat = Image.new("RGB", (s * len(maps), s), (0, 0, 0))
        for i, (name, m) in enumerate(maps):
            v = np.clip(m / scale, 0, 1)
            rgb = np.stack([v, v ** 2, v ** 4], -1)  # black -> red -> yellow -> white
            mean = float(m.mean())
            heat.paste(labelled(rgb, f"{name}  mean {mean * 1000:.2f}e-3", s), (i * s, 0))
        heat.save(args.out / f"{scene}_flicker.png")
        print(f"{scene}: " + ", ".join(f"{n} flicker {float(m.mean()) * 1000:.2f}e-3" for n, m in maps), flush=True)


if __name__ == "__main__":
    main()
