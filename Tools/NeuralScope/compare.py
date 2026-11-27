#!/usr/bin/env python3
"""Builds the scope comparison report from Tests/NeuralScopeBenchmark (GE_SCOPE_TASK=compare).

    python3 compare.py <compare dir> <report dir>

Writes:
  comparison_<shot>.png   lens of every mode side by side (+ cheap input, bilinear), with a 3x zoom row
  frame_time.png          GPU frame time and scope cost per mode
  metrics.json / .md      PSNR / SSIM against the full render, timings
Needs numpy, Pillow and matplotlib (no torch).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from neural_scope.engine_capture import read_nsc  # noqa: E402

MODES = ["full", "upsample", "low", "medium", "high", "ultra"]
LABELS = {"full": "Full render (2nd camera)", "upsample": "Neural: upsample only", "low": "Neural Low (h16)",
          "medium": "Neural Medium (h32)", "high": "Neural High (h64)", "ultra": "Neural Ultra (h64x3)",
          "input": "Cheap input (nearest)", "bilinear": "Cheap input (bilinear)"}


def display(hdr: np.ndarray, exposure: float) -> np.ndarray:
    """Exposure + ACES fit + sRGB-ish gamma: close to what the game shows."""
    x = np.clip(np.nan_to_num(hdr.astype(np.float32)), 0, 65000) * exposure
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0, 1)
    return np.power(mapped, 1 / 2.2)


def masked(image: np.ndarray) -> np.ndarray:
    return image * lens_mask(*image.shape[:2])[..., None]


def resize(image: np.ndarray, size: tuple[int, int], nearest: bool) -> np.ndarray:
    pil = Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8))
    return np.asarray(pil.resize(size, Image.NEAREST if nearest else Image.BILINEAR)).astype(np.float32) / 255


def lens_mask(h: int, w: int) -> np.ndarray:
    """Pixels the eyepiece shows: the inscribed circle (the scope views are not rendered outside it)."""
    y, x = np.mgrid[0:h, 0:w]
    return ((x + 0.5) / w - 0.5) ** 2 + ((y + 0.5) / h - 0.5) ** 2 < 0.25


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mask = lens_mask(*a.shape[:2])
    mse = float(np.mean((a[mask] - b[mask]) ** 2))
    return 99.0 if mse <= 1e-12 else 10 * np.log10(1.0 / mse)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    def blur(x):
        k = np.ones(7) / 7
        x = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 0, x)
        return np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 1, x)
    ga = a.mean(axis=2)
    gb = b.mean(axis=2)
    mu_a, mu_b = blur(ga), blur(gb)
    va = blur(ga * ga) - mu_a ** 2
    vb = blur(gb * gb) - mu_b ** 2
    cov = blur(ga * gb) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    h, w = s.shape
    inner = np.zeros_like(s, dtype=bool)
    y, x = np.mgrid[0:h, 0:w]
    inner = ((x + 0.5) / w - 0.5) ** 2 + ((y + 0.5) / h - 0.5) ** 2 < 0.22
    return float(s[inner].mean())


def label(tile: np.ndarray, text: str, sub: str = "") -> Image.Image:
    img = Image.fromarray((np.clip(tile, 0, 1) * 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
        small = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = small = ImageFont.load_default()
    draw.rectangle([0, 0, img.width, 48 if sub else 28], fill=(0, 0, 0))
    draw.text((8, 4), text, fill=(255, 255, 255), font=font)
    if sub:
        draw.text((8, 27), sub, fill=(200, 200, 200), font=small)
    return img


def main() -> None:
    source, report = Path(sys.argv[1]), Path(sys.argv[2])
    report.mkdir(parents=True, exist_ok=True)
    timings = json.loads((source / "timings.json").read_text())
    shots = sorted({p.name.split("_", 1)[1] for p in source.glob("full_*.nsc")})
    metrics: dict[str, dict[str, list[float]]] = {m: {"psnr": [], "ssim": []} for m in MODES[1:] + ["bilinear"]}
    for shot in shots:
        header, arrays = read_nsc(source / f"full_{shot}")
        exposure = header["exposure"]
        reference = masked(display(arrays["lens"], exposure))
        h, w = reference.shape[:2]
        tiles: list[tuple[str, np.ndarray]] = [("full", reference)]
        for mode in MODES[1:]:
            path = source / f"{mode}_{shot}"
            if not path.exists():
                continue
            mh, ma = read_nsc(path)
            image = masked(display(ma["lens"], mh["exposure"]))
            tiles.append((mode, image))
            metrics[mode]["psnr"].append(psnr(image, reference))
            metrics[mode]["ssim"].append(ssim(image, reference))
            if mode == "upsample" and "low_color" in ma:
                low = display(ma["low_color"], mh["exposure"])
                tiles.insert(1, ("input", masked(resize(low, (w, h), nearest=True))))
                bilinear = masked(resize(low, (w, h), nearest=False))
                tiles.insert(2, ("bilinear", bilinear))
                metrics["bilinear"]["psnr"].append(psnr(bilinear, reference))
                metrics["bilinear"]["ssim"].append(ssim(bilinear, reference))
        # Zoom: the 1/3 x 1/3 window around the reticle centre, nearest x3.
        zy, zx, zs = h // 3, w // 3, h // 3
        columns = 4
        rows = (len(tiles) + columns - 1) // columns
        tile_w = w
        sheet = Image.new("RGB", (columns * tile_w, rows * (h + zs * 0 + h)), (20, 20, 20))
        for index, (mode, image) in enumerate(tiles):
            r, c = divmod(index, columns)
            sub = ""
            if mode in metrics and metrics[mode]["psnr"]:
                sub = f"PSNR {metrics[mode]['psnr'][-1]:.2f} dB  SSIM {metrics[mode]['ssim'][-1]:.3f}"
            if mode in timings:
                scope_ms = scope_cost(timings, mode)
                sub = (sub + "  " if sub else "") + f"scope {scope_ms:.2f} ms"
            sheet.paste(label(image, LABELS[mode], sub), (c * tile_w, r * 2 * h))
            zoom = resize(image[zy:zy + zs, zx:zx + zs], (w, h), nearest=True)
            sheet.paste(label(zoom, "3x zoom"), (c * tile_w, r * 2 * h + h))
        sheet.save(report / f"comparison_{Path(shot).stem}.png")
    summary = {m: {k: float(np.mean(v)) if v else None for k, v in d.items()} for m, d in metrics.items()}
    for mode in timings:
        summary.setdefault(mode, {})
        summary[mode]["frame_ms"] = timings[mode]["frame_ms"]
        summary[mode]["scope_ms"] = scope_cost(timings, mode)
        summary[mode]["status"] = timings[mode]["status"]
    (report / "metrics.json").write_text(json.dumps(summary, indent=2))
    frame_time_chart(timings, report / "frame_time.png")
    lines = ["| Mode | GPU frame (ms) | Scope cost (ms) | PSNR vs full (dB) | SSIM vs full |", "|---|---|---|---|---|"]
    for mode in ["no_scope", "bilinear"] + MODES:
        s = summary.get(mode)
        if not s:
            continue
        fmt = lambda v, f: (f % v) if isinstance(v, (int, float)) and v is not None else "—"
        lines.append(f"| {LABELS.get(mode, 'No scope')} | {fmt(s.get('frame_ms'), '%.2f')} | "
                     f"{fmt(s.get('scope_ms'), '%.2f')} | {fmt(s.get('psnr'), '%.2f')} | {fmt(s.get('ssim'), '%.3f')} |")
    (report / "metrics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def scope_cost(timings: dict, mode: str) -> float:
    """GPU time of the scope views (their top-level zones include the reconstruction)."""
    zones = timings[mode]["zones"]
    return float(zones.get("Scope View", 0.0) + zones.get("Neural Scope View", 0.0))


def frame_time_chart(timings: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = [m for m in ["no_scope"] + MODES if m in timings]
    names = [LABELS.get(m, "No scope") for m in order]
    frame = [timings[m]["frame_ms"] for m in order]
    scope = [scope_cost(timings, m) for m in order]
    recon = [timings[m]["zones"].get("NeuralScope.Neural reconstruction",
                                     timings[m]["zones"].get("Neural reconstruction", 0.0)) for m in order]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    y = np.arange(len(order))
    axes[0].barh(y, frame, color="#4c78a8")
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("GPU frame time, median (ms)")
    axes[0].set_title("Whole frame (1080p, Bistro)")
    for i, v in enumerate(frame):
        axes[0].text(v, i, f" {v:.2f}", va="center")
    axes[1].barh(y, scope, color="#f58518", label="scope view total")
    axes[1].barh(y, recon, color="#54a24b", label="of which: neural reconstruction")
    axes[1].set_yticks(y, [""] * len(order))
    axes[1].invert_yaxis()
    axes[1].set_xlabel("GPU time, median (ms)")
    axes[1].set_title("Scope cost")
    axes[1].legend(loc="lower right")
    for i, v in enumerate(scope):
        axes[1].text(v, i, f" {v:.2f}", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
