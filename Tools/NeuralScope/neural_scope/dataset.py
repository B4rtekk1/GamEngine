"""Training data: sequences captured from the engine (cheap scope camera + full PiP target).

Capture layout (one directory per continuous camera shot):

    <root>/<sequence>/frame_00000.npz
    <root>/<sequence>/frame_00001.npz ...

Each .npz holds:
    low_color      [h, w, 3] float16   linear HDR of the cheap scope camera
    low_depth      [h, w]    float32   linear view depth (metres, > 0; sky = far plane)
    low_velocity   [h, w, 2] float32   raw engine velocity in UV (includes jitter, TAA convention)
    target         [H, W, 3] float16   full-quality PiP render (ground truth), linear HDR
    exposure       ()        float32   exposure the tonemapper uses that frame
    jitter_uv      [2]       float32   current cheap-camera projection jitter in UV
    jitter_delta_uv[2]       float32   physical motion = raw velocity + jitter_delta_uv
    camera_cut     ()        bool      history must be discarded at this frame

Mix captures at several cheap-camera scales (e.g. 1/4 .. 1/2 of the lens
resolution): the scale is a network input, so one weight file serves the
whole dynamic-resolution range.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class Frame:
    low_color: torch.Tensor
    low_depth: torch.Tensor
    low_velocity: torch.Tensor
    target: torch.Tensor
    exposure: torch.Tensor
    jitter_uv: torch.Tensor
    jitter_delta_uv: torch.Tensor
    camera_cut: bool


def _load(path: Path) -> Frame:
    d = np.load(path)
    chw = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).permute(2, 0, 1)
    return Frame(
        low_color=chw(d["low_color"]),
        low_depth=torch.from_numpy(d["low_depth"].astype(np.float32))[None],
        low_velocity=chw(d["low_velocity"]),
        target=chw(d["target"]),
        exposure=torch.tensor(float(d["exposure"])),
        jitter_uv=torch.from_numpy(d["jitter_uv"].astype(np.float32)),
        jitter_delta_uv=torch.from_numpy(d["jitter_delta_uv"].astype(np.float32)),
        camera_cut=bool(d["camera_cut"]),
    )


def sequence_directories(root: Path) -> list[Path]:
    """Every directory below `root` (or `root` itself) that holds capture frames, e.g. scene/seq_N."""
    found = {p.parent for pattern in ("frame_*.nsc", "frame_*.npz") for p in Path(root).rglob(pattern)}
    return sorted(found)


class SequenceDataset:
    """Samples random windows of `length` consecutive frames.

    Reads .npz frames (format above) or the engine's .nsc captures
    (Tests/NeuralScopeBenchmark.cpp, GE_SCOPE_TASK=capture). Decoded frames are
    cached in memory (`cache` frames at most) since every window re-reads them.
    """

    def __init__(self, root: Path, length: int, cache: int = 4096):
        self.length = length
        self.sequences = []
        for p in sequence_directories(Path(root)):
            files = sorted(p.glob("frame_*.npz")) or sorted(p.glob("frame_*.nsc"))
            if len(files) >= length:
                self.sequences.append(files)
        if not self.sequences:
            raise FileNotFoundError(f"no sequence with >= {length} frames under {root}")
        self.cache_limit = cache
        self.cache: dict[Path, Frame] = {}

    def _get(self, path: Path) -> Frame:
        frame = self.cache.get(path)
        if frame is None:
            if path.suffix == ".nsc":
                from .engine_capture import load_frame
                frame = load_frame(path)
            else:
                frame = _load(path)
            if len(self.cache) < self.cache_limit:
                # FP16 in RAM (1080p captures are ~3 MB per frame instead of 6); depth stays FP32.
                frame = Frame(frame.low_color.half(), frame.low_depth, frame.low_velocity.half(),
                              frame.target.half(), frame.exposure, frame.jitter_uv, frame.jitter_delta_uv,
                              frame.camera_cut)
                self.cache[path] = frame
        return frame

    def sample(self) -> list[Frame]:
        files = random.choice(self.sequences)
        start = random.randint(0, len(files) - self.length)
        # A cut inside the window restarts accumulation; the trainer handles it via camera_cut.
        return [self._get(p) for p in files[start:start + self.length]]


class SyntheticDataset:
    """Procedural panning scene for smoke tests of the whole pipeline (no engine needed).

    The "target" is a sharp, high-frequency texture with fake lighting; the cheap
    input is a box-downsampled, darker, unlit version of it.  Useful only to
    verify that training, export and the shader agree, not for real quality.
    """

    def __init__(self, length: int, out_size: tuple[int, int] = (256, 256), scale: float = 0.5, seed: int = 0):
        self.length = length
        self.out_w, self.out_h = out_size
        self.scale = scale
        self.rng = np.random.default_rng(seed)

    def _texture(self, w: int, h: int) -> torch.Tensor:
        noise = torch.from_numpy(self.rng.random((1, 3, h // 8, w // 8)).astype(np.float32))
        coarse = F.interpolate(noise, size=(h, w), mode="bicubic", align_corners=False)
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        stripes = (torch.sin(x * 0.7) * torch.sin(y * 0.45) > 0.3).float()[None, None]
        return (coarse.clamp(0, 1) * 2.0 + stripes * 3.0)

    def sample(self) -> list[Frame]:
        w, h = self.out_w, self.out_h
        lw, lh = int(round(w * self.scale)), int(round(h * self.scale))
        pad = 64
        world = self._texture(w + 2 * pad, h + 2 * pad)
        angle = self.rng.uniform(0, 2 * math.pi)
        speed = self.rng.uniform(0.0, 3.0)  # output pixels per frame
        vx, vy = math.cos(angle) * speed, math.sin(angle) * speed
        frames = []
        for t in range(self.length):
            ox, oy = pad + vx * t, pad + vy * t
            theta = torch.tensor([[[w / (w + 2 * pad), 0, (2 * (ox + w / 2) / (w + 2 * pad)) - 1],
                                   [0, h / (h + 2 * pad), (2 * (oy + h / 2) / (h + 2 * pad)) - 1]]],
                                 dtype=torch.float32)
            grid = F.affine_grid(theta, (1, 3, h, w), align_corners=False)
            target = F.grid_sample(world, grid, mode="bilinear", align_corners=False)[0]
            low = F.interpolate(target[None], size=(lh, lw), mode="area")[0] * 0.6  # "unlit" & blurry
            # Content moves by -v, so the previous position of a pixel is uv + v: raw velocity = -v.
            vel = torch.empty(2, lh, lw)
            vel[0] = -vx / w
            vel[1] = -vy / h
            frames.append(Frame(low, torch.full((1, lh, lw), 10.0), vel, target, torch.tensor(1.0),
                                torch.zeros(2), torch.zeros(2), t == 0))
        return frames


# --- Fast batched pipeline (engine .nsc captures) ----------------------------

class _NscFile:
    """Header + memory-mapped arrays of one .nsc capture (only crops are ever read)."""

    def __init__(self, path: Path):
        import json
        import struct
        with open(path, "rb") as f:
            head = f.read(8)
            if head[:4] != b"NSC1":
                raise ValueError(f"{path}: not an NSC1 capture")
            (size,) = struct.unpack("<I", head[4:8])
            header = json.loads(f.read(size))
        base = 8 + size
        self.header = header
        self.arrays = {name: np.memmap(path, dtype=np.dtype("<" + d["dtype"]), mode="r",
                                       offset=base + d["offset"], shape=tuple(d["shape"]))
                       for name, d in header.pop("arrays").items()}


class WindowDataset(torch.utils.data.IterableDataset):
    """Endless random training windows: `length` consecutive frames, one output
    crop inside the eyepiece, the matching cheap-view canvas, augmented.

    Every sequence directory under each root is a capture sequence. Workers keep
    a small LRU of memory-mapped files, so RAM stays flat however large the
    data set is; the page cache does the rest.
    """

    MARGIN = 4  # cheap-view texels around the crop: 5x5 window, bilinear tap, jitter

    def __init__(self, roots: list[Path], length: int, crop: int, flip: bool = True, exposure_jitter: float = 0.75,
                 seed: int = 0, margin: int = MARGIN, align: int = 1):
        self.length, self.crop, self.flip, self.exposure_jitter, self.seed = length, crop, flip, exposure_jitter, seed
        # align: canvas origin multiple (the learned context's pooling grid starts at texel 0).
        self.margin, self.align = margin, max(align, 1)
        self.sequences = []
        for root in roots:
            for p in sequence_directories(Path(root)):
                files = sorted(p.glob("frame_*.nsc"))
                if len(files) >= length:
                    self.sequences.append(files)
        if not self.sequences:
            raise FileNotFoundError(f"no sequence with >= {length} frames under {roots}")
        self.frames = sum(map(len, self.sequences))

    def _open(self, path: Path) -> _NscFile:
        cache = self._cache
        if path in cache:
            cache[path] = cache.pop(path)
            return cache[path]
        if len(cache) >= 192:
            cache.pop(next(iter(cache)))
        cache[path] = _NscFile(path)
        return cache[path]

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (info.id if info else 0) * 7919)
        self._cache = {}
        while True:
            yield self._sample(rng)

    def _sample(self, rng: np.random.Generator) -> dict:
        files = self.sequences[rng.integers(len(self.sequences))]
        start = int(rng.integers(0, len(files) - self.length + 1))
        caps = [self._open(p) for p in files[start:start + self.length]]
        out_h, out_w = caps[0].arrays["target"].shape[:2]
        low_h, low_w = caps[0].arrays["low_color"].shape[:2]
        cw = ch = min(self.crop, out_w, out_h)
        # Crop centred inside the eyepiece circle.
        for _ in range(32):
            ox, oy = int(rng.integers(0, out_w - cw + 1)), int(rng.integers(0, out_h - ch + 1))
            cx, cy = (ox + cw / 2) / out_w - 0.5, (oy + ch / 2) / out_h - 0.5
            if cx * cx + cy * cy < 0.3 ** 2:
                break
        lx0 = max(int(np.floor(ox / out_w * low_w)) - self.margin, 0) // self.align * self.align
        ly0 = max(int(np.floor(oy / out_h * low_h)) - self.margin, 0) // self.align * self.align
        lx1 = min(int(np.ceil((ox + cw) / out_w * low_w)) + self.margin, low_w)
        ly1 = min(int(np.ceil((oy + ch) / out_h * low_h)) + self.margin, low_h)
        from .engine_capture import linear_depth
        color, depth, velocity, target, scalars = [], [], [], [], []
        exposure_scale = 2.0 ** rng.uniform(-self.exposure_jitter, self.exposure_jitter)
        for i, cap in enumerate(caps):
            a, h = cap.arrays, cap.header
            color.append(np.asarray(a["low_color"][ly0:ly1, lx0:lx1]).transpose(2, 0, 1))
            depth.append(linear_depth(np.asarray(a["low_depth_device"][ly0:ly1, lx0:lx1]), h["projection_a"],
                                      h["projection_b"])[None])
            velocity.append(np.asarray(a["low_velocity"][ly0:ly1, lx0:lx1]).transpose(2, 0, 1))
            target.append(np.asarray(a["target"][oy:oy + ch, ox:ox + cw]).transpose(2, 0, 1))
            cut = i == 0 or bool(h.get("camera_cut", 0))
            scalars.append([h["exposure"] * exposure_scale, h.get("jitter_u", 0.0), h.get("jitter_v", 0.0),
                            h.get("jitter_delta_u", 0.0), h.get("jitter_delta_v", 0.0), 0.0 if cut else 1.0])
        sample = {
            "low_color": np.stack(color).astype(np.float16), "low_depth": np.stack(depth).astype(np.float32),
            "low_velocity": np.stack(velocity).astype(np.float16), "target": np.stack(target).astype(np.float16),
            "scalars": np.asarray(scalars, np.float32),
            "low_origin": np.asarray([lx0, ly0], np.float32), "low_size": np.asarray([low_w, low_h], np.float32),
            "out_origin": np.asarray([ox, oy], np.float32), "out_size": np.asarray([out_w, out_h], np.float32),
        }
        if self.flip and rng.random() < 0.5:
            # Mirror horizontally: images, x motion and x jitter flip; origins re-measured from the right.
            for key in ("low_color", "low_depth", "low_velocity", "target"):
                sample[key] = np.ascontiguousarray(sample[key][..., ::-1])
            sample["low_velocity"][:, 0] *= -1
            sample["scalars"][:, 1] *= -1
            sample["scalars"][:, 3] *= -1
            sample["low_origin"][0] = low_w - lx1
            sample["out_origin"][0] = out_w - (ox + cw)
        return sample


def collate_windows(samples: list[dict]) -> dict:
    """Pads every cheap-view canvas (edge replication) to the batch's largest and stacks."""
    hc = max(s["low_color"].shape[-2] for s in samples)
    wc = max(s["low_color"].shape[-1] for s in samples)
    out = {}
    for key in samples[0]:
        values = []
        for s in samples:
            v = s[key]
            if key.startswith("low_") and v.ndim == 4:
                v = np.pad(v, ((0, 0), (0, 0), (0, hc - v.shape[-2]), (0, wc - v.shape[-1])), mode="edge")
            values.append(v)
        out[key] = torch.from_numpy(np.stack(values))
    return out
