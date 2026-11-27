"""Reader for the engine's .nsc scope captures (Tests/NeuralScopeBenchmark.cpp).

Layout: b"NSC1", u32 header size, JSON header, raw little-endian arrays.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np


def read_nsc(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    data = Path(path).read_bytes()
    if data[:4] != b"NSC1":
        raise ValueError(f"{path}: not an NSC1 capture")
    (size,) = struct.unpack_from("<I", data, 4)
    header = json.loads(data[8:8 + size])
    base = 8 + size
    arrays = {}
    for name, desc in header.pop("arrays").items():
        dtype = np.dtype("<" + desc["dtype"])
        count = int(np.prod(desc["shape"]))
        arrays[name] = np.frombuffer(data, dtype, count, base + desc["offset"]).reshape(desc["shape"])
    return header, arrays


def linear_depth(device_depth: np.ndarray, projection_a: float, projection_b: float) -> np.ndarray:
    """Same conversion as viewDepth() in neural_scope_reconstruct.slang / temporal_aa.slang."""
    return np.abs(projection_b / np.minimum(device_depth + projection_a, -1e-6)).astype(np.float32)


def load_frame(path: Path):
    """Decodes one training frame (needs torch; read_nsc alone does not)."""
    import torch
    from .dataset import Frame
    header, arrays = read_nsc(path)
    chw = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).permute(2, 0, 1)
    depth = linear_depth(arrays["low_depth_device"], header["projection_a"], header["projection_b"])
    color = np.nan_to_num(arrays["low_color"].astype(np.float32), nan=0.0, posinf=65000.0)
    target = np.nan_to_num(arrays["target"].astype(np.float32), nan=0.0, posinf=65000.0)
    return Frame(
        low_color=chw(color),
        low_depth=torch.from_numpy(depth)[None],
        low_velocity=chw(arrays["low_velocity"]),
        target=chw(target),
        exposure=torch.tensor(float(header["exposure"])),
        jitter_uv=torch.tensor([header.get("jitter_u", 0.0), header.get("jitter_v", 0.0)], dtype=torch.float32),
        jitter_delta_uv=torch.tensor([header.get("jitter_delta_u", 0.0), header.get("jitter_delta_v", 0.0)],
                                     dtype=torch.float32),
        camera_cut=bool(header.get("camera_cut", 0)),
    )
