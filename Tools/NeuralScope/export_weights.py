#!/usr/bin/env python3
"""Packs a trained checkpoint into the engine's .nsw weight file.

    python export_weights.py runs/medium.pt Assets/NeuralScope/scope_medium.nsw

File layout (little-endian).  The engine converts each row-major matrix to the
driver's opaque VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV
layout at load time (vkConvertCooperativeVectorMatrixNV); the scalar fallback
shader reads the row-major data directly.  Shipping row-major keeps the file
GPU/driver independent.

    offset  type        field
    0       char[4]     magic "NSW1"
    4       u32         version (1)
    8       u32         featureVersion (must match NeuralScopeCommon.slang)
    12      u32         inputDim          (64)
    16      u32         hidden            (multiple of 16)
    20      u32         hiddenLayers
    24      u32         outputDim         (5)
    28      u32         outputPadded      (16)
    32      u32         layerCount        (hiddenLayers + 1)
    36      u32         componentType     (0 = FP16)
    40      u32         dataOffset        (from file start, 64-byte aligned)
    44      u32         dataBytes
    48      f32         depthTolerance    (suggested runtime defaults)
    52      f32         historyMax
    56      f32         detailStrength
    60      u32         reserved
    64      LayerDesc[layerCount], 32 bytes each:
              u32 rows, cols, weightOffset, weightBytes, biasOffset, biasBytes, activation, reserved
            (offsets relative to dataOffset; weights 64-byte aligned, biases 16-byte aligned)

Matrices are [rows = outputs][cols = inputs], FP16, row stride = cols * 2 bytes.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import torch

from neural_scope.config import FEATURE_COUNT, FEATURE_VERSION, INPUT_DIM, OUTPUT_DIM, OUTPUT_PADDED, NetConfig
from neural_scope.model import NeuralScopeNet

MAGIC = b"NSW1"
VERSION = 1
HEADER = struct.Struct("<4s11I3fI")
LAYER = struct.Struct("<8I")
ACT_NONE, ACT_RELU = 0, 1


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def pack(model: NeuralScopeNet, params: dict) -> bytes:
    config = model.config
    layers = model.linear_layers()
    blob = bytearray()
    descs = []
    for index, conv in enumerate(layers):
        w = conv.weight.detach().float().cpu().numpy()[:, :, 0, 0]  # [out, in]
        b = conv.bias.detach().float().cpu().numpy()
        last = index == len(layers) - 1
        rows = OUTPUT_PADDED if last else w.shape[0]
        cols = w.shape[1]
        assert rows % 16 == 0 and cols % 16 == 0, "matrix dims must be multiples of 16"
        wp = np.zeros((rows, cols), np.float16)
        wp[: w.shape[0]] = w.astype(np.float16)
        bp = np.zeros((rows,), np.float16)
        bp[: b.shape[0]] = b.astype(np.float16)
        blob.extend(b"\0" * (_align(len(blob), 64) - len(blob)))
        w_off = len(blob)
        blob.extend(wp.tobytes(order="C"))
        blob.extend(b"\0" * (_align(len(blob), 16) - len(blob)))
        b_off = len(blob)
        blob.extend(bp.tobytes())
        descs.append((rows, cols, w_off, wp.nbytes, b_off, bp.nbytes, ACT_NONE if last else ACT_RELU, 0))
    data_offset = _align(HEADER.size + LAYER.size * len(descs), 64)
    header = HEADER.pack(MAGIC, VERSION, FEATURE_VERSION, INPUT_DIM, config.hidden, config.hidden_layers,
                         OUTPUT_DIM, OUTPUT_PADDED, len(descs), 0, data_offset, len(blob),
                         float(params.get("depth_tolerance", 0.02)), float(params.get("history_max", 0.95)),
                         float(params.get("detail_strength", 1.0)), 0)
    out = bytearray(header)
    for d in descs:
        out.extend(LAYER.pack(*d))
    out.extend(b"\0" * (data_offset - len(out)))
    out.extend(blob)
    return bytes(out)


def read(data: bytes) -> tuple[dict, list[tuple[np.ndarray, np.ndarray, int]]]:
    """Parses an .nsw file back (also documents the reader the engine implements)."""
    fields = HEADER.unpack_from(data, 0)
    if fields[0] != MAGIC or fields[1] != VERSION:
        raise ValueError("not an NSW1 file")
    keys = ["magic", "version", "featureVersion", "inputDim", "hidden", "hiddenLayers", "outputDim",
            "outputPadded", "layerCount", "componentType", "dataOffset", "dataBytes", "depthTolerance",
            "historyMax", "detailStrength", "reserved"]
    header = dict(zip(keys, fields))
    layers = []
    for i in range(header["layerCount"]):
        rows, cols, w_off, w_bytes, b_off, b_bytes, act, _ = LAYER.unpack_from(data, HEADER.size + i * LAYER.size)
        base = header["dataOffset"]
        w = np.frombuffer(data, np.float16, rows * cols, base + w_off).reshape(rows, cols)
        b = np.frombuffer(data, np.float16, rows, base + b_off)
        layers.append((w, b, act))
    return header, layers


def reference_fp16(layers, x: np.ndarray) -> np.ndarray:
    """What the shader computes: FP16 storage, FP16 activations between layers."""
    h = x.astype(np.float16)
    for w, b, act in layers:
        h = (w.astype(np.float32) @ h.astype(np.float32).T).T + b.astype(np.float32)
        if act == ACT_RELU:
            h = np.maximum(h, 0.0)
        h = h.astype(np.float16)
    return h.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    config = NetConfig(**ckpt["config"])
    if config.arch != "mlp":
        raise SystemExit(f"export of arch '{config.arch}' is not implemented yet (the engine runs the MLP only)")
    model = NeuralScopeNet(config)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    data = pack(model, ckpt.get("params", {}))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)

    # Round-trip check: FP16 file evaluated like the shader vs the FP32 PyTorch model.
    header, layers = read(data)
    x = np.random.default_rng(0).uniform(-0.5, 1.0, (4096, INPUT_DIM)).astype(np.float32)
    x[:, FEATURE_COUNT:] = 0.0
    with torch.no_grad():
        ref = model(torch.from_numpy(x)[:, :, None, None])[:, :, 0, 0].numpy()
    got = reference_fp16(layers, x)[:, :OUTPUT_DIM]
    err = np.abs(ref - got).max()
    print(f"wrote {args.output} ({len(data)} bytes, variant h{header['hidden']}_l{header['hiddenLayers']}), "
          f"max |fp32 - fp16| on outputs = {err:.2e}")
    if not np.isfinite(err) or err > 5e-2:
        raise SystemExit("FP16 export error too large: retrain with smaller weights or check for overflow")


if __name__ == "__main__":
    main()
