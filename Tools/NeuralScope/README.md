# Neural scope reconstruction

Replaces the full-quality second camera of a sniper scope (picture-in-picture)
with a cheap low-resolution render plus a tiny per-pixel MLP that runs inline
in a compute shader (RXNS-style, cooperative vectors, no external runtime).

```
scope camera (scale s, no shadows / volumetrics / post, high LOD, scope FOV)
   colour HDR ─┐
   depth ──────┼─► neural_scope_reconstruct.slang ─► lens HDR ─► tonemap ─► scope composite
   velocity ───┘        ▲          │
                        └─ history ┘ (ping-pong, lens resolution)
```

## Files

| Path | Role |
| --- | --- |
| `neural_scope/config.py` | Feature contract (`FEATURE_VERSION`), tiers, runtime knobs |
| `neural_scope/features.py` | Reference feature builder, twin of `NeuralScopeCommon.slang` + shader steps 1–4 |
| `neural_scope/model.py` | MLP (1x1 convs) + `resolve()` (residual + learned history blend) |
| `neural_scope/loss.py` | L1 + gradient + SSIM + temporal-difference loss (encoded space) |
| `neural_scope/dataset.py` | Capture format (`.npz` per frame) and a synthetic smoke-test scene |
| `train.py` | Recurrent training (the network consumes its own previous output) |
| `export_weights.py` | `.nsw` packer + FP16 round-trip check |
| `Engine/Shaders/PostProcess/neural_scope_reconstruct.slang` | Inference shader (CoopVec / scalar / no-network variants) |
| `Engine/Include/Engine/Renderer/NeuralScope/` | `NeuralScopePass`, `.nsw` parser, `BudgetController` |

## Model (feature contract v3)

Inspired by what is public about FSR 2/3 and DLSS 2:

* **Jittered cheap view** (Halton, 32 phases): accumulation over time adds real
  sub-pixel detail instead of re-sampling the same points every frame.
* **Kernel prediction**: the MLP outputs softmax weights over the 3x3 jittered
  samples and the bilinear base (a combination of real samples cannot invent
  detail and is stable), plus a small colour residual for lighting the cheap
  view lacks (fog, GI, reflections).
* **History**: variance-clipped (FSR), the unclipped history as a second input
  with a learned rectification weight, and an FSR-style accumulated-sample
  count in the history alpha (`F_HISTORY_AGE`).
* **Perceptual encoding** `sqrt(x / (1 + x))`; losses: L1 + gradient + temporal
  (difference of frame-to-frame changes vs the ground truth).
* The network starts exactly as the network-free upsample and learns from there.

## Workflow

```bash
python -m venv .venv && .venv/bin/pip install torch numpy
# capture (engine): Tests/NeuralScopeBenchmark, GE_SCOPE_TASK=capture, one run per scene
.venv/bin/python train.py --data captures/train --val-data captures/val --tier medium --iters 3000 \
    --out runs/medium.pt
.venv/bin/python validate.py --data captures/val runs/medium.pt
.venv/bin/python export_weights.py runs/medium.pt ../../Engine/Assets/NeuralScope/neural_scope_medium.nsw
```

Training is batched (`--batch` windows of `--seq-len` frames per step), reads
only the crops it needs from memory-mapped captures in DataLoader workers,
augments (horizontal flip, exposure), evaluates frame-only features once per
window and keeps an EMA of the weights, which is what is validated and saved.

## Capturing training data

The engine needs a capture mode that, for the same scope pose, renders both:

1. the cheap scope camera exactly as at runtime (same scale range, same
   jitter sequence, same disabled features), and
2. the full-quality PiP render at lens resolution (ground truth),

and writes the arrays listed in `dataset.py`. `low_depth` must be the same
linear depth the shader computes (`abs(viewDepth(deviceDepth))` from
`temporal_aa.slang`). Capture continuous shots (breathing sway, tracking a
moving target, fast flicks, zoom changes marked with `camera_cut`) across
all maps, times of day and weather. Mix cheap-camera scales in the data set —
the scale is an input feature, so one file covers dynamic resolution.

## Runtime contract

* The cheap camera uses the **scope's** view/projection for velocity, so motion
  vectors are already in the lens FOV. Never reuse the main camera's vectors.
* Render the cheap camera into the top-left `lowExtent` of images allocated at
  the maximum scale; `NeuralScopePass::FrameSettings::lowExtent` follows the
  budget controller without reallocations. Scale must stay <= 1.
* Set `cameraCut` when the scope is raised, the zoom level changes or the
  player teleports; history is then ignored for one frame.
* `exposure` must be the exposure the tonemapper applies to the lens image
  (the encoding `x / (1 + x)` is exposure-relative).
* Changing a feature: edit `features.py` and the shader together, bump
  `FEATURE_VERSION`/`NS_FEATURE_VERSION`/`NeuralScope::FeatureVersion`,
  retrain. The loader rejects mismatched files.
