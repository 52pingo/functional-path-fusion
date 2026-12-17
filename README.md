# V20p — intermediate version of the functional-path fusion framework

![V20p visible–thermal detection pipeline](assets/v20p_overview.png)

![V20p fusion level: P1 channel interaction, P2 structural exchange, P3 detail selection](assets/v20p_block.png)

This repository hosts an intermediate version (**V20p**) of the visible–thermal fusion architecture, released for transparency. It contains the V20p fusion block, in which multi-level interaction terms are added to a dual-modal mean anchor:

```
anchor = (F_ir + F_rgb) / 2
fused  = anchor + sigmoid(w1) * P1 + sigmoid(w2) * P2 + sigmoid(w3) * P3
out    = fused + Refine(fused)
```

The three interaction terms, shown in the block diagram above:

- **P1 · Channel interaction** — zero-initialized 1×1 channel projection on the unfiltered features of both streams.
- **P2 · Structural exchange** — multi-scale Gaussian structural exchange with bidirectional cross-attention on low-pass structural representations (σ = 1, 2, 4; kernels 7, 13, 25; scale weights shared by the two directions).
- **P3 · Detail selection** — same-position detail selection: with `use_dwt=True`, a Haar DWT splits each feature into `LL` (structure) and `LH/HL/HH` (gated detail); with `use_dwt=False`, the Gaussian low-pass residual is used, and the response with the larger absolute magnitude is selected and its sign kept. P3 has no trainable parameters.
- `Refine` — residual block `Conv3×3 → GELU → Conv3×3`.

V20p also includes an optional **QRG (Quality Routing Gate)** pre-filter before fusion: `q = sigmoid(MLP(GAP(F_rgb)))`, `F_rgb_eff = q·F_rgb + (1−q)·F_ir`.

## Release status and open-source commitment

| Item | Status |
|---|---|
| V20p intermediate fusion module (this repository) | Available |
| Complete Functional-Path Fusion (FPF) implementation of the manuscript | Upon acceptance; available to reviewers on request |
| Training configuration, training and evaluation code | Upon acceptance |
| Full-model checkpoints for the three datasets; base and replaced lightweight configurations | Upon acceptance |
| Six measured ONNX-exported models | Upon acceptance |

In line with the data availability statement of the manuscript, the complete implementation of the paper's method (Functional-Path Fusion, FPF), together with the training configuration, training and evaluation code, full-model checkpoints for the three datasets, the base and replaced configurations of the lightweight model, and the six measured ONNX-exported models, will be released publicly upon acceptance. Reviewers may request access to the full implementation and weights during review.

## Repository layout

```
v20p.py                  V20p fusion block (P123FusionLevelV20p), QRGate, SubbandGate, DWT helpers
demo.py                  Minimal runnable example
assets/
  v20p_overview.png      Pipeline overview
  v20p_block.png         Fusion-level block diagram
  make_figures.py        Script that regenerates the two figures
requirements.txt         Python dependencies
LICENSE                  MIT license
```

## Requirements and quick start

```bash
pip install -r requirements.txt
python demo.py
```

Basic usage:

```python
import torch
from v20p import P123FusionLevelV20p, QRGate

block = P123FusionLevelV20p(ch=64, use_dwt=True).eval()
ir = torch.randn(1, 64, 40, 40)
rgb = torch.randn(1, 64, 40, 40)
out = block(ir, rgb)                 # (1, 64, 40, 40)

# Optional scene-adaptive pre-filter
rgb_eff, q = QRGate(64)(rgb, ir)
fused = block(ir, rgb_eff)
```

The figures can be regenerated with `python assets/make_figures.py`.

## Datasets

The experiments use three public visible–thermal datasets. Please follow the terms and licenses of the original providers.

| Dataset | Link | Notes |
|---|---|---|
| **LLVIP** | https://github.com/bupt-ai-cz/LLVIP | Visible–infrared paired pedestrian dataset (low-light / nighttime). |
| **FLIR-Aligned** | https://drive.google.com/file/d/1xHDMGl6HJZwtarNWkEV3T4O9X4ZQYz2Y/view | Manually aligned version of Zhang et al. Mirror: https://huggingface.co/datasets/jsonhash/FLIR_aligned |
| **M3FD** | https://github.com/JinyuanLiu-CV/TarDAL | Multi-modal (visible–infrared) target detection dataset. |

The paper's preprocessing and evaluation use paired images with a 640-pixel input and the standard COCO-style average precision metric.

## License

MIT License. See [LICENSE](LICENSE).
