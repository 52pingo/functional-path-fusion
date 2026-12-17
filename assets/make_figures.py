"""Generate the V20p README figures (matplotlib, no external data required)."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

C_IR = "#dc5e31"
C_RGB = "#1f4e9f"
C_FUSE_D = "#474a9d"
C_SHAPE = "#c69d3c"
C_EDGE = "#79bb56"
C_OURS = "#ec347c"
C_INK = "#202631"
C_AXIS = "#555d68"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "text.color": C_INK,
})


def box(ax, x, y, w, h, text, ec, fc="#ffffff", fs=10, lw=1.6, bold=False, rounding=0.8):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad=0.02,rounding_size={rounding}",
                       linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=C_INK, zorder=3,
            fontweight=("bold" if bold else "normal"), linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, color=C_AXIS, lw=1.5, rad=0.0, ms=11):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle="-|>", mutation_scale=ms,
                                 linewidth=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1,
                                 shrinkA=0, shrinkB=0))


def make_block(out_png: Path):
    fig, ax = plt.subplots(figsize=(12.6, 6.4))
    ax.set_xlim(0, 122)
    ax.set_ylim(0, 62)
    ax.axis("off")

    # title
    ax.text(61, 59.5, "V20p fusion level  (one pyramid level)",
            ha="center", va="center", fontsize=15, fontweight="bold", color=C_INK)

    # inputs
    box(ax, 1.5, 42, 13, 9, "IR features\n$F_{ir}$  $C\\times H\\times W$", C_IR, "#fdf1ea", fs=10, bold=True)
    box(ax, 1.5, 8, 13, 9, "RGB features\n$F_{rgb}$  $C\\times H\\times W$", C_RGB, "#eaf0f8", fs=10, bold=True)

    # paths
    box(ax, 24, 45, 37, 12,
        "P1 · Channel interaction\n"
        "$\\mathrm{Conv}_{1\\times1}^{ir}(F_{ir}) + \\mathrm{Conv}_{1\\times1}^{rgb}(F_{rgb})$, zero-initialized",
        C_SHAPE, "#fbf4e3", fs=9.5)
    box(ax, 24, 26, 37, 15,
        "P2 · Structural exchange\n"
        "$G_3 \\rightarrow \\mathrm{AvgPool}_2$ → $\\{G_1, G_2, G_4\\}$ (kernels 7 / 13 / 25)\n"
        "bidirectional cross-attention (4 heads) at 3 scales\n"
        "softmax scale weights → concat → $1\\times1$ conv → upsample",
        C_FUSE_D, "#efedf8", fs=9.2)
    box(ax, 24, 4, 37, 17,
        "P3 · Detail selection\n"
        "DWT: $LL$ | $LH, HL, HH$ → SubbandGate\n"
        "or Gaussian residual $F - \\mathrm{Up}(\\mathrm{AvgPool}_2(G_3 F))$\n"
        "→ absolute-magnitude selection, sign kept\n"
        "(no trainable parameters)",
        C_EDGE, "#eef7e9", fs=9.2)

    # input -> path arrows (shared bus to avoid crossings)
    ax.plot([18, 18], [12.5, 51], color=C_AXIS, lw=1.3, zorder=1)
    arrow(ax, 14.5, 46.5, 18, 46.5, C_AXIS)
    arrow(ax, 14.5, 12.5, 18, 12.5, C_AXIS)
    for y in (51, 33.5, 12.5):
        arrow(ax, 18, y, 24, y, C_AXIS)

    # path weights
    for y, wl, path in [(48.5, r"$w_1=\sigma(\phi_1)$", "P1"),
                        (30.0, r"$w_2=\sigma(\phi_2)$", "P2"),
                        (9.5, r"$w_3=\sigma(\phi_3)$", "P3")]:
        box(ax, 64.5, y, 12, 6, wl, C_OURS, "#fdeef4", fs=9.5, lw=1.4)
        arrow(ax, 61, y + 3, 64.5, y + 3, C_AXIS)

    # anchor (mean of the two input features)
    box(ax, 63.5, 39.0, 14.5, 6.5,
        "anchor $A = \\frac{F_{ir}+F_{rgb}}{2}$", C_FUSE_D, "#ffffff", fs=9.2, lw=1.4)

    # sum
    cx, cy, r = 87.0, 31.5, 3.4
    ax.add_patch(Circle((cx, cy), r, facecolor="#ffffff", edgecolor=C_INK, lw=1.8, zorder=2))
    ax.text(cx, cy, "+", ha="center", va="center", fontsize=18, fontweight="bold", zorder=3)
    arrow(ax, 76.5, 51.5, cx - 2.0, cy + 2.8, C_OURS)
    arrow(ax, 76.5, 33.0, cx - r, cy, C_OURS)
    arrow(ax, 76.5, 12.5, cx - 2.0, cy - 2.8, C_OURS)
    arrow(ax, 78.0, 42.2, cx - 2.6, cy + 1.2, C_FUSE_D)

    # refine and output
    box(ax, 94.0, 26.0, 17.5, 11,
        "Refine\nConv3×3 → GELU → Conv3×3\n(residual)", C_INK, "#f4f5f7", fs=9.0)
    arrow(ax, cx + r, cy, 94.0, cy, C_AXIS)
    box(ax, 112.5, 28.0, 8.8, 7, "fused\nfeatures", C_IR, "#fdf1ea", fs=9.0, bold=True)
    arrow(ax, 111.5, cy, 112.5, cy, C_AXIS)

    # note
    ax.text(1.5, 0.7,
            "Fused output = $A + w_1 P_1 + w_2 P_2 + w_3 P_3 + \\mathrm{Refine}(\\cdot)$.  "
            "All path weights start at 0.5 ($\\phi=0$).",
            ha="left", va="center", fontsize=9.2, color=C_AXIS)

    fig.tight_layout(pad=0.2)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)


def make_overview(out_png: Path):
    fig, ax = plt.subplots(figsize=(13.2, 4.4))
    ax.set_xlim(0, 132)
    ax.set_ylim(0, 44)
    ax.axis("off")

    ax.text(66, 41.5, "V20p visible–thermal detection pipeline",
            ha="center", va="center", fontsize=15, fontweight="bold", color=C_INK)

    box(ax, 1.5, 22, 12, 8.5, "IR image\n(thermal)", C_IR, "#fdf1ea", fs=9.6, bold=True)
    box(ax, 1.5, 6, 12, 8.5, "RGB image\n(visible)", C_RGB, "#eaf0f8", fs=9.6, bold=True)

    box(ax, 20, 22, 17, 8.5, "IR backbone\n(YOLOv8)", C_IR, "#ffffff", fs=9.6)
    box(ax, 20, 6, 17, 8.5, "RGB backbone\n(YOLOv8)", C_RGB, "#ffffff", fs=9.6)
    arrow(ax, 13.5, 26.2, 20, 26.2, C_IR)
    arrow(ax, 13.5, 10.2, 20, 10.2, C_RGB)

    box(ax, 43, 14, 17, 12,
        "Multi-level features\n$P_3$, $P_4$, $P_5$\n(stride 8 / 16 / 32)",
        C_FUSE_D, "#efedf8", fs=9.6)
    arrow(ax, 37, 26.2, 43, 23.5, C_IR)
    arrow(ax, 37, 10.2, 43, 16.5, C_RGB)

    box(ax, 63.5, 30, 18, 6.5, "QRG pre-filter (optional)", C_SHAPE, "#fbf4e3", fs=9.0, lw=1.4)
    arrow(ax, 60, 22, 63.5, 32.5, C_AXIS)

    box(ax, 63.5, 7, 32, 19,
        "V20p fusion level at $P_3$, $P_4$, $P_5$\n"
        "$A + \\sigma(\\phi_1)P_1 + \\sigma(\\phi_2)P_2 + \\sigma(\\phi_3)P_3$\n"
        "$\\rightarrow$ Refine\n"
        "(P1 channel · P2 structure · P3 detail)",
        C_OURS, "#fdeef4", fs=9.4, lw=1.8)
    arrow(ax, 60, 19, 63.5, 17, C_AXIS)
    arrow(ax, 81.5, 33.2, 79.5, 26.0, C_AXIS, rad=-0.1)

    box(ax, 102, 11, 15, 11, "Shared\nPANet +\ndetection head", C_FUSE_D, "#efedf8", fs=9.6)
    arrow(ax, 95.5, 16.5, 102, 16.5, C_AXIS)

    box(ax, 120.5, 13.5, 10, 6, "Detections", C_IR, "#fdf1ea", fs=9.4, bold=True)
    arrow(ax, 117, 16.5, 120.5, 16.5, C_AXIS)

    ax.text(1.5, 1.2,
            "P1: same-position channel interaction · P2: cross-position structural exchange · "
            "P3: same-position detail selection",
            ha="left", va="center", fontsize=9.5, color=C_AXIS)

    fig.tight_layout(pad=0.2)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    make_block(here / "v20p_block.png")
    make_overview(here / "v20p_overview.png")
    print("saved figures to", here)
