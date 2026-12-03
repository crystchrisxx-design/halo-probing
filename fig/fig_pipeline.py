#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure A — system diagram of the transition operator.

Five operators in a horizontal chain, host interface above, OFF switch below.
Single-column width (8.5 cm), every label at least 8 pt, safe in black and white.
Box widths are measured from the rendered text so that nothing overflows.
Run: ../../water2d/.venv/bin/python fig_pipeline.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_W_CM = 8.5
FS = 8.0
PT_PER_UNIT = 8.5 * 28.3465 / 100.0     # 1 data unit in points (axes span 0..100 over 8.5 cm)

fig = plt.figure(figsize=(FIG_W_CM / 2.54, 7.8 / 2.54))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")
renderer = fig.canvas.get_renderer()


def text_width_units(s, weight="normal", fs=FS):
    w = 0.0
    for part in s.split("\n"):
        t = ax.text(0, 0, part, fontsize=fs, fontweight=weight)
        w = max(w, t.get_window_extent(renderer=renderer).width * 72.0 / fig.dpi)
        t.remove()
    return w / PT_PER_UNIT


# ---- chain of five operators -------------------------------------------------
names = ["Probe", "Legality\ngate", "Compensate", "Spawning", "Transfer"]
pad = 1.0
widths = [text_width_units(n) + 2 * pad for n in names]
gaps = [0.9] * (len(names) - 1)
total = sum(widths) + sum(gaps)
scale = min(1.0, 99.0 / total)
widths = [w * scale for w in widths]
gaps = [g * scale for g in gaps]

Y, H = 72.0, 12.0
x = 0.5
centres = []
for nm, w in zip(names, widths):
    ax.add_patch(FancyBboxPatch((x, Y), w, H,
                                boxstyle="round,pad=0.25,rounding_size=0.9",
                                linewidth=1.0, edgecolor="black", facecolor="white"))
    ax.text(x + w / 2, Y + H / 2, nm, ha="center", va="center",
            fontsize=FS, fontweight="normal")
    centres.append(x + w / 2)
    x += w + (gaps[0] if len(gaps) else 0)

for i in range(len(centres) - 1):
    x0 = centres[i] + widths[i] / 2 + 0.1
    x1 = centres[i + 1] - widths[i + 1] / 2 - 0.1
    ax.add_patch(FancyArrowPatch((x0, Y + H / 2), (x1, Y + H / 2),
                                 arrowstyle="-|>", mutation_scale=5.5,
                                 linewidth=0.8, color="black"))

# ---- host interface ----------------------------------------------------------
ax.add_patch(Rectangle((0.5, 87.0), 99.0, 11.5, linewidth=1.0, edgecolor="black",
                       facecolor="white", linestyle=(0, (4, 2))))
ax.text(50, 95.6, "Host solver", ha="center", va="center", fontsize=FS,
        fontweight="bold")
ax.text(50, 90.4, "particles + level field in  →  mass / momentum fluxes out",
        ha="center", va="center", fontsize=FS)
ax.annotate("", xy=(50, Y + H + 0.6), xytext=(50, 86.4),
            arrowprops=dict(arrowstyle="<|-|>", linewidth=0.8, color="black",
                            mutation_scale=5.5))

# ---- stage detail ------------------------------------------------------------
detail = [
    ("1  Probe", "6-direction count + directional spacing"),
    ("2  Gate", "band 2h, curvature ≥ 5h, level cell ≤ 2h"),
    ("3  Compensate", "planar: analytic; curved: dense stencil"),
    ("4  Spawn", "density-driven child particles"),
    ("5  Transfer", "mass + momentum conserved to 1e-17"),
]
label_w = max(text_width_units(k, weight="bold") for k, _ in detail) + 2.0
y = 61.0
for k, v in detail:
    ax.text(6.0, y, k, fontsize=FS, fontweight="bold", va="center", ha="left")
    ax.text(6.0 + label_w, y, v, fontsize=FS, va="center", ha="left")
    y -= 6.5

# ---- OFF switch --------------------------------------------------------------
ax.add_patch(FancyBboxPatch((0.5, 4.0), 99.0, 15.0,
                            boxstyle="round,pad=0.25,rounding_size=0.9",
                            linewidth=1.0, edgecolor="black", facecolor="white"))
ax.text(3.0, 15.0, "OFF", fontsize=FS, fontweight="bold", va="center", ha="left")
ax.text(3.0, 9.6, "switched off: the seam acts as a wall", fontsize=FS,
        va="center", ha="left")
ax.text(3.0, 6.4, "(ablation, §4.3: 1152 Pa → 31 Pa)", fontsize=FS,
        va="center", ha="left")
ax.annotate("", xy=(2.5, Y - 0.4), xytext=(2.5, 19.4),
            arrowprops=dict(arrowstyle="-|>", linewidth=0.8, color="black",
                            linestyle=(0, (3, 2)), mutation_scale=5.5))

for ext, dpi in (("pdf", None), ("png", 300)):
    path = os.path.join(HERE, f"fig-pipeline.{ext}")
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.03)
    print("wrote", path)
print("font sizes:", sorted({t.get_fontsize() for t in ax.texts}))
print("chain width (units):", total * scale)
