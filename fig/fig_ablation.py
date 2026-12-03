#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure B — ablation of the transition on a plane seam.

Same solver, same parameters, run twice: halo=True (transition on) and halo=False
(seam acts as a wall).  The transmitted pressure at the probe x = 0.15 m is exported
for both runs; nothing in the computation is changed.

Numbers printed must reproduce the paper: 1152.4 Pa (on) and 30.6 Pa (off) at
x = 0.15 m, within 1 %.

Run: ../../water2d/.venv/bin/python fig_ablation.py
"""
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)

import seam3d_side as M   # noqa: E402

PAPER_ON_PA = 1152.4
PAPER_OFF_PA = 30.6
PROBE_X = 0.15
SOURCE_X = 0.04
SEAM_X = 0.10
C0 = 30.0
NSTEP = 300

KW = dict(gravity=False, pulse=1.2e-3, sig=0.05, s=0.01, nx=20, ny=16, nz=20)


def run(halo):
    S = M.SeamSide(halo=halo, **KW)
    ts, ps = [], []
    for _ in range(NSTEP):
        S.step()
        ts.append(S.t)
        ps.append(float(S.probe_p(PROBE_X)))
    return np.array(ts), np.array(ps)


def main():
    csv = os.path.join(HERE, "fig-ablation-data.csv")
    if os.environ.get("PLOT_ONLY") and os.path.exists(csv):
        d = np.loadtxt(csv, delimiter=",", skiprows=1)
        t_on, p_on, p_off = d[:, 0], d[:, 1], d[:, 2]
        t_off = t_on
    else:
        t_on, p_on = run(True)
        print(f"ON : peak {p_on.max():.1f} Pa at t = {t_on[p_on.argmax()]*1e3:.2f} ms")
        t_off, p_off = run(False)
        print(f"OFF: peak {p_off.max():.1f} Pa at t = {t_off[p_off.argmax()]*1e3:.2f} ms")
        np.savetxt(csv, np.column_stack([t_on, p_on, p_off]), delimiter=",",
                   header="t_s,p_on_Pa,p_off_Pa", comments="")

    for label, got, want in (("ON", p_on.max(), PAPER_ON_PA), ("OFF", p_off.max(), PAPER_OFF_PA)):
        err = abs(got - want) / want * 100
        print(f"  {label}: {got:.1f} Pa vs paper {want} Pa -> {err:.2f}%")
        assert err < 1.0, f"{label} peak differs from the paper by {err:.2f}% > 1%"

    t_arr = (SEAM_X - SOURCE_X) / C0
    fig, axes = plt.subplots(2, 1, figsize=(8.5 / 2.54, 7.4 / 2.54), sharex=True)

    def panel(ax, t, p, name):
        ax.plot(t * 1e3, p, color="black", linewidth=1.0)
        ax.axvline(t_arr * 1e3, color="black", linestyle=(0, (3, 2)), linewidth=0.8)
        ip = p.argmax()
        ax.plot([t[ip] * 1e3], [p[ip]], marker="o", color="black", markersize=3)
        ax.annotate(f"peak {p[ip]:.1f} Pa", xy=(t[ip] * 1e3, p[ip]),
                    xytext=(t[ip] * 1e3 + 1.2, p[ip]),
                    fontsize=8.0, va="center", ha="left")
        ax.set_ylabel("p (Pa)", fontsize=8.0)
        ax.tick_params(labelsize=8.0)
        ax.text(0.985, 0.92, name, transform=ax.transAxes, fontsize=8.0,
                fontweight="bold", va="top", ha="right")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    panel(axes[0], t_on, p_on, "transition ON")
    panel(axes[1], t_off, p_off, "transition OFF (wall)")
    axes[1].set_xlabel("t (ms)", fontsize=8.0)
    axes[0].annotate("pulse reaches\nthe seam (2.0 ms)",
                     xy=(t_arr * 1e3, axes[0].get_ylim()[1] * 0.55),
                     xytext=(t_arr * 1e3 + 0.8, axes[0].get_ylim()[1] * 0.55),
                     fontsize=8.0, va="center", ha="left")
    fig.tight_layout(pad=0.3)
    for ext, dpi in (("pdf", None), ("png", 300)):
        path = os.path.join(HERE, f"fig-ablation.{ext}")
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
        print("wrote", path)


if __name__ == "__main__":
    main()
