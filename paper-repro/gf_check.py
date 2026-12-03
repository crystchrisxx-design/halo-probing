#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对照用的 ghost-fluid 边界（coupling='gf'）的完整验收。

跑：A1 均匀态 / A3 静水 / A2 压力波 / 解析对比 / 阶梯缝，
与光晕点同一套算例、同一套指标，好直接进论文表 8/9。

运行：
    cd code && python3 paper-repro/gf_check.py
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))    # code/ : seam3d_side.py

import seam3d_side as M


def metrics(S, m0, steps, tag):
    met = []
    for _ in range(steps):
        S.step()
        met.append(S.seam_metrics())
    tail = met[-max(1, len(met) // 5):]
    win = [m for m in tail if not np.isnan(m.get("r_L1", np.nan))]
    r = np.mean([m["r_L1"] for m in win]) * 100 if win else float("nan")
    ph = np.mean([m["p_H"] for m in win]) * 100 if win else float("nan")
    print(f"  {tag}: 粒子 {len(S.x)}  质量漂移 {abs(S.mass()-m0):.1e}  "
          f"|u|max {np.abs(S.u).max():.3f}  ρ_L1 {r:.4f}%  "
          f"|Δp|/(ρ0gH) {ph:.2f}%  湿面 {win[-1]['n_wet']}/{win[-1]['n_tot']}" if win
          else f"  {tag}: 粒子 {len(S.x)}  质量漂移 {abs(S.mass()-m0):.1e}")


def analytic(kw, tag):
    A = float(M.p_of(M.RHO0 * 1.0012))
    S = M.SeamSide(gravity=False, pulse=1.2e-3, sig=0.05, coupling="gf", **kw)
    ts, tt = [], []
    for _ in range(300):
        S.step()
        ts.append(S.probe_p(0.15))
        tt.append(S.t)
    ts, tt = np.array(ts), np.array(tt)
    ref = M.acoustic_ref(0.15, tt, 0.04, A, 0.05, 0.2, 30.0)
    l2 = float(np.sqrt(np.mean((ts - ref) ** 2)) / A * 100)
    print(f"  {tag}: 粒子 {len(S.x)}  峰 {ts.max():.1f} Pa  解析 {ref.max():.1f}  L2 {l2:.1f}%")
    return l2


if __name__ == "__main__":
    print("=" * 78)
    S = M.SeamSide(gravity=False, coupling="gf")
    m0 = S.mass()
    metrics(S, m0, 100, "A1 均匀态（无重力）")
    S = M.SeamSide(gravity=True, coupling="gf")
    m0 = S.mass()
    metrics(S, m0, 300, "A3 静水")
    S = M.SeamSide(gravity=False, pulse=1.2e-3, sig=0.05, coupling="gf")
    m0 = S.mass()
    metrics(S, m0, 300, "A2 压力波 1.2 kPa")
    analytic(dict(s=0.01, nx=20, ny=16, nz=20), "解析对比（平面 s=10 mm）")
    analytic(dict(s=0.01, nx=20, ny=16, nz=20, seam_mode="step", step=0.04), "阶梯缝 s=10 mm")
    print("=" * 78)
