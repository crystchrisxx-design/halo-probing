#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""曲面缝：光晕点 vs ghost-fluid 的曲率扫描。

缝面 x_s(y) = xs0 + amp·sin(2π y / Ly)，其余设置与平面缝一致（s=10 mm）。
指标：一维声学解析解的 L2（同一缝面下两种方法互比）+ 静水缝上的 ρ/Δp。

运行：
    cd code && python3 paper-repro/cv_check.py
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))    # code/ : seam3d_side.py
sys.path.insert(0, _HERE)                     # paper-repro/ : metrics.py

import seam3d_side as M
from metrics import l2_windows

A_REF = float(M.p_of(M.RHO0 * 1.0012))


def wave(tag, **kw):
    S = M.SeamSide(gravity=False, pulse=1.2e-3, sig=0.05, s=0.01, nx=20, ny=16, nz=20, **kw)
    ts, tt = [], []
    for _ in range(300):
        S.step()
        ts.append(S.probe_p(0.15))
        tt.append(S.t)
    ts, tt = np.array(ts), np.array(tt)
    ref = M.acoustic_ref(0.15, tt, 0.04, A_REF, 0.05, 0.2, 30.0)
    e, l2 = l2_windows(ts, tt, ref, A_REF)
    print(f"  {tag:26s} 粒子 {len(S.x):5d}  峰 {ts.max():7.1f} Pa  首达 {e:5.2f}%  全窗 {l2:5.2f}%")
    return e


def static(tag, **kw):
    S = M.SeamSide(gravity=True, **kw)
    met = []
    for _ in range(300):
        S.step()
        met.append(S.seam_metrics())
    tail = [m for m in met[-60:] if not np.isnan(m.get("r_L1", np.nan))]
    if not tail:
        print(f"  {tag:26s} 无湿面")
        return
    print(f"  {tag:26s} 粒子 {len(S.x):5d}  ρ_L1 {np.mean([m['r_L1'] for m in tail])*100:6.4f}%  "
          f"|Δp|/(ρ0gH) {np.mean([m['p_H'] for m in tail])*100:5.2f}%  "
          f"湿面 {tail[-1]['n_wet']}/{tail[-1]['n_tot']}")


if __name__ == "__main__":
    print("=" * 78)
    print("平面 / 阶梯 / 曲面 · 波透射（一维声学解析解，s=10 mm）")
    wave("平面            halo")
    wave("平面            ghost", coupling="gf")
    wave("阶梯 ±20mm      halo", seam_mode="step", step=0.04)
    wave("阶梯 ±20mm      ghost", seam_mode="step", step=0.04, coupling="gf")
    for amp in (0.005, 0.01, 0.02):
        kw = dict(seam_mode="curve", amp=amp, waves=1.0)
        wave(f"曲面 amp={amp*1000:3.0f}mm  halo", **kw)
        wave(f"曲面 amp={amp*1000:3.0f}mm  ghost", coupling="gf", **kw)
    print("-" * 78)
    print("曲面缝 · 静水（KPI）")
    static("平面            halo")
    for amp in (0.01, 0.02):
        static(f"曲面 amp={amp*1000:3.0f}mm  halo", seam_mode="curve", amp=amp, waves=1.0)
    print("=" * 78)
