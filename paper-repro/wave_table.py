#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""重跑：表 16/17 的全部波算例，同时给首达窗与全窗 L2。

跑法：cd Exp0.0.1 && ../water2d/.venv/bin/python paper-repro/wave_table.py
输出存 paper-repro/out/wave_table.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import seam3d_side as M            # noqa: E402
from metrics import l2_windows     # noqa: E402

A = float(M.p_of(M.RHO0 * 1.0012))


def run(tag, **kw):
    S = M.SeamSide(gravity=False, pulse=1.2e-3, sig=0.05, s=0.01, nx=20, ny=16, nz=20, **kw)
    ts, tt = [], []
    for _ in range(300):
        S.step()
        ts.append(float(S.probe_p(0.15)))
        tt.append(S.t)
    ts, tt = np.array(ts), np.array(tt)
    ref = M.acoustic_ref(0.15, tt, 0.04, A, 0.05, 0.2, 30.0)
    e, f = l2_windows(ts, tt, ref, A)
    print(f"{tag:24s} 粒子 {len(S.x):5d}  峰 {ts.max():7.1f}  首达 L2 {e:5.2f}%  全窗 L2 {f:5.2f}%")
    return e, f


if __name__ == "__main__":
    print("=" * 86)
    print(f"首达窗 t<=6.3 ms（第一次壁面反射之前）；解析峰 {M.acoustic_ref(0.15, np.array([6.3e-3]), 0.04, A, 0.05, 0.2, 30.0)[0]:.1f} Pa")
    print("-" * 86)
    run("基线（全粒子）", all_particle=True)
    run("平面 halo")
    run("平面 ghost", coupling="gf")
    run("阶梯 halo", seam_mode="step", step=0.04)
    run("阶梯 ghost", seam_mode="step", step=0.04, coupling="gf")
    for amp in (0.005, 0.01, 0.02):
        run(f"曲面 amp={amp*1000:3.0f}mm halo", seam_mode="curve", amp=amp, waves=1.0)
        run(f"曲面 amp={amp*1000:3.0f}mm ghost", seam_mode="curve", amp=amp, waves=1.0, coupling="gf")
    print("=" * 86)
