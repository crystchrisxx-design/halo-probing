#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""重跑 §6.11.1 的三条杠杆，用首达窗 L2。

补偿（mls full / mls samp）· 层级分辨率（slf 1.5 / 3）· 缝面通量（hllc / upwind）
跑法：cd Exp0.0.1 && ../water2d/.venv/bin/python paper-repro/levers.py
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
    print(f"{tag:26s} 首达 L2 {e:5.2f}%  全窗 L2 {f:5.2f}%  峰 {ts.max():7.1f}")


if __name__ == "__main__":
    print("=" * 80)
    print("参照：当前配置 首达 9.59% / 全窗 46.70%")
    print("-" * 80)
    print("[补偿]")
    run("MLS 全校正", mls_mode="full")
    run("MLS 只校正样本", mls_mode="samp")
    print("[层级分辨率]")
    run("slf = 1.5", slf=1.5)
    run("slf = 3.0", slf=3.0)
    print("[缝面质量通量]")
    run("HLLC", seam_flux="hllc")
    run("迎风（无耗散）", seam_flux="upwind")
    print("=" * 80)
