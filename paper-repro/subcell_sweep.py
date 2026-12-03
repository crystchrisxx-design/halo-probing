#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""子格采样为什么修好 5 mm、却伤 10/20 mm？

子格版（`seam3d_side_subcell_experiment.py`）把样本质量按**样本自身位置**相对真实缝面
算湿分数，而不是按格心 in/out 一刀切：

    wet = clip((x − xs(y)) / (0.5·Δ), 0, 1)

注意它用的是 **x 方向距离**，而缝是斜的：真实法向距离是 φ/|n|，|n| = sqrt(1+slope²)。
振幅越大 slope 越大，x 距离与法向距离差得越多——这是本脚本要检验的假设。

输出：三种振幅 × 子格开关的首达 L2，外加每档的斜率诊断。

运行：cd Exp0.0.1 && ../water2d/.venv/bin/python paper-repro/subcell_sweep.py
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

spec = importlib.util.spec_from_file_location(
    "M", os.path.join(os.path.dirname(HERE), "seam3d_side_subcell_experiment.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

from metrics import l2_windows   # noqa: E402

A = float(M.p_of(M.RHO0 * 1.0012))


def wave(**kw):
    S = M.SeamSide(gravity=False, pulse=1.2e-3, sig=0.05,
                   s=0.01, nx=20, ny=16, nz=20, **kw)
    ts, tt = [], []
    for _ in range(300):
        S.step()
        ts.append(S.probe_p(0.15))
        tt.append(S.t)
    ts, tt = np.array(ts), np.array(tt)
    ref = M.acoustic_ref(0.15, tt, 0.04, A, 0.05, 0.2, 30.0)
    e, l2 = l2_windows(ts, tt, ref, A)
    # 斜率诊断：缝面最大斜率
    yb = np.linspace(0, S.Ly, 64)
    smax = float(np.max(np.abs(S.xs_slope(yb))))
    return e, l2, float(ts.max()), smax, len(S.x)


def main():
    print("=" * 90)
    print("子格采样：三种曲面振幅 × 开/关（首达 L2，s = 10 mm）")
    print("=" * 90)
    print(f"{'振幅':>8}{'子格':>6}{'首达 L2':>9}{'全窗':>8}{'峰值':>9}{'max slope':>11}{'|n|=√(1+s²)':>13}")
    for amp in (0.005, 0.01, 0.02):
        kw = dict(seam_mode="curve", amp=amp, waves=1.0)
        for sc in (False, True):
            e, l2, pk, smax, n = wave(subcell=sc, **kw)
            nrm = float(np.sqrt(1.0 + smax ** 2))
            print(f"{amp*1000:7.0f}mm{'on' if sc else 'off':>6}{e:8.2f}%{l2:7.2f}%"
                  f"{pk:9.1f}{smax:11.3f}{nrm:13.3f}")
        print("-" * 90)
    print("=" * 90)


if __name__ == "__main__":
    main()
    sys.exit(0)
