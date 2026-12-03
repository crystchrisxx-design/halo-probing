#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""曲面/阶梯缝上，ghost-fluid 式基线的参数扫描。

平面缝已经扫过（gf_sweep.py）：最优仍是 9.90%，所以 0.47 分不是调参产物。
本脚本回答另一半问题：**曲面缝上光晕输掉的 4.6 个点，是不是基线没调好**。

旋钮（在 seam3d_side_gfsweep.py 副本里）：
  GF_MODE   : const | lin（投稿默认）| full
  GF_MASS_K : ghost 体积倍数

运行：cd Exp0.0.1 && ../water2d/.venv/bin/python paper-repro/gf_sweep_curved.py
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

spec = importlib.util.spec_from_file_location(
    "M", os.path.join(os.path.dirname(HERE), "seam3d_side_gfsweep.py"))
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
    return e, l2, float(ts.max()), len(S.x)


def main():
    print("=" * 84)
    print("曲面缝 · ghost 基线参数扫描（首达 L2，s = 10 mm）")
    print("=" * 84)
    print(f"{'缝型':<16}{'配置':<22}{'首达 L2':>9}{'全窗':>8}{'峰值':>9}{'粒子':>7}")

    combos = [("lin", 1.0), ("const", 1.0), ("full", 1.0), ("lin", 0.5), ("lin", 2.0)]

    for amp, tag in ((0.005, "曲面 5 mm"), (0.010, "曲面 10 mm"), (0.020, "曲面 20 mm")):
        kw = dict(seam_mode="curve", amp=amp, waves=1.0)
        M.GF_MODE, M.GF_MASS_K = "lin", 1.0
        e, l2, pk, n = wave(**kw)                      # halo
        print(f"{tag:<16}{'halo':<22}{e:8.2f}%{l2:7.2f}%{pk:9.1f}{n:7d}")
        best = (e, "halo")
        for mode, k in combos:
            M.GF_MODE = mode
            M.GF_MASS_K = k
            e, l2, pk, n = wave(coupling="gf", **kw)
            print(f"{tag:<16}{'gf ' + mode + f' ×{k:g}':<22}{e:8.2f}%{l2:7.2f}%{pk:9.1f}{n:7d}")
            if e < best[0]:
                best = (e, mode + f" ×{k:g}")
        print(f"{'':<16}{'→ 基线最优':<22}{best[0]:8.2f}%   ({best[1]})")
        print("-" * 84)

    print("=" * 84)


if __name__ == "__main__":
    main()
    sys.exit(0)
