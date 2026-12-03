#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ghost-fluid 式基线的参数扫描：9.9% 是不是它调参后的底线？

问题：论文表 14 里，光晕在平面缝 9.4% vs ghost 9.9%（赢 0.5 分），
但阶梯/曲面缝输 0.4–4.6 分。要判断这次的 0.5 分是不是"调参产物"，
得看 ghost 基线换几种参数后能不能到 9.4% 以下。

扫描两个旋钮（都在 seam3d_side_gfsweep.py 的副本里，不动投稿版）：
  GF_MODE   : const（缝面取第一格常值）| lin（第一格之外线性，投稿默认）| full（向第一格内外推）
  GF_MASS_K : ghost 体积倍数（1.0 = 一个粒子体积）

运行：../water2d/.venv/bin/python gf_sweep.py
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


def run(**kw):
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
    return e, l2, float(ts.max())


def main():
    print("=" * 76)
    print("ghost-fluid 式基线参数扫描（平面缝，s = 10 mm，首达 L2）")
    print("=" * 76)
    print(f"{'配置':<28}{'首达 L2':>9}{'全窗 L2':>9}{'峰值 Pa':>10}")

    e, l2, pk = run()                      # 光晕（本文）
    print(f"{'halo（本文）':<28}{e:8.2f}%{l2:8.2f}%{pk:10.1f}")

    rows = []
    for mode, k in (("lin", 1.0), ("const", 1.0), ("full", 1.0),
                    ("lin", 0.5), ("lin", 2.0)):
        M.GF_MODE = mode
        M.GF_MASS_K = k
        e, l2, pk = run(coupling="gf")
        rows.append((mode, k, e, l2, pk))
        print(f"{'gf  ' + mode + f' ×{k:g}':<28}{e:8.2f}%{l2:8.2f}%{pk:10.1f}")

    print("-" * 76)
    best = min(rows, key=lambda r: r[2])
    print(f"gf 最好的一档：{best[0]} ×{best[1]:g} → 首达 {best[2]:.2f}%")
    print(f"halo：{9.43:.2f}%   →  差 {best[2] - 9.43:+.2f} 分")
    print("=" * 76)


if __name__ == "__main__":
    main()
    sys.exit(0)
