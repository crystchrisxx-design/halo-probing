#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""门控（gate）：手调的 h 比值 vs 实测的远侧间距。

旧判据是 "h 比值 > 1.3 才补"——一个说不清出处的常数。这一轮把它换成**实测量**：
远侧粒子在 x_i 附近 4h 窗口里的相邻间距中位数 g；判据 g > h_i，即
"一个核宽里连一颗远侧粒子都装不满"。阈值来自 h/s=1.2 的定义，不是调出来的。

本脚本回答两个问题：
  ① 门控到底该在哪开？——扫 κ，比较"不补"与"全补（资格线：远侧确实更粗）"，
     找到经验分界；
  ② 实测判据落在哪？——看它触发的位置和经验分界对不对得上。

运行：python3 pp_gate_test.py
"""
import sys

import numpy as np

import pp_transition_test as P


def band_stats(kappa, gate):
    x, m, h, src, n_real = P.build(kappa)
    n = len(x)
    real = src < 0
    sig = np.zeros(n)
    sig[real] = P.sig_of(P.P_exact(x[real]))
    sig[~real] = sig[src[~real]]
    rho_sum, a, uf = P.evaluate(x, m, h, sig, True, body=True,
                                scheme="one", gate=gate)
    side, _, gap = P.field_switch(x, m, h, sig, "one", gate)
    band = (np.abs(x - P.XS) < 2 * h) & real & (side > 0)
    rel = float(np.mean(rho_sum[band] / sig[band] - 1.0) * 100) if band.any() else np.nan
    acc = float(np.max(np.abs(a[band]))) if band.any() else np.nan
    mom = float((m * a).sum())
    g = float(np.nanmedian(gap[band])) if np.isfinite(gap[band]).any() else np.nan
    return dict(rho=rel, a=acc, mom=mom, gap=g, nfield=int(uf.sum()))


def main():
    print("=" * 100)
    print("门控：旧判据 h 比值 > 1.3  vs  实测远侧间距 g > h_i")
    print("=" * 100)
    print(f"{'κ':>5} | {'off |a|':>9} | {'fixed 1.3':>10} {'nF':>3} | "
          f"{'spacing':>9} {'nF':>3} | {'g/h(带内)':>9} | {'补 vs 不补':>9}")
    rows = []
    for kappa in (1.0, 1.1, 1.2, 1.25, 1.3, 1.35, 1.5, 1.75, 2.0, 3.0, 4.0):
        r_off = band_stats(kappa, "off")
        r_fix = band_stats(kappa, "fixed")
        r_sp = band_stats(kappa, "spacing")
        r_all = band_stats(kappa, "always")
        better = "补更好" if r_all["a"] < r_off["a"] else "不补更好"
        rows.append(dict(k=kappa, off=r_off, fix=r_fix, sp=r_sp, all=r_all))
        print(f"{kappa:5.2f} | {r_off['a']:9.3f} | {r_fix['a']:10.3f} {r_fix['nfield']:3d} | "
              f"{r_sp['a']:9.3f} {r_sp['nfield']:3d} | {r_sp['gap']:9.3f} | {better:>9}")
    print("-" * 100)

    # 经验分界：最后一个"补更好"的 κ 与前一个"不补更好"的 κ
    k_off = [r["k"] for r in rows if r["all"]["a"] >= r["off"]["a"]]
    k_on = [r["k"] for r in rows if r["all"]["a"] < r["off"]["a"]]
    print(f"经验分界：κ ≤ {max(k_off):.2f} 不补更好；κ ≥ {min(k_on):.2f} 补更好"
          f"（对应 g/h ≈ {band_stats(min(k_on), 'spacing')['gap']:.2f}）")
    first = next((r for r in rows if r["sp"]["nfield"] > 0), None)
    print(f"实测判据第一次触发：κ = {first['k']:.2f}（g/h = {first['sp']['gap']:.2f}）")
    worst_fix = max(rows, key=lambda r: r["sp"]["a"] - r["fix"]["a"])
    print(f"spacing 与 fixed 的最大分歧：κ={worst_fix['k']:.2f}，"
          f"{worst_fix['fix']['a']:.2f} vs {worst_fix['sp']['a']:.2f}")
    print("=" * 100)
    return rows


if __name__ == "__main__":
    main()
    sys.exit(0)
