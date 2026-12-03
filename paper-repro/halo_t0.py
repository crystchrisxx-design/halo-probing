#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T0：光晕补偿在缝带补了多少。

均匀微压缩态（ρ=1001、无重力）→ 精确解是**处处合力为 0**。
缝带粒子因为邻域被切断，只有粒子时会有一个指向缝面的伪力；光晕补偿应当把它抵消掉。
残余 / 伪力 = 补偿缺额。

三种模式：
  off  —— 只用粒子（不补偿）
  halo —— 现在的做法：对面一侧的稠密样本直接求和
  full —— MLS 一阶矩校正（对"自己的邻域 + 样本"一起校正）
  samp —— 只对样本部分做一阶矩校正（新增的折中，保留粒子侧的局部平衡）

运行：
    cd code && python3 paper-repro/halo_t0.py
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))    # code/ : seam3d_side.py

import seam3d_side as M


def make(rho=1001.0, **kw):
    S = M.SeamSide(gravity=False, **kw)
    S.rho = np.full_like(S.rho, rho)
    S.rho_c = np.full_like(S.rho_c, rho)
    return S


def measure(tag, mls_mode, **kw):
    S = make(**kw)
    I, J, d, r = S.pair_lists(with_walls=True)
    a_pp = S.accel(I, J, d, r)          # 只有粒子（+墙镜像）
    if mls_mode == "off":
        a_h = np.zeros_like(a_pp)
    elif mls_mode == "halo":
        a_h = S.halo_force()
    elif mls_mode == "full":
        a_h = S.halo_force(a_pp)
    elif mls_mode == "samp":
        a_h = S.halo_force(a_pp, mode="samp")
    tot = a_pp + a_h
    band = S.phi(S.x) > -2.0 * S.h
    interior = band & (S.x[:, 1] > 0.03) & (S.x[:, 1] < S.Ly - 0.03) \
        & (S.x[:, 2] > 0.03) & (S.x[:, 2] < S.Lz - 0.03)
    ref = float(np.abs(a_pp[interior]).max())
    res = float(np.abs(tot[interior]).max())
    print(f"  {tag:22s} |a_pp|max {ref:7.3f}  |a_pp+a_halo|max {res:8.4f}  "
          f"补偿 {100*(1-res/ref):5.1f}%")
    return ref, res


if __name__ == "__main__":
    print("=" * 78)
    print("T0：均匀微压缩态，缝带（内部行）的补偿缺额")
    for mode, tag in (("off", "不补偿"), ("halo", "光晕（当前）"),
                      ("full", "MLS 全校正"), ("samp", "MLS 只校正样本")):
        measure(tag, mode)
    print("=" * 78)
