#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""波算例的统一指标：首达窗 + 全窗。

为什么要分两个窗：
  解析解是**无损闭合管**（两端 Neumann），严格周期 2L/c = 13.3 ms、永不衰减；
  数值解有耗散。全窗 L2 主要在量"阻尼差"，不是"过缝透射准不准"。
  第一次壁面反射到达 t_ref = 6.33 ms（左壁：x0/c + (x0+x_probe)/c 的回程），
  所以首达窗取 t ≤ 6.3 ms。
"""
import numpy as np

EARLY = 6.3e-3     # 第一次壁面反射到达之前


def l2_windows(ts, tt, ref, A):
    ts, tt, ref = np.asarray(ts), np.asarray(tt), np.asarray(ref)
    full = float(np.sqrt(np.mean((ts - ref) ** 2)) / A * 100)
    m = tt <= EARLY
    early = float(np.sqrt(np.mean((ts[m] - ref[m]) ** 2)) / A * 100)
    return early, full
