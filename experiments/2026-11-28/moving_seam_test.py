#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""移动缝：1D 最小判据（缝在动，层级质量通道开不开）。

背景（坑 #7）：固定缝 z=0 时层级体积不变，界面上下移动只能靠密度变，
A4 的向上生成把质量搬走，密度漂到 970–1030。这里是它的 1D 版本。

设置：静水柱，x∈[0,L]，重力 −x；层级占 [0, XS(t)]，粒子侧占 [XS(t), L]。
缝按正弦摆动 ±2 格（幅度/域宽 ≈ 3.3%——正是 970–1030 那个量级）。
两种记账：

  channel=True ：缝动时质量沿**单一通道**走——缝前进则按缝面密度从粒子侧
                 取质量进来，后退则按同样密度还回去；层级体积随缝变。
  channel=False：层级体积随缝变，但质量不进出（坑 #7 的病态做法）。

判据：① 层级平均密度相对解析偏差；② 边界格密度；③ 缝面压力；
      ④ 总质量漂移。

运行：python3 moving_seam_test.py
"""
import sys

import numpy as np

import pp_transition_test as P

DX = 0.004
XS0 = 0.24
AMP = 2 * DX
PERIOD = 0.02
STEPS = 4000
L = 0.40


# 解析静水剖面预先算一次（P_exact 内部是 RK4，别在循环里反复调）
_XF = np.linspace(0.0, L, 4001)
_PRES = P.P_exact(_XF)
_RHO = P.sig_of(_PRES)


def exact_p(x):
    return float(np.interp(x, _XF, _PRES))
_MC = np.concatenate([[0.0], np.cumsum(
    0.5 * (_RHO[1:] + _RHO[:-1]) * np.diff(_XF))])


def exact_rho(x):
    x = np.atleast_1d(np.asarray(x, float))
    return np.interp(x, _XF, _RHO)


def Mc(X):
    return float(np.interp(X, _XF, _MC))


def run(channel, amp_cells=2):
    """缝按整格移动：进入的格在 channel=True 时按缝面密度从粒子侧取质量，否则留空。"""
    k0 = int(np.round(XS0 / DX))
    m = np.zeros(400)
    m[0:k0] = exact_rho((np.arange(k0) + 0.5) * DX) * DX
    M_res = Mc(L) - Mc(XS0)
    dt = PERIOD / STEPS
    w = 2 * np.pi / PERIOD

    rho_mean, rho_cell, p_seam, mass = [], [], [], []
    k_prev = k0
    amp = amp_cells * DX
    for n in range(STEPS + 1):
        t = n * dt
        XS = XS0 + amp * np.sin(w * t)
        k = int(np.round(XS / DX))
        k = max(1, min(k, 399))

        if channel:
            for j in range(min(k_prev, k), max(k_prev, k)):
                if k > k_prev:                     # 进入新格：从粒子侧取质量
                    dm = float(exact_rho((j + 0.5) * DX)[0]) * DX
                    m[j] += dm
                    M_res -= dm
                else:                              # 退出：还给粒子侧
                    M_res += m[j]
                    m[j] = 0.0
        k_prev = k

        V = k * DX
        M_lvl = m[:k].sum()
        rho_mean.append(M_lvl / Mc(V) - 1.0)
        rho_cell.append(m[k - 1] / (exact_rho((k - 0.5) * DX)[0] * DX) - 1.0)
        p_seam.append(P.P_of(m[k - 1] / DX) / exact_p((k - 0.5) * DX) - 1.0)
        mass.append(M_lvl + M_res)

    return dict(rho_mean=np.array(rho_mean), rho_cell=np.array(rho_cell),
                p_seam=np.array(p_seam), mass=np.array(mass))


def main():
    print("=" * 90)
    print("移动缝 · 1D 最小判据（缝 ±2 格摆动 ≈ 3.3% 域宽，静水）")
    print("=" * 90)
    print(f"{'记账':>11} {'平均ρ偏差':>11} {'边界格ρ偏差':>12} "
          f"{'缝面p偏差':>11} {'总质量漂移':>11}")
    for channel in (False, True):
        r = run(channel)
        tag = "channel" if channel else "no-channel"
        drift = np.max(np.abs(r["mass"] - r["mass"][0])) / abs(r["mass"][0])
        print(f"{tag:>11} {np.max(np.abs(r['rho_mean'])):10.3%} "
              f"{np.max(np.abs(r['rho_cell'])):11.3%} "
              f"{np.max(np.abs(r['p_seam'])):10.3%} {drift:11.2e}")
    print("-" * 90)
    print("-" * 90)
    print("摆动幅度 → 漂移（不接通道时应≈幅度/层级长度，即 2/60 ≈ 3.3%）：")
    print(f"{'幅度(格)':>8} {'预期':>8} {'实测平均ρ偏差':>14} {'接通道后':>10}")
    for amp in (1, 2, 4):
        r0 = run(False, amp)
        r1 = run(True, amp)
        exp = amp * DX / XS0
        print(f"{amp:>8d} {exp:>7.2%} {np.max(np.abs(r0['rho_mean'])):>13.3%} "
              f"{np.max(np.abs(r1['rho_mean'])):>9.3%}")
    print("-" * 90)
    print("读法：不接通道时平均密度偏差≈ 幅度/层级长度（= 970–1030 的病根），")
    print("      接上单通道后回到 ~0、总质量严格守恒；边界格在无通道时是空的（ρ→0）。")
    print("=" * 90)


if __name__ == "__main__":
    main()
    sys.exit(0)
