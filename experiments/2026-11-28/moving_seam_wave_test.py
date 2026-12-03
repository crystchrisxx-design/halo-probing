#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""声波穿过**移动缝**：1D 最小判据。

左：层级（FV 格，HLL 通量）；右：粒子（连续性 + WCSPH 力）。
缝在 x=XS(t) 上按正弦摆动；缝动时质量沿**单通道**在两侧之间走
（进入的格按缝面密度从粒子侧取质量，退出的格还给粒子侧）。

粒子侧发射一个 1% 声脉冲，向左穿过缝。判据：
  ① 透射：层级里量到的峰值 / 入射峰值
  ② 反射：脉冲过后粒子侧残留波动（越接近 0 越好）
  ③ 质量：组合质量漂移
  ④ 缝压：两侧在缝上的压力差（相对 ρ0 c0²）

对照：static（缝不动） vs moving（缝 ±2 格摆动）。

运行：python3 moving_seam_wave_test.py
"""
import sys

import numpy as np

RHO0, GAMMA, C0 = 1000.0, 7.0, 30.0
B = RHO0 * C0 ** 2 / GAMMA
DX = 0.004
XS0 = 0.20
L = 0.40
AMP = 2 * DX
PERIOD = 0.02
NSTEP = 3000
DT = PERIOD / NSTEP
S = DX
NMAX = 400


def p_of(r):
    return B * ((np.maximum(r, 1e-9) / RHO0) ** GAMMA - 1.0)


def c_of(r):
    return C0 * (np.maximum(r, 1e-9) / RHO0) ** ((GAMMA - 1) / 2)


def hll(rl, ul, rr, ur):
    cl, cr = c_of(rl), c_of(rr)
    sl, sr = min(ul - cl, ur - cr), max(ul + cl, ur + cr)
    flm, frm = rl * ul, rr * ur
    flp, frp = rl * ul * ul + p_of(rl), rr * ur * ur + p_of(rr)
    if sl >= 0:
        return flm, flp
    if sr <= 0:
        return frm, frp
    return ((sr * flm - sl * frm + sl * sr * (rr - rl)) / (sr - sl),
            (sr * flp - sl * frp + sl * sr * (rr * ur - rl * ul)) / (sr - sl))


def W1(d, h):
    q = np.abs(d) / h
    o = np.zeros_like(q)
    m1 = q < 1
    m2 = (q >= 1) & (q < 2)
    hh = np.asarray(h, float) * np.ones_like(q)
    o[m1] = (2 / 3 - q[m1] ** 2 + 0.5 * q[m1] ** 3) / hh[m1]
    o[m2] = ((2 - q[m2]) ** 3 / 6) / hh[m2]
    return o


def dW1(d, h):
    q = d / h
    aq = np.abs(q)
    o = np.zeros_like(q)
    m1 = aq < 1
    m2 = (aq >= 1) & (aq < 2)
    hh = np.asarray(h, float) * np.ones_like(q)
    o[m1] = (-2 * aq[m1] + 1.5 * aq[m1] ** 2) / hh[m1] ** 2 * np.sign(q[m1])
    o[m2] = (-(2 - aq[m2]) ** 2 / 2) / hh[m2] ** 2 * np.sign(q[m2])
    return o


def run(moving, nstep=NSTEP):
    k0 = int(np.round(XS0 / DX))
    m_c = np.zeros(NMAX)
    q_c = np.zeros(NMAX)
    m_c[0:k0] = RHO0 * DX
    k = k0

    xs = XS0 + (np.arange(int((L - XS0) / S)) + 0.5) * S
    x = xs.copy()
    m = np.full_like(x, RHO0 * S)
    u = np.zeros_like(x)
    rho = RHO0 * (1.0 + 0.01 * np.exp(-((x - 0.33) / 0.015) ** 2))
    h = np.full_like(x, 1.2 * S)

    M0 = float(m.sum() + m_c[:k].sum())
    rec = {"trans": [], "refl": [], "mass": [], "pjump": []}
    XS_prev = XS0

    for n in range(nstep + 1):
        t = n * DT
        XS = XS0 + (AMP * np.sin(2 * np.pi * t / PERIOD) if moving else 0.0)
        k_now = int(np.floor(XS / DX))
        k_now = max(2, min(k_now, NMAX - 2))

        # ---- 缝动：单通道（整格进/出）
        if moving and k_now != k:
            rho_seam = m_c[k - 1] / DX if k_now < k else m_c[k_now - 1] / DX
            near = np.abs(x - XS) < 3 * h.mean()
            Mw = m[near].sum() if near.any() else 0.0
            for j in range(min(k, k_now), max(k, k_now)):
                if k_now > k:
                    dm = rho_seam * DX
                    m_c[j] += dm
                    if Mw > 0:
                        m[near] -= dm * m[near] / Mw
                else:
                    if Mw > 0:
                        m[near] += m_c[j] * m[near] / Mw
                    m_c[j] = 0.0
                    q_c[j] = 0.0
            k = k_now

        rho_c = m_c / DX
        u_c = np.where(m_c > 1e-12, q_c / np.maximum(m_c, 1e-12), 0.0)

        # ---- 层级 HLL：面 0（左壁）到 k（缝）
        Fm = np.zeros(k + 1)
        Fp = np.zeros(k + 1)
        Fm[0], Fp[0] = 0.0, p_of(rho_c[0])
        for f in range(1, k):
            Fm[f], Fp[f] = hll(rho_c[f - 1], u_c[f - 1], rho_c[f], u_c[f])

        near = np.abs(x - XS) < 2 * h.mean()
        if near.any():
            wgt = m[near]
            rhoP = float(np.average(rho[near], weights=wgt))
            uP = float(np.average(u[near], weights=wgt))
        else:
            rhoP, uP = float(rho_c[k - 1]), 0.0
        Fm[k], Fp[k] = hll(rho_c[k - 1], u_c[k - 1], rhoP, uP)

        m_c[0:k] -= DT * (Fm[1:k + 1] - Fm[0:k])
        q_c[0:k] -= DT * (Fp[1:k + 1] - Fp[0:k])

        # ---- 粒子
        d = x[:, None] - x[None, :]
        hij = 0.5 * (h[:, None] + h[None, :])
        dW = dW1(d, hij)
        np.fill_diagonal(dW, 0.0)
        rho = rho + DT * (m[None, :] * (u[:, None] - u[None, :]) * dW).sum(1)
        p = p_of(rho)
        p2 = p / rho ** 2
        a = -(m[None, :] * (p2[:, None] + p2[None, :]) * dW).sum(1)
        if near.any():
            Mm = m[near].sum()
            m[near] -= Fm[k] * DT * m[near] / Mm
            u[near] += Fp[k] * DT / Mm
        u = u + DT * a
        x = x + DT * u

        if n % 10 == 0:
            rec["trans"].append((t, float(np.max(rho_c[0:k] - RHO0)) / RHO0))
            rec["refl"].append((t, float(np.max(np.abs(rho[x > XS + 0.05] - RHO0)))
                               / RHO0))
            rec["mass"].append((t, float(m.sum() + m_c[:k].sum() - M0)))
            rec["pjump"].append((t, float(p_of(rho_c[k - 1]) - p_of(rhoP))))

    return {key: np.array(v, float) for key, v in rec.items()}


def main():
    print("=" * 84)
    print("声波穿过移动缝（1% 脉冲，从右向左）")
    print("=" * 84)
    for tag, moving in (("static", False), ("moving", True)):
        r = run(moving)
        trans = np.max(r["trans"][:, 1])
        refl = np.max(r["refl"][:, 1])
        mass = np.max(np.abs(r["mass"][:, 1])) / (RHO0 * 0.2)
        pj = np.max(np.abs(r["pjump"][:, 1])) / (RHO0 * C0 ** 2)
        print(f"{tag:>7}: 透射峰 {trans:8.3%}  反射 {refl:8.3%}  "
              f"质量漂移 {mass:.2e}  缝压差 {pj:.2e}")
    print("=" * 84)


if __name__ == "__main__":
    main()
    sys.exit(0)
