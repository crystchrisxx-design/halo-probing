#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""粗粒子 ↔ 细粒子过渡：光晕点到底有没有用？（一维最小判据实验）

背景（2026-11-28 的讨论）：粒子↔粒子中两侧都有粒子，标准 SPH 用
h_ij=(h_i+h_j)/2 的成对核，两侧自然互相计入，**没有"缺失半边"**要补。
唯一可能让光晕点当主角的是**强分辨率跳变**：细侧粒子的核支撑里只装得下
1–2 颗粗粒子，核和估计噪声大、虚假压力大。

参考态有解析解（静水，处处静止）→ 任何偏差都是离散算子自己的错：
  A 表示误差   Σm_jW_ij（求和密度）与解析 σ(x) 的相对偏差（带内 / 两侧内部）
  B 算子残差   a_i 与解析加速度 0 的偏差（同一个态、t=0 算一遍）
  C 动量       Σ m_i a_i（只含压力力；成对力应严格抵消）
  D 动力漂移   600 步后带内的 max|u|（参考态静止）

几何（1D）：x ∈ [0, L]，缝 x = XS；左侧粗（间距 κs），右侧细（s）。
两端镜像 ghost（墙）。核：1D 三次样条，h = 1.2·s。
单位取 1D 一致：σ [kg/m]（线密度）、P [N]（1D 压力 = 力）、c0 = 30 m/s，
B1 = σ0 c0²/γ，σ = σ0(1+P/B1)^(1/γ)；静水 dP/dx = −σ(P)g（RK4 解），
体加速度 −g。这样 a 的量纲是 m/s²，体力与压力梯度同尺度，可以直接读。

光晕（halo）：一颗粒子的核支撑里若"另一侧的尺度"比它自己粗 GATE_K 倍以上，
就把**远侧当连续介质**——远侧用 Shepard 插值出的场做积分补上核缺口
（=论文 S3 的"补偿缺失核份额"）。κ=1（无跳变）时开关自动关闭、
两种变体逐位相同——这是自校验。

交换（scheme="one"，单通道）：只把**"连续场 − 离散远侧"的差额**换上去，
差额按 Shepard 权重退回远侧。这样：
  · 成对力仍然保留（不做"删对再补"，那样会把稠密侧的力换坏——
    实测粗侧 a 从 −5.5 变 +43，因为密度权重不是力的正确求积）；
  · 由于差额是**反对称**地加在两侧，动量严格守恒（Σm·a ~ 1e-13）。
scheme="both" 是早期版本（两侧各自对远侧做整段场积分）：精度一样，
但不守恒（Σm·a = 15/33），仅留作对照。

运行：python3 pp_transition_test.py
"""
import sys

import numpy as np

SIG0, GAMMA, C0 = 1000.0, 7.0, 30.0
B1 = SIG0 * C0 ** 2 / GAMMA
GRAV = 9.81
HK = 1.2                 # h / s
XS, L = 0.15, 0.3
S_F = 0.004              # 细侧间距
GATE_K = 1.3             # 旧判据：两侧 h 之比超过它（留作对照）
GATE_SPACING_K = 1.1     # 新判据阈值：远侧间距 > 1.1 个"自身 h"（由 pp_gate_test.py 的扫描定，分界 1.08–1.12）


# ------------------------------------------------------------------ kernel
def W1(r, h):
    r = np.asarray(r, float)
    h = np.asarray(h, float)
    h = np.full_like(r, float(h)) if h.ndim == 0 else np.broadcast_to(h, r.shape)
    q = r / h
    aq = np.abs(q)
    out = np.zeros_like(q)
    m1 = aq < 1
    m2 = (aq >= 1) & (aq < 2)
    out[m1] = (2.0 / 3.0 - aq[m1] ** 2 + 0.5 * aq[m1] ** 3) / h[m1]
    out[m2] = ((2.0 - aq[m2]) ** 3 / 6.0) / h[m2]
    return out


def dW1(r, h):
    r = np.asarray(r, float)
    h = np.asarray(h, float)
    h = np.full_like(r, float(h)) if h.ndim == 0 else np.broadcast_to(h, r.shape)
    q = r / h
    aq = np.abs(q)
    out = np.zeros_like(q)
    m1 = aq < 1
    m2 = (aq >= 1) & (aq < 2)
    out[m1] = (-2.0 * aq[m1] + 1.5 * aq[m1] ** 2) / h[m1] ** 2 * np.sign(q[m1])
    out[m2] = (-(2.0 - aq[m2]) ** 2 / 2.0) / h[m2] ** 2 * np.sign(q[m2])
    return out


def P_of(s):
    return B1 * ((np.maximum(s, 1e-9) / SIG0) ** GAMMA - 1.0)


def sig_of(P):
    return SIG0 * (1.0 + np.asarray(P) / B1) ** (1.0 / GAMMA)


def P_exact(x, p_top=500.0):
    """静水压：dP/dx = −σ(P)g，P(L)=p_top（RK4 从 L 积到 0）。"""
    n = 20001
    xx = np.linspace(L, 0.0, n)
    P = np.empty(n)
    P[0] = p_top
    dx = xx[1] - xx[0]
    f = lambda y: -sig_of(y) * GRAV
    for k in range(n - 1):
        y = P[k]
        k1 = f(y)
        k2 = f(y + 0.5 * dx * k1)
        k3 = f(y + 0.5 * dx * k2)
        k4 = f(y + dx * k3)
        P[k + 1] = y + dx / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.interp(x, xx[::-1], P[::-1])


# ------------------------------------------------------------------ setup
def build(kappa, s=S_F):
    nf = int(np.floor((L - XS) / s - 0.5))
    nc = int(np.floor(XS / (kappa * s) - 0.5))
    fine = XS + (np.arange(nf) + 0.5) * s
    coarse = XS - (np.arange(nc) + 0.5) * kappa * s
    x = np.concatenate([coarse, fine])
    m = np.concatenate([np.full(nc, SIG0 * kappa * s), np.full(nf, SIG0 * s)])
    h = np.concatenate([np.full(nc, HK * kappa * s), np.full(nf, HK * s)])
    o = np.argsort(x)
    x, m, h = x[o], m[o], h[o]
    n = len(x)
    lw = x < 2 * h.max()
    rw = x > L - 2 * h.max()
    xg = np.concatenate([-x[lw], 2 * L - x[rw]])
    src = np.concatenate([np.where(lw)[0], np.where(rw)[0]])
    xa = np.concatenate([x, xg])
    ma = np.concatenate([m, m[src]])
    ha = np.concatenate([h, h[src]])
    src_full = np.full(len(xa), -1)
    src_full[n:] = src          # 不重排：真实粒子原地不动，ghost 追加在后
    return xa, ma, ha, src_full, n


def gauss_nodes(lo, hi, n=64):
    t, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (hi - lo) * t + 0.5 * (hi + lo), 0.5 * (hi - lo) * w


def far_spacing(x, h, i, idx):
    """远侧的**方向化间距**（实测）：远侧粒子在 x_i 附近 4h 窗口里的相邻间距中位数。

    这就是论文里探针测的那个量的最小版本——不假设格点、不假设均匀。
    窗口取 4h 而不是 2h，是为了在"远侧只剩一颗"时仍能测出间距（否则退回标准 SPH 的判据会误触）。
    """
    d = np.abs(x[i] - x[idx])
    xs = np.sort(x[idx][d < 4 * h[i]])
    if len(xs) < 2:
        return np.inf
    return float(np.median(np.diff(xs)))


def field_switch(x, m, h, sig, scheme="one", gate="spacing", tol=0.05):
    """which particles close their far side with a field?

    scheme="one"  ：只有"远侧更粗"的一侧（细侧）需要它——缺失本来只在那一侧；
    scheme="both" ：两侧都开（早期版本，用于对照，动量不守恒）。

    gate="spacing"（默认）：远侧实测间距 > 1.1·h_i 才补——"一个核宽里连一颗远侧粒子都装不满"。
                            阈值 1.1 由 pp_gate_test.py 扫描定（经验分界 1.08–1.12），
                            不再是"h 比值 1.3"这种没有出处的常数；各向异性/曲面也成立。
    gate="fixed"  ：旧判据，h 比值 > 1.3（手调常数，留作对照）
    gate="always" ：核碰到缝就补（不用门控）
    gate="off"    ：完全不补（= 标准 SPH）
    """
    n = len(x)
    side = np.sign(x - XS)
    use = np.zeros(n, bool)
    gap = np.full(n, np.nan)
    for i in range(n):
        far_all = np.where(side != side[i])[0]
        if len(far_all) == 0:
            continue
        d = np.abs(x[i] - x[far_all])
        idx = far_all[d < 2 * np.maximum(h[i], h[far_all])]
        if len(idx) == 0:
            continue
        if gate == "off":
            continue
        g = far_spacing(x, h, i, far_all)      # 用未截断的远侧集合量间距
        gap[i] = g / h[i]
        if gate == "fixed":
            ratio = h[idx].max() / h[i]
            use[i] = ratio > GATE_K or (scheme == "both" and ratio < 1.0 / GATE_K)
        elif gate == "always":
            # 资格线：远侧确实更粗（不设"够不够粗"的门槛）——用作经验最优对照
            use[i] = g > h[i] / HK
        else:
            use[i] = g > GATE_SPACING_K * h[i]
    return side, use, gap


def evaluate(x, m, h, sig, use_halo, body=True, scheme="one",
             gate="spacing", tol=0.05):
    """返回 (rho_sum, a, use_field)。

    scheme="one"：**单通道交换**——只有细侧（远侧更粗）用场闭合；
                 跨缝成对项一律从两侧同时删掉（否则计数两次），
                 远侧的力用 Shepard 权重分配**等量反作用**，所以动量严格守恒。
    scheme="both"：旧版——两侧各自对远侧做场积分，不守恒，仅用于对照。
    """
    n = len(x)
    P = P_of(sig)
    P2 = P / sig ** 2
    d = x[:, None] - x[None, :]
    hij = 0.5 * (h[:, None] + h[None, :])
    Wm = W1(d, hij)
    dWm = dW1(d, hij)
    np.fill_diagonal(dWm, 0.0)

    if use_halo:
        side, use_field, cov = field_switch(x, m, h, sig, scheme, gate, tol)
    else:
        side, use_field = np.sign(x - XS), np.zeros(n, bool)

    if use_halo and use_field.any():
        cross = side[:, None] != side[None, :]
        # 密度是"表示"，不是守恒交换：场用户这一行跳过远侧即可，
        # 远侧那一行仍然数它（那侧本来就密，不需要场）。
        skip_d = cross & use_field[:, None]
        if scheme == "both":
            skip_d = cross & (use_field[:, None] | use_field[None, :])
        Wm = np.where(skip_d, 0.0, Wm)

    rho_sum = (m[None, :] * Wm).sum(1)
    a = -(m[None, :] * (P2[:, None] + P2[None, :]) * dWm).sum(1)

    if use_halo and use_field.any():
        for i in np.where(use_field)[0]:
            far = np.where(side != side[i])[0]
            if len(far) == 0:
                continue
            xk, hk = x[far], h[far]
            lo, hi = ((XS, XS + 2 * h[i]) if side[i] < 0
                      else (XS - 2 * h[i], XS))
            xq, wq = gauss_nodes(lo, hi)
            phi = W1(xq[None, :] - xk[:, None], hk[:, None])
            phi = phi / np.maximum(phi.sum(0, keepdims=True), 1e-300)
            sf = phi.T @ sig[far]
            Pf = P_of(sf)
            P2f = Pf / sf ** 2
            dWq = dW1(x[i] - xq, h[i])
            rho_sum[i] += (sf * W1(x[i] - xq, h[i]) * wq).sum()
            term = sf * (P2[i] + P2f) * dWq * wq          # 远侧连续场给的加速度 (Q,)
            if scheme == "both":
                # 旧版：两侧各自对远侧做场积分（不守恒，仅对照）
                a[i] -= term.sum()
                a[far] += m[i] * (phi * term[None, :]).sum(1) / m[far]
            else:
                # 单通道：只把"连续场 − 离散远侧"的**差额**换上去，
                # 差额按 Shepard 权重退回远侧 → 成对力仍保留、动量严格守恒。
                S_i = -(m[far] * (P2[i] + P2[far]) * dWm[i, far]).sum()
                delta = -term.sum() - S_i                  # 加速度修正量
                a[i] += delta
                wk = (phi * wq).sum(1)
                wk = wk / max(wk.sum(), 1e-300)
                a[far] -= m[i] * delta * wk / m[far]

    if body:
        a = a - GRAV
    return rho_sum, a, use_field


# ------------------------------------------------------------------ main
def run_case(kappa, use_halo, steps=600):
    x, m, h, src, n_real = build(kappa)
    n = len(x)
    real = src < 0
    sig = np.zeros(n)
    sig[real] = sig_of(P_exact(x[real]))
    sig[~real] = sig[src[~real]]

    scheme = "one"
    rho_sum, a, uf0 = evaluate(x, m, h, sig, use_halo, scheme=scheme)
    _, a0, _ = evaluate(x, m, h, sig, use_halo, body=False, scheme=scheme)
    mom = float((m * a0).sum())

    side = np.sign(x - XS)
    band = np.abs(x - XS) < 2 * h
    band_f = band & (side > 0) & real
    band_c = band & (side < 0) & real
    hf = h[(side > 0) & real].max()
    hc = h[(side < 0) & real].max()
    in_f = real & (side > 0) & (x > XS + 8 * hf) & (x < L - 3 * hf)
    in_c = real & (side < 0) & (x > 3 * hc) & (x < XS - 3 * hc)

    def rel(mask):
        return (float(np.mean(rho_sum[mask] / sig[mask] - 1.0) * 100)
                if mask.any() else np.nan)

    def acc(mask):
        return float(np.max(np.abs(a[mask]))) if mask.any() else np.nan

    res = dict(kappa=kappa, halo=use_halo, n=n_real,
               rho_band_f=rel(band_f), rho_in_f=rel(in_f),
               rho_band_c=rel(band_c), rho_in_c=rel(in_c),
               a_band_f=acc(band_f), a_in_f=acc(in_f),
               a_band_c=acc(band_c), a_in_c=acc(in_c),
               mom=mom, n_field=int(uf0.sum()),
               band_f=int(band_f.sum()), band_c=int(band_c.sum()))

    dt = 0.2 * h.min() / C0
    u = np.zeros(n)
    for _ in range(steps):
        d = x[:, None] - x[None, :]
        hij = 0.5 * (h[:, None] + h[None, :])
        dWm = dW1(d, hij)
        np.fill_diagonal(dWm, 0.0)
        if use_halo and uf0.any():
            cross = side[:, None] != side[None, :]
            skip = cross & uf0[:, None]
            dWm = np.where(skip, 0.0, dWm)
        sig = sig + dt * (m[None, :] * (u[:, None] - u[None, :]) * dWm).sum(1)
        rho_sum, a, uf0 = evaluate(x, m, h, sig, use_halo)
        u += dt * a
        u[~real] = 0.0
    res["u_band"] = float(np.max(np.abs(u[band]))) if band.any() else np.nan
    res["u_all"] = float(np.max(np.abs(u[real])))
    res["rho_end"] = rel(band_f)
    return res


def main():
    print("=" * 96)
    print("粗↔细粒子过渡 · 一维最小判据实验（静水参考态：解析解处处静止）")
    print("=" * 96)
    rows = []

    def show(kappa, halo, r):
        tag = "halo" if halo else "std "
        print(f"κ={kappa:.0f} {tag} | 带内(细) ρ{r['rho_band_f']:+8.3f}% "
              f"|a|{r['a_band_f']:7.3f} | 细内 ρ{r['rho_in_f']:+8.3f}% "
              f"|a|{r['a_in_f']:7.3f} | 粗内 |a|{r['a_in_c']:7.3f} "
              f"| Σma {r['mom']:+8.2e} | 600步|u| {r['u_band']:.2e}(噪声)")

    for kappa in (1.0, 2.0, 4.0):
        for halo in (False, True):
            r = run_case(kappa, halo)
            rows.append(r)
            show(kappa, halo, r)
            if halo:
                print(f"          （带内: 细 {r['band_f']} 粗 {r['band_c']}；"
                      f"开光晕 {r['n_field']} 颗；粗侧带内 ρ {r['rho_band_c']:+8.3f}%；"
                      f"总粒子 {r['n']}）")
    print("-" * 96)

    def get(k, halo, key):
        for r in rows:
            if r["kappa"] == k and r["halo"] == halo:
                return r[key]
        return np.nan

    print("判定：")
    for k in (2.0, 4.0):
        print(f"  κ={k:.0f}: 带内ρ {get(k, False, 'rho_band_f'):+.3f}% → "
              f"{get(k, True, 'rho_band_f'):+.3f}%   "
              f"带内|a| {get(k, False, 'a_band_f'):.3f} → "
              f"{get(k, True, 'a_band_f'):.3f} m/s²   "
              f"Σma {get(k, False, 'mom'):+.2e} → {get(k, True, 'mom'):+.2e}")
    print("-" * 96)
    print("核宽敏感性（1D 里 h/s 越小、单侧和的邻居越少，误差被放大；"
          "看光晕残差是否随邻居数收敛）：")
    print(f"{'h/s':>5}{'κ':>4}{'std ρ%':>10}{'std |a|':>10}"
          f"{'halo ρ%':>10}{'halo |a|':>10}")
    global HK
    for hk in (1.2, 1.5, 2.0):
        HK = hk
        for k in (2.0, 4.0):
            vals = []
            for halo in (False, True):
                r = run_case(k, halo, steps=0)
                vals += [r["rho_band_f"], r["a_band_f"]]
            print(f"{hk:>5.1f}{k:>4.0f}{vals[0]:>10.3f}{vals[1]:>10.3f}"
                  f"{vals[2]:>10.3f}{vals[3]:>10.3f}")
    HK = 1.2
    print("=" * 96)
    return rows


if __name__ == "__main__":
    main()
    sys.exit(0)
