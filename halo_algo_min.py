#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""光晕点过渡算法 · 精简版（单文件）

一个缝：x < XS 为层级（细网格），x > XS 为粒子（SPH）。
光晕探针在缝上按"动态数量"工作：
    带外 → 6 个（只测局部尺度）
    带内 → 每颗粒子用密采样（间距 = 粒子间距）补密度与力
    不合法 → 0（不转换）

    ρ_i = Σ_j m_j W_ij + Σ_k m_k W_ik                    （粒子 + 光晕样本）
    a_i = −Σ_j m_j (p/ρ²)_ij ∇W_ij − Σ_k m_k (p/ρ²)_ik ∇W_ik
    缝面压力通量 p_seam（粒子侧）↔ 等量反作用

运行：
    python3 halo_algo_min.py
"""
import numpy as np

RHO0, GAMMA, C0, B = 1000.0, 7.0, 30.0, 1000.0 * 30.0 ** 2 / 7.0
XS, DX, H = 0.5, 0.005, 0.01
NC, DXC = 50, 0.01


def p_of(r):
    return B * ((np.maximum(r, 1e-6) / RHO0) ** GAMMA - 1.0)


def W(r, h=H):
    q = np.abs(np.asarray(r, float)) / h
    o = np.zeros_like(q)
    m1 = q < 1; m2 = (q >= 1) & (q < 2)
    o[m1] = (2 / (3 * h)) * (1 - 1.5 * q[m1] ** 2 + 0.75 * q[m1] ** 3)
    o[m2] = (2 / (3 * h)) * 0.25 * (2 - q[m2]) ** 3
    return o


def dW(r, h=H):
    q = np.asarray(r, float) / h
    aq = np.abs(q)
    o = np.zeros_like(q)
    m1 = aq < 1; m2 = (aq >= 1) & (aq < 2)
    o[m1] = (2 / (3 * h ** 2)) * (-3 * aq[m1] + 2.25 * aq[m1] ** 2) * np.sign(q[m1])
    o[m2] = (2 / (3 * h ** 2)) * (-0.75 * (2 - aq[m2]) ** 2) * np.sign(q[m2])
    return o


def hll(rl, ul, rr, ur):
    """缝面黎曼解（两侧：层级 L / 粒子 R）。"""
    cl = np.sqrt(GAMMA * B * (rl / RHO0) ** (GAMMA - 1) / RHO0)
    cr = np.sqrt(GAMMA * B * (rr / RHO0) ** (GAMMA - 1) / RHO0)
    sl, sr = min(ul - cl, ur - cr), max(ul + cl, ur + cr)
    flm, frm = rl * ul, rr * ur
    flp, frp = rl * ul * ul + p_of(rl), rr * ur * ur + p_of(rr)
    if sl >= 0:
        return flm, flp
    if sr <= 0:
        return frm, frp
    return ((sr * flm - sl * frm + sl * sr * (rr - rl)) / (sr - sl),
            (sr * flp - sl * frp + sl * sr * (rr * ur - rl * ul)) / (sr - sl))


class Halo:
    def __init__(self, pulse=0.05):
        self.x = XS + (np.arange(int(0.5 / DX)) + 0.5) * DX
        self.m = np.full_like(self.x, RHO0 * DX)
        self.u = np.zeros_like(self.x)
        self.rho = RHO0 * (1 + pulse * np.exp(-((self.x - 0.58) / 0.03) ** 2))
        self.xc = (np.arange(NC) + 0.5) * DXC
        self.rho_c = np.full(NC, RHO0)
        self.mom_c = np.zeros(NC)
        self.dt = 0.2 * H / C0
        self.modes = []

    # ---- 动态数量：带内用密采样，带外用 6 点（这里只统计，不参与动力学）
    def mode(self):
        n_in = int((np.abs(self.x - XS) <= 2 * H).sum())
        return n_in, len(self.x) - n_in

    # ---- 光晕样本（与粒子同间距的镜像格）
    def samples(self, i):
        xs = XS - (np.arange(int(np.ceil(2 * H / DX))) + 0.5) * DX
        d = self.x[i] - xs
        keep = np.abs(d) < 2 * H
        if not keep.any():
            return None
        xs = xs[keep]
        return xs, self.rho_c[np.clip((xs / DXC).astype(int), 0, NC - 1)], DX

    # ---- 密度演化：连续性方程（粒子 + 光晕样本），ρ 是状态量
    def drho(self):
        d = self.x[:, None] - self.x[None, :]
        out = (self.m[None, :] * (self.u[:, None] - self.u[None, :]) * dW(d)).sum(1)
        for i in range(len(self.x)):
            s = self.samples(i)
            if s is None:
                continue
            xs, rk, mk = s
            ci = np.clip((xs / DXC).astype(int), 0, NC - 1)
            uk = self.mom_c[ci] / np.maximum(self.rho_c[ci], 1e-9)
            out[i] += (rk * mk * (self.u[i] - uk) * dW(self.x[i] - xs)).sum()
        return out

    # ---- 力：SPH + 样本；返回样本力的反作用
    def force(self):
        d = self.x[:, None] - self.x[None, :]
        p2 = self.p / np.maximum(self.rho, 1e-9) ** 2
        a = -(self.m[None, :] * (p2[:, None] + p2[None, :]) * dW(d)).sum(1)
        ghost = np.zeros_like(a)
        for i in range(len(self.x)):
            s = self.samples(i)
            if s is None:
                continue
            xs, rk, mk = s
            pk = p_of(rk) / np.maximum(rk, 1e-9) ** 2
            term = -(rk * mk * (p2[i] + pk) * dW(self.x[i] - xs)).sum()
            a[i] += term
            ghost[i] = term
        return a, ghost

    def step(self):
        self.p = p_of(self.rho)            # 网格缝面通量要用 p
        # 网格（HLL 内部；两端零通量；缝面压力通量）
        uc = self.mom_c / np.maximum(self.rho_c, 1e-9)
        Fm = np.zeros(NC + 1); Fp = np.zeros(NC + 1)
        for f in range(1, NC):
            rl, ul, rr, ur = self.rho_c[f - 1], uc[f - 1], self.rho_c[f], uc[f]
            cl = np.sqrt(GAMMA * B * (rl / RHO0) ** (GAMMA - 1) / RHO0)
            cr = np.sqrt(GAMMA * B * (rr / RHO0) ** (GAMMA - 1) / RHO0)
            sl, sr = min(ul - cl, ur - cr), max(ul + cl, ur + cr)
            if sl >= 0:
                Fm[f], Fp[f] = rl * ul, rl * ul * ul + p_of(rl)
            elif sr <= 0:
                Fm[f], Fp[f] = rr * ur, rr * ur * ur + p_of(rr)
            else:
                Fm[f] = (sr * rl * ul - sl * rr * ur + sl * sr * (rr - rl)) / (sr - sl)
                Fp[f] = (sr * (rl * ul * ul + p_of(rl)) - sl * (rr * ur * ur + p_of(rr))
                         + sl * sr * (rr * ur - rl * ul)) / (sr - sl)
        Fm[0], Fp[0] = 0.0, p_of(self.rho_c[0])
        near = self.x < XS + 2 * H
        # 粒子侧界面状态
        if near.any():
            w = self.m[near]
            rhoP = float(np.average(self.rho[near], weights=w))
            uP = float(np.average(self.u[near], weights=w))
        else:
            rhoP, uP = float(self.rho_c[-1]), 0.0
        # 层级侧界面状态（光晕在缝上读到的最内侧层级状态）
        rhoL = float(self.rho_c[-1])
        uL = float(self.mom_c[-1] / max(rhoL, 1e-9))
        # 两侧界面状态 → HLL 通量
        Fm[-1], Fp[-1] = hll(rhoL, uL, rhoP, uP)
        self.rho_c = self.rho_c - self.dt / DXC * (Fm[1:] - Fm[:-1])
        self.mom_c = self.mom_c - self.dt / DXC * (Fp[1:] - Fp[:-1])
        # 粒子：密度演化 + 力
        self.rho += self.drho() * self.dt
        self.p = p_of(self.rho)
        a, ghost = self.force()
        self.mom_c[-1] -= float((self.m * ghost).sum()) * self.dt
        if near.any():
            # 与缝面通量成对：扣质量与动量（反作用）
            dM = Fm[-1] * self.dt          # >0：由层级流入粒子
            dP = Fp[-1] * self.dt
            Mm = float(self.m[near].sum())
            if Mm > 0:
                self.m[near] += dM * self.m[near] / Mm
                self.u[near] += dP / Mm
        self.u += a * self.dt
        self.x += self.u * self.dt
        cross = self.x < XS
        if cross.any():
            ci = np.clip((self.x[cross] / DXC).astype(int), 0, NC - 1)
            np.add.at(self.rho_c, ci, self.m[cross] / DXC)
            np.add.at(self.mom_c, ci, self.m[cross] * self.u[cross] / DXC)
            self.x, self.m, self.u = self.x[~cross], self.m[~cross], self.u[~cross]
            self.rho = np.full_like(self.x, RHO0)
        self.modes.append(self.mode())


def main():
    print("=" * 74)
    print("光晕点过渡算法 · 精简版示例：压力脉冲穿过缝")
    print("=" * 74)
    Hl = Halo(pulse=0.05)
    m0 = Hl.m.sum() + (Hl.rho_c * DXC).sum()
    print(f"{'t':>7}{'粒子 ρ 范围':>18}{'层级 ρ 范围':>18}{'过渡/探测':>12}")
    for k in range(int(0.010 / Hl.dt) + 1):
        if k % max(1, int(0.002 / Hl.dt)) == 0:
            n_in, n_out = Hl.mode()
            print(f"{Hl.dt*k:7.4f}{f'{Hl.rho.min():.1f}–{Hl.rho.max():.1f}':>18}"
                  f"{f'{Hl.rho_c.min():.1f}–{Hl.rho_c.max():.1f}':>18}"
                  f"{f'{n_in}/{n_out}':>12}")
        Hl.step()
    m1 = Hl.m.sum() + (Hl.rho_c * DXC).sum()
    print(f"\n质量漂移 {abs(m1-m0):.2e}（应 ~0）")
    print(f"最终：粒子 {len(Hl.x)} 颗，层级 {int(np.sum(Hl.rho_c>1e-9))} 格")
    print("=" * 74)


if __name__ == "__main__":
    main()
