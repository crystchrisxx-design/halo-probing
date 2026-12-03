#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R1 第一步：**竖直内部缝面**（左粒子 / 右层级）+ 3D 光晕过渡。

为什么竖直：v2.3 的缝是水平面（z=0），那是特例。论文要讲"内部缝面上的过渡"，
就得能处理任意朝向的缝。竖直缝只需要把同一套 S3b/S4/S5 搬到 x 面上——
补全、反作用、质量通量都是方向无关的，正好用来验证"算法不是只对水平缝成立"。

几何
    x ∈ [0, Lx]   y ∈ [0, Ly]   z ∈ [0, Lz]
    x <  x_s：粒子（格点，间距 s，h=1.3s）
    x >= x_s：层级（格距 sl=2s），列 × 格
    缝面 x = x_s 是**内部面**：层级在这一侧没有墙；质量/动量通过缝面交换

耦合（与 v2.3 同一套规则，只是面朝向变了）
    * 动量：S3b 光晕力（缝带粒子 ← 层级侧稠密样本）+ 按父格回记的反作用；
           缝面**不加**压力通量（二选一，避免双重计数）
    * 质量：缝面 HLL 质量通量（逐 y,z 面）→ 层级 FV 通量；粒子侧压过缝面即并入层级
    * 审计：质量 = 粒子 + 层级 + upbuf

测试
    A1 静水（u=0）：两侧都不动（|u| ~ 1e-10）
    A2 均匀流穿过缝面（u0≠0）：粒子侧速度不被缝面扰出非均匀
    A3 质量守恒：颗粒越过缝面并入层级，总质量守恒
    A4 缝上压力连续：层级第一列 vs 粒子侧缝带压力，相对差 <2%

运行：../water2d/.venv/bin/python seam3d_side.py

算法地图（§ 号对应论文 v8；顺序即 S1–S6）
    S1 探测      halo_core.probe_measure / measure_h_probe（算子库）
    S2 判据      halo_core.gate()；本文件 cell_active / first_active_2d
    S3 补偿      halo_force()：缝带粒子 ← 层级稠密样本；反作用按 (y,z) 列聚合
    S4 播种      _spawn_one() / _absorb_one()（密度驱动 + 缓冲结算）
    S5 传递      _seam_mass_flux() + level_step()（单一 HLL 通道，缝面通量按列放置）
    S6 审计      mass() / momentum() / audit() / seam_metrics()

诊断开关（**不属于论文算法**，只用于 §6.11 的对照与敏感性实验）
    coupling='gf'   镜像/ghost 对照边界
    mls_mode        一阶矩补偿校正（off | full | samp）
    slf             层级格距 / 粒子间距（默认 2）
    seam_flux       缝面质量通量格式（hll | hllc | upwind）
"""
import importlib.util
import os

import numpy as np

RHO0, GAMMA, C0 = 1000.0, 7.0, 30.0
B_EOS = RHO0 * C0 ** 2 / GAMMA
GRAV = 9.81

_spec = importlib.util.spec_from_file_location("core", os.path.join(os.path.dirname(os.path.abspath(__file__)), "halo_core.py"))
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)


def p_of(r):
    return B_EOS * ((np.maximum(r, 1e-9) / RHO0) ** GAMMA - 1.0)


def c_of(r):
    return C0 * (np.maximum(r, 1e-9) / RHO0) ** ((GAMMA - 1) / 2.0)


def ph_ref(z, Lz, grav=True):
    """静水参考压 p_h(z) = ρ0 g (Lz − z)^+（与层级用的是同一个参考面）。"""
    return RHO0 * GRAV * np.maximum(Lz - np.asarray(z, float), 0.0) if grav else \
        np.zeros_like(np.asarray(z, float))


def acoustic_ref(x, t, x0, A, sig, L, c0):
    """一维闭合管线性声学解析解（两壁 Neumann：∂p/∂x=0）。

    镜像法：把初值 f(s)=A·exp(−((s−x0)/σ)²) 做偶延拓 + 周期 2L 展开，
        p(x,t) = 0.5·[F(x−c t) + F(x+c t)]
    适用条件：脉冲压强 ≪ ρ0 c0²（我们 1.2 kPa 对 900 kPa，线化误差 ~0.13%）。
    """
    def F(s):
        s = np.mod(np.asarray(s, float), 2.0 * L)
        s = np.where(s > L, 2.0 * L - s, s)      # 偶延拓
        return A * np.exp(-(((s - x0) / sig) ** 2))
    return 0.5 * (F(x - c0 * t) + F(x + c0 * t))


def W3(r, h):
    return core.W(r, h)


def dW3(r, h):
    r = np.asarray(r, float)
    h = np.broadcast_to(np.asarray(h, float), r.shape)
    d = np.zeros_like(r)
    m = r > 1e-12
    rr = np.maximum(r, 1e-12)
    # 三次样条导数（3D 归一化）：σ = 1/(π h^4)
    q = rr / h
    c = 1.0 / (np.pi * np.maximum(h, 1e-12) ** 4)
    m1 = q < 1.0
    m2 = (q >= 1.0) & (q < 2.0)
    d[m1] = c[m1] * (-3 * q[m1] + 2.25 * q[m1] ** 2)
    d[m2] = c[m2] * (-0.75) * (2 - q[m2]) ** 2
    return d


class SeamSide:
    """左粒子 / 右层级，缝面 x = x_s。"""

    def __init__(self, s=0.02, hfac=1.3, nx=10, ny=8, nz=10, xs_frac=0.5,
                 u0=0.0, gravity=True, pulse=0.0, x0=0.04, sig=0.02,
                 halo=True, all_particle=False, coupling='halo',
                 seam_mode='flat', step=0.02, two_level_h=False, amp=0.0, waves=1.0, subcell=False,
                 mls_mode=None, slf=2.0, seam_flux='hll'):
        self.s = float(s)
        self.h = hfac * self.s
        self.hfac = hfac
        self._yc = None
        self.sl = float(slf) * self.s   # 层级格距 / 粒子间距（默认 2；论文 §6.7 的最优点）
        self.seam_flux = seam_flux      # 'hll'（当前）| 'hllc'（接触波分辨率更高）| 'upwind'（最小耗散）
        # 盒
        self.Lx, self.Ly, self.Lz = nx * self.s, ny * self.s, nz * self.s
        self.xs = xs_frac * self.Lx
        self._xs0 = self.xs
        self.seam_mode = seam_mode        # 'flat' | 'step' | 'curve'（x_s(y) = xs0 + amp·sin(2π·waves·y/Ly)）
        self.amp = float(amp)             # 曲线/移动缝的振幅（m）
        self.waves = float(waves)         # 沿 y 的波数
        self.subcell = subcell            # False | 'ramp'（旧斜坡）| 'cellfrac'（几何体积分数）
        self.step_h = float(step)
        # 粒子格（只覆盖 x < xs，留一格给缝带）
        xs_ = np.arange(0.5 * self.s, self.Lx - 1e-9, self.s)
        ys_ = np.arange(0.5 * self.s, self.Ly - 1e-9, self.s)
        zs_ = np.arange(0.5 * self.s, self.Lz - 1e-9, self.s)
        X, Y, Z = np.meshgrid(xs_, ys_, zs_, indexing="ij")
        self.x = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1).astype(float)
        # 粒子侧 = φ<0（φ = x − xs(y)）；flat/step/curve 共用一条规则。
        # 全粒子基线（all_particle）例外：它要铺满整个盒子。
        keep = (np.ones(len(self.x), bool) if all_particle else (self.phi(self.x) < 0.0))
        self.x = self.x[keep]
        self.u = np.zeros_like(self.x)
        self.u[:, 0] = u0
        # Q1 前置：per-particle h（近缝更粗，模拟"层级能接管的区域"）
        # 默认均匀 h；two_level_h=True 才用两档（Q1 实验用，定量指标会变差）
        xh = self.x[:, 0] if len(self.x) else np.zeros(0)
        self.hh = (np.where(xh > 0.5 * self.xs, hfac * 2.0 * self.s, hfac * 1.0 * self.s)
                   if two_level_h else np.full(len(self.x), hfac * self.s))
        self.m = np.full(len(self.x), RHO0 * self.s ** 3)
        # 闭合盒 + 顶面 p=0 → 静水 ρ(z)；两侧同一套，静止时严格平衡（well-balanced）
        self.H_ref = self.Lz
        self.gravity = gravity
        self.mls_mode = (mls_mode if mls_mode is not None else 'off')   # 诊断：'off' | 'full' | 'samp'
        self.halo = halo # False = 消融对照：缝面当**死墙**（无光晕过渡）
        self.all_particle = all_particle   # True = 全粒子基线（没有层级）
        self.coupling = coupling          # 'halo'（本文）| 'gf'（诊断：镜像/ghost 对照）
        self.delta = 0.1 # δ-SPH 系数（诊断用）
        p0 = (RHO0 * GRAV * np.maximum(self.Lz - self.x[:, 2], 0.0)) if gravity else np.zeros(len(self.x))
        self.rho = RHO0 * (1.0 + p0 / B_EOS) ** (1.0 / GAMMA)
        if pulse:
            self.rho = self.rho * (1.0 + pulse * np.exp(-(((self.x[:, 0] - x0) / sig) ** 2)))
        # 层级（x >= xs）
        if seam_mode == "step":
            x_lo = self.xs - 0.5 * step
        elif seam_mode == "curve":
            x_lo = self.xs - self.amp          # 曲线的最低点
        else:
            x_lo = self.xs
        nl = max(int(round((self.Lx - x_lo) / self.sl)), 2)
        self.n = np.array([nl, max(int(round(self.Ly / self.sl)), 2),
                           max(int(round(self.Lz / self.sl)), 2)])
        self.lo = np.array([x_lo, 0.0, 0.0])
        zc = self.lo[2] + (np.arange(self.n[2]) + 0.5) * self.sl
        ph = (RHO0 * GRAV * np.maximum(self.Lz - zc, 0.0)) if gravity else np.zeros_like(zc)
        self.rho_h = RHO0 * (1.0 + ph / B_EOS) ** (1.0 / GAMMA)
        self.rho_c = np.repeat(self.rho_h[None, None, :], self.n[0], 0).repeat(self.n[1], 1).copy()
        if pulse:   # 与粒子侧同一个初值（否则 hybrid 与基线的初始状态不同，比较无效）
            xc_cell = self.lo[0] + (np.arange(self.n[0]) + 0.5) * self.sl
            fac = 1.0 + pulse * np.exp(-(((xc_cell - x0) / sig) ** 2))
            self.rho_c = self.rho_c * fac[None, None, :].transpose(2, 0, 1)
        self.mom_c = np.zeros(tuple(self.n) + (3,))
        self.dbuf = 0.0            # 欠粒子侧的质量（kg）：>0 要生成，<0 要吸收
        self.pbuf = np.zeros(3)    # 欠粒子侧的动量（kg·m/s）
        self.imp_grav = np.zeros(3)   # 外力冲量：重力
        self.imp_wall = np.zeros(3)   # 外力冲量：粒子的位置反射墙
        self.imp_wall_images = np.zeros(3)  # 外力冲量：墙镜像（压力 BC）
        self.imp_level_wall = np.zeros(3)  # 外力冲量：层级墙
        self.n_cross = 0
        self.n_spawn = 0
        self.n_absorb = 0
        self.dt = min(0.25 * self.h / C0, 0.2 * self.sl / C0)
        self.t = 0.0
        self.p_side = np.zeros((self.n[1], self.n[2]))    # 缝上粒子侧压力（诊断）
        self.p_seam = np.zeros((self.n[1], self.n[2]))    # 层级第一列压力（诊断）

    # ---------- 粒子
    def xs_of(self, y):
        """缝面 x 位置：flat = 常数；step = 在 y=Ly/2 处错开 ±step_h/2；curve = 正弦曲面。"""
        y = np.asarray(y, float)
        if self.seam_mode == "step":
            return self._xs0 + np.where(y > 0.5 * self.Ly, -0.5 * self.step_h, +0.5 * self.step_h)
        if self.seam_mode == "curve":
            return self._xs0 + self.amp * np.sin(2.0 * np.pi * self.waves * y / self.Ly)
        return np.full_like(y, self._xs0, dtype=float)

    def xs_slope(self, y):
        """dxs/dy（曲线的切向斜率，给 ghost 的切平面用）。"""
        y = np.asarray(y, float)
        if self.seam_mode != "curve":
            return np.zeros_like(y)
        return (self.amp * 2.0 * np.pi * self.waves / self.Ly
                * np.cos(2.0 * np.pi * self.waves * y / self.Ly))

    def phi(self, X):
        """到缝的有向距离 φ = x − xs(y)；粒子侧为负。"""
        X = np.asarray(X, float)
        return X[:, 0] - self.xs_of(X[:, 1])

    def first_active_2d(self):
        """每 (y,z) 列沿 x 的第一个活动格下标，形状 (ny,nz)。"""
        act = self.cell_active()
        return np.where(act.any(0), act.argmax(0), 0)

    def cell_active(self):
        """层级格是否在"层级侧"（x > xs(y)），形状 (nx,ny,nz)。"""
        cx = self.lo[0] + (np.arange(self.n[0]) + 0.5) * self.sl
        cy = self.lo[1] + (np.arange(self.n[1]) + 0.5) * self.sl
        xs_y = self.xs_of(cy)                       # (ny,)
        m = cx[:, None] > xs_y[None, :]             # (nx,ny)
        return np.repeat(m[:, :, None], self.n[2], 2)

    def ptilde_self(self):
        """粒子的扰动压 p̃ = p(ρ) − p_h(z)。"""
        return p_of(self.rho) - ph_ref(self.x[:, 2], self.Lz, self.gravity)

    def pair_lists(self, with_walls=False):
        n = len(self.x)
        if with_walls:
            g = self._wall_images()
            if g is None:
                X = self.x; Mm = self.m; Rr = self.rho; Uu = self.u; PP = p_of(self.rho)
            else:
                X = np.vstack([self.x, g[0]])
                Mm = np.concatenate([self.m, g[1]])
                Rr = np.concatenate([self.rho, g[2]])
                Uu = np.vstack([self.u, g[3]])
                PP = np.concatenate([self.ptilde_self(), g[4]])
            self._ext = (Mm, Rr, PP, Uu)
            if len(X) > len(self.hh):
                hhX = np.concatenate([self.hh, self._ghost_h])
            else:
                hhX = self.hh
            self._hh_ext = hhX
            jl, ps = core.csr(X, hhX)
            I = np.repeat(np.arange(len(X)), np.diff(ps))
            J = jl[: ps[-1]]
            keep = I < n
            I, J = I[keep], J[keep]
            d = X[I] - X[J]
            r = np.linalg.norm(d, axis=1) + 1e-12
            self.wall_image_mask = (J >= n)
            self._X, self._I, self._J = X, I, J
            return I, J, d, r
        jl, ps = core.csr(self.x, np.full(n, self.h))
        I = np.repeat(np.arange(n), np.diff(ps))
        J = jl[: ps[-1]]
        d = self.x[I] - self.x[J]
        r = np.linalg.norm(d, axis=1) + 1e-12
        self._ext = (self.m, self.rho, self.ptilde_self(), self.u)
        self.wall_image_mask = np.zeros(len(I), bool)
        self._X, self._I, self._J = self.x, I, J
        return I, J, d, r

    def drho(self, I, J, d):
        alpha_delta = getattr(self, 'delta', 0.1)
        n = len(self.x)
        M, R, PP, Uu = self._ext
        r = np.linalg.norm(d, axis=1) + 1e-12
        hij = self.hij(I, J)
        w = ((Uu[I] - Uu[J]) * d).sum(1)
        out = np.bincount(I, weights=M[J] * w * dW3(r, hij), minlength=n)
        psi = (M[J] / R[J]) * (R[J] - R[I]) * dW3(r, hij)
        out += np.bincount(I, weights=alpha_delta * self.h * C0 * psi, minlength=n)
        return out

    def accel(self, I, J, d, r, grav=False):
        """I/J/d/r 必须来自 pair_lists(with_walls=True)（含墙镜像）。

        I2（well-balanced）：压力用扰动压 p̃ = p − p_h(z)，重力用 (1 − ρ_h/ρ)g。
        静水态 p̃≡0、扰动重力≡0 → 平衡**按构造**成立，不依赖核截断（实测原来有 ~1 m/s² 漂移）。
        """
        n = len(self.x)
        M, R, PP, Uu = self._ext
        p2 = PP / R ** 2
        hij = self.hij(I, J)
        base = M[J] * (p2[I] + p2[J]) * dW3(r, hij) / r
        a = np.zeros((n, 3))
        for k in range(3):
            a[:, k] = -np.bincount(I, weights=base * d[:, k], minlength=n)
        if grav:
            rho_h = RHO0 * (1.0 + ph_ref(self.x[:, 2], self.Lz) / B_EOS) ** (1.0 / GAMMA)
            a[:, 2] -= GRAV * (1.0 - rho_h / np.maximum(self.rho, 1e-9))
        return a

    # ---------- 墙的镜像颗粒（缝面 x=xs 不是墙：那一侧由层级样本/光晕点承担）
    def _wall_images(self, band_k=2.0, max_apply=3):
        near = band_k * self.h
        walls = [(0, 0.0, +1), (1, 0.0, +1), (1, self.Ly, -1),
                 (2, 0.0, +1), (2, self.Lz, -1)]   # 缝面 x=xs **不是墙**
        pi = self.ptilde_self()
        mask = np.zeros(len(self.x), np.int64)
        for k, (ax, wall, sgn) in enumerate(walls):
            d = (self.x[:, ax] - wall) * sgn
            mask |= ((d > 0) & (d < near)).astype(np.int64) << k
        out = []
        for bits in range(1, 1 << len(walls)):
            if bin(bits).count("1") > max_apply:
                continue
            sel = (mask & bits) == bits
            if not sel.any():
                continue
            xg = self.x[sel].copy(); ug = self.u[sel].copy()
            for k, (ax, wall, sgn) in enumerate(walls):
                if bits >> k & 1:
                    xg[:, ax] = 2 * wall - xg[:, ax]
                    ug[:, ax] *= -1
            # 有符号外推：p_g = p_i + ρg(z_i − z_g)（顶墙在 zt 时不能用 |dz|，否则顶格被多压 10 m/s²）
            dz = self.x[sel, 2] - xg[:, 2]
            # 物理压外推后再换成扰动压（与粒子侧同一约定）
            pg_phys = p_of(self.rho[sel]) + (RHO0 * GRAV if self.gravity else 0.0) * dz
            pg = pg_phys - ph_ref(xg[:, 2], self.Lz, self.gravity)
            out.append((xg, self.m[sel], self.rho[sel], ug, pg, self.hh[sel]))
        X = np.concatenate([o[0] for o in out])
        key = np.round(X / 1e-9).astype(np.int64)
        _, uniq = np.unique(key, axis=0, return_index=True)
        self._ghost_h = np.concatenate([o[5] for o in out])[uniq]
        return (X[uniq], np.concatenate([o[1] for o in out])[uniq],
                np.concatenate([o[2] for o in out])[uniq],
                np.concatenate([o[3] for o in out])[uniq],
                np.concatenate([o[4] for o in out])[uniq])

    # ---------- S3b：缝带粒子 ← 层级侧稠密样本（x 面朝向）
    def hij(self, I, J):
        """h_ij = 0.5(h_i + h_j)；墙镜像用源粒子的 h。"""
        hh = getattr(self, "_hh_ext", None)
        if hh is None:
            return self.h
        return 0.5 * (hh[I] + hh[J])

    def _cell_wet_fraction(self):
        """每个格子被真实缝面切走的体积分数（几何解，不是斜坡）。

        缝面 x = xs(y)；格子 [x0, x0+Δ]×[y0, y0+Δ]。
        frac = (1/Δ²)∫_{y0}^{y0+Δ} clip(xs(y) − x0, 0, Δ) dy  —— Gauss 求积。
        """
        nx, ny, nz = self.n
        x0 = self.lo[0] + np.arange(nx) * self.sl
        yc = self.lo[1] + (np.arange(ny) + 0.5) * self.sl
        g, w = np.polynomial.legendre.leggauss(8)
        frac = np.zeros((nx, ny))
        for j in range(ny):
            ys = yc[j] + 0.5 * self.sl * g
            xs_ = self.xs_of(ys)
            ln = np.clip(xs_[None, :] - x0[:, None], 0.0, self.sl)    # (nx, nq)
            frac[:, j] = 0.5 * (ln * w[None, :]).sum(1) / self.sl
        return np.repeat(frac[:, :, None], nz, axis=2)

    def _seam_samples(self):
        """层级侧稠密样本（格心再细分到间距 s）。"""
        sub = max(int(round(self.sl / self.s)), 1)
        cx = self.lo[0] + (np.arange(self.n[0]) + 0.5) * self.sl
        cy = self.lo[1] + (np.arange(self.n[1]) + 0.5) * self.sl
        cz = self.lo[2] + (np.arange(self.n[2]) + 0.5) * self.sl
        C = np.stack(np.meshgrid(cx, cy, cz, indexing="ij"), -1).reshape(-1, 3)
        off = ((np.array([[i, j, k] for i in range(sub) for j in range(sub)
                          for k in range(sub)], float) + 0.5) / sub - 0.5) * self.sl
        C = (C[:, None, :] + off[None, :, :]).reshape(-1, 3)
        act_cell = self.cell_active().ravel()
        rho_c = self.rho_c.ravel()
        nact = int(act_cell.sum())
        if nact == 0:
            return C, np.zeros(0), np.zeros(0), np.zeros(0)
        if self.subcell == "ramp":
            # 一维湿分数（旧子格版）：按样本自身位置的 x 向偏移做斜坡
            wet = np.clip((C[:, 0] - self.xs_of(C[:, 1])) / (0.5 * self.s), 0.0, 1.0)
            cell = np.repeat(np.arange(len(rho_c)), len(off))
            ms = rho_c[cell] * (self.sl ** 3 / len(off)) * wet
        elif self.subcell == "cellfrac":
            # 真实格体积分数：把斜平面切走的那部分体积按几何算出来（不是斜坡近似）
            frac = self._cell_wet_fraction().ravel()
            cell = np.repeat(np.arange(len(rho_c)), len(off))
            ms = rho_c[cell] * (self.sl ** 3 / len(off)) * frac[cell]
        else:
            ms = np.repeat(rho_c * self.sl ** 3 / len(off) * act_cell, len(off))
        rs = np.repeat(rho_c, len(off))
        # 参考压按格心（展平顺序 (x,y,z)，z 变化最快）→ 再重复到样本
        ph_cell = np.tile(ph_ref(cz, self.Lz, self.gravity), self.n[0] * self.n[1])
        p2_cell = (p_of(rho_c) - ph_cell) / np.maximum(rho_c, 1e-9) ** 2
        p2s = np.repeat(p2_cell, len(off))
        return C, ms, rs, p2s

    def halo_force(self, a_std=None, mode=None):
        """S3b + γ：缝带粒子 ← 层级侧样本；反作用按 (y,z) 列聚合成缝面动量通量。

        γ（MLS 一阶矩校正）：标准 SPH 的单侧邻域有边界矩亏缺，汇总只有物理缝面压力的
        ~89%。对「自己的邻域 + 层级样本」合起来算 A_i = Σ (m_k/ρ_k) ∇W ⊗ (x_i−x_k)，
        乘 A_i^{-1} 后线性压力场被精确再现，汇总回到 p·A。
        """
        n = len(self.x)
        a = np.zeros_like(self.x)
        a_own_std = np.zeros_like(self.x)
        fcol = np.zeros((self.n[1], self.n[2]))
        band = np.where(self.phi(self.x) > -2.0 * self.h)[0]
        self.fcol = fcol
        if not len(band):
            return a
        M_, R_, PP_, Uu_ = self._ext
        p2 = PP_ / np.maximum(R_, 1e-9) ** 2
        X = self._X
        order = np.argsort(self._I, kind="stable")
        I_s, J_s = self._I[order], self._J[order]
        starts = np.searchsorted(I_s, np.arange(n + 1))
        C, ms, rs_, p2s = self._seam_samples()
        for i in band:
            xi = self.x[i]
            lo_, hi_ = starts[i], starts[i + 1]
            Jj = J_s[lo_:hi_]
            if len(Jj):
                xk = X[Jj]
                dvo = xi - xk
                r_o = np.linalg.norm(dvo, axis=1) + 1e-12
                g_o = (dW3(r_o, self.h) / r_o)[:, None] * dvo
                mo, ro = M_[Jj], R_[Jj]
                s_own = (mo * (p2[i] + p2[Jj]))[:, None] * g_o
                # 注意符号：dW/dr < 0，所以 Σ V ∇W ⊗ (x_i−x_k) 是负定的；
                # 标准 MLS 的梯度矩阵要取 A = −Σ V (x_i−x_k) ⊗ ∇W（正定）
                A = -((mo / ro)[:, None, None] * g_o[:, :, None]
                      * dvo[:, None, :]).sum(0)
            else:
                s_own = np.zeros((0, 3)); A = np.zeros((3, 3))
            dvs = xi - C
            rr = np.linalg.norm(dvs, axis=1)
            keep = rr < 2.0 * self.h
            if keep.any():
                rk = np.maximum(rr[keep], 1e-12)
                g_s = (dW3(rk, self.h) / rk)[:, None] * dvs[keep]
                s_samp = (ms[keep] * (p2[i] + p2s[keep]))[:, None] * g_s
                A += -((ms[keep] / rs_[keep])[:, None, None] * g_s[:, :, None]
                       * dvs[keep][:, None, :]).sum(0)
            else:
                s_samp = np.zeros((0, 3))
            try:
                Ainv = np.linalg.inv(A + 1e-12 * np.eye(3))
            except np.linalg.LinAlgError:
                Ainv = np.eye(3)
            sum_own = s_own.sum(0) if len(s_own) else np.zeros(3)
            sum_samp = s_samp.sum(0) if len(s_samp) else np.zeros(3)
            if mode == "samp":
                # 折中：只对**缺失半空间**做一阶矩校正，粒子侧不动（保留局部平衡）
                a[i] = -sum_samp @ Ainv
                a_samp_corr = -sum_samp @ Ainv
            elif a_std is not None:
                # γ 路径：校正后的总力 − 标准压力力
                a_tot_corr = -(sum_own + sum_samp) @ Ainv
                a_samp_corr = -sum_samp @ Ainv
            else:
                # 标准路径（v2.3 同族）：直接用缺失半空间的求和，不做矩校正
                a_tot_corr = sum_own + sum_samp
                a_samp_corr = -sum_samp
            # 光晕力 = 校正后的总压力力 − 标准 SPH 压力力（调用方再加标准值，得到校正后的总力）
            if mode == "samp":
                pass
            elif a_std is not None:
                a[i] = a_tot_corr - a_std[i]
            else:
                a[i] = a_samp_corr
            a_own_std[i] = a_samp_corr
            j = int(np.clip(int(xi[1] / self.sl), 0, self.n[1] - 1))
            k = int(np.clip(int(xi[2] / self.sl), 0, self.n[2] - 1))
            fcol[j, k] += self.m[i] * a_samp_corr[0]
        self.a_own_corr = a_own_std
        return a

    # ---------- 对照用：跨缝 ghost（标准做法，**不是**本文算法）
    def gf_force(self):
        """ghost-fluid 式双向边界 —— 只作对照。

        缝带粒子关于缝面镜像出一层 ghost，状态取层级**第一、二活动格的线性外推**：
            x_g = 2·xs(y) − x_i,  ρ_g(x_g), p_g(x_g) 由缝面剖面按深度给
        （只用第一格的分片常数值会抹掉缝附近的梯度，那不是公平基线）
        ghost 只进入**力**，不进入连续性密度（否则与密度通量双重修正）。
        反作用按 (y,z) 列聚合成缝面动量通量，走与光晕点相同的 D2 通道——所以这个
        对照的动量也是按构造守恒的，不能拿"它不守恒"来贬低它。
        """
        n = len(self.x)
        a = np.zeros((n, 3))
        self.fcol = np.zeros((self.n[1], self.n[2]))
        band = np.where(self.phi(self.x) > -2.0 * self.h)[0]
        if not len(band):
            return a
        ny, nz = self.n[1], self.n[2]
        # 缝面剖面：用第一、第二活动格**线性外推**到缝面，再按 ghost 的深度取值。
        # 只取格心值（分片常数）会把缝附近的梯度抹掉——这是"最公平"要修的地方。
        act = self.cell_active()                                  # (nx,ny,nz)
        ix0 = np.where(act.any(0), act.argmax(0), 0)              # (ny,nz) 首个活动格
        ix1 = np.minimum(ix0 + 1, self.n[0] - 1)
        jj = np.clip((self.x[band, 1] / self.sl).astype(int), 0, ny - 1)
        kk = np.clip((self.x[band, 2] / self.sl).astype(int), 0, nz - 1)
        i0, i1 = ix0[jj, kk], ix1[jj, kk]
        rho0, rho1 = self.rho_c[i0, jj, kk], self.rho_c[i1, jj, kk]
        p0, p1 = p_of(rho0), p_of(rho1)
        yb = self.x[band, 1]
        xs_b = self.xs_of(yb)
        slope = self.xs_slope(yb)                                 # dxs/dy（曲线才有）
        nrm = np.sqrt(1.0 + slope ** 2)
        phi_b = self.x[band, 0] - xs_b
        d_b = phi_b / nrm                                         # 到缝的有向距离
        x0 = self.lo[0] + (i0 + 0.5) * self.sl                    # 第一活动格格心
        slope_p = (p1 - p0) / self.sl
        slope_r = (rho1 - rho0) / self.sl
        # ghost = 关于**局部切平面**的镜像（曲线缝上平面近似在这里，光晕点没有这一步）
        Xg = self.x[band].copy()
        Xg[:, 0] = self.x[band, 0] - 2.0 * d_b / nrm
        Xg[:, 1] = yb + 2.0 * d_b * slope / nrm
        depth = np.maximum(Xg[:, 0] - x0, 0.0)                     # 只在第一格之外做线性，不外推
        p_g = np.maximum(p0 + slope_p * depth, 0.0)
        rho_g = np.maximum(rho0 + slope_r * depth, 1e-3)
        Mg = rho_g * self.s ** 3                                   # ghost 体积取一个粒子体积
        p2g = (p_g - ph_ref(Xg[:, 2], self.Lz, self.gravity)) / rho_g ** 2
        p2i = self.ptilde_self() / np.maximum(self.rho, 1e-9) ** 2
        hhg = self.hh[band]
        # ghost 层同样要被盒子墙镜像一次（否则靠近 y/z 墙的缝带粒子会在切向留下伪力）
        walls = [(1, 0.0, +1), (1, self.Ly, -1), (2, 0.0, +1), (2, self.Lz, -1)]
        mask = np.zeros(len(Xg), np.int64)
        for k_, (ax, wall, sgn) in enumerate(walls):
            dd = (Xg[:, ax] - wall) * sgn
            mask |= ((dd > 0) & (dd < 2.0 * self.h)).astype(np.int64) << k_
        Xl, Ml, Pl, Hl = [Xg], [Mg], [p2g], [hhg]
        for bits in range(1, 16):
            if bin(bits).count("1") > 2:
                continue
            sel = (mask & bits) == bits
            if not sel.any():
                continue
            Xw = Xg[sel].copy()
            for k_, (ax, wall, sgn) in enumerate(walls):
                if bits >> k_ & 1:
                    Xw[:, ax] = 2 * wall - Xw[:, ax]
            Xl.append(Xw); Ml.append(Mg[sel]); Pl.append(p2g[sel]); Hl.append(hhg[sel])
        Xg = np.vstack(Xl); Mg = np.concatenate(Ml); p2g = np.concatenate(Pl)
        hhg = np.concatenate(Hl)
        for i in band:
            d = self.x[i] - Xg
            r = np.linalg.norm(d, axis=1) + 1e-12
            keep = r < 2.0 * self.h
            if not keep.any():
                continue
            rk, dk = r[keep], d[keep]
            hij = 0.5 * (self.hh[i] + hhg[keep])
            coef = Mg[keep] * (p2i[i] + p2g[keep]) * dW3(rk, hij) / rk
            ai = -np.array([(coef * dk[:, k]).sum() for k in range(3)])
            a[i] = ai
            j = int(np.clip(self.x[i, 1] / self.sl, 0, ny - 1))
            k = int(np.clip(self.x[i, 2] / self.sl, 0, nz - 1))
            self.fcol[j, k] += self.m[i] * ai[0]
        return a

    def first_active(self):
        """每 (y) 行第一个 active 的 x 格索引；无则 = n[0]。"""
        act = self.cell_active()                     # (nx,ny,nz)
        out = np.full(self.n[1], self.n[0], int)
        for j in range(self.n[1]):
            anyz = act[:, j, :].any(1)
            idx = np.where(anyz)[0]
            if len(idx):
                out[j] = idx[0]
        return out

    def seam_state(self):
        sel = (self.x[:, 0] > self.xs_of(self.x[:, 1]) - 2.0 * self.h)
        ny, nz = self.n[1], self.n[2]
        M = np.zeros((ny, nz)); MR = np.zeros((ny, nz)); MU = np.zeros((ny, nz))
        if sel.any():
            j = np.clip((self.x[sel, 1] / self.sl).astype(int), 0, ny - 1)
            k = np.clip((self.x[sel, 2] / self.sl).astype(int), 0, nz - 1)
            np.add.at(M, (j, k), self.m[sel])
            np.add.at(MR, (j, k), self.m[sel] * self.rho[sel])
            np.add.at(MU, (j, k), self.m[sel] * self.u[sel, 0])
        ok = M > 0
        return (np.where(ok, MR / np.maximum(M, 1e-30), RHO0),
                np.where(ok, MU / np.maximum(M, 1e-30), 0.0))

    # ---------- 层级：内部 HLL；缝面 x = xs 是开面（质量通量由 Fm 给，压力不给）
    def level_step(self, fm_seam=None, mom_seam=None):
        U = np.empty(tuple(self.n) + (4,))
        U[..., 0] = self.rho_c
        U[..., 1:] = self.mom_c
        P = np.pad(U, ((1, 1), (1, 1), (1, 1), (0, 0)), mode="edge")
        # 反射 padding：只有真墙（y、z、x 远侧）
        P[:, 0, ..., 2] *= -1
        P[:, -1, ..., 2] *= -1
        P[:, :, 0, ..., 3] *= -1
        P[:, :, -1, ..., 3] *= -1
        r = P[..., 0]
        u = P[..., 1:] / r[..., None]
        zc = self.lo[2] + (np.arange(self.n[2]) + 0.5) * self.sl
        zp = np.concatenate([[zc[0]], zc, [zc[-1]]])
        ph_p = RHO0 * GRAV * np.maximum(self.Lz - zp, 0.0) if self.gravity else np.zeros_like(zp)
        ph_c = RHO0 * GRAV * np.maximum(self.Lz - zc, 0.0) if self.gravity else np.zeros_like(zc)
        p = p_of(r) - ph_p.reshape(1, 1, -1)
        Fx = np.empty_like(P); Fy = np.empty_like(P); Fz = np.empty_like(P)
        Fx[..., 0] = r * u[..., 0]; Fx[..., 1] = r * u[..., 0] ** 2 + p
        Fx[..., 2] = r * u[..., 0] * u[..., 1]; Fx[..., 3] = r * u[..., 0] * u[..., 2]
        Fy[..., 0] = r * u[..., 1]; Fy[..., 1] = r * u[..., 1] * u[..., 0]
        Fy[..., 2] = r * u[..., 1] ** 2 + p; Fy[..., 3] = r * u[..., 1] * u[..., 2]
        Fz[..., 0] = r * u[..., 2]; Fz[..., 1] = r * u[..., 2] * u[..., 0]
        Fz[..., 2] = r * u[..., 2] * u[..., 1]; Fz[..., 3] = r * u[..., 2] ** 2 + p

        def hll(UU, FF):
            UL, UR = UU[:-1], UU[1:]
            FL, FR = FF[:-1], FF[1:]
            rL, rR = UL[..., 0], UR[..., 0]
            uL, uR = UL[..., 1] / rL, UR[..., 1] / rR
            cL, cR = c_of(rL), c_of(rR)
            SL = np.minimum(uL - cL, uR - cR)
            SR = np.maximum(uL + cL, uR + cR)
            return (SR[..., None] * FL - SL[..., None] * FR
                    + (SL * SR)[..., None] * (UR - UL)) / (SR - SL)[..., None]

        Fxh = hll(P, Fx)[:, 1:-1, 1:-1]
        Fyh = np.swapaxes(hll(np.swapaxes(P, 0, 1), np.swapaxes(Fy, 0, 1)), 0, 1)[1:-1, :, 1:-1]
        Fzh = np.swapaxes(hll(np.swapaxes(P, 0, 2), np.swapaxes(Fz, 0, 2)), 0, 2)[1:-1, 1:-1, :]
        # 缝面通量放在**每列第一个活动格**的左面（阶梯/曲面缝必须这样；平面退化为 index 0）
        ia_l = self.first_active_2d()                     # (ny,nz)
        jg = np.arange(self.n[1])[:, None]                # (ny,1)
        kg = np.arange(self.n[2])[None, :]                # (1,nz)
        Fxh[ia_l, jg, kg, :] = 0.0
        if fm_seam is not None:
            # D2：缝面传质量（HLL）+ 动量（= 光晕按列聚合的合力，即缝面动量通量）
            Fxh[ia_l, jg, kg, 0] = fm_seam
            if mom_seam is not None:
                Fxh[ia_l, jg, kg, 1] = -mom_seam / self.sl ** 2   # 粒子受到的合力 → 层级的面通量
        # 远侧 x 墙：质量 0，法向动量 = p
        Fxh[-1, :, :, 0] = 0.0
        pt_last = p_of(self.rho_c[-1]) - ph_c
        Fxh[-1, :, :, 1] = pt_last
        Fxh[-1, :, :, 2:] = 0.0
        # 层级墙的冲量（审计用；墙压是外力）
        imp = np.zeros(3)
        imp[0] -= float(pt_last.sum()) * self.sl ** 2 * self.dt   # +x 墙的反作用指向 −x
        pt_c = p_of(self.rho_c) - ph_c.reshape(1, 1, -1)
        # y/z 墙
        Fyh[:, 0, :, 0] = 0.0; Fyh[:, -1, :, 0] = 0.0
        pt_c = p_of(self.rho_c) - ph_c.reshape(1, 1, -1)
        Fyh[:, 0, :, 2] = pt_c[:, 0]; Fyh[:, -1, :, 2] = pt_c[:, -1]
        imp[1] += float((pt_c[:, 0].sum() - pt_c[:, -1].sum())) * self.sl ** 2 * self.dt
        Fyh[:, 0, :, 1] = 0.0; Fyh[:, 0, :, 3] = 0.0
        Fyh[:, -1, :, 1] = 0.0; Fyh[:, -1, :, 3] = 0.0
        Fzh[:, :, 0, 0] = 0.0; Fzh[:, :, 0, 3] = pt_c[:, :, 0]
        imp[2] += float((pt_c[:, :, 0].sum() - pt_c[:, :, -1].sum())) * self.sl ** 2 * self.dt
        Fzh[:, :, 0, 1] = 0.0; Fzh[:, :, 0, 2] = 0.0
        Fzh[:, :, -1, 0] = 0.0; Fzh[:, :, -1, 3] = pt_c[:, :, -1]
        Fzh[:, :, -1, 1] = 0.0; Fzh[:, :, -1, 2] = 0.0

        self.imp_wall_level = imp
        dU = np.zeros_like(U)
        dU -= (self.dt / self.sl) * (Fxh[1:] - Fxh[:-1])
        dU -= (self.dt / self.sl) * (Fyh[:, 1:] - Fyh[:, :-1])
        dU -= (self.dt / self.sl) * (Fzh[:, :, 1:] - Fzh[:, :, :-1])
        # 阶梯缝：非 active 格当固体（不进 flux 更新，保持 ρ0、动量 0）
        act = self.cell_active()
        dU[~act] = 0.0
        self.rho_c += dU[..., 0]
        self.mom_c += dU[..., 1:]
        self.rho_c[~act] = RHO0
        self.mom_c[~act] = 0.0
        # 扰动形式的重力源（与 p̃ 配套）：(ρ − ρ_h) g
        if self.gravity:
            self.mom_c[..., 2] -= (self.rho_c - self.rho_h.reshape(1, 1, -1)) * GRAV * self.dt

    # ---------- 一步
    def _seam_mass_flux(self, rho_p, u_p, rc, uc):
        """缝面质量通量。三种格式，用来判断"那 10 个点"是不是通量扩散造成的。

        hll    —— 现在用的（一阶 HLL，质量通量把接触波也抹平）
        hllc   —— 接触波分辨率更高的 HLLC，质量通量只在星区取对应分支
        upwind —— 纯迎风（最小耗散，只作上界参考；可能不稳）

        方向约定：粒子在左（L）、层级在右（R）。
        """
        cl, cp = c_of(rc), c_of(rho_p)
        SL = np.minimum(uc - cl, u_p - cp)
        SR = np.maximum(uc + cl, u_p + cp)
        FL = rho_p * u_p
        FR = rc * uc
        if self.seam_flux == "upwind":
            return np.where(u_p > 0.0, FL, FR)
        if self.seam_flux != "hllc":
            # 一阶 HLL：耗散项必须是 (U_R − U_L) = (rc − rho_p)（见 §7.20 的符号坑）
            return (SR * FR - SL * FL
                    + SL * SR * (rc - rho_p)) / np.maximum(SR - SL, 1e-12)
        # HLLC：星区速度与两侧星区密度
        pp, pc = p_of(rho_p), p_of(rc)
        num = pc - pp + rho_p * u_p * (SL - u_p) - rc * uc * (SR - uc)
        den = rho_p * (SL - u_p) - rc * (SR - uc)
        Sst = np.where(np.abs(den) > 1e-12, num / np.where(np.abs(den) > 1e-12, den, 1.0), 0.0)
        dL = np.where(np.abs(SL - Sst) > 1e-12, SL - Sst, 1e-12)
        dR = np.where(np.abs(SR - Sst) > 1e-12, SR - Sst, 1e-12)
        FsL = FL + SL * (rho_p * (SL - u_p) / dL - rho_p)
        FsR = FR + SR * (rc * (SR - uc) / dR - rc)
        return np.where(SL >= 0.0, FL, np.where(SR <= 0.0, FR,
                        np.where(Sst >= 0.0, FsL, FsR)))

    def step(self):
        c_max = float(c_of(self.rho_c).max())
        umax = float(np.abs(self.mom_c / self.rho_c[..., None]).max())
        self.dt = min(0.25 * self.h / C0, 0.3 * self.sl / max(c_max + umax, 1e-9))
        rho_p, u_p = self.seam_state()
        ia = self.first_active_2d()                     # (ny,nz)：每列第一个活动格
        jj = np.arange(self.n[1])[:, None]
        kk = np.arange(self.n[2])[None, :]
        rc = self.rho_c[ia, jj, kk]
        uc = self.mom_c[ia, jj, kk, 0] / np.maximum(rc, 1e-9)
        # 注意方向：这里**粒子在左**（x<xs）、层级在右，所以通量按 L=粒子 / R=层级组装。
        Fm = self._seam_mass_flux(rho_p, u_p, rc, uc)
        # 诊断：缝上压力
        # 缝上压力：两侧都用**物理压力**比较（level 第一列 vs 粒子侧缝带）
        self.p_seam = p_of(self.rho_c[ia, jj, kk])   # 诊断报**物理压**（每列第一个活动格）
        self.p_side = p_of(rho_p)
        I, J, d, r = self.pair_lists(with_walls=True)
        self.rho += self.drho(I, J, d) * self.dt
        a_sp = self.accel(I, J, d, r)
        if self.all_particle:
            a = a_sp
            self.fcol = np.zeros((self.n[1], self.n[2]))
        elif self.coupling == "gf":
            a = a_sp + self.gf_force()     # 对照：ghost-fluid 式双向边界
        elif self.halo:
            if self.mls_mode == "full":
                a = a_sp + self.halo_force(a_sp)
            elif self.mls_mode == "samp":
                a = a_sp + self.halo_force(a_sp, mode="samp")
            else:
                a = a_sp + self.halo_force()
        else:
            a = a_sp                      # 消融对照：不补全、缝面当墙
            self.fcol = np.zeros((self.n[1], self.n[2]))
        if self.gravity:
            # I2：well-balanced 扰动重力 (1 − ρ_h/ρ)g（直接减 g 会绕过平衡，实测漂移回升到 1.7 m/s）
            rho_h = RHO0 * (1.0 + ph_ref(self.x[:, 2], self.Lz) / B_EOS) ** (1.0 / GAMMA)
            a[:, 2] -= GRAV * (1.0 - rho_h / np.maximum(self.rho, 1e-9))
        self.u += a * self.dt
        self.x += self.u * self.dt
        if (not self.halo and self.coupling != "bc") or self.all_particle:
            Fm = np.zeros_like(Fm)        # 消融对照 / 基线：缝面不参与
        if not self.all_particle:
            self.level_step(Fm, mom_seam=(getattr(self, 'fcol', None)
                                          if (self.halo and self.coupling in ("halo", "gf"))
                                          else None))
        if hasattr(self, "imp_wall_level"):
            self.imp_level_wall += self.imp_wall_level
        # 唯一的质量交换通道：缝面 HLL 通量（+x 进层级 → 粒子侧欠质量）
        self.dbuf -= float(Fm.sum()) * self.sl ** 2 * self.dt
        # 缝面把动量也给缓冲（与质量同一个通道；这是 D2 的核心：动量由光晕侧定义）
        uc0 = self.mom_c[0] / np.maximum(self.rho_c[0], 1e-9)[..., None]
        self.pbuf -= np.einsum('jk,jkc->c', Fm, uc0) * self.sl ** 2 * self.dt
        # 越缝的颗粒：删掉，质量退回缓冲（避免与上面的通量双重记账）
        cross = (self.phi(self.x) > 0.0) if not self.all_particle else np.zeros(len(self.x), bool)
        if cross.any():
            self.dbuf += float(self.m[cross].sum())
            self.pbuf += (self.m[cross, None] * self.u[cross]).sum(0)   # 越缝颗粒的动量必须退回账上
            self.n_cross += int(cross.sum())
            keep = ~cross
            self.x, self.m, self.u, self.rho = (self.x[keep], self.m[keep],
                                                self.u[keep], self.rho[keep])
            self.hh = self.hh[keep]
        if self.gravity:
            # 粒子侧：全重力；层级侧：**扰动源** (ρ_c − ρ_h)g（p̃ 形式，实际施加的就是这个）
            self.imp_grav[2] -= GRAV * (float(self.m.sum())
                                        + float((self.rho_c - self.rho_h.reshape(1, 1, -1)).sum())
                                        * self.sl ** 3) * self.dt
        self.t += self.dt
        self._walls()
        self._settle()

    def _walls(self):
        for ax, hi in ((1, self.Ly), (2, self.Lz)):
            out = self.x[:, ax] < 0
            self.imp_wall[ax] -= 2 * float((self.m[out] * self.u[out, ax]).sum())
            self.x[out, ax] = -self.x[out, ax]; self.u[out, ax] *= -1
            out = self.x[:, ax] > hi
            self.imp_wall[ax] -= 2 * float((self.m[out] * self.u[out, ax]).sum())
            self.x[out, ax] = 2 * hi - self.x[out, ax]; self.u[out, ax] *= -1
        out = self.x[:, 0] < 0
        self.imp_wall[0] -= 2 * float((self.m[out] * self.u[out, 0]).sum())
        self.x[out, 0] = -self.x[out, 0]; self.u[out, 0] *= -1

    def _settle(self):
        """把 dbuf 结算成粒子：>0 生成（贴缝面、带层级第一列速度），<0 吸收（离缝面最近）。"""
        m_p = RHO0 * self.s ** 3
        guard = 0
        while self.dbuf >= m_p and guard < 500:
            guard += 1
            if not self._spawn_one():
                break
        while self.dbuf <= -m_p and len(self.x) and guard < 1000:
            guard += 1
            if not self._absorb_one():
                break

    def _spawn_one(self):
        """在最贴缝面的空格上生成一颗（格点对齐，避免堆在一起）。"""
        m_p = RHO0 * self.s ** 3
        ny = int(round(self.Ly / self.s)); nz = int(round(self.Lz / self.s))
        nx = int(np.floor((self.xs + self.amp) / self.s)) + 1
        # 每 y 行允许的最大粒子列：**必须严格在缝的粒子侧**（(ii+0.5)s < xs(y)），
        # 否则会生成在缝外、下一步立刻越缝 → 反复生成/吸收的空转
        yrow = (np.arange(ny) + 0.5) * self.s
        nxmax = np.clip(np.floor(self.xs_of(yrow) / self.s - 0.5).astype(int), 0, nx - 1)
        if len(self.x):
            i = np.rint(self.x[:, 0] / self.s - 0.5).astype(int)
            j = np.rint(self.x[:, 1] / self.s - 0.5).astype(int)
            k = np.rint(self.x[:, 2] / self.s - 0.5).astype(int)
            ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny) & (k >= 0) & (k < nz)
        else:
            ok = np.zeros(0, bool); i = j = k = np.zeros(0, int)
        occ = np.zeros((max(nx, 1), ny, nz), bool)
        if ok.any():
            occ[i[ok], j[ok], k[ok]] = True
        cand = None
        for ii in range(nx - 1, -1, -1):          # 从贴缝面的一列往外找
            free = np.argwhere(~occ[ii])
            if len(free):
                free = free[ii <= nxmax[free[:, 0]]]   # 只允许在缝面粒子侧
                if len(free):
                    cand = (ii, int(free[0, 0]), int(free[0, 1]))
                    break
        if cand is None:
            return False
        ii, jj, kk = cand
        pos = np.array([(ii + 0.5) * self.s, (jj + 0.5) * self.s, (kk + 0.5) * self.s])
        jc = min(int(jj * self.s / self.sl), self.n[1] - 1)
        kc = min(int(kk * self.s / self.sl), self.n[2] - 1)
        ic = int(self.first_active_2d()[jc, kc])
        uu = self.mom_c[ic, jc, kc] / max(float(self.rho_c[ic, jc, kc]), 1e-9)
        rc = float(self.rho_c[ic, jc, kc])
        # 新粒子的动量从缓冲账上取（否则凭空造动量 → 正反馈爆炸）
        if self.dbuf > 1e-30:
            uu = self.pbuf / max(self.dbuf, 1e-30)
        self.pbuf = self.pbuf - m_p * uu
        self.x = np.vstack([self.x, pos])
        self.m = np.append(self.m, m_p)
        self.u = np.vstack([self.u, uu[None, :]])
        self.rho = np.append(self.rho, rc)
        self.hh = np.append(self.hh, 2.0 * self.h)   # 缝面附近 = 粗档（与初始化一致）
        self.dbuf -= m_p
        self.n_spawn += 1
        return True

    def _absorb_one(self):
        if not len(self.x):
            return False
        i = int(np.argmax(self.phi(self.x)))      # 离缝面最近的那颗
        self.dbuf += float(self.m[i])
        self.pbuf = self.pbuf + self.m[i] * self.u[i]
        self.x = np.delete(self.x, i, 0); self.m = np.delete(self.m, i)
        self.u = np.delete(self.u, i, 0); self.rho = np.delete(self.rho, i)
        self.hh = np.delete(self.hh, i)
        self.n_absorb += 1
        return True

    def p_level_peak(self):
        """层级里的压力峰值（Pa）。"""
        return float(p_of(self.rho_c).max())

    def probe_p(self, xp=0.15):
        """在 x=xp 处取压力（粒子取邻域平均；层级取该列平均）。"""
        if self.all_particle:
            sel = np.abs(self.x[:, 0] - xp) < 1.0 * self.s
            if not sel.any():
                return float("nan")
            return float(p_of(self.rho[sel]).mean())
        i = int(np.clip((xp - self.lo[0]) / self.sl, 0, self.n[0] - 1))
        return float(p_of(self.rho_c[i]).mean())

    def mass(self):
        return float(self.m.sum() + self.rho_c.sum() * self.sl ** 3 + self.dbuf)

    def momentum(self):
        """总动量：粒子 + 层级 + 缓冲（kg·m/s）。"""
        P = np.zeros(3)
        if len(self.x):
            P += (self.m[:, None] * self.u).sum(0)
        P += self.mom_c.sum((0, 1, 2)) * self.sl ** 3
        P += self.pbuf
        return P

    def audit(self, P0):
        """P − P0 应等于外力冲量（重力 + 墙）。返回残差（N·s）。"""
        return float(np.abs(self.momentum() - P0 - self.imp_grav - self.imp_wall).max())

    # ---------- 正式度量（论文 Table 1 的口径）
    def seam_metrics(self):
        """缝上连续性，定义如下（必须写进论文，否则数字不可比）：

        对每个缝面 f = (y,z) 面，取两侧"湿"状态（p > p_min = 1 Pa）：
            δp_f = |p_L − p_P| / (0.5(p_L + p_P))          ← 相对差，无量纲
            δρ_f 同理
        E_L1 = Σ_f δ_f·A_f / Σ_f A_f        （面积加权平均，A_f = sl²）
        E_inf = max_f δ_f                   （最坏面）
        只统计两侧都湿的面；干面（p < 1 Pa）不计入，但**计数并报告**，不许藏。
        """
        p_p, p_l = self.p_side, self.p_seam
        rho_p, _ = self.seam_state()
        wet = (p_p > 1.0) & (p_l > 1.0)
        n_wet = int(wet.sum())
        n_tot = int(wet.size)
        out = dict(n_wet=n_wet, n_tot=n_tot)
        if n_wet:
            pm = 0.5 * (p_p + p_l)
            dp = np.where(wet, np.abs(p_l - p_p) / np.maximum(pm, 1e-9), 0.0)
            out["p_L1"] = float(dp.sum() / max(n_wet, 1))
            out["p_inf"] = float(dp.max())
            rm = 0.5 * (rho_p + self.rho_c[0])
            dr = np.where(wet, np.abs(self.rho_c[0] - rho_p) / np.maximum(rm, 1e-9), 0.0)
            out["r_L1"] = float(dr.sum() / max(n_wet, 1))
            # 压力指标按静水柱尺度归一（F1 定的口径）：|Δp|/(ρ0 g H)
            dP = np.where(wet, np.abs(p_l - p_p), 0.0)
            out["p_H"] = float(dP.sum() / max(n_wet, 1)) / (RHO0 * GRAV * self.Lz)
        else:
            out["p_L1"] = out["p_inf"] = out["r_L1"] = out["p_H"] = float("nan")
        return out

    def p_side_at_face(self):
        """把粒子侧压力插值到缝面的 (y,z) 点上（线性拟合 p(z)），与层级边缘格**同点**比较。

        不插值的话，两侧 z 位置差 sl/4≈0.01 m，静压下就是 ~98 Pa ≈ 5%·ρ0gH 的假差。
        """
        ny, nz = self.n[1], self.n[2]
        zc = self.lo[2] + (np.arange(nz) + 0.5) * self.sl
        yc = self.lo[1] + (np.arange(ny) + 0.5) * self.sl
        out = np.full((ny, nz), np.nan)
        band = (self.phi(self.x) > -2.0 * self.h)
        if not band.any():
            return out
        xb, pb = self.x[band], p_of(self.rho[band])
        sel = np.where(band)[0]
        for j in range(ny):
            for k in range(nz):
                m = (np.abs(xb[:, 1] - yc[j]) < 0.5 * self.sl) & \
                    (np.abs(xb[:, 2] - zc[k]) < 0.75 * self.h)
                if m.sum() >= 2 and np.ptp(xb[m, 2]) > 1e-9:
                    A = np.stack([xb[m, 2], np.ones(m.sum())], 1)
                    coef, *_ = np.linalg.lstsq(A, pb[m], rcond=None)
                    out[j, k] = coef[0] * zc[k] + coef[1]
                elif m.sum() >= 1:
                    out[j, k] = float(pb[m].mean())
        return out

    def seam_metrics_interp(self):
        """同点比较版：层级边缘格 p vs 粒子侧插值到该点的 p。"""
        p_l = self.p_seam
        p_p = self.p_side_at_face()
        ok = np.isfinite(p_p) & (p_l > 1.0) & (p_p > 1.0)
        nw = int(ok.sum())
        if not nw:
            return dict(n_wet=0, p_L1=float("nan"), p_inf=float("nan"), p_H=float("nan"))
        dp = np.abs(p_l - p_p)[ok]
        rel = dp / (0.5 * (p_l + p_p))[ok]
        return dict(n_wet=nw, n_tot=int(p_l.size),
                    p_L1=float(rel.mean()), p_inf=float(rel.max()),
                    p_H=float(dp.mean() / (RHO0 * GRAV * self.Lz)))

    def seam_err(self):
        """缝上压力相对差（只统计两侧都有值的面）。"""
        ok = (self.p_side > 1.0) & (self.p_seam > 1.0)
        if not ok.any():
            return 0.0
        return float(np.mean(np.abs(self.p_seam[ok] - self.p_side[ok])
                             / np.maximum(self.p_side[ok], 1e-9)))


def run(u0=0.0, steps=200, tag="", gravity=True, pulse=0.0, **kw):
    S = SeamSide(u0=u0, gravity=gravity, pulse=pulse, **kw)
    m0 = S.mass()
    P0 = S.momentum()
    p_seam_hist = []
    met_hist = []
    print(f"[{tag}] 粒子 {len(S.x)}  层级 {tuple(int(v) for v in S.n)}  "
          f"缝面 x={S.xs:.3f}  s={S.s} sl={S.sl} dt={S.dt:.2e}")
    for _ in range(steps):
        S.step()
        p_seam_hist.append(float(S.p_seam.max()))
        met_hist.append((S.t, S.seam_metrics()))
    u = S.u
    print(f"    末态：粒子 {len(S.x)}  越缝 {S.n_cross}  新生 {S.n_spawn}  "
          f"质量 {m0:.6f}→{S.mass():.6f}（漂移 {abs(S.mass()-m0):.2e}）")
    print(f"    |u|max={np.abs(u).max():.3e}  缝上压力相对差={S.seam_err()*100:.2f}%  "
          f"动量残差={S.audit(P0):.2e} N·s")
    if met_hist:
        t_end = met_hist[-1][0]
        win = [m for (t, m) in met_hist if t >= 0.8 * t_end and not np.isnan(m.get("p_L1", np.nan))]
        if win:
            import numpy as _np
            print(f"    稳态窗口(后20%)：p_L1={_np.mean([m['p_L1'] for m in win])*100:.2f}%  "
                  f"p_inf={_np.max([m['p_inf'] for m in win])*100:.2f}%  "
                  f"ρ_L1={_np.mean([m['r_L1'] for m in win])*100:.2f}%  "
                  f"|Δp|/(ρ0gH)={_np.mean([m['p_H'] for m in win])*100:.2f}%  "
                  f"湿面 {win[-1]['n_wet']}/{win[-1]['n_tot']}")
    if p_seam_hist:
        print(f"    层级第一列压力：初 {p_seam_hist[0]:.1f} → 峰 {max(p_seam_hist):.1f} Pa  "
              f"越缝 {S.n_cross} 生成 {S.n_spawn} 吸收 {S.n_absorb} 缓冲 {S.dbuf:+.2e} kg")
    return S


if __name__ == "__main__":
    print("=" * 78)
    print("R1：竖直内部缝面（左粒子 / 右层级）")
    run(u0=0.0, steps=100, tag="A1 均匀静水（无重力）", gravity=False)
    run(u0=0.0, steps=300, tag="A2 压力波穿缝（p≈1.2 kPa）", gravity=False, pulse=1.2e-3)
    run(u0=0.0, steps=300, tag="A2b 强脉冲（p≈4.7 kPa）", gravity=False, pulse=5e-3)
    run(u0=0.0, steps=100, tag="A3 静水+重力（信息项：SPH 静水平衡本身是近似的）", gravity=True)
    print("=" * 78)
