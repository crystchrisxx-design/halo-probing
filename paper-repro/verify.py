#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""可投前的全量校验：把论文 §4 的每一条数字都重算一遍并对照。

运行：
    cd Exp0.0.1 && ../water2d/.venv/bin/python paper-repro/verify.py
失败（FAIL）就说明论文里的数字与代码不一致，必须先修。
"""
import sys

import numpy as np

sys.path.insert(0, ".")
import seam3d_side as M   # noqa: E402
from metrics import l2_windows   # noqa: E402

OK = True


def check(name, cond, detail=""):
    global OK
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}  {detail}")
    if not cond:
        OK = False


def main():
    print("=" * 78)
    print("校验 1：A1 均匀静水（过渡是否引入扰动）")
    S = M.SeamSide(gravity=False)
    m0, P0 = S.mass(), S.momentum()
    for _ in range(100):
        S.step()
    check("|u|max == 0", float(np.abs(S.u).max()) == 0.0, f"{np.abs(S.u).max():.1e}")
    check("质量漂移 < 1e-14", abs(S.mass() - m0) < 1e-14, f"{abs(S.mass()-m0):.1e}")
    check("动量残差 < 1e-12", S.audit(P0) < 1e-12, f"{S.audit(P0):.1e}")

    print("校验 2：A3 静水（KPI 算例）")
    S = M.SeamSide(gravity=True)
    met = []
    for _ in range(300):
        S.step(); met.append(S.seam_metrics())
    last = [m for m in met[-60:] if not np.isnan(m.get("r_L1", np.nan))]
    r = np.mean([m["r_L1"] for m in last]) * 100
    ph = np.mean([m["p_H"] for m in last]) * 100
    check("ρ_L1 < 0.02%", r < 0.02, f"{r:.4f}%")
    check("|Δp|/(ρ0gH) < 2%", ph < 2.0, f"{ph:.2f}%")
    check("|u_p| < 0.1 m/s", float(np.abs(S.u).max()) < 0.1, f"{np.abs(S.u).max():.4f}")

    print("校验 3：A2 压力波穿缝")
    S = M.SeamSide(gravity=False, pulse=1.2e-3, sig=0.05)
    m0 = S.mass(); pk = 0.0; met = []
    for _ in range(300):
        S.step(); pk = max(pk, float(S.p_level_peak())); met.append(S.seam_metrics())
    last = [m for m in met[-60:] if not np.isnan(m.get("r_L1", np.nan))]
    check("质量 0.0", abs(S.mass() - m0) < 1e-14, f"{abs(S.mass()-m0):.1e}")
    check("层级压力峰值 > 1 kPa", pk > 1000, f"{pk:.0f} Pa")

    print("校验 4：消融（无过渡 = 墙）")
    S = M.SeamSide(gravity=False, pulse=1.2e-3, sig=0.05, halo=False,
                   s=0.01, nx=20, ny=16, nz=20)   # 与解析对比同配置，消融才可比
    pk = 0.0
    for _ in range(300):
        S.step(); pk = max(pk, float(S.probe_p(0.15)))   # 探针 x=0.15（层级中部）的透射
    check("无过渡：x=0.15 透射 < 100 Pa（残差来自层级初值的脉冲尾巴）", pk < 100.0, f"{pk:.1f} Pa")

    print("校验 5：解析解对比（基线 / 探针 / ghost 边界）")
    A = float(M.p_of(M.RHO0 * 1.0012))
    rows = []
    for tag, kw in (("基线", dict(all_particle=True, s=0.01, nx=20, ny=16, nz=20)),
                    ("探针", dict(s=0.01, nx=20, ny=16, nz=20)),
                    ("ghost 边界", dict(s=0.01, nx=20, ny=16, nz=20, coupling="gf"))):
        S = M.SeamSide(gravity=False, pulse=1.2e-3, sig=0.05, **kw)
        ts, tt = [], []
        for _ in range(300):
            S.step(); ts.append(S.probe_p(0.15)); tt.append(S.t)
        ts, tt = np.array(ts), np.array(tt)
        ref = M.acoustic_ref(0.15, tt, 0.04, A, 0.05, 0.2, 30.0)
        e, l2 = l2_windows(ts, tt, ref, A)
        rows.append((tag, len(S.x), float(ts.max()), l2))
        print(f"    {tag}: 粒子 {len(S.x)}  峰 {ts.max():.1f}  解析峰 {ref.max():.1f}  "
              f"首达 L2 {e:.2f}%  全窗 L2 {l2:.2f}%")
    # 第三行是**双向** ghost-fluid 基线（我们自己的参考实现，已做两参数扫描）；
    # 论文 §6.11 只读作"相当、至多略好"，不据此主张优势
    print(f"    参考：探针 {rows[1][3]:.2f}% / ghost 边界 {rows[2][3]:.2f}%（基线已做两参数扫描，见 gf_sweep.py；不主张精度优劣）")

    print("=" * 78)
    print("总判定：", "全部通过——论文数字与代码一致" if OK else "有 FAIL，论文数字需修正")


if __name__ == "__main__":
    main()
