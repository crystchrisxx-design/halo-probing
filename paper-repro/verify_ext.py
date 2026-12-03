#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""附加校验：阶梯缝、标准 BC 对照、两档 h。

这些数字在论文 v8 的第 6.10–6.12 节里引用；与 verify.py 分开，是因为
每一步都比主校验慢，且其中两项只作对照、不作主张。

运行：
    cd Exp0.0.1 && ../water2d/.venv/bin/python paper-repro/verify_ext.py
"""
import sys

import numpy as np

sys.path.insert(0, ".")
import seam3d_side as M   # noqa: E402
from metrics import l2_windows   # noqa: E402


def summary(tag, S, m0, P0, met):
    # met 是逐帧的 seam_metrics() 字典列表；稳态窗口取后 20%
    tail = met[-max(1, len(met) // 5):]
    win = [m for m in tail if not np.isnan(m.get("r_L1", np.nan))]
    r = np.mean([m["r_L1"] for m in win]) * 100 if win else float("nan")
    ph = np.mean([m["p_H"] for m in win]) * 100 if win else float("nan")
    print(f"  {tag}: 粒子 {len(S.x)}  质量漂移 {abs(S.mass()-m0):.1e}  "
          f"|u|max {np.abs(S.u).max():.3f}  ρ_L1 {r:.4f}%  "
          f"|Δp|/(ρ0gH) {ph:.2f}%  湿面 {win[-1]['n_wet']}/{win[-1]['n_tot']}" if win else
          f"  {tag}: 粒子 {len(S.x)}  质量漂移 {abs(S.mass()-m0):.1e}")
    return r, ph


def step_seam():
    print("[E1] 平面 / 阶梯缝 @ s=0.01（论文表 17 口径）· 同一解析解")
    A = float(M.p_of(M.RHO0 * 1.0012))
    for tag, kw in (("平面", dict(s=0.01, nx=20, ny=16, nz=20)),
                    ("阶梯", dict(s=0.01, nx=20, ny=16, nz=20,
                                 seam_mode="step", step=0.04))):
        S = M.SeamSide(gravity=False, pulse=1.2e-3, sig=0.05, **kw)
        ts, tt = [], []
        for _ in range(300):
            S.step()
            ts.append(S.probe_p(0.15))
            tt.append(S.t)
        ts, tt = np.array(ts), np.array(tt)
        ref = M.acoustic_ref(0.15, tt, 0.04, A, 0.05, 0.2, 30.0)
        e, l2 = l2_windows(ts, tt, ref, A)
        print(f"  {tag}: 粒子 {len(S.x)}  峰 {ts.max():.1f} Pa  "
              f"首达 L2 {e:.2f}%  全窗 {l2:.2f}%")


def two_level_h():
    print("[E2] 两档 h（近缝 2h、远处 h）· 是否仍严格静止")
    S = M.SeamSide(gravity=False, two_level_h=True)
    m0, P0, met = S.mass(), S.momentum(), []
    for _ in range(100):
        S.step()
        met.append(S.seam_metrics())
    print(f"  A1 两档 h: 粒子 {len(S.x)}  |u|max {np.abs(S.u).max():.1e}  "
          f"质量漂移 {abs(S.mass()-m0):.1e}  动量残差 {S.audit(P0):.1e}")
    S = M.SeamSide(gravity=True, two_level_h=True)
    m0, P0, met = S.mass(), S.momentum(), []
    for _ in range(100):
        S.step()
        met.append(S.seam_metrics())
    summary("A3 两档 h（100 步）", S, m0, P0, met)


if __name__ == "__main__":
    print("=" * 78)
    step_seam()
    two_level_h()
    print("=" * 78)
