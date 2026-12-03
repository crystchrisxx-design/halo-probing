#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""格体积分数学派 vs 一维斜坡 vs 论文版：三种曲面振幅。

问题：子格采样（斜坡）只修好 5 mm、伤了 10/20 mm。若原因是"一维湿分数不够"，
那么换成**真实格体积分数**（几何算斜平面在格子里切走的体积）应当三档都不差于论文版。

变体（`seam3d_side_cellfrac_experiment.py`）：
  False      : 论文版（格心 in/out 一刀切）
  "ramp"     : 旧子格（x 向斜坡）
  "cellfrac" : 几何体积分数（Gauss 求积）

运行：cd Exp0.0.1 && ../water2d/.venv/bin/python paper-repro/cellfrac_sweep.py
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

spec = importlib.util.spec_from_file_location(
    "M", os.path.join(os.path.dirname(HERE), "seam3d_side_cellfrac_experiment.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

from metrics import l2_windows   # noqa: E402

A = float(M.p_of(M.RHO0 * 1.0012))


def wave(**kw):
    S = M.SeamSide(gravity=False, pulse=1.2e-3, sig=0.05,
                   s=0.01, nx=20, ny=16, nz=20, **kw)
    ts, tt = [], []
    for _ in range(300):
        S.step()
        ts.append(S.probe_p(0.15))
        tt.append(S.t)
    ts, tt = np.array(ts), np.array(tt)
    ref = M.acoustic_ref(0.15, tt, 0.04, A, 0.05, 0.2, 30.0)
    e, l2 = l2_windows(ts, tt, ref, A)
    return e, l2, float(ts.max())


def main():
    print("=" * 88)
    print("曲面缝：论文版 vs 一维斜坡 vs 格体积分数（首达 L2，s = 10 mm）")
    print("=" * 88)
    print(f"{'振幅':>8}{'论文版':>10}{'斜坡':>10}{'体积分数':>10}{'最好':>10}")
    for amp in (0.005, 0.01, 0.02):
        kw = dict(seam_mode="curve", amp=amp, waves=1.0)
        vals = {}
        for tag, sc in (("base", False), ("ramp", "ramp"), ("cellfrac", "cellfrac")):
            e, l2, pk = wave(subcell=sc, **kw)
            vals[tag] = (e, l2, pk)
        best = min(vals.items(), key=lambda kv: kv[1][0])
        print(f"{amp*1000:7.0f}mm{vals['base'][0]:9.2f}%{vals['ramp'][0]:9.2f}%"
              f"{vals['cellfrac'][0]:9.2f}%{best[0]:>10}")
    print("=" * 88)


if __name__ == "__main__":
    main()
    sys.exit(0)
