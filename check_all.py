#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""光晕点算法 · 从 0 完整检查。

三个部分各跑一遍：
  A 探测器（probe_measure / 偏置 / 动态数量）
  B 过渡算子（判据 / 补偿 / 播种 / 传递）
  C 动态回路（均匀态 / 守恒 / 声波穿缝）

运行：
    <python3 with numpy> halo_full_check.py
"""
import os
import sys
import importlib.util

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, "halo_core.py")

spec = importlib.util.spec_from_file_location("core", CORE)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)

sys.path.insert(0, HERE)
spec2 = importlib.util.spec_from_file_location("loop", os.path.join(HERE, "halo_algo_min.py"))
loop = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(loop)

PASS, FAIL = "PASS", "FAIL"
res = []


def check(name, ok, detail=""):
    res.append((name, PASS if ok else FAIL, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:<26}{detail}")


def part_a():
    print("\nA 探测器")
    h = 0.0115
    g = np.arange(-10, 10) * 0.01
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    pos = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    hh = np.full(len(pos), h)
    jl, ps = core.csr(pos, hh)
    cnt, ray = core.probe_measure(pos, hh, jl, ps)
    aniso = cnt.mean(0).max() / cnt.mean(0).min()
    check("A1 6 向计数", abs(aniso - 1) < 0.05, f"各向异性 {aniso:.3f}")
    sp = np.nanmedian(ray)
    check("A2 方向化间距", abs(sp - 0.01) / 0.01 < 0.05, f"{sp*1000:.2f} mm（真值 10）")
    # 偏置
    c2 = core.probe_measure(pos, hh, jl, ps)[0]
    s2 = 1.2 * hh[:, None] * (4.19 / np.maximum(c2, 1.0)) ** (1 / 3)
    ratio = float(np.median(1.15 * s2.mean(1) / hh))
    check("A3 复合尺度偏置", 1.02 < ratio < 1.06, f"ĥ/h = {ratio:.4f}")


def part_a2():
    print("\nA' 动态探针数量（template_for）")
    h = 0.0115
    plane = lambda x: x[2]
    sph3 = lambda x: np.linalg.norm(x - [0, 0, -3 * h]) - 3 * h
    sph10 = lambda x: np.linalg.norm(x - [0, 0, -10 * h]) - 10 * h
    far = core.template_for(np.array([0.0, 0, 0.5]), h, plane)
    band = core.template_for(np.array([0.0, 0, 0.0]), h, plane)
    curved = core.template_for(np.array([0.0, 0, 0.0]), h, sph10)
    bad = core.template_for(np.array([0.0, 0, 0.0]), h, sph3)
    coarse = core.template_for(np.array([0.0, 0, 0.0]), h, plane, level_cell=3 * h)
    check("A'1 带外 → 6 点", far[0] == "detector" and far[1] == 6, f"{far[0]}({far[1]})")
    check("A'2 平面带内 → 512", band[0] == "transition" and band[1] == 512, f"{band[0]}({band[1]})")
    check("A'3 曲面 R=10h → 稠密", curved[0] == "transition", f"{curved[0]}({curved[1]})")
    check("A'4 曲率 R=3h → 拒绝", bad[0] == "off", f"{bad[0]}（{bad[2]}）")
    check("A'5 层级过粗 → 拒绝", coarse[0] == "off", f"{coarse[0]}（{coarse[2]}）")
    # 连续扫描：粒子由远及近，看模式是否按阈值切换
    modes = [core.template_for(np.array([0.0, 0, z * h]), h, plane)[0]
             for z in (3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0)]
    check("A'6 由远及近切换", modes[0] == "detector" and modes[-1] == "transition",
          "→".join(m[0] for m in modes))


def part_b():
    print("\nB 过渡算子")
    ok = core.check()
    # check() 已打印；这里把结果计入总表
    res.append(("B 参考实现 8 项", PASS if ok else FAIL, "见上"))
    # 缝密度/声波由 C 部分覆盖


def part_c():
    print("\nC 动态回路（均匀态 / 守恒 / 谱波）")
    # C1 均匀态
    Hh = loop.Halo(pulse=0.0)
    for _ in range(50):
        Hh.step()
    umax = float(np.abs(Hh.u).max())
    check("C1 均匀态静止", umax < 1e-6, f"|u|={umax:.1e}")

    # C2 质量守恒
    Hh = loop.Halo(pulse=0.05)
    m0 = Hh.m.sum() + (Hh.rho_c * loop.DXC).sum()
    for _ in range(180):
        Hh.step()
    m1 = Hh.m.sum() + (Hh.rho_c * loop.DXC).sum()
    check("C2 质量守恒", abs(m1 - m0) < 1e-12, f"{abs(m1-m0):.1e}")

    # C3 波穿过缝（层级必须响应）
    amp = float(Hh.rho_c.max() - Hh.rho_c.min())
    check("C3 波进入层级", amp > 0.5 * loop.RHO0 * 1e-2,
          f"层级 ρ 幅度 {amp:.2f}（>1% ρ0）")

def main():
    print("=" * 78)
    print("光晕点算法 · 从 0 完整检查")
    print("=" * 78)
    part_a(); part_a2(); part_b(); part_c()
    print("\n" + "=" * 78)
    n_pass = sum(1 for r in res if r[1] == PASS)
    print(f"汇总：{n_pass}/{len(res)} 项通过")
    for name, st, det in res:
        if st == FAIL:
            print(f"  ✗ {name}: {det}")
    print("=" * 78)
    return 0 if n_pass == len(res) else 1


if __name__ == "__main__":
    sys.exit(main())
