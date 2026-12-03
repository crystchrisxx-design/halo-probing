#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把论文 v8 里的每一个数字，与 `paper-repro/out/` 下的实测输出逐项对一遍。

用法（先跑完各脚本，输出已存到 out/）：
    cd Exp0.0.1 && ../water2d/.venv/bin/python paper-repro/check_paper.py

指标口径：波算例一律用**首达窗** `t <= 6.3 ms`（第一次壁面反射到达之前）；
全窗 L2 作为耗散指标一并核对。判定：|实测 − 论文| ≤ 容差 为 PASS。
"""
import os
import re
import sys

OUT = os.environ.get("HALO_OUT", os.path.join(os.path.dirname(__file__), "..", "expected"))
ROWS = []


def read(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        print(f"  [MISS] {name} 不存在——先把对应脚本跑完")
        return ""
    return open(p, encoding="utf-8").read()


def grab(pattern, text, default=None):
    m = re.search(pattern, text)
    return float(m.group(1)) if m else default


def add(item, paper, measured, tol):
    ROWS.append((item, paper, measured, tol))


def main():
    v, ve, cv = read("verify.txt"), read("verify_ext.txt"), read("cv.txt")
    gf, t14, t0 = read("gf.txt"), read("table14.txt"), read("halo_t0.txt")
    lv = read("levers.txt")

    # 表 16（平面；首达 + 全窗）
    for tag, pat, e, f in (
        ("基线", r"基线: 粒子 \d+\s+峰 ([\d.]+)\s+解析峰 [\d.]+\s+首达 L2 ([\d.]+)%\s+全窗 L2 ([\d.]+)%", 42.2, 36.4),
        ("探针", r"探针: 粒子 \d+\s+峰 ([\d.]+)\s+解析峰 [\d.]+\s+首达 L2 ([\d.]+)%\s+全窗 L2 ([\d.]+)%", 9.4, 46.7),
        ("ghost", r"ghost 边界: 粒子 \d+\s+峰 ([\d.]+)\s+解析峰 [\d.]+\s+首达 L2 ([\d.]+)%\s+全窗 L2 ([\d.]+)%", 9.9, 49.6),
    ):
        m = re.search(pat, v)
        peak = float(m.group(1)) if m else None
        add(f"表16 {tag} 峰 Pa", {"基线": 500.3, "探针": 1152.4, "ghost": 1187.2}[tag], peak, 0.15)
        add(f"表16 {tag} 首达 L2%", e, float(m.group(2)) if m else None, 0.06)
        add(f"表16 {tag} 全窗 L2%", f, float(m.group(3)) if m else None, 0.06)

    add("消融 off Pa", 30.6,
        grab(r"无过渡：x=0.15 透射 < 100 Pa（残差来自层级初值的脉冲尾巴）\s+([\d.]+) Pa", v), 0.15)
    add("A3 ρ_L1 %", 0.0018, grab(r"ρ_L1 < 0.02%\s+([\d.]+)%", v), 0.0002)
    add("A3 |Δp| %", 0.83, grab(r"\|Δp\|/\(ρ0gH\) < 2%\s+([\d.]+)%", v), 0.02)
    add("表14 A2 |Δp| %", 3.64, grab(r"A2\s+\(sig=\.02\):.*dp ([\d.]+)%", t14), 0.05)
    add("表14 A2b |Δp| %", 73.1, grab(r"A2b\s+\(sig=\.02\):.*dp ([\d.]+)%", t14), 0.05)

    # 表 17（首达窗，cv_check 与 verify_ext 两处交叉核对）
    for tag, pat, src, paper in (
        ("平面 halo", r"平面\s+halo\s+粒子\s+\d+\s+峰\s+[\d.]+ Pa\s+首达\s+([\d.]+)%", cv, 9.4),
        ("平面 ghost", r"平面\s+ghost\s+粒子\s+\d+\s+峰\s+[\d.]+ Pa\s+首达\s+([\d.]+)%", cv, 9.9),
        ("阶梯 halo", r"阶梯 ±20mm\s+halo\s+粒子\s+\d+\s+峰\s+[\d.]+ Pa\s+首达\s+([\d.]+)%", cv, 10.7),
        ("阶梯 ghost", r"阶梯 ±20mm\s+ghost\s+粒子\s+\d+\s+峰\s+[\d.]+ Pa\s+首达\s+([\d.]+)%", cv, 10.3),
        ("曲面5 halo", r"曲面 amp=  5mm\s+halo\s+粒子\s+\d+\s+峰\s+[\d.]+ Pa\s+首达\s+([\d.]+)%", cv, 13.7),
        ("曲面5 ghost", r"曲面 amp=  5mm\s+ghost\s+粒子\s+\d+\s+峰\s+[\d.]+ Pa\s+首达\s+([\d.]+)%", cv, 9.1),
        ("曲面10 halo", r"曲面 amp= 10mm\s+halo\s+粒子\s+\d+\s+峰\s+[\d.]+ Pa\s+首达\s+([\d.]+)%", cv, 9.0),
        ("曲面10 ghost", r"曲面 amp= 10mm\s+ghost\s+粒子\s+\d+\s+峰\s+[\d.]+ Pa\s+首达\s+([\d.]+)%", cv, 8.9),
        ("曲面20 halo", r"曲面 amp= 20mm\s+halo\s+粒子\s+\d+\s+峰\s+[\d.]+ Pa\s+首达\s+([\d.]+)%", cv, 11.2),
        ("曲面20 ghost", r"曲面 amp= 20mm\s+ghost\s+粒子\s+\d+\s+峰\s+[\d.]+ Pa\s+首达\s+([\d.]+)%", cv, 10.2),
    ):
        add(f"表17 {tag} 首达 L2%", paper, grab(pat, src), 0.06)
    add("表17 平面 halo（verify_ext 复核）", 9.4,
        grab(r"平面: 粒子 \d+\s+峰 [\d.]+ Pa\s+首达 L2 ([\d.]+)%", ve), 0.06)
    add("表17 阶梯 halo（verify_ext 复核）", 10.7,
        grab(r"阶梯: 粒子 \d+\s+峰 [\d.]+ Pa\s+首达 L2 ([\d.]+)%", ve), 0.06)

    # 曲面静水
    add("曲面10mm ρ_L1 %", 0.0029,
        grab(r"曲面 amp= 10mm  halo\s+粒子\s+\d+\s+ρ_L1\s+([\d.]+)%", cv), 0.0005)
    add("曲面10mm |Δp| %", 1.34,
        grab(r"曲面 amp= 10mm  halo\s+粒子\s+\d+\s+ρ_L1\s+[\d.]+%\s+\|Δp\|/\(ρ0gH\)\s+([\d.]+)%", cv), 0.03)
    add("曲面20mm |Δp| %", 4.57,
        grab(r"曲面 amp= 20mm  halo\s+粒子\s+\d+\s+ρ_L1\s+[\d.]+%\s+\|Δp\|/\(ρ0gH\)\s+([\d.]+)%", cv), 0.03)

    # §6.11.1 三条杠杆（首达窗）
    for item, pat, paper in (
        ("杠杆 MLS 全校正 首达%", r"MLS 全校正\s+首达 L2\s+([\d.]+)%", 9.9),
        ("杠杆 MLS 只校正样本 首达%", r"MLS 只校正样本\s+首达 L2\s+([\d.]+)%", 9.6),
        ("杠杆 slf=1.5 首达%", r"slf = 1.5\s+首达 L2\s+([\d.]+)%", 8.7),
        ("杠杆 slf=3.0 首达%", r"slf = 3.0\s+首达 L2\s+([\d.]+)%", 10.2),
        ("杠杆 HLLC 首达%", r"HLLC\s+首达 L2\s+([\d.]+)%", 9.4),
        ("杠杆 迎风 首达%", r"迎风（无耗散）\s+首达 L2\s+([\d.]+)%", 22.1),
    ):
        add(item, paper, grab(pat, lv), 0.06)

    # 补偿缺额
    add("T0 光晕补偿 %", 98.3, grab(r"光晕（当前）.*补偿\s+([\d.]+)%", t0), 0.1)
    add("T0 MLS 全校正 %", 98.2, grab(r"MLS 全校正.*补偿\s+([\d.]+)%", t0), 0.1)
    add("T0 MLS 只校正样本 %", 99.0, grab(r"MLS 只校正样本.*补偿\s+([\d.]+)%", t0), 0.1)

    print("=" * 86)
    print(f"{'项目':<34}{'论文':>10}{'实测':>12}{'差':>10}  判定")
    print("-" * 86)
    bad = 0
    for item, paper, meas, tol in ROWS:
        if meas is None:
            print(f"{item:<34}{paper:>10}{'—':>12}{'':>10}  FAIL(未取到)")
            bad += 1
            continue
        d = meas - paper
        ok = abs(d) <= tol
        bad += (not ok)
        print(f"{item:<34}{paper:>10}{meas:>12.4f}{d:>+10.4f}  {'PASS' if ok else 'FAIL'}")
    print("=" * 86)
    print(f"共 {len(ROWS)} 项，{'全部与论文一致' if bad == 0 else f'{bad} 项不一致，论文数字要改'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
