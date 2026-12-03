#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 5：曲面缝的代价。

(a) 探针压力随时间：解析解 / 平面缝 / 曲面缝（amp=5 mm）
(b) 五种缝面下，光晕点 vs ghost-fluid 的 L2

跑法（约 4 分钟，含两次 300 步仿真）：
    cd code && python3 paper-repro/fig_seam.py
输出：`../fig-seam.svg`（再用 Chrome 转 png，见文件末尾）
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))    # code/ : seam3d_side.py

import seam3d_side as M

A_REF = float(M.p_of(M.RHO0 * 1.0012))   # 与 verify.py 同一个归一化
HERE = _HERE
OUT_SVG = os.path.join(HERE, "..", "fig", "fig-seam.svg")


def trace(**kw):
    S = M.SeamSide(gravity=False, pulse=1.2e-3, sig=0.05, s=0.01, nx=20, ny=16, nz=20, **kw)
    ts, tt = [], []
    for _ in range(300):
        S.step()
        ts.append(float(S.probe_p(0.15)))
        tt.append(S.t)
    return np.array(ts), np.array(tt)


def l2(ts, ref):
    return float(np.sqrt(np.mean((ts - ref) ** 2)) / A_REF * 100)


def svg_panel_a(series, t_max, p_max, mark_t=None, shade_to=None):
    """series: [(标签, t, p, 颜色, 虚线?)]"""
    W, H = 1400, 430
    L, R, T, B = 110, 30, 30, 70
    pw, ph = W - L - R, H - T - B

    def X(t):
        return L + pw * t / t_max

    def Y(p):
        return T + ph * (1.0 - p / p_max)

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'viewBox="0 0 {W} {H}" font-family="Times New Roman, serif">',
         f'<rect width="{W}" height="{H}" fill="white"/>']
    # 网格
    for k in range(0, 6):
        p = p_max * k / 5
        s.append(f'<line x1="{L}" y1="{Y(p):.1f}" x2="{L+pw}" y2="{Y(p):.1f}" '
                 f'stroke="#e2e2e2" stroke-width="1"/>')
        s.append(f'<text x="{L-10}" y="{Y(p)+4:.1f}" font-size="17" text-anchor="end">{p:.0f}</text>')
    for k in range(0, 6):
        t = t_max * k / 5
        s.append(f'<line x1="{X(t):.1f}" y1="{T}" x2="{X(t):.1f}" y2="{T+ph}" '
                 f'stroke="#f0f0f0" stroke-width="1"/>')
        s.append(f'<text x="{X(t):.1f}" y="{T+ph+24}" font-size="17" text-anchor="middle">{t*1e3:.0f}</text>')
    # 轴
    s.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{T+ph}" stroke="#333" stroke-width="1.6"/>')
    s.append(f'<line x1="{L}" y1="{T+ph}" x2="{L+pw}" y2="{T+ph}" stroke="#333" stroke-width="1.6"/>')
    s.append(f'<text x="{L+pw/2:.0f}" y="{T+ph+52}" font-size="19" text-anchor="middle">time (ms)</text>')
    s.append(f'<text x="26" y="{T+ph/2:.0f}" font-size="19" text-anchor="middle" '
             f'transform="rotate(-90 26 {T+ph/2:.0f})">pressure at x = 0.15 m (Pa)</text>')
    if shade_to is not None:
        s.append(f'<rect x="{L}" y="{T}" width="{X(shade_to)-L:.1f}" height="{ph}" '
                 f'fill="#1f5fa8" opacity="0.07"/>')
        s.append(f'<text x="{L+8}" y="{T+ph-10}" font-size="16" fill="#1f5fa8">first-arrival window</text>')
    if mark_t is not None:
        s.append(f'<line x1="{X(mark_t):.1f}" y1="{T}" x2="{X(mark_t):.1f}" y2="{T+ph}" '
                 f'stroke="#b2321f" stroke-width="1.4" stroke-dasharray="4 4"/>')
        s.append(f'<text x="{X(mark_t)-8:.1f}" y="{T+18}" font-size="16" text-anchor="end" '
                 f'fill="#b2321f">first reflection</text>')
    # 曲线
    for label, t, p, color, dashed in series:
        pts = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(t, p))
        dash = ' stroke-dasharray="7 5"' if dashed else ""
        s.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.4"{dash}/>')
    # 图例
    x0, y0 = L + 20, T + 14
    for i, (label, _t, _p, color, dashed) in enumerate(series):
        yy = y0 + i * 24
        dash = ' stroke-dasharray="7 5"' if dashed else ""
        s.append(f'<line x1="{x0}" y1="{yy}" x2="{x0+34}" y2="{yy}" stroke="{color}" stroke-width="2.6"{dash}/>')
        s.append(f'<text x="{x0+42}" y="{yy+6}" font-size="17">{label}</text>')
    s.append(f'<text x="{L}" y="{T-8}" font-size="19" font-weight="bold">(a) transmitted pulse at the probe</text>')
    s.append("</svg>")
    return "\n".join(s), W, H


def svg_panel_b(rows, l2_max=20.0):
    """rows: [(标签, halo, ghost)]"""
    W, H = 1400, 430
    L, R, T, B = 110, 30, 34, 78
    pw, ph = W - L - R, H - T - B
    n = len(rows)
    slot = pw / n
    bw = slot * 0.30
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'viewBox="0 0 {W} {H}" font-family="Times New Roman, serif">',
         f'<rect width="{W}" height="{H}" fill="white"/>']
    for k in range(0, 7):
        v = l2_max * k / 6
        y = T + ph * (1 - v / l2_max)
        s.append(f'<line x1="{L}" y1="{y:.1f}" x2="{L+pw}" y2="{y:.1f}" stroke="#e2e2e2" stroke-width="1"/>')
        s.append(f'<text x="{L-10}" y="{y+4:.1f}" font-size="17" text-anchor="end">{v:.0f}</text>')
    s.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{T+ph}" stroke="#333" stroke-width="1.6"/>')
    s.append(f'<line x1="{L}" y1="{T+ph}" x2="{L+pw}" y2="{T+ph}" stroke="#333" stroke-width="1.6"/>')
    s.append(f'<text x="26" y="{T+ph/2:.0f}" font-size="19" text-anchor="middle" '
             f'transform="rotate(-90 26 {T+ph/2:.0f})">L2 error (%)</text>')
    colors = {"halo": "#1f5fa8", "ghost": "#9a9a9a"}
    for i, (label, halo, ghost) in enumerate(rows):
        cx = L + slot * (i + 0.5)
        for j, (v, key) in enumerate(((halo, "halo"), (ghost, "ghost"))):
            x = cx - bw + j * bw * 1.06
            y = T + ph * (1 - v / l2_max)
            s.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{T+ph-y:.1f}" '
                     f'fill="{colors[key]}" opacity="0.88"/>')
            s.append(f'<text x="{x+bw/2:.1f}" y="{y-6:.1f}" font-size="16" text-anchor="middle">{v:.1f}</text>')
        s.append(f'<text x="{cx:.1f}" y="{T+ph+26}" font-size="17" text-anchor="middle">{label}</text>')
    # 图例（放右上，避开第一组柱子的数值标签）
    x0, y0 = L + pw - 300, T + 14
    for i, (lab, col) in enumerate((("probe transition", colors["halo"]), ("ghost-fluid-style", colors["ghost"]))):
        yy = y0 + i * 24
        s.append(f'<rect x="{x0}" y="{yy-8}" width="16" height="16" fill="{col}" opacity="0.88"/>')
        s.append(f'<text x="{x0+24}" y="{yy+6}" font-size="17">{lab}</text>')
    s.append(f'<text x="{L}" y="{T-8}" font-size="19" font-weight="bold">(b) first-arrival L2 on five seams (s = 10 mm)</text>')
    s.append("</svg>")
    return "\n".join(s), W, H


def main():
    print("跑两次 300 步（平面 / 曲面 5 mm）...")
    tp, tt = trace()
    tc, _ = trace(seam_mode="curve", amp=0.005, waves=1.0)
    ref = M.acoustic_ref(0.15, tt, 0.04, A_REF, 0.05, 0.2, 30.0)
    print(f"  plane L2 {l2(tp, ref):.2f}%   curve-5 L2 {l2(tc, ref):.2f}%")

    m = tt <= 14.0e-3
    a_svg, _, _ = svg_panel_a([("analytic", tt[m], ref[m], "#111111", True),
                               ("plane seam", tt[m], tp[m], "#1f5fa8", False),
                               ("curved seam, amp = 5 mm", tt[m], tc[m], "#b2321f", False)],
                              t_max=14.0e-3, p_max=1300.0, mark_t=6.3e-3, shade_to=6.3e-3)
    rows = [("plane", 9.4, 9.9), ("step ±20", 10.7, 10.3), ("curve 5", 13.7, 9.1),
            ("curve 10", 9.0, 8.9), ("curve 20", 11.2, 10.2)]
    b_svg, _, _ = svg_panel_b(rows)
    # 两个面板竖着拼
    a_inner = a_svg.split("\n", 2)[2].replace("</svg>", "")
    b_inner = b_svg.split("\n", 2)[2].replace("</svg>", "")
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="860" '
           'viewBox="0 0 1400 860" font-family="Times New Roman, serif">\n'
           '<rect width="1400" height="860" fill="white"/>\n'
           + a_inner + '\n<g transform="translate(0,430)">' + b_inner + '</g>\n</svg>\n')
    open(OUT_SVG, "w", encoding="utf-8").write(svg)
    print("wrote", os.path.abspath(OUT_SVG))


if __name__ == "__main__":
    main()
