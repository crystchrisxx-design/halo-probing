#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""光晕探测结构示意图 v3：白底、等轴测、标注仅 i / δ / R / p_k。"""
import math, random
from PIL import Image, ImageDraw, ImageFont

SS = 3
W, H = 1600, 1200
Wc, Hc = W * SS, H * SS
img = Image.new("RGB", (Wc, Hc), "white")
d = ImageDraw.Draw(img)

BLACK = (18, 18, 18)
GRAY  = (145, 145, 145)
LIGHT = (212, 212, 212)
MID   = (100, 100, 100)
DOT   = (225, 225, 225)

cx, cy = Wc // 2, Hc // 2
D  = 300 * SS
R  = 150 * SS
NP = 10 * SS
RP = 7 * SS

def font(size, italic=True):
    try:
        p = "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf" if italic \
            else "/System/Library/Fonts/Supplemental/Times New Roman.ttf"
        return ImageFont.truetype(p, size)
    except Exception:
        return ImageFont.load_default()

def dashed(p0, p1, dash=12 * SS, gap=9 * SS, width=2 * SS, fill=GRAY):
    x0, y0 = p0; x1, y1 = p1
    L = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    s = 0.0
    while s < L:
        e = min(s + dash, L)
        d.line([(x0 + ux*s, y0 + uy*s), (x0 + ux*e, y0 + uy*e)], fill=fill, width=width)
        s = e + gap

def dashed_circle(c, r, width=3*SS, fill=MID, seg=44):
    x, y = c
    step = 360 / seg
    for k in range(seg):
        if k % 2: continue
        d.arc([x-r, y-r, x+r, y+r], k*step, (k+1)*step, fill=fill, width=width)

axes = [(math.cos(math.radians(-30)), math.sin(math.radians(-30))),
        (0.0, -1.0),
        (math.cos(math.radians(210)), math.sin(math.radians(210)))]
AL = int(D * 1.16)
for ux, uy in axes:
    d.line([(cx-ux*AL, cy-uy*AL), (cx+ux*AL, cy+uy*AL)], fill=LIGHT, width=2*SS)

probes = []
for ux, uy in axes:
    for s in (+1, -1):
        px, py = cx + ux*D*s, cy + uy*D*s
        probes.append((px, py, ux*s, uy*s))
        dashed((cx, cy), (px, py), dash=9*SS, gap=8*SS, width=2*SS, fill=GRAY)

# 计数球（+x 方向的探测点）
sx, sy, _, _ = probes[0]
dashed_circle((sx, sy), R, width=3*SS, fill=MID)
random.seed(3)
pts = []
while len(pts) < 9:
    a = random.uniform(0, 2*math.pi)
    rr = R * math.sqrt(random.uniform(0.20, 0.78))
    gx, gy = sx + rr*math.cos(a), sy + rr*math.sin(a)
    if any(math.hypot(gx-px, gy-py) < 34*SS for px, py in pts):
        continue
    pts.append((gx, gy))
for gx, gy in pts:
    d.ellipse([gx-6*SS, gy-6*SS, gx+6*SS, gy+6*SS], fill=DOT, outline=GRAY, width=2*SS)

# δ 的量度线（中心 → +y 探测点，带两端短刻度）
vx = cx - 30 * SS
d.line([(vx, cy), (vx, cy - D)], fill=(120, 120, 120), width=2*SS)
for yy in (cy, cy - D):
    d.line([(vx - 11*SS, yy), (vx + 0, yy)], fill=(120, 120, 120), width=2*SS)
d.text((vx - 40*SS, cy - D*0.62), "δ", font=font(46*SS), fill=BLACK)

# 中心粒子 + 探测点
d.ellipse([cx-NP, cy-NP, cx+NP, cy+NP], fill=BLACK)
for px, py, _, _ in probes:
    d.ellipse([px-RP, py-RP, px+RP, py+RP], fill="white", outline=BLACK, width=3*SS)

# R：从探测点到球面的一条半径 + 端点短刻度
ang = math.radians(42)
ex, ey = sx + R*math.cos(ang), sy + R*math.sin(ang)
d.line([(sx, sy), (ex, ey)], fill=MID, width=2*SS)
tx, ty = -math.sin(ang), math.cos(ang)
d.line([(ex - 9*SS*tx, ey - 9*SS*ty), (ex + 9*SS*tx, ey + 9*SS*ty)], fill=MID, width=2*SS)
d.text((ex + 12*SS, ey + 2*SS), "R", font=font(44*SS), fill=BLACK)

# i
d.text((cx + 16*SS, cy + 4*SS), "i", font=font(48*SS), fill=BLACK)

# p_k：探测点左下方，下标贴紧
fs = font(44*SS)
d.text((sx - 26*SS, sy + 12*SS), "p", font=fs, fill=BLACK)
d.text((sx - 2*SS, sy + 26*SS), "k", font=font(26*SS), fill=BLACK)

# 按内容包围盒裁剪 + 留白
bbox = img.point(lambda v: 255 - v).getbbox()
if bbox:
    m = 70 * SS
    img = img.crop((max(bbox[0]-m, 0), max(bbox[1]-m, 0),
                    min(bbox[2]+m, Wc), min(bbox[3]+m, Hc)))
img = img.resize((img.width * 2 // SS, img.height * 2 // SS), Image.LANCZOS)
img.save("halo-probes.png")
img.save("halo-probes.pdf", "PDF", resolution=300)
print("saved", img.size)
