#!/usr/bin/env python3
"""兜勺 (同心半圆柱薄壳, 代替四连杆夹爪; 11-26 定的新构型) 的规划和离线评估。

构型 (龙门坐标, mm; 洞口在 +X 那头):
  托盘平底 X floor.x0 ~ 坡脚 floor.x1 (72), Y floor.y0 ~ floor.y1。墙脚都是缓坡 (高 / 宽 = ramp; Y 两边现在就是,
  远处 X 那面要改), 勺子能伸到平底外 allow, 伸出去的地方按缓坡抬高。
  坡脚到坡顶 (crest = 97) 是整个托盘宽的斜坡, 高 slope_h; 整条坡顶都是口 (11-26 改的: 往 +X 推过坡顶哪里都行,
  不用到中间; entrance_w > 0 时还是老的: 只有中间 entrance_w 宽、中心 Y entrance_y 的口), 过去是漏斗, 下面是 6 格转盘。
  兜勺: 半圆柱薄壳, 内半径 r_in, 壁厚 wall; roll 轴就在圆心 (转勺子不挪圆心)。开口朝哪由 roll 舵机定:
  servo = 开口方向 (龙门坐标的角度, 0 = +X 朝洞口, 90 = +Y) 能转到的范围 (舵机不能绕圈)。
  勺底是平的, 离它底下最高的地方 1.5 mm: 勺子有一部分在坡上 (或墙脚缓坡上) 时整个勺子跟着抬,
  勺背离它底下的底面就有一段空 (gap), 积木只有 gap 以上那截被推。

一块积木怎么收 (勺子都贴着底面走):
  直套: 开口朝拉的方向, 勺壁落在积木后面的空地上 (离积木至少 clear: 手眼 + 识别的误差), 积木在两个勺尖中间;
        往前拉, 勺背碰到积木、把它推到勺心最深处 (圆弧自己会把它摆到中间)。
  侧进 / 前推: 积木后面落不下, 先在旁边 (侧进) 或前面 (前推) 的空地落勺, 开口朝积木平移套进去
        (积木整块在 r_in - clear 以内), 原地转 90° / 180° 到朝拉的方向。转的时候圆弧绕自己的圆心转,
        勺里的积木不动, 只有勺尖扫外面那一圈: 扫到的、平移时勺壁扫到的别的积木被推开 (记下碰动了哪几块)。
  拉: 勺背推着积木一直走到积木中心过坡顶 past_crest 掉进漏斗。一段直线斜着上坡 (勺子过坡顶的口要够宽);
        不行就先拉到坡脚前 (横着拉), 原地转到朝 +X, 再直着推上坡。坡脚前停一下看一眼 (勺里只有这一块)。
        勺子往前扫过的整条带子 (外径 + clear) 不能有别的积木: 碰到的会被一起推进洞 (错一块整格清零)。
        勺背后面那一半里也不能有别的 (会和它一起被兜走)。
  勺子都要在平底、墙脚缓坡 (allow 以内)、坡上, 坡顶过去只能在口里; 勺心 (= roll 轴) 在龙门行程 travel 里。

一整盘: 每一轮把还没收的积木都算一遍, 能收的里面先收不碰别人的, 再收快的 (碰动的积木这里不挪位置:
真机上要重新看一眼、按位置跟上身份)。收不了的写原因。占地检查都在 0.5 mm 的格子上做。

用法:
  python3 tools/scoop.py real exp/identity                现有几轮真实摆放 (identity 拟合出来的立体)
  python3 tools/scoop.py random exp/identity --n 14 --scenes 200 [--pile] [--keep 2]
      用这些真实积木的形状 (拟合的立体、原来的摆法、随机转个角度) 随机摆满平底, 统计收得完吗、碰动几块、要多久
  结果写到 --out (默认 exp/scoop): 每一盘一张图 (每一步一格) 和 summary_*.json
"""
import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, replace
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import identity as idn  # noqa: E402

RES = 0.5  # 格子 (mm)
SHIFT = 2  # cv2.fillPoly 的小数位: 1/4 格


@dataclass(frozen=True)
class Design:
    r_in: float = 32.0         # 勺内半径: 最大的方块 42 x 41 外接圆半径 29.4, 加 clear 还要转得动
    wall: float = 3.0          # 壁厚
    clear: float = 2.0         # 位置误差
    servo: tuple = (-135.0, 135.0)  # 开口方向能转到的范围 (度): 270° 舵机, 中间朝洞口
    floor: tuple = (-23.0, -33.0, 72.0, 176.0)  # 平底 [x0, y0, 坡脚 x1, y1] (Y: 11-26 量的平底; 坡脚: 新构型)
    allow: float = 5.0         # 勺子能伸到平底外多少 (墙脚缓坡上)
    ramp: float = 0.5          # 墙脚缓坡: 高 / 宽 (-Y 那面实测 ~0.5)
    slope_h: float = 11.0      # 坡高
    crest: float = 97.0        # 坡顶 X
    entrance_y: float = 80.0   # 老设计坡顶口的中心 Y: 漏斗中心 (136, 80)
    entrance_w: float = 0.0    # 坡顶口宽; 0 = 整条坡顶都是口 (11-26 改的), 88 = 老设计
    shelf: float = 0.0         # 口两边坡顶后面的平台多深 (0 = 坡顶两边就是墙; 勺子贴着坡横着走时要从上面过)
    pre_move: float = 12.0     # 贴墙的先往离开墙的方向拉多远
    deflect: bool = False      # 拉的路上 (上坡那段以前) 中心在勺子内半径外的积木算被勺子外壁拨开 (碰动), 不算一起被兜走
    together: bool = True      # 同一类 (同形状同颜色, 放同一格) 的可以一起兜走: 一次只能进一类, 不是一块
    travel: tuple = (0.0, 0.0, 138.0, 145.0)  # 勺心能到的范围 (龙门行程; 假定 roll 轴装在龙门零点那条线上)
    past_crest: float = 3.0    # 积木中心过坡顶多少才算掉下去
    max_slide: float = 60.0    # 套的时候最多平移多远
    v_xy: float = 150.0        # 速度、加速度 (gantry / MPC 的上限)
    a_xy: float = 800.0
    v_z: float = 130.0
    a_z: float = 750.0
    v_push: float = 80.0       # 贴着底面推积木的速度 (慢一点, 不推翻)
    z_down: float = 57.0       # Z 0 下到底面上方 1.5 mm
    servo_deg_s: float = 400.0  # 舵机转速 (0.15 s / 60°)
    look_s: float = 0.3        # 停下来看一眼 (等晃动停 + 识别)

    @property
    def r_out(self):
        return self.r_in + self.wall

    @property
    def mouth(self):
        """坡顶口的 Y 范围 (ya, yb)"""
        if self.entrance_w <= 0:
            return self.floor[1] - self.allow, self.floor[3] + self.allow
        return self.entrance_y - self.entrance_w / 2, self.entrance_y + self.entrance_w / 2


# ---------------------------------------------------------------- 形状

def arc(c, r, a0, a1, n):
    t = np.linspace(a0, a1, n)
    return np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)], axis=1)


def shell(d, c, th_deg):
    """开口朝 th 的勺壁: 背面那半圈的薄壳"""
    back = math.radians(th_deg) + math.pi
    return np.vstack([arc(c, d.r_out, back - math.pi / 2, back + math.pi / 2, 37),
                      arc(c, d.r_in, back + math.pi / 2, back - math.pi / 2, 37)])


def half_disk(c, r, th_deg):
    """开口朝 th 的勺子里背面那一半"""
    back = math.radians(th_deg) + math.pi
    return arc(c, r, back - math.pi / 2, back + math.pi / 2, 37)


def disk(c, r, n=72):
    return arc(c, r, 0, 2 * math.pi, n + 1)[:-1]


def stadium(a, b, r, n=36):
    """半径 r 的圆从 a 平移到 b 扫过的地方 (凸包)"""
    pts = np.vstack([disk(a, r, n), disk(b, r, n)]).astype(np.float32)
    return cv2.convexHull(pts).reshape(-1, 2).astype(float)


def clip(poly, point, normal):
    """凸多边形只留 (p - point) . normal >= 0 那一半"""
    out = []
    n = len(poly)
    f = (poly - point) @ normal
    for k in range(n):
        a, b, fa, fb = poly[k], poly[(k + 1) % n], f[k], f[(k + 1) % n]
        if fa >= 0:
            out.append(a)
        if (fa >= 0) != (fb >= 0):
            out.append(a + (b - a) * (fa / (fa - fb)))
    return np.array(out) if len(out) >= 3 else None


def min_width(poly):
    """凸多边形最窄的宽度 (每 1° 量一次)"""
    best = 1e9
    for a in np.radians(np.arange(0, 180, 1.0)):
        p = poly @ np.array([math.cos(a), math.sin(a)])
        best = min(best, p.max() - p.min())
    return best


def ang(v):
    return math.degrees(math.atan2(v[1], v[0]))


def unit(deg):
    r = math.radians(deg)
    return np.array([math.cos(r), math.sin(r)])


def t_move(dist, v, a):
    """梯形速度走 dist 要多久"""
    dist = abs(dist)
    if dist <= 1e-9:
        return 0.0
    if dist < v * v / a:
        return 2 * math.sqrt(dist / a)
    return dist / v + v / a


def servo_frame(d, deg):
    """龙门角度 -> 舵机那一圈里的角度 (lo ~ lo + 360); 转不到返回 None"""
    lo, hi = d.servo
    a = (deg - lo) % 360.0 + lo
    return a if a <= hi + 1e-6 else None


def in_travel(d, c):
    x0, y0, x1, y1 = d.travel
    return x0 - 1e-6 <= c[0] <= x1 + 1e-6 and y0 - 1e-6 <= c[1] <= y1 + 1e-6


def surface(d, p):
    """底下的东西比平底高多少: 墙脚缓坡、坡 (坡顶过去是漏斗, 0)"""
    x, y = p[:, 0], p[:, 1]
    x0, y0, x1, y1 = d.floor
    h = np.maximum.reduce([np.zeros(len(p)), d.ramp * (x0 - x), d.ramp * (y0 - y), d.ramp * (y - y1)])
    sl = np.clip((x - x1) / (d.crest - x1), 0, 1) * d.slope_h
    over = x > d.crest
    ya, yb = d.mouth
    in_mouth = (y >= ya) & (y <= yb)
    sl[over & in_mouth] = 0.0  # 漏斗
    return np.maximum(h, sl)


# ---------------------------------------------------------------- 格子上的场景

class Scene:
    """托盘上的积木 (每块一个凸多边形) 画成格子: 哪一格是哪块积木、哪一格离积木不到 clear、勺子能去哪"""

    def __init__(self, d, blocks):
        self.d = d
        self.blocks = blocks  # [{"poly": (N,2), "name": str, "keep": bool, "height": float}, ...]
        self.alive = [True] * len(blocks)
        x0, y0, x1, y1 = d.floor
        self.gx0, self.gy0 = x0 - 60, y0 - 60
        self.w = int(math.ceil((max(d.crest, x1) + 90 - self.gx0) / RES))
        self.h = int(math.ceil((y1 + 60 - self.gy0) / RES))
        self.region = self._region()
        self._rebuild()

    def _cells(self, polys):
        """多边形 (龙门坐标) 画进一块局部格子: (行范围, 列范围, 掩码, 有没有出格子)"""
        allp = np.concatenate(polys)
        c0 = int(math.floor((allp[:, 0].min() - self.gx0) / RES)) - 1
        c1 = int(math.ceil((allp[:, 0].max() - self.gx0) / RES)) + 2
        r0 = int(math.floor((allp[:, 1].min() - self.gy0) / RES)) - 1
        r1 = int(math.ceil((allp[:, 1].max() - self.gy0) / RES)) + 2
        clipped = c0 < 0 or r0 < 0 or c1 > self.w or r1 > self.h
        c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, self.w), min(r1, self.h)
        m = np.zeros((max(r1 - r0, 0), max(c1 - c0, 0)), np.uint8)
        if m.size == 0:
            return slice(r0, max(r1, r0)), slice(c0, max(c1, c0)), m.astype(bool), True
        scale = 1 << SHIFT
        for p in polys:
            q = np.empty_like(p)
            q[:, 0] = (p[:, 0] - self.gx0) / RES - c0
            q[:, 1] = (p[:, 1] - self.gy0) / RES - r0
            cv2.fillPoly(m, [np.round(q * scale).astype(np.int32).reshape(-1, 1, 2)], 1, cv2.LINE_8, SHIFT)
        return slice(r0, r1), slice(c0, c1), m.astype(bool), clipped

    def _region(self):
        d = self.d
        x0, y0, x1, y1 = d.floor
        m = np.zeros((self.h, self.w), bool)
        a = d.allow

        def rect(xa, ya, xb, yb):
            ca, cb = int(round((xa - self.gx0) / RES)), int(round((xb - self.gx0) / RES))
            ra, rb = int(round((ya - self.gy0) / RES)), int(round((yb - self.gy0) / RES))
            m[max(ra, 0):max(rb, 0), max(ca, 0):max(cb, 0)] = True

        rect(x0 - a, y0 - a, d.crest + d.shelf, y1 + a)  # 平底 + 墙脚缓坡 + 整个宽的坡 (+ 两边坡顶后面的平台)
        ya, yb = d.mouth
        rect(d.crest, ya, self.gx0 + self.w * RES, yb)
        return m

    def _rebuild(self):
        self.labels = np.zeros((self.h, self.w), np.int16)
        for i, b in enumerate(self.blocks):
            if not self.alive[i]:
                continue
            rs, cs, m, _ = self._cells([b["poly"]])
            self.labels[rs, cs][m] = i + 1
        k = int(math.ceil(self.d.clear / RES))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        self.occ = cv2.dilate((self.labels > 0).astype(np.uint8), kernel) > 0

    def remove(self, i):
        self.alive[i] = False
        self._rebuild()

    def hits(self, polys):
        polys = [p for p in polys if p is not None]
        if not polys:
            return set()
        rs, cs, m, _ = self._cells(polys)
        ids = np.unique(self.labels[rs, cs][m])
        return {int(v) - 1 for v in ids if v > 0}

    def occupied(self, polys):
        rs, cs, m, _ = self._cells(polys)
        return bool(self.occ[rs, cs][m].any())

    def inside(self, polys):
        rs, cs, m, clipped = self._cells(polys)
        return not clipped and bool(self.region[rs, cs][m].all())


# ---------------------------------------------------------------- 拉的路

PATHS = ("对正", "横拉", "先直推", "离墙+X", "离墙+Y", "离墙-Y")


def pull_path(d, S, w, kind="对正"):
    """勺心从 S 起, 勺背推着积木 (最窄宽 w) 直到积木中心过坡顶。几种走法 (kind):
      对正: 斜着拉到坡顶前 (勺子整个还在坡顶这边), Y 对着口, 转到朝 +X 直推上坡 (本来就对着口就一直线)
      横拉: 先横着拉到口的正前方, 转到朝 +X 再直推
      先直推: 先往 +X 推到坡前, 沿着坡脚横着拉到口的正前方, 再直推 (不扫后排)
      离墙+X / +Y / -Y: 贴墙的先往这个方向拉 pre_move, 转过来再 "对正"
    返回 {"segments": [(起点, 终点, 开口方向)], "turns": [(在哪, 从, 到)], "E": 终点, "th": 第一段的开口方向}"""
    S = np.asarray(S, float)
    segs = []
    if kind.startswith("离墙"):
        v = {"离墙+X": unit(0), "离墙+Y": unit(90), "离墙-Y": unit(-90)}[kind]
        P = S + d.pre_move * v
        segs.append((S, P, ang(v)))
        S, kind = P, "对正"
    ya, yb = d.mouth
    ye = min(max(S[1], ya + d.r_out + d.clear), yb - d.r_out - d.clear)
    E = np.array([d.crest + d.past_crest + d.r_in - w / 2, ye])
    if kind == "先直推" and abs(S[1] - ye) >= 1.0 and S[0] < d.crest - d.r_out - d.clear - 1.0:
        P = np.array([d.crest - d.r_out - d.clear, S[1]])
        segs.append((S, P, 0.0))
        S = P
    if abs(S[1] - ye) < 1.0:
        Q = S
    elif kind in ("横拉", "先直推"):
        Q = np.array([S[0], ye])
    else:
        Q = np.array([max(S[0], d.crest - d.r_out - d.clear), ye])
    if np.hypot(*(Q - S)) > 1.0:
        segs.append((S, Q, ang(Q - S)))
    segs.append((Q, E, 0.0))
    turns = [(segs[k + 1][0], segs[k][2], segs[k + 1][2]) for k in range(len(segs) - 1)
             if abs((segs[k + 1][2] - segs[k][2] + 180) % 360 - 180) > 0.5]
    return {"segments": segs, "turns": turns, "E": E, "th": segs[0][2]}


def sweep_region(d, path, extra=None):
    """拉的路上会被兜走的地方: 每一段勺子往前扫过的带子 (起点那条直径线往前; 后面要转弯的, 到终点那条直径线为止:
    勺子停下时前面那半没扫到), 转弯以后勺里背面那一半"""
    r = d.r_out + (d.clear if extra is None else extra)
    segs = path["segments"]
    out = []
    for k, (a, b, th) in enumerate(segs):
        u = unit(th)
        poly = clip(stadium(a, b, r), a, u)
        if poly is not None and k + 1 < len(segs):
            poly = clip(poly, b, -u)
        if poly is not None:
            out.append((poly, k))
    for c, _t0, t1 in path["turns"]:
        out.append((half_disk(c, d.r_in, t1), -1))
    return out


def turn_shells(d, c, th_from, th_to):
    a, b = servo_frame(d, th_from), servo_frame(d, th_to)
    return [shell(d, c, x) for x in np.linspace(a, b, max(2, int(abs(b - a) / 3) + 1))], abs(b - a)


def check_path(scene, i, path, w):
    """拉的这条路行不行: 返回 (行, 原因, 推开的, gap, 路长, 转的角度)"""
    d = scene.d
    names = lambda ids: "、".join(scene.blocks[j]["name"] for j in sorted(ids))  # noqa: E731
    for a, b, th in path["segments"]:
        if not (in_travel(d, a) and in_travel(d, b)):
            return False, f"拉的路出了龙门行程 (勺心要到 ({b[0]:.0f}, {b[1]:.0f}))", set(), 0, 0, 0, set()
        if servo_frame(d, th) is None:
            return False, f"拉的方向 {th:.0f}° 舵机转不到", set(), 0, 0, 0, set()
    me = scene.blocks[i]
    mates = ({j for j, bj in enumerate(scene.blocks)
              if j != i and scene.alive[j] and not bj["keep"] and bj["name"] == me["name"]} if d.together else set())
    S, th0 = path["segments"][0][0], path["segments"][0][2]
    cav = scene.hits([half_disk(S, d.r_in, th0)]) - {i}
    collected = cav & mates
    cav -= mates
    if cav:
        return False, f"勺里还会有 {names(cav)} (挨得太近, 会一起被兜走)", set(), 0, 0, 0, set()
    segs = path["segments"]
    blockers, deflected = set(), set()
    for poly, k in sweep_region(d, path):
        for j in scene.hits([poly]) - {i}:
            if d.deflect and 0 <= k < len(segs) - 1:
                a, _b, th = segs[k]
                cj = scene.blocks[j]["poly"].mean(axis=0)
                if abs((cj - a) @ unit(th + 90)) >= d.r_in:
                    deflected.add(j)
                    continue
            (collected if j in mates else blockers).add(j)
    if blockers:
        return False, f"拉到洞口的路上有 {names(blockers)}", set(), 0, 0, 0, set()
    deflected -= collected
    poses, turned, pushed = [], 0.0, set()
    for a, b, th in path["segments"]:
        n = max(2, int(np.hypot(*(b - a)) / 2) + 1)
        poses += [(a + f * (b - a), th) for f in np.linspace(0, 1, n)]
    turn_polys = []
    for c, t0, t1 in path["turns"]:
        if servo_frame(d, t0) is None or servo_frame(d, t1) is None:
            return False, "坡脚前转到朝洞口舵机转不到", set(), 0, 0, 0, set()
        sh, deg = turn_shells(d, c, t0, t1)
        turn_polys += sh
        turned += deg
    if not scene.inside([shell(d, c, th) for c, th in poses] + turn_polys):
        return False, "拉的时候勺子会碰墙 (贴着边上, 或者过坡顶的口不够宽)", set(), 0, 0, 0, set()
    pushed = set(deflected)
    if turn_polys:
        pushed |= scene.hits(turn_polys) - {i} - collected
    # 勺背离它底下多高 (积木还没过坡顶的时候)
    gap = 0.0
    back = d.r_in - w / 2
    for c, th in poses:
        u = unit(th)
        if (c - back * u)[0] >= d.crest:
            continue
        lift = surface(d, shell(d, c, th)).max()
        gap = max(gap, lift - surface(d, (c - d.r_in * u)[None, :])[0])
    length = sum(np.hypot(*(b - a)) for a, b, _ in path["segments"])
    return True, "", pushed, gap, length, turned, collected


# ---------------------------------------------------------------- 一块积木的计划

def plan_block(scene, i, pos):
    """第 i 块现在能不能收、怎么收: {"ok", "why"} 或者 {"ok": True, "method", ...}"""
    d = scene.d
    b = scene.blocks[i]
    poly = b["poly"]
    w = min_width(poly)
    (cx, cy), R = cv2.minEnclosingCircle(poly.astype(np.float32))
    c = np.array([cx, cy], float)
    lim = d.r_in - d.clear
    names = lambda ids: [scene.blocks[j]["name"] for j in sorted(ids)]  # noqa: E731
    cands, whys = [], []

    def finish(method, C0, C1, th_a, slide, turn, path, pushed, gap, length, turned, collected):
        t = (t_move(np.hypot(*(C0 - pos)), d.v_xy, d.a_xy) + t_move(d.z_down, d.v_z, d.a_z)
             + slide / d.v_push + turn / d.servo_deg_s
             + length / d.v_push + d.look_s + turned / d.servo_deg_s
             + t_move(d.z_down, d.v_z, d.a_z) + d.look_s)
        corridor = [poly for poly, _k in sweep_region(d, path, 0.0)]
        cands.append({"i": i, "ok": True, "name": b["name"], "height": b["height"], "method": method,
                      "turn": turn, "slide": float(slide), "C0": C0.tolist(), "C1": C1.tolist(), "th_a": th_a,
                      "th_pull": path["th"], "E": path["E"].tolist(), "pushed": sorted(pushed),
                      "pushed_names": names(pushed), "gap": float(gap), "time": t,
                      "collected": sorted(collected), "collected_names": names(collected),
                      "corridor": [p.tolist() for p in corridor if p is not None]})

    # 1. 直套: 勺背落在积木后面, 积木在两个勺尖中间 (每种走法各找一次)
    def landing(th):
        u, n = unit(th), unit(th + 90)
        along, side = (poly - c) @ u, (poly - c) @ n
        for s_ in np.arange(-20.0, d.max_slide + 1e-6, 2.0):  # 负的: 积木中心在勺心前面 (大积木在小勺里只兜住后半截)
            for l in (0, 2, -2, 4, -4, 6, -6, 8, -8):
                C0 = c - s_ * u + l * n
                if not in_travel(d, C0):
                    continue
                ls, as_ = side - l, along + s_
                if np.any(np.abs(ls) > lim):
                    continue
                behind = as_ < 0
                if np.any(np.hypot(as_[behind], ls[behind]) > lim):
                    continue
                sh = shell(d, C0, th)
                if scene.inside([sh]) and not scene.occupied([sh]):
                    return C0
        return None

    for kind in PATHS:
        th = pull_path(d, c, w, kind)["th"]
        C0 = landing(th)
        if C0 is not None:
            th2 = pull_path(d, C0, w, kind)["th"]
            if abs((th2 - th + 180) % 360 - 180) > 3:  # 落勺的地方定了以后拉的方向变了: 按新方向再找
                C0 = landing(th2)
        if C0 is None:
            whys.append("后面落不下勺子" if kind == "对正" else "")
            continue
        path = pull_path(d, C0, w, kind)
        ok, why, pushed, gap, length, turned, collected = check_path(scene, i, path, w)
        if ok:
            finish("直套" if kind == "对正" else "直套" + kind, C0, C0, path["th"], 0.0, 0.0, path, pushed, gap,
                   length, turned, collected)
        elif kind == "对正":
            whys.append(why)

    # 2. 侧进 / 前推: 积木整块在勺心 r_in - clear 以内, 原地转到朝拉的方向
    slack = lim - R
    tx0, ty0, tx1, ty1 = d.travel
    C1 = np.array([min(max(cx, tx0), tx1), min(max(cy, ty0), ty1)])
    if slack < 0:
        whys.append(f"比勺子大, 套进去转不了 (外接圆半径 {R:.1f})")
    elif np.hypot(*(C1 - c)) > slack + 1e-6:
        whys.append("勺心对不准它 (在龙门行程外)")
    else:
      for kind in PATHS:
        path = pull_path(d, C1, w, kind)
        ok, why, pushed0, gap, length, turned, collected = check_path(scene, i, path, w)
        if not ok:
            if kind == "对正":
                whys.append(why)
        else:
            for k in (90, -90, 135, -135, 180):
                th_a = path["th"] + k
                s_a = servo_frame(d, th_a)
                if s_a is None:
                    continue
                a = unit(th_a)
                L = None
                for step in np.arange(0, d.max_slide + 1e-6, 1.0):
                    C0 = C1 - step * a
                    if not in_travel(d, C0):
                        break
                    sh = shell(d, C0, th_a)
                    if scene.inside([sh]) and not scene.occupied([sh]):
                        L = step
                        break
                if L is None:
                    continue
                C0 = C1 - L * a
                slide = [shell(d, C0 + f * L * a, th_a) for f in np.linspace(0, 1, max(2, int(L) + 1))]
                rot, turn = turn_shells(d, C1, th_a, path["th"])
                if not scene.inside(slide + rot):
                    continue
                pushed = (scene.hits(slide) | scene.hits(rot) | pushed0) - {i} - collected
                method = f"侧进转{turn:.0f}°" if turn <= 100 else f"前推转{turn:.0f}°"
                finish(method + ("" if kind == "对正" else kind), C0, C1, th_a, L, turn, path, pushed, gap, length,
                       turned, collected)
      if not any(not cd["method"].startswith("直套") for cd in cands):
          whys.append("旁边、前面也没有落勺的空地")
    if not cands:
        return {"i": i, "ok": False, "why": "; ".join(w_ for w_ in dict.fromkeys(whys) if w_)}
    return min(cands, key=lambda cd: (len(cd["pushed"]), cd["turn"], cd["time"]))


def flare_at(z):
    """四连杆手指在指尖上方 z (mm) 处往外撇多少 (11-25 晚 D435 实测, 张开 42: 15 mm 处 4.4, 21 mm 以上 ~10;
    15 mm 以下没测, 按线性到 0 算, 对夹爪偏宽松)"""
    if z <= 0:
        return 0.0
    if z <= 15:
        return 4.4 * z / 15
    if z <= 21:
        return 4.4 + (10 - 4.4) * (z - 15) / 6
    return 10.0


def gripper_block(scene, i, finger=8.5, fw=21.0, lift=8.5, skew=28.0, flare=False, tip_z=3.0):
    """对照: 现在的四连杆夹爪 (简化) 能不能夹起第 i 块。两根手指 (厚 finger, 宽 fw) 落在空地上 (离积木 clear),
    积木在两指中间 (全开每边留 clear, 少张开留 open_margin 5); 夹爪能转 (每 10°), 中点可以偏开 (沿手指宽度
    <= lift, 沿合拢方向 <= 3); 有平面的积木合拢方向和面的法向差 <= skew。不算手指外撇、墙的台阶、roll 偏心
    (对夹爪偏乐观); 夹起来就走, 不管路上"""
    d = scene.d
    poly = scene.blocks[i]["poly"]
    c = poly.mean(axis=0)
    normals = []
    if len(poly) <= 8:
        for k in range(len(poly)):
            e = poly[(k + 1) % len(poly)] - poly[k]
            normals.append((ang(e) + 90) % 180)
    for phi in np.arange(0, 180, 10.0):
        if normals and min(min(abs(phi - a) % 180, 180 - abs(phi - a) % 180) for a in normals) > skew:
            continue
        u, n = unit(phi), unit(phi + 90)
        along = (poly - c) @ u
        for gap, margin in ((53.9, d.clear), (46.5, 5.0), (41.5, 5.0), (35.4, 5.0)):
            for push in (0.0, 3.0, -3.0):
                lo, hi = along.min() - push, along.max() - push
                if lo < -(gap / 2 - margin) or hi > gap / 2 - margin:
                    continue
                for v in (0.0, 2.0, -2.0, 4.0, -4.0, 6.0, -6.0, lift, -lift):
                    m = c + v * n + push * u
                    if not in_travel(d, m):
                        continue
                    fingers = []
                    for sgn in (1, -1):
                        a0, a1 = sgn * gap / 2, sgn * (gap / 2 + finger)
                        fingers.append(np.array([m + a0 * u - fw / 2 * n, m + a1 * u - fw / 2 * n,
                                                 m + a1 * u + fw / 2 * n, m + a0 * u + fw / 2 * n]))
                    if not (scene.inside(fingers) and not scene.occupied(fingers)):
                        continue
                    if flare and not flare_clear(scene, i, m, u, n, gap, finger, fw, tip_z):
                        continue
                    return True
    return False


def flare_clear(scene, i, m, u, n, gap, finger, fw, tip_z):
    """手指外侧按旁边每块积木的高度加上外撇 (邻块顶 - 指尖), 再留 clear, 不能碰到它"""
    d = scene.d
    for sgn in (1, -1):
        a0 = sgn * gap / 2
        wide = sgn * (gap / 2 + finger + 10.0 + d.clear)
        probe = np.array([m + a0 * u - fw / 2 * n, m + wide * u - fw / 2 * n, m + wide * u + fw / 2 * n, m + a0 * u + fw / 2 * n])
        for j in scene.hits([probe]) - {i}:
            f = flare_at(scene.blocks[j]["height"] - tip_z)
            a1 = sgn * (gap / 2 + finger + f + d.clear)
            poly = np.array([m + a0 * u - fw / 2 * n, m + a1 * u - fw / 2 * n, m + a1 * u + fw / 2 * n, m + a0 * u + fw / 2 * n])
            if j in scene.hits([poly]):
                return False
    return True


def run_gripper(scene, per_block=7.5, budget=180.0, flare=False):
    """对照: 夹爪一块一块夹 (每块 per_block 秒, 11-26 实测 7~8.5 s), 夹不了为止"""
    steps, t = [], 0.0
    while True:
        todo = [i for i, b in enumerate(scene.blocks) if scene.alive[i] and not b["keep"]]
        ok = [i for i in todo if gripper_block(scene, i, flare=flare)]
        if not ok:
            break
        i = max(ok, key=lambda j: scene.blocks[j]["poly"][:, 0].max())  # 先夹前面的
        t += per_block
        steps.append({"i": i, "t_end": t})
        scene.remove(i)
    left = [i for i, b in enumerate(scene.blocks) if scene.alive[i] and not b["keep"]]
    return {"taken": len(steps), "total": len(steps) + len(left), "time": t,
            "in_budget": sum(1 for st in steps if st["t_end"] <= budget)}


def run(scene, start=(0.0, 0.0), budget=180.0):
    """一整盘: 每一轮挑一块收 (先收不碰别人的, 再收快的), 收不了为止"""
    pos = np.array(start, float)
    steps, t = [], 0.0
    while True:
        plans = [plan_block(scene, i, pos) for i, b in enumerate(scene.blocks) if scene.alive[i] and not b["keep"]]
        ok = [p for p in plans if p["ok"]]
        if not ok:
            break
        best = min(ok, key=lambda p: (len(p["pushed"]), -len(p["collected"]), p["time"]))
        best["alive"] = [j for j, a in enumerate(scene.alive) if a]
        t += best["time"]
        best["t_end"] = t
        steps.append(best)
        for j in [best["i"]] + best["collected"]:
            scene.alive[j] = False
        scene._rebuild()
        pos = np.array(best["E"])
    left = [plan_block(scene, i, pos) for i, b in enumerate(scene.blocks) if scene.alive[i] and not b["keep"]]
    return {"steps": steps, "left": left, "time": t,
            "taken": sum(1 + len(s["collected"]) for s in steps), "total": sum(1 for b in scene.blocks if not b["keep"]),
            "in_budget": sum(1 + len(s["collected"]) for s in steps if s["t_end"] <= budget)}


# ---------------------------------------------------------------- 积木形状 (identity 的拟合结果)

def load_rounds(root):
    """每一轮: [{"name", "kind", "pose", "params", "xyt"}, ...] (按 labels.json 的位置对上名字)"""
    root = Path(root)
    labels = json.loads((root / "labels.json").read_text())
    rounds = {}
    for r, marks in labels.items():
        f = root / r / "fit.json"
        if not isinstance(marks, list) or not f.exists():
            continue
        out = []
        for o in json.loads(f.read_text()):
            fit = o["fits"][0]
            name = min(marks, key=lambda m: (m[0] - o["x"]) ** 2 + (m[1] - o["y"]) ** 2)[2]
            out.append({"name": name, "kind": fit["kind"], "pose": fit["pose"], "params": fit["params"], "xyt": fit["xyt"]})
        rounds[r] = out
    return rounds


def footprint(o, xyt=None):
    solid = idn.make(o["kind"], o["params"], o["pose"])
    V = idn.model_vertices(solid, xyt if xyt is not None else o["xyt"], 0.0)
    hull = cv2.convexHull(V[:, :2].astype(np.float32)).reshape(-1, 2).astype(float)
    return hull, float(solid.V[:, 2].max())


def library(rounds):
    """名字 -> [(在原点、不转的底面轮廓, 高), ...] (每次看到的摆法都算一种)"""
    lib = {}
    for obs in rounds.values():
        for o in obs:
            poly, h = footprint(o, (0.0, 0.0, 0.0))
            lib.setdefault(o["name"], []).append((poly - poly.mean(axis=0), h))
    return lib


def random_scene(d, lib, n, keep, rng, pile):
    """n 块要收的 (最多 6 组, 每组至少 2 块) + keep 块不收的 (单独一块), 随机摆在平底上 (不叠, 可以贴着)"""
    names = sorted(lib)
    groups = min(6, n // 2)
    chosen = list(rng.choice(names, size=groups, replace=False))
    counts = [2] * groups
    for _ in range(n - 2 * groups):
        counts[rng.integers(groups)] += 1
    todo = [(nm, False) for nm, cnt in zip(chosen, counts) for _ in range(cnt)]
    rest = [nm for nm in names if nm not in chosen] or names
    todo += [(rng.choice(rest), True) for _ in range(keep)]
    rng.shuffle(todo)
    x0, y0, x1, y1 = d.floor
    for _attempt in range(50):
        blocks = []
        sc = Scene(d, [])
        center = np.array([rng.uniform(x0 + 20, x1 - 20), rng.uniform(y0 + 40, y1 - 40)])
        ok = True
        for nm, kp in todo:
            shapes = lib[nm]
            placed = False
            for _try in range(600):
                poly0, h = shapes[rng.integers(len(shapes))]
                a = rng.uniform(0, 2 * math.pi)
                rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
                p = center + rng.normal(0, 38, 2) if pile else np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
                poly = poly0 @ rot.T + p
                if poly[:, 0].min() < x0 or poly[:, 0].max() > x1 or poly[:, 1].min() < y0 or poly[:, 1].max() > y1:
                    continue
                rs, cs, m, _ = sc._cells([poly])
                if (sc.labels[rs, cs][m] > 0).any():
                    continue
                blocks.append({"poly": poly, "name": str(nm), "keep": bool(kp), "height": h})
                sc.labels[rs, cs][m] = len(blocks)
                placed = True
                break
            if not placed:
                ok = False
                break
        if ok:
            return blocks
    return None


# ---------------------------------------------------------------- 画图

COLORS = {"深蓝": (35, 60, 150), "浅蓝": (140, 200, 240), "蓝": (50, 100, 215), "白": (238, 238, 238), "黄": (240, 205, 50),
          "橙": (245, 135, 40), "红": (215, 45, 40), "绿": (60, 165, 80)}


def color_of(name):
    for k, col in COLORS.items():
        if name.startswith(k):
            return col
    return (150, 150, 150)


def font(size):
    from PIL import ImageFont
    for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/truetype/arphic/uming.ttc"):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def draw(d, blocks, res, title):
    """俯视图 (和相机画面一样: 洞口在下, +Y 在左), 每一步一格。
    绿带: 拉过去扫过的地方; 蓝线: 落勺的地方; 蓝块: 开始拉时的勺子; 粉框: 这一块; 橙框: 被碰动的"""
    from PIL import Image, ImageDraw
    s = 2.4
    x0, y0, x1, y1 = d.floor
    X0, X1 = x0 - 12, d.crest + 40
    Y0, Y1 = y0 - 12, y1 + 12
    W, H = int((Y1 - Y0) * s), int((X1 - X0) * s) + 46

    def to(p):
        return [((Y1 - q[1]) * s, (q[0] - X0) * s + 40) for q in p]

    panels = []
    steps = res["steps"]
    taken = {q["i"] for q in steps} | {j for q in steps for j in q["collected"]}
    for k, st in enumerate(steps + [None]):
        im = Image.new("RGB", (W, H), (255, 255, 255))
        dr = ImageDraw.Draw(im, "RGBA")
        a = d.allow
        dr.polygon(to([(x0 - a, y0 - a), (x0 - a, y1 + a), (x1, y1 + a), (x1, y0 - a)]), fill=(236, 238, 241))
        dr.polygon(to([(x0, y0), (x0, y1), (x1, y1), (x1, y0)]), fill=(222, 225, 230))
        dr.polygon(to([(x1, y0 - a), (x1, y1 + a), (d.crest, y1 + a), (d.crest, y0 - a)]), fill=(205, 215, 195))
        ey0, ey1 = d.mouth
        dr.polygon(to([(d.crest, ey0), (d.crest, ey1), (X1, ey1), (X1, ey0)]), fill=(70, 70, 70))
        alive = st["alive"] if st else [j for j in range(len(blocks)) if j not in taken]
        if st:
            for p in st["corridor"]:
                dr.polygon(to(p), fill=(80, 200, 120, 60))
        for j in alive:
            bb = blocks[j]
            outline, width = (0, 0, 0), 1
            if st and (j == st["i"] or j in st["collected"]):
                outline, width = (230, 0, 160), 4
            elif st and j in st["pushed"]:
                outline, width = (255, 120, 0), 4
            dr.polygon(to(bb["poly"]), fill=color_of(bb["name"]) + ((90,) if bb["keep"] else (255,)),
                       outline=outline, width=width)
        if st:
            dr.polygon(to(shell(d, st["C0"], st["th_a"])), outline=(30, 60, 220), width=2)
            dr.polygon(to(shell(d, st["C1"], st["th_pull"])), fill=(30, 60, 220, 130))
            head = f"第 {k + 1} 趟 {st['name']}" + (f" x{1 + len(st['collected'])}" if st["collected"] else "") + f": {st['method']}"
            if st["slide"] > 0:
                head += f" (平移 {st['slide']:.0f})"
            sub = (f"碰动 {len(st['pushed'])}" + ("(" + "、".join(st["pushed_names"]) + ")" if st["pushed"] else "")
                   + f"  勺背离底 {st['gap']:.0f}/高 {st['height']:.0f}  {st['time']:.1f} s 累计 {st['t_end']:.0f} s")
        else:
            head = f"{title}: 收了 {res['taken']}/{res['total']}, {res['time']:.0f} s"
            sub = ("剩下: " + "; ".join(f"{blocks[q['i']]['name']} {q['why']}" for q in res["left"][:2])) if res["left"] else "全收完"
        dr.text((6, 2), head, fill=(0, 0, 0), font=font(15))
        dr.text((6, 21), sub[:64], fill=(60, 60, 60), font=font(12))
        panels.append(im)
    cols = 4
    rows = (len(panels) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (W + 6), rows * (H + 6)), (255, 255, 255))
    for k, p in enumerate(panels):
        sheet.paste(p, ((k % cols) * (W + 6), (k // cols) * (H + 6)))
    return sheet


# ---------------------------------------------------------------- 主程序

def summarize(results):
    taken = sum(r["taken"] for r in results)
    total = sum(r["total"] for r in results)
    steps = [s for r in results for s in r["steps"]]
    methods = {}
    for s in steps:
        key = s["method"][:2]
        methods[key] = methods.get(key, 0) + 1
    reasons = {}
    for r in results:
        for q in r["left"]:
            for part in q["why"].split("; "):
                key = part.split(" (")[0].split("有 ")[0]
                reasons[key] = reasons.get(key, 0) + 1
    gaps = np.array([s["gap"] for s in steps]) if steps else np.zeros(0)
    low = sum(1 for s in steps if s["gap"] > 0.5 * s["height"])
    return {
        "scenes": len(results),
        "coverage": round(float(np.mean([r["coverage"] for r in results])), 2) if results else None,
        "taken": f"{taken}/{total} ({100.0 * taken / max(total, 1):.0f}%)",
        "all_cleared": f"{sum(1 for r in results if r['taken'] == r['total'])}/{len(results)}",
        "in_3min": f"{sum(r['in_budget'] for r in results)}/{total}",
        "s_per_block": round(float(sum(s["time"] for s in steps) / taken), 2) if steps else None,
        "pushed_per_block": round(float(np.mean([len(s["pushed"]) for s in steps])), 2) if steps else None,
        "picks_pushing_none": f"{sum(1 for s in steps if not s['pushed'])}/{len(steps)}",
        "trips_with_mates": f"{sum(1 for s in steps if s['collected'])}/{len(steps)}",
        "methods": methods,
        "gap_median_max": [round(float(np.median(gaps)), 1), round(float(gaps.max()), 1)] if len(gaps) else None,
        "gap_over_half_height": f"{low}/{len(steps)}",
        "left_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
    }


def _one(args):
    d, blocks, title, out = args
    sc = Scene(d, [dict(b) for b in blocks])
    if out in ("gripper", "gripper_flare"):
        res = run_gripper(sc, flare=out == "gripper_flare")
        x0, y0, x1, y1 = d.floor
        res["coverage"] = sum(cv2.contourArea(b["poly"].astype(np.float32)) for b in blocks) / ((x1 - x0) * (y1 - y0))
        return res
    res = run(sc)
    x0, y0, x1, y1 = d.floor
    res["coverage"] = sum(cv2.contourArea(b["poly"].astype(np.float32)) for b in blocks) / ((x1 - x0) * (y1 - y0))
    if out:
        draw(d, blocks, res, title).save(out)
    for s in res["steps"]:
        s.pop("corridor", None)
    return res


def design_from(args):
    kw = {}
    for name in ("r_in", "allow", "entrance_w", "slope_h", "ramp", "shelf"):
        v = getattr(args, name)
        if v is not None:
            kw[name] = v
    if args.servo is not None:
        kw["servo"] = tuple(args.servo)
    if args.deflect:
        kw["deflect"] = True
    if args.floor is not None:
        kw["floor"] = tuple(args.floor)
    return replace(Design(), **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("real", "random"))
    ap.add_argument("data", help="identity 的数据 (labels.json + 每轮的 fit.json)")
    ap.add_argument("--out", default="exp/scoop")
    ap.add_argument("--tag", default="", help="结果文件名加个前缀 (比较不同设计)")
    ap.add_argument("--n", type=int, default=14, help="random: 每盘多少块要收的")
    ap.add_argument("--keep", type=int, default=0, help="random: 另外多少块不收的 (单独一块的)")
    ap.add_argument("--scenes", type=int, default=100)
    ap.add_argument("--pile", action="store_true", help="random: 堆在一处 (倒一把), 不是摊开")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--draw", type=int, default=4, help="random: 画前几盘")
    ap.add_argument("--r-in", dest="r_in", type=float)
    ap.add_argument("--servo", type=float, nargs=2, metavar=("LO", "HI"))
    ap.add_argument("--allow", type=float)
    ap.add_argument("--ramp", type=float)
    ap.add_argument("--slope-h", dest="slope_h", type=float)
    ap.add_argument("--entrance-w", dest="entrance_w", type=float)
    ap.add_argument("--shelf", type=float)
    ap.add_argument("--deflect", action="store_true", help="勺子外壁能把路边的积木拨开 (见 Design.deflect)")
    ap.add_argument("--floor", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--gripper", action="store_true", help="对照: 同样的托盘用 (简化的) 四连杆夹爪夹")
    ap.add_argument("--flare", action="store_true", help="--gripper 时手指外侧加上实测的外撇 (按邻块高度)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()
    d = design_from(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rounds = load_rounds(args.data)
    tag = args.tag + ("real" if args.mode == "real" else f"{'pile' if args.pile else 'spread'}_n{args.n}_k{args.keep}")

    jobs = []
    if args.mode == "real":
        for r, obs in sorted(rounds.items()):
            blocks, off = [], []
            for o in obs:
                poly, h = footprint(o)
                if poly[:, 0].max() > d.floor[2]:
                    off.append(o["name"])  # 新托盘里这里是坡
                    continue
                blocks.append({"poly": poly, "name": o["name"], "keep": False, "height": h})
            if off:
                print(f"{r}: 新托盘里在坡上、不算: {'、'.join(off)}")
            jobs.append((d, blocks, r, str(out / f"{tag}_{r}.png")))
    else:
        lib = library(rounds)
        rng = np.random.default_rng(args.seed)
        for k in range(args.scenes):
            blocks = random_scene(d, lib, args.n, args.keep, rng, args.pile)
            if blocks is None:
                print(f"第 {k} 盘摆不下 {args.n + args.keep} 块, 跳过")
                continue
            jobs.append((d, blocks, f"{tag} #{k}", str(out / f"{tag}_{k:03d}.png") if k < args.draw else None))
    if args.gripper:
        jobs = [(d_, b_, t_, "gripper_flare" if args.flare else "gripper") for d_, b_, t_, _o in jobs]
        with Pool(args.workers) as pool:
            results = pool.map(_one, jobs)
        g = {"scenes": len(results),
             "coverage": round(float(np.mean([r["coverage"] for r in results])), 2) if results else None,
             "taken": f"{sum(r['taken'] for r in results)}/{sum(r['total'] for r in results)}",
             "all_cleared": f"{sum(1 for r in results if r['taken'] == r['total'])}/{len(results)}",
             "in_3min": f"{sum(r['in_budget'] for r in results)}/{sum(r['total'] for r in results)}"}
        print(json.dumps(g, ensure_ascii=False))
        (out / f"summary_{tag}_gripper{'_flare' if args.flare else ''}.json").write_text(json.dumps(g, ensure_ascii=False, indent=1))
        return
    with Pool(args.workers) as pool:
        results = pool.map(_one, jobs)
    for (_, blocks, title, _), res in zip(jobs, results):
        if args.mode == "real" or len(results) <= 10:
            seq = " -> ".join(f"{s['name']}[{s['method']}{'' if not s['pushed'] else ' 碰' + str(len(s['pushed']))}"
                              f"{'' if s['gap'] < 3 else f' 背空{s['gap']:.0f}'}]" for s in res["steps"])
            print(f"{title}: 收 {res['taken']}/{res['total']}, {res['time']:.1f} s: {seq}")
            for q in res["left"]:
                print(f"    剩 {blocks[q['i']]['name']}: {q['why']}")
    summary = {"design": asdict(d), "mode": args.mode, "n": args.n, "keep": args.keep, "pile": args.pile,
               "summary": summarize(results)}
    print(json.dumps(summary["summary"], ensure_ascii=False, indent=1))
    (out / f"summary_{tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
