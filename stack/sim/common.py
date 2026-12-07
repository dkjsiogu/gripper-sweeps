"""夹爪几何和独立的三维碰撞检查 (仿真用)。

坐标: 龙门指令 XY (mm); 高度从托盘平底往上 (mm)。积木 = 从 z0 到 top 的凸柱体。
和规划器 (reach.cpp) 是两套代码: 规划器按条带交集算整条路, 这里沿轨迹每约 1 mm 取一个点, 用分离轴算插进去多深。
"""
import math

import numpy as np

# 手指: 铝 2 + 胶垫 0.5, 宽 14, 指尖以上自由长 50, 上面指座处再有 12
FINGER_T = 2.5
FINGER_W = 14.0
FINGER_FREE = 50.0
FINGER_MOUNT = 12.0
OPEN, CLOSED = 50.0, 2.0

# 本体长方体 (gripper3d.py 的外形取包围盒): [跟法, u0, u1, w0, w1, z0, z1], z 从指尖往上 (指长 50 时)
#   跟法 1 = 跟着一侧手指走 (u 从手指内面量起, 另一侧转 180 度对称); 0 = 跟 roll 转; 2 = 不跟 roll
BODY = [
    [1, 2.5, 10.5, -7, 7, 50, 61.5],
    [1, 2.5, 15.25, 7, 14.3, 58, 62],
    [1, -7.25, 15.25, 14.3, 31.5, 58, 68.5],
    [1, -29, 8, 8, 14.3, 58, 68],
    [0, -45, 45, -33, 33, 70, 74],
    [0, -42, 8, 19.5, 26.5, 65, 70],
    [0, -8, 42, -26.5, -19.5, 65, 70],
    [0, -17, 37, -10, 10, 74, 112],
    [0, -20, 20, -16, 16, 74, 120],
    [2, -10, 30, -10, 10, 120, 161],
]


def body_boxes(finger_free=FINGER_FREE):
    """指长改了, 本体整体跟着上下挪"""
    d = finger_free - FINGER_FREE
    return [[r[0], r[1], r[2], r[3], r[4], r[5] + d, r[6] + d] for r in BODY]


def rect_uw(u0, u1, w0, w1, phi):
    c, s = math.cos(phi), math.sin(phi)
    return np.array([(u * c - w * s, u * s + w * c) for u, w in ((u0, w0), (u1, w0), (u1, w1), (u0, w1))])


def parts(g, gap, roll):
    """张开到 gap、roll 舵机角时整个夹爪: [(相对夹爪中点的轮廓, z0, z1, 名字)]"""
    phi = math.radians(roll - g["roll_offset"])
    hw = g["finger_width"] / 2
    t = g["finger"]
    top = g["finger_length"] + g["finger_mount"]
    out = []
    for sign in (1, -1):
        a, b = sign * gap / 2, sign * (gap / 2 + t)
        out.append((rect_uw(min(a, b), max(a, b), -hw, hw, phi), 0.0, top, "手指"))
    rows = np.asarray(g["body_boxes"], float).reshape(-1, 7)
    for mode, u0, u1, w0, w1, z0, z1 in rows:
        if mode == 1:
            out.append((rect_uw(gap / 2 + u0, gap / 2 + u1, w0, w1, phi), z0, z1, "指座"))
            out.append((rect_uw(-gap / 2 - u1, -gap / 2 - u0, -w1, -w0, phi), z0, z1, "指座"))
        elif mode == 2:  # 挂在 roll 轴上, 相对夹爪中点反着偏心挪
            ex, ey = g.get("roll_ecc_x", 0.0), g.get("roll_ecc_y", 0.0)
            d = math.radians(roll - g["default_roll"])
            c, s = math.cos(d), math.sin(d)
            out.append((rect_uw(u0, u1, w0, w1, 0.0) - np.array([ex * c - ey * s, ex * s + ey * c]), z0, z1, "本体"))
        else:
            out.append((rect_uw(u0, u1, w0, w1, phi), z0, z1, "本体"))
    return out


def jaw_of(g, cmd, roll):
    ex, ey = g.get("roll_ecc_x", 0.0), g.get("roll_ecc_y", 0.0)
    d = math.radians(roll - g["default_roll"])
    c, s = math.cos(d) - 1, math.sin(d)
    return np.array([cmd[0] + ex * c - ey * s, cmd[1] + ex * s + ey * c])


def depth(p, q):
    """两个凸多边形插进去多深 (分离轴最小重叠量); 不重叠返回 0"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    best = math.inf
    for poly in (p, q):
        e = np.roll(poly, -1, axis=0) - poly
        n = np.stack([e[:, 1], -e[:, 0]], 1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        a, b = p @ n.T, q @ n.T
        o = np.minimum(a.max(0) - b.min(0), b.max(0) - a.min(0))
        m = o.min()
        if m <= 0:
            return 0.0
        best = min(best, m)
    return float(best)


class Checker:
    """沿轨迹查碰撞。blocks: [{id, footprint, z0, h}] (h = 顶高, 离平底)"""

    def __init__(self, blocks, tol=0.3):
        self.blocks = blocks
        self.tol = tol
        self.poly = {b["id"]: np.asarray(b["footprint"], float) for b in blocks}
        self.center = {k: p.mean(0) for k, p in self.poly.items()}
        self.radius = {k: np.linalg.norm(p - self.center[k], axis=1).max() for k, p in self.poly.items()}
        self.hits = {}  # (阶段, 积木 id) -> (最深, 夹爪部位)

    def at(self, stage, pts, jaw, tip, skip=()):
        """pts = parts(...) 的结果 (或同格式), 夹爪中点在 jaw, 指尖高 tip"""
        for poly, z0, z1, name in pts:
            c = poly.mean(0) + jaw
            r = np.linalg.norm(poly - poly.mean(0), axis=1).max()
            for b in self.blocks:
                i = b["id"]
                if i in skip:
                    continue
                zov = min(tip + z1, b["h"]) - max(tip + z0, b.get("z0", 0.0))
                if zov <= self.tol:
                    continue
                dx, dy = self.center[i] - c
                if dx * dx + dy * dy > (r + self.radius[i]) ** 2:
                    continue
                d = min(depth(poly + jaw, self.poly[i]), zov)
                if d > self.tol:
                    key = (stage, i)
                    if d > self.hits.get(key, (0, ""))[0]:
                        self.hits[key] = (d, name)

    def move(self, stage, pts, a, b, tip, skip=(), step=1.0):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        for k in range(n + 1):
            self.at(stage, pts, a + (b - a) * k / n, tip, skip)

    def lift(self, stage, pts, jaw, t0, t1, skip=(), step=1.5):
        n = max(1, int(math.ceil(abs(t1 - t0) / step)))
        for k in range(n + 1):
            self.at(stage, pts, jaw, t0 + (t1 - t0) * k / n, skip)


def trapezoid(d, v, a):
    d = abs(d)
    if d <= 0:
        return 0.0
    return 2 * math.sqrt(d / a) if d < v * v / a else d / v + v / a
