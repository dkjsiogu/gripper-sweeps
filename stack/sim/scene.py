"""随机摆放的积木场景 + 相机可见性。坐标: 龙门 XY (mm), 高度从托盘底面往上。"""
import math

import numpy as np


def rect(a, b):
    return [(-a / 2, -b / 2), (a / 2, -b / 2), (a / 2, b / 2), (-a / 2, b / 2)]


def ngon(r, n, a0=0.0):
    return [(r * math.cos(a0 + 2 * math.pi * k / n), r * math.sin(a0 + 2 * math.pi * k / n)) for k in range(n)]


# (类别, 权重, [(姿态名, 轮廓, 高, 棱 (None 或两端点))])。尺寸按 40 mm 正方形范围约束设定
LIB = [
    ("cube40", 2.0, [("", rect(40, 40), 40, None)]),
    ("cube30", 0.7, [("", rect(30, 30), 30, None)]),
    ("slab", 1.2, [("flat", rect(40, 40), 20, None), ("flat", rect(40, 40), 20, None), ("edge", rect(40, 20), 40, None)]),
    ("bar", 1.0, [("a", rect(40, 28), 24, None), ("b", rect(40, 24), 28, None), ("c", rect(28, 24), 40, None)]),
    ("cyl30", 1.0, [("up", ngon(15, 16), 40, None), ("lie", rect(40, 30), 30, None)]),
    ("cyl40", 1.0, [("up", ngon(20, 16), 40, None), ("lie", rect(40, 40), 40, None)]),
    ("hex", 1.0, [("up", ngon(20, 6), 40, None), ("lie", rect(40, 40), 34.6, None)]),
    ("pent", 1.0, [("up", ngon(20, 5), 38, None), ("lie", rect(38, 38), 35, None)]),
    ("tri", 1.5, [("up", ngon(20.2, 3), 38, None), ("lie", rect(38, 35), 30.3, ((-19, 0), (19, 0)))]),
    ("pyr", 0.6, [("", rect(35, 35), 35, None)]),
    ("tube", 0.5, [("", ngon(17.5, 16), 20, None)]),
]


# 尖顶货物 (锥体) 多放一些: 四棱锥、圆锥 (Ø40 高 40)、三棱锥 (正四面体, 棱 38)。run.py 的 _pt 方案才用
LIB_PT = [k for k in LIB if k[0] != "pyr"] + [
    ("pyr", 1.0, [("", rect(35, 35), 35, None)]),
    ("cone", 1.0, [("", ngon(20, 16), 40, None)]),
    ("tet", 1.0, [("", ngon(21.94, 3), 31.0, None)]),
]
POINTED = False


def world(poly, x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * u - s * v, y + s * u + c * v) for u, v in poly]


def _axes(p):
    for i in range(len(p)):
        a, b = p[i], p[(i + 1) % len(p)]
        yield (b[1] - a[1], a[0] - b[0])


def overlap(p, q, gap=0.0):
    for ax, ay in list(_axes(p)) + list(_axes(q)):
        n = math.hypot(ax, ay) or 1.0
        ax, ay = ax / n, ay / n
        pa = [x * ax + y * ay for x, y in p]
        qa = [x * ax + y * ay for x, y in q]
        if max(pa) + gap <= min(qa) or max(qa) + gap <= min(pa):
            return False
    return True


def inside_floor(poly, floor):
    x0, y0, x1, y1 = floor["rect"]
    cut = floor.get("cut")  # (a, b, c): a*x + b*y <= c
    for x, y in poly:
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            return False
        if cut and cut[0] * x + cut[1] * y > cut[2]:
            return False
    return True


def sample_block(rng):
    lib = LIB_PT if POINTED else LIB
    w = np.array([k[1] for k in lib])
    name, _, poses = lib[rng.choice(len(lib), p=w / w.sum())]
    pose, poly, h, ridge = poses[rng.integers(len(poses))]
    return {"type": name, "pose": pose, "poly": poly, "h": h, "ridge": ridge}


def push_out(p, q, gap=0.0):
    """两个凸多边形重叠时, 把 p 挪开的最小平移 (SAT); 不重叠返回 None"""
    best = None
    for ax, ay in list(_axes(p)) + list(_axes(q)):
        n = math.hypot(ax, ay) or 1.0
        ax, ay = ax / n, ay / n
        pa = [x * ax + y * ay for x, y in p]
        qa = [x * ax + y * ay for x, y in q]
        o1 = max(pa) + gap - min(qa)
        o2 = max(qa) + gap - min(pa)
        if o1 <= 0 or o2 <= 0:
            return None
        d, sign = (o1, -1) if o1 < o2 else (o2, 1)
        if best is None or d < best[0]:
            best = (d, sign * ax, sign * ay)
    return best[1] * best[0], best[2] * best[0]


def keep_inside(poly, floor):
    """整块平移回平底里: (dx, dy)"""
    x0, y0, x1, y1 = floor["rect"]
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    dx = max(0.0, x0 - min(xs)) - max(0.0, max(xs) - x1)
    dy = max(0.0, y0 - min(ys)) - max(0.0, max(ys) - y1)
    cut = floor.get("cut")
    if cut:
        a, b, c = cut
        n = math.hypot(a, b)
        over = max((a * (x + dx) + b * (y + dy) - c) / n for x, y in poly)
        if over > 0:
            dx -= over * a / n
            dy -= over * b / n
    return dx, dy


def make_scene(rng, n, floor, clump=None, iters=600, shapes=None):
    """随机摆放: 随机位置随机朝向撒下去, 重叠的互相推开 (可以挨着)。推不开 = 这个盘放不下 (得叠起来), 返回 None"""
    x0, y0, x1, y1 = floor["rect"]
    shapes = shapes or [sample_block(rng) for _ in range(n)]
    blocks = []
    for b in shapes:
        if clump:
            x, y = rng.normal((x0 + x1) / 2, clump), rng.normal((y0 + y1) / 2, clump)
        else:
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        yaw = rng.uniform(0, 2 * math.pi)
        blocks.append([b, x, y, yaw, world(b["poly"], x, y, yaw)])

    def move(k, dx, dy):
        k[1] += dx
        k[2] += dy
        k[4] = [(a + dx, c + dy) for a, c in k[4]]

    for k in blocks:
        move(k, *keep_inside(k[4], floor))
    radius = [max(math.hypot(u, v) for u, v in k[0]["poly"]) for k in blocks]
    for it in range(iters):
        dirty = False
        for i in rng.permutation(len(blocks)):
            for j in range(len(blocks)):
                if i == j:
                    continue
                if (blocks[i][1] - blocks[j][1]) ** 2 + (blocks[i][2] - blocks[j][2]) ** 2 > (radius[i] + radius[j] + 0.5) ** 2:
                    continue
                v = push_out(blocks[i][4], blocks[j][4], 0.4)
                if v is None:
                    continue
                dirty = True
                jit = rng.normal(0, 0.3, 2)
                move(blocks[i], v[0] * 0.55 + jit[0], v[1] * 0.55 + jit[1])
                move(blocks[j], -v[0] * 0.55, -v[1] * 0.55)
                move(blocks[i], *keep_inside(blocks[i][4], floor))
                move(blocks[j], *keep_inside(blocks[j][4], floor))
        if not dirty:
            break
    else:
        return None
    out = []
    for b, x, y, yaw, poly in blocks:
        if not inside_floor([(a - 0.05 * np.sign(a - x), c - 0.05 * np.sign(c - y)) for a, c in poly], floor):
            return None
        ridge = world(b["ridge"], x, y, yaw) if b["ridge"] else []
        out.append({**b, "x": float(x), "y": float(y), "yaw": float(yaw),
                    "footprint": [(float(a), float(c)) for a, c in poly], "ridge_w": ridge})
    return out


# ---------------------------------------------------------------- 相机
class Camera:
    """D435 彩色内参; pos: (X, Y, 离底面高), look: 注视点 (X, Y, 高)"""

    def __init__(self, pos, look, fx=909.6, fy=909.6, w=1280, h=720, cx=638.9, cy=378.5, up_hint=(1.0, 0.0, 0.0)):
        self.c = np.asarray(pos, float)
        f = np.asarray(look, float) - self.c
        f /= np.linalg.norm(f)
        # 画面长边沿 Y: 画面向右 = -Y (和现在装法一样), 画面向下 = 离相机近的一侧
        right = np.cross(f, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(right) < 1e-6:
            right = np.array([0.0, -1.0, 0.0])
        right /= np.linalg.norm(right)
        if right[1] > 0:
            right = -right
        down = np.cross(f, right)
        if down[0] * 1.0 < 0:
            down, right = -down, -right
        self.R = np.stack([right, down, f])
        self.k = (fx, fy, cx, cy, w, h)

    def project(self, pts):
        q = (pts - self.c) @ self.R.T
        fx, fy, cx, cy, _, _ = self.k
        return np.stack([fx * q[:, 0] / q[:, 2] + cx, fy * q[:, 1] / q[:, 2] + cy], 1), q[:, 2]

    def in_view(self, pts, margin=4):
        uv, z = self.project(pts)
        _, _, _, _, w, h = self.k
        return (z > 0) & (uv[:, 0] > margin) & (uv[:, 0] < w - margin) & (uv[:, 1] > margin) & (uv[:, 1] < h - margin)


def _planes(poly, h):
    """凸棱柱的外法向半平面 n.p <= d"""
    p = np.asarray(poly, float)
    cx, cy = p.mean(0)
    ns, ds = [], []
    for i in range(len(p)):
        a, b = p[i], p[(i + 1) % len(p)]
        n = np.array([b[1] - a[1], a[0] - b[0]])
        n /= np.linalg.norm(n)
        if n @ (np.array([cx, cy]) - a) > 0:
            n = -n
        ns.append((n[0], n[1], 0.0))
        ds.append(n @ a)
    ns.append((0.0, 0.0, 1.0))
    ds.append(h)
    ns.append((0.0, 0.0, -1.0))
    ds.append(0.0)
    return np.array(ns), np.array(ds)


def blocked(c, pts, poly, h):
    """从 c 看 pts 的线段是否穿过这个棱柱"""
    n, d = _planes(poly, h)
    ray = pts - c  # (P, 3)
    denom = ray @ n.T  # (P, K)
    num = d - n @ c  # (K,)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = num / denom
    enter = np.where(denom < -1e-12, t, -np.inf).max(1)
    leave = np.where(denom > 1e-12, t, np.inf).min(1)
    parallel_out = ((np.abs(denom) <= 1e-12) & (num < 0)).any(1)
    return (~parallel_out) & (enter < leave) & (leave > 0) & (enter < 0.995)


def top_samples(b, m=7):
    p = np.asarray(b["footprint"], float)
    c = p.mean(0)
    lo, hi = p.min(0), p.max(0)
    xs = np.linspace(lo[0], hi[0], m)
    ys = np.linspace(lo[1], hi[1], m)
    g = np.array([(x, y) for x in xs for y in ys])
    shrunk = c + (p - c) * 0.9
    ok = np.ones(len(g), bool)
    for i in range(len(shrunk)):
        a, bb = shrunk[i], shrunk[(i + 1) % len(shrunk)]
        e = bb - a
        side = e[0] * (g[:, 1] - a[1]) - e[1] * (g[:, 0] - a[0])
        ref = e[0] * (c[1] - a[1]) - e[1] * (c[0] - a[0])
        ok &= side * ref >= 0
    g = g[ok]
    return np.c_[g, np.full(len(g), b["h"] - 0.2)]


def visibility(cam, blocks):
    """每块顶面看得见的比例 (在画面里且没被别的块挡)"""
    out = []
    for i, b in enumerate(blocks):
        pts = top_samples(b)
        vis = cam.in_view(pts)
        for j, o in enumerate(blocks):
            if j == i or not vis.any():
                continue
            vis &= ~blocked(cam.c, pts, o["footprint"], o["h"])
        out.append(float(vis.mean()) if len(pts) else 0.0)
    return out
