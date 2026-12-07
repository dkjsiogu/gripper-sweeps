#!/usr/bin/env python3
"""夹 + 拉回 合在一个 2D 物理仿真里 (12-07)。托盘 = 12-05 斜角托盘 + 切线前一条小坡; 爪子 = STEP 钳形爪调尺寸。

坐标: 仿真用龙门坐标转 45° 的 F: u = (x + y)/√2 朝投放口, v = (y - x)/√2。
  scoop / scoop_sim / claw_sim 里 "x 朝洞口" 的代码 (坡上往回滑的力、过坡顶掉下去) 在 F 里照用。
托盘 (gen/geom.py 12-05): 平底 x -20~150, y -18~163, 投放角切在 x + y = 236, 四周 45° 斜墙。
  改的地方: 切线上原来 4 mm 的挡边换成小坡: 平底在切线前 ramp_len 开始往上, 到切线高 slope_h (= 坡顶),
  过了坡顶就是漏斗 (12-05 的投放角, 喉口中心 (138, 145))。整条切线 (长 109) 都是口。积木只摆在坡脚以内。
龙门: 转轴 (roll) 能到 x 0~138, y 0~145。

爪子 (工具坐标: +x = 沿销轴 = 爪宽方向, +y = 合拢方向; 俯视):
  两片手指 = 两块板, 沿 x 长 L (爪宽), 厚 T, 内面中间在 y = ±g/2 (g = 开口, 最大 G_OPEN)。
  包围: 内面做成弧 (两头比中间往里多 S); 两头可以加往里的唇边 (前 HOOK_F / 后 HOOK_B, 沿 x 厚 LIP_T, 外侧斜面导入)。
  前端 (+x) 外侧倒角 TIP (横着套进去时把邻块往外拨)。转轴在板中心 -x 方向 OFF (沿销轴偏心)。
  ELBOW > 0: 爪臂比手指外面多出来多少 (3D: 只挡比 ELBOW_H 高的邻块; 只在规划里查)。
一趟 = 进 + 合拢 + 出:
  进: 上 = 张开竖直落到积木两边 (两边要有空地); 前 = 落在积木前面空地, 沿 +x 横着套进去 (楔形尖把邻块拨开)。
  出: 抬 = 抬起来移到喉口上松开 (要夹得住: 两片都碰到、积木重心在夹住的那段里、四面体不抬 (MU_PAD < 0.75));
      拉 = 合着拖过坡顶 (爪子底一直在坡顶高度), 拖的方向沿板 (顺) 或者垂直板 (横: 一片在前一片在后 = 前后包围);
      挪 = 收不了的拖开 20 / 40 mm, 挪完在模型里要能收。
规划: 所有 (积木, 朝向, 位置, 进, 出) 先按几何排 (拖的路上有几块别的类、挤动几块、抬优先、用时),
  再在模型里试 3 次 (第一次照看到的, 后两次加识别误差); 3/3 的先做, 没有就 2/3。
  run_combo.py 批量 (云端), gen/combo_trace.py 录一盘给 3D 回放。
"""
import copy
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pymunk

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claw_sim as cs  # noqa: E402
import scoop as sc  # noqa: E402
import scoop_sim as ss  # noqa: E402

DT, FPS = ss.DT, ss.FPS
R2 = math.sqrt(2.0)


# ---------------------------------------------------------------- 坐标

def to_F(p):
    p = np.asarray(p, float)
    return np.stack([(p[..., 0] + p[..., 1]) / R2, (p[..., 1] - p[..., 0]) / R2], axis=-1)


def to_G(q):
    q = np.asarray(q, float)
    return np.stack([(q[..., 0] - q[..., 1]) / R2, (q[..., 0] + q[..., 1]) / R2], axis=-1)


def ang_G(th_F):
    """F 里的角度 -> 龙门里的角度"""
    return th_F + 45.0


def in_convex(poly, p, eps=1e-6):
    """p 在逆时针凸多边形里 (含边)"""
    poly = np.asarray(poly, float)
    a, b = poly, np.roll(poly, -1, axis=0)
    e = b - a
    r = np.asarray(p, float) - a
    return bool(np.all(e[:, 0] * r[:, 1] - e[:, 1] * r[:, 0] >= -eps * np.hypot(e[:, 0], e[:, 1])))


def all_in_convex(poly, pts, eps=1e-6):
    poly = np.asarray(poly, float)
    a, b = poly, np.roll(poly, -1, axis=0)
    e = b - a
    pts = np.asarray(pts, float)
    r = pts[:, None, :] - a[None]
    cr = e[None, :, 0] * r[..., 1] - e[None, :, 1] * r[..., 0]
    return bool(np.all(cr >= -eps * np.hypot(e[:, 0], e[:, 1])[None]))


def offset_convex(poly, dist):
    """逆时针凸多边形每条边往外推 dist"""
    poly = np.asarray(poly, float)
    n = len(poly)
    lines = []
    for k in range(n):
        a, b = poly[k], poly[(k + 1) % n]
        e = (b - a) / np.hypot(*(b - a))
        nrm = np.array([e[1], -e[0]])
        lines.append((a + dist * nrm, e))
    out = []
    for k in range(n):
        (p1, d1), (p2, d2) = lines[k - 1], lines[k]
        A = np.array([d1, -d2]).T
        s = np.linalg.solve(A, p2 - p1)
        out.append(p1 + s[0] * d1)
    return np.array(out)


def densify(poly, step=1.0):
    out = []
    n = len(poly)
    for k in range(n):
        a, b = poly[k], poly[(k + 1) % n]
        m = max(1, int(math.ceil(np.hypot(*(b - a)) / step)))
        out.append(a + (b - a) * np.linspace(0, 1, m, endpoint=False)[:, None])
    return np.vstack(out)


def poly_dist(p, q):
    """两个多边形边界之间最近的距离 (重叠时 0)"""
    if ss._overlap(p, q):
        return 0.0
    best = 1e9
    for A, B in ((p, q), (q, p)):
        a, b = B, np.roll(B, -1, axis=0)
        e = b - a
        ee = (e * e).sum(1) + 1e-12
        for x in A:
            s = np.clip(((x - a) * e).sum(1) / ee, 0, 1)
            d = np.hypot(*(a + s[:, None] * e - x).T)
            best = min(best, float(d.min()))
    return best


# ---------------------------------------------------------------- 托盘

FLOOR_X, FLOOR_Y, CUT = (-20.0, 150.0), (-18.0, 163.0), 236.0
CORNER_G = [(154.0, 86.0), (173.0, 86.0), (173.0, 181.0), (73.0, 181.0), (73.0, 167.0)]  # 投放角 (漏斗口) 的外墙以内
TRAVEL_G = (0.0, 0.0, 138.0, 145.0)
DROP_G = (138.0, 145.0)


@dataclass(frozen=True)
class CornerDesign(sc.Design):
    ramp_len: float = 16.0
    poly: tuple = ()      # 平底 (到坡顶 = 切线), F, 逆时针; 落在 u=crest 的边是口
    flat: tuple = ()      # 放积木的平底 (到坡脚)
    funnel: tuple = ()    # 坡顶过去 (漏斗口, 爪子能伸过去的地方)
    trav: tuple = ()      # 转轴能到的外凸包
    trav_cutouts: tuple = ()  # 转轴禁区 (凸多边形列表, 表达耦合非凸行程)
    drop: tuple = (0.0, 0.0)
    mouth_v: tuple = (0.0, 0.0)
    rot_deg: float = 45.0     # F 相对原始坐标的旋转角 (用于调试绘图)

    @property
    def mouth(self):
        return self.mouth_v


def _rot_pts(pts, deg):
    """将 SolidWorks (X, Z) 旋转使 +u 指向出口方向 deg (0°=+Z, 45°=+X+Z, 90°=+X)。"""
    r = math.radians(deg)
    ux, uz = math.sin(r), math.cos(r)
    vx, vz = -uz, ux  # 保持右手系 (u x v = +1)
    p = np.asarray(pts, float)
    return np.stack([p[..., 0] * ux + p[..., 1] * uz, p[..., 0] * vx + p[..., 1] * vz], axis=-1)


def _clip_ccw(poly, a, b, c):
    """用半平面 a*x + b*y <= c 裁剪逆时针凸多边形。"""
    pts = list(map(lambda p: np.asarray(p, float), poly))
    out = []
    n = len(pts)
    if n == 0:
        return np.zeros((0, 2))
    for i in range(n):
        p, q = pts[i], pts[(i + 1) % n]
        fp = a * p[0] + b * p[1] - c
        fq = a * q[0] + b * q[1] - c
        if fp <= 1e-9:
            out.append(p)
        if (fp <= 1e-9) != (fq <= 1e-9):
            t = fp / (fp - fq)
            out.append(p + t * (q - p))
    if len(out) < 3:
        return np.zeros((0, 2))
    # 去重过近点
    res = [out[0]]
    for p in out[1:]:
        if np.hypot(*(p - res[-1])) > 1e-5:
            res.append(p)
    if len(res) > 1 and np.hypot(*(res[-1] - res[0])) < 1e-5:
        res.pop()
    return np.array(res, float)


def _hull_ccw(pts):
    h = cv2.convexHull(np.asarray(pts, np.float32)).reshape(-1, 2).astype(float)
    if cv2.contourArea(h.astype(np.float32), oriented=True) < 0:
        h = h[::-1]
    return h


def step_design(preset, slope_h=10.0, ramp_len=None, allow=3.0, strict=0, dyn350=0, **kw):
    """基于实车 STEP 装配精确三维行程的托盘设计。
    原始坐标 (X, Z): X 为左右横梁轴, Z 为前后光轴 (+Z 朝双目/原漏斗)。
    精确三维可达范围 (含 3mm 安全裕量):
      Z_jaw in [-61, +74] (若 dyn350=1 则 [-51, +74], Z 电机全程不超 350 mm 外框)
      X_jaw in [-74, +94], 减去两个耦合禁角:
        后右 (电机加固肋板): X > +72 且 Z < -31
        前左 (侧视相机):     X < -62 且 Z > +52
      若 strict=1: 仅用严格内接矩形 X in [-62, +72], Z in [-61, +74]
    """
    specs = {
        # (deg, x0, x1, z0, z1, extra_cuts[(a,b,c)], u_crest, def_rlen, drop_xz, fun_ext_u)
        "step_orig":     (0.0,  -103, +103, -68, +59, [],                            59.0, 24.0, (0.0,  74.0), 45.0),
        "step_front":    (0.0,   -89,  +87, -76, +64, [],                            64.0, 20.0, (0.0,  74.0), 45.0),
        "step_c45":      (45.0,  -89,  +89, -76, +80, [],                            74.0, 20.0, (72.0, 72.0), 55.0),
        "step_c45_big":  (45.0,  -90,  +94, -76, +82, [(1, -1, 155), (-1, 1, 160)],  82.0, 20.0, (78.0, 72.0), 55.0),
        "step_c45_max":  (45.0,  -92,  +98, -76, +84, [(1, -1, 158), (-1, 1, 162)],  88.0, 18.0, (82.0, 72.0), 55.0),
        "step_c45_rect": (45.0,  -78,  +86, -76, +80, [],                            78.0, 20.0, (70.0, 70.0), 55.0),
        "step_c45_350":  (45.0,  -90,  +94, -66, +82, [(1, -1, 148), (-1, 1, 160)],  82.0, 20.0, (78.0, 72.0), 55.0),
        "step_side90":   (90.0,  -90,  +78, -76, +82, [(-1, 1, 160)],                78.0, 20.0, (94.0, 10.0), 48.0),
        "step_side160":  (90.0,  -90,  +88, -76, +84, [],                            88.0, 18.0, (94.0, 10.0), 48.0),
        "step_side160c": (90.0,  -90,  +82, -76, +84, [],                            82.0, 12.0, (94.0, 10.0), 48.0),
    }
    if preset not in specs:
        raise ValueError(f"unknown preset {preset!r}")
    deg, x0, x1, z0, z1, cuts, uc, def_rlen, drop_xz, fun_ext = specs[preset]
    if ramp_len is None:
        ramp_len = def_rlen
    if preset == "step_c45_rect":
        strict = 1
    if preset == "step_c45_350":
        dyn350 = 1

    # 1. 在原始 (X, Z) 中构造逆时针凸多边形 (注意: X向右、Z向上时逆时针为 (x0,z0)->(x1,z0)->(x1,z1)->(x0,z1))
    poly_xz = np.array([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], float)
    for a, b, c in cuts:
        poly_xz = _clip_ccw(poly_xz, a, b, c)
    # 旋转到 F 坐标 (+u 朝坡顶出口)
    P = _rot_pts(poly_xz, deg)
    # 若多边形是顺时针 (旋转后保持手性; 保险检查)
    if cv2.contourArea(P.astype(np.float32), oriented=True) < 0:
        P = P[::-1]
    # 按坡顶 u <= uc 裁剪
    P = _clip_ccw(P, 1.0, 0.0, uc)
    uf = uc - ramp_len
    flat = _clip_ccw(P, 1.0, 0.0, uf)
    # 找落在坡顶 u == uc 上的口边界
    mouth_pts = P[P[:, 0] >= uc - 0.5]
    va, vb = float(mouth_pts[:, 1].min()), float(mouth_pts[:, 1].max())
    # 漏斗区: 从坡顶口往 +u 延伸 fun_ext, 且包住 drop 点
    drop_f = _rot_pts(np.array(drop_xz), deg)
    fun_pts = np.vstack([
        mouth_pts,
        np.array([[uc + fun_ext, va - 6.0], [uc + fun_ext, vb + 6.0],
                  [drop_f[0] + 25.0, drop_f[1] - 25.0], [drop_f[0] + 25.0, drop_f[1] + 25.0],
                  [drop_f[0] - 25.0, drop_f[1] - 25.0], [drop_f[0] - 25.0, drop_f[1] + 25.0]])
    ])
    hull = _hull_ccw(fun_pts)

    # 2. 精确龙门可达范围 (含耦合禁区)
    zj0 = -51.0 if dyn350 else -61.0
    zj1 = 74.0
    if strict:
        xj0, xj1 = -62.0, 72.0
        cutouts_xz = []
    else:
        xj0, xj1 = -74.0, 94.0
        cutouts_xz = [
            [(72.0, -90.0), (120.0, -90.0), (120.0, -31.0), (72.0, -31.0)],   # 后右电机肋板
            [(-100.0, 52.0), (-62.0, 52.0), (-62.0, 100.0), (-100.0, 100.0)], # 前左侧视相机
        ]
    T = _rot_pts(np.array([(xj0, zj0), (xj1, zj0), (xj1, zj1), (xj0, zj1)], float), deg)
    if cv2.contourArea(T.astype(np.float32), oriented=True) < 0:
        T = T[::-1]
    cuts_f = []
    for c_xz in cutouts_xz:
        cf = _rot_pts(np.array(c_xz, float), deg)
        if cv2.contourArea(cf.astype(np.float32), oriented=True) < 0:
            cf = cf[::-1]
        cuts_f.append(tuple(map(tuple, cf)))

    return CornerDesign(
        floor=(float(P[:, 0].min()), float(P[:, 1].min()), float(uf), float(P[:, 1].max())),
        crest=float(uc), slope_h=slope_h, ramp=1.0, allow=allow,
        travel=(float(T[:, 0].min()), float(T[:, 1].min()), float(T[:, 0].max()), float(T[:, 1].max())),
        servo=(-180.0, 180.0), ramp_len=ramp_len,
        poly=tuple(map(tuple, P)), flat=tuple(map(tuple, flat)), funnel=tuple(map(tuple, hull)),
        trav=tuple(map(tuple, T)), trav_cutouts=tuple(cuts_f),
        drop=(float(drop_f[0]), float(drop_f[1])), mouth_v=(va, vb), rot_deg=deg, **kw
    )


def corner_design(slope_h=6.0, ramp_len=None, allow=3.0, preset=None, **kw):
    if preset:
        return step_design(preset, slope_h=slope_h, ramp_len=ramp_len, allow=allow, **kw)
    if ramp_len is None:
        ramp_len = 16.0
    x0, x1 = FLOOR_X
    y0, y1 = FLOOR_Y
    P = to_F(np.array([(x0, y0), (x1, y0), (x1, CUT - x1), (CUT - y1, y1), (x0, y1)]))
    uc = CUT / R2
    uf = uc - ramp_len
    flat = sc.clip(P, np.array([uf, 0.0]), np.array([-1.0, 0.0]))
    fun = to_F(np.array(CORNER_G))
    fun = np.vstack([P[2], P[3], fun])
    hull = cv2.convexHull(fun.astype(np.float32)).reshape(-1, 2).astype(float)
    if cv2.contourArea(hull.astype(np.float32), oriented=True) < 0:
        hull = hull[::-1]
    tx0, ty0, tx1, ty1 = TRAVEL_G
    T = to_F(np.array([(tx0, ty0), (tx1, ty0), (tx1, ty1), (tx0, ty1)]))
    va, vb = sorted([P[2][1], P[3][1]])
    return CornerDesign(floor=(float(P[:, 0].min()), float(P[:, 1].min()), float(uf), float(P[:, 1].max())),
                        crest=float(uc), slope_h=slope_h, ramp=1.0, allow=allow,
                        travel=(float(T[:, 0].min()), float(T[:, 1].min()), float(T[:, 0].max()), float(T[:, 1].max())),
                        servo=(-180.0, 180.0), ramp_len=ramp_len,
                        poly=tuple(map(tuple, P)), flat=tuple(map(tuple, flat)), funnel=tuple(map(tuple, hull)),
                        trav=tuple(map(tuple, T)), drop=tuple(to_F(np.array(DROP_G))), mouth_v=(float(va), float(vb)), **kw)


# ---- 把 scoop / scoop_sim 里长方形托盘的几处换成多边形 (只对 CornerDesign)

_in_travel0 = sc.in_travel


def _in_travel(d, c):
    if isinstance(d, CornerDesign):
        if not in_convex(d.trav, c, 1e-6):
            return False
        for cut in d.trav_cutouts:
            if in_convex(cut, c, -1e-6):
                return False
        return True
    return _in_travel0(d, c)


sc.in_travel = _in_travel
_region0 = sc.Scene._region


def _region(self):
    d = self.d
    if not isinstance(d, CornerDesign):
        return _region0(self)
    m = np.zeros((self.h, self.w), np.uint8)
    for poly in (offset_convex(np.array(d.poly), d.allow), np.array(d.funnel)):
        q = np.empty_like(poly)
        q[:, 0] = (poly[:, 0] - self.gx0) / sc.RES
        q[:, 1] = (poly[:, 1] - self.gy0) / sc.RES
        cv2.fillPoly(m, [np.round(q * 4).astype(np.int32).reshape(-1, 1, 2)], 1, cv2.LINE_8, 2)
    return m.astype(bool)


sc.Scene._region = _region
_build_tray0 = ss.World._build_tray


def _build_tray(self, d, blocks):
    if not isinstance(d, CornerDesign):
        return _build_tray0(self, d, blocks)
    self.d = d
    self.space = pymunk.Space()
    self.space.iterations = 40
    self.static = self.space.static_body
    self.alive, self.blocks = [], []
    wf = pymunk.ShapeFilter(categories=ss.CAT_WALL, mask=ss.CAT_BLOCK)
    Q = offset_convex(np.array(d.poly), 2.0)  # 斜墙: 积木能推上去一点点
    P_orig = np.array(d.poly)
    n = len(Q)
    open_k = None
    for k in range(n):
        pa, pb = P_orig[k], P_orig[(k + 1) % n]
        if pa[0] >= d.crest - 0.5 and pb[0] >= d.crest - 0.5:
            open_k = k
            break
    segs = []
    for k in range(n):
        if k == open_k:
            continue  # 坡顶 = 口
        a, b = Q[k], Q[(k + 1) % n]
        e = (b - a) / np.hypot(*(b - a))
        if open_k is not None and (k + 1) % n == open_k:
            b = b + 40 * e  # 漏斗口两边往外延一点
        if open_k is not None and k == (open_k + 1) % n:
            a = a - 40 * e
        segs.append((a - 2 * e, b + 2 * e))
    for a, b in segs:
        s = pymunk.Segment(self.static, tuple(a), tuple(b), 1.0)
        s.friction, s.elasticity, s.filter = 0.5, 0.0, wf
        self.space.add(s)
    bf = pymunk.ShapeFilter(categories=ss.CAT_BLOCK)
    for b in blocks:
        p = b["poly"].astype(np.float32)
        mo = cv2.moments(p)
        area = mo["m00"]
        cen = np.array([mo["m10"] / area, mo["m01"] / area])
        mass = area * b["height"] * ss.DENSITY
        verts = [tuple(v) for v in (b["poly"] - cen)]
        body = pymunk.Body(mass, pymunk.moment_for_poly(mass, verts))
        body.position = tuple(cen)
        shape = pymunk.Poly(body, verts)
        shape.friction, shape.elasticity, shape.filter = 0.63, 0.0, bf
        r_eff = 2.0 / 3.0 * math.sqrt(area / math.pi)
        piv = pymunk.PivotJoint(self.static, body, (0, 0), (0, 0))
        piv.max_bias, piv.max_force = 0, ss.MU_FLOOR * mass * ss.G
        gear = pymunk.GearJoint(self.static, body, 0.0, 1.0)
        gear.max_bias, gear.max_force = 0, ss.MU_FLOOR * mass * ss.G * r_eff
        self.space.add(body, shape, piv, gear)
        self.blocks.append({"name": b["name"], "height": b["height"], "body": body, "shape": shape,
                            "piv": piv, "gear": gear, "mass": mass, "r_eff": r_eff})
        self.alive.append(True)


ss.World._build_tray = _build_tray


def _sat_push(p, q, gap=0.4):
    """两凸多边形重叠时把 p 推开的最小平移; 不重叠返回 None。"""
    if (p[:, 0].max() + gap <= q[:, 0].min() or q[:, 0].max() + gap <= p[:, 0].min() or
            p[:, 1].max() + gap <= q[:, 1].min() or q[:, 1].max() + gap <= p[:, 1].min()):
        return None
    best_d = 1e9
    best_v = None
    for poly in (p, q):
        e = np.roll(poly, -1, axis=0) - poly
        n = np.stack([e[:, 1], -e[:, 0]], 1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        pa, qa = p @ n.T, q @ n.T
        o1 = pa.max(0) + gap - qa.min(0)
        o2 = qa.max(0) + gap - pa.min(0)
        if np.any(o1 <= 0) or np.any(o2 <= 0):
            return None
        d = np.minimum(o1, o2)
        k = int(np.argmin(d))
        if d[k] < best_d:
            best_d = float(d[k])
            best_v = (-n[k] if o1[k] < o2[k] else n[k])
    return best_v * best_d


def _clamp_in_convex(poly, flat, a=None, n_in=None):
    """把凸多边形 poly 平移回逆时针凸多边形 flat 内。"""
    if a is None:
        a = flat
        e = np.roll(flat, -1, axis=0) - flat
        el = np.hypot(e[:, 0], e[:, 1])
        n_in = np.stack([-e[:, 1] / el, e[:, 0] / el], 1)
    q = poly
    for _ in range(3):
        d = ((q[:, None, :] - a[None, :, :]) * n_in[None, :, :]).sum(2).min(0)
        k = int(np.argmin(d))
        if d[k] >= 0.0:
            break
        q = q + (-float(d[k]) + 0.05) * n_in[k]
    return q


def corner_scene(d, lib, n, rng):
    """n 块 (最多 6 组, 每组至少 2 块), 随机摆在平底 (坡脚以内), 不叠, 可以贴着。
    先试随机投放; 紧凑托盘放不下时退回到物理推开 (SAT 弛豫), 模拟人工理平。"""
    names = sorted(lib)
    groups = min(6, n // 2)
    chosen = list(rng.choice(names, size=groups, replace=False))
    counts = [2] * groups
    for _ in range(n - 2 * groups):
        counts[rng.integers(groups)] += 1
    todo = [nm for nm, cnt in zip(chosen, counts) for _ in range(cnt)]
    rng.shuffle(todo)
    flat = np.array(d.flat)
    lo, hi = flat.min(axis=0), flat.max(axis=0)
    for _attempt in range(8):
        blocks = []
        scn = sc.Scene(d, [])
        ok = True
        for nm in todo:
            shapes = lib[nm]
            placed = False
            for _try in range(300):
                poly0, h = shapes[rng.integers(len(shapes))]
                a = rng.uniform(0, 2 * math.pi)
                rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
                poly = poly0 @ rot.T + rng.uniform(lo, hi)
                if not all_in_convex(flat, poly):
                    continue
                rs, cs_, m, _ = scn._cells([poly])
                if (scn.labels[rs, cs_][m] > 0).any():
                    continue
                blocks.append({"poly": poly, "name": str(nm), "keep": False, "height": h})
                scn.labels[rs, cs_][m] = len(blocks)
                placed = True
                break
            if not placed:
                ok = False
                break
        if ok:
            return blocks
    # 退回到 SAT 推开弛豫 (紧凑托盘 / 14 块)
    e = np.roll(flat, -1, axis=0) - flat
    el = np.hypot(e[:, 0], e[:, 1])
    n_in = np.stack([-e[:, 1] / el, e[:, 0] / el], 1)
    for _attempt in range(10):
        polys, heights = [], []
        for nm in todo:
            poly0, h = lib[nm][rng.integers(len(lib[nm]))]
            a = rng.uniform(0, 2 * math.pi)
            rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            p = _clamp_in_convex(poly0 @ rot.T + rng.uniform(lo, hi), flat, flat, n_in)
            polys.append(p)
            heights.append(h)
        for _it in range(120):
            any_ov = False
            for i in range(len(polys)):
                for j in range(i + 1, len(polys)):
                    mv = _sat_push(polys[i], polys[j], 0.4)
                    if mv is not None:
                        any_ov = True
                        polys[i] = _clamp_in_convex(polys[i] + 0.55 * mv, flat, flat, n_in)
                        polys[j] = _clamp_in_convex(polys[j] - 0.55 * mv, flat, flat, n_in)
            if not any_ov and all(all_in_convex(flat, p, 1e-3) for p in polys):
                return [{"poly": p, "name": str(nm), "keep": False, "height": h}
                        for p, nm, h in zip(polys, todo, heights)]
    return None


# ---------------------------------------------------------------- 爪子

class P:
    L = 42.0        # 爪宽 (沿销轴)
    T = 3.0         # 指尖板厚 (最薄处)
    S = 0.0         # 内面弧: 两头比中间往里多 S
    ARC_R = 0.0     # > 0: 内面弧按半径给 (STEP 现在 R52.8), S 由 L 算
    SHEET = 1       # 1 = 弧面板是等厚弯板 (外面跟着弯); 0 = 外面平的 (两头加厚)
    LIP_SIDE = 0    # 0 = 两片手指都有唇边; 1 = 只有 +y 那片 (C 形托, 另一片平的)
    HOOK_F = 0.0    # 前端 (+x) 唇边往里
    HOOK_B = 0.0    # 后端 (-x) 唇边往里
    LIP_T = 3.0     # 唇边沿 x 的厚
    TIP = 8.0       # 前端外侧倒角长
    OFF = 15.0      # 转轴在板中心 -x 方向多远
    G_OPEN = 52.6   # 最大开口 (板最靠里的地方 = 弧的两头, 不算唇边; STEP 全开 52.6)
    ELBOW = 0.0     # 爪臂比手指外面多出来 (只挡比 ELBOW_H 高的邻块)
    ELBOW_H = 20.0
    LEAN = 0        # 1 = 爪臂按 STEP 真实外倾 (step_lean.json: 开口 x 高度), 代替 ELBOW 盒子
    LEAN_SCALE = 1.0  # 外倾按比例缩 (0.5 = 爪臂只斜一半)
    LEAN_FLAT = 0.0   # 手指外侧竖直到离指尖这么高, 再往上照 STEP 现在的外倾 (外倾整条往上挪)
    MU_PAD = 0.6    # 指垫摩擦 (四面体要 >= 0.75 才抬)
    ENTRIES = ("上", "前")
    EXITS = ("抬", "拉", "挪")
    DRAGS = ("顺", "横")
    PHIS = (-45.0, 45.0)  # 拉回去的方向 (F 里; -45 = 龙门 +X, 45 = 龙门 +Y, 0 = 斜着)
    RELOC_D = (20.0, 40.0)
    T_OPEN = 0.2


def configure(**kw):
    for k, v in kw.items():
        if v is None:
            continue
        if not hasattr(P, k):
            raise KeyError(k)
        setattr(P, k, type(getattr(P, k))(v) if not isinstance(getattr(P, k), tuple) else tuple(v))
    if P.ARC_R > 0:
        P.S = P.ARC_R - math.sqrt(max(P.ARC_R ** 2 - (P.L / 2) ** 2, 0.0))
    cs.L, cs.T, cs.OFF, cs.G_OPEN, cs.TIP = P.L, P.T, P.OFF, P.G_OPEN, P.TIP
    cs.HOOK, cs.BAND = 0.0, False


configure()


def arc(x):
    return P.S * (2.0 * np.asarray(x, float) / P.L) ** 2


def has_lips(side):
    return P.LIP_SIDE == 0 or side > 0


def prot(x, side=1):
    """内面在 x 处比中间往里多少 (弧 + 唇边); side = 哪片手指 (+1 / -1)"""
    x = np.asarray(x, float)
    out = arc(np.clip(x, -P.L / 2, P.L / 2))
    xf = P.L / 2 - P.LIP_T
    if P.HOOK_F > 0 and has_lips(side):
        out = out + np.where((x >= xf) & (x <= P.L / 2), P.HOOK_F * (P.L / 2 - x) / P.LIP_T, 0.0)
    xb = -P.L / 2 + P.LIP_T
    if P.HOOK_B > 0 and has_lips(side):
        out = out + np.where((x <= xb) & (x >= -P.L / 2), P.HOOK_B * (x + P.L / 2) / P.LIP_T, 0.0)
    return np.where(np.abs(x) <= P.L / 2 + 1e-9, out, 0.0)


_XG = {}


def prot_env(x, M, upto=None, side=1):
    """[x - M, x + M] 里最大的 prot; upto (套进去时): 从 x - M 一直到前端"""
    from scipy.ndimage import maximum_filter1d
    key = (P.L, P.S, P.HOOK_F, P.HOOK_B, P.LIP_T, P.LIP_SIDE, side, round(M, 3))
    if key not in _XG:
        if len(_XG) > 64:
            _XG.clear()
        step = 0.25
        xs = np.arange(-P.L / 2 - 80, P.L / 2 + 80 + step / 2, step)
        ps = prot(xs, side)
        win = maximum_filter1d(ps, size=2 * int(round(M / step)) + 1, mode="constant")
        suf = np.maximum.accumulate(ps[::-1])[::-1]
        _XG[key] = (xs, win, suf, step)
    xs, win, suf, step = _XG[key]
    x = np.asarray(x, float)
    if upto is None:
        return win[np.clip(np.round((x - xs[0]) / step).astype(int), 0, len(xs) - 1)]
    return suf[np.clip(np.round((x - M - xs[0]) / step).astype(int), 0, len(xs) - 1)]


def blade_pieces(sgn):
    """一片手指的凸块 (手指自己的坐标: x 沿销轴, 中线 y = 0, 里面 (朝工具中心) 是 -sgn 那边)"""
    L, T = P.L, P.T
    xs = sorted(set(np.round(np.r_[np.linspace(-L / 2, L / 2, 11), L / 2 - P.TIP], 3)))
    xs = [x for x in xs if -L / 2 - 1e-9 <= x <= L / 2 + 1e-9]

    def inner(x):
        return -sgn * (T / 2 + float(arc(x)))

    def outer(x):
        o0 = T / 2 - (float(arc(x)) if P.SHEET else 0.0)
        f = max(0.0, (x - (L / 2 - P.TIP)) / P.TIP) if P.TIP > 0 else 0.0
        e = -(T / 2 + float(arc(L / 2))) + 0.3  # 尖上剩 0.3
        o1 = T / 2 - (float(arc(L / 2 - P.TIP)) if P.SHEET else 0.0)
        return sgn * (o0 if f <= 0 else o1 + (e - o1) * f)

    out = []
    for xa, xb in zip(xs[:-1], xs[1:]):
        out.append([(xa, inner(xa)), (xb, inner(xb)), (xb, outer(xb)), (xa, outer(xa))])
    if P.HOOK_F > 0 and has_lips(sgn):
        xf = L / 2 - P.LIP_T
        out.append([(L / 2, inner(L / 2)), (xf, inner(xf) - sgn * P.HOOK_F), (xf, inner(xf))])
    if P.HOOK_B > 0 and has_lips(sgn):
        xb = -L / 2 + P.LIP_T
        out.append([(-L / 2, inner(-L / 2)), (xb, inner(xb)), (xb, inner(xb) - sgn * P.HOOK_B)])
    return out


def tool_fp(c, th, g):
    """工具占地 (世界坐标凸多边形)"""
    ex, ey = cs.frame(th)
    c = np.asarray(c, float)
    out = []
    for sgn in (1, -1):
        o = c + sgn * (g / 2 + P.T / 2) * ey
        for pc in blade_pieces(sgn):
            out.append(np.array([o + x * ex + y * ey for x, y in pc]))
    return out


def elbow_fp(c, th, g, w=None):
    """爪臂多出手指外面的那两条 (3D: 只挡高的邻块)"""
    ex, ey = cs.frame(th)
    c = np.asarray(c, float)
    w = P.ELBOW if w is None else w
    out = []
    for sgn in (1, -1):
        y0, y1 = sgn * (g / 2 + P.T), sgn * (g / 2 + P.T + w)
        out.append(np.array([c + x * ex + y * ey for x, y in [(-P.L / 2, y0), (P.L / 2, y0), (P.L / 2, y1), (-P.L / 2, y1)]]))
    return out


_LEAN = None


def lean_w(g, H):
    """开口 g, 邻块高 H (指尖离地 1.5): 爪臂在邻块顶以下比手指外面最多多出多少"""
    global _LEAN
    if _LEAN is None:
        import json
        t = json.loads((Path(__file__).resolve().parent / "step_lean.json").read_text())
        _LEAN = (np.array(t["g"]), np.array(t["h"]), np.array(t["e"]))
    gs, hs, E = _LEAN
    k = int(np.argmin(np.abs(gs - g)))
    top = H - 1.5 - P.LEAN_FLAT  # 手指竖直到 LEAN_FLAT, 再往上照现在的斜度往外 (整条外倾往上挪)
    if top <= 0:
        return 0.0
    m = (hs <= top)
    e = E[k][m].max() if m.any() else 0.0
    return max(0.0, float(e) * P.LEAN_SCALE)


def arm_groups(scene, i, C, g):
    """爪臂 (比手指外面多出来的部分) 会挡哪些邻块: {多出的宽: {邻块}}"""
    if not P.LEAN and P.ELBOW <= 0:
        return {}
    out = {}
    C = np.asarray(C, float)
    for j, bb in enumerate(scene.blocks):
        if j == i or not scene.alive[j]:
            continue
        if P.LEAN:
            w = lean_w(g, bb["height"])
        else:
            w = P.ELBOW if bb["height"] > P.ELBOW_H else 0.0
        if w < 0.25:
            continue
        if np.min(np.hypot(*(np.asarray(bb["poly"]) - C).T)) > P.L / 2 + g / 2 + P.T + w + 60:
            continue
        out.setdefault(round(w * 2) / 2, set()).add(j)
    return out


def arm_blocked(scene, i, g, centers, th):
    """爪子中心走过 centers 这些位置时, 爪臂碰不碰高的邻块"""
    grp = arm_groups(scene, i, centers[0], g) if len(centers) == 1 else None
    if grp is None:
        grp = {}
        for c in (centers[0], centers[-1]):
            for w, S in arm_groups(scene, i, c, g).items():
                grp.setdefault(w, set()).update(S)
    for w in sorted(grp, reverse=True):
        if grp[w] & scene.hits([p for c in centers for p in elbow_fp(c, th, g, w)]):
            return True
    return False


def axis_of(C, th):
    return np.asarray(C, float) - P.OFF * cs.frame(th)[0]


def reach(d, C, th):
    return sc.in_travel(d, axis_of(C, th))


class ComboWorld(cs.ClawWorld):
    def _build_tool(self):
        sp = self.space
        self.control = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        sp.add(self.control)
        self.ftargets, self.blades, self.tool_shapes = [], [], []
        self.band, self.springs = [], []
        for sgn in (1, -1):
            ft = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
            b = pymunk.Body(300.0, pymunk.moment_for_box(300.0, (P.L, P.T + 4)))
            shp = [pymunk.Poly(b, pc) for pc in blade_pieces(sgn)]
            for s in shp:
                s.friction, s.elasticity = 0.4, 0.0
            groove = pymunk.GrooveJoint(self.control, b, (0, sgn * 1.0), (0, sgn * 80.0), (0, 0))
            groove.max_bias, groove.max_force = 400.0, cs.F_TOOL
            gear = pymunk.GearJoint(self.control, b, 0.0, 1.0)
            gear.max_bias, gear.max_force = 10.0, 7.0e8
            drive = pymunk.PivotJoint(ft, b, (0, 0), (0, 0))
            drive.max_bias, drive.max_force = 300.0, cs.F_FINGER
            sp.add(ft, b, *shp, groove, gear, drive)
            self.ftargets.append(ft)
            self.blades.append(b)
            self.tool_shapes += shp
        self.g = P.G_OPEN
        self.carry = None
        self.set_down(False)
        d = self.d
        th0 = 180.0
        self.place_tool(np.asarray(d.drop, float) + P.OFF * cs.frame(th0)[0], th0, P.G_OPEN)

    def blade_polys(self):
        return [[np.array([b.local_to_world(v) for v in s.get_vertices()]) for s in b.shapes] for b in self.blades]

    def hold(self, k):
        """合拢以后抬不抬得起来第 k 块: 返回原因 ('' = 夹得住)"""
        if not self.alive[k]:
            return "目标不在"
        b = self.blocks[k]
        if "四面体" in b["name"] and P.MU_PAD < 0.75:
            return "四面体夹不住"
        c, th = self.tool_pose()
        ex, ey = cs.frame(th)
        ps = self.polys()
        poly = ps[k]
        for bp in self.blade_polys():
            if min(poly_dist(poly, q) for q in bp) > 0.6:
                return "一边没碰到"
        x = (poly - c) @ ex
        cx = (np.array(b["body"].position) - c) @ ex
        lo, hi = max(x.min(), -P.L / 2), min(x.max(), P.L / 2)
        if not (lo + 3.0 <= cx <= hi - 3.0):
            return "重心不在夹住的那段里"
        box = cs.interior(c, th, max(self.blade_gap(), 1.0))
        for j, p in ps.items():
            if j != k and ss._overlap(p, box):
                return "夹里还有别的"
        return ""

    def lift(self, k):
        b = self.blocks[k]
        c, th = self.tool_pose()
        ex, ey = cs.frame(th)
        r = np.array(b["body"].position) - c
        self.carry_rel = (float(r @ ex), float(r @ ey), b["body"].angle - math.radians(th))  # 抬着的积木在工具里的位置 (回放用)
        self.alive[k] = False
        self.space.remove(b["body"], b["shape"], b["piv"], b["gear"])
        self.carry = k


# ---------------------------------------------------------------- 规划

def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def edge_yaws(poly, nmax=4):
    """板贴着积木的边: 沿边的方向 (mod 180), 长的边先"""
    e = np.roll(poly, -1, axis=0) - poly
    ln = np.hypot(e[:, 0], e[:, 1])
    a = np.degrees(np.arctan2(e[:, 1], e[:, 0])) % 180.0
    out = []
    for k in np.argsort(-ln):
        if ln[k] < 4.0:
            break
        if all(abs(wrap180(2 * (a[k] - b)) / 2) > 7.0 for b in out):
            out.append(float(a[k]))
        if len(out) >= nmax:
            break
    if len(out) < 2:  # 圆的: 每 30°
        out = [float(x) for x in np.arange(0, 180, 30.0)]
    return out


def _occ_others(scene, i):
    """别的积木 (不算 i) 外扩 clear 的格子。目标自己的间隙已经由开口 M 管了, 不能再算一次"""
    key = (tuple(scene.alive), i)
    c = getattr(scene, "_occ_wo", None)
    if c is None or c[0] != key or c[2] is not scene.labels:
        lab = (scene.labels > 0) & (scene.labels != i + 1)
        k = int(math.ceil(scene.d.clear / sc.RES))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        c = (key, cv2.dilate(lab.astype(np.uint8), kernel) > 0, scene.labels)
        scene._occ_wo = c
    return c[1]


def blocked(scene, i, fp):
    """落下的位置: 压到别的积木 (含 clear 间隙) 或压到目标本身"""
    rs, cs_, m, _ = scene._cells(fp)
    return bool(_occ_others(scene, i)[rs, cs_][m].any()) or bool((scene.labels[rs, cs_][m] == i + 1).any())


def need_half_gap(loc, M, entry):
    """积木 (工具坐标的边界点 loc, y 从积木中线量) 要的 (A, B): +y 那片内面至少在 A, -y 那片至少在 -B"""
    x, y = loc[:, 0], loc[:, 1]
    m = x <= P.L / 2 + M if entry == "前" else np.abs(x) <= P.L / 2 + M
    if not m.any():
        return None
    xm = np.maximum(x[m], -P.L / 2 - M)
    upto = (P.L / 2 + M) if entry == "前" else None
    A = float((y[m] + M + prot_env(xm, M, upto, 1)).max())
    B = float((-y[m] + M + prot_env(xm, M, upto, -1)).max())
    return A, B


def grips(scene, i, sigma):
    """第 i 块的夹法: [{th, t, entry, g, C1, C0, pushed, wb}]"""
    d = scene.d
    M = d.clear + cs.K_SIGMA * sigma
    poly = scene.blocks[i]["poly"]
    Q = densify(poly, 1.0)
    yaws = set()
    for a in edge_yaws(poly):
        yaws |= {a, a + 180.0}
    if "拉" in P.EXITS or "挪" in P.EXITS:
        for phi in P.PHIS:
            yaws |= {phi + k for k in (0.0, 90.0, 180.0, 270.0)}
    yaws = sorted({round(wrap180(a), 1) for a in yaws})
    arm = bool(P.LEAN) or P.ELBOW > 0
    out = []
    for th in yaws:
        if sc.servo_frame(d, th) is None:
            continue
        ex, ey = cs.frame(th)
        a, b = Q @ ex, Q @ ey
        b_mid = (b.max() + b.min()) / 2
        depth = a.max() - a.min()
        a_mid = (a.max() + a.min()) / 2
        lipf = P.LIP_T if P.HOOK_F > 0 else 0.0
        lipb = P.LIP_T if P.HOOK_B > 0 else 0.0
        ts = {"上": [0.0], "前": []}
        hi = P.L / 2 - lipf - M - 0.5 - depth / 2
        lo = -(P.L / 2 - lipb - M - 0.5 - depth / 2)
        if hi > 0.5:
            ts["上"].append(hi)
        if lo < -0.5:
            ts["上"].append(lo)
        ts["前"].append(P.L / 2 - depth / 2)  # 夹: 积木远端和板前端齐
        if P.HOOK_F > 0 and hi > lo - 1e-6:
            ts["前"].append(hi)  # 钩: 前端唇边在积木远端后面 M
        for entry in P.ENTRIES:
            for t in ts[entry]:
                c_a = a_mid - t
                C1 = c_a * ex + b_mid * ey
                loc = np.stack([a - c_a, b - b_mid], axis=1)
                hg = need_half_gap(loc, M, entry)
                if hg is None:
                    continue
                g = hg[0] + hg[1]
                if g - 2 * P.S > P.G_OPEN:
                    continue
                C1 = C1 + 0.5 * (hg[0] - hg[1]) * ey
                if not reach(d, C1, th):
                    continue
                if entry == "上":
                    fp = tool_fp(C1, th, g)
                    if not scene.inside(fp) or blocked(scene, i, fp):
                        continue
                    if arm and arm_blocked(scene, i, g, [C1], th):
                        continue
                    out.append({"th": th, "t": t, "entry": entry, "g": g, "C1": C1, "C0": C1, "pushed": set(),
                                "wb": b.max() - b.min()})
                    continue
                # 前: 落在积木前面 (-x 那边), 沿 +x 套进去
                s_min = (P.L / 2 + P.T / 2 + M) - (a.min() - c_a)
                C0 = None
                for s in np.arange(max(s_min, 0.0), max(s_min, 0.0) + 50.0, 2.0):
                    Pp = C1 - s * ex
                    if not reach(d, Pp, th):
                        break
                    fp = tool_fp(Pp, th, g)
                    if scene.inside(fp) and not blocked(scene, i, fp):
                        C0 = Pp
                        break
                if C0 is None:
                    continue
                L_in = np.hypot(*(C1 - C0))
                if L_in > d.max_slide:
                    continue
                sweep = [p for f in np.linspace(0, 1, max(2, int(L_in / 3) + 1)) for p in tool_fp(C0 + f * (C1 - C0), th, g)]
                if not scene.inside(sweep):
                    continue
                pushed = scene.hits(sweep) - {i}
                if arm and arm_blocked(scene, i, g, [C0 + f * (C1 - C0) for f in np.linspace(0, 1, max(2, int(L_in / 3) + 1))], th):
                    continue
                out.append({"th": th, "t": t, "entry": entry, "g": g, "C1": C1, "C0": C0, "pushed": pushed,
                            "wb": b.max() - b.min()})
    return out


def lane_hits(scene, i, C1, E, th, wb):
    n = max(2, int(np.hypot(*(E - C1)) / 3) + 1)
    sw = [p for f in np.linspace(0, 1, n) for p in tool_fp(C1 + f * (E - C1), th, wb)]
    return sw, scene.hits(sw) - {i}


def relation(th, phi):
    rel = abs(wrap180(th - phi))
    return "顺" if rel < 1 or rel > 179 else "横" if abs(rel - 90) < 1 else None


DIR_NAME = {-45.0: "+X", 45.0: "+Y", 0.0: "斜"}


def pulls(scene, i, gp, base, cb, t_in, sigma):
    """拖过坡顶: 一段直的, 或者两段 (先一个方向再换一个, 龙门只走 X / Y 时斜角那边要这样)"""
    d = scene.d
    th, C1 = gp["th"], gp["C1"]
    target = d.crest + d.past_crest + 2.0 + 2.5 * sigma
    va, vb = d.mouth
    half = 0.5 * float(np.ptp(scene.blocks[i]["poly"] @ np.array([0.0, 1.0])))
    lo, hi = va + min(half, 15.0), vb - min(half, 15.0)
    out = []
    routes = [(p,) for p in P.PHIS] + [(p, q) for p in P.PHIS for q in P.PHIS if q != p]
    for route in routes:
        kinds = [relation(th, p) for p in route]
        if any(k not in P.DRAGS for k in kinds):
            continue
        us = [sc.unit(p) for p in route]
        if us[-1][0] < 0.3:
            continue
        if len(route) == 1:
            D = (target - cb[0]) / us[0][0]
            if D <= 0 or not (lo < (cb + D * us[0])[1] < hi):
                continue
            legs = [D]
        else:
            best = None
            for D1 in np.arange(5.0, 200.0, 5.0):
                k1 = cb + D1 * us[0]
                if k1[0] > d.floor[2] - 5:  # 第一段不上坡
                    break
                D2 = (target - k1[0]) / us[1][0]
                if D2 <= 5 or not (lo < (k1 + D2 * us[1])[1] < hi):
                    continue
                best = (D1, D2)
                break
            if best is None:
                continue
            legs = list(best)
        pts = [C1]
        for D, u in zip(legs, us):
            pts.append(pts[-1] + D * u)
        if not all(reach(d, q, th) for q in pts[1:]):
            continue
        sw, lane = [], set()
        for a, b in zip(pts[:-1], pts[1:]):
            s_, l_ = lane_hits(scene, i, a, b, th, gp["wb"])
            sw += s_
            lane |= l_
        if not scene.inside(sw):
            continue
        lane -= gp["pushed"]
        name = " ".join(f"{k}{DIR_NAME.get(p, f'{p:+.0f}')}" for k, p in zip(kinds, route))
        out.append(dict(base, exit="拉", E=pts[-1], path=pts, lane=lane, drag="+".join(sorted(set(kinds))),
                        time=t_in + d.look_s + sum(legs) / d.v_push + 0.15 * (len(legs) - 1) + sc.t_move(d.z_down, d.v_z, d.a_z),
                        method=f"{gp['entry']}进 拉 {name}"))
    return out


def candidates(scene, i, pos, sigma, reloc=False):
    d = scene.d
    poly = scene.blocks[i]["poly"]
    cb = poly.mean(axis=0)
    out = []
    t_down = sc.t_move(d.z_down, d.v_z, d.a_z)
    for gp in grips(scene, i, sigma):
        th, C1, C0 = gp["th"], gp["C1"], gp["C0"]
        ex, ey = cs.frame(th)
        L_in = np.hypot(*(C1 - C0))
        t_in = sc.t_move(np.hypot(*(C0 - pos)), d.v_xy, d.a_xy) + t_down + L_in / d.v_push + cs.T_CLOSE
        base = dict(gp, i=i, reloc=reloc)
        if reloc:
            for dv, kind in ((-ex, "顺"), (ex, "顺"), (ey, "横"), (-ey, "横")):
                if kind not in P.DRAGS:
                    continue
                for D in P.RELOC_D:
                    E = C1 + D * dv
                    if not (reach(d, E, th) and all_in_convex(offset_convex(np.array(d.flat), -d.clear), poly + D * dv)):
                        continue
                    sw, lane = lane_hits(scene, i, C1, E, th, gp["wb"])
                    if lane - gp["pushed"] or not scene.inside(sw):
                        continue
                    out.append(dict(base, exit="挪", E=E, lane=set(), drag=kind,
                                    time=t_in + D / d.v_push + t_down,
                                    method=f"挪开 ({gp['entry']}进, {kind}拖 {D:.0f})"))
            continue
        if "抬" in P.EXITS and not ("四面体" in scene.blocks[i]["name"] and P.MU_PAD < 0.75):
            dist = np.hypot(*(np.asarray(d.drop) - axis_of(C1, th)))
            out.append(dict(base, exit="抬", E=None, lane=set(), drag="",
                            time=t_in + 2 * t_down + sc.t_move(dist, d.v_xy, d.a_xy) + P.T_OPEN,
                            method=f"{gp['entry']}进 抬"))
        if "拉" in P.EXITS:
            out += pulls(scene, i, gp, base, cb, t_in, sigma)
    return out


def actions(d, cd, pos, th_now, g_now):
    acts = []

    def lin(a, b, th_a, th_b, g_a, g_b, T_, kind):
        a, b = np.asarray(a, float), np.asarray(b, float)
        v = (b - a) / T_ if T_ > 0 else np.zeros(2)
        w = math.radians(th_b - th_a) / T_ if T_ > 0 else 0.0
        gv = (g_b - g_a) / T_ if T_ > 0 else 0.0

        def f(tau):
            s = min(tau / T_, 1.0) if T_ > 0 else 1.0
            return (a + (b - a) * s, th_a + (th_b - th_a) * s, g_a + (g_b - g_a) * s,
                    (v, w, gv) if tau < T_ else (np.zeros(2), 0.0, 0.0))
        return (kind, T_, f)

    th = sc.servo_frame(d, cd["th"])
    g, C0, C1 = cd["g"], cd["C0"], cd["C1"]
    t_down = sc.t_move(d.z_down, d.v_z, d.a_z)
    G = cs.G_CMD_CLOSE
    T0 = max(sc.t_move(np.hypot(*(C0 - pos)), d.v_xy, d.a_xy), abs(th - th_now) / d.servo_deg_s)
    acts.append(lin(pos, C0, th_now, th, g_now, g, T0, "空中移过去"))
    acts.append(lin(C0, C0, th, th, g, g, t_down, "落下"))
    if np.hypot(*(C1 - C0)) > 0.5:
        acts.append(lin(C0, C1, th, th, g, g, np.hypot(*(C1 - C0)) / d.v_push, "套进去"))
    acts.append(lin(C1, C1, th, th, g, G, cs.T_CLOSE, "合拢"))
    if cd["exit"] == "抬":
        acts.append(lin(C1, C1, th, th, G, G, t_down, "抬起"))
        Cd = np.asarray(d.drop, float) + P.OFF * cs.frame(th)[0]
        acts.append(lin(C1, Cd, th, th, G, G, sc.t_move(np.hypot(*(Cd - C1)), d.v_xy, d.a_xy), "移到漏斗"))
        acts.append(lin(Cd, Cd, th, th, G, g, P.T_OPEN, "松开"))
        return acts
    if cd["exit"] == "拉":
        acts.append(lin(C1, C1, th, th, G, G, d.look_s, "看一眼"))
    pts = cd.get("path") or [C1, cd["E"]]
    for a, b in zip(pts[:-1], pts[1:]):
        acts.append(lin(a, b, th, th, G, G, np.hypot(*(b - a)) / d.v_push, "拉回去" if cd["exit"] == "拉" else "拖开"))
    E = pts[-1]
    acts.append(lin(E, E, th, th, G, g, t_down, "松开抬起"))
    return acts


def run_trip(world, acts, slot, t, k, on_phase=None, on_step=None, on_fall=None, look=True):
    out = {"fallen": [], "stall": False, "look": None, "landing_fail": False, "hold": None, "lifted": False}
    stuck_since = None
    stop = False
    world.carry = None
    for kind, T_, f in acts:
        if on_phase:
            on_phase(kind)
        if kind == "落下":
            c0, th0, g0, _ = f(0.0)
            world.place_tool(c0, th0, g0)
        if kind == "松开抬起":
            world.set_down(False)
        if kind == "看一眼" and look:
            bad = world.look(slot)
            if bad:
                out["look"] = bad
                stop = True
                break
        if kind == "抬起":
            r = world.hold(k)
            if r:
                out["hold"] = r
                stop = True
                break
            world.lift(k)
            world.set_down(False)
            out["lifted"] = True
        if kind == "松开" and world.carry is not None:
            out["fallen"].append(world.carry)
            if on_fall:
                on_fall(world.carry)
            world.carry = None
        tau = 0.0
        while tau < T_ - 1e-9:
            c_t, th_t, g_t, (v, w, gv) = f(tau)
            held = stuck_since is not None
            world.step_tool(c_t, th_t, g_t, (0, 0) if held else v, 0.0 if held else w, 0.0 if held else gv)
            t += DT
            dx, da = world.tool_error()
            if world.down and (dx > 3.0 or da > 4.0):
                stuck_since = stuck_since if stuck_since is not None else t
                if t - stuck_since > 1.0:
                    out["stall"] = True
                    stop = True
                    break
            else:
                stuck_since = None
                tau += DT
            for j in world.check_fallen(t):
                out["fallen"].append(j)
                if on_fall:
                    on_fall(j)
            if on_step:
                on_step(t)
        if stop:
            break
        if kind == "落下":
            if not world.landing_clear():
                out["landing_fail"] = True
                stop = True
                break
            world.set_down(True)
    world.set_down(False)
    if stop:
        c_t, th_t = world.tool_pose()
        world.place_tool(c_t, th_t, acts[0][2](1e9)[2])
    return t, out


UNSAFE = {"带进别的类", "挪开时有积木掉进洞"}


def rollout(pw, cd, k, slot, pos, th_now, g_now, rng, sigma, trials=3, why=None, keep=None, need_all=True):
    n = 0
    for trial in range(trials):
        w = copy.deepcopy(pw) if trial == 0 else ss.sense_copy(pw, rng, max(sigma, 1.0))
        c_before = np.array(w.blocks[k]["body"].position)
        _t, out = run_trip(w, actions(pw.d, cd, pos, th_now, g_now), slot, 0.0, k, look=cd["exit"] == "拉")
        if cd["exit"] == "挪":
            moved = np.hypot(*(np.array(w.blocks[k]["body"].position) - c_before)) if w.alive[k] else 0.0
            r = ("挪开时有积木掉进洞" if out["fallen"] else "挪开卡死" if out["stall"] else
                 "落下处被占" if out["landing_fail"] else
                 "没拖动" if moved < 0.5 * np.hypot(*(cd["E"] - cd["C1"])) else "")
        else:
            r = ("带进别的类" if any(w.blocks[j]["name"] != slot for j in out["fallen"]) else
                 "卡死" if out["stall"] else "落下处被占" if out["landing_fail"] else
                 ("夹不住: " + out["hold"]) if out["hold"] else
                 "兜里有别的类" if out["look"] else "目标没进洞" if k not in out["fallen"] else "")
        if trial == 0 and keep is not None:
            keep.append(w)
        if r:
            if why is not None:
                why[cd["exit"] + " " + r + ("" if trial == 0 else " (加误差)")] += 1
            if need_all or trial == 0 or r in UNSAFE:
                return -1
        else:
            n += 1
    return n


EXIT_RANK = {"抬": 0, "拉": 1}
BUDGET = 16
RELOC_BUDGET = 16
RELOC_MAX = 2


def can_take(w, k, pos, th_now, g_now, rng, sigma, budget=3):
    scene, ids = w.scene()
    if k not in ids:
        return False
    si = ids.index(k)
    names = [b["name"] for b in scene.blocks]
    cands = sorted(candidates(scene, si, pos, sigma), key=lambda cd: (sum(names[j] != names[si] for j in cd["lane"]),
                                                                       len(cd["pushed"]), EXIT_RANK[cd["exit"]], cd["time"]))
    for cd in cands[:budget]:
        if rollout(w, cd, k, names[si], pos, th_now, g_now, rng, sigma, trials=1) == 1:
            return True
    return False


def choose(pw, scene, ids, skip, pos, th_now, g_now, rng, sigma, why=None, moved=None):
    names = [b["name"] for b in scene.blocks]
    cands = []
    for si, k in enumerate(ids):
        if k in skip:
            continue
        for cd in candidates(scene, si, pos, sigma):
            nw = sum(names[j] != names[si] for j in cd["lane"])
            cands.append(((nw, len(cd["pushed"]), EXIT_RANK[cd["exit"]], cd["time"]), id(cd), cd))
    cands.sort(key=lambda x: x[:2])
    fallback = None
    for _key, _id, cd in cands[:BUDGET]:
        slot = names[cd["i"]]
        n = rollout(pw, cd, ids[cd["i"]], slot, pos, th_now, g_now, rng, sigma, why=why, need_all=False)
        cd["slot"], cd["odds"] = slot, f"{max(n, 0)}/3"
        if n == 3:
            return cd
        if n >= 2 and fallback is None:
            fallback = cd
    if fallback is not None:
        return fallback
    if "挪" not in P.EXITS:
        return None
    moved = moved or {}
    rc = []
    for si, k in enumerate(ids):
        if k in skip or moved.get(k, 0) >= RELOC_MAX:
            continue
        for cd in candidates(scene, si, pos, sigma, reloc=True):
            rc.append(((len(cd["pushed"]), cd["time"]), id(cd), cd))
    rc.sort(key=lambda x: x[:2])
    for _key, _id, cd in rc[:RELOC_BUDGET]:
        k = ids[cd["i"]]
        keep = []
        if rollout(pw, cd, k, None, pos, th_now, g_now, rng, sigma, why=why, keep=keep) != 3:
            continue
        w = keep[0]
        pos2, th2 = w.tool_pose()
        if can_take(w, k, pos2, th2, w.g, rng, sigma):
            cd["slot"], cd["odds"] = None, "挪"
            return cd
        if why is not None:
            why["挪完还是收不了"] += 1
    return None


# ---------------------------------------------------------------- 一整盘

def simulate(d, blocks, sigma=0.0, seed=0, budget=180.0, max_trips=40, rec=None, quiet=True, why=None):
    """rec: 有 .frame(world, info) 的录像器 (每 1/FPS 秒叫一次)"""
    world = ComboWorld(d, blocks)
    stats = Counter()
    info = {"t": 0.0, "slots": {}, "log": [], "phase": "", "trip": ""}
    t = 0.0
    sub = round((1.0 / FPS) / DT)
    steps = 0
    rng = np.random.default_rng(seed)

    def emit(n=1):
        if rec is not None:
            for _ in range(n):
                rec.frame(world, info)

    def log(msg):
        info["log"].append(msg)
        if not quiet:
            print(f"  [{info['t']:5.1f}s] {msg}", flush=True)

    emit(FPS)
    skip, moved = set(), {}
    last_slot = None
    trips = 0
    while trips < max_trips and t < budget:
        pw = ss.sense_copy(world, rng, sigma)
        scene, ids = pw.scene()
        c_now, th_now = world.tool_pose()
        best = choose(pw, scene, ids, skip, c_now, th_now, world.g, rng, sigma, why=why, moved=moved)
        if best is None:
            log("没有能做的了, 停")
            break
        trips += 1
        k = ids[best["i"]]
        name = world.blocks[k]["name"]
        ex_ = best["exit"]
        slot = best["slot"]
        if ex_ == "挪":
            slot = last_slot or "倒掉"
            moved[k] = moved.get(k, 0) + 1
        stats["try_" + ex_] += 1
        info["trip"] = f"第 {trips} 趟: {name} {best['method']} (试 {best.get('odds', '')})"
        info["target"] = k
        info["cd"] = best
        log(info["trip"])
        info["slots"].setdefault(slot, [])

        def on_phase(kind):
            info["phase"] = kind

        def on_step(tt):
            nonlocal steps
            steps += 1
            info["t"] = tt
            if steps % sub == 0:
                emit()

        def on_fall(j):
            got = world.blocks[j]["name"]
            info["slots"][slot].append(got)
            if slot == "倒掉":
                stats["accidents"] += 1
                log(f"{got} 挪开时掉进洞了")
            elif got != slot:
                stats["accidents"] += 1
                log(f"错块: {got} 进了 {slot} 那一格")
            else:
                log(f"{got} 进洞" + (" (目标)" if j == k else " (同类)"))

        t, res = run_trip(world, actions(d, best, c_now, th_now, world.g), slot, t, k, on_phase, on_step, on_fall,
                          look=ex_ == "拉")
        for key in ("look", "stall", "landing_fail", "hold"):
            if res[key]:
                stats[key] += 1
                log(f"失败: {key} {res[key] if res[key] is not True else ''}")
        if ex_ != "挪":
            last_slot = slot
            if world.alive[k]:
                skip.add(k)
            elif k in res["fallen"]:
                stats["ok_" + ex_] += 1
                if ex_ == "拉":
                    stats["ok_拉_" + best["drag"]] += 1
                stats["ok_进_" + best["entry"]] += 1
                skip.clear()
        if not info["slots"][slot]:
            del info["slots"][slot]
    info["phase"] = "结束"
    info["target"] = None
    info["t"] = t
    emit(FPS * 2)
    score = correct = wrong = 0
    for nm, got in info["slots"].items():
        if nm == "倒掉":
            wrong += len(got)
            continue
        bad = sum(g != nm for g in got)
        wrong += bad
        if not bad:
            correct += len(got)
            score += 5 * len(got) if len(got) >= 2 else 2 * len(got)
    return {"trips": trips, "t": round(t, 1), "left": sum(world.alive), "score": score, "correct": correct,
            "wrong_blocks": wrong, "slots": info["slots"], **{k: v for k, v in stats.items() if v}}


# ---------------------------------------------------------------- 画一张 (调试)

def draw(d, world_or_blocks, path, cands=(), scale=3.0):
    """龙门坐标俯视 (+X 右, +Y 上) 画托盘、积木、几个候选的爪子"""
    G0, G1 = np.array([-45.0, -45.0]), np.array([200.0, 205.0])
    W, H = (np.ceil((G1 - G0) * scale)).astype(int)
    img = np.full((H, W, 3), 255, np.uint8)

    def px(q):
        g = to_G(np.atleast_2d(q))
        return np.stack([(g[:, 0] - G0[0]) * scale, (G1[1] - g[:, 1]) * scale], 1)

    def fill(q, col, thick=-1):
        p = np.round(px(q) * 4).astype(np.int32).reshape(-1, 1, 2)
        if thick < 0:
            cv2.fillPoly(img, [p], col, cv2.LINE_AA, 2)
        else:
            cv2.polylines(img, [p], True, col, thick, cv2.LINE_AA, 2)

    fill(offset_convex(np.array(d.poly), 18.0), (225, 225, 225))
    fill(np.array(d.funnel), (60, 60, 60))
    fill(np.array(d.poly), (245, 245, 240))
    ramp = sc.clip(np.array(d.poly), np.array([d.floor[2], 0.0]), np.array([1.0, 0.0]))
    fill(ramp, (190, 215, 235))
    fill(np.array(d.trav), (0, 140, 0), 1)
    if isinstance(world_or_blocks, list):
        polys = {k: b["poly"] for k, b in enumerate(world_or_blocks)}
        names = {k: b["name"] for k, b in enumerate(world_or_blocks)}
    else:
        polys = world_or_blocks.polys()
        names = {k: b["name"] for k, b in enumerate(world_or_blocks.blocks)}
    for k, p in polys.items():
        col = sc.color_of(names[k])
        fill(p, col[::-1])
        fill(p, (40, 40, 40), 1)
    for cd in cands:
        for p in tool_fp(cd["C1"], cd["th"], cd["g"]):
            fill(p, (30, 90, 220))
        ax = px(axis_of(cd["C1"], cd["th"]))[0]
        cv2.circle(img, tuple(np.round(ax).astype(int)), 4, (0, 0, 200), -1)
        if cd.get("E") is not None:
            a, b = px(cd["C1"])[0], px(cd["E"])[0]
            cv2.arrowedLine(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), (0, 0, 200), 2)
    cv2.imwrite(str(path), img)
