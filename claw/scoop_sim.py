#!/usr/bin/env python3
"""兜勺 2D 物理演示 (俯视, 和相机一样: 洞口在下, +Y 在左): 随机摆好的一盘积木, 兜勺按 套 (推) -> 转 -> 拉
一块一块往洞里送, 出 mp4。规则判断 (tools/scoop.py) 说不行的, 这里也照样做, 让物理来看会发生什么。

  PYTHONPATH=<装 pymunk 的目录> python3 tools/scoop_sim.py exp/identity --n 12 --index 0 --out exp/scoop/sim_n12_0.mp4

每一趟怎么挑: 落勺的地方必须是空地 (勺子从上面下来, 不能落在积木上), 别的都不管 (碰到谁、谁跟着进勺, 物理说了算)。
所有能落勺的 (积木, 套法, 拉法) 里, 挑按几何预计带进别的类最少、碰动最少的那个 (给兜勺最好的机会)。
--safe: 最后直着往 +X 推之前 (套好、转好以后) 停下看一眼: 勺里或者前面到坡顶那条道上有别的类就抬勺放弃这一趟
        (真打的时候应该这样, 错一块整格清零; 看是按模拟里真的位置, 当作看得准)。
--planner v1..v4 (见各 choose_*/plan_v1): v4 = 先在模型里试推 (积木位置加 1 mm 误差) 再做 + 挪开腾地方 + 倒废料格。
--uniform R: 积木一样大 (外接圆半径 R), 一勺只装一块; --trays N: 不出视频批量统计。
  PYTHONPATH=<pymunk> python3 tools/scoop_sim.py exp/identity --n 12 --uniform 21 --planner v4 --servo -45 225 --trays 20

物理 (pymunk, mm / g / s):
  积木: identity 拟合出来的俯视轮廓 (凸多边形), 质量 = 体积 x 0.5 g/cm^3; 和底面的摩擦 mu 0.35 (pivot + gear 限力
  约束, 俯视摩擦的标准做法), 积木之间 0.4, 和勺子 0.25, 不弹。
  坡 (X 72 -> 97, 高 11): 中心在坡上的积木加一个往回滑的重力分量 m g sin(a), 摩擦乘 cos(a)。
  洞口: 积木中心过坡顶 past_crest 且在口里 (现在整条坡顶都是口) -> 掉进漏斗, 进这一趟目标那一类的格子。
  勺子: 半圆柱薄壳 (r_in 32, 壁厚 3), 限力的伺服 (20 N), 推不动就停 (卡住 1 s 放弃这一趟)。
  不算的 (3D 的事): 积木翻倒、叠放; 勺子在坡上整个抬起以后矮积木从勺背下面漏过去; 勺子落下时压到积木边。
"""
import argparse
import copy
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pymunk

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scoop as sc  # noqa: E402

G = 9810.0
MU_FLOOR = 0.35
DENSITY = 0.0005  # g / mm^3
CAT_BLOCK, CAT_SCOOP, CAT_WALL = 0b001, 0b010, 0b100
FPS = 30
DT = 1.0 / 600


# ---------------------------------------------------------------- 规划 (宽松: 只要落勺的地方是空地)

def path_ok(scene, path):
    d = scene.d
    poses = []
    for a, b, th in path["segments"]:
        if not (sc.in_travel(d, a) and sc.in_travel(d, b)) or sc.servo_frame(d, th) is None:
            return False
        n = max(2, int(np.hypot(*(b - a)) / 2) + 1)
        poses += [sc.shell(d, a + f * (b - a), th) for f in np.linspace(0, 1, n)]
    for c, t0, t1 in path["turns"]:
        if sc.servo_frame(d, t0) is None or sc.servo_frame(d, t1) is None:
            return False
        poses += sc.turn_shells(d, c, t0, t1)[0]
    return scene.inside(poses)


def predict(scene, i, cand):
    """按几何预计: 会一起兜走的 (勺里 + 拉的那条带子里的别的积木), 套 / 转的时候碰动的"""
    d = scene.d
    path = cand["path"]
    S, th0 = path["segments"][0][0], path["segments"][0][2]
    inside = scene.hits([sc.half_disk(S, d.r_in, th0)] + [p for p, _k in sc.sweep_region(d, path)]) - {i}
    me = scene.blocks[i]["name"]
    wrong = {j for j in inside if scene.blocks[j]["name"] != me}
    mates = inside - wrong
    pushed = (scene.hits(cand["slide_polys"] + cand["turn_polys"]) - {i}) - inside
    return wrong, mates, pushed


def land_behind(scene, poly, c, th):
    """直套: 开口朝 th, 勺壁落在积木后面的空地上、积木在两个勺尖中间的勺心 (离积木最近的那个), 没有就 None"""
    d = scene.d
    lim = d.r_in - d.clear
    u, n = sc.unit(th), sc.unit(th + 90)
    along, side = (poly - c) @ u, (poly - c) @ n
    for s_ in np.arange(-20.0, d.max_slide + 1e-6, 2.0):
        for l in (0, 2, -2, 4, -4, 6, -6, 8, -8):
            C0 = c - s_ * u + l * n
            if not sc.in_travel(d, C0):
                continue
            ls, as_ = side - l, along + s_
            if np.any(np.abs(ls) > lim):
                continue
            behind = as_ < 0
            if np.any(np.hypot(as_[behind], ls[behind]) > lim):
                continue
            sh = sc.shell(d, C0, th)
            if scene.inside([sh]) and not scene.occupied([sh]):
                return C0
    return None


def land_partial(scene, poly, c, th):
    """够不着正套的 (积木中心在勺心行程外, 贴着墙): 勺心在行程里, 积木中心在两个勺尖之间 (横着偏 <= r_in - 4),
    勺壁落在积木后面的空地上; 推的时候勺背只顶到积木的一部分, 靠墙导着走。行不行让试推说了算。"""
    d = scene.d
    u, n = sc.unit(th), sc.unit(th + 90)
    lmax = d.r_in - 4.0
    ls = sorted(np.arange(-lmax, lmax + 1e-6, 2.0), key=abs)
    for s_ in np.arange(0.0, d.max_slide + 1e-6, 2.0):
        for l in ls:
            C0 = c - s_ * u + l * n
            if not sc.in_travel(d, C0):
                continue
            if np.any((poly - C0) @ u < -(d.r_in - d.clear)):
                continue
            sh = sc.shell(d, C0, th)
            if scene.inside([sh]) and not scene.occupied([sh]):
                return C0
    return None


def plan_relaxed(scene, i, pos):
    d = scene.d
    poly = scene.blocks[i]["poly"]
    w = sc.min_width(poly)
    (cx, cy), R = cv2.minEnclosingCircle(poly.astype(np.float32))
    c = np.array([cx, cy], float)
    lim = d.r_in - d.clear
    cands = []
    landing = lambda th: land_behind(scene, poly, c, th)  # noqa: E731

    for kind in sc.PATHS:  # 直套
        th = sc.pull_path(d, c, w, kind)["th"]
        C0 = landing(th)
        if C0 is None:
            continue
        path = sc.pull_path(d, C0, w, kind)
        if abs((path["th"] - th + 180) % 360 - 180) > 3:
            C0 = landing(path["th"])
            if C0 is None:
                continue
            path = sc.pull_path(d, C0, w, kind)
        if path_ok(scene, path):
            cands.append({"method": "直套" + ("" if kind == "对正" else kind), "C0": C0, "C1": C0,
                          "th_a": path["th"], "path": path, "slide_polys": [], "turn_polys": []})
    if lim - R >= 0:  # 侧进 / 前推
        tx0, ty0, tx1, ty1 = d.travel
        C1 = np.array([min(max(cx, tx0), tx1), min(max(cy, ty0), ty1)])
        if np.hypot(*(C1 - c)) <= lim - R + 1e-6:
            for kind in sc.PATHS:
                path = sc.pull_path(d, C1, w, kind)
                if not path_ok(scene, path):
                    continue
                for k in (90, -90, 135, -135, 180):
                    th_a = path["th"] + k
                    if sc.servo_frame(d, th_a) is None:
                        continue
                    a = sc.unit(th_a)
                    L = None
                    for step in np.arange(0, d.max_slide + 1e-6, 1.0):
                        C0 = C1 - step * a
                        if not sc.in_travel(d, C0):
                            break
                        sh = sc.shell(d, C0, th_a)
                        if scene.inside([sh]) and not scene.occupied([sh]):
                            L = step
                            break
                    if L is None:
                        continue
                    C0 = C1 - L * a
                    slide = [sc.shell(d, C0 + f * L * a, th_a) for f in np.linspace(0, 1, max(2, int(L) + 1))]
                    rot, turn = sc.turn_shells(d, C1, th_a, path["th"])
                    if not scene.inside(slide + rot):
                        continue
                    m = f"侧进转{turn:.0f}°" if turn <= 100 else f"前推转{turn:.0f}°"
                    cands.append({"method": m + ("" if kind == "对正" else kind), "C0": C0, "C1": C1, "th_a": th_a,
                                  "path": path, "slide_polys": slide, "turn_polys": rot})
    best = None
    for cd in cands:
        wrong, mates, pushed = predict(scene, i, cd)
        cd.update(i=i, wrong=wrong, mates=mates, pushed=pushed,
                  score=(len(wrong), len(pushed), np.hypot(*(cd["C0"] - pos))))
        if best is None or cd["score"] < best["score"]:
            best = cd
    return best


# ---------------------------------------------------------------- 规划 v1 (积木一样大, 一勺只装一块)

PHIS = (0.0, -15.0, 15.0, -30.0, 30.0, -45.0, 45.0)  # 推的方向: 整条坡顶都是口, 斜着推过坡顶也行
ENTRY = (90, -90, 135, -135, 180)  # 侧进 / 前推时开口先朝哪 (相对推的方向)
PARTIAL = True  # 够不着正套的也试 "半套" (land_partial)
V4_LAND = True  # 挪开: 能干净收的没多, 落得下勺的多了也算 (往后两步)
RELOC_BUDGET = 60  # 挪开: 每次最多试推几个
NO_DUMP = False  # 不倒废料格


def straight_path(d, S, w, phi):
    """勺心从 S 沿 phi 直推, 推到积木中心过坡顶 past_crest (积木贴着勺背, 在勺心后面 r_in - w/2)"""
    u = sc.unit(phi)
    if u[0] < 0.3:
        return None
    S = np.asarray(S, float)
    L = (d.crest + d.past_crest + (d.r_in - w / 2) * u[0] - S[0]) / u[0]
    if L <= 1.0:
        return None
    E = S + L * u
    return {"segments": [(S, E, phi)], "turns": [], "E": E, "th": phi}


def trip_time(d, pos, C0, slide, turn, push):
    return (sc.t_move(np.hypot(*(C0 - pos)), d.v_xy, d.a_xy) + 2 * sc.t_move(d.z_down, d.v_z, d.a_z)
            + slide / d.v_push + turn / d.servo_deg_s + d.look_s + push / d.v_push)


def trip_candidates(scene, i, pos, first_only=False):
    """第 i 块所有落得下勺、走得通的一趟: 直套 / 侧进 (转 90°) / 前推 (转 135°、180°) x 推的方向 PHIS。
    每个带 lane: 推过去那条道上会被一起推进洞的别的积木 (一勺只装一块: 勺里那一圈的会被勺壁挤开, 算 pushed)。
    first_only: 找到一个道上全是同类的就返回 (只想知道有没有干净的一趟)"""
    d = scene.d
    b = scene.blocks[i]
    poly, me = b["poly"], b["name"]
    w = sc.min_width(poly)
    (cx, cy), R = cv2.minEnclosingCircle(poly.astype(np.float32))
    c = np.array([cx, cy], float)
    lim = d.r_in - d.clear
    out = []

    def consider(cd):
        path = cd["path"]
        S = path["segments"][0][0]
        lane = scene.hits([p for p, _k in sc.sweep_region(d, path)]) - {i}
        pushed = (scene.hits(cd["slide_polys"] + cd["turn_polys"]) - {i}) - lane
        push = np.hypot(*(path["E"] - S))
        t = trip_time(d, pos, cd["C0"], np.hypot(*(cd["C1"] - cd["C0"])), cd.get("turn", 0.0), push)
        cd.update(i=i, lane=lane, pushed=pushed, time=t)
        out.append(cd)
        return first_only and all(scene.blocks[j]["name"] == me for j in lane)

    tx0, ty0, tx1, ty1 = d.travel
    C1 = np.array([min(max(cx, tx0), tx1), min(max(cy, ty0), ty1)])
    can_enclose = np.hypot(*(C1 - c)) <= lim - R + 0.5
    for phi in PHIS:
        if sc.servo_frame(d, phi) is None:
            continue
        C0 = land_behind(scene, poly, c, phi)  # 直套
        m = "直套"
        if C0 is None and PARTIAL and not can_enclose:
            C0 = land_partial(scene, poly, c, phi)  # 够不着的: 半套着贴墙推
            m = "半套"
        if C0 is not None:
            path = straight_path(d, C0, w, phi)
            if path is not None and path_ok(scene, path):
                if consider({"method": f"{m}{phi:+.0f}°", "C0": C0, "C1": C0, "th_a": phi, "path": path,
                             "slide_polys": [], "turn_polys": []}):
                    return out
        if not can_enclose:
            continue
        path = straight_path(d, C1, w, phi)
        if path is None or not path_ok(scene, path):
            continue
        for k in ENTRY:  # 侧进 / 前推: 开口朝积木平移套进去, 原地转到 phi
            th_a = phi + k
            if sc.servo_frame(d, th_a) is None:
                continue
            a = sc.unit(th_a)
            L = None
            for step in np.arange(0, d.max_slide + 1e-6, 1.0):
                C0 = C1 - step * a
                if not sc.in_travel(d, C0):
                    break
                sh = sc.shell(d, C0, th_a)
                if scene.inside([sh]) and not scene.occupied([sh]):
                    L = step
                    break
            if L is None:
                continue
            C0 = C1 - L * a
            slide = [sc.shell(d, C0 + f * L * a, th_a) for f in np.linspace(0, 1, max(2, int(L) + 1))]
            rot, turn = sc.turn_shells(d, C1, th_a, phi)
            if not scene.inside(slide + rot):
                continue
            m = ("侧进转" if turn <= 100 else "前推转") + f"{turn:.0f}°{phi:+.0f}°"
            if consider({"method": m, "C0": C0, "C1": C1, "th_a": th_a, "path": path, "turn": turn,
                         "slide_polys": slide, "turn_polys": rot}):
                return out
    return out


def _fill(scene, cd, slot):
    names = [b["name"] for b in scene.blocks]
    cd["slot"] = slot
    cd["wrong"] = {j for j in cd["lane"] if names[j] != slot}
    cd["mates"] = cd["lane"] - cd["wrong"]
    return cd


def plan_v1(scene, i, pos):
    """第 i 块的最好一趟, 只要推过去那条道上没有别的类的 (一起进洞的都是同类); 没有就 None。
    挑碰动别的积木最少的, 再挑快的。"""
    me = scene.blocks[i]["name"]
    best = None
    for cd in trip_candidates(scene, i, pos):
        if any(scene.blocks[j]["name"] != me for j in cd["lane"]):
            continue
        cd["score"] = (len(cd["pushed"]), cd["time"])
        if best is None or cd["score"] < best["score"]:
            best = cd
    return None if best is None else _fill(scene, best, me)


def has_clean(scene, i):
    me = scene.blocks[i]["name"]
    for cd in trip_candidates(scene, i, np.zeros(2), first_only=True):
        if all(scene.blocks[j]["name"] == me for j in cd["lane"]):
            return True
    return False


def choose_v2(scene, ids, skip, pos, ctx):
    """v2: 有干净的一趟 (道上全是同类) 就做 (碰动最少, 再快); 没有就往废料格倒一趟腾地方。
    废料格: 已经混进错块的格子 (ctx["ruined"]); 还没有的话, 这一趟兜走的那几类里挑一类牺牲 (挑这一类已经进格的最少的)。
    倒哪一趟: 先不牺牲已经进格的分, 再挑倒完以后能干净收的积木最多的 (往后看一步), 再挑兜走的别的类最少的。"""
    names = [b["name"] for b in scene.blocks]
    live = [si for si, k in enumerate(ids) if k not in skip]
    best = None
    for si in live:
        cd = plan_v1(scene, si, pos)
        if cd is not None and (best is None or cd["score"] < best["score"]):
            best = cd
    if best is not None:
        return best
    banked = ctx["banked"]  # 类 -> 已经干净进格的块数
    ruined = ctx["ruined"]
    dirty = []
    for si in live:
        cands = trip_candidates(scene, si, pos)
        if not cands:
            continue
        cd = min(cands, key=lambda c: (len(c["lane"]), len(c["pushed"]), c["time"]))
        carried = {si} | cd["lane"]
        cls = {names[j] for j in carried}
        opts = sorted(ruined & cls) or sorted(ruined) or sorted(cls, key=lambda c: (banked.get(c, 0), c))
        slot = opts[0]
        lost_banked = 0 if slot in ruined else banked.get(slot, 0)
        others = sum(names[j] != slot and names[j] not in ruined for j in carried)
        dirty.append((cd, slot, lost_banked, others))
    if not dirty:
        return None
    dirty.sort(key=lambda x: (x[2], x[3], len(x[0]["pushed"]), x[0]["time"]))
    best, best_key = None, None
    for cd, slot, lost_banked, others in dirty[:6]:  # 往后看一步只看最好的几个
        gone = {cd["i"]} | cd["lane"]
        sub = sc.Scene(scene.d, [b for j, b in enumerate(scene.blocks) if j not in gone])
        unlocked = sum(has_clean(sub, j) for j in range(len(sub.blocks)))
        key = (lost_banked, -unlocked, others, len(cd["pushed"]), cd["time"])
        if best_key is None or key < best_key:
            best, best_key = _fill(scene, cd, slot), key
    best["dump"] = True
    best["unlocked"] = -best_key[1]
    return best


def uniform_library(lib, R):
    """每种积木的轮廓都缩放到外接圆半径 R (积木一样大)"""
    out = {}
    for nm, shapes in lib.items():
        out[nm] = []
        for p, h in shapes:
            r = cv2.minEnclosingCircle(p.astype(np.float32))[1]
            out[nm].append((p * (R / r), h))
    return out


# ---------------------------------------------------------------- 物理

def _overlap(a, b):
    """两个凸多边形有没有重叠 (分离轴)"""
    for poly in (a, b):
        for k in range(len(poly)):
            e = poly[(k + 1) % len(poly)] - poly[k]
            nrm = np.array([-e[1], e[0]])
            pa, pb = a @ nrm, b @ nrm
            if pa.max() <= pb.min() or pb.max() <= pa.min():
                return False
    return True


class World:
    def __init__(self, d, blocks):
        self._build_tray(d, blocks)
        self._build_tool()
        self.fallen = []  # (积木号, 时间)

    def _build_tray(self, d, blocks):
        """墙、坡顶两边、积木 (和用什么工具无关)"""
        self.d = d
        self.space = pymunk.Space()
        self.space.iterations = 40
        self.static = self.space.static_body
        self.alive = []
        self.blocks = []
        x0, y0, x1, y1 = d.floor
        wf = pymunk.ShapeFilter(categories=CAT_WALL, mask=CAT_BLOCK)
        cy0, cy1 = d.mouth
        walls = [((x0, y0 - 6), (x0, y1 + 6)),  # 远处 X 的墙
                 ((x0, y0 - 2), (d.crest, y0 - 2)), ((x0, y1 + 2), (d.crest, y1 + 2)),  # Y 两边 (墙脚缓坡, 推上去一点点)
                 ((d.crest, cy0), (d.crest + 60, cy0)), ((d.crest, cy1), (d.crest + 60, cy1))]  # 漏斗口两边
        if cy0 > y0 - 2:  # 老设计: 坡顶两边是墙
            walls.append(((d.crest, y0 - 2), (d.crest, cy0)))
        if cy1 < y1 + 2:
            walls.append(((d.crest, cy1), (d.crest, y1 + 2)))
        for a, b in walls:
            s = pymunk.Segment(self.static, a, b, 1.0)
            s.friction, s.elasticity, s.filter = 0.5, 0.0, wf
            self.space.add(s)
        bf = pymunk.ShapeFilter(categories=CAT_BLOCK)
        for b in blocks:
            p = b["poly"].astype(np.float32)
            mo = cv2.moments(p)
            area = mo["m00"]
            cen = np.array([mo["m10"] / area, mo["m01"] / area])
            mass = area * b["height"] * DENSITY
            verts = [tuple(v) for v in (b["poly"] - cen)]
            body = pymunk.Body(mass, pymunk.moment_for_poly(mass, verts))
            body.position = tuple(cen)
            shape = pymunk.Poly(body, verts)
            shape.friction, shape.elasticity, shape.filter = 0.63, 0.0, bf
            r_eff = 2.0 / 3.0 * math.sqrt(area / math.pi)
            piv = pymunk.PivotJoint(self.static, body, (0, 0), (0, 0))
            piv.max_bias, piv.max_force = 0, MU_FLOOR * mass * G
            gear = pymunk.GearJoint(self.static, body, 0.0, 1.0)
            gear.max_bias, gear.max_force = 0, MU_FLOOR * mass * G * r_eff
            self.space.add(body, shape, piv, gear)
            self.blocks.append({"name": b["name"], "height": b["height"], "body": body, "shape": shape,
                                "piv": piv, "gear": gear, "mass": mass, "r_eff": r_eff})
            self.alive.append(True)
    def _build_tool(self):
        """勺子: 限力伺服 (control 是指令, scoop 是真的勺子)"""
        d = self.d
        self.control = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.scoop = pymunk.Body(2000.0, pymunk.moment_for_circle(2000.0, 0, d.r_out))
        rm = (d.r_in + d.r_out) / 2
        self.scoop_shapes = []
        angs = np.radians(np.linspace(90, 270, 25))
        for a0, a1 in zip(angs[:-1], angs[1:]):
            s = pymunk.Segment(self.scoop, (rm * math.cos(a0), rm * math.sin(a0)),
                               (rm * math.cos(a1), rm * math.sin(a1)), d.wall / 2)
            s.friction, s.elasticity = 0.4, 0.0
            self.scoop_shapes.append(s)
        self.space.add(self.control, self.scoop, *self.scoop_shapes)
        self.pivot = pymunk.PivotJoint(self.control, self.scoop, (0, 0), (0, 0))
        self.pivot.max_bias, self.pivot.max_force = 400.0, 2.0e7
        self.gear = pymunk.GearJoint(self.control, self.scoop, 0.0, 1.0)
        self.gear.max_bias, self.gear.max_force = 10.0, 7.0e8
        self.space.add(self.pivot, self.gear)
        self.set_down(False)
        self.place_scoop(np.array([d.travel[2], (d.travel[1] + d.travel[3]) / 2]), 0.0)

    def set_down(self, down):
        self.down = down
        f = pymunk.ShapeFilter(categories=CAT_SCOOP, mask=CAT_BLOCK if down else 0)
        for s in self.scoop_shapes:
            s.filter = f

    def place_scoop(self, c, th_deg):
        for b in (self.control, self.scoop):
            b.position = tuple(c)
            b.angle = math.radians(th_deg)
            b.velocity = (0, 0)
            b.angular_velocity = 0
        self.space.reindex_shapes_for_body(self.scoop)

    def scoop_pose(self):
        return np.array(self.scoop.position), math.degrees(self.scoop.angle)

    def landing_clear(self):
        for s in self.scoop_shapes:
            q = s.filter
            s.filter = pymunk.ShapeFilter(categories=CAT_SCOOP, mask=CAT_BLOCK)
            hit = self.space.shape_query(s)
            s.filter = q
            if hit:
                return False
        return True

    def step(self, target_c, target_th, vel, omega=0.0):
        self.tray_forces()
        self.control.position = tuple(target_c)
        self.control.velocity = tuple(vel)
        self.control.angle = math.radians(target_th)
        self.control.angular_velocity = omega
        self.space.step(DT)

    def tray_forces(self):
        """底面摩擦 (坡上乘 cos) 和坡上往回滑的重力分量"""
        d = self.d
        a = math.atan2(d.slope_h, d.crest - d.floor[2])
        for k, b in enumerate(self.blocks):
            if not self.alive[k]:
                continue
            body = b["body"]
            x = body.position.x
            on_slope = d.floor[2] < x < d.crest
            cosf = math.cos(a) if on_slope else 1.0
            b["piv"].max_force = MU_FLOOR * b["mass"] * G * cosf
            b["gear"].max_force = MU_FLOOR * b["mass"] * G * b["r_eff"] * cosf
            if on_slope:
                body.apply_force_at_world_point((-b["mass"] * G * math.sin(a), 0.0), body.position)

    def check_fallen(self, t):
        d = self.d
        out = []
        for k, b in enumerate(self.blocks):
            if not self.alive[k]:
                continue
            p = b["body"].position
            if p.x > d.crest + d.past_crest and d.mouth[0] < p.y < d.mouth[1]:
                self.alive[k] = False
                self.space.remove(b["body"], b["shape"], b["piv"], b["gear"])
                self.fallen.append((k, t))
                out.append(k)
        return out

    def look(self, name):
        """上坡前看一眼: 勺里 (背面那一半) 和前面到坡顶那条道上的别的类 (名字)"""
        d = self.d
        c, th = self.scoop_pose()
        u, n = sc.unit(th), sc.unit(th + 90)
        half = d.r_out + d.clear
        ahead = max((d.crest + d.past_crest - c[0]) / max(u[0], 0.2), 1.0)
        lane = np.array([c + half * n, c + half * n + ahead * u, c - half * n + ahead * u, c - half * n])
        cav = sc.half_disk(c, d.r_in + d.clear, th)
        bad = []
        for k, p in self.polys().items():
            if self.blocks[k]["name"] == name:
                continue
            if _overlap(p, lane) or _overlap(p, cav):
                bad.append(self.blocks[k]["name"])
        return bad

    def polys(self):
        out = {}
        for k, b in enumerate(self.blocks):
            if self.alive[k]:
                out[k] = np.array([tuple(b["body"].local_to_world(v)) for v in b["shape"].get_vertices()])
        return out

    def scene(self):
        """现在的样子做成 scoop.Scene (只放还在盘里的), 返回 (Scene, 场景号 -> 积木号)"""
        ps = self.polys()
        ids = sorted(ps)
        blocks = [{"poly": ps[k], "name": self.blocks[k]["name"], "keep": False, "height": self.blocks[k]["height"]}
                  for k in ids]
        return sc.Scene(self.d, blocks), ids


# ---------------------------------------------------------------- 动作

def actions_for(d, cand, pos, th_now, look=False):
    """一趟的动作: [(种类, 时长, 函数 tau -> (c, th, v))]; look: 最后直着推上坡那段之前停下看一眼"""
    acts = []

    def lin(a, b, th_a, th_b, T, kind):
        a, b = np.asarray(a, float), np.asarray(b, float)
        v = (b - a) / T if T > 0 else np.zeros(2)
        w = math.radians(th_b - th_a) / T if T > 0 else 0.0
        return (kind, T, lambda tau: (a + (b - a) * min(tau / T, 1.0) if T > 0 else b,
                                      th_a + (th_b - th_a) * (min(tau / T, 1.0) if T > 0 else 1.0),
                                      (v, w) if tau < T else (np.zeros(2), 0.0)))

    th_a = sc.servo_frame(d, cand["th_a"])
    T = max(sc.t_move(np.hypot(*(cand["C0"] - pos)), d.v_xy, d.a_xy), abs(th_a - th_now) / d.servo_deg_s)
    acts.append(lin(pos, cand["C0"], th_now, th_a, T, "空中移过去"))
    acts.append(lin(cand["C0"], cand["C0"], th_a, th_a, sc.t_move(d.z_down, d.v_z, d.a_z), "落勺"))
    L = np.hypot(*(cand["C1"] - cand["C0"]))
    if L > 0.5:
        acts.append(lin(cand["C0"], cand["C1"], th_a, th_a, L / d.v_push, "套进去"))
    th = th_a
    segs = cand["path"]["segments"]
    for k, (a, b, th_seg) in enumerate(segs):
        ts = sc.servo_frame(d, th_seg)
        if abs(ts - th) > 0.5:
            acts.append(lin(a, a, th, ts, abs(ts - th) / d.servo_deg_s, "原地转"))
            th = ts
        if look and k == len(segs) - 1:  # 最后一段是直着推上坡: 推之前看
            acts.append(lin(a, a, th, th, d.look_s, "看一眼"))
        acts.append(lin(a, b, th, th, np.hypot(*(b - a)) / d.v_push, "拉"))
    E = cand["path"]["E"]
    acts.append(lin(E, E, th, th, sc.t_move(d.z_down, d.v_z, d.a_z), "抬勺"))
    return acts


# ---------------------------------------------------------------- 画

VIEW = (-35.0, -45.0, 150.0, 190.0)  # X0 Y0 X1 Y1
S = 3.2
PANEL = 470


def wrap(text, font, width):
    lines, cur = [], ""
    for ch in text:
        if cur and font.getlength(cur + ch) > width:
            lines.append(cur)
            cur = "    " + ch
        else:
            cur += ch
    return lines + [cur]


def to_px(p):
    p = np.atleast_2d(p)
    u = (VIEW[3] - p[:, 1]) * S
    v = (p[:, 0] - VIEW[0]) * S
    return np.stack([u, v], axis=1)


def bgr(rgb):
    return (int(rgb[2]), int(rgb[1]), int(rgb[0]))


class Painter:
    def __init__(self, d):
        self.d = d
        self.W = int((VIEW[3] - VIEW[1]) * S)
        self.H = int((VIEW[2] - VIEW[0]) * S)
        self.H += self.H % 2
        self.font = sc.font(19)
        self.font_s = sc.font(16)
        self.font_b = sc.font(23)
        self.base = self._base()

    def poly(self, img, p, color, thick=-1):
        q = np.round(to_px(p) * 4).astype(np.int32).reshape(-1, 1, 2)
        if thick < 0:
            cv2.fillPoly(img, [q], color, cv2.LINE_AA, 2)
        else:
            cv2.polylines(img, [q], True, color, thick, cv2.LINE_AA, 2)

    def _base(self):
        d = self.d
        img = np.full((self.H, self.W, 3), 45, np.uint8)
        x0, y0, x1, y1 = d.floor
        rect = lambda a, b, c, e: np.array([[a, b], [c, b], [c, e], [a, e]], float)  # noqa: E731
        self.poly(img, rect(x0 - d.allow, y0 - d.allow, x1, y1 + d.allow), (150, 150, 150))
        self.poly(img, rect(x0, y0, x1, y1), (222, 222, 218))
        for k in range(10):
            xa = x1 + (d.crest - x1) * k / 10
            xb = x1 + (d.crest - x1) * (k + 1) / 10
            g = int(212 - 40 * k / 10)
            self.poly(img, rect(xa, y0 - d.allow, xb, y1 + d.allow), (g, g, g - 4))
        cy0, cy1 = d.mouth
        self.poly(img, rect(d.crest, cy0, VIEW[2], cy1), (25, 25, 25))
        self.poly(img, rect(x0 - 12, y0 - 10, x0, y1 + 10), (90, 90, 90))
        return img

    def frame(self, world, info):
        d = self.d
        img = self.base.copy()
        if info.get("plan_shell") is not None:
            self.poly(img, info["plan_shell"], (230, 180, 120), 1)
        for k, p in world.polys().items():
            col = bgr(sc.color_of(world.blocks[k]["name"]))
            self.poly(img, p, col)
            edge = (60, 60, 60)
            th = 1
            if k == info.get("target"):
                edge, th = (180, 60, 255), 3
            self.poly(img, p, edge, th)
        self.draw_tool(img, world)
        panel = self._panel(world, info)
        out = np.concatenate([img, panel], axis=1)
        return out

    def draw_tool(self, img, world):
        c, th = world.scoop_pose()
        shell = sc.shell(self.d, c, th)
        if world.down:
            self.poly(img, shell, (200, 95, 30))
        else:
            self.poly(img, shell, (235, 190, 140), 2)
        cv2.circle(img, tuple(np.round(to_px(c)[0]).astype(int)), 3, (200, 95, 30) if world.down else (235, 190, 140), -1,
                   cv2.LINE_AA)

    def _panel(self, world, info):
        from PIL import Image, ImageDraw
        im = Image.new("RGB", (PANEL, self.H), (250, 250, 248))
        dr = ImageDraw.Draw(im)
        y = 12
        dr.text((14, y), info["title"], fill=(20, 20, 20), font=self.font_b)
        y += 34
        dr.text((14, y), f"t = {info['t']:5.1f} s    (1:1 实时)", fill=(60, 60, 60), font=self.font)
        y += 28
        dr.text((14, y), info.get("trip", ""), fill=(20, 20, 20), font=self.font)
        y += 26
        dr.text((14, y), info.get("phase", ""), fill=(30, 90, 200), font=self.font)
        y += 26
        for line in info.get("predict", []):
            for ln in wrap(line, self.font_s, PANEL - 28):
                dr.text((14, y), ln, fill=(110, 110, 110), font=self.font_s)
                y += 22
        y += 8
        dr.line((14, y, PANEL - 14, y), fill=(200, 200, 200))
        y += 8
        dr.text((14, y), "进了洞的 (按这一趟目标那一类的格子)", fill=(20, 20, 20), font=self.font)
        y += 28
        total = 0
        for name, got in info["slots"].items():
            wrong = [g for g in got if g != name]
            n = len(got)
            pts = 0 if wrong else (5 * n if n >= 2 else 2 * n)
            total += pts
            col = sc.color_of(name)
            dr.rectangle((14, y + 3, 30, y + 19), fill=col, outline=(60, 60, 60))
            txt = f"{name}: {n - len(wrong)} 块"
            if wrong:
                txt += f" + 错块 {'、'.join(wrong)} -> 0 分"
            else:
                txt += f" -> {pts} 分"
            for ln in wrap(txt, self.font_s, PANEL - 52):
                dr.text((38, y), ln, fill=(200, 30, 30) if wrong else (20, 20, 20), font=self.font_s)
                y += 22
            y += 2
        dr.text((14, y + 2), f"得分 {total}    盘里还剩 {sum(world.alive)} 块", fill=(20, 20, 20), font=self.font)
        y += 36
        dr.line((14, y, PANEL - 14, y), fill=(200, 200, 200))
        y += 8
        rows = [(ln, col) for line, col in info["log"] for ln in wrap(line, self.font_s, PANEL - 28)]
        for line, col in rows[-max(1, (self.H - y) // 22):]:
            dr.text((14, y), line, fill=col, font=self.font_s)
            y += 22
        return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- 一整盘

def run_trip(world, acts, slot, t, on_phase=None, on_step=None, on_fall=None, on_landed=None):
    """把一趟的动作在 world 里做一遍 (world 会变)。返回 (t, out):
    out = {"fallen": [积木号], "stall": 卡死了, "look": 看一眼发现的别的类 (放弃了), "landing_fail": 落勺的地方被占了}"""
    out = {"fallen": [], "stall": False, "look": None, "landing_fail": False}
    stuck_since = None
    stop = False
    for kind, T, f in acts:
        if on_phase:
            on_phase(kind)
        if kind == "落勺":
            c0, th0, _ = f(0.0)
            world.place_scoop(c0, th0)
        if kind == "抬勺":
            world.set_down(False)
        if kind == "看一眼":
            bad = world.look(slot)
            if bad:
                out["look"] = bad
                stop = True
                break
        tau = 0.0
        while tau < T - 1e-9:
            c_t, th_t, (v, w) = f(tau)
            held = stuck_since is not None
            world.step(c_t, th_t, (0, 0) if held else v, 0.0 if held else w)
            t += DT
            cnow, thnow = world.scoop_pose()
            if world.down and (np.hypot(*(cnow - c_t)) > 3.0 or abs(thnow - th_t) > 4.0):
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
        if kind == "落勺":
            if not world.landing_clear():
                out["landing_fail"] = True
                stop = True
                break
            world.set_down(True)
            if on_landed:
                on_landed()
    world.set_down(False)
    if stop:  # 抬起来
        c_t, th_t = world.scoop_pose()
        world.place_scoop(c_t, th_t)
    return t, out


PERTURB_XY = 1.0   # 试推时积木位置的误差 (mm, 正态, 截到 2 = clear): 看得不准、真机和模型不一样
PERTURB_TH = 2.0   # 角度 (度)


def perturbed(world, rng):
    w = copy.deepcopy(world)
    for k, b in enumerate(w.blocks):
        if not w.alive[k]:
            continue
        body = b["body"]
        e = np.clip(rng.normal(0, PERTURB_XY, 2), -2.0, 2.0)
        body.position = (body.position.x + e[0], body.position.y + e[1])
        body.angle += math.radians(np.clip(rng.normal(0, PERTURB_TH), -4.0, 4.0))
        w.space.reindex_shapes_for_body(body)
    return w


WHY = None  # 调试: 设成 collections.Counter() 记下试推失败的原因


def sense_copy(world, rng, sigma):
    """规划看到的样子: 每块积木位置加误差 (正态 sigma mm, 截到 2.5 sigma), 角度 1.5 sigma 度"""
    w = copy.deepcopy(world)
    if sigma <= 0:
        return w
    for k, b in enumerate(w.blocks):
        if not w.alive[k]:
            continue
        body = b["body"]
        e = np.clip(rng.normal(0, sigma, 2), -2.5 * sigma, 2.5 * sigma)
        body.position = (body.position.x + e[0], body.position.y + e[1])
        body.angle += math.radians(np.clip(rng.normal(0, 1.5 * sigma), -4 * sigma, 4 * sigma))
        w.space.reindex_shapes_for_body(body)
    relax(w)
    return w


def relax(w, t=0.15):
    """加了误差的积木会互相穿插 (真的识别不会给出穿插的位姿): 让物理把它们推开 (很硬的穿插修正), 再把速度清零"""
    sp = w.space
    old = sp.collision_bias
    sp.collision_bias = 1e-9
    for _ in range(int(round(t / DT))):
        sp.step(DT)
    sp.collision_bias = old
    for k, b in enumerate(w.blocks):
        if w.alive[k]:
            b["body"].velocity, b["body"].angular_velocity = (0, 0), 0


def rollout_ok(world, cd, k, slot, pos, th_now, look, dump, rng, trials=3):
    """先在模型里试推: 第一次照看到的位置, 后面几次积木位置加误差; 每次都要 目标进洞、没卡死、
    (不是倒废料的话) 进洞的都是这一格的类、看一眼没发现别的类"""
    d = world.d
    for trial in range(trials):
        w = copy.deepcopy(world) if trial == 0 else perturbed(world, rng)
        _t, out = run_trip(w, actions_for(d, cd, pos, th_now, look=look), slot, 0.0)
        why = ("卡死" if out["stall"] else "落勺处被占" if out["landing_fail"] else "看一眼放弃" if out["look"] else
               "目标没进洞" if k not in out["fallen"] else
               "带进别的类" if not dump and any(w.blocks[j]["name"] != slot for j in out["fallen"]) else "")
        if why:
            if WHY is not None:
                WHY[("倒" if dump else "收") + why + ("" if trial == 0 else "(加误差)")] += 1
            return False
    return True


def block_state(scene, i):
    """(有没有干净的一趟, 有没有落得下勺的一趟)"""
    me = scene.blocks[i]["name"]
    cs = trip_candidates(scene, i, np.zeros(2), first_only=True)
    return any(all(scene.blocks[j]["name"] == me for j in c["lane"]) for c in cs), bool(cs)


def choose_v3(world, scene, ids, skip, pos, th_now, ctx, rng, budget=12):
    """v3 = v2 + 真推之前先在模型里试推 (rollout_ok): 干净的那几趟按 (道上别的类几块, 碰动几块, 快慢) 排, 一个个试,
    第一个每次都成功的就做 (道上有别的类的也可以试: 可能被勺尖拨开); 都不行再按 v2 的办法挑倒废料格的, 也要试推成功"""
    names = [b["name"] for b in scene.blocks]
    live = [si for si, k in enumerate(ids) if k not in skip]
    nwrong = lambda c: sum(names[j] != names[c["i"]] for j in c["lane"])  # noqa: E731
    cands = []
    per_block = {}
    for si in live:
        cs = trip_candidates(scene, si, pos)
        per_block[si] = cs
        cs = sorted(cs, key=lambda c: (nwrong(c), len(c["pushed"]), c["time"]))
        cands += cs[:3]
    cands.sort(key=lambda c: (nwrong(c), len(c["pushed"]), c["time"]))
    for cd in cands[:budget]:
        if nwrong(cd) > 1:
            break
        slot = names[cd["i"]]
        if rollout_ok(world, cd, ids[cd["i"]], slot, pos, th_now, True, False, rng):
            return _fill(scene, cd, slot)
    if ctx.get("no_dump") or NO_DUMP:
        return None
    return dump_v3(world, scene, ids, live, per_block, pos, th_now, ctx, rng, budget)


def dump_v3(world, scene, ids, live, per_block, pos, th_now, ctx, rng, budget=12):
    """倒废料格的那一趟 (见 choose_v2), 也要试推成功 (目标进洞、没卡死)"""
    names = [b["name"] for b in scene.blocks]
    ruined, banked = ctx["ruined"], ctx["banked"]
    dirty = []
    for si in live:
        for cd in sorted(per_block[si], key=lambda c: (len(c["lane"]), len(c["pushed"]), c["time"]))[:2]:
            carried = {si} | cd["lane"]
            cls = {names[j] for j in carried}
            slot = (sorted(ruined & cls) or sorted(ruined) or sorted(cls, key=lambda c: (banked.get(c, 0), c)))[0]
            lost_banked = 0 if slot in ruined else banked.get(slot, 0)
            others = sum(names[j] != slot and names[j] not in ruined for j in carried)
            dirty.append((lost_banked, others, len(cd["pushed"]), cd["time"], id(cd), cd, slot))
    dirty.sort(key=lambda x: x[:5])
    for lost_banked, others, _np, _t, _id, cd, slot in dirty[:budget]:
        if rollout_ok(world, cd, ids[cd["i"]], slot, pos, th_now, False, True, rng):
            cd = _fill(scene, cd, slot)
            cd["dump"] = True
            cd["unlocked"] = "?"
            return cd
    return None


RELOC_DIRS = (180.0, 135.0, -135.0, 90.0, -90.0, 45.0, -45.0, 0.0)  # 挪开往哪推
RELOC_D = (15.0, 30.0)  # 推多远 (积木中心挪多少)


def relocation_candidates(scene, i, pos):
    """把第 i 块在平底上推开一段 (不进洞) 的那些走法: 和收的时候一样套 (直套 / 侧进 / 前推), 往 RELOC_DIRS 推 RELOC_D"""
    d = scene.d
    poly = scene.blocks[i]["poly"]
    w = sc.min_width(poly)
    (cx, cy), R = cv2.minEnclosingCircle(poly.astype(np.float32))
    c = np.array([cx, cy], float)
    lim = d.r_in - d.clear
    x0, y0, x1, y1 = d.floor
    tx0, ty0, tx1, ty1 = d.travel
    C1 = np.array([min(max(cx, tx0), tx1), min(max(cy, ty0), ty1)])
    can_enclose = np.hypot(*(C1 - c)) <= lim - R + 0.5
    out = []
    for psi in RELOC_DIRS:
        if sc.servo_frame(d, psi) is None:
            continue
        u = sc.unit(psi)
        engs = []
        C0 = land_behind(scene, poly, c, psi)
        if C0 is not None:
            engs.append(("直套", C0, C0, psi, 0.0, [], []))
        if can_enclose:
            for k in ENTRY:
                th_a = psi + k
                if sc.servo_frame(d, th_a) is None:
                    continue
                a = sc.unit(th_a)
                L = None
                for step in np.arange(0, d.max_slide + 1e-6, 2.0):
                    C0 = C1 - step * a
                    if not sc.in_travel(d, C0):
                        break
                    sh = sc.shell(d, C0, th_a)
                    if scene.inside([sh]) and not scene.occupied([sh]):
                        L = step
                        break
                if L is None:
                    continue
                C0 = C1 - L * a
                slide = [sc.shell(d, C0 + f * L * a, th_a) for f in np.linspace(0, 1, max(2, int(L) + 1))]
                rot, turn = sc.turn_shells(d, C1, th_a, psi)
                if scene.inside(slide + rot):
                    engs.append(("侧进" if turn <= 100 else "前推", C0, C1, th_a, turn, slide, rot))
                    break  # 每个方向一种套法就够
        for m, C0, C1_, th_a, turn, slide, rot in engs[:2]:
            for D in RELOC_D:
                dest = poly + D * u
                if dest[:, 0].min() < x0 or dest[:, 0].max() > x1 or dest[:, 1].min() < y0 or dest[:, 1].max() > y1:
                    continue
                E = c + (D + d.r_in - w / 2) * u
                S = np.asarray(C1_, float)
                if (E - S) @ u <= 1.0:
                    continue
                path = {"segments": [(S, E, psi)], "turns": [], "E": E, "th": psi}
                if not path_ok(scene, path):
                    continue
                t = trip_time(d, pos, C0, np.hypot(*(C1_ - C0)), turn, np.hypot(*(E - S)))
                out.append({"method": f"{m}挪开{psi:+.0f}° {D:.0f} mm", "C0": C0, "C1": C1_, "th_a": th_a, "path": path,
                            "turn": turn, "slide_polys": slide, "turn_polys": rot, "i": i, "time": t, "D": D})
    return out


def choose_v4(world, scene, ids, skip, pos, th_now, ctx, rng, budget=12, reloc_budget=None):
    """v4 = v3 + 挪开: 没有干净的一趟时, 先试着把一块推开一段 (不进洞) 腾地方 —— 在模型里试推,
    挑推完以后 "有干净一趟的积木" 多出来最多的那一下; 一块都没多的话 (V4_LAND), 挑 "落得下勺的积木" 多出来最多的
    (往后两步); 挪不出来再倒废料格。"""
    reloc_budget = reloc_budget or RELOC_BUDGET
    cd = choose_v3(world, scene, ids, skip, pos, th_now, dict(ctx, no_dump=True), rng, budget)
    if cd is not None:
        return cd
    d = scene.d
    names = [b["name"] for b in scene.blocks]
    live = [si for si, k in enumerate(ids) if k not in skip]
    before = {si: block_state(scene, si) for si in range(len(scene.blocks))}
    stuck = [si for si in range(len(scene.blocks)) if not before[si][0]]
    cents = np.array([b["poly"].mean(axis=0) for b in scene.blocks])
    cands = []
    for si in live:
        near = sum(np.hypot(*(cents[j] - cents[si])) < 70 for j in stuck if j != si)
        for cd in relocation_candidates(scene, si, pos):
            cands.append((-near, cd["time"], id(cd), cd))
    cands.sort(key=lambda x: x[:3])
    best, best_gain = None, (0, 0)
    for _n, _t, _id, cd in cands[:reloc_budget]:
        w = copy.deepcopy(world)
        _tt, out = run_trip(w, actions_for(d, cd, pos, th_now, look=False), names[cd["i"]], 0.0)
        if out["stall"] or out["landing_fail"] or out["fallen"]:
            continue
        sc2, ids2 = w.scene()
        c_old, c_new = cents[cd["i"]], sc2.blocks[ids2.index(ids[cd["i"]])]["poly"].mean(axis=0)
        g_clean = g_land = 0
        for j2, k2 in enumerate(ids2):
            j = ids.index(k2)
            cj = sc2.blocks[j2]["poly"].mean(axis=0)
            if min(np.hypot(*(cj - c_old)), np.hypot(*(cj - c_new)), np.hypot(*(cj - cents[j]))) > 75:
                continue  # 离得远的不会变
            clean, land = block_state(sc2, j2)
            g_clean += int(clean) - int(before[j][0])
            g_land += int(land) - int(before[j][1])
        gain = (g_clean, g_land if V4_LAND else 0)
        if gain > best_gain:
            best, best_gain = cd, gain
    if best is not None:
        best = dict(best, slot=names[best["i"]], wrong=set(), mates=set(), pushed=set(), lane=set(), reloc=True,
                    gain=best_gain[0], gain_land=best_gain[1])
        return best
    if NO_DUMP:
        return None
    per_block = {si: trip_candidates(scene, si, pos) for si in live}
    return dump_v3(world, scene, ids, live, per_block, pos, th_now, ctx, rng, budget)

PLANNERS = {"relaxed": plan_relaxed, "v1": plan_v1, "v2": None, "v3": None, "v4": None}  # v2 / v3 一次挑整盘


def simulate(d, blocks, out, title, budget=180.0, max_trips=20, safe=False, planner="relaxed", quiet=False,
             sense=0.0, seed=0):
    """out = None: 不出视频 (批量统计用)。sense > 0: 规划看到的积木位置有误差 (sense_copy), 执行用真的"""
    global PERTURB_XY
    if sense > 0:
        PERTURB_XY = max(PERTURB_XY, sense)
    rng_sense = np.random.default_rng(seed)
    plan = PLANNERS[planner]
    world = World(d, blocks)
    ff = painter = None
    if out is not None:
        painter = Painter(d)
        W, H = painter.W + PANEL, painter.H
        ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                               "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
                               "-preset", "veryfast", str(out)], stdin=subprocess.PIPE)
    stats = {"stalls": 0, "look_aborts": 0, "landing_fail": 0, "relocations": 0, "dumped": 0, "accidents": 0}
    info = {"title": title, "t": 0.0, "slots": {}, "log": [], "predict": []}
    t = 0.0
    next_frame = 0.0
    sub = round((1.0 / FPS) / DT)
    steps_done = 0

    def emit(n=1):
        if ff is None:
            return
        for _ in range(n):
            ff.stdin.write(painter.frame(world, info).tobytes())

    def log(msg, col=(40, 40, 40)):
        info["log"].append((msg, col))
        if not quiet:
            print(f"  [{max(t, info['t']):5.1f}s] {msg}")

    emit(FPS)  # 开头停 1 s
    skip = set()
    trips = 0
    while trips < max_trips and t < budget:
        pw = sense_copy(world, rng_sense, sense) if sense > 0 else world
        scene, ids = pw.scene()
        pos, th_now = world.scoop_pose()
        best = None
        if planner in ("v2", "v3", "v4"):
            slots = info["slots"]
            ruined = {sl for sl, got in slots.items() if any(g != sl for g in got)}
            ctx = {"ruined": ruined, "banked": {sl: len(got) for sl, got in slots.items() if sl not in ruined}}
            if planner == "v2":
                best = choose_v2(scene, ids, skip, pos, ctx)
            elif planner == "v3":
                best = choose_v3(pw, scene, ids, skip, pos, th_now, ctx, np.random.default_rng(trips))
            else:
                best = choose_v4(pw, scene, ids, skip, pos, th_now, ctx, np.random.default_rng(trips))
            if best is not None:
                best_k = ids[best["i"]]
        else:
            for si, k in enumerate(ids):
                if k in skip:
                    continue
                cd = plan(scene, si, pos)
                if cd is None:
                    continue
                if best is None or cd["score"] < best["score"]:
                    best, best_k = cd, k
        if best is None:
            log("没有不带错块、又能落勺的一趟了, 停" if planner == "v1" else
                "没有哪一块能落勺了 (勺子要一块 70 mm 的半圆空地), 停", (200, 30, 30))
            break
        trips += 1
        k = best_k
        name = world.blocks[k]["name"]
        slot = best.get("slot", name)
        dump = best.get("dump", False)
        reloc = best.get("reloc", False)
        info["target"] = k
        nm = lambda js: "、".join(scene.blocks[j]["name"] for j in sorted(js)) or "无"  # noqa: E731
        if reloc:
            info["trip"] = f"第 {trips} 趟: 挪开 {name}, 腾地方"
            info["predict"] = [f"{best['method']}", f"    试推: 挪完以后多出 {best['gain']} 块能干净收、"
                               f"{best['gain_land']} 块落得下勺"]
            log(f"第 {trips} 趟 挪开 {name} ({best['method']}), 多出 {best['gain']} 块能收", (60, 110, 170))
            stats["relocations"] += 1
        elif dump:
            info["trip"] = f"第 {trips} 趟: 倒进废料格 ({slot} 那一格), 腾地方"
            info["predict"] = [f"目标 {name} ({best['method']}), 道上一起走: {nm(best['lane'])}",
                               f"    倒完以后能干净收的: {best['unlocked']} 块   碰动: {len(best['pushed'])} 块"]
            log(f"第 {trips} 趟 腾地方: {name} + {nm(best['lane'])} -> 废料格 ({slot})", (120, 80, 160))
        else:
            info["trip"] = f"第 {trips} 趟: {name} ({best['method']})"
            info["predict"] = [f"几何预计 一起进勺的别的类: {nm(best['wrong'])}",
                               f"    同类一起: {nm(best['mates'])}   碰动: {len(best['pushed'])} 块"]
            if best["wrong"]:
                info["predict"].append("(规则模型不会做这一趟; 这里照做, 看物理)")
            log(f"第 {trips} 趟 {name} {best['method']}" + (f" (预计带进 {nm(best['wrong'])})" if best["wrong"] else ""))
        info["plan_shell"] = sc.shell(d, best["C0"], best["th_a"])
        info["slots"].setdefault(slot, [])
        acts = actions_for(d, best, pos, th_now, look=safe and not dump and not reloc)

        def on_phase(kind):
            info["phase"] = kind

        def on_step(tt):
            nonlocal steps_done
            steps_done += 1
            info["t"] = tt
            if steps_done % sub == 0:
                emit()

        def on_fall(j):
            got = world.blocks[j]["name"]
            info["slots"][slot].append(got)
            if dump:
                stats["dumped"] += 1
                log(f"{got} 倒进废料格", (120, 80, 160))
            elif got != slot:
                stats["accidents"] += 1
                log(f"错块: {got} 跟着进了 {slot} 那一格!", (200, 30, 30))
            else:
                log(f"{got} 进洞" + (" (目标)" if j == k else " (同类)"), (20, 130, 40))

        def on_landed():
            info["plan_shell"] = None

        t, res = run_trip(world, acts, slot, t, on_phase, on_step, on_fall, on_landed)
        if res["look"]:
            log(f"推之前看一眼: 前面道上有 {'、'.join(res['look'])}, 抬勺放弃", (200, 120, 0))
            stats["look_aborts"] += 1
        if res["stall"]:
            log("推不动: 积木被顶死了 (真机会顶翻/丢步), 放弃这一趟", (200, 30, 30))
            stats["stalls"] += 1
        if res["landing_fail"]:
            log("落勺的地方被占了, 换一块", (200, 30, 30))
            stats["landing_fail"] += 1
        world.set_down(False)
        info["plan_shell"] = None
        if reloc:
            pass
        elif world.alive[k]:
            log(f"目标 {name} 没进洞", (200, 30, 30))
            skip.add(k)
        else:
            skip.clear()
        if not info["slots"][slot]:
            del info["slots"][slot]
    info["phase"] = "结束"
    info["target"] = None
    info["t"] = t
    emit(FPS * 3)
    if ff is not None:
        ff.stdin.close()
        ff.wait()
    left = sum(world.alive)
    score = correct = wrong_blocks = wrong_slots = 0
    for name, got in info["slots"].items():
        bad = sum(g != name for g in got)
        wrong_blocks += bad
        if bad:
            wrong_slots += 1
        else:
            correct += len(got)
            score += 5 * len(got) if len(got) >= 2 else 2 * len(got)
    return {"trips": trips, "t": round(t, 1), "left": left, "score": score, "correct": correct,
            "wrong_blocks": wrong_blocks, "wrong_slots": wrong_slots, "slots": info["slots"],
            "fallen": len(world.fallen), **stats}


def _batch_one(job):
    global PARTIAL, NO_DUMP, V4_LAND, RELOC_BUDGET
    d, blocks, safe, planner, (PARTIAL, NO_DUMP, V4_LAND, RELOC_BUDGET) = job  # 子进程不一定是 fork 出来的: 开关跟着任务走
    return simulate(d, blocks, None, "", max_trips=40, safe=safe, planner=planner, quiet=True)


def batch(d, trays, safe, planner, workers):
    """一串托盘不出视频地跑完, 打印每盘和总的"""
    from multiprocessing import Pool
    with Pool(workers) as pool:
        sw = (PARTIAL, NO_DUMP, V4_LAND, RELOC_BUDGET)
        res = pool.map(_batch_one, [(d, b, safe, planner, sw) for b in trays], chunksize=1)
    n = len(trays[0])
    for k, r in enumerate(res):
        print(f"  #{k:2d} 对的 {r['correct']:2d}/{n}  倒掉 {r['dumped']}  意外错块 {r['accidents']}  剩 {r['left']:2d}  得分 {r['score']:3d}  "
              f"{r['trips']:2d} 趟 {r['t']:5.1f} s  卡死 {r['stalls']}  看了放弃 {r['look_aborts']}  挪开 {r['relocations']}")
    N = len(res)
    tot = lambda key: sum(r[key] for r in res)  # noqa: E731
    print(f"{planner}{' +看' if safe else ''}: {N} 盘, 送对的 {tot('correct')}/{N * n} ({tot('correct') / (N * n):.0%}), "
          f"倒掉 {tot('dumped')}, 意外错块 {tot('accidents')} (有意外错块的盘 {sum(r['accidents'] > 0 for r in res)}/{N}), "
          f"平均得分 {tot('score') / N:.1f}, 平均 {tot('t') / N:.1f} s, 卡死 {tot('stalls')}, 看了放弃 {tot('look_aborts')}, "
          f"挪开 {tot('relocations')}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--pile", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--index", type=int, default=0, help="摆得下的第几盘 (和 scoop.py random 同一串托盘)")
    ap.add_argument("--scenes", type=int, default=40)
    ap.add_argument("--out", default=None)
    ap.add_argument("--safe", action="store_true", help="上坡前停下看一眼, 勺里或前面有别的类就放弃这一趟")
    ap.add_argument("--entrance-w", dest="entrance_w", type=float, default=0.0,
                    help="坡顶口宽 (默认 0: 整条坡顶都是口; 88: 11-26 以前的老设计, 只有中间的口)")
    ap.add_argument("--uniform", type=float, default=0.0,
                    help="积木一样大: 轮廓都缩放到这个外接圆半径 (mm), 勺内半径 = 它 + 3 (一勺只装一块)")
    ap.add_argument("--r-in", dest="r_in", type=float, default=0.0, help="勺内半径 (默认 32, --uniform 时 R + 3)")
    ap.add_argument("--planner", choices=sorted(PLANNERS), default="relaxed",
                    help="relaxed: 只要能落勺, 挑预计错块最少的 (演示用); v1: 不带错块才做 (自带 --safe)")
    ap.add_argument("--servo", type=float, nargs=2, metavar=("LO", "HI"), default=None,
                    help="开口方向能转到的范围 (度, 0 = 朝洞口, 90 = +Y); 默认 -135 135")
    ap.add_argument("--travel", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), default=None,
                    help="勺心 (roll 轴) 能到的范围; 默认 0 0 138 145 (龙门行程)")
    ap.add_argument("--no-partial", action="store_true", help="不试半套 (够不着正套的贴墙推)")
    ap.add_argument("--no-dump", action="store_true", help="v2-v4 卡住时也不往废料格倒")
    ap.add_argument("--no-land", action="store_true", help="v4 挪开: 只看能干净收的多没多 (不往后两步)")
    ap.add_argument("--reloc-budget", type=int, default=60, help="v4 挪开: 每次最多试推几个")
    ap.add_argument("--trays", type=int, default=0, help="批量: 前这么多盘不出视频地跑, 统计成功率")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    global PARTIAL, NO_DUMP, V4_LAND, RELOC_BUDGET
    PARTIAL, NO_DUMP, V4_LAND, RELOC_BUDGET = not args.no_partial, args.no_dump, not args.no_land, args.reloc_budget
    lib = sc.library(sc.load_rounds(args.data))
    r_in = args.r_in or (args.uniform + 3 if args.uniform else 32.0)
    if args.uniform:
        lib = uniform_library(lib, args.uniform)
    d = sc.Design(entrance_w=args.entrance_w, r_in=r_in)
    if args.servo:
        d = replace(d, servo=tuple(args.servo))
    if args.travel:
        d = replace(d, travel=tuple(args.travel))
    safe = args.safe or args.planner in ("v1", "v2", "v3", "v4")
    rng = np.random.default_rng(args.seed)
    if args.trays:
        trays = []
        for _k in range(max(args.scenes, 6 * args.trays)):
            b = sc.random_scene(d, lib, args.n, 0, rng, args.pile)
            if b is not None:
                trays.append(b)
            if len(trays) == args.trays:
                break
        print(f"{args.n} 块 {'成堆' if args.pile else '摊开'}, 积木{'一样大 R ' + str(args.uniform) if args.uniform else '原大'}, "
              f"r_in {r_in:g}, 舵机 {d.servo[0]:g}~{d.servo[1]:g}, 勺心行程 {d.travel}, {len(trays)} 盘")
        batch(d, trays, safe, args.planner, args.workers)
        return
    found = -1
    blocks = None
    for k in range(args.scenes):
        b = sc.random_scene(d, lib, args.n, 0, rng, args.pile)
        if b is None:
            continue
        found += 1
        if found == args.index:
            blocks, kk = b, k
            break
    if blocks is None:
        sys.exit("摆不出这么多盘")
    tag = (("" if args.entrance_w <= 0 else f"_mouth{args.entrance_w:.0f}") + ("_safe" if args.safe else "")
           + (f"_u{args.uniform:g}" if args.uniform else "") + ("" if args.planner == "relaxed" else "_" + args.planner))
    out = Path(args.out or f"exp/scoop/sim_{'pile' if args.pile else 'spread'}_n{args.n}_{args.index}{tag}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    title = (f"兜勺 {args.n} 块 ({'成堆' if args.pile else '摊开'}, 第 {kk} 盘"
             f"{', 一样大一勺一块' if args.uniform else ''}{', 规划 ' + args.planner if args.planner != 'relaxed' else ''}"
             f"{', 上坡前看一眼' if safe else ''})")
    print(title)
    res = simulate(d, blocks, out, title, max_trips=40, safe=safe, planner=args.planner)
    print(res)
    print(out)


if __name__ == "__main__":
    main()
