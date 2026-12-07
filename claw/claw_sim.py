#!/usr/bin/env python3
"""兜夹 (现在的夹爪, 手指换成贴地的侧板 + 前端小唇边 + 两块侧板后端连一条软带): 2D 物理演示 / 批量统计。

俯视, 和 scoop_sim 同一个托盘、同一套积木和物理。工具 (工具坐标: +x = 开口朝的方向):
  两块侧板: 沿 x 长 L, 厚 T, 内侧面在 y = +-g/2 (g = 夹爪开口, 舵机限力合拢, 碰到积木就停); 前端外侧倒角 TIP (楔形尖)。
  唇边: 侧板前端往里 HOOK, 前面 45° 斜面导入、后面直的 (拉的时候钩住)。
  软带: TPU 带子, 两头接在两块侧板后端内角上, 往后鼓 (一串小段, 限力铰链 + 弯曲弹簧)。
  转轴 (龙门 XY + 舵机) 在兜中心后面 OFF (装在侧板后端): 兜往前伸, 够得着墙边; 舵机 45~315 (开口从来不朝洞口)。
一趟:
  收: 空中移过去 (开口朝积木, 背朝洞口), 开口只张到 积木宽 + 2 (唇边 + 余量), 在积木前面 (坡这边) 的空地落下,
      横着套进去 (邻块被楔形尖往外拨), 限力合拢, 看一眼 (兜里有没有别的类), 原路拉回去: 积木中心过坡顶就掉进去。
      套法 "钩" = 唇边伸过积木远端 (后面要有空); "夹" = 侧板尖只到积木远端, 只靠夹紧的摩擦。
  挪开: 收不了的 (贴墙、挤着), 夹住往离墙 / 往中间拖 20~40 mm 松开; 只在模型里挪完以后能收才做。
规划: 每个候选先在模型里试推 3 次 (照看到的 + 2 次再加识别误差); 3/3 的先做, 没有就做 2/3 的
  (失败是安全的: 卡死 / 看了放弃 / 落不下 都是抬起来换一块); 只要有一次带进别的类就不做。
识别误差 (--sense S): 规划看到的是积木位置加误差 (正态 S mm, 角度 1.5 S 度, 再推开穿插) 的一份; 在这份上试推,
  真的执行在没有误差的那份上。--compare 也用同样的误差跑兜勺 v4。

  PYTHONPATH=<pymunk> python3 tools/claw_sim.py exp/identity --uniform 21 --index 12 --sense 2              出视频
  PYTHONPATH=<pymunk> python3 tools/claw_sim.py exp/identity --uniform 21 --trays 20 --sense 0 2 3 --compare  批量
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
import scoop_sim as ss  # noqa: E402

DT = ss.DT
FPS = ss.FPS
CAT_BLOCK, CAT_TOOL = ss.CAT_BLOCK, ss.CAT_SCOOP

L = 50.0           # 侧板长
T = 3.0            # 侧板厚
HOOK = 3.0         # 钩 (侧板前端往里的小唇边)
G_OPEN = 58.0      # 最大张开: 两块侧板内侧面的距离; 每一趟只张到 积木宽 + 2 (HOOK + 余量)
TIP = 8.0          # 侧板前端外侧倒角长 (楔形尖: 碰到旁边的积木往外拨)
G_CMD_CLOSE = 4.0  # 合拢指令 (限力, 碰到积木就停)
F_FINGER = 6.0e6   # 合拢力上限 6 N (g mm / s^2)
F_TOOL = 2.0e7     # 整个工具推的力上限 20 N (和兜勺一样)
BAND_LEN = 66.0    # 软带长
BAND_N = 14
BAND_T = 1.2
BAND_K = 2.0e6     # 软带每节弯曲刚度 (TPU 1.2 x 20 mm 的量级, 节的质量放大了好算得稳)
T_CLOSE = 0.35     # 合拢用时 (舵机)
PHIS = (0.0, -15.0, 15.0, -30.0, 30.0, -45.0, 45.0)  # 拉回去的方向 (朝洞口, 斜着过坡顶也行)
MODES = ("钩", "夹")
RAMP = True        # 唇边前面做成斜面导入
K_SIGMA = 1.0      # 名义余量 = clear + K_SIGMA x 识别误差 (更大的误差靠斜面导入 + 试推兜底)
RELOC_PHIS = (0.0, -45.0, 45.0, -90.0, 90.0)  # 挪开: 夹住往哪拖 (离墙、往中间)
RELOC_D = (20.0, 40.0)                        # 拖多远
RELOC_BUDGET = 24                             # 一趟最多试推几个挪开
SERVO = (45.0, 315.0)  # 兜夹的舵机范围: 开口不用朝洞口 (朝 135~225 收, 90 / 270 从墙边拖开)
BAND = True        # 本地副本: False = 没有软带 (STEP 的爪子没有)
RELOC_MAX = 2                                 # 同一块最多挪几次
OFF = 25.0         # 转轴 (龙门 XY + 舵机) 在兜中心后面多远 (朝软带那头); 25 = 装在侧板后端, 兜往前伸出去


# ---------------------------------------------------------------- 几何 (工具坐标 -> 世界)

def axis_of(C, th):
    """兜中心在 C、朝 th 时转轴 (龙门要到的点) 在哪"""
    return np.asarray(C, float) - OFF * frame(th)[0]


def reach(d, C, th):
    return sc.in_travel(d, axis_of(C, th))


def frame(th):
    ex = sc.unit(th)
    return ex, np.array([-ex[1], ex[0]])


def band_arc(ch, length):
    """弦长 ch、弧长 length 的圆弧: 返回半角 x (rad) 和半径 R"""
    ch = min(ch, length * 0.999)
    lo, hi = 1e-4, math.pi - 1e-4
    target = ch / length
    for _ in range(60):
        mid = (lo + hi) / 2
        if math.sin(mid) / mid > target:
            lo = mid
        else:
            hi = mid
    x = (lo + hi) / 2
    return x, length / (2 * x)


def band_points(c, th, g, n=BAND_N):
    """软带名义形状 (往后鼓的圆弧) 上 n+1 个点, 从 A (+y) 的后内角到 B (-y)"""
    ex, ey = frame(th)
    A = c + (-L / 2) * ex + (g / 2) * ey
    B = c + (-L / 2) * ex - (g / 2) * ey
    x, R = band_arc(g, BAND_LEN)
    mid = (A + B) / 2
    O = mid + R * math.cos(x) * ex
    aA = math.atan2(*(A - O)[::-1])
    best = None
    for sgn in (1, -1):
        angs = aA + sgn * np.linspace(0, 2 * x, n + 1)
        pts = O + R * np.stack([np.cos(angs), np.sin(angs)], axis=1)
        back = (pts[n // 2] - c) @ ex
        if best is None or back < best[0]:
            best = (back, pts)
    return best[1]


def blade_outline(sgn, yi, yo):
    """侧板俯视轮廓 (工具坐标): 里面平, 前端外侧倒角成楔形尖"""
    return [(-L / 2, yi), (L / 2 + T / 2, yi), (L / 2 + T / 2 - TIP, yo), (-L / 2, yo)]


def lip_outline(sgn, yi):
    """唇边 (工具坐标, yi = 侧板里面, 往里 = -sgn): RAMP 时前面是 45° 斜面 (积木偏了顺着滑进来 / 把限力的侧板挤开),
    后面是直的 (拉的时候钩住)"""
    yh = yi - sgn * HOOK
    if RAMP:
        return [(L / 2 + T / 2, yi), (L / 2 - T / 2, yh), (L / 2 - T / 2, yi)]
    return [(L / 2 - T / 2, yi), (L / 2 + T / 2, yi), (L / 2 + T / 2, yh), (L / 2 - T / 2, yh)]


def tool_polys(c, th, g, band=True):
    """工具的俯视占地 (侧板、钩、软带), 世界坐标多边形"""
    ex, ey = frame(th)

    def rect(x0, x1, y0, y1):
        return np.array([c + x0 * ex + y0 * ey, c + x1 * ex + y0 * ey, c + x1 * ex + y1 * ey, c + x0 * ex + y1 * ey])

    out = []
    for sgn in (1, -1):
        yi, yo = sgn * g / 2, sgn * (g / 2 + T)
        out.append(np.array([c + x * ex + y * ey for x, y in blade_outline(sgn, yi, yo)]))
        if HOOK > 0:
            out.append(np.array([c + x * ex + y * ey for x, y in lip_outline(sgn, yi)]))
    if band and BAND:
        pts = band_points(c, th, g)
        for p, q in zip(pts[:-1], pts[1:]):
            d = q - p
            nrm = np.array([-d[1], d[0]]) / (np.hypot(*d) + 1e-9) * (BAND_T / 2)
            out.append(np.array([p + nrm, q + nrm, q - nrm, p - nrm]))
    return out


def band_sag(g):
    """软带在开口 g 时往后鼓多少"""
    if not BAND:
        return 0.0
    x, R = band_arc(g, BAND_LEN)
    return R * (1 - math.cos(x))


def interior(c, th, g):
    """兜里面 (两块侧板之间, 从后端到钩)"""
    ex, ey = frame(th)
    x0, x1, y = -L / 2, L / 2 - T / 2, g / 2
    return np.array([c + x0 * ex + y * ey, c + x1 * ex + y * ey, c + x1 * ex - y * ey, c + x0 * ex - y * ey])


# ---------------------------------------------------------------- 物理

class ClawWorld(ss.World):
    def _build_tool(self):
        sp = self.space
        self.control = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        sp.add(self.control)
        self.ftargets, self.blades, self.tool_shapes = [], [], []
        for sgn in (1, -1):
            ft = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
            b = pymunk.Body(300.0, pymunk.moment_for_box(300.0, (L, T + HOOK)))
            yi, yo = -sgn * T / 2, sgn * T / 2  # 侧板自己的坐标: 中线在 0, 里面朝工具中心
            shp = [pymunk.Poly(b, blade_outline(sgn, yi, yo))]
            if HOOK > 0:
                shp.append(pymunk.Poly(b, lip_outline(sgn, yi)))
            for s in shp:
                s.friction, s.elasticity = 0.4, 0.0
            groove = pymunk.GrooveJoint(self.control, b, (0, sgn * 1.0), (0, sgn * 80.0), (0, 0))
            groove.max_bias, groove.max_force = 400.0, F_TOOL
            gear = pymunk.GearJoint(self.control, b, 0.0, 1.0)
            gear.max_bias, gear.max_force = 10.0, 7.0e8
            drive = pymunk.PivotJoint(ft, b, (0, 0), (0, 0))
            drive.max_bias, drive.max_force = 300.0, F_FINGER
            sp.add(ft, b, *shp, groove, gear, drive)
            self.ftargets.append(ft)
            self.blades.append(b)
            self.tool_shapes += shp
        # 软带
        seg = BAND_LEN / BAND_N
        self.band = []
        for _ in range(BAND_N if BAND else 0):
            b = pymunk.Body(2.0, pymunk.moment_for_segment(2.0, (-seg / 2, 0), (seg / 2, 0), BAND_T / 2))
            s = pymunk.Segment(b, (-seg / 2, 0), (seg / 2, 0), BAND_T / 2)
            s.friction, s.elasticity = 0.6, 0.0
            sp.add(b, s)
            self.band.append(b)
            self.tool_shapes.append(s)
        self.band_joints = []
        joints = []
        if BAND:
            joints.append(pymunk.PivotJoint(self.blades[0], self.band[0], (-L / 2, -T / 2), (-seg / 2, 0)))
            joints.append(pymunk.PivotJoint(self.blades[1], self.band[-1], (-L / 2, T / 2), (seg / 2, 0)))
        for a, b in zip(self.band[:-1], self.band[1:]):
            joints.append(pymunk.PivotJoint(a, b, (seg / 2, 0), (-seg / 2, 0)))
        for j in joints:
            j.max_bias, j.max_force = 400.0, 5.0e6
        sp.add(*joints)
        self.springs = []
        for a, b in zip(self.band[:-1], self.band[1:]):
            spr = pymunk.DampedRotarySpring(a, b, 0.0, BAND_K, 2.0e3)
            sp.add(spr)
            self.springs.append(spr)
        self.g = G_OPEN
        self.set_down(False)
        d = self.d
        self.place_tool(np.array([d.travel[2], (d.travel[1] + d.travel[3]) / 2]), 180.0, G_OPEN)

    def set_down(self, down):
        self.down = down
        f = pymunk.ShapeFilter(categories=CAT_TOOL, mask=CAT_BLOCK if down else 0)
        for s in self.tool_shapes:
            s.filter = f

    def _ft_pose(self, c, th, g, k):
        ex, ey = frame(th)
        sgn = 1 if k == 0 else -1
        return c + sgn * (g / 2 + T / 2) * ey

    def place_tool(self, c, th, g):
        c = np.asarray(c, float)
        a = math.radians(th)
        self.g = g
        for body in [self.control]:
            body.position, body.angle, body.velocity, body.angular_velocity = tuple(c), a, (0, 0), 0
        for k, (ft, b) in enumerate(zip(self.ftargets, self.blades)):
            p = self._ft_pose(c, th, g, k)
            for body in (ft, b):
                body.position, body.angle, body.velocity, body.angular_velocity = tuple(p), a, (0, 0), 0
        if BAND:
            pts = band_points(c, th, g)
            x, _R = band_arc(g, BAND_LEN)
            turn = 2 * x / BAND_N
            for spr in self.springs:
                spr.rest_angle = turn
            angs = np.unwrap([math.atan2(q[1] - p[1], q[0] - p[0]) for p, q in zip(pts[:-1], pts[1:])])
        for k, b in enumerate(self.band):
            p, q = pts[k], pts[k + 1]
            b.position = tuple((p + q) / 2)
            b.angle = float(angs[k])
            b.velocity, b.angular_velocity = (0, 0), 0
        for b in self.blades + self.band:
            self.space.reindex_shapes_for_body(b)

    def tool_pose(self):
        return np.array(self.control.position), math.degrees(self.control.angle)

    def scoop_pose(self):  # 给 scoop_sim 里通用的代码用
        return self.tool_pose()

    def blade_gap(self):
        c, th = self.tool_pose()
        ex, ey = frame(th)
        ya = (np.array(self.blades[0].position) - c) @ ey - T / 2
        yb = (np.array(self.blades[1].position) - c) @ ey + T / 2
        return ya - yb

    def landing_clear(self):
        for s in self.tool_shapes:
            q = s.filter
            s.filter = pymunk.ShapeFilter(categories=CAT_TOOL, mask=CAT_BLOCK)
            hit = self.space.shape_query(s)
            s.filter = q
            if hit:
                return False
        return True

    def step_tool(self, c, th, g, vel, omega, gvel):
        self.tray_forces()
        self.g = g
        self.control.position, self.control.velocity = tuple(c), tuple(vel)
        self.control.angle, self.control.angular_velocity = math.radians(th), omega
        ex, ey = frame(th)
        for k, ft in enumerate(self.ftargets):
            sgn = 1 if k == 0 else -1
            p = self._ft_pose(c, th, g, k)
            r = p - np.asarray(c)
            v = np.asarray(vel) + omega * np.array([-r[1], r[0]]) + sgn * (gvel / 2) * ey
            ft.position, ft.velocity, ft.angle, ft.angular_velocity = tuple(p), tuple(v), math.radians(th), omega
        self.space.step(DT)

    def tool_error(self):
        """侧板沿工具 x (不该动的方向) 偏了多少 / 角度差 (卡死判断)"""
        c, th = self.tool_pose()
        ex, _ey = frame(th)
        dx = max(abs((np.array(b.position) - c) @ ex) for b in self.blades)
        da = max(abs(math.degrees(b.angle - self.control.angle)) for b in self.blades)
        return dx, da

    def look(self, name):
        """合拢以后看一眼: 兜里有没有别的类"""
        c, th = self.tool_pose()
        box = interior(c, th, max(self.blade_gap(), 1.0))
        return [self.blocks[k]["name"] for k, p in self.polys().items()
                if self.blocks[k]["name"] != name and ss._overlap(p, box)]

    def tool_draw_polys(self):
        """[(多边形顶点, None)] 侧板和钩 + [(a, b, 半径)] 软带的每一节"""
        out = []
        for b in self.blades:
            for s in b.shapes:
                out.append((np.array([b.local_to_world(v) for v in s.get_vertices()]), None, 0.0))
        for b in self.band:
            for s in b.shapes:
                out.append((np.array(b.local_to_world(s.a)), np.array(b.local_to_world(s.b)), s.radius))
        return out


sense_copy = ss.sense_copy


# ---------------------------------------------------------------- 动作

def claw_actions(d, cd, pos, th_now, g_now):
    """[(种类, 时长, f(tau) -> (c, th, g, (v, w, gv)))]"""
    acts = []

    def lin(a, b, th_a, th_b, g_a, g_b, T_, kind):
        a, b = np.asarray(a, float), np.asarray(b, float)
        v = (b - a) / T_ if T_ > 0 else np.zeros(2)
        w = math.radians(th_b - th_a) / T_ if T_ > 0 else 0.0
        gv = (g_b - g_a) / T_ if T_ > 0 else 0.0

        def f(tau):
            s = min(tau / T_, 1.0) if T_ > 0 else 1.0
            moving = tau < T_
            return (a + (b - a) * s, th_a + (th_b - th_a) * s, g_a + (g_b - g_a) * s,
                    (v, w, gv) if moving else (np.zeros(2), 0.0, 0.0))
        return (kind, T_, f)

    th = sc.servo_frame(d, cd["th"])
    g = cd["g"]
    T0 = max(sc.t_move(np.hypot(*(cd["C0"] - pos)), d.v_xy, d.a_xy), abs(th - th_now) / d.servo_deg_s)
    acts.append(lin(pos, cd["C0"], th_now, th, g_now, g, T0, "空中移过去"))
    acts.append(lin(cd["C0"], cd["C0"], th, th, g, g, sc.t_move(d.z_down, d.v_z, d.a_z), "落下"))
    acts.append(lin(cd["C0"], cd["C1"], th, th, g, g, np.hypot(*(cd["C1"] - cd["C0"])) / d.v_push, "套进去"))
    acts.append(lin(cd["C1"], cd["C1"], th, th, g, G_CMD_CLOSE, T_CLOSE, "合拢"))
    if not cd.get("reloc"):
        acts.append(lin(cd["C1"], cd["C1"], th, th, G_CMD_CLOSE, G_CMD_CLOSE, d.look_s, "看一眼"))
    acts.append(lin(cd["C1"], cd["E"], th, th, G_CMD_CLOSE, G_CMD_CLOSE, np.hypot(*(cd["E"] - cd["C1"])) / d.v_push, "拉回去"))
    acts.append(lin(cd["E"], cd["E"], th, th, G_CMD_CLOSE, g, sc.t_move(d.z_down, d.v_z, d.a_z), "松开抬起"))
    return acts


def run_claw(world, acts, slot, t, on_phase=None, on_step=None, on_fall=None, on_landed=None, look=True):
    out = {"fallen": [], "stall": False, "look": None, "landing_fail": False}
    stuck_since = None
    stop = False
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
            if on_landed:
                on_landed()
    world.set_down(False)
    if stop:
        c_t, th_t = world.tool_pose()
        world.place_tool(c_t, th_t, acts[0][2](1e9)[2])
    return t, out


# ---------------------------------------------------------------- 规划

def claw_candidates(scene, i, pos, sigma=0.0, reloc=False):
    """第 i 块: 每个拉回去的方向 phi, 开口朝 phi + 180, 在它前面 (坡这边) 落下, 套进去, 原路拉回。
    余量 M = clear + 2 sigma (手眼 + 识别误差): 侧板里面离积木两边各 HOOK + M, 钩的内边在积木远端后面 M。"""
    d = scene.d
    M = d.clear + K_SIGMA * sigma
    poly = scene.blocks[i]["poly"]
    c = poly.mean(axis=0)
    out = []
    for phi in (RELOC_PHIS if reloc else PHIS):
        th = phi + 180.0
        if sc.servo_frame(d, th) is None:
            continue
        u = sc.unit(phi)
        ex, ey = frame(th)
        a, b = poly @ ex, poly @ ey
        b_mid = (b.max() + b.min()) / 2
        half_w = (b.max() - b.min()) / 2
        g = 2.0 * (half_w + HOOK + M)
        if g > G_OPEN:
            continue  # 张不开这么大
        depth = a.max() - a.min()
        # 收: 拉到积木中心过坡顶; 挪开: 拖 RELOC_D, 积木还在平底上、拖到的地方是空的
        if reloc:
            ends = [D for D in RELOC_D if scene.inside([poly + D * u]) and (poly + D * u)[:, 0].max() < d.floor[2] - d.clear
                    and not (scene.hits([poly + f * D * u for f in (0.5, 1.0)]) - {i})]
            if not ends:
                continue
        else:
            if u[0] < 0.3:
                continue
            ends = [(d.crest + d.past_crest + 2.0 + 2.5 * sigma - c[0]) / u[0]]  # 积木可能比看到的靠后 2.5 sigma
        for mode, Lp in [(m, e) for m in MODES for e in ends]:
            # 钩: 钩的内边在积木远端后面 M (后面要有空); 夹: 侧板尖只到积木远端, 不伸过去, 只靠夹紧的摩擦
            tip = (L / 2 - T / 2 - M) if mode == "钩" else (L / 2 + T / 2)
            if depth > tip + L / 2 + band_sag(g) / 2:
                continue  # 兜不够深 (软带往后能让一点)
            C1 = (a.max() - tip) * ex + b_mid * ey
            if not reach(d, C1, th):
                continue
            E = C1 + max(Lp, 1.0) * u
            if not reach(d, E, th):
                continue
            # C0: 往洞口那边退 s, 积木整个在开口外面, 落下去的地方是空地
            s_min = (L / 2 + T / 2 + M) - (a.min() - C1 @ ex)
            C0 = None
            for s in np.arange(max(s_min, 0.0), max(s_min, 0.0) + 50.0, 2.0):
                P = C1 + s * u
                if not reach(d, P, th):
                    break
                fp = tool_polys(P, th, g)
                if scene.inside(fp) and not scene.occupied(fp):
                    C0 = P
                    break
            if C0 is None:
                continue
            L_in = np.hypot(*(C1 - C0))
            sweep = [tool_polys(C0 + f * (C1 - C0), th, g, band=False) for f in np.linspace(0, 1, max(2, int(L_in / 3) + 1))]
            sweep = [p for ps in sweep for p in ps]
            pull = [tool_polys(C1 + f * (E - C1), th, 2 * half_w, band=False)
                    for f in np.linspace(0, 1, max(2, int(np.hypot(*(E - C1)) / 3) + 1))]
            pull = [p for ps in pull for p in ps]
            if not scene.inside(sweep):
                continue
            pushed = scene.hits(sweep) - {i}
            lane = scene.hits(pull) - {i} - pushed
            t = (sc.t_move(np.hypot(*(C0 - pos)), d.v_xy, d.a_xy) + 2 * sc.t_move(d.z_down, d.v_z, d.a_z)
                 + L_in / d.v_push + T_CLOSE + d.look_s + np.hypot(*(E - C1)) / d.v_push)
            if reloc and lane:
                continue  # 拖的路上不能碰别的
            out.append({"i": i, "phi": phi, "th": th, "g": g, "C0": C0, "C1": C1, "E": E, "pushed": pushed, "lane": lane,
                        "time": t, "reloc": reloc,
                        "method": (f"挪开{mode} {phi:+.0f}° {Lp:.0f} mm" if reloc else f"前套{mode} {phi:+.0f}°")})
    return out


UNSAFE = {"带进别的类", "挪开时有积木掉进洞"}  # 真做了会丢分的; 别的失败 (卡死 / 看了放弃 / 落不下 / 没进洞) 抬起来换一块就行


def claw_rollout(pw, cd, k, slot, pos, th_now, g_now, rng, sigma, trials=3, why=None, keep=None, need_all=True):
    """在模型里试推: 第一次照看到的位置, 后面几次再加识别误差。返回成功几次;
    第一次就失败、或者出现会丢分的结果 (UNSAFE) 返回 -1; need_all 时一失败就返回 -1"""
    n = 0
    for trial in range(trials):
        w = copy.deepcopy(pw) if trial == 0 else sense_copy(pw, rng, max(sigma, 1.0))
        c_before = np.array(w.blocks[k]["body"].position)
        _t, out = run_claw(w, claw_actions(pw.d, cd, pos, th_now, g_now), slot, 0.0, look=not cd.get("reloc"))
        if cd.get("reloc"):
            moved = np.hypot(*(np.array(w.blocks[k]["body"].position) - c_before))
            r = ("挪开时有积木掉进洞" if out["fallen"] else "挪开卡死" if out["stall"] else
                 "挪开落下处被占" if out["landing_fail"] else
                 "没拖动" if moved < 0.5 * np.hypot(*(cd["E"] - cd["C1"])) else "")
        else:
            r = ("带进别的类" if any(w.blocks[j]["name"] != slot for j in out["fallen"]) else
                 "卡死" if out["stall"] else "落下处被占" if out["landing_fail"] else "兜里有别的类" if out["look"] else
                 "目标没进洞" if k not in out["fallen"] else "")
        if trial == 0 and keep is not None:
            keep.append(w)
        if r:
            if why is not None:
                why[r + ("" if trial == 0 else " (加误差)")] += 1
            if need_all or trial == 0 or r in UNSAFE:
                return -1
        else:
            n += 1
    return n


def claw_rollout_ok(pw, cd, k, slot, pos, th_now, g_now, rng, sigma, trials=3, why=None, keep=None):
    return claw_rollout(pw, cd, k, slot, pos, th_now, g_now, rng, sigma, trials, why, keep) == trials


VERIFY = True  # 调试: False = 不试推, 直接做排第一的


def can_take(w, k, pos, th_now, g_now, rng, sigma, budget=3):
    """模型里第 k 块现在能不能收 (挪开以后的第二步)"""
    scene, ids = w.scene()
    if k not in ids:
        return False
    si = ids.index(k)
    names = [b["name"] for b in scene.blocks]
    cands = sorted(claw_candidates(scene, si, pos, sigma),
                   key=lambda cd: (sum(names[j] != names[si] for j in cd["lane"]), len(cd["pushed"])))
    for cd in cands[:budget]:
        if claw_rollout_ok(w, cd, k, names[si], pos, th_now, g_now, rng, sigma, trials=1):
            return True
    return False


def choose_claw(pw, scene, ids, skip, pos, th_now, g_now, rng, sigma, budget=16, why=None, moved=None):
    names = [b["name"] for b in scene.blocks]
    cands = []
    for si, k in enumerate(ids):
        if k in skip:
            continue
        for cd in claw_candidates(scene, si, pos, sigma):
            nw = sum(names[j] != names[si] for j in cd["lane"])
            cands.append(((nw, len(cd["pushed"]), cd["time"]), id(cd), cd))
    cands.sort(key=lambda x: x[:2])
    fallback = None
    for _key, _id, cd in cands[:budget]:
        slot = names[cd["i"]]
        if not VERIFY:
            cd["slot"], cd["odds"] = slot, ""
            return cd
        n = claw_rollout(pw, cd, ids[cd["i"]], slot, pos, th_now, g_now, rng, sigma, why=why, need_all=False)
        cd["slot"], cd["odds"] = slot, f"{max(n, 0)}/3"
        if n == 3:
            return cd
        if n >= 2 and fallback is None:
            fallback = cd
    if fallback is not None:
        return fallback  # 没有 3/3 的: 2/3 也做 (失败是安全的, 抬起来换一块; 时间够)
    if not RELOC_BUDGET or not VERIFY:
        return None
    # 收不了: 夹住拖开一段 (离墙、离开挤着的地方), 要挪完以后在模型里能收才做
    moved = moved or {}
    rc = []
    for si, k in enumerate(ids):
        if k in skip or moved.get(k, 0) >= RELOC_MAX:
            continue
        for cd in claw_candidates(scene, si, pos, sigma, reloc=True):
            rc.append(((len(cd["pushed"]), cd["time"]), id(cd), cd))
    rc.sort(key=lambda x: x[:2])
    for _key, _id, cd in rc[:RELOC_BUDGET]:
        k = ids[cd["i"]]
        keep = []
        if not claw_rollout_ok(pw, cd, k, None, pos, th_now, g_now, rng, sigma, why=why, keep=keep):
            continue
        w = keep[0]
        pos2, th2 = w.tool_pose()
        if can_take(w, k, pos2, th2, w.g, rng, sigma):
            cd["slot"] = None
            return cd
        if why is not None:
            why["挪完还是收不了"] += 1
    return None


# ---------------------------------------------------------------- 画

class ClawPainter(ss.Painter):
    def draw_tool(self, img, world):
        col = (200, 95, 30) if world.down else (235, 190, 140)
        for a, b, r in world.tool_draw_polys():
            if b is None:
                cv2.fillPoly(img, [np.round(ss.to_px(a) * 4).astype(np.int32)], col, cv2.LINE_AA, 2)
                continue
            pa, pb = ss.to_px(a)[0], ss.to_px(b)[0]
            cv2.line(img, tuple(np.round(pa * 4).astype(int)), tuple(np.round(pb * 4).astype(int)), col,
                     max(1, int(round(2 * r * ss.S))), cv2.LINE_AA, 2)
        c, _th = world.tool_pose()
        cv2.circle(img, tuple(np.round(ss.to_px(c)[0]).astype(int)), 3, col, -1, cv2.LINE_AA)


# ---------------------------------------------------------------- 一整盘

def simulate_claw(d, blocks, out, title, budget=180.0, max_trips=40, sigma=0.0, quiet=False, seed=0):
    world = ClawWorld(d, blocks)
    ff = painter = None
    if out is not None:
        painter = ClawPainter(d)
        W, H = painter.W + ss.PANEL, painter.H
        ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                               "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
                               "-preset", "veryfast", str(out)], stdin=subprocess.PIPE)
    stats = {"stalls": 0, "look_aborts": 0, "landing_fail": 0, "relocations": 0, "dumped": 0, "accidents": 0}
    info = {"title": title, "t": 0.0, "slots": {}, "log": [], "predict": []}
    t = 0.0
    sub = round((1.0 / FPS) / DT)
    steps_done = 0
    rng = np.random.default_rng(seed)

    def emit(n=1):
        if ff is None:
            return
        for _ in range(n):
            ff.stdin.write(painter.frame(world, info).tobytes())

    def log(msg, col=(40, 40, 40)):
        info["log"].append((msg, col))
        if not quiet:
            print(f"  [{max(t, info['t']):5.1f}s] {msg}")

    emit(FPS)
    skip = set()
    moved = {}
    last_slot = None
    trips = 0
    while trips < max_trips and t < budget:
        pw = sense_copy(world, rng, sigma)
        scene, ids = pw.scene()
        pos, th_now = world.tool_pose()
        best = choose_claw(pw, scene, ids, skip, pos, th_now, world.g, rng, sigma, moved=moved)
        if best is None:
            log("没有能从前面套进去、试推又成功的了, 停", (200, 30, 30))
            break
        trips += 1
        k = ids[best["i"]]
        name = world.blocks[k]["name"]
        slot = best["slot"]
        reloc = best.get("reloc", False)
        if reloc:
            slot = last_slot or "倒掉"  # 挪开时漏斗还在上一格: 真掉进去别的类就是错块
            moved[k] = moved.get(k, 0) + 1
            stats["relocations"] += 1
        info["target"] = k
        info["trip"] = f"第 {trips} 趟: {name} ({best['method']})"
        info["predict"] = [f"套进去时挤开: {len(best['pushed'])} 块 (看到的位置有误差 {sigma:g} mm)",
                           f"试推成功 {best.get('odds', '')}"]
        info["plan_shell"] = None
        log(f"第 {trips} 趟 {name} {best['method']}")
        info["slots"].setdefault(slot, [])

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
            if slot == "倒掉":
                stats["accidents"] += 1
                log(f"{got} 挪开时掉进洞了", (200, 30, 30))
            elif got != slot:
                stats["accidents"] += 1
                log(f"错块: {got} 跟着进了 {slot} 那一格!", (200, 30, 30))
            else:
                log(f"{got} 进洞" + (" (目标)" if j == k else " (同类)"), (20, 130, 40))

        t, res = run_claw(world, claw_actions(d, best, pos, th_now, world.g), slot, t, on_phase, on_step, on_fall,
                          look=not reloc)
        if res["look"]:
            log(f"合拢后看一眼: 兜里有 {'、'.join(res['look'])}, 松开放弃", (200, 120, 0))
            stats["look_aborts"] += 1
        if res["stall"]:
            log("推不动: 卡死了, 放弃这一趟", (200, 30, 30))
            stats["stalls"] += 1
        if res["landing_fail"]:
            log("落下的地方被占了 (看到的位置有误差), 换一块", (200, 30, 30))
            stats["landing_fail"] += 1
        if reloc:
            pass
        else:
            last_slot = slot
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
    score = correct = wrong_blocks = 0
    for name, got in info["slots"].items():
        if name == "倒掉":
            wrong_blocks += len(got)
            continue
        bad = sum(g != name for g in got)
        wrong_blocks += bad
        if not bad:
            correct += len(got)
            score += 5 * len(got) if len(got) >= 2 else 2 * len(got)
    return {"trips": trips, "t": round(t, 1), "left": left, "score": score, "correct": correct,
            "wrong_blocks": wrong_blocks, "slots": info["slots"], **stats}


# ---------------------------------------------------------------- 批量 (兜夹 / 兜勺 v4, 同样的识别误差)

def _one(job):
    tool, d, blocks, sigma, seed, sw = job
    global OFF, HOOK, VERIFY, MODES, RELOC_BUDGET, RAMP, K_SIGMA
    OFF, HOOK, VERIFY, MODES, RELOC_BUDGET = sw["OFF"], sw["HOOK"], sw["VERIFY"], sw["MODES"], sw["RELOC_BUDGET"]
    RAMP, K_SIGMA = sw["RAMP"], sw["K_SIGMA"]  # forkserver: 子进程不继承改过的全局
    if tool == "claw":
        return simulate_claw(d, blocks, None, "", sigma=sigma, quiet=True, seed=seed)
    return ss.simulate(d, blocks, None, "", max_trips=40, safe=True, planner="v4", quiet=True, sense=sigma, seed=seed)


def batch(tool, d, trays, sigma, workers):
    from multiprocessing import Pool
    with Pool(workers) as pool:
        sw = {"OFF": OFF, "HOOK": HOOK, "VERIFY": VERIFY, "MODES": MODES, "RELOC_BUDGET": RELOC_BUDGET,
              "RAMP": RAMP, "K_SIGMA": K_SIGMA}
        res = pool.map(_one, [(tool, d, b, sigma, 1000 + k, sw) for k, b in enumerate(trays)], chunksize=1)
    n = len(trays[0])
    N = len(res)
    print("  每盘得分: " + " ".join(f"#{k}:{r['score']}" for k, r in enumerate(res)), flush=True)
    tot = lambda key: sum(r[key] for r in res)  # noqa: E731
    name = "兜夹" if tool == "claw" else "兜勺 v4"
    print(f"{name} 识别误差 {sigma:g} mm: {N} 盘, 送对的 {tot('correct')}/{N * n} ({tot('correct') / (N * n):.0%}), "
          f"倒掉 {tot('dumped')}, 意外错块 {tot('accidents')}, 平均得分 {tot('score') / N:.1f}, 平均 {tot('t') / N:.1f} s, "
          f"卡死 {tot('stalls')}, 看了放弃 {tot('look_aborts')}, 落下处被占 {tot('landing_fail')}", flush=True)
    return res


def main():
    global VERIFY, OFF, HOOK, MODES, RELOC_BUDGET, RAMP, K_SIGMA
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--uniform", type=float, default=21.0, help="积木一样大 (外接圆半径); 0 = 原大")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--scenes", type=int, default=120)
    ap.add_argument("--sense", type=float, nargs="+", default=[0.0], help="识别误差 (mm), 可以给几个")
    ap.add_argument("--trays", type=int, default=0)
    ap.add_argument("--compare", action="store_true", help="批量时也跑兜勺 v4 (同样的托盘、同样的误差)")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-verify", action="store_true", help="调试: 不试推, 直接做")
    ap.add_argument("--offset", type=float, default=OFF, help="转轴在兜中心后面多远 (mm)")
    ap.add_argument("--reloc-budget", type=int, default=RELOC_BUDGET, help="挪开: 一趟最多试推几个, 0 = 不挪")
    ap.add_argument("--servo", type=float, nargs=2, default=None, help="舵机范围 (度), 默认 45 315 (开口不用朝洞口)")
    ap.add_argument("--no-ramp", action="store_true", help="唇边不做斜面 (方的)")
    ap.add_argument("--k-sigma", type=float, default=K_SIGMA, help="名义余量里留几倍识别误差")
    ap.add_argument("--modes", nargs="+", default=list(MODES), help="套法: 钩 (尖伸过积木远端) / 夹 (尖到远端为止)")
    ap.add_argument("--hook", type=float, default=HOOK, help="钩 (唇边) 往里伸多少 (mm), 0 = 只靠夹紧的摩擦")
    args = ap.parse_args()
    VERIFY = not args.no_verify
    OFF, HOOK, MODES, RELOC_BUDGET = args.offset, args.hook, tuple(args.modes), args.reloc_budget
    RAMP, K_SIGMA = not args.no_ramp, args.k_sigma
    lib = sc.library(sc.load_rounds(args.data))
    if args.uniform:
        lib = ss.uniform_library(lib, args.uniform)
    d_scoop = replace(sc.Design(r_in=(args.uniform + 3) if args.uniform else 32.0), servo=(-45.0, 225.0))
    d = replace(d_scoop, servo=tuple(args.servo) if args.servo else SERVO)
    rng = np.random.default_rng(args.seed)
    trays = []
    for _k in range(args.scenes):
        b = sc.random_scene(d, lib, args.n, 0, rng, False)
        if b is not None:
            trays.append(b)
        if len(trays) >= max(args.trays, args.index + 1):
            break
    if args.trays:
        trays = trays[:args.trays]
        print(f"{args.n} 块 摊开, 积木{'一样大 R ' + str(args.uniform) if args.uniform else '原大'}, {len(trays)} 盘")
        for sigma in args.sense:
            batch("claw", d, trays, sigma, args.workers)
            if args.compare:
                batch("scoop", d_scoop, trays, sigma, args.workers)
        return
    blocks = trays[args.index]
    sigma = args.sense[0]
    out = Path(args.out or f"exp/scoop/claw_n{args.n}_{args.index}_s{sigma:g}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    title = f"兜夹 {args.n} 块 (第 {args.index} 盘, 识别误差 {sigma:g} mm)"
    print(title)
    res = simulate_claw(d, blocks, out, title, sigma=sigma, seed=1000 + args.index)  # 和批量里这一盘同一个种子
    print({k: v for k, v in res.items() if k != "slots"}, res["slots"])
    print(out)


if __name__ == "__main__":
    main()
