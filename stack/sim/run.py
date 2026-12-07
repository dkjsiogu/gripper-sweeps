"""叠放仿真: 随机叠放盘面 -> 新规划器 (stack/planner) 一步一步 -> 按真实位置独立复查每一步碰没碰。

  python3 run.py L54,L90 --scene s2 [--scenes 150] [--jobs 14] [--noise mid] [--record] [--out x.json]
在装了 OpenCV 的容器里跑: /gp = 新规划器的编译目录, /sim = 本目录。
"""
import argparse
import json
import math
import os
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import stacks
from common import (BODY, CLOSED, Checker, body_boxes, depth, jaw_of, parts, rect_uw, trapezoid)
from designs import G, cam_top, tray_b
from scene import keep_inside, push_out, visibility

HERE = Path(__file__).resolve().parent
GP = os.environ.get("GP", "/gp/apps/grasp_plan/grasp_plan")
# [跟法 2 (不跟 roll), x0, x1, y0, y1, z0, z1] 相对夹爪轴、指尖
Z_PARTS = [[2, 37, 49, 31.2, 40, 76, 180], [2, 34, 37, -20, 60, 120, 180], [2, 37, 45, 40, 60, 130, 170]]
VIS_MIN = 0.75
CHAMFER = 0.8
# 场景: (总块数, 第二层几块, 第三层几块, 扎堆)
SCENES = {
    "flat": (12, 0, 0, None),
    "s2": (12, 2, 0, None),
    "s4": (12, 4, 0, None),
    "s3": (12, 2, 1, None),
    "s3b": (12, 3, 2, None),
    "n14s2": (14, 2, 0, None),
    "n14s4": (14, 4, 0, None),
    "n14s3": (14, 3, 1, None),
}
NOISE = {"lo": (0.6, 0.6, 0.5), "mid": (0.9, 0.9, 0.8), "hi": (1.3, 1.3, 1.2)}
# 板对齐面夹、压紧力 <= 20 倍重力时夹得住的最小摩擦系数 (sim/grip_statics.py 算的)
POINTED_MU = {"cone": 0.56, "pyr": 0.56, "tet": 0.75}
BOXES = {"cube40", "cube30", "slab", "bar"}  # 侧面竖直的长方体类
UPRIGHT = {("cube40", ""), ("cube30", ""), ("slab", "flat"), ("slab", "edge"), ("bar", "a"), ("bar", "b"), ("bar", "c"),
           ("cyl30", "up"), ("cyl40", "up"), ("hex", "up"), ("tri", "up"), ("pent", "up"), ("tube", "")}


def design(L=54.0, finger=50.0, push=6, minz=150.0, side_cam=False, tip=9.0, shallow=14.0, clearance=1.5,
           open_margin=3.0, no_touch=1, reach=1, max_push=12, thick=2.5, open_=50, ext=0.0, dfov=False, cam_h=275.0,
           width=14, extn=0.0, place_err=0.0, claw_reach=0.0, **extra):
    grip = G(clearance=clearance, open_margin=open_margin, open_=open_, L=finger, t=thick, w=width)
    if place_err:
        grip["place_err"] = place_err
    if claw_reach:  # 钳形爪: 离指尖 14~45 往上, 爪臂的肘伸到离手指内面 claw_reach 处 (超出手指外面 = claw_reach - 厚), 宽同手指 (规划器按指座那类的盒子避让)
        body_extra = [1.0, thick, claw_reach, -width / 2, width / 2, 14.0, 45.0]
    else:
        body_extra = None
    grip.update(closed=CLOSED, max_push=max_push, reach=reach, no_touch=no_touch,
                body_boxes=[v for r in body_boxes(finger) for v in r], finger_mount=12, body_side=2, over_tip=1,
                over_body=2, carry_side=3, carry_over=2)
    if body_extra:
        grip["body_boxes"] += body_extra
    if L > 54:  # 新 Z 轴: 跟着 Z 走、不跟 roll 转的滑板、齿条、滑块也要避让 (尺寸见 gen/machine.py)
        grip["body_boxes"] += [v for r in Z_PARTS for v in r]
    d = tray_b(c=236, grip=grip, cam=cam_top(x=70.0, y=72.5, h=cam_h))
    d.update(travel=[138, 145, L - 2], z_floor=float(L), table_z=float(L - 1), park=[138, 145, 0], L=float(L),
             push_moves=push, minz=minz, side_cam=side_cam, tip=tip, shallow=shallow, ext=float(ext or extn), dfov=dfov,
             **extra)
    if ext or extn:  # XY 行程两头各加 ext (extn: 只加 -X、-Y 两头): 龙门零点往外挪, 盘、投放口、相机的坐标都跟着加
        e = float(ext or extn)
        more = float(ext)  # +X、+Y 那头加多少
        f = d["floor"]
        x0, y0, x1, y1 = f["rect"]
        d["floor"] = {"rect": [x0 + e, y0 + e, x1 + e, y1 + e], "cut": (1, 1, f["cut"][2] + 2 * e)}
        for k in ("tray", "work_area"):
            d[k] = [v + e for v in d[k]]
        d["drop"] = [d["drop"][0] + e, d["drop"][1] + e, d["drop"][2]]
        d["park"] = [d["park"][0] + e, d["park"][1] + e, 0]
        d["travel"] = [138 + e + more, 145 + e + more, L - 2]
        d["camera"] = cam_top(x=70.0 + e, y=72.5 + e, h=cam_h)
    if extra.get("step_tray"):
        st = extra["step_tray"]
        # 精确映射 分拣小车.STEP 实车坐标: gx = Z_sw + 61 (0..135), gy = X_sw + 74 (0..168)
        # 实车 D435i 相机默认: (-16.3, 296.6, 129.1) 俯角 50° -> (gx=190.1, gy=57.7, h=156.1)
        cam_mode = extra.get("step_cam", "orig")
        if cam_mode == "hi192":
            # 挂在 #134 涨紧轮正下方: X=-10, Y=332, Z=138 (抬高+35.4mm, 俯角56°), 注视 (-10, 140.5, +8)
            cam_step = {"pos": (199.0, 64.0, 191.5), "look": (69.0, 64.0, 0.0)}
        elif cam_mode == "hi234":
            # 挂在 #114 顶框底面 (#132后、#92前、#148上纯净空腔): X=-10, Y=374, Z=118 (抬高+77.4mm, 俯角65°), 注视 (-10, 140.5, +8)
            cam_step = {"pos": (179.0, 64.0, 233.5), "look": (69.0, 64.0, 0.0)}
        else:
            cam_step = {"pos": (190.1, 57.7, 156.1), "look": (59.1, 57.7, 0.0)}
        e_allow = max(1.0, tip - 1.0)
        if st == "steporig":
            x0, x1, y0, y1 = -7.0, 96.0, -29.0, 177.0
            d["floor"] = {"rect": [x0, y0, x1, y1], "cut": (1.0, 1.0, 9999.0)}
            d["drop"] = [135.0, 74.0, 0.0]
            d["park"] = [135.0, 74.0, 0.0]
            d["travel"] = [135.0, 146.0, L - 2]
            d["tray"] = [x0 - 2.0, y0 - e_allow, x1 + e_allow, y1 + e_allow]  # -Z 竖墙, ±X 45°斜墙
        elif st == "stepside160":
            x0, x1, y0, y1 = -15.0, 145.0, -16.0, 144.0
            d["floor"] = {"rect": [x0, y0, x1, y1], "cut": (1.0, 1.0, 9999.0)}
            d["drop"] = [71.0, 168.0, 0.0]
            d["park"] = [71.0, 168.0, 0.0]
            d["travel"] = [135.0, 168.0, L - 2]
            d["tray"] = [x0 - e_allow, y0 - e_allow, x1 + e_allow, y1 + e_allow]
        elif st == "stepc45":
            x0, x1, y0, y1 = -15.0, 143.0, -16.0, 168.0
            d["floor"] = {"rect": [x0, y0, x1, y1], "cut": (1.0, 1.0, 223.0)}
            d["drop"] = [133.0, 152.0, 0.0]
            d["park"] = [133.0, 152.0, 0.0]
            d["travel"] = [135.0, 168.0, L - 2]
            d["tray"] = [x0 - e_allow, y0 - e_allow, x1 + e_allow, y1 + e_allow]
        d["work_area"] = [d["tray"][0] - 4.0, d["tray"][1] - 4.0, d["tray"][2] + 4.0, d["tray"][3] + 4.0]
        d["camera"] = cam_step
    return d


def parse_design(name):
    """L54 / L90 / L90f60 / L54nopush / L54old (原规划器逻辑, 不避让) ..."""
    m = re.match(r"L(\d+)(?:f(\d+))?(.*)$", name)
    L, finger, tail = float(m.group(1)), float(m.group(2) or 50), m.group(3)
    kw = {}
    for flag in filter(None, tail.split("_")):
        if flag == "nopush":
            kw["push"] = 0
        elif flag == "noreach":  # 对照: 不开三维避让 (规划器还是原来的行为)
            kw.update(reach=0, no_touch=0, push=0)
        elif re.fullmatch(r"claw\d+", flag):  # 钳形爪的肘往外伸多少 (mm), 先于 cl (clearance) 判
            kw["claw_reach"] = float(flag[4:])
        elif flag == "side":
            kw["side_cam"] = True
        elif flag == "nomin":
            kw["minz"] = 0.0
        elif flag == "z195":
            kw["minz"] = 195.0
        elif flag == "deep":  # 只用平常那么深, 不夹高处
            kw["shallow"] = 0.0
        elif flag == "wide":
            kw.update(clearance=2.5, open_margin=4.0)
        elif flag.startswith("push"):
            kw["push"] = int(flag[4:])
        elif flag.startswith("open"):
            kw["open_"] = int(flag[4:])
        elif flag.startswith("extn"):  # 只往 -X、-Y 两头加
            kw["extn"] = float(flag[4:])
        elif flag.startswith("ext"):
            kw["ext"] = float(flag[3:])
        elif flag.startswith("t"):
            kw["thick"] = int(flag[1:]) / 10
        elif flag.startswith("cl"):
            kw["clearance"] = int(flag[2:]) / 10
        elif flag.startswith("om"):
            kw["open_margin"] = int(flag[2:]) / 10
        elif flag.startswith("sh"):
            kw["shallow"] = float(flag[2:])
        elif flag.startswith("pe"):  # 试过、没放进方案: 按识别误差留余量。规划器要先打 sim/place_err_试验.diff, 否则只是手指间隙变大
            e = int(flag[2:]) / 10
            kw.update(place_err=e, clearance=max(1.5, e), open_margin=max(3.0, e + 1.5))
        elif flag.startswith("w"):
            kw["width"] = int(flag[1:])
        elif flag in ("steporig", "stepside160", "stepc45"):
            kw["step_tray"] = flag
        elif flag in ("cam192", "cam234"):
            kw["step_cam"] = "hi" + flag[3:]
        elif flag.startswith("st"):  # 叠着的块: 指尖离它底面多高
            kw["stack_tip"] = float(flag[2:])
        elif flag == "pt":  # 场景里多放尖顶货物 (四棱锥、圆锥、三棱锥), 照尖顶的夹法下爪
            kw["pointed"] = True
        elif re.fullmatch(r"mu\d+", flag):  # 垫和积木的摩擦系数 /100 (mu40 = 0.4); 不写 = 随便什么锥都夹得住
            kw["mu"] = int(flag[2:]) / 100
        elif flag == "oldbox":  # 对照: 长方体照旧按躺着的加宽
            kw["oldbox"] = True
        elif re.fullmatch(r"z\d+", flag):  # 深度最近测距
            kw["minz"] = float(flag[1:])
        elif flag == "dfov":
            kw["dfov"] = True
        elif flag.startswith("cam"):
            kw["cam_h"] = float(flag[3:])
        else:
            raise SystemExit(f"不认识的方案后缀 {flag}")
    return design(L=L, finger=finger, **kw)


def write_config(name, d, root):
    base = (HERE / "cfg_now" / "picker.yaml").read_text()
    gantry = (HERE / "cfg_now" / "gantry.yaml").read_text()

    def fmt(v):
        if isinstance(v, str):
            return f'"{v}"'
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(f"{x:g}" for x in v) + "]"
        return f"{v:g}"

    grip = "  gripper: { " + ", ".join(f"{k}: {fmt(v)}" for k, v in d["gripper"].items()) + " }\n"
    text, n = re.subn(r"  gripper: \{.*?\] \}\n", lambda _: grip, base, flags=re.S)
    assert n == 1
    repl = {"work_area": d["work_area"], "tray": d["tray"], "wall_height": d["wall_height"], "drop": d["drop"],
            "table_z": d["table_z"], "grip_depth": d["grip_depth"], "park": d["park"], "look": [d["park"]]}
    for k, v in repl.items():
        s = json.dumps(v)
        text, n = re.subn(rf"^  {k}: .*$", f"  {k}: {s}", text, count=1, flags=re.M)
        assert n == 1, k
    extra = (f"  floor: {json.dumps(d['floor']['rect'])}\n  floor_cut: {d['floor']['cut'][2]}\n"
             f"  push_moves: {d['push_moves']}\n")
    text, n = re.subn(r"^  table_z: .*\n", lambda m: m.group(0) + extra, text, count=1, flags=re.M)
    assert n == 1
    t = d["travel"]
    gantry, n = re.subn(r"^  travel: .*$", f"  travel: [{t[0]}, {t[1]}, {t[2]}]", gantry, count=1, flags=re.M)
    assert n == 1
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "picker.yaml").write_text(text)
    (out / "gantry.yaml").write_text(gantry)
    return out


class Cam:
    pass


COLOR_MIN = 0.3  # dfov: 形状用深度画面, 彩色只要看得见这么多就够认颜色


def camera_list(d):
    from scene import Camera
    c = d["camera"]
    e = d["ext"]
    color = Camera(c["pos"], c["look"])
    colors = [color]
    if d["side_cam"]:  # 现在车上就有的侧面广角相机 (彩色)
        if d.get("step_tray"):
            # 分拣小车.STEP 实测 #119 60无畸变相机: X=-131.8, Y=285.0, Z=+9.4 -> (gx=70.4, gy=-57.8, h=144.5)
            colors.append(Camera((70.4, -57.8, 144.5), (65.0, 64.0, 20.0), fx=620.0, fy=620.0, w=1920, h=1080,
                                 cx=960, cy=540))
        else:
            colors.append(Camera((64.0 + e, -78.0 + e, 190.0), (64.0 + e, 72.0 + e, 20.0), fx=620.0, fy=620.0, w=1920, h=1080,
                                 cx=960, cy=540))
    # D435i 深度 848x480: 视场 87 x 58 度 (比彩色宽)
    deep = Camera(c["pos"], c["look"], fx=446.8, fy=433.0, w=848, h=480, cx=424, cy=240)
    return color, colors, deep


def see(cams, blocks, d):
    """能不能认: 返回每块顶面看得见的比例 (>= VIS_MIN 算看全)。
    默认: 只用顶上彩色画面 (现在的做法, 深度对齐到彩色); dfov: 形状按深度画面看, 彩色看到一部分就行"""
    color, colors, deep = cams
    geo = np.asarray(visibility(deep if d["dfov"] else color, blocks))
    if d["dfov"] or d["side_cam"]:
        col = np.max([np.asarray(visibility(c, blocks)) for c in colors], axis=0)
        geo = np.where(col >= COLOR_MIN, geo if d["dfov"] else np.maximum(geo, col), 0.0 if d["dfov"] else geo)
    if d["minz"]:
        for i, b in enumerate(blocks):
            c = np.asarray(b["footprint"]).mean(0)
            if np.linalg.norm(color.c - np.array([c[0], c[1], b["h"]])) < d["minz"]:
                geo[i] = 0
    return geo


def perturb(rng, d, blocks, bias):
    if not d.get("noise"):
        return blocks
    sig, _, hz = d["noise"]
    out = []
    for b in blocks:
        ex, ey = bias + rng.normal(0, sig, 2)
        th = rng.normal(0, math.radians(1.5))
        c_, s_ = math.cos(th), math.sin(th)

        def tr(p, b=b, ex=ex, ey=ey, c_=c_, s_=s_):
            u, v = p[0] - b["x"], p[1] - b["y"]
            return (b["x"] + c_ * u - s_ * v + ex, b["y"] + s_ * u + c_ * v + ey)

        eh = float(rng.normal(0, hz))
        out.append(dict(b, x=b["x"] + ex, y=b["y"] + ey, footprint=[tr(p) for p in b["footprint"]],
                        ridge_w=[tr(p) for p in b["ridge_w"]], z0=max(0.0, b["z0"] + eh), h=b["h"] + eh,
                        own=b["own"]))
    return out


def plan_once(cfgdir, d, seen, vis, tmp):
    out = []
    for i, b in enumerate(seen):
        own = b["own"]
        z0 = b["h"] - own
        # 叠在别的块上的: 指尖下面是下面那块的顶 (不是盘底), 可以单独给指尖离自己底面多高 (stack_tip)
        deep = max(own - (d.get("stack_tip") or d["tip"] if b["z0"] > 3 else d["tip"]), 8.0)
        if b["type"] in POINTED_MU:  # 尖顶最宽在底面: 夹到贴近底面 (车上 identity_plan.grip_depth 就是这样: 指尖离底 2)
            deep = max(own - 2.0, 8.0)
        item = {"x": b["x"], "y": b["y"], "height": own, "z_floor": d["z_floor"] - z0, "label": f"k{b['key']}",
                "why": "不放" if b.get("skip") else "", "slot": b["key"] % 6 + 1,
                "footprint": [[float(a), float(c)] for a, c in b["footprint"]],
                "ridge": [[float(a), float(c)] for a, c in b["ridge_w"]],
                "visible": int(vis[i] >= VIS_MIN), "grip_depth": deep,
                # 车上认积木给的是立体种类, 长方体类和它一个叫法 (规划器: 长方体侧面竖直, 轮廓不加宽)
                "kind": "长方体" if b["type"] in BOXES and not d.get("oldbox") else b["type"]}
        if d["shallow"] and (b["type"], b["pose"]) in UPRIGHT and deep > d["shallow"]:
            item["grip_depth_min"] = d["shallow"]
        out.append(item)
    groups = [{"label": f"k{b['key']}", "slot": b["key"] % 6 + 1} for b in seen]
    p = tmp / "plan.json"
    p.write_text(json.dumps({"blocks": out, "groups": groups}, ensure_ascii=False))
    r = subprocess.run([GP, "-C", str(cfgdir), str(p)], capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return json.loads(r.stdout)


REASONS = [("比张开的指尖还高", "旁边高块挡手指"), ("上面叠着", "被压着 (上面的先拿)"), ("超出 Z 行程", "超出 Z 行程"), ("超出龙门行程", "超出 XY 行程"),
           ("看不全", "看不全"), ("本体会压到它自己", "夹太深本体压自己"), ("本体或手指会压到", "本体/手指会压邻块"),
           ("套不进去", "张开套不进去"), ("搬不出去", "夹起来搬不出去"), ("合拢时手指会碰到", "合拢会碰邻块"),
           ("合拢时本体", "合拢会碰邻块"), ("挤到", "合拢会推邻块"), ("推到", "合拢会推邻块"), ("拖", "拖不了"),
           ("墙", "手指碰墙"), ("太宽", "太宽"), ("棱", "斜放/棱"), ("斜", "斜放/棱"), ("行程", "超出 XY 行程"),
           ("work_area", "范围外")]


def reason_key(r):
    for k, v in REASONS:
        if k in r:
            return v
    return r[:12]


def route_time(pts):
    return sum(trapezoid(np.linalg.norm(np.subtract(b, a)), 150, 800) for a, b in zip(pts, pts[1:]))


def extent(fp, jaw, u):
    s = (np.asarray(fp) - jaw) @ u
    return float(s.min()), float(s.max())


def shift_block(b, v):
    b["footprint"] = [(a + v[0], c + v[1]) for a, c in b["footprint"]]
    b["ridge_w"] = [(a + v[0], c + v[1]) for a, c in b["ridge_w"]]
    b["x"] += v[0]
    b["y"] += v[1]


def turn_block(b, th):
    c = np.asarray(b["footprint"]).mean(0)
    co, si = math.cos(th), math.sin(th)

    def tr(p):
        u, v = p[0] - c[0], p[1] - c[1]
        return (c[0] + co * u - si * v, c[1] + si * u + co * v)

    b["footprint"] = [tr(p) for p in b["footprint"]]
    b["ridge_w"] = [tr(p) for p in b["ridge_w"]]


def bumps(b, others):
    """b 现在和别的块在空间上重叠最深多少"""
    worst, who = 0.0, None
    for o in others:
        if o is b or min(b["h"], o["h"]) - max(b["z0"], o["z0"]) <= 0.3:
            continue
        d = depth(b["footprint"], o["footprint"])
        if d > worst:
            worst, who = d, o["key"]
    return worst, who


def execute(d, blocks, step, state, rng, record):
    """按真实位置做一步, 返回 {kind, hits: [(阶段, 块, 深度, 部位)], time, removed, miss}"""
    g = d["gripper"]
    L = d["L"]
    b = blocks[step["block"]]
    roll = step["roll"]
    gap = step["open_gap"] or g["open"]
    push = step.get("push", [0, 0])
    is_push = bool(push[0] or push[1])
    is_drag = bool(step["drag"][0] or step["drag"][1])
    if is_push:
        gap = step["open_gap"] or g["closed"]
    chk = Checker([dict(id=o["key"], footprint=o["footprint"], z0=o["z0"], h=o["h"]) for o in blocks])
    drop = jaw_of(g, d["drop"], roll)
    info = {"kind": "push" if is_push else "drag" if is_drag else "pick", "id": b["key"], "roll": roll, "gap": gap,
            "layer": b["layer"], "type": b["type"], "pose": b["pose"]}
    t = 0.0
    # 投放点上 (平移高度): 先合拢 (占地最小) 转 roll, 再张开到这一步要的宽度
    r0 = state["roll"]
    turns = max(1, int(math.ceil(abs(roll - r0) / 4)))
    for k in range(turns + 1):
        r = r0 + (roll - r0) * k / turns
        chk.at("投放点转 roll", parts(g, g["closed"], r), jaw_of(g, d["drop"], r), L)
    for k in range(1, 7):
        chk.at("投放点张开", parts(g, g["closed"] + (gap - g["closed"]) * k / 6, roll), jaw_of(g, d["drop"], roll), L)
    t += trapezoid(roll - r0, 180, 1500) + 0.2
    opened = parts(g, gap, roll)
    cmds = [d["drop"][:2]] + step["approach"]
    jaws = [jaw_of(g, c, roll) for c in cmds]
    for a, c in zip(jaws, jaws[1:]):
        chk.move("走过去", opened, a, c, L)
    t += route_time(cmds)
    goal = jaw_of(g, (step["cmd_x"], step["cmd_y"]), roll)
    if np.linalg.norm(jaws[-1] - goal) > 0.05:  # 没给路点 (现在的程序): 直线走过去
        chk.move("走过去", opened, jaws[-1], goal, L)
        t += route_time([jaws[-1], goal])
    # 回投放点: 没给路点就是直线回去, 一样要复查、要计时
    way_back = step["route"] or [d["drop"][:2]]
    tip = L - step["grip_z"]
    chk.lift("下降", opened, goal, L, tip)
    t += trapezoid(L - tip, 130, 750)
    info.update(tip=tip, jaw=goal.tolist(), approach=[j.tolist() for j in jaws])
    phi = math.radians(roll - g["roll_offset"])
    u = np.array([math.cos(phi), math.sin(phi)])
    w = np.array([-math.sin(phi), math.cos(phi)])
    resting = [o["key"] for o in blocks if o.get("on") == b["key"]]
    if resting:
        chk.hits[("下面那块被动了", resting[0])] = (99.0, "支撑")
    removed, miss = False, False
    if is_push:
        vec = np.asarray(push, float)
        length = float(np.linalg.norm(vec))
        d_ = vec / length
        n = max(1, int(math.ceil(length / 0.5)))
        others = [o for o in blocks if o is not b]
        start = list(b["footprint"])

        def clear_rod(jaw):
            # 推杆是平面贴着积木的平面: 积木只沿推的方向让开
            for _ in range(200):
                if not any(min(tip + z1, b["h"]) - max(tip + z0, b["z0"]) > 0.3 and depth(poly + jaw, b["footprint"]) > 0.05
                           for poly, z0, z1, _n in opened):
                    return
                shift_block(b, d_ * 0.2)

        def note(stage):
            deep, who = bumps(b, others)
            if deep > 0.3 and deep > chk.hits.get((stage, who), (0, ""))[0]:
                chk.hits[(stage, who)] = (deep, "被推的块")

        for k in range(1, n + 1):
            jaw = goal + vec * k / n
            clear_rod(jaw)
            chk.at("推", opened, jaw, tip, skip={b["key"]})
            note("推的时候撞到")
        # 推完的落点有偏差: 转一点、横着偏一点 (顶到别的块就停在原处)
        before = (list(b["footprint"]), list(b["ridge_w"]), b["x"], b["y"])
        turn_block(b, rng.normal(0, math.radians(3)))
        shift_block(b, np.array([-d_[1], d_[0]]) * rng.normal(0, 0.7))
        note("推完偏了碰到")
        if bumps(b, others)[0] > 0.3:
            b["footprint"], b["ridge_w"], b["x"], b["y"] = before
        end = goal + vec
        clear_rod(end)
        shift_block(b, keep_inside(b["footprint"], d["floor"]))
        retract = end - d_ * 2.0
        now = Checker([dict(id=o["key"], footprint=o["footprint"], z0=o["z0"], h=o["h"]) for o in blocks])
        now.move("退一点", opened, end - d_ * 0.1, retract, tip, step=0.5)
        now.lift("抬起", opened, retract, tip, L)
        back = [retract] + [jaw_of(g, c, roll) for c in way_back]
        for a, c in zip(back, back[1:]):
            now.move("退回去", opened, a, c, L)
        for k_, v_ in now.hits.items():
            if k_[1] == b["key"] and k_[0] == "退一点" and v_[0] < 0.5:
                continue
            chk.hits[k_] = v_
        t += trapezoid(length + 2, 60, 400) + trapezoid(L - tip, 130, 750) + route_time([end.tolist()] + way_back)
        moved_by = float(np.linalg.norm(np.mean(b["footprint"], 0) - np.mean(start, 0)))
        info.update(push=vec.tolist(), route=[j.tolist() for j in back], moved=moved_by)
        b.pop("skip", None)
    else:
        lo, hi = extent(b["footprint"], goal, u)
        wlo, whi = extent(b["footprint"], goal, w)
        ext = hi - lo
        hw = g["finger_width"] / 2
        if min(whi, hw) - max(wlo, -hw) < 2 or ext > gap + 0.5:
            miss = True
        if d.get("mu") is not None and POINTED_MU.get(b["type"], 0.0) > d["mu"]:
            miss = True  # 垫的摩擦不够: 压得住但抬不起来
        slide = -(hi + lo) / 2 if ext <= gap + 0.5 else 0.0
        final = max(g["closed"], min(ext, gap))
        others = [o for o in blocks if o is not b]
        original = (list(b["footprint"]), list(b["ridge_w"]), b["x"], b["y"])
        steps_ = max(1, int(math.ceil((gap - final) / 1.0)))
        done = 0.0
        for k in range(1, steps_ + 1):
            gf = gap - (gap - final) * k / steps_
            want = 0.0
            if hi > gf / 2:
                want = gf / 2 - hi
            if -lo > gf / 2:
                want = -gf / 2 - lo
            if slide and abs(want) > abs(slide):
                want = slide
            if abs(want - done) > 1e-9:
                shift_block(b, u * (want - done))
                done = want
                deep, who = bumps(b, others)
                if deep > 0.3 and deep > chk.hits.get(("合拢时推到", who), (0, ""))[0]:
                    chk.hits[("合拢时推到", who)] = (deep, "被夹的块")
            chk.at("合拢", parts(g, gf, roll), goal, tip, skip={b["key"]})
        if abs(slide - done) > 1e-9:
            shift_block(b, u * (slide - done))
        t += 0.45
        closed = parts(g, final, roll)
        rel = np.asarray(b["footprint"]) - goal
        held = closed + [(rel, b["z0"] - tip, b["h"] - tip, "手里的块")]
        skip = {b["key"]}
        info.update(slide=(u * slide).tolist(), closed=final)
        if is_drag:
            vec = np.asarray(step["drag"], float)
            chk.move("拖", held, goal, goal + vec, tip, skip=skip)
            shift_block(b, vec)
            end = goal + vec
            chk.at("松开", opened, end, tip, skip=skip)
            chk.lift("抬起", opened, end, tip, L)
            back = [end] + [jaw_of(g, c, roll) for c in way_back]
            for a, c in zip(back, back[1:]):
                chk.move("退回去", opened, a, c, L, skip=skip)
            t += trapezoid(np.linalg.norm(vec), 60, 400) + 0.3 + trapezoid(L - tip, 130, 750) + route_time([end.tolist()] + way_back)
            info.update(drag=vec.tolist(), route=[j.tolist() for j in back])
            b["drags"] = b.get("drags", 0) + 1
            if b["drags"] >= 2:
                b["skip"] = True
        else:
            if miss:
                b["footprint"], b["ridge_w"], b["x"], b["y"] = original
                b["skip"] = True
            else:
                chk.lift("抬起", held, goal, tip, L, skip=skip)
                back = [goal] + [jaw_of(g, c, roll) for c in way_back]
                for a, c in zip(back, back[1:]):
                    chk.move("搬走", held, a, c, L, skip=skip)
                t += trapezoid(L - tip, 130, 750) + route_time([(step["cmd_x"], step["cmd_y"])] + way_back) + 0.35
                info.update(route=[j.tolist() for j in back])
                removed = True
    state["roll"], state["gap"] = roll, g["open"]
    info["hits"] = [[k[0], int(k[1]), round(v[0], 2), v[1]] for k, v in chk.hits.items()]
    info["time"] = t
    info["removed"] = removed
    info["miss"] = miss
    return info


def run_scene(args):
    name, d, scene_name, seed, cfgdir, workdir, record = args
    import scene as scene_mod
    scene_mod.POINTED = bool(d.get("pointed"))
    n, l2, l3, clump = SCENES[scene_name]
    blocks = stacks.make(seed, n, d["floor"], l2, l3, clump)
    if blocks is None:
        return None
    tmp = Path(workdir) / f"{name}-{scene_name}-{seed}"
    tmp.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 7)
    bias = rng.normal(0, d["noise"][1], 2) if d.get("noise") else np.zeros(2)
    cams = camera_list(d)
    state = {"roll": d["gripper"]["default_roll"], "gap": d["gripper"]["open"]}
    steps, left = [], []
    initial = [dict(key=b["key"], type=b["type"], pose=b["pose"], footprint=b["footprint"], z0=b["z0"], h=b["h"],
                    layer=b["layer"]) for b in blocks] if record else None
    pushes = 0
    first = None
    for _ in range(4 * n + 12):
        if not blocks:
            break
        vis = see(cams, blocks, d)
        seen = perturb(rng, d, blocks, bias)
        if pushes >= d["push_moves"] or len(steps) >= 4 * n:
            cfg = cfgdir[1]
        else:
            cfg = cfgdir[0]
        grasp = plan_once(cfg, d, seen, vis, tmp)
        if first is None:
            first = len([s for s in grasp["steps"] if s["block"] >= 0])
        ok = [s for s in grasp["steps"] if s["block"] >= 0]
        if not ok:
            why = {k["block"]: k["reason"] for k in grasp["skipped"] if k["block"] >= 0}
            for i, b in enumerate(blocks):
                r = why.get(i, "?")
                left.append({"id": b["key"], "type": b["type"], "pose": b["pose"], "layer": b["layer"], "why": r, "key": reason_key(r),
                             "vis": round(float(vis[i]), 2), "x": round(b["x"], 1), "y": round(b["y"], 1),
                             "top": round(b["h"], 1)})
            break
        info = execute(d, blocks, ok[0], state, rng, record)
        pushes += info["kind"] == "push"
        if info["removed"]:
            gone = blocks.pop(ok[0]["block"])
            assert gone["key"] == info["id"]
        if record:
            info["after"] = {str(b["key"]): b["footprint"] for b in blocks if b["key"] == info["id"]}
        else:
            info.pop("approach", None)
            info.pop("route", None)
        info["left"] = len(blocks)
        steps.append(info)
    removed = n - len(blocks)
    return {"seed": seed, "n": n, "removed": removed, "first": first, "steps": steps, "left": left, "initial": initial}


def summarize(runs, tried):
    n = runs[0]["n"]
    rem = np.array([r["removed"] for r in runs])
    steps = [s for r in runs for s in r["steps"]]
    picks = [s for s in steps if s["kind"] == "pick"]
    why, bad = {}, {}
    for r in runs:
        for item in r["left"]:
            why[item["key"]] = why.get(item["key"], 0) + 1
    for s in steps:
        for stage, _, dp, part in s["hits"]:
            if dp > CHAMFER:
                k = f"{stage}/{part}"
                bad[k] = bad.get(k, 0) + 1
    clean = [r for r in runs if r["removed"] == n and
             all(dp <= CHAMFER for s in r["steps"] for _, _, dp, _ in s["hits"])]
    t = np.array([sum(s["time"] for s in r["steps"]) for r in runs])
    return {"n": n, "scenes": len(runs), "place_ok": len(runs) / tried, "cleared": float(rem.mean() / n),
            "all_clear": float((rem == n).mean()), "clean_all_clear": len(clean) / len(runs),
            "p10_removed": float(np.percentile(rem, 10)),
            "touch_steps": float(np.mean([any(dp > CHAMFER for _, _, dp, _ in s["hits"]) for s in steps])) if steps else 0,
            "any_overlap_steps": float(np.mean([bool(s["hits"]) for s in steps])) if steps else 0,
            "miss_per_pick": float(np.mean([s["miss"] for s in picks])) if picks else 0,
            "push_per_game": float(sum(s["kind"] == "push" for s in steps) / len(runs)),
            "drag_per_game": float(sum(s["kind"] == "drag" for s in steps) / len(runs)),
            "push_games": float(np.mean([any(s["kind"] == "push" for s in r["steps"]) for r in runs])),
            "motion_s_per_block": float(t.sum() / max(1, rem.sum())), "motion_s_game": float(t.mean()),
            "left_why": dict(sorted(why.items(), key=lambda kv: -kv[1])),
            "touches": dict(sorted(bad.items(), key=lambda kv: -kv[1]))}


def collect(name, d, scene_name, count, jobs, record, work, seed0=1000):
    cfg = (write_config(name + "-" + scene_name, d, work / "cfg"),
           write_config(name + "-" + scene_name + "-nopush", dict(d, push_moves=0), work / "cfg"))
    runs, tried, seed = [], 0, seed0
    with ProcessPoolExecutor(jobs) as ex:
        while len(runs) < count and tried < count * 5:
            want = max(jobs, int((count - len(runs)) * 1.1) + 1)
            batch = [(name, d, scene_name, s, cfg, str(work), record) for s in range(seed, seed + want)]
            seed += want
            for r in ex.map(run_scene, batch, chunksize=1):
                if len(runs) >= count:
                    break
                tried += 1
                if r is not None:
                    runs.append(r)
    return runs, tried


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("designs")
    ap.add_argument("--scene", default="s2")
    ap.add_argument("--scenes", type=int, default=150)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--noise", default=None)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    work = Path("/tmp/simwork")
    results = {}
    for name in a.designs.split(","):
        for scene_name in a.scene.split(","):
            d = parse_design(name)
            if a.noise:
                d["noise"] = NOISE[a.noise]
            tag = f"{name}/{scene_name}" + (f"/{a.noise}" if a.noise else "")
            runs, tried = collect(name, d, scene_name, a.scenes, a.jobs, a.record, work, a.seed0)
            s = summarize(runs, tried)
            results[tag] = {"summary": s, "runs": runs,
                            "design": {"L": d["L"], "drop": d["drop"], "default_roll": d["gripper"]["default_roll"],
                                       "gripper": {k: d["gripper"][k] for k in ("open", "closed", "finger", "finger_width", "clearance")},
                                       "ext": d["ext"], "name": name, "scene": scene_name}}
            print(f"{tag:22s} 局 {s['scenes']} 放得下 {s['place_ok']:.0%} | 清掉 {s['cleared']:.1%} 全清 {s['all_clear']:.0%} "
                  f"全清且无碰 {s['clean_all_clear']:.0%} | 碰的步 {s['touch_steps']:.2%} 空夹 {s['miss_per_pick']:.2%} "
                  f"拨开 {s['push_per_game']:.2f}/局 拖 {s['drag_per_game']:.2f} | 动作 {s['motion_s_per_block']:.2f} s/块\n"
                  f"    剩下: {list(s['left_why'].items())[:6]}\n    碰: {list(s['touches'].items())[:6]}", flush=True)
            if a.out:
                Path(a.out).write_text(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
