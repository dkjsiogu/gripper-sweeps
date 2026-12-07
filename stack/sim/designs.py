"""要比较的方案。龙门坐标 (mm); floor.rect = 放积木的平底 [x0, y0, x1, y1]; 高度从平底往上。"""

# 默认参考夹爪参数
CUR_GRIP = dict(
    verified=1, axis="y", open=49, closed=17, finger=10.5, finger_width=21, finger_length=22, body_radius=40,
    clearance=2.0, max_skew=28, max_ridge_skew=35, regrasp_skew=12, open_rise=0, hover_margin=8, use_roll=1,
    roll_offset=43, default_roll=133, roll_ecc_x=3.0, roll_ecc_y=-0.25, max_push=3, open_margin=5,
    open_pulses=[1.15, 21.4, 1.20, 24.7, 1.25, 27.5, 1.30, 30.2, 1.35, 32.7, 1.40, 35.2, 1.45, 37.8, 1.50, 40.3,
                 1.55, 42.2, 1.60, 44.0, 1.65, 46.2],
    profile_heights=[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29],
    finger_profile=[17.0, 0.0, -1.4, 0.0, 0.0, 2.0, 3.2, 5.4, 7.3, 10.4, 12.0, 13.5, 14.7, 16.5, 16.2, 16.2, 16.3,
                    28.4, 2.3, -2.3, -2.1, 0.0, 1.2, 2.6, 3.9, 5.4, 6.8, 7.8, 9.2, 10.7, 12.7, 13.9, 14.1, 14.2,
                    35.7, 3.9, -2.1, -1.7, 0.3, 1.2, 1.1, 1.7, 3.5, 5.1, 6.3, 7.4, 8.2, 9.0, 10.0, 11.4, 11.7,
                    42.0, 3.4, -1.0, -0.1, 0.0, 1.1, 2.0, 2.9, 3.8, 4.4, 5.5, 6.2, 9.6, 10.4, 10.1, 10.3, 10.6,
                    44.0, 5.4, -3.3, -1.2, -0.2, 0.0, 1.2, 1.5, 2.2, 3.0, 4.4, 5.2, 7.0, 8.7, 8.9, 8.3, 8.9])


def new_grip(t=3.0, width=16, open_=48, ecc=0.0, length=50):
    """平行直线夹爪: 两片直指 (t 含胶垫), 指长 length (指尖到本体最低处)"""
    pulses = []
    for gap in (20, 24, 28, 32, 36, 40, 44):
        if gap < open_ - 1:
            pulses += [round(1.0 + 0.7 * (gap - 14) / (open_ - 14), 3), gap]
    return dict(verified=1, axis="y", open=open_, closed=14, finger=t, finger_width=width, finger_length=length,
                body_radius=35, clearance=2.0, max_skew=28, max_ridge_skew=35, regrasp_skew=12, open_rise=0,
                hover_margin=8, use_roll=1, roll_offset=43, default_roll=133, roll_ecc_x=ecc, roll_ecc_y=0.0,
                max_push=3, open_margin=3, open_pulses=pulses)


# 斜俯角相机参考位姿: 在投放口外侧, 离底面 151 mm, 俯角约 47 度
CAM_NOW = {"pos": (188.0, 80.0, 151.0), "look": (0.0, 72.0, 0.0)}


def cam_top(x=44.0, y=72.0, h=300.0, tx=None):
    return {"pos": (x, y, h), "look": (x if tx is None else tx, y, 0.0)}


def design(floor, tray, wall, work, drop, grip, cam, z_floor, table_z, depth, travel=(138, 145, 52)):
    return dict(floor=floor, tray=list(tray), wall_height=wall, work_area=list(work), drop=list(drop), gripper=grip,
                camera=cam, z_floor=z_floor, table_z=table_z, grip_depth=depth, travel=list(travel))


NOW_FLOOR = {"rect": [-22, -30, 80, 173]}
NOW = dict(tray=(-23, -31, 90, 178), wall=22, work=(-4, -4, 89, 149), drop=(136, 80, 0))

# 新盘 A: 平底 X -20..108 (向投放口外推), Y -18..163; 四周斜面; 投放在 +X 中间
A_FLOOR = {"rect": [-20, -18, 108, 163]}
A = dict(tray=(-23, -21, 111, 166), wall=18, work=(-14, -14, 152, 159), drop=(138, 80, 0))
# 新盘 B: 投放口挪到 +X+Y 角, 平底 X -20..150, 角上切掉三角 (x + y <= 248)
B_FLOOR = {"rect": [-20, -18, 150, 163], "cut": (1, 1, 248)}
B = dict(tray=(-23, -21, 153, 166), wall=18, work=(-14, -14, 152, 159), drop=(138, 145, 0))


def mk(floor, base, grip, cam, new=True, travel=(138, 145, 52)):
    if new:
        zf = travel[2] + 2.0
        return design(floor, base["tray"], base["wall"], base["work"], base["drop"], grip, cam, zf, zf - 1.0, 100,
                      travel)
    return design(floor, base["tray"], base["wall"], base["work"], base["drop"], grip, cam, 55.0, 53.0, 12, travel)


DESIGNS = {
    "D0_now": mk(NOW_FLOOR, NOW, CUR_GRIP, CAM_NOW, new=False),
    "D1_newgrip": mk(NOW_FLOOR, NOW, new_grip(), CAM_NOW),
    "D2_trayA_oldgrip": mk(A_FLOOR, A, CUR_GRIP, cam_top(), new=False),
    "D3_trayA_newgrip": mk(A_FLOOR, A, new_grip(), cam_top()),
    "D4_trayB_newgrip": mk(B_FLOOR, B, new_grip(), cam_top(x=64.0)),
    "D3_oldcam": mk(A_FLOOR, A, new_grip(), CAM_NOW),
    "D3_z80": mk(A_FLOOR, A, new_grip(), cam_top(), travel=(138, 145, 80)),
    "D4_z80": mk(B_FLOOR, B, new_grip(), cam_top(x=64.0), travel=(138, 145, 80)),
}


def var(base, **kw):
    d = dict(DESIGNS[base])
    grip = {k[2:]: v for k, v in kw.items() if k.startswith("g_")}
    d.update({k: v for k, v in kw.items() if not k.startswith("g_")})
    if grip:
        d["gripper"] = dict(d["gripper"], **grip)
    return d


# 斜面墙: 指尖离底面 tip 时, 手指可以伸到平底外 tip-1 (45 度斜面)
def sloped(floor, base, tip):
    x0, y0, x1, y1 = floor["rect"]
    e = tip - 1
    return dict(tray=[x0 - e, y0 - e, x1 + e, y1 + e], tip=tip)


DESIGNS["E1_tip9"] = var("D4_trayB_newgrip", **sloped(B_FLOOR, B, 9))
DESIGNS["E2_thin"] = var("E1_tip9", g_finger=2.2, g_clearance=1.5, g_open_margin=2.5)
DESIGNS["E3_w12"] = var("E2_thin", g_finger_width=12)
DESIGNS["E4_w20"] = var("E2_thin", g_finger_width=20)
DESIGNS["E5_open54"] = var("E2_thin", gripper=new_grip(t=2.2, open_=54), g_clearance=1.5, g_open_margin=2.5)
DESIGNS["E6_push"] = var("E2_thin", push=8)
DESIGNS["E7_push_z80"] = var("E6_push", travel=[138, 145, 80], z_floor=82.0, table_z=81.0)
DESIGNS["E8_trayA_push"] = var("D3_trayA_newgrip", push=8, g_finger=2.2, g_clearance=1.5, g_open_margin=2.5,
                              **sloped(A_FLOOR, A, 9))
DESIGNS["E9_now_push"] = var("D0_now", push=8)


def tray_b(x0=-20, x1=150, y0=-18, y1=163, c=248, tip=9, grip=None, cam=None, travel=(138, 145, 52)):
    floor = {"rect": [x0, y0, x1, y1], "cut": (1, 1, c)}
    base = dict(tray=(x0 - 3, y0 - 3, x1 + 3, y1 + 3), wall=18, work=(x0 + 6, y0 + 4, x1 + 2, y1 - 4),
                drop=(138, 145, 0))
    base["work"] = (-14, -14, 152, 159)
    g = grip or dict(new_grip(t=2.5, width=14), clearance=1.5, open_margin=2.5)
    d = mk(floor, base, g, cam or cam_top(x=(x0 + x1) / 2, y=(y0 + y1) / 2), travel=travel)
    d.update(sloped(floor, base, tip))
    return d


def G(**kw):
    t = kw.pop("t", 2.5)
    w = kw.pop("w", 14)
    o = kw.pop("open_", 48)
    L = kw.pop("L", 50)
    g = dict(new_grip(t=t, width=w, open_=o, length=L), clearance=1.5, open_margin=2.5)
    g.update(kw)
    return g


# 斜着装的相机: 从投放口外侧高处往里看
CAM_HIGH_OBL = {"pos": (190.0, 72.0, 300.0), "look": (55.0, 72.0, 0.0)}

DESIGNS.update({
    "F0_base": tray_b(),
    "F1_big": tray_b(x0=-26, x1=156, y0=-24, y1=169, c=254),
    "F2_small": tray_b(x0=-14, x1=146, y0=-12, y1=157, c=244),
    "F3_cut236": tray_b(c=236),
    "F4_open52": tray_b(grip=G(open_=52)),
    "F5_tip6": tray_b(tip=6),
    "F6_tip13": tray_b(tip=13),
    "F7_oldcam": tray_b(cam=CAM_NOW),
    "F8_obliquecam": tray_b(cam=CAM_HIGH_OBL),
    "F9_printed3p5": tray_b(grip=G(t=3.5, w=16, clearance=2.0, open_margin=3)),
    "F10_strictmargin": tray_b(grip=G(clearance=2.0, open_margin=4)),
})


def noisy(base, sig, bias, **gkw):
    d = tray_b(c=236, grip=G(**gkw))
    d.update(noise=sig, bias=bias)
    return d


for tag, (sig, bias) in {"lo": (0.6, 0.6), "mid": (0.9, 0.9), "hi": (1.3, 1.3)}.items():
    DESIGNS[f"R_{tag}_tight"] = noisy("F3", sig, bias, clearance=1.5, open_margin=2.5, open_=48)
    DESIGNS[f"R_{tag}_mid"] = noisy("F3", sig, bias, clearance=2.5, open_margin=4, open_=50)
    DESIGNS[f"R_{tag}_wide"] = noisy("F3", sig, bias, clearance=3.5, open_margin=5, open_=52)
    DESIGNS[f"R_{tag}_t50"] = noisy("F3", sig, bias, clearance=1.5, open_margin=3, open_=50)
    DESIGNS[f"R_{tag}_thick"] = noisy("F3", sig, bias, t=3.5, w=16, clearance=1.5, open_margin=3, open_=50)


def final(n=12, **kw):
    d = tray_b(c=236, grip=G(clearance=1.5, open_margin=3, open_=50))
    d.update(kw)
    return d


DESIGNS.update({
    "Z_final": final(),
    "Z_final_oldcam": final(camera=CAM_NOW),
    "Z_final_z80": final(travel=[138, 145, 80], z_floor=82.0, table_z=81.0),
    "Z_final_obl": final(camera=CAM_HIGH_OBL),
    "Z_final_cam175": final(camera={"pos": (175.0, 72.0, 300.0), "look": (65.0, 72.0, 0.0)}, park=[138, 145, 0]),
    "Z_final_push": final(push=8),
    "Z_final_side": final(side_entry=True),
    "S_z80_r45": final(travel=[138, 145, 80], z_floor=82.0, table_z=81.0, safe_order=True,
                       gripper=G(clearance=1.5, open_margin=3, open_=50, body_radius=45)),
    "Z_final_z80_r45": final(travel=[138, 145, 80], z_floor=82.0, table_z=81.0,
                             gripper=G(clearance=1.5, open_margin=3, open_=50, body_radius=45)),
    "S_z52": final(safe_order=True),
    "S_z80": final(travel=[138, 145, 80], z_floor=82.0, table_z=81.0, safe_order=True),
    "Z_final_pads_w12": final(gripper=G(w=12, clearance=1.5, open_margin=3, open_=50)),
    "Z_final_w18": final(gripper=G(w=18, clearance=1.5, open_margin=3, open_=50)),
})


# 12-06 整机: D435i 在顶层, 彩色镜头 (70, 72.5) 离平底 275, 拍照时龙门停在投放角
_TOP = dict(camera=cam_top(x=70.0, y=72.5, h=275.0), park=[138, 145, 0])
DESIGNS.update({
    "M_top": final(**_TOP),
    "M_z80": final(travel=[138, 145, 80], z_floor=82.0, table_z=81.0, **_TOP),
    "M_side": final(side_entry=True, **_TOP),
    "M_noise_mid": dict(DESIGNS["R_mid_tight"], **_TOP),
    "M_noise_hi": dict(DESIGNS["R_hi_t50"], **_TOP),
})


# 12-06 消掉超行程: 偏开中心夹 (vision 规划器 max_push > 3, 沿合拢方向每 1 mm 一档; fine_offset = 用挂在 /gpu 的新版), 以及改小托盘做对照
def _u(push_u, **kw):
    d = dict(DESIGNS["M_top"], fine_offset=True)
    d["gripper"] = dict(d["gripper"], max_push=push_u)
    d.update(kw)
    return d


def _tray(x0, y0, x1, y1):
    d = tray_b(x0=x0, x1=x1, y0=y0, y1=y1, c=236, grip=G(clearance=1.5, open_margin=3, open_=50), cam=_TOP["camera"])
    d.update(park=_TOP["park"])
    return d


DESIGNS.update({
    "U3": _u(3), "U8": _u(8), "U12": _u(12), "U16": _u(16),
    "U12_push": _u(12, push=8),
    "M_push": dict(DESIGNS["M_top"], push=8),
    "T14": _tray(-14, -14, 150, 159),
    "T10": _tray(-10, -10, 148, 155),
})
DESIGNS.update({
    "T13": _tray(-13, -13, 150, 158),
    "TU13": dict(_tray(-13, -13, 150, 158), fine_offset=True, gripper=dict(DESIGNS["U12"]["gripper"])),
})
DESIGNS.update({
    "U12_stir": dict(DESIGNS["U12"], stir=20),
    "TU13_stir": dict(DESIGNS["TU13"], stir=20),
    "T13_stir": dict(DESIGNS["T13"], stir=20),
    "M_stir": dict(DESIGNS["M_top"], stir=20),
})
# 玻纤板手指加厚时的影响 (总厚 = 板厚 + 胶垫 0.5)
for _tag, _t in (("30", 3.0), ("35", 3.5)):
    DESIGNS[f"M_t{_tag}"] = dict(DESIGNS["M_top"], gripper=dict(DESIGNS["M_top"]["gripper"], finger=_t))
    DESIGNS[f"U12_stir_t{_tag}"] = dict(DESIGNS["U12_stir"], gripper=dict(DESIGNS["U12_stir"]["gripper"], finger=_t))
    DESIGNS[f"U12_t{_tag}"] = dict(DESIGNS["U12"], gripper=dict(DESIGNS["U12"]["gripper"], finger=_t))
# 堆叠对照 (新抓法): Z 行程加到 80; 侧向切入 (用 /gps, 编新版规划器 + side_entry_experiment.diff 那一行)
DESIGNS.update({
    "U12_z80": dict(DESIGNS["M_z80"], fine_offset=True, gripper=dict(DESIGNS["U12"]["gripper"])),
    "U12_side": dict(DESIGNS["M_side"], gripper=dict(DESIGNS["U12"]["gripper"])),
})
DESIGNS.update({
    "TU13_z80": dict(DESIGNS["TU13"], travel=[138, 145, 80], z_floor=82.0, table_z=81.0),
    "TU13_side": dict(DESIGNS["TU13"], side_entry=True),
})
