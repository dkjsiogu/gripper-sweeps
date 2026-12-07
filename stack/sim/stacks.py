"""叠放的随机场景: 先在平底上撒一层, 再往顶面平的块上放第二层、第三层。

比原来的 add_stacked 多两条物理限制: 上面那块不能和别的块在空间上重叠 (原来没查), 重心要落在下面那块的顶面上。
"""
import math

import numpy as np

from scene import inside_floor, make_scene, overlap, sample_block, world


def flat_top(b):
    if b["type"] in ("cube40", "cube30", "slab", "bar", "hex"):
        return True
    if b["type"] in ("cyl30", "cyl40", "pent"):
        return b["pose"] == "up"
    return False


def point_in(poly, p):
    s = 0
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        c = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        if abs(c) < 1e-9:
            continue
        if s and (c > 0) != (s > 0):
            return False
        s = 1 if c > 0 else -1
    return True


def grown_floor(floor, e):
    x0, y0, x1, y1 = floor["rect"]
    out = {"rect": [x0 - e, y0 - e, x1 + e, y1 + e]}
    if floor.get("cut"):
        a, b, c = floor["cut"]
        out["cut"] = (a, b, c + e * math.hypot(a, b))
    return out


def add_on(rng, blocks, level, tries=60):
    """往第 level-1 层某块上放一块; 放不成返回 False"""
    for _ in range(tries):
        bases = [b for b in blocks if b["layer"] == level - 1 and flat_top(b) and
                 not any(o.get("on") == b["key"] for o in blocks)]
        if not bases:
            return False
        base = bases[rng.integers(len(bases))]
        s = sample_block(rng)
        c = np.asarray(base["footprint"]).mean(0)
        off = np.clip(rng.normal(0, 4.0, 2), -8, 8)
        x, y = float(c[0] + off[0]), float(c[1] + off[1])
        yaw = float(rng.uniform(0, 2 * math.pi))
        fp = [(float(a), float(d)) for a, d in world(s["poly"], x, y, yaw)]
        if not point_in(base["footprint"], (x, y)):
            continue
        z0, top = base["h"], base["h"] + s["h"]
        if not inside_floor(fp, grown_floor(base["floor"], min(z0, 17.0))):
            continue
        if any(o is not base and o["h"] > z0 + 0.2 and o["z0"] < top - 0.2 and overlap(fp, o["footprint"]) for o in blocks):
            continue
        ridge = [(float(a), float(d)) for a, d in world(s["ridge"], x, y, yaw)] if s["ridge"] else []
        blocks.append({**s, "x": x, "y": y, "yaw": yaw, "footprint": fp, "ridge_w": ridge, "own": s["h"], "z0": z0,
                       "h": top, "layer": level, "on": base["key"], "key": len(blocks), "floor": base["floor"]})
        return True
    return False


def make(seed, n, floor, layer2=0, layer3=0, clump=None):
    """n 块, 其中 layer2 块在第二层、layer3 块在第三层; 放不下返回 None"""
    rng = np.random.default_rng(seed)
    bottom = n - layer2 - layer3
    shapes = [sample_block(rng) for _ in range(bottom)]
    s = make_scene(rng, bottom, floor, clump=clump, shapes=shapes)
    if s is None:
        return None
    blocks = []
    for k, b in enumerate(s):
        blocks.append({**b, "own": b["h"], "z0": 0.0, "layer": 1, "on": None, "key": k, "floor": floor})
    for _ in range(layer2):
        if not add_on(rng, blocks, 2):
            return None
    for _ in range(layer3):
        if not add_on(rng, blocks, 3):
            return None
    for b in blocks:
        b.pop("floor")
    return blocks
