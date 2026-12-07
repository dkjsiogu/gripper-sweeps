#!/usr/bin/env python3
"""3D 凸多面体几何体构造与顶点投影 (仿真用最小几何模块)。"""
import math
from functools import cache

import numpy as np


class Solid:
    """凸多面体: 面 N (M x 3, 朝外), d (M); 顶点 V (K x 3)。水平 x y, 竖直 z 向上, 底面贴 z = 0 居中。"""

    def __init__(self, N, d, V):
        N = np.asarray(N, float)
        d = np.asarray(d, float)
        V = np.asarray(V, float)
        shift = np.array([-(V[:, 0].max() + V[:, 0].min()) / 2,
                          -(V[:, 1].max() + V[:, 1].min()) / 2,
                          -V[:, 2].min()])
        self.V = V + shift
        self.N = N
        self.d = d + N @ shift
        self._sharp_edges = None
        self._face_centers = None

    def rotated(self, R):
        return Solid(self.N @ R.T, self.d, self.V @ R.T)


def regular_polygon(n, side):
    """正 n 边形, 一条边水平朝下, 逆时针。返回 (n, 2)。"""
    r = side / (2 * math.sin(math.pi / n))
    a = -math.pi / 2 - math.pi / n + 2 * math.pi * np.arange(n) / n
    return np.stack([r * np.cos(a), r * np.sin(a)], axis=1)


def prism(poly, length):
    """沿 x 轴的棱柱, 截面 poly (逆时针, 在 y z 平面内)。"""
    k = len(poly)
    N, d = [[1, 0, 0], [-1, 0, 0]], [length / 2, length / 2]
    for i in range(k):
        e = poly[(i + 1) % k] - poly[i]
        nrm = np.array([e[1], -e[0]]) / np.hypot(*e)
        N.append([0, nrm[0], nrm[1]])
        d.append(float(nrm @ poly[i]))
    V = [[sx * length / 2, p[0], p[1]] for sx in (-1, 1) for p in poly]
    return Solid(N, d, V)


STAND = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float)


def box(L, W, H):
    return Solid(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        [L / 2, L / 2, W / 2, W / 2, H, 0],
        [[sx * L / 2, sy * W / 2, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0, H)],
    )


def pyramid(n, side, h):
    """正 n 棱锥 (n = 24 近似圆锥): 底面正 n 边形贴地, 顶点在正上方 h。"""
    base2 = regular_polygon(n, side)
    base = np.c_[base2, np.zeros(n)]
    apex = np.array([0, 0, h])
    N, d = [[0, 0, -1]], [0.0]
    for i in range(n):
        p, q = base[i], base[(i + 1) % n]
        nrm = np.cross(q - p, apex - p)
        nrm /= np.linalg.norm(nrm)
        if nrm @ (p - np.array([0, 0, h / 4])) < 0:
            nrm = -nrm
        N.append(nrm)
        d.append(float(nrm @ p))
    return Solid(N, d, np.vstack([base, apex]))


def rot_to_down(n):
    """将朝外法向 n 旋转到 (0, 0, -1)。"""
    a = np.asarray(n, float) / np.linalg.norm(n)
    b = np.array([0.0, 0.0, -1.0])
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


@cache
def _unit_sphere(n_lon=16, n_lat=8):
    phi = np.pi * np.arange(n_lat + 1) / n_lat
    th = 2 * np.pi * np.arange(n_lon) / n_lon
    rings = [np.array([[0.0, 0.0, 1.0]])]
    rings += [np.stack([np.sin(p) * np.cos(th), np.sin(p) * np.sin(th), np.full(n_lon, np.cos(p))], axis=1)
              for p in phi[1:-1]]
    rings.append(np.array([[0.0, 0.0, -1.0]]))
    N, d = [], []
    for i in range(n_lat):
        for j in range(n_lon):
            top, bot = rings[i], rings[i + 1]
            pts = [top[j % len(top)], top[(j + 1) % len(top)], bot[j % len(bot)], bot[(j + 1) % len(bot)]]
            uniq = [p for k, p in enumerate(pts) if all(np.linalg.norm(p - q) > 1e-9 for q in pts[:k])]
            n = np.cross(uniq[1] - uniq[0], uniq[2] - uniq[0])
            n /= np.linalg.norm(n)
            if n @ np.mean(uniq, axis=0) < 0:
                n = -n
            N.append(n)
            d.append(float(n @ uniq[0]))
    return np.asarray(N), np.asarray(d) * 0.5, np.vstack(rings) * 0.5


def sphere(D):
    N, d, V = _unit_sphere()
    s = Solid(N, d * D, V * D)
    s.sphere_r = D / 2
    s._sharp_edges = np.empty((0, 4), dtype=np.int32)
    return s


@cache
def poly_bbox(n):
    p = regular_polygon(n, 1.0)
    return p[:, 0].max() - p[:, 0].min(), p[:, 1].max() - p[:, 1].min()


def make(kind, params, pose):
    if kind == "长方体":
        return box(*params)
    if kind == "球":
        return sphere(params[0])
    if kind in ("三棱柱", "五棱柱", "六棱柱", "圆柱"):
        n = {"三棱柱": 3, "五棱柱": 5, "六棱柱": 6, "圆柱": 24}[kind]
        size, length = params
        side = size * math.sin(math.pi / n) if kind == "圆柱" else size
        s = prism(regular_polygon(n, side), length)
        return s.rotated(STAND) if pose == "立" else s
    if kind in ("三棱锥", "四棱锥", "圆锥"):
        n = {"三棱锥": 3, "四棱锥": 4, "圆锥": 24}[kind]
        size, h = params
        side = size * math.sin(math.pi / n) if kind == "圆锥" else size
        s = pyramid(n, side, h)
        if pose == "立":
            return s
        return s.rotated(rot_to_down(s.N[1]))
    raise ValueError(kind)


def model_vertices(solid, xyt, z_floor):
    x, y, th = xyt
    c, s = math.cos(th), math.sin(th)
    V = solid.V
    return np.stack([x + c * V[:, 0] - s * V[:, 1],
                     y + s * V[:, 0] + c * V[:, 1],
                     z_floor - V[:, 2]], axis=1)
