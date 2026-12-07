#!/usr/bin/env python3
"""托盘底面贴棋盘时的光照拟合和逐像素判别 (合成图, 不需要相机)。"""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import floor_pattern as fp
import tray_color as tc

H, W, CELL = 240, 320, 20


def checker(shade=None):
    v, u = np.mgrid[0:H, 0:W]
    lin = np.where(((u // CELL) + (v // CELL)) & 1, .75, .045)
    if shade is not None:
        lin = lin * shade
    return gray(lin)


def gray(lin):
    s = np.where(lin <= .0031308, lin * 12.92, 1.055 * np.clip(lin, 0, 1) ** (1 / 2.4) - .055)
    return np.dstack([np.clip(np.round(s * 255), 0, 255).astype(np.uint8)] * 3)


class FlatFieldTest(unittest.TestCase):
    def points(self):
        v, u = np.mgrid[0:H, 0:W]
        return np.dstack((u.astype(float), v.astype(float), np.zeros((H, W))))

    def test_checker_fits_illumination_from_bright_cells(self):
        u = np.mgrid[0:H, 0:W][1]
        shade = 1. + .25 * (u - W / 2) / (W / 2)
        field = tc.FlatField(checker(shade), self.points(), np.ones((H, W), bool), (0, 0, W, H))
        self.assertIsNotNone(field.coeff)
        left, right = (field.basis(np.array([[x, H / 2]], float)) @ field.coeff for x in (W * .1, W * .9))
        self.assertAlmostEqual(float(right[0] / left[0]), 1.2 / .8, delta=.06)

    def test_single_color_floor_is_not_split(self):
        rng = np.random.default_rng(1)
        gradient = np.linspace(.15, .35, 4000) + rng.normal(0, .004, 4000)
        self.assertIsNone(tc.bright_mode(gradient))
        two = np.r_[rng.normal(.04, .004, 2000), rng.normal(.7, .02, 2000)]
        self.assertTrue(.1 < tc.bright_mode(two) < .65)


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        self.bg = checker()
        self.ref = fp.FloorReference(self.bg, noise=(1.0, .8))
        self.window = (0, H, 0, W)

    def explains(self, image):
        return self.ref.explains(cv2.cvtColor(image, cv2.COLOR_BGR2Lab), self.window)

    def test_empty_floor_and_shadow_are_floor(self):
        self.assertGreater(self.explains(self.bg).mean(), .999)
        self.assertGreater(self.explains(checker(.5)).mean(), .999)

    def test_flat_color_is_explained_only_on_its_own_cells(self):
        for lin, own in ((.75, 1), (.045, 0)):
            explained = self.explains(gray(np.full((H, W), lin)))
            v, u = np.mgrid[0:H, 0:W]
            core = (u % CELL > 2) & (u % CELL < CELL - 3) & (v % CELL > 2) & (v % CELL < CELL - 3)
            parity = ((u // CELL) + (v // CELL)) & 1
            self.assertGreater(explained[core & (parity == own)].mean(), .999)
            self.assertLess(explained[core & (parity != own)].mean(), .001)

    def test_white_block_keeps_depth_pixels_and_marks_the_rest_unknown(self):
        image = self.bg.copy()
        image[60:180, 80:200] = gray(np.full((120, 120), .75))
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2Lab)
        own = np.zeros((H, W), np.uint8)
        own[70:170, 90:190] = 1
        mix = [(1.0, lab[own > 0].mean(axis=0).astype(float), np.eye(3) * 9)]
        rise = np.zeros((H, W))
        rise[60:180, 80:200] = 30.
        mask, unknown = fp.classify(lab, self.window, self.ref, mix, own, rise, 3.5)
        self.assertGreater(mask[62:178, 82:198].mean(), .99)
        self.assertEqual(int(mask[:40].sum()), 0)
        rise[:] = np.nan
        mask, unknown = fp.classify(lab, self.window, self.ref, mix, own, rise, 3.5)
        v, u = np.mgrid[0:H, 0:W]
        inside = np.zeros((H, W), bool)
        inside[63:177, 83:197] = True
        core = (u % CELL > 2) & (u % CELL < CELL - 3) & (v % CELL > 2) & (v % CELL < CELL - 3)
        parity = ((u // CELL) + (v // CELL)) & 1
        self.assertGreater(mask[inside & core & (parity == 0)].mean(), .99)   # 压在黑格上: 认得出
        self.assertGreater(unknown[inside & core & (parity == 1)].mean(), .99)  # 压在白格上: 说不清

    def test_red_block_on_the_orange_tray_is_not_taken_for_its_shadow(self):
        # 实测 (线性 BGR): 贴纸外面的橙盘底, 红积木主面 (亮度落在橙盘影子范围里, 只有色相不同)
        orange, red = np.array([0., .026, .328]), np.array([.0024, .0006, .188])
        bg = np.zeros((H, W, 3), np.uint8)
        bg[:] = color(orange)
        ref = fp.FloorReference(bg, noise=(1.0, .8))

        def explained(lin):
            image = np.zeros_like(bg)
            image[:] = color(lin)
            return ref.explains(cv2.cvtColor(image, cv2.COLOR_BGR2Lab), self.window).mean()

        for shade in (1., .7, .45):
            self.assertGreater(explained(orange * shade), .999)
        self.assertLess(explained(red), .001)

    def test_dark_end_face_of_a_colored_block_stays_in_the_silhouette(self):
        # 红三棱柱的实测值 (线性 BGR): 主面, 和背光的三角端面 (主色打暗到 1/3 + 白纸反来的中性光)
        main = np.array([.0024, .0006, .188])
        image = self.bg.copy()
        image[60:180, 80:170] = color(main)
        image[60:180, 170:200] = color(main * .33 + .007)
        # 旁边被红光映得有点发红的白纸, 不能算进积木
        tinted = (((np.mgrid[0:H, 0:W][1] // CELL) + (np.mgrid[0:H, 0:W][0] // CELL)) & 1).astype(bool)
        tinted[:, :200] = tinted[:, 215:] = False
        image[tinted] = color(np.array([.68, .68, .76]))
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2Lab)
        own = np.zeros((H, W), np.uint8)
        own[70:170, 90:160] = 1
        mix = [(1.0, lab[own > 0].mean(axis=0).astype(float), np.eye(3) * 6)]
        rise = np.full((H, W), np.nan)
        rise[62:178, 82:168] = 30.
        mask, unknown = fp.classify(lab, self.window, self.ref, mix, own, rise, 3.5)
        self.assertGreater(mask[62:178, 171:199].mean(), .99)
        self.assertEqual(int(mask[:, 200:].sum()), 0)
        self.assertEqual(int(mask[:50].sum()), 0)

    def test_lower_side_face_mirrors_the_checker_under_it(self):
        # 绿六棱柱实测 (线性 BGR): 主面; 下侧面 = 主色打暗到 0.3 + 反上来的白格光, 白格上方亮、黑格上方暗
        main, white = np.array([.0137, .188, .0103]), np.array([.30, .31, .235])
        bg = np.zeros((H, W, 3), np.uint8)
        v, u = np.mgrid[0:H, 0:W]
        light = (((u // CELL) + (v // CELL)) & 1).astype(bool)
        bg[light], bg[~light] = color(white), color(white * .08)
        ref = fp.FloorReference(bg, noise=(1.0, .8))
        image = bg.copy()
        image[60:160, 80:220] = color(main)
        side = np.zeros((H, W), bool)
        side[160:176, 80:220] = True
        over_white = side & (((u // CELL) & 1) == 1)
        image[side] = color(main * .3 + white * .02)
        image[over_white] = color(main * .35 + white * .16)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2Lab)
        own = np.zeros((H, W), np.uint8)
        own[70:150, 90:210] = 1
        mix = [(1.0, lab[own > 0].mean(axis=0).astype(float), np.diag([30., 9., 9.]))]
        rise = np.full((H, W), np.nan)
        rise[62:158, 82:218] = 30.
        mask, unknown = fp.classify(lab, self.window, ref, mix, own, rise, 3.5)
        self.assertGreater(mask[162:175, 82:218].mean(), .99)
        self.assertEqual(int(mask[180:].sum()), 0)
        self.assertEqual(int(mask[:55].sum()), 0)

    def test_gray_block_does_not_borrow_the_floor_reflection(self):
        # 黑积木旁边一块压得很深的影子 (白格只剩两成亮度, 底图解释不了): 不能靠 "反光" 并进积木
        image = self.bg.copy()
        main = np.array([.004, .004, .004])
        image[60:180, 80:170] = color(main)
        v, u = np.mgrid[0:H, 0:W]
        light = (((u // CELL) + (v // CELL)) & 1).astype(bool)
        shadow = np.zeros((H, W), bool)
        shadow[60:180, 170:200] = True
        image[shadow & light] = color(np.full(3, .75 * .1))
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2Lab)
        own = np.zeros((H, W), np.uint8)
        own[70:170, 90:160] = 1
        mix = [(1.0, lab[own > 0].mean(axis=0).astype(float), np.eye(3) * 6)]
        rise = np.full((H, W), np.nan)
        rise[62:178, 82:168] = 30.
        mask, unknown = fp.classify(lab, self.window, self.ref, mix, own, rise, 3.5)
        self.assertEqual(int(mask[shadow & light].sum()), 0)


def color(lin_bgr):
    lin = np.clip(np.asarray(lin_bgr, float), 0, 1)
    s = np.where(lin <= .0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - .055)
    return np.round(s * 255).astype(np.uint8)


if __name__ == "__main__":
    unittest.main()
