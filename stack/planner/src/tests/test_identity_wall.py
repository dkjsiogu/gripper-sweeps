"""Tests for near-wall dark-block outline evidence."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import identity as ident
from identity_plan import observation_name
from ident_watch import TemporalConsensus


class WallOutlineTest(unittest.TestCase):
    def test_rear_dark_gate_excludes_other_blocks(self):
        tray = (-23, -36, 93, 180)
        rear = {"lab": [6., 1., -4.], "top": 39., "cell_xy": np.array([[-3.5, 140.], [30., 160.]])}
        self.assertTrue(ident._rear_wall_dark(rear, tray))
        self.assertFalse(ident._rear_wall_dark(dict(rear, cell_xy=rear["cell_xy"] + [13., 0.]), tray))
        self.assertFalse(ident._rear_wall_dark(dict(rear, lab=[32., 40., 26.]), tray))

    def test_both_outlines_can_break_a_near_tie_without_assigning_confidence(self):
        hexagon = {"kind": "六棱柱", "pose": "躺", "params": (22.2, 38.4),
                   "cost": 3797.5, "cost_s": 881., "cost_side": 920.3}
        box = {"kind": "长方体", "pose": "-", "params": (39., 32., 37.5),
               "cost": 3847., "cost_s": 609.7, "cost_side": 900.7}
        fits = ident._rank_wall_fits([hexagon, box])
        self.assertIs(fits[0], box)
        obs = {"fits": fits, "height": 37.5, "top": 39.4}
        self.assertEqual(set(ident.plausible(obs)), {"长方体", "六棱柱"})
        self.assertFalse(ident.confident(obs))

        distant = dict(box, cost=4900.)
        mixed = dict(box, cost_side=925.)
        self.assertIs(ident._rank_wall_fits([hexagon, distant, mixed])[0], hexagon)

    def test_uncertain_black_block_keeps_its_generic_name_in_hmi(self):
        box = {"kind": "长方体", "pose": "-", "params": (39., 32., 37.5), "cost": 3847.}
        hexagon = {"kind": "六棱柱", "pose": "躺", "params": (22.2, 38.4), "cost": 3797.5}
        obs = {"fits": [box, hexagon], "lab": [3., 1., -2.], "rear_wall_dark": True}
        name = observation_name(obs)
        self.assertEqual(name, "黑块")
        block = {"display_label": name, "obs": obs, "x": 8., "y": 147., "height": 38., "slot": 0, "occluded": True}
        plan = TemporalConsensus().apply({"blocks": [block]})
        self.assertEqual(plan["blocks"][0]["display_label"], "黑块")
        self.assertEqual(observation_name(dict(obs, fits=[box])), "黑长方体")


if __name__ == "__main__":
    unittest.main()
