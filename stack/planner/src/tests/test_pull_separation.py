"""Offline regressions for extracting one block after separating a dense tray."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pull_run as pull


def block(x, y, slot, params=(30., 30., 30.), pose="-", center=None, height=30., top=30.):
    fit = {"kind": "长方体" if pose == "-" else "三棱锥", "pose": pose,
           "params": params, "xyt": center or (x, y, 0.), "cost": 1.}
    return {"x": x, "y": y, "height": height, "z_floor": 58.4, "slot": slot,
            "label": f"slot {slot}" if slot else "", "desc": fit["kind"],
            "obs": {"fits": [fit], "height": height, "top": top, "z_floor": 58.4}}


class SeparationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hm = pull.empty_hmap(pull.ROOT / "config" / "background")
        cls.tray = pull.b3.context()["tray"]
        cls.park = (0., 0.)

    def test_dense_scene_starts_with_in_tray_separation(self):
        # Rounded positions and fits from a four-block tray with no clean pull.
        blocks = [
            block(22.12, 25.99, 1, (36.46, 34.), "侧", (25.70, 33.66, 2.70), 30.16, 25.27),
            block(48.20, 40.02, 1, (32.87, 25.70), "立", (52.77, 38.75, 4.44), 25.70, 20.35),
            block(-2.63, 66.20, 3, (35.41, 33.76), "侧", (6.11, 66.20, 1.57), 29.35, 20.89),
            block(27.74, 70.56, 0, (33.66, 22.83), "侧", (27.96, 69.59, 6.50), 26.82, 19.93),
        ]
        choices, _ = pull.pick_best({"blocks": blocks}, self.hm, self.park, self.tray)
        self.assertEqual(len(choices), 1)
        _, action = choices[0]
        # 转圈只碰到同一格的同类块 (一起进去也对) 时直接拉, 比先拨离早得分 (11-28)
        if "separate" not in action:
            self.assertEqual(action.get("sweeps"), 0)
            return
        low_moves = [c.split() for c in action["cmds"] if c.startswith("MOVE ") and float(c.split()[3]) > 0.]
        self.assertTrue(low_moves)
        self.assertEqual(len({c[1] for c in low_moves}), 1)
        self.assertLess(float(low_moves[0][1]) + pull.OFF_X, self.tray[2])
        self.assertTrue(all(not c.startswith(("BOX", "WAITBOX")) for c in action["cmds"]))

    def test_sweep_checks_same_slot_beyond_crest_and_small_block_in_target_path(self):
        target = block(45., 75., 1)
        beyond_crest = block(118., 75., 1, params=(12., 12., 12.), height=12., top=12.)
        for b in (target, beyond_crest):
            b["_fp"] = pull.footprint(b)
        world = pull.World(self.hm, [target, beyond_crest])
        hit = pull._swept_by_pull(world, (45., 75.), target, 132., 19.)
        self.assertIs(hit, beyond_crest)

    def test_isolated_40_mm_cube_still_has_an_extraction(self):
        for yaw in (0., np.pi / 4):
            with self.subTest(yaw=yaw):
                target = block(40., 75., 1, (40., 40., 40.), center=(40., 75., yaw), height=40., top=40.)
                choices, _ = pull.pick_best({"blocks": [target]}, self.hm, self.park, self.tray)
                self.assertTrue(choices)
                self.assertNotIn("separate", choices[0][1])
                self.assertIn("WAITBOX", choices[0][1]["cmds"])

    def test_nudge_reaches_block_before_fifteen_mm_push(self):
        target = block(30., 75., 1)
        target["_fp"] = pull.footprint(target)
        world = pull.World(self.hm, [target])
        action = pull.nudge_block(world, target, self.park, self.tray, ())
        self.assertIsNotNone(action)
        low_moves = [command.split() for command in action["cmds"]
                     if command.startswith("MOVE ") and float(command.split()[3]) > 0.]
        self.assertEqual(len(low_moves), 2)
        start, end = [np.array([float(move[1]) + pull.OFF_X, float(move[2]) + pull.OFF_Y])
                      for move in low_moves]
        travel = np.linalg.norm(end - start)
        direction = (end - start) / travel
        roll = float(action["cmds"][0].split()[1])
        arc = pull.arc_pts(start, roll)
        contact = pull.push_contact_travel(target["_hull"], arc, direction)
        self.assertGreater(contact, pull.ALIGN_ERR + 20.)
        self.assertAlmostEqual(travel - contact, 15., delta=0.15)
        before = pull.sc.exact_poly_signed_dist(target["_hull"], arc + direction * (contact - 0.2))
        touching = pull.sc.exact_poly_signed_dist(target["_hull"], arc + direction * (contact + 0.2))
        self.assertGreater(float(before.min()), 0.)
        self.assertLess(float(touching.min()), 0.)
        self.assertFalse(any(command.startswith(("BOX", "WAITBOX")) for command in action["cmds"]))

    def test_nudge_can_separate_a_block_touching_its_neighbor(self):
        target = block(40., 80., 0)
        neighbor = block(40., 110., 1)
        for item in (target, neighbor):
            item["_fp"] = pull.footprint(item)
        world = pull.World(self.hm, [target, neighbor])
        self.assertLess(pull.sc.exact_poly_signed_dist(target["_hull"], neighbor["_hpts"]).min(), pull.GAP)
        self.assertTrue(pull._separation_room(target, world, np.array([0., -pull.NUDGE]), self.tray))

    def test_unconfirmed_slot_is_reassigned_to_free_slot(self):
        blocks = [block(40., 80., 2), block(50., 120., 1)]
        plan = {"groups": [{"slot": 1}, {"slot": 2}], "blocks": blocks}
        pull.drop_unknown_slots(plan, {2})
        self.assertEqual([group["slot"] for group in plan["groups"]], [1, 3])
        self.assertEqual([item["slot"] for item in blocks], [3, 1])

    def test_separation_reacquires_frame_before_box_and_side_can_veto_record(self):
        for status, expected in (("WARNING_MULTI_DROP", 0), ("CONFIRMED_SINGLE_DROP", 1)):
            with self.subTest(status=status):
                original = block(40., 45., 0)
                separated = block(40., 58., 2)
                events = []
                link = Mock()
                link.stat.return_value = {"state": "READY", "X": 0., "Y": 0., "Z": 0.}
                link.send.side_effect = lambda cmd: events.append(cmd)
                ver = Mock()
                ver.verify.return_value = {"status": status, "reason": "fixture"}
                env = SimpleNamespace(a=SimpleNamespace(max=1, budget=170.), hm=self.hm, park=self.park,
                                      ctx={"tray": self.tray}, side_cam=None, he=None, ver=ver, pool=None)
                s0 = {"plan": {"blocks": [original]}, "path": None, "top": None, "side": None,
                      "occ": {}, "unknown": set()}

                def pick(plan, *_args, **_kwargs):
                    if plan is s0["plan"]:
                        return [(original, {"separate": (40., 45., 0, 1), "cmds": ["ROLL 70"], "info": ""})], []
                    if plan["blocks"]:
                        return [(separated, {"cmds": ["WAITBOX"], "info": "", "C": (40., 58.)})], []
                    return [], []

                def read(top, *_args, **_kwargs):
                    events.append(f"frame {top}")
                    return {"blocks": [separated] if top == "round1" else []}

                vision_watch = SimpleNamespace(wrist_frame=lambda: None)
                with (
                    patch.dict(sys.modules, {"vision_watch": vision_watch}),
                    patch.object(pull, "pick_best", side_effect=pick),
                    patch.object(pull, "look", side_effect=lambda name, **_: (name, None)),
                    patch.object(pull, "identify", side_effect=read),
                    patch.object(pull, "screen_show"),
                    patch.object(pull.cv2, "imread"),
                    patch.object(pull.subprocess, "run") as slots_write,
                    patch.object(pull, "save_occ") as save,
                    redirect_stdout(io.StringIO()),
                ):
                    count, _, _ = pull.run_match(env, s0, link, time.time())
                self.assertEqual(events[:3], ["ROLL 70", "frame round1", "BOX 2"])
                self.assertEqual(count, expected)
                self.assertEqual(save.call_count, 1)
                if status == "WARNING_MULTI_DROP":
                    self.assertEqual(save.call_args.args[0], {})
                    self.assertEqual(slots_write.call_args.args[0][-4:], ["set", "2", "待确认", "0"])

if __name__ == "__main__":
    unittest.main()
