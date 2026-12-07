"""夹爪版分拣流程 (tools/grab_run.py) 离线演练: 假下位机 + 假认积木, 不碰相机、串口和龙门。"""
from contextlib import redirect_stdout
import io
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import grab_run as grab
import pull_run as pull

TRAVEL_Z, DROP, PARK = 0.0, (136.0, 80.0, 0.0), (0.0, 0.0, 0.0)


def block(name, x, y, height=30.0, lab=(50.0, 40.0, 30.0), slot=1):
    foot = [[x - 12, y - 12], [x + 12, y - 12], [x + 12, y + 12], [x - 12, y + 12]]
    return {"label": name, "desc": name, "x": x, "y": y, "height": height, "lab": list(lab), "slot": slot,
            "footprint": foot, "obs": {"name": name}}


def step(i, b, grip_z=39.0, regrasp=False, drag=(0.0, 0.0), roll=90.0):
    return {"block": i, "label": b["label"], "slot": b["slot"], "x": b["x"], "y": b["y"], "cmd_x": b["x"],
            "cmd_y": b["y"], "grip_z": grip_z, "roll": roll, "open_pulse": 0.0, "regrasp": regrasp,
            "drag": list(drag)}


def grasp_of(blocks, **kw):
    return {"travel_z": TRAVEL_Z, "travel": [138.0, 145.0, 52.0], "drop": list(DROP), "park": list(PARK),
            "default_roll": 133.0, "steps": [step(i, b, **kw) for i, b in enumerate(blocks)], "skipped": []}


class FakeLink:
    """记下发过的指令; GRAB 时脚下有积木就夹住, 在投放点 PLACE 才算进盒。stuck: 夹住后抬不起来的积木名"""

    def __init__(self, world, slippery=(), stuck=(), frozen=()):
        """frozen: 拖不动的积木名 (胶垫滑过去, 积木不跟着走)"""
        self.world, self.slippery, self.stuck, self.frozen = world, set(slippery), set(stuck), set(frozen)
        self.sent, self.pos, self.state, self.held, self.boxed = [], [0.0, 0.0, 0.0], "READY", None, []
        self.clock, self.roll = 1000.0, None
        self.log = None

    def stat(self):
        return {"state": self.state, "X": self.pos[0], "Y": self.pos[1], "Z": self.pos[2], "ROLL": self.roll}

    def send(self, cmd, timeout=30.0):
        self.sent.append(cmd)
        self.clock += 1.0
        verb, *args = cmd.split()
        if self.state != "READY":
            raise pull.GantryFail(f"ERR state {self.state}")
        if verb == "MOVE":
            target = [float(v) for v in args[:3]]
            if self.held and self.held["label"] in self.stuck and target[2] < self.pos[2]:
                raise pull.GantryFail("FAIL MOVE")
            if self.held and target[2] > 1.0 and target[2] == self.pos[2] and self.held["label"] not in self.frozen:
                dx, dy = target[0] - self.pos[0], target[1] - self.pos[1]  # 夹着贴底面平移: 积木跟着走
                self.held["x"] += dx
                self.held["y"] += dy
                self.held["footprint"] = [[x + dx, y + dy] for x, y in self.held["footprint"]]
                self.held["dragged"] = True
            self.pos = target
            if self.held and self.held["label"] in self.slippery and target[2] < 1.0:
                self.held = None  # 抬起来时滑掉了, 积木还在原处
        elif verb == "ROLL":
            self.roll = float(args[0])
        elif verb == "GRAB":
            for b in self.world:
                if self.pos[2] > 1.0 and math.hypot(b["x"] - self.pos[0], b["y"] - self.pos[1]) < 8:
                    self.held = b
        elif verb == "PLACE":
            if self.held and math.hypot(self.pos[0] - DROP[0], self.pos[1] - DROP[1]) < 1:
                self.world.remove(self.held)
                self.boxed.append(self.held["label"])
            self.held = None
        return "OK " + verb

    def wait_box(self, timeout=6.0):
        pass

    def calib(self, timeout=40.0):
        self.state = "READY"

    def stop(self):
        self.sent.append("STOP")
        self.state, self.held = "ERROR", None

    def close(self):
        pass


class CommandTest(unittest.TestCase):
    def setUp(self):
        self.b = block("红", 40.0, 60.0)
        self.g = grasp_of([self.b])

    def test_roll_only_at_travel_height_and_lift_is_straight_up(self):
        s = self.g["steps"][0]
        cmds = grab.pick_commands(s, self.g, [DROP[:2]], z_now=20.0, roll_now=133.0)
        self.assertEqual(cmds[0], ("Z_UP", TRAVEL_Z))
        down = cmds.index("MOVE 40.0 60.0 39.0")
        self.assertLess(cmds.index("ROLL 90"), down)
        self.assertFalse([c for c in cmds[down:] if isinstance(c, str) and c.startswith("ROLL")])
        lift = cmds.index("LIFT")
        self.assertEqual(cmds[lift - 1], "GRAB")
        self.assertEqual(cmds[lift + 1], "MOVE 40.0 60.0 0.0")
        self.assertLess(cmds.index("WAITBOX"), cmds.index("MOVE 136.0 80.0 0.0"))
        self.assertEqual(cmds[-1], "PLACE")

    def test_regrasp_and_drag(self):
        s = step(0, self.b, regrasp=True, drag=(0.0, 12.0))
        cmds = grab.pick_commands(s, self.g, None, z_now=0.0, roll_now=90.0)
        self.assertNotIn("WAITBOX", cmds)
        self.assertEqual(cmds[cmds.index("GRAB"):cmds.index("GRAB") + 3], ["GRAB", "PLACE", "GRAB"])
        self.assertEqual(cmds[-4:], ["MOVE 40.0 72.0 39.0", "PLACE", "LIFT", "MOVE 40.0 72.0 0.0"])

    def test_route_goes_around_a_tall_neighbour(self):
        me, tall = block("红", 30.0, 30.0), block("高", 80.0, 58.0, height=40.0)
        s = step(0, me, grip_z=10.0)  # 夹得低: 手里的底只比托盘高 10 mm
        g = grasp_of([me, tall])
        self.assertGreater(grab.route_hits(s, g, [me, tall], [DROP[:2]]), 0)
        route, over = grab.carry_route(s, g, [me, tall])
        self.assertLessEqual(over, 0)
        self.assertEqual(route[-1], DROP[:2])
        self.assertGreater(len(route), 1)

    def test_carried_block_is_where_closing_pushed_it(self):
        me, tall = block("红", 30.0, 30.0), block("高", 30.0, 62.0, height=40.0)
        s = step(0, me, grip_z=10.0)
        s["cmd_y"] = 42.0  # 偏开中心夹: 合拢时积木从 (30, 30) 被推到两指中间 (30, 42), 挨上高的那块
        g = grasp_of([me, tall])
        self.assertLessEqual(grab.route_hits(s, g, [me, tall], [(30.0, 42.0)]), 0)  # 旧计划没写 slide
        s["slide"] = [0.0, 12.0]
        self.assertGreater(grab.route_hits(s, g, [me, tall], [(30.0, 42.0)]), 0)

    def test_stuck_lift_stops_and_never_pulls_again(self):
        world = [self.b]
        link = FakeLink(world, stuck={"红"})
        cmds = grab.pick_commands(self.g["steps"][0], self.g, [DROP[:2]], z_now=0.0, roll_now=None)
        with self.assertRaises(grab.LiftStuck):
            grab.run_commands(link, cmds)
        self.assertEqual(link.sent[-1], "STOP")
        with redirect_stdout(io.StringIO()):
            self.assertFalse(grab.park_and_release(SimpleNamespace(last_grasp=self.g), link, None))
        self.assertFalse([c for c in link.sent[link.sent.index("STOP"):] if c.startswith("MOVE")])


class MatchTest(unittest.TestCase):
    def play(self, world, drags=(), **link_kw):
        """drags: 这些名字的积木要先沿 Y 拖 6 mm 才能抓"""
        link = FakeLink(world, **link_kw)
        env = SimpleNamespace(a=SimpleNamespace(max=99, budget=60.0, dry_run=False), he=None, ctx=None, side_cam=None,
                              pool=None, rec=None, log=None)
        env.run_match, env.park_and_release = grab.run_match, grab.park_and_release

        def plan():
            return {"blocks": [dict(b) for b in world]}

        def plan_grasps(_path, skips=()):
            g = grasp_of(list(world))
            for s, b in zip(g["steps"], world):
                if b["label"] in drags and not b.get("dragged"):
                    s["drag"] = [0.0, 6.0]
            g["steps"] = [s for s in g["steps"] if not any(math.hypot(s["x"] - x, s["y"] - y) < 12 for x, y in skips)]
            return g

        shown, out = [], io.StringIO()
        s0 = {"plan": plan(), "path": "plan0", "top": "top0", "side": None, "occ": {}, "unknown": set()}
        with (
            patch.object(pull, "Link", return_value=link),
            patch.object(pull, "look", return_value=("top", "side")),
            patch.object(pull, "identify", side_effect=lambda *a, **k: plan()),
            patch.object(pull, "screen_show"),
            patch.object(pull, "save_occ"),
            patch.object(pull, "show_item", side_effect=lambda rec, slot, b, shot, he: shown.append((slot, b["label"]))),
            patch.object(pull, "write_hint"),
            patch.object(grab, "plan_grasps", side_effect=plan_grasps),
            patch.object(grab.subprocess, "run", Mock()),
            patch.object(grab.time, "time", side_effect=lambda: link.clock),
            redirect_stdout(out),
        ):
            got, reason = pull.one_match(env, s0, link.clock)
        return link, shown, got, reason, out.getvalue()

    def test_sorts_every_block_and_shows_each_before_the_next(self):
        link, shown, got, reason, _ = self.play([block("红", 40.0, 60.0, slot=1), block("绿", 80.0, 110.0, slot=2)])
        self.assertEqual((got, shown), (2, [(1, "红"), (2, "绿")]))
        self.assertEqual(link.boxed, ["红", "绿"])
        self.assertIn("没有能夹的", reason)
        self.assertEqual([c for c in link.sent if c.startswith("BOX")], ["BOX 1", "BOX 2", "BOX 0"])

    def test_missed_block_is_not_recorded_and_others_still_go(self):
        link, shown, got, reason, text = self.play(
            [block("滑", 40.0, 60.0, slot=1), block("绿", 80.0, 110.0, slot=2)], slippery={"滑"})
        self.assertEqual((got, shown), (1, [(2, "绿")]))
        self.assertIn("没夹走 2 次", text)
        self.assertIn("时间到", reason)

    def test_block_that_will_not_drag_is_skipped_and_others_still_go(self):
        _, shown, got, _, text = self.play(
            [block("卡", 40.0, 60.0, slot=1), block("绿", 80.0, 110.0, slot=2)], drags={"卡"}, frozen={"卡"})
        self.assertEqual((got, shown), (1, [(2, "绿")]))
        self.assertLess(text.index("没拖动 2 次"), text.index("进了第 2 格"))

    def test_short_drag_that_worked_is_not_counted_as_a_miss(self):
        link, shown, got, _, text = self.play([block("拖", 40.0, 60.0, slot=1)], drags={"拖"})
        self.assertEqual((got, shown), (1, [(1, "拖")]))
        self.assertNotIn("没拖动", text)
        self.assertIn("MOVE 40.0 66.0 39.0", link.sent)

    def test_stuck_lift_ends_the_match_without_moving_again(self):
        link, shown, got, reason, _ = self.play([block("红", 40.0, 60.0)], stuck={"红"})
        self.assertEqual((got, shown), (0, []))
        self.assertIn("STOP", reason)
        self.assertFalse([c for c in link.sent[link.sent.index("STOP"):] if c.startswith("MOVE")])


if __name__ == "__main__":
    unittest.main()
