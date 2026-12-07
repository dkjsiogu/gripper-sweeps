"""The standby screen refreshes without running the motion planner."""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import redirect_stdout
import io
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pull_run as pull


class PullStandbyTest(unittest.TestCase):
    def test_refresh_without_motion_planning_and_handoff_newest_frame(self):
        env = SimpleNamespace(he=None, hm=None, park=None, ctx={"tray": None})
        observations = [
            {"plan": {"blocks": [{"label": label}], "score": 2}, "top": label}
            for label in ("red", "green", "blue")
        ]

        with TemporaryDirectory() as folder:
            run = Path(folder)
            frames = iter(observations)

            def submit(*_):
                frame = next(frames)
                if frame is observations[-1]:
                    (run / "go").touch()
                future = Future()
                future.set_result(frame)
                return future

            observer = Mock()
            observer.submit.side_effect = submit
            with (
                patch.object(pull, "RUN", run),
                patch.object(pull, "take_active", return_value=True),
                patch.object(pull, "set_phase"),
                patch.object(pull, "PanelButtons", return_value=Mock(poll=Mock(return_value=0))),
                patch.object(pull, "pick_best", return_value=([], [])) as motion,
                patch.object(pull, "screen_show") as show,
                patch.object(pull.time, "sleep"),
                redirect_stdout(io.StringIO()),
            ):
                newest = pull.wait_start(env, observer)
                self.assertIs(newest(), observations[-1])
            motion.assert_not_called()
            self.assertEqual(show.call_args_list, [
                call(frame["plan"], frame["top"], he=None, vote=True) for frame in observations[:2]
            ])
            self.assertFalse((run / "go").exists())

    def test_fault_on_start_only_reads_status(self):
        env = SimpleNamespace(log=None)
        newest = Mock()
        link = Mock()
        link.stat.return_value = {"state": "ERROR", "ERR": 5.0}
        with (
            patch.object(pull, "Link", return_value=link),
            patch.object(pull, "write_hint") as hint,
            redirect_stdout(io.StringIO()),
        ):
            count, reason = pull.one_match(env, newest, time.time())

        self.assertEqual(count, 0)
        self.assertIn("1 号格", reason)
        self.assertIn(reason, hint.call_args.args[0])
        self.assertEqual(link.mock_calls, [call.stat(), call.close()])
        newest.assert_not_called()

    def test_start_calibrates_once_and_sorts_fresh_frame(self):
        env = SimpleNamespace(log=None, pool=None, side_cam=object())
        for state in ({"state": "WAIT"}, {"state": "ERROR", "ERR": 6.0}):
            with self.subTest(state=state):
                link = Mock()
                link.stat.return_value = state
                link.calib.return_value = {"state": "READY"}
                fresh = {"plan": {"blocks": []}}
                newest = Mock(return_value=fresh)
                with (
                    patch.object(pull, "Link", return_value=link),
                    patch.object(pull, "look", return_value=("top", "side")),
                    patch.object(pull, "park_visible", return_value=True),
                    patch.object(pull, "run_match", return_value=(1, "完成", fresh["plan"])) as sort,
                    patch.object(pull, "park_and_release"),
                    patch.object(pull, "write_hint"),
                    redirect_stdout(io.StringIO()),
                ):
                    t0 = time.time()
                    self.assertEqual(pull.one_match(env, newest, t0), (1, "完成"))
                self.assertEqual(link.mock_calls, [call.stat(), call.calib(), call.close()])
                newest.assert_called_once_with(refresh=True)
                sort.assert_called_once_with(env, fresh, link, t0)

    def test_uncertain_park_never_calibrates(self):
        pull._CORNER_ASK["t"] = 0.0
        env = SimpleNamespace(log=None, pool=None, side_cam=None)
        link = Mock()
        link.stat.return_value = {"state": "ERROR", "ERR": 6.0}
        newest = Mock()
        with (
            patch.object(pull, "Link", return_value=link),
            patch.object(pull, "look", return_value=("top", "side")),
            patch.object(pull, "park_visible", return_value=False),
            patch.object(pull, "write_hint"),
            redirect_stdout(io.StringIO()),
        ):
            count, reason = pull.one_match(env, newest, time.time())
        self.assertEqual(count, 0)
        self.assertIn("没认出龙门在起点角", reason)
        self.assertEqual(link.mock_calls, [call.stat(), call.close()])
        newest.assert_not_called()

    def test_second_start_press_confirms_park(self):
        # 断电重启后双目认不出起点角: 推到起点角后 20 秒内再按一次开始 = 用户确认, 标定
        pull._CORNER_ASK["t"] = time.time() - 5.0
        env = SimpleNamespace(log=None, pool=None, side_cam=None)
        link = Mock()
        link.stat.return_value = {"state": "WAIT", "ERR": 0.0}
        link.calib.return_value = {"state": "ERROR", "ERR": 2.0}
        with (
            patch.object(pull, "Link", return_value=link),
            patch.object(pull, "look", return_value=("top", "side")),
            patch.object(pull, "park_visible", return_value=False),
            patch.object(pull, "write_hint"),
            redirect_stdout(io.StringIO()),
        ):
            count, _ = pull.one_match(env, Mock(), time.time())
        self.assertEqual(count, 0)
        self.assertIn(call.calib(), link.mock_calls)
        self.assertEqual(pull._CORNER_ASK["t"], 0.0)

    def test_calibration_handles_events_buffered_after_ack(self):
        host, controller = socket.socketpair()
        with host, controller, ThreadPoolExecutor(1) as pool:
            controller.settimeout(2.0)
            link = pull.Link.__new__(pull.Link)
            link.fd, link.buf, link.log, link.t0 = host.fileno(), b"", None, time.time()
            link.btn, link.reset_on_btn = 0, False

            def respond():
                self.assertEqual(controller.recv(128), b"CALIB\n")
                controller.sendall(b"OK CALIB\nEVT CALIB\nEVT READY\n")
                self.assertEqual(controller.recv(128), b"STAT\n")
                controller.sendall(b"STAT READY X=0 Y=0 Z=0\n")

            replies = pool.submit(respond)
            self.assertEqual(link.calib()["state"], "READY")
            replies.result(timeout=2.0)

    def test_panel_prioritizes_reset_and_consumes_press(self):
        for buttons, expected in ((1, pull.BTN_START), (2, pull.BTN_RESET), (3, pull.BTN_RESET)):
            with self.subTest(buttons=buttons):
                panel = pull.PanelButtons(SimpleNamespace(log=None))
                panel.link = Mock(btn=buttons)
                self.assertEqual(panel.poll(), expected)
                self.assertEqual(panel.poll(), 0)

    def test_controller_events_start_and_interrupt_for_reset(self):
        link = pull.Link.__new__(pull.Link)
        link.btn, link.reset_on_btn = 0, True
        link._check("EVT BTN START")
        self.assertEqual(link.btn, pull.BTN_START)
        with self.assertRaises(KeyboardInterrupt):
            link._check("EVT BTN RESET")
        self.assertEqual(link.btn & pull.BTN_RESET, 0)

    def test_status_button_field_interrupts_for_reset(self):
        link = pull.Link.__new__(pull.Link)
        link.btn, link.reset_on_btn = 0, True
        link.send = Mock(return_value="STAT READY BTN=2")
        with self.assertRaises(KeyboardInterrupt):
            link.stat()

    def test_fault_on_reset_clears_slots_and_only_sends_stop(self):
        env = SimpleNamespace(a=SimpleNamespace(dry_run=False), log=None)
        link = Mock()
        link.stat.return_value = {"state": "ERROR", "ERR": 5.0}
        with TemporaryDirectory() as folder:
            run = Path(folder)
            occ = run / "occ.json"
            occ.touch()
            with (
                patch.object(pull, "RUN", run),
                patch.object(pull, "OCC", occ),
                patch.object(pull, "Link", return_value=link),
                patch.object(pull.subprocess, "run") as clear_slots,
                patch.object(pull, "write_hint") as hint,
                redirect_stdout(io.StringIO()),
            ):
                pull.do_reset(env)
            self.assertFalse(occ.exists())

        self.assertEqual(clear_slots.call_args.args[0][-1], "clear")
        self.assertIn("1 号格", hint.call_args.args[0])
        self.assertEqual(link.mock_calls, [call.stat(), call.stop(), call.close()])
