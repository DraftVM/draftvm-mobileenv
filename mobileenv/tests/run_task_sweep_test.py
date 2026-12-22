"""run_task_sweep.py on the fixture repository: base 0.0 and gold 1.0 on both platforms into a bundle that loads, and a
sweep stopped part way, by SIGTERM or anything else, still leaves a bundle that loads."""

from __future__ import annotations

import collections
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rlfixtures
import run_task_sweep as rts
import verifier as vf
from trajectory_exporter import read_bundle, stop_on_sigterm


class SweepTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.r = rlfixtures.TaskRepo()
        cls.r.write_task("01-both-calc-mul")  # iOS graded from an xcresult, Android from JUnit XML

    @classmethod
    def tearDownClass(cls) -> None:
        cls.r.close()

    def setUp(self) -> None:
        self.out = Path(tempfile.mkdtemp(prefix="rl-sweep-")) / "b"
        self.addCleanup(shutil.rmtree, self.out.parent, True)

    def sweep(self, *more: str) -> int:
        h = self.r.host()
        return rts.main(["--tasks-root", str(self.r.tasks), "--out", str(self.out), "--repeats", "1",
                         "--throughput", "1", "--work-root", str(self.r.work), "--host-id", "test-host",
                         "--ios-destination", h.ios_destination, "--env", f"PATH={h.env['PATH']}", *more])

    def test_a_sweep_that_checked_nothing_fails(self) -> None:
        self.assertEqual(self.sweep("--skip-coding"), 1)  # no coding and no interactive episode proves nothing
        self.assertFalse(json.loads((self.out / "summary.json").read_text())["validation_ok"])

    def test_the_prepare_holds_the_slot_lock(self) -> None:
        # a server on the same work root grades on the slot the prepare rebuilds
        held: list[bool] = []
        real = vf.Workspace.prepare

        def prepare(ws, *a, **kw):
            lock = ws.dir.with_name(ws.dir.name + ".lock")
            fd = os.open(lock, os.O_RDONLY) if lock.exists() else -1
            try:
                if fd >= 0:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held.append(False)
            except BlockingIOError:
                held.append(True)
            finally:
                if fd >= 0:
                    os.close(fd)
            return real(ws, *a, **kw)

        with mock.patch.object(vf.Workspace, "prepare", prepare):
            self.assertEqual(self.sweep("--platform", "android"), 0)
        self.assertEqual(set(held), {True})  # the sweep's own call, then each episode's

    def test_a_failed_prepare_is_stored_redacted(self) -> None:
        # its reason names the slot's folder under the work root, often in the home folder
        def prepare(ws, *a, **kw):
            raise vf.InfraError(f"git clone failed in {Path.home()}/work/slot0")

        with mock.patch.object(vf.Workspace, "prepare", prepare):
            self.assertEqual(self.sweep("--platform", "android"), 1)
        text = (self.out / "validation.json").read_text()
        self.assertNotIn(str(Path.home()), text)
        self.assertIn("~/work/slot0", text)

    def test_a_sweep_proves_base_and_gold_on_both_platforms(self) -> None:
        self.assertEqual(self.sweep(), 0)
        out = self.out
        checks = json.loads((out / "validation.json").read_text())
        self.assertEqual(sorted((c["platform"], c["policy"], c["reward"]) for c in checks),
                         [("android", "base", 0.0), ("android", "gold", 1.0), ("android", "gold", 1.0),
                          ("ios", "base", 0.0), ("ios", "gold", 1.0), ("ios", "gold", 1.0)])
        episodes, rows = read_bundle(out)
        self.assertEqual(len(episodes), 6)
        self.assertEqual(len(rows), 6)
        summary = json.loads((out / "summary.json").read_text())
        for p in ("ios", "android"):
            self.assertEqual(summary["by_platform"][p]["determinism_rate"], 1.0)  # gold twice, the same reward
        self.assertTrue(summary["validation_ok"])

    def test_a_sweep_stopped_part_way_leaves_a_bundle_that_loads(self) -> None:
        real = vf.verify_coding_episode
        calls: list[int] = []

        def stop_on_the_second(*a, **kw):
            if calls:
                raise KeyboardInterrupt("signal 15")  # what stop_on_sigterm raises
            calls.append(1)
            return real(*a, **kw)
        vf.verify_coding_episode = stop_on_the_second
        self.addCleanup(setattr, vf, "verify_coding_episode", real)
        with self.assertRaises(KeyboardInterrupt):
            self.sweep()
        self.assertTrue(json.loads((self.out / "summary.json").read_text())["interrupted"])
        episodes, rows = read_bundle(self.out)  # the Parquet has its footer
        self.assertEqual(len(episodes), 1)


class SigtermTest(unittest.TestCase):
    def setUp(self) -> None:
        for s in (signal.SIGTERM, signal.SIGHUP):
            self.addCleanup(signal.signal, s, signal.getsignal(s))
            signal.signal(s, lambda *_: None)  # so a stop_on_sigterm that installs nothing fails, not kills

    def test_a_kill_and_a_closed_terminal_raise_keyboard_interrupt_once(self) -> None:
        for first, second in ((signal.SIGTERM, signal.SIGHUP), (signal.SIGHUP, signal.SIGTERM)):
            with self.subTest(first.name):
                stop_on_sigterm()
                with self.assertRaises(KeyboardInterrupt):
                    os.kill(os.getpid(), first)
                    for _ in range(100):  # the handler runs at the next bytecode; bounded, never a fixed sleep's verdict
                        time.sleep(0.05)
                for again in (first, second):  # the caller's finally is running: neither cuts it short
                    os.kill(os.getpid(), again)
                    time.sleep(0.05)

    def test_nohup_keeps_a_run_going_past_its_terminal(self) -> None:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        stop_on_sigterm()
        self.assertEqual(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)


class InteractiveTest(unittest.TestCase):
    """--interactive against the mock API: each episode a reset and its scripted steps, recorded as the rows of one
    episode; a call the API refuses ends its episode as infra and fails the run."""

    def setUp(self) -> None:
        self.m = rlfixtures.MockDraftVM()
        self.addCleanup(self.m.close)
        self.out = Path(tempfile.mkdtemp(prefix="rl-interactive-")) / "b"
        self.addCleanup(shutil.rmtree, self.out.parent, True)

    def sweep(self) -> int:
        with mock.patch.dict(os.environ, {"DRAFTVM_API_URL": self.m.url, "DRAFTVM_API_TOKEN": "dvm_key"}):
            return rts.main(["--skip-coding", "--interactive", "2", "--interactive-steps", "3", "--api-device",
                             '{"type": "iPhone 17 Pro", "runtime": "iOS 27.0"}', "--bundle-id", "com.example",
                             "--out", str(self.out), "--host-id", "test-host",
                             "--work-root", str(self.out.parent / "work")])

    def test_each_episode_records_its_scripted_steps(self) -> None:
        self.assertEqual(self.sweep(), 0)
        episodes, rows = read_bundle(self.out)
        self.assertEqual([(e["episode_kind"], e["steps"], e["infra_error"]) for e in episodes],
                         [("interactive", 3, False)] * 2)
        self.assertEqual([r["action_type"] for r in rows], [name for name, _ in rts.SCRIPT[:3]] * 2)
        launches = [q for q in self.m.requests if q["key"].endswith("/actions")
                    and [x["action"] for x in q["body"]["steps"]] == ["launch"]]
        self.assertEqual(len(launches), 2)  # each episode starts in the app: the first reset launches it too

    def test_a_failed_reset_or_step_is_stored_redacted(self) -> None:
        for method in ("reset", "step"):
            with self.subTest(method):
                shutil.rmtree(self.out, True)
                with mock.patch.object(rts.MobileEnv, method, side_effect=OSError(f"no socket at {Path.home()}/dv.sock")):
                    self.assertEqual(self.sweep(), 1)
                _, rows = read_bundle(self.out)
                self.assertEqual(json.loads(rows[0]["reward_components_json"]), {"error": "no socket at ~/dv.sock"})

    def test_a_refused_step_is_an_infra_episode_and_fails_the_run(self) -> None:
        self.m.plan["POST /v1/sessions/ses_1/actions"] = [(500, {"error": "capture"}, {})]
        self.assertEqual(self.sweep(), 1)
        episodes, _ = read_bundle(self.out)
        self.assertEqual([(e["steps"], e["infra_error"]) for e in episodes], [(1, True), (3, False)])
        self.assertFalse(json.loads((self.out / "summary.json").read_text())["validation_ok"])  # as the exit code says

    def test_a_device_replaced_mid_episode_ends_it_as_infrastructure(self) -> None:
        # through the API: the platform rebuilt the device under the policy, so the episode is the host's, not data
        obs = self.m.observation()
        self.m.plan["POST /v1/sessions/ses_1/actions"] = [
            (200, {"steps": [], "observation": obs}, {}),  # the reset's observation
            (200, {"steps": [{"action": "swipe", "ok": True}], "observation": obs}, {}),
            (200, {"steps": [{"action": "tap", "ok": True}], "observation": obs, "replaced": {"reason": "mac_lost"}}, {})]
        with mock.patch.dict(os.environ, {"DRAFTVM_API_URL": self.m.url, "DRAFTVM_API_TOKEN": "dvm_key"}):
            code = rts.main(["--skip-coding", "--interactive", "1", "--interactive-steps", "3", "--api-device",
                             '{"type": "iPhone 17 Pro", "runtime": "iOS 27.0"}', "--out", str(self.out),
                             "--host-id", "test-host", "--work-root", str(self.out.parent / "work")])
        self.assertEqual(code, 1)
        episodes, rows = read_bundle(self.out)
        self.assertEqual([(e["steps"], e["infra_error"]) for e in episodes], [(2, True)])
        self.assertEqual([r["infra_error"] for r in rows], [False, True])

if __name__ == "__main__":
    unittest.main()
