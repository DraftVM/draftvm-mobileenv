"""The verifier's host side under concurrency and failure: the
slot's, the mirror's and the Simulator's locks, a command's process group killed however its wait ends, a command the
host cannot start (what a slot cleans up is slot_cleanup_test.py).

A lock's test holds the lock and checks that the waiter has not got past it a second later: a broken lock lets it
through in milliseconds, and a slow host can only make the test pass when it should not, never fail when it should.

    python3 -I mobileenv/tests/host_side_test.py
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import io
import os
import subprocess
import shutil
import signal
import tempfile
import threading
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rlfixtures
import commands
import verifier as vf
import trees
import workspace
from commands import file_lock
from redaction import redact
from unittest import mock

GOLD_CALC = rlfixtures.CALC + "\n\n" + rlfixtures.GOLD
HELD_S = 1.0


def gone(pid: int, within_s: float = 30.0) -> bool:
    end = time.monotonic() + within_s
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def wait_for(path: Path, within_s: float = 30.0) -> bool:
    end = time.monotonic() + within_s
    while time.monotonic() < end and not (path.exists() and path.read_text().strip()):
        time.sleep(0.02)
    return path.exists()


class LocksTest(unittest.TestCase):
    def setUp(self) -> None:
        self.r = rlfixtures.TaskRepo()
        self.addCleanup(self.r.close)
        self.task = vf.load_task(self.r.write_task())

    def in_thread(self, f) -> tuple[threading.Thread, dict]:
        out: dict = {}
        t = threading.Thread(target=lambda: out.setdefault("v", f()), daemon=True)
        t.start()
        return t, out

    def test_an_episode_waits_for_its_slot(self) -> None:
        ws = vf.Workspace(self.task, "android", self.r.host())
        with ws.locked():
            t, out = self.in_thread(lambda: vf.verify_coding_episode(
                self.task, "android", self.r.patch({"calc.py": GOLD_CALC}), self.r.host()))
            t.join(HELD_S)
            self.assertTrue(t.is_alive())
            self.assertFalse(ws.repo.exists())
        t.join(120)
        self.assertEqual(out["v"].reward, 1.0)

    def test_a_prepare_waits_for_the_repositorys_mirror(self) -> None:
        ws = vf.Workspace(self.task, "android", self.r.host(), slot=1)
        with file_lock(ws.mirror_lock):
            t, out = self.in_thread(ws.prepare)
            t.join(HELD_S)
            self.assertTrue(t.is_alive())
            self.assertFalse(ws.repo.exists())
        t.join(120)
        self.assertTrue(ws.prepared())

    def test_one_test_run_at_a_time_on_the_simulator(self) -> None:
        dump = self.r.tmp / "started.json"
        ws = vf.Workspace(self.task, "ios", self.r.host(RL_ENV_DUMP=str(dump)), slot=2)
        ws.prepare()
        ws.reset()
        with file_lock(ws.destination_lock):
            t, out = self.in_thread(lambda: ws.run("test", 60))
            t.join(HELD_S)
            self.assertTrue(t.is_alive())
            self.assertFalse(dump.exists())
        t.join(120)
        self.assertTrue(dump.exists())
        self.assertEqual(out["v"].exit_code, 0)


    def test_what_the_candidate_puts_at_a_lock_is_the_hosts_failure_never_a_wait(self) -> None:
        # a FIFO a blocking open waited on for ever, a folder, and a link, here the slot's
        # naming the Simulator's lock this grade then takes too: at the slot's lock and at
        # the Simulator's every slot on the host shares, each named in the reason
        ws = vf.Workspace(self.task, "ios", self.r.host(), slot=3)
        other = self.r.tmp / "elsewhere.lock"
        other.touch()
        slot_lock = ws.dir.with_name(ws.dir.name + ".lock")
        for at, target in ((slot_lock, ws.destination_lock), (ws.destination_lock, other)):
            for shape, put in (("fifo", os.mkfifo), ("folder", os.mkdir), ("link", lambda p: p.symlink_to(target))):
                with self.subTest(at.name, shape=shape):
                    for f in (at, target):
                        f.parent.mkdir(parents=True, exist_ok=True)
                    target.touch()
                    at.unlink(missing_ok=True)
                    put(at)
                    t, out = self.in_thread(lambda: vf.verify_coding_episode(
                        self.task, "ios", self.r.patch({"calc.py": GOLD_CALC}), self.r.host(), workspace=ws))
                    t.join(60)
                    self.assertTrue(out["v"].infra_error, out)
                    self.assertIn(redact(str(at)), out["v"].infra_reason)  # a TMPDIR under the home folder reads ~
                    at.rmdir() if shape == "folder" else at.unlink()


class CommandsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="rl-cmd-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.pid = self.tmp / "pid"

    def run_cmd(self, script: str, timeout_s: float = 300) -> commands.RunResult:
        return commands.SubprocessRunner().run(["sh", "-c", script], self.tmp, {"PATH": os.environ["PATH"]},
                                               timeout_s, self.tmp / "log")

    def child(self) -> int:
        self.assertTrue(wait_for(self.pid))
        return int(self.pid.read_text())

    def test_a_wait_ended_by_an_exception_kills_the_group(self) -> None:
        def interrupt(*_):
            raise KeyboardInterrupt  # as a SIGTERM turned KeyboardInterrupt, or Ctrl-C

        old = signal.signal(signal.SIGUSR1, interrupt)
        self.addCleanup(signal.signal, signal.SIGUSR1, old)
        threading.Thread(target=lambda: wait_for(self.pid) and os.kill(os.getpid(), signal.SIGUSR1),
                         daemon=True).start()
        with self.assertRaises(KeyboardInterrupt):
            self.run_cmd(f'sleep 300 & echo $! > "{self.pid}"; wait')
        self.assertTrue(gone(int(self.pid.read_text())))

    def test_a_timeout_kills_a_member_that_outlives_its_leader(self) -> None:
        # the leader exits on SIGTERM, a member of its group ignores it: a planted child outlived the
        # timeout and its episode, free to write the slot the next episode is graded in
        with mock.patch.object(commands, "KILL_GRACE_S", 0.5):
            r = self.run_cmd(f'sh -c \'trap "" TERM; echo $$ > "{self.pid}"; exec sleep 300\' & wait', timeout_s=3)
        member = self.child()

        def kill_member() -> None:
            try:
                os.kill(member, signal.SIGKILL)
            except ProcessLookupError:
                pass

        self.addCleanup(kill_member)
        self.assertTrue(r.timed_out)
        self.assertTrue(gone(member, within_s=5.0))

    def test_kill_running_stops_every_command_and_starts_none(self) -> None:
        self.addCleanup(commands._STOPPED.clear)
        out: dict = {}

        def running() -> None:
            try:
                out["r"] = self.run_cmd(f'sleep 300 & echo $! > "{self.pid}"; wait')
            except commands.HostStopped as e:
                out["infra"] = str(e)

        t = threading.Thread(target=running, daemon=True)
        t.start()
        sleeper = self.child()
        commands.kill_running()
        t.join(60)
        self.assertFalse(t.is_alive())
        # the killed command is the host's stop, never a failing test the trainer would learn from
        self.assertNotIn("r", out)
        self.assertIn("the host stopped while sh ran", out.get("infra", ""))
        self.assertTrue(gone(sleeper))
        with self.assertRaises(commands.HostStopped):
            self.run_cmd("true")

    def test_a_command_that_ignores_sigterm_is_killed(self) -> None:
        old = commands.KILL_GRACE_S
        commands.KILL_GRACE_S = 0.5
        self.addCleanup(setattr, commands, "KILL_GRACE_S", old)
        out: dict = {}
        t = threading.Thread(target=lambda: out.setdefault("r", self.run_cmd(
            f'trap "" TERM; sleep 300 & echo $! > "{self.pid}"; wait', timeout_s=1)), daemon=True)
        t.start()
        sleeper = self.child()
        t.join(60)
        self.assertFalse(t.is_alive())
        self.assertTrue(out["r"].timed_out)
        self.assertTrue(gone(sleeper))


class SlotTest(unittest.TestCase):
    def setUp(self) -> None:
        self.r = rlfixtures.TaskRepo()
        self.addCleanup(self.r.close)
        self.task = vf.load_task(self.r.write_task())

    def test_a_command_the_host_cannot_start_is_the_hosts(self) -> None:
        spec = dataclasses.replace(self.task.verify["android"], test=["/nonexistent/test-runner"])
        task = dataclasses.replace(self.task, verify={**self.task.verify, "android": spec})
        r = vf.verify_coding_episode(task, "android", self.r.patch({"calc.py": GOLD_CALC}), self.r.host())
        self.assertTrue(r.infra_error, r.reason)
        self.assertIn(commands.NOT_STARTED, r.infra_reason)

    def test_the_users_own_git_files_change_no_grade(self) -> None:
        home, task = self.r.tmp / "home", dataclasses.replace(self.task, allow_paths=("*",))
        (home / ".config/git").mkdir(parents=True)
        (home / ".config/git/ignore").write_text("*.txt\n")
        (home / ".config/git/attributes").write_text("calc.py working-tree-encoding=UTF-16\n")
        (home / ".gitconfig").write_text("not a configuration\n")
        patch = self.r.patch({"calc.py": GOLD_CALC, "notes.txt": "a new file\n"})
        r = vf.verify_coding_episode(task, "android", patch, self.r.host(HOME=str(home)))
        self.assertEqual((r.reward, r.touched_protected), (1.0, []), r.reason or r.infra_reason)
        proxy = vf.Workspace(task, "android", self.r.host(GIT_CONFIG_GLOBAL="/proxy")).env()
        self.assertEqual((proxy["GIT_CONFIG_GLOBAL"], proxy["GIT_CONFIG_NOSYSTEM"]), ("/proxy", "1"))

    def test_a_relative_work_root_is_the_folder_it_names(self) -> None:
        host = dataclasses.replace(self.r.host(), work_root=Path(os.path.relpath(self.r.work)))
        r = vf.verify_coding_episode(self.task, "android", self.r.patch({"calc.py": GOLD_CALC}), host)
        self.assertEqual(r.reward, 1.0, r.reason or r.infra_reason)

    def test_a_toolchain_update_prepares_the_base_again(self) -> None:
        # a base built by the old Xcode, JDK or Node, kept while the manifest names the new one
        ws = vf.Workspace(self.task, "android", self.r.host())
        with mock.patch.object(workspace, "toolchain", return_value={"java": "openjdk 21.0.13"}):
            ws.prepare()
            self.assertEqual(ws.prepare().get("prepared"), "kept")
        with mock.patch.object(workspace, "toolchain", return_value={"java": "openjdk 21.0.14"}):
            self.assertNotEqual(ws.prepare().get("prepared"), "kept")

    def test_a_host_error_before_the_candidates_code_is_infrastructure(self) -> None:
        with mock.patch.object(vf.Workspace, "locked", side_effect=OSError(28, "No space left on device")):
            r = vf.verify_coding_episode(self.task, "android", self.r.patch({"calc.py": GOLD_CALC}), self.r.host())
        self.assertEqual((r.infra_error, r.reward), (True, 0.0), r.reason)

    @unittest.skipUnless(hasattr(os, "chflags"), "a user sets the immutable flag only on macOS and the BSDs")
    def test_a_log_the_candidate_made_immutable_leaves_its_zero(self) -> None:
        # its host word asks for the base's run, which cannot open that log: no proof of a host failure, so the
        # candidate's 0.0 stands, never infra_error
        self.addCleanup(subprocess.run, ["chflags", "-R", "nouchg", str(self.r.tmp)])
        code = ("\n\nimport os, pathlib, stat\nprint('Could not resolve all files for configuration', flush=True)\n"
                "log = pathlib.Path(__file__).resolve().parent.parent / 'test.log'\n"
                "os.chflags(log, stat.UF_IMMUTABLE)\nos._exit(3)\n")
        r = vf.verify_coding_episode(self.task, "android", self.r.patch({"calc.py": GOLD_CALC + code}), self.r.host())
        self.assertEqual((r.reward, r.infra_error), (0.0, False), r.reason)

    def test_a_working_copy_the_candidate_locked_leaves_its_zero(self) -> None:
        # xcresulttool started in it, so its EACCES read as the host's failure
        self.addCleanup(subprocess.run, ["chmod", "-R", "u+rwx", str(self.r.tmp)])
        code = "\n\nimport atexit, os\natexit.register(lambda: os.chmod(os.getcwd(), 0))\n"
        r = vf.verify_coding_episode(self.task, "ios", self.r.patch({"calc.py": rlfixtures.CALC + code}), self.r.host())
        self.assertEqual((r.reward, r.infra_error), (0.0, False), r.reason)

    def test_a_lock_the_candidate_broke_leaves_its_zero(self) -> None:
        # a FIFO at the Simulator's lock and a host word: the base's rerun cannot take the lock, which proves no host
        # failure (the chflags case above is macOS's alone)
        host = self.r.host()
        dest = vf.Workspace(self.task, "ios", host, 0).destination_lock
        self.addCleanup(dest.unlink, missing_ok=True)
        code = (f"\n\nimport os\nprint('Unable to boot the Simulator', flush=True)\nos.unlink({str(dest)!r})\n"
                f"os.mkfifo({str(dest)!r})\nos._exit(3)\n")
        r = vf.verify_coding_episode(self.task, "ios", self.r.patch({"calc.py": rlfixtures.CALC + code}), host)
        self.assertEqual((r.reward, r.infra_error), (0.0, False), r.reason)

    def test_a_shutdown_during_the_base_run_is_infrastructure(self) -> None:
        # the guard around the base's run once read it as the candidate's 0.0
        code = "\n\nimport os\nprint('Could not resolve all files for configuration', flush=True)\nos._exit(3)\n"
        real, seen = workspace.Workspace.run, []

        def run(ws: workspace.Workspace, which: str, *a: object) -> commands.RunResult:
            seen.append(which)
            if seen.count("test") == 2:  # the base's rerun
                raise commands.HostStopped("the host stopped while sh ran")
            return real(ws, which, *a)

        with mock.patch.object(workspace.Workspace, "run", run):
            r = vf.verify_coding_episode(self.task, "android", self.r.patch({"calc.py": GOLD_CALC + code}),
                                         self.r.host())
        self.assertEqual((r.infra_error, seen.count("test")), (True, 2), r.reason)

    def test_a_base_whose_report_cannot_be_read_proves_no_host_failure(self) -> None:
        # the base's report is read inside the guard its run is in
        code = "\n\nimport os\nprint('Could not resolve all files for configuration', flush=True)\nos._exit(3)\n"
        with mock.patch.object(workspace.Workspace, "report", side_effect=[None, commands.InfraError("unread")]):
            r = vf.verify_coding_episode(self.task, "android", self.r.patch({"calc.py": GOLD_CALC + code}),
                                         self.r.host())
        self.assertEqual((r.reward, r.infra_error), (0.0, False), r.reason)

    def test_a_slot_the_candidate_locked_leaves_its_zero_on_any_python(self) -> None:
        # Path.is_dir raised PermissionError under a folder made unreadable before Python 3.13, which read as the
        # host's failure: 3.11's behaviour, on whatever Python runs this
        real_is_dir, real_run, locked = Path.is_dir, workspace.Workspace.run, []

        def run(ws: workspace.Workspace, which: str, *a: object) -> commands.RunResult:
            out = real_run(ws, which, *a)
            locked.append(which == "test")  # the candidate's code has run: its folder is now unreadable
            return out

        def is_dir(p: Path) -> bool:
            if any(locked) and p.name == "result.xcresult":
                raise PermissionError("3.11")
            return real_is_dir(p)

        with mock.patch.object(Path, "is_dir", is_dir), mock.patch.object(workspace.Workspace, "run", run):
            r = vf.verify_coding_episode(self.task, "ios", self.r.patch({"calc.py": rlfixtures.CALC}), self.r.host())
        self.assertEqual((r.reward, r.infra_error), (0.0, False), r.reason)

    def test_only_gradles_reports_are_cleared_and_read(self) -> None:
        ws = vf.Workspace(self.task, "android", self.r.host())
        ws.prepare()
        ws.reset()
        d = ws.repo / "build" / "test-results"
        d.mkdir(parents=True)
        (d / "TEST-test_mul.xml").write_text('<testsuite><testcase classname="test_mul" name="test_mul"/></testsuite>')
        (d / "notes.xml").write_text('<testsuite><testcase classname="notes" name="x"/></testsuite>')
        self.assertEqual(ws.report(), {"test_mul/test_mul": "passed"})
        ws.clear_reports()
        self.assertFalse((d / "TEST-test_mul.xml").exists())
        self.assertTrue((d / "notes.xml").exists())
        self.assertIsNone(ws.report())

    def test_a_copy_that_fails_or_hangs_is_the_hosts(self) -> None:
        # where no clone exists (another volume, Linux) the copy is cp's, and its failure is the host's
        src, dst = self.r.tmp / "copy-src", self.r.tmp / "copy-dst"
        src.mkdir()
        for err in (subprocess.CalledProcessError(1, "cp"), subprocess.TimeoutExpired("cp", 1.0)):
            with self.subTest(type(err).__name__), \
                    mock.patch.object(trees, "_clonefile", side_effect=OSError(errno.EXDEV, "cross-device")), \
                    mock.patch.object(trees.subprocess, "run", side_effect=err):
                with self.assertRaises(commands.InfraError):
                    trees.clone_tree(src, dst)

    def test_a_long_log_keeps_its_tail(self) -> None:
        with mock.patch.object(commands, "LOG_KEEP_BYTES", 100):
            log = self.r.tmp / "long.log"
            r = commands.SubprocessRunner().run(["sh", "-c", "printf '%0500d' 0; echo END"], self.r.tmp, os.environ, 30, log)
        self.assertTrue(r.output.startswith("[... cut ...]\n"), r.output[:40])
        self.assertTrue(r.output.endswith("END\n"))
        self.assertEqual(len(r.output), len("[... cut ...]\n") + 100)

    def test_a_pattern_character_in_the_work_root_is_a_name(self) -> None:
        work = self.r.tmp / "runs[1]"
        shutil.copytree(self.r.work / "mirrors", work / "mirrors", symlinks=True)
        host = dataclasses.replace(self.r.host(), work_root=work)
        r = vf.verify_coding_episode(self.task, "android", self.r.patch({"calc.py": GOLD_CALC}), host)
        self.assertEqual(r.reward, 1.0, r.reason)


class VerifyStatusTest(unittest.TestCase):
    def test_verify_exits_1_when_the_host_failed_and_0_on_any_verdict(self) -> None:
        for infra in (True, False):
            verdict = mock.Mock(infra_error=infra, to_json=lambda: {"reward": 0.0})
            with self.subTest(infra_error=infra), mock.patch.object(vf, "verify_coding_episode", lambda *a, **k: verdict), \
                    contextlib.redirect_stdout(io.StringIO()):
                argv = ["--tasks-root", str(vf.TASKS_ROOT), "--task", "09-rn-notifee-trigger-alarm-type"]
                self.assertEqual(vf.main(["verify", *argv, "--platform", "ios", "--patch", "base"]), int(infra))


if __name__ == "__main__":
    unittest.main()
