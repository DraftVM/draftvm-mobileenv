"""harbor_draftvm: the environment's life against Harbor's contract, and the package importing nothing of DraftVM's
engine.

    python3 -I mobileenv/tests/harbor_draftvm_test.py
"""

from __future__ import annotations

import ast
import asyncio
import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import harborfixtures as hf
from harbor_draftvm import DraftVMEnvironment, environment
from harbor_draftvm.paths import TransferRefused

RL = Path(__file__).resolve().parent.parent
PACKAGE = RL / "harbor_draftvm"


class EnvironmentTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.r = hf.HarborRepo()
        self.addCleanup(self.r.close)
        self.r.write_task("05-calc", ("android",))
        self.r.export()
        self.slots = self.r.work_root / "harbor" / "slots" / "05-calc" / "android"

    def env(self, env: dict[str, str] | None = None, **options: str) -> DraftVMEnvironment:
        return self.r.environment("05-calc", env, **options)

    async def test_a_trial_lives_in_a_slot_and_leaves_its_prepared_base(self) -> None:
        async with hf.started(self.env()) as e:
            r = await e.exec("pwd; git rev-parse HEAD; git log --all --oneline | wc -l; ls -d /logs/* /tests")
            lines = r.stdout.split()
            root = self.slots / "slot0/trial"
            self.assertEqual(lines[:3], [str(self.slots / "slot0/repo"), self.r.commit, "1"])
            self.assertEqual(lines[3:], [str(root / p) for p in ("logs/agent", "logs/artifacts", "logs/user-agent",
                                                               "logs/verifier", "tests")])
            for logs in json.loads(hf.CONTRACT.read_text())["logs"]:
                self.assertEqual((await e.exec(f"echo x > {logs}/log")).return_code, 0, logs)
            r = await e.exec('echo "$WHERE"; echo bad >&2; exit 3', cwd="/logs/agent", env={"WHERE": "/logs/agent"})
            self.assertEqual((r.stdout, r.stderr, r.return_code), (f"{root}/logs/agent\n", "bad\n", 3))
            (self.r.tmp / "up.txt").write_text("up")
            await e.upload_file(self.r.tmp / "up.txt", "/tests/deep/up.txt")
            await e.download_file("/tests/deep/up.txt", self.r.tmp / "down" / "down.txt")
            self.assertEqual((self.r.tmp / "down" / "down.txt").read_text(), "up")
            await e.download_dir("/tests", self.r.tmp / "down")
            self.assertEqual((self.r.tmp / "down" / "deep" / "up.txt").read_text(), "up")
            await e.upload_dir(self.r.tmp / "down", "/solution")  # no verifier's: what is there stays
            self.assertEqual((await e.exec("cat /tests/deep/up.txt")).stdout, "up")
            await e.exec("mkdir ../dd")  # an iOS build's, as large as the working copy
        self.assertFalse(root.exists() or (self.slots / "slot0/repo").exists() or (self.slots / "slot0/dd").exists())
        trash = self.slots / "slot0/.repo.trash-dead"
        trash.mkdir()  # a delete that a reboot stopped
        marker = self.slots / "slot0/prepared.json"
        kept = marker.stat().st_mtime_ns
        async with hf.started(self.env()) as e:
            self.assertEqual((await e.exec("git diff HEAD; cat calc.py")).stdout, hf.rlfixtures.CALC)
            self.assertEqual(marker.stat().st_mtime_ns, kept)
            await hf.until(lambda: not trash.exists())  # its rm runs in the background
        async with hf.started(self.env(), force_build=True):
            self.assertNotEqual(marker.stat().st_mtime_ns, kept)

    async def test_a_link_in_place_of_the_slot_leads_no_later_trial_out(self) -> None:
        outside, slot = self.r.tmp / "mine", self.slots / "slot0"
        (outside / "repo").mkdir(parents=True)
        (outside / "repo" / "kept").write_text("kept")
        with self.assertRaises(TransferRefused):
            async with hf.started(self.env()) as e:
                self.assertEqual((await e.exec(f"mv {slot} {slot}.gone && ln -s {outside} {slot}", cwd="/logs")).return_code, 0)
        async with hf.started(self.env()) as e:
            self.assertEqual((await e.exec("cat calc.py")).stdout, hf.rlfixtures.CALC)
        self.assertFalse(slot.is_symlink())
        self.assertEqual([str(p.relative_to(outside)) for p in sorted(outside.rglob("*"))], ["repo", "repo/kept"])

    async def test_a_folder_with_a_link_is_no_upload_and_a_download_without_it(self) -> None:
        src, out = self.r.tmp / "from", self.r.tmp / "to"
        src.mkdir()
        (src / "real").write_text("real")
        async with hf.started(self.env()) as e:
            await e.upload_dir(src, "/logs/agent")
            await e.exec("ln -s /etc/hosts /logs/agent/link")
            with self.assertLogs(e.logger, "WARNING") as log:
                await e.download_dir("/logs/agent", out)
            self.assertEqual([p.name for p in out.iterdir()], ["real"])
            self.assertIn("'link'", log.output[0])
            (src / "link").symlink_to("/etc/hosts")
            with self.assertRaisesRegex(TransferRefused, "link"):
                await e.upload_dir(src, "/logs/agent")

    async def test_the_repositorys_later_history_is_not_in_the_working_copy(self) -> None:
        (self.r.repo / "calc.py").write_text("the fix\n")
        hf.rlfixtures.git("commit", "-qam", "the upstream fix", cwd=self.r.repo)
        fix = hf.rlfixtures.git("rev-parse", "HEAD", cwd=self.r.repo)
        hf.rlfixtures.git("fetch", "-q", cwd=self.r.work_root / "harbor/mirrors/example/calc.git")
        old = self.r.tmp / "gitconfig"  # v0 refuses a commit that is no branch's tip, as the pinned one now is
        old.write_text("[protocol]\n\tversion = 0\n")
        async with hf.started(self.env({"GIT_CONFIG_GLOBAL": str(old)})) as e:
            self.assertEqual((await e.exec("git log --all --format=%s")).stdout, "base\n")
            self.assertNotEqual((await e.exec(f"git cat-file -e {fix}")).return_code, 0)
            self.assertEqual((await e.exec("grep -rl mirrors .git")).stdout, "")  # nor where the fix is

    async def test_trials_at_once_hold_a_slot_each(self) -> None:
        async with hf.started(self.env()) as a, hf.started(self.env()) as b:
            self.assertEqual([x._held.folders.workdir[3] for x in (a, b)], ["slot0", "slot1"])
        async with hf.started(self.env()) as c:
            self.assertEqual(c._held.folders.workdir[3], "slot0")

    async def test_a_slot_is_its_orphans_until_they_end(self) -> None:
        # what a killed Harbor leaves: a process of the trial's, in a session of its own
        detach = "import subprocess, sys; print(subprocess.Popen(['sleep', '600'], start_new_session=True, " \
                 "close_fds=False, stdout=subprocess.DEVNULL).pid)"
        async with hf.started(self.env()) as e:
            orphan = int((await e.exec(f'{sys.executable} -c "{detach}"')).stdout)
        try:
            async with hf.started(self.env()) as e:
                self.assertEqual(e._held.folders.workdir[3], "slot1")
        finally:
            os.kill(orphan, signal.SIGKILL)
        await self.assert_ends(orphan)
        async with hf.started(self.env()) as e:
            self.assertEqual(e._held.folders.workdir[3], "slot0")

    async def test_a_command_that_unlocks_what_it_inherits_gives_its_slot_to_no_one(self) -> None:
        unlock = "import fcntl\nfor fd in range(3, 64):\n try: fcntl.flock(fd, fcntl.LOCK_UN)\n except OSError: pass"
        async with hf.started(self.env()) as a:
            self.assertEqual((await a.exec(f"{sys.executable} -c '{unlock}'")).return_code, 0)
            async with hf.started(self.env()) as b:
                self.assertEqual(b._held.folders.workdir[3], "slot1")
            lent = os.open(self.slots / "slot0.commands-lock", os.O_RDWR)
            self.addCleanup(os.close, lent)
            fcntl.flock(lent, fcntl.LOCK_EX | fcntl.LOCK_NB)  # raises unless the command did unlock it

    async def test_a_command_that_shuts_the_lock_it_inherits_stops_no_later_trial(self) -> None:
        if os.getuid() == 0:
            self.skipTest("root opens every file")
        shut = "import os\nfor fd in range(3, 64):\n try: os.fchmod(fd, 0)\n except OSError: pass"
        async with hf.started(self.env()) as e:
            await e.exec(f"{sys.executable} -c '{shut}'")
        self.assertEqual((self.slots / "slot0.commands-lock").stat().st_mode & 0o777, 0)
        async with hf.started(self.env()) as e:
            self.assertEqual(e._held.folders.workdir[3], "slot1")
        mine = self.r.tmp / "shut"
        mine.mkdir(mode=0o500)
        with self.assertRaises(PermissionError):  # a folder no slot can be made in is said, and no search without end
            environment._free_slot(mine)

    async def test_stop_without_delete_keeps_the_trial_and_frees_its_slot(self) -> None:
        e = self.env()
        await e.start(force_build=False)
        await e.exec("echo old > /logs/verifier/reward.txt")
        await e.stop(delete=False)
        await e.stop(delete=False)
        self.assertTrue((self.slots / "slot0/repo/calc.py").exists())
        with self.assertRaises(RuntimeError):
            await e.exec("true")
        async with hf.started(self.env()) as again:
            self.assertEqual(again._held.folders.workdir[3], "slot0")
            self.assertEqual((await again.exec("ls /logs/verifier")).stdout, "")

    async def test_a_failed_prepare_fails_the_start_and_frees_the_slot(self) -> None:
        mirrors = self.r.work_root / "harbor/mirrors"
        mirrors.rename(self.r.tmp / "gone")
        mirrors.write_text("a file")
        with self.assertRaisesRegex(RuntimeError, "prepare failed: .*'~/hw/harbor/mirrors"):  # no home folder named
            async with hf.started(self.env({"HOME": str(self.r.tmp.resolve())})):
                pass
        own, lent, number = environment._free_slot(self.slots)
        os.close(own), os.close(lent)
        self.assertEqual(number, 0)

    async def test_a_command_past_its_time_ends_with_everything_it_started(self) -> None:
        async with hf.started(self.env()) as e:
            for seconds in (1, 10, 100):  # longer only where a starved host's bash had not written the pid yet
                with self.assertRaisesRegex(RuntimeError, f"timed out after {seconds} seconds"):
                    await e.exec("sleep 300 & echo $! > /logs/agent/pid; wait", timeout_sec=seconds)
                if self.started(e):
                    break
            await self.assert_ends(self.pid(e))

    async def test_a_cancelled_command_ends_with_everything_it_started(self) -> None:
        async with hf.started(self.env()) as e:
            t = await self.begun(e, "sleep 300 & echo $! > /logs/agent/pid; wait")
            t.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t
            await self.assert_ends(self.pid(e))

    def test_reading_the_output_leaves_what_still_writes_it_its_place(self) -> None:
        with tempfile.TemporaryFile() as f:
            f.write(b"first\n")
            f.flush()
            os.lseek(f.fileno(), 3, os.SEEK_SET)  # not the end, where a read that moves it would leave it too
            self.assertEqual((environment._tail(f), os.lseek(f.fileno(), 0, os.SEEK_CUR)), ("first\n", 3))

    async def test_a_command_that_ignores_sigterm_is_killed(self) -> None:
        async with hf.started(self.env()) as e:
            with mock.patch.object(environment, "STOP_GRACE_S", 0.2):
                t = await self.begun(e, "trap '' TERM; echo $$ > /logs/agent/pid; exec sleep 300")
                await hf.cancelled(t)
            await self.assert_ends(self.pid(e))

    async def test_a_cancelled_transfer_is_over_before_its_slot_is_given_back(self) -> None:
        begun, go_on, over = threading.Event(), threading.Event(), []

        def copy(*_: Any) -> list[str]:
            begun.set()
            over.append(go_on.wait(120))
            return []

        async with hf.started(self.env()) as e:
            for transfer in (e.upload_file, e.upload_dir, e.download_file, e.download_dir):
                with mock.patch.multiple(environment, copy_file=copy, copy_tree=copy):
                    begun.clear(), go_on.clear(), over.clear()
                    t = asyncio.create_task(transfer(self.r.tmp / "x", "/tmp/x") if "up" in transfer.__name__ else
                                            transfer("/tmp/x", self.r.tmp / "x"))
                    await hf.until(begun.is_set)
                    t.cancel()
                    for _ in range(50):  # rounds of the loop: a transfer let go at its cancel is done in a few
                        await asyncio.sleep(0)
                    given_up = t.done()
                    go_on.set()
                    await hf.cancelled(t)
                    self.assertEqual((given_up, over), (False, [True]), transfer.__name__)

    async def begun(self, e: DraftVMEnvironment, command: str) -> asyncio.Task:
        e._held.folders.host("/logs/agent/pid").unlink(missing_ok=True)
        t = asyncio.create_task(e.exec(command))
        await hf.until(lambda: self.started(e))
        return t

    def started(self, e: DraftVMEnvironment) -> bool:
        pid = e._held.folders.host("/logs/agent/pid")
        return pid.exists() and pid.read_text().endswith("\n")

    def pid(self, e: DraftVMEnvironment) -> int:
        return int(e._held.folders.host("/logs/agent/pid").read_text())

    async def assert_ends(self, pid: int) -> None:
        def gone() -> bool:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            return False
        await hf.until(gone)  # an orphan's zombie is launchd's or init's to reap

    async def test_a_command_gets_the_hosts_tools_and_none_of_its_secrets(self) -> None:
        with mock.patch.dict(os.environ, {"SOME_API_TOKEN": "secret"}):
            async with hf.started(self.env({"JAVA_HOME": "/opt/java"})) as e:
                out = (await e.exec("env")).stdout
        self.assertIn("JAVA_HOME=/opt/java\n", out)
        self.assertNotIn("SOME_API_TOKEN", out)

    async def test_a_command_for_another_user_is_refused(self) -> None:
        async with hf.started(self.env()) as e:
            self.assertEqual((await e.exec("true", user="root")).return_code, 0)
            with self.assertRaisesRegex(ValueError, "user agent"):
                await e.exec("true", user="agent")

    async def test_a_long_output_keeps_its_tail(self) -> None:
        with mock.patch.object(environment, "OUTPUT_KEEP_BYTES", 4):
            async with hf.started(self.env()) as e:
                self.assertEqual((await e.exec("printf 123456")).stdout, "[... cut ...]\n3456")

    def test_a_folder_that_is_no_exported_task_is_refused(self) -> None:
        definition = self.r.exported / "05-calc/environment/draftvm.json"
        good = json.loads(definition.read_text())
        for bad in ({**good, "platform": "ios"}, {**good, "task": "../../05-calc/tests/nope"}, {}, []):
            definition.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "no task export_harbor_tasks.py wrote", msg=bad):
                self.env()
        definition.unlink()
        with self.assertRaisesRegex(ValueError, "no task export_harbor_tasks.py wrote"):
            self.env()

    def test_preflight_refuses_a_work_root_no_shell_takes_as_one_word(self) -> None:
        DraftVMEnvironment.preflight({"work_root": str(self.r.work_root)})
        with self.assertRaisesRegex(ValueError, "letters, digits"):
            DraftVMEnvironment.preflight({"work_root": "/tmp/my work"})
        with self.assertRaises(ValueError):
            DraftVMEnvironment.preflight({"workroot": "/tmp/w"})
        with mock.patch.object(environment.shutil, "which", lambda tool: None), self.assertRaises(SystemExit):
            DraftVMEnvironment.preflight({})


class ContractTest(unittest.TestCase):
    @unittest.skipUnless(hf.LIVE, "Harbor is not installed here")
    def test_the_harbor_loaded_has_the_recorded_contract(self) -> None:
        self.assertEqual(hf.describe(), json.loads(hf.CONTRACT.read_text()))

    def test_the_environment_meets_it(self) -> None:
        import inspect

        self.assertEqual(DraftVMEnvironment.__abstractmethods__, frozenset())
        methods = json.loads(hf.CONTRACT.read_text())["methods"]
        for name in ("type", "preflight", "start", "stop", "exec", "upload_file", "upload_dir", "download_file", "download_dir"):
            f = inspect.getattr_static(DraftVMEnvironment, name)
            got = [(p.name, "" if p.default is p.empty else repr(p.default))
                   for p in inspect.signature(getattr(f, "__func__", f)).parameters.values()]
            self.assertEqual(got, [(n, default) for n, _, default in methods[name]], name)
        self.assertEqual(DraftVMEnvironment.type(), "draftvm")


class OpenSourceTest(unittest.TestCase):
    """The package and all it imports are Apache-2.0 files of mobileenv."""

    OUTSIDE = {"harbor", "yaml"}
    SOURCES = [*sorted(PACKAGE.glob("*.py")), RL / "export_harbor_tasks.py"]

    def closure(self) -> set[Path]:
        seen, todo = set(), list(self.SOURCES)
        while todo:
            path = todo.pop()
            if path in seen:
                continue
            seen.add(path)
            for name in self.imports(path):
                top = name.split(".")[0]
                if top in sys.stdlib_module_names or top in self.OUTSIDE:
                    continue
                if top == "harbor_draftvm" or not top:
                    continue
                self.assertTrue((RL / f"{top}.py").is_file(), f"{path.name} imports {name}")
                todo.append(RL / f"{top}.py")
        return seen

    def imports(self, path: Path) -> set[str]:
        out = set()
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                out |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                self.assertLessEqual(node.level, 1, f"{path.name} imports from above its package")
                out.add("" if node.level else node.module)
            elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in (
                    "__import__", "import_module", "spec_from_file_location", "run_path", "run_module"):
                self.fail(f"{path.name}:{node.lineno}: an import this test cannot read")
        return out

    def test_the_wheel_carries_exactly_what_the_package_imports(self) -> None:
        build = tomllib.loads((PACKAGE / "pyproject.toml").read_text())
        wheel = build["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
        need = {p for p in self.closure() if p.name != "export_harbor_tasks.py"}
        self.assertEqual({(PACKAGE / k).resolve(): v for k, v in wheel.items()},
                         {p: f"harbor_draftvm/{p.name}" if p.parent == PACKAGE else f"harbor_draftvm/_rl/{p.name}"
                          for p in need})

    def test_it_is_apache_2_and_no_index_takes_it(self) -> None:
        build = tomllib.loads((PACKAGE / "pyproject.toml").read_text())["project"]
        self.assertEqual(build["license"], "Apache-2.0")
        self.assertIn("Private :: Do Not Upload", build["classifiers"])
        self.assertEqual((PACKAGE / "LICENSE").read_bytes(), (RL / "mobile-coding" / "LICENSE").read_bytes())
        self.assertIn("Apache License", (PACKAGE / "LICENSE").read_text())


if __name__ == "__main__":
    unittest.main()
