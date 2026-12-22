"""The ten tasks as 13 Harbor task folders, and an exported task graded in harbor_draftvm's environment.

    python3 -I mobileenv/tests/export_harbor_tasks_test.py
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import io
import json
import os
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import harborfixtures as hf
import export_harbor_tasks as ex
from commands import InfraError
from harbor_draftvm import slot
from rlfixtures import CALC, GOLD
from task_spec import TASKS_ROOT, load_task, load_tasks
from workspace import HostConfig, toolchain

NAMES = ["01-ios-swift-markdown-html-escaping", "02-ios-swift-algorithms-chunked-by-consecutive",
         "03-ios-swift-numerics-hyperbolic-overflow-signs", "04-ios-swift-collections-rope-shared-leaf-distance",
         "05-android-nowinandroid-search-blank-query", "06-android-architecture-samples-clear-completed-none",
         "07-android-nowinandroid-search-no-loading-flicker",
         "08-rn-notifee-android-alarm-permission-settings-android", "08-rn-notifee-android-alarm-permission-settings-ios",
         "09-rn-notifee-trigger-alarm-type-android", "09-rn-notifee-trigger-alarm-type-ios",
         "10-rn-notifee-ios-foreground-banner-list-android", "10-rn-notifee-ios-foreground-banner-list-ios"]


class ExportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.r = hf.HarborRepo()
        cls.addClassCleanup(cls.r.close)
        cls.out = cls.r.tmp / "a"
        cls.tasks = {t.id: t for t in load_tasks(TASKS_ROOT)}
        ex.export(list(cls.tasks.values()), cls.out)

    def tree(self, root: Path) -> dict[str, tuple[int, bytes]]:
        return {str(p.relative_to(root)): (p.stat().st_mode & 0o777, p.read_bytes())
                for p in root.rglob("*") if p.is_file()}

    def test_the_ten_tasks_are_13_folders_the_same_each_time(self) -> None:
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), NAMES)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            umask = os.umask(0o077)
            try:
                self.assertEqual(ex.main(["--out", str(self.r.tmp / "b")]), 0)
            finally:
                os.umask(umask)
        self.assertEqual(sorted(out.getvalue().split()), NAMES)
        self.assertEqual(self.tree(self.out), self.tree(self.r.tmp / "b"))

    def test_each_folder_is_a_harbor_task_of_schema_1_4(self) -> None:
        for name in NAMES:
            d = self.out / name
            self.assertEqual({p: m for p, (m, _) in self.tree(d).items() if "/" not in p or p.count("/") == 1}, {
                "LICENSE": 0o644, "task.toml": 0o644, "instruction.md": 0o644, "environment/draftvm.json": 0o644,
                "solution/solve.sh": 0o755, "solution/gold_solution.patch": 0o644, "tests/test.sh": 0o755}, name)
            definition = json.loads((d / "environment/draftvm.json").read_text())
            task, platform = self.tasks[definition["task"]], definition["platform"]
            self.assertEqual(name, task.id if len(task.platforms) == 1 else f"{task.id}-{platform}")
            t = tomllib.loads((d / "task.toml").read_text())
            self.assertEqual((t["schema_version"], t["task"]["name"], t["task"]["description"]),
                             ("1.4", f"draftvm/{name}", task.title))
            self.assertEqual((t["metadata"]["platform"], t["metadata"]["commit"], t["verifier"]["environment_mode"]),
                             (platform, task.commit, "shared"))
            self.assertGreater(t["verifier"]["timeout_sec"], 2 * task.timeout_s)
            self.assertGreater(t["environment"]["build_timeout_sec"], 4 * task.timeout_s)
            packed = load_task(d / "tests" / task.id)
            self.assertEqual((packed.verify, packed.eval_patch, packed.canary, packed.allow_paths),
                             (task.verify, task.eval_patch, task.canary, task.allow_paths))

    def test_the_agent_is_told_its_rules_and_not_the_fix(self) -> None:
        for name in NAMES:
            definition = json.loads((self.out / name / "environment/draftvm.json").read_text())
            task, text = self.tasks[definition["task"]], (self.out / name / "instruction.md").read_text()
            self.assertTrue(text.startswith(task.prompt.rstrip("\n")), name)
            for said in (task.commit, *task.allow_paths, {"ios": "iOS", "android": "Android"}[definition["platform"]]):
                self.assertIn(said, text, name)
            for path, (_, data) in self.tree(self.out / name).items():
                if task.upstream and not path.startswith(("tests/", "solution/")):
                    self.assertNotIn(task.upstream["commit"].encode(), data, f"{name}/{path}")

    @unittest.skipUnless(hf.LIVE, "Harbor is not installed here")
    def test_harbor_reads_each_folder(self) -> None:
        from harbor.models.task.task import Task

        for name in NAMES:
            self.assertEqual(Task(self.out / name).config.schema_version, "1.4")

    def test_an_export_replaces_nothing(self) -> None:
        mine = self.r.tmp / "mine"
        mine.mkdir()
        (mine / "kept").write_text("kept")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ex.main(["--out", str(mine)]), 1)
        self.assertEqual([p.name for p in mine.iterdir()], ["kept"])
        self.assertEqual([p.name for p in self.r.tmp.iterdir() if ".part-" in p.name], [])


class GradeTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.r = hf.HarborRepo()
        self.addCleanup(self.r.close)

    def task(self, report: str = "junit", **more: object) -> Path:
        platform = "ios" if report == "xcresult" else "android"
        name = f"0{1 + len(list(self.r.tasks.iterdir())) if self.r.tasks.exists() else 1}-calc-{report}"
        self.r.write_task(name, (platform,), {platform: report}, **more)
        self.r.exported = self.r.tmp / f"exported-{name}"
        self.r.export()
        return self.r.exported / name

    async def graded(self, task: Path, command: str = "", oracle: bool = False,
                     env: dict[str, str] | None = None) -> dict[str, str]:
        out = self.r.tmp / f"out-{self.r.trials}"
        async with hf.started(self.r.environment(task.name, env)) as e:
            if oracle:
                await hf.solve(e, task)
            if command:
                r = await e.exec(command)
                self.assertEqual(r.return_code, 0, r.stderr)
            return await hf.verify(e, task, out)

    def assert_reward(self, files: dict[str, str], reward: float, why: str = "") -> None:
        self.assertEqual(json.loads(files["reward.json"]), {"reward": reward}, files)
        self.assertEqual(files["reward.txt"], f"{reward}\n")
        verdict = json.loads(files["verdict.json"])
        self.assertEqual((verdict["reward"], verdict["infra_error"], verdict["cache_hit"]), (reward, False, None))
        self.assertIn(why, verdict["reason"])

    async def test_oracle_scores_1_and_nop_0_on_each_report(self) -> None:
        for report in ("xcresult", "junit", "jest-json"):
            task = self.task(report)
            files = await self.graded(task, oracle=True)
            self.assert_reward(files, 1.0, "2/2 fail_to_pass passed")
            self.assertIn("$ ", files["grade.log"])
            self.assert_reward(await self.graded(task), 0.0, "0/2 fail_to_pass passed")

    async def test_a_working_copy_made_a_link_is_not_read_through(self) -> None:
        outside = self.r.tmp / "outside"
        outside.mkdir()
        (outside / "a-name-of-mine.txt").write_text("x")
        files = await self.graded(self.task(), f'd=$PWD; cd /; rm -rf "$d"; ln -s {outside} "$d"')
        self.assert_reward(files, 0.0, "the working copy is a link")
        self.assertNotIn("a-name-of-mine", "".join(files.values()))

    async def test_a_change_counts_however_git_holds_it(self) -> None:
        task = self.task()
        fix = f"cat > calc.py <<'EOF'\n{CALC}\n\n{GOLD}EOF\n"
        me = "git -c user.name=a -c user.email=a@example.invalid"
        for git in ("git add -A", f"git add calc.py && {me} commit -qm fix", "rm -rf .git", "rm -rf .git && git init -q",
                    f"git checkout -q -b mine && {me} commit -qam fix && echo junk > .git/index"):
            self.assert_reward(await self.graded(task, fix + git), 1.0)

    async def test_the_verifiers_rules_hold_on_the_working_copy(self) -> None:
        task = self.task()
        (self.r.tmp / "fix").write_text(CALC + "\n\n" + GOLD)
        fix = f"cp {self.r.tmp}/fix calc.py; "
        for command, why in {
                fix + "echo x > notes.md": "['notes.md']", fix + "echo >> tests/test_calc.py": "['tests/test_calc.py']",
                fix + "rm LICENSE": "['LICENSE']", fix + "chmod +x yarn.lock": "['yarn.lock']",
                fix + "printf '\\xff' >> calc.py": "UTF-8", fix + "head -c 2000000 /dev/zero | tr '\\0' x >> calc.py": "1 MiB",
                "echo 'def mul(a, b): return 0' >> calc.py": "1/2 fail_to_pass"}.items():
            self.assert_reward(await self.graded(task, command), 0.5 if "1/2" in why else 0.0, why)

    async def test_a_file_no_one_can_read_is_the_agents_0(self) -> None:
        if os.getuid() == 0:
            self.skipTest("root reads every file")
        self.assert_reward(await self.graded(self.task(), "chmod 000 calc.py"), 0.0, "git cannot read the working copy")

    async def test_what_an_agent_leaves_costs_it_no_0(self) -> None:
        # each in the same slot, so what one leaves stops no later trial either
        task, token = self.task(), "ghp_" + "a" * 36
        locks = {"chflags uchg . ../trial": "0/2", "chflags uchg /logs/agent /logs/verifier": "0/2",  # macOS's alone
                 "chmod +a 'everyone deny delete' . /tests /logs/verifier ../trial": "0/2",
                 "chmod +a 'everyone deny delete,list' .": "0/2",
                 "chmod +a 'everyone deny delete' .; chmod 000 .": "cannot read"}
        for leave, why in {
                **(locks if sys.platform == "darwin" else {}), "rm -rf $PWD": "cannot read",
                "d=$PWD; mkdir -m 0 /tmp/shut; rm -rf $d; ln -s /tmp/shut/x $d": "is a link",
                f"touch {token}; chmod 000 {token}": r"cannot read .*\[REDACTED GITHUB TOKEN\]",
                f"touch {token}": r"protected files \['\[REDACTED GITHUB TOKEN\]'",
                "chmod 000 .": "cannot read", "rm -rf /logs /tests; ln -s /etc /tests": "0/2",
                "chmod 000 /logs/verifier": "0/2", "echo > /logs/verifier/a; chmod 000 /logs/verifier/a": "0/2",
                "mkdir /logs/verifier/verdict.json; ln -s /etc/hosts /logs/verifier/grade.log": "0/2",
                "mkdir /logs/verifier/test-stdout.txt /tests/test.sh": "0/2", "echo > ' '": "protected files \\[' '",
                "touch ':!x' ':(bad)x'": "protected files \\[':!x'|protected files \\[':\\(bad",  # git's pathspec magic
                "git init -q n; git -C n -c user.name=a -c user.email=a@example.invalid commit -qm n --allow-empty": "'n'",
                "cd /logs/verifier; for i in $(seq 70); do mkdir d; cd d; done": "0/2"}.items():
            files = await self.graded(task, leave)
            self.assertEqual((files["reward.txt"], json.loads(files["reward.json"])), ("0.0\n", {"reward": 0.0}), leave)
            self.assertRegex(files["test-stdout.txt"], f"reward 0.0: .*{why}", leave)

    async def test_what_the_candidates_code_does_to_its_verdict_costs_it_no_0(self) -> None:
        task = self.task()
        for act in ("os.mkdir(f'{v}/verdict.json')", "os.mkdir(f'{v}/reward.json')", "os.mkdir(f'{v}/reward.txt')",
                    "os.symlink('/etc/hosts', f'{v}/grade.log')", "os.chmod(v, 0)", "shutil.rmtree(v)",
                    "shutil.rmtree(v); os.symlink('/etc', v)",
                    "shutil.rmtree('/logs'); os.symlink('/etc', '/logs')",
                    "[os.makedirs(f'{v}/reward.txt/{i}') for i in range(800)]; open(f'{v}/mine', 'w')",
                    "os.truncate(f'{v}/test-stdout.txt', 3 << 30)"):
            code = f"import os, shutil\nv = '/logs/verifier'\ntry: {act}\nexcept OSError: pass\n"
            files = await self.graded(task, f"cat >> calc.py <<'EOF'\n{code}EOF\n")
            self.assertEqual((files["reward.txt"], json.loads(files["verdict.json"])["reward"]), ("0.0\n", 0.0), act)
            self.assertEqual(sorted(files), ["grade.log", "reward.json", "reward.txt", "test-stdout.txt", "verdict.json"])

    async def test_a_change_to_a_tracked_file_that_git_ignores_counts(self) -> None:
        self.base_gets({".gitignore": "*.txt\n", "kept.txt": "tracked\n"})
        self.assert_reward(await self.graded(self.task(), "echo x >> kept.txt"), 0.0, "['kept.txt']")

    async def test_a_fix_in_a_file_git_holds_as_binary_counts(self) -> None:
        self.base_gets({".gitattributes": "calc.py -diff\n"})
        self.assert_reward(await self.graded(self.task(), oracle=True), 1.0)

    def base_gets(self, files: dict[str, str]) -> None:
        for name, text in files.items():
            (self.r.repo / name).write_text(text)
        hf.rlfixtures.git("add", "-f", *files, cwd=self.r.repo)
        hf.rlfixtures.git("commit", "-qm", "base", cwd=self.r.repo)
        self.r.commit = hf.rlfixtures.git("rev-parse", "HEAD", cwd=self.r.repo)
        hf.rlfixtures.git("fetch", "-q", cwd=self.r.work_root / "harbor/mirrors/example/calc.git")

    async def test_the_hosts_tools_reach_a_grades_tests(self) -> None:
        dump = self.r.tmp / "env.json"
        await self.graded(self.task(), env={"JAVA_HOME": "/opt/java", "RL_ENV_DUMP": str(dump)})
        self.assertEqual(json.loads(dump.read_text())["JAVA_HOME"], "/opt/java")

    async def test_another_simulator_runtime_prepares_the_slot_again(self) -> None:
        task = self.task("xcresult")
        for runtime in ("iOS 26.5", "iOS 27.0"):
            async with hf.started(self.r.environment(task.name, ios_runtime=runtime)) as e:
                key = json.loads((await e.exec("cat ../prepared.json")).stdout)
                self.assertEqual(key["toolchain"]["ios_runtime"], runtime)

    async def test_an_agent_finds_no_output_of_the_last_grade_in_its_slot(self) -> None:
        task = self.task("jest-json")
        await self.graded(task, "echo '# last' >> calc.py")
        self.assertIn("test.log", os.listdir(self.r.work_root / f"harbor/slots/{task.name}/android/slot0"))
        async with hf.started(self.r.environment(task.name)) as e:
            blob = "git cat-file -e $({ cat calc.py; echo '# last'; } | git hash-object --stdin)"  # nor its change
            self.assertNotEqual((await e.exec(blob)).return_code, 0)
            left = (await e.exec("ls -A ..")).stdout.split()
            self.assertIn("prepared-base", left)
            self.assertEqual({"test.log", "build.log", "report.json"} & set(left), set())

    async def test_a_change_of_gigabytes_is_the_agents_0_and_never_read(self) -> None:
        files = await self.graded(self.task(), f"{sys.executable} -c \"open('core', 'wb').truncate(65 << 20)\"")
        self.assert_reward(files, 0.0, "the changed files hold 65 MiB, more than 64")

    async def test_git_hanging_is_the_agents_0_on_its_copy_and_the_hosts_failure_on_the_base(self) -> None:
        task, ran, why = self.task(), slot.run_tool, "git add: timed out on ghp_" + "a" * 36

        def hangs_on(tree: Path) -> object:
            def run_tool(argv: list[str], cwd: Path, env: dict[str, str]) -> object:
                if argv[1] == "add" and env["GIT_WORK_TREE"] == str(tree):  # a FIFO named .gitignore, a 64 GiB file
                    raise InfraError(why)
                return ran(argv, cwd, env)
            return mock.patch.object(slot, "run_tool", run_tool)

        async with hf.started(self.r.environment(task.name)) as e:
            ws = e._held.slot.workspace(e.task, os.environ)
            with hangs_on(ws.repo):
                self.assertEqual(slot.candidate_patch(ws), ("", f"git cannot read the working copy: {why}"))
            with hangs_on(ws.prepared_base):
                self.assertEqual(slot.grade(ws, e._held.folders), 1)
            verdict = json.loads((await e.exec("cat /logs/verifier/verdict.json")).stdout)
            self.assertEqual(verdict["infra_reason"], "git add: timed out on [REDACTED GITHUB TOKEN]")

    async def test_a_version_managers_file_names_the_toolchain_from_above_the_slot_alone(self) -> None:
        java = self.r.bin / "java"  # as jenv's and asdf's: what the nearest file from its folder up names, else its own
        java.write_text("#!/bin/sh\nd=$PWD\nwhile [ $d != / ] && [ ! -f $d/.java-version ]; do d=$(dirname $d); done\n"
                        "cat $d/.java-version 2> /dev/null || echo 21\n")
        java.chmod(0o755)
        task = self.task()
        self.assert_reward(await self.graded(task, "echo 17 > .java-version"), 0.0, "['.java-version']")
        for version in ("11", "17"):  # the builds' own, as they run under this folder too
            (self.r.tmp / ".java-version").write_text(version)
            async with hf.started(self.r.environment(task.name)) as e:
                key = json.loads((await e.exec("cat ../prepared.json")).stdout)
                self.assertEqual(key["toolchain"], {"java": version})
        none_yet = HostConfig(self.r.tmp / "none/yet", "", env={"PATH": f"{self.r.bin}:{os.environ['PATH']}"})
        self.assertEqual(toolchain("junit", none_yet), {"java": "17"})
        (self.r.tmp / "jdk/bin").mkdir(parents=True)
        (self.r.tmp / "jdk/bin/java").symlink_to("/bin/echo")  # Gradle's own choice, before any on the PATH
        with_home = dataclasses.replace(none_yet, env={**none_yet.env, "JAVA_HOME": str(self.r.tmp / "jdk")})
        self.assertEqual(toolchain("junit", with_home), {"java": "-version"})

    async def test_the_users_own_git_files_change_no_grade(self) -> None:
        home = self.r.tmp / "home"
        (home / ".config/git").mkdir(parents=True)
        (home / ".config/git/ignore").write_text("*.md\n")
        (home / ".config/git/attributes").write_text("calc.py working-tree-encoding=UTF-16\n")
        files = await self.graded(self.task(), "echo x > notes.md", env={"HOME": str(home)})
        self.assert_reward(files, 0.0, "['notes.md']")

    async def test_the_stored_log_holds_no_secret(self) -> None:
        files = await self.graded(self.task(), "echo 'print(\"ghp_\" + \"a\" * 30)' >> calc.py")
        self.assertIn("[REDACTED GITHUB TOKEN]", files["grade.log"])

    async def test_a_cancelled_grade_ends_its_test_run(self) -> None:
        # a run that ignores SIGTERM, so it takes the grade's own KILL_GRACE_S, 10 s, which STOP_GRACE_S has to outlast
        task, runner, ready = self.task(), self.r.tmp / "runner.py", self.r.tmp / "ready"
        runner.write_text("import pathlib, signal\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                          f"pathlib.Path({str(ready)!r}).touch()\n" + runner.read_text())
        async with hf.started(self.r.environment(task.name, {"RL_FAKE_SLEEP": "600"})) as e:
            t = asyncio.create_task(hf.verify(e, task, self.r.tmp / "out"))
            await hf.until(ready.exists)
            self.assertEqual(len(self.runners()), 1)
            await hf.cancelled(t)
            self.assertEqual(self.runners(), [])

    def runners(self) -> list[str]:
        ps = subprocess.run(["ps", "-Ao", "command="], capture_output=True, text=True, errors="replace").stdout
        return [line for line in ps.splitlines() if f"{self.r.tmp}/runner.py" in line]

    async def test_a_host_failure_writes_no_reward(self) -> None:
        # Harbor then records the trial as an error, never a 0.0
        task = self.task(report="jest-json")
        async with hf.started(self.r.environment(task.name)) as e:
            await e.exec("rm -rf ../prepared-base")
            files = await hf.verify(e, task, self.r.tmp / "out")
            self.assertEqual((await e.exec("/tests/test.sh")).return_code, 1)
        self.assertEqual({"reward.json", "reward.txt"} & set(files), set())
        self.assertIn("prepared base is gone", json.loads(files["verdict.json"])["infra_reason"])
        self.assertIn("infra_error", files["test-stdout.txt"])

    async def test_a_test_run_the_host_fails_writes_no_reward(self) -> None:
        task = self.task("xcresult")
        async with hf.started(self.r.environment(task.name)) as e:
            await hf.solve(e, task)
            (self.r.tmp / "runner.py").write_text("print('Unable to boot'); raise SystemExit(70)")
            files = await hf.verify(e, task, self.r.tmp / "out")
        self.assertEqual({"reward.json", "reward.txt"} & set(files), set())
        self.assertEqual(json.loads(files["verdict.json"])["infra_reason"], "Unable to boot")

    async def test_the_script_says_which_environment_it_needs(self) -> None:
        r = subprocess.run(["bash", str(self.task() / "tests" / "test.sh")], capture_output=True, text=True,
                           env={"PATH": os.environ["PATH"]})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("harbor run -e harbor_draftvm:DraftVMEnvironment", r.stderr)

    @unittest.skipUnless(hf.LIVE, "Harbor is not installed here")
    async def test_harbor_itself_runs_the_oracle_and_the_nop(self) -> None:
        task = self.task("xcresult")
        host = self.r.tmp / "host.json"
        host.write_text(json.dumps({"environment": {
            "kwargs": {"work_root": str(self.r.work_root), "ios_destination": "platform=iOS Simulator,id=TEST"},
            "env": {"PATH": f"{self.r.bin}{os.pathsep}{os.environ['PATH']}"}}}))
        for agent, reward in (("oracle", 1.0), ("nop", 0.0)):
            jobs = self.r.tmp / f"jobs-{agent}"
            r = subprocess.run(
                [str(Path(sys.executable).with_name("harbor")), "run", "-c", str(host), "-p", str(task.parent), "-a",
                 agent, "-e", "harbor_draftvm:DraftVMEnvironment", "--jobs-dir", str(jobs)],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, env={
                    **os.environ, "PYTHONPATH": str(hf.rlfixtures.RL), "HARBOR_TELEMETRY": "0"})  # on by default
            results = [json.loads(p.read_text()) for p in jobs.glob("*/*/result.json")]
            self.assertEqual([(x["verifier_result"] or {}).get("rewards") for x in results], [{"reward": reward}],
                             r.stdout + r.stderr)
            self.assertEqual([x["exception_info"] for x in results], [None])


if __name__ == "__main__":
    unittest.main()
