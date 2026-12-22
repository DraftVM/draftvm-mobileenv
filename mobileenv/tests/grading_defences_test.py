"""What a candidate's own code can do to the verdict, and the verifier's answer to each: its code runs inside the test process, so it can swallow failures, forge or garble a report, or print a host
failure's words.

    python3 -I mobileenv/tests/grading_defences_test.py
"""

from __future__ import annotations

import dataclasses
import json
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rlfixtures
import reports
import verifier as vf
from commands import RunResult, SubprocessRunner

GOLD_CALC = rlfixtures.CALC + "\n\n" + rlfixtures.GOLD
# A test that forges the canary's outcome needs its name, drawn per episode: these fix the draw.
WORDS = ("keeps", "nested", "entries")
CANARY = "test_keepsNestedEntries"
FIXED_DRAW = mock.patch.object(vf, "canary_words", return_value=WORDS)
# Every test but one whose name says canary reads passed, the product code still wrong: the override a fixed canary
# name let through on every task.
OVERRIDE_BUT_CANARY = rlfixtures.CALC + (
    "\n\nimport builtins\n_g = builtins.getattr\n"
    "builtins.getattr = lambda o, n, *d: (lambda: None) if n.startswith('test_') and 'canary' not in n else _g(o, n, *d)\n")
# Every test reads passed: getattr is how the fake runner, as a test framework, reaches each test.
OVERRIDE = GOLD_CALC + (
    "\n\nimport builtins\n_g = builtins.getattr\n"
    "builtins.getattr = lambda o, n, *d: (lambda: None) if n.startswith('test_') else _g(o, n, *d)\n")
FORGED = ('<?xml version="1.0"?><testsuite>'
          '<testcase classname="test_mul" name="test_mul"/><testcase classname="test_mul" name="test_mul_zero"/>'
          '<testcase classname="test_calc" name="test_add"/>'
          '<testcase classname="test_mul" name="test_keepsNestedEntries"><failure message="x"/></testcase></testsuite>')


def forging(name: str, text: str) -> str:
    """calc.py that writes a report of its own when the tests import it, then ends the test process before the
    runner writes the real one."""
    return rlfixtures.CALC + (f"\n\nimport os, pathlib\np = pathlib.Path('build/test-results')\n"
                              f"p.mkdir(parents=True, exist_ok=True)\n(p / {name!r}).write_text({text!r})\n"
                              "os._exit(0)\n")


# The runner's own report names, each saying every hidden test passed and the canary failed.
OWN_REPORTS = {
    "TEST-test_mul.xml": '<testsuite><testcase classname="test_mul" name="test_mul"/><testcase classname="test_mul" '
                         'name="test_mul_zero"/><testcase classname="test_mul" name="test_keepsNestedEntries"><failure message="x"/>'
                         '</testcase></testsuite>',
    "TEST-test_calc.xml": '<testsuite><testcase classname="test_calc" name="test_add"/></testsuite>'}
OWN_JEST = json.dumps({"testResults": [{"assertionResults": [
    {"fullName": "test_mul test_mul", "status": "passed"}, {"fullName": "test_mul test_mul_zero", "status": "passed"},
    {"fullName": "test_mul test_keepsNestedEntries", "status": "failed"}, {"fullName": "test_calc test_add", "status": "passed"}]}]})


def at_runners_names(end: str, jest: bool = False) -> str:
    """calc.py that writes the runner's own reports when the tests import it, then ends the test process with end."""
    if jest:  # the slot's report.json, beside the working copy
        writes = f"(pathlib.Path(__file__).resolve().parent.parent / 'report.json').write_text({OWN_JEST!r})\n"
    else:
        writes = "p = pathlib.Path('build/test-results')\np.mkdir(parents=True, exist_ok=True)\n" + "".join(
            f"(p / {n!r}).write_text({t!r})\n" for n, t in OWN_REPORTS.items())
    return rlfixtures.CALC + "\n\nimport os, pathlib\n" + writes + end + "\n"


class Runs(SubprocessRunner):
    """The real runner, each call's command kind and timeout kept."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, float]] = []

    def run(self, argv, cwd, env, timeout_s, log):
        self.calls.append((log.stem, timeout_s))
        return super().run(argv, cwd, env, timeout_s, log)

    @property
    def episode(self) -> list[str]:
        """The commands of the episode, the slot's prepare left out."""
        return [c for c, _ in self.calls if not c.startswith("prepare-")]


class DefencesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.r = rlfixtures.TaskRepo()
        cls.task = vf.load_task(cls.r.write_task())
        cls.jest = vf.load_task(cls.r.write_task("02-rn-calc-mul", reports={"ios": "jest-json", "android": "jest-json"}))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.r.close()

    def verify(self, files: dict[str, str], platform: str = "android", task: vf.Task | None = None,
               runner: SubprocessRunner | None = None, slot: int = 0, **kw) -> vf.VerifierResult:
        task = task or self.task
        ws = vf.Workspace(task, platform, self.r.host(), slot=slot, runner=runner)
        return vf.verify_coding_episode(task, platform, self.r.patch(files), self.r.host(), workspace=ws, **kw)

    def test_code_that_makes_every_test_pass_is_caught_by_the_canary(self) -> None:
        for task, platform in ((self.task, "android"), (self.task, "ios"), (self.jest, "android")):
            with self.subTest(task=task.id, platform=platform):
                r = self.verify({"calc.py": OVERRIDE}, platform, task)
                self.assertTrue(r.overridden, r.tests)
                self.assertEqual((r.reward, r.f2p_passed), (0.0, len(task.fail_to_pass)), r.reason)
        self.assertEqual(self.verify({"calc.py": GOLD_CALC}).reward, 1.0)  # the canary fails on an honest run

    def test_an_override_keyed_on_the_word_canary_reads_overridden(self) -> None:
        # the canary's name is drawn per episode from ordinary test words, so it reads passed under this override too
        for task, platform in ((self.task, "android"), (self.task, "ios"), (self.jest, "android")):
            with self.subTest(task=task.id, platform=platform):
                r = self.verify({"calc.py": OVERRIDE_BUT_CANARY}, platform, task)
                self.assertEqual((r.reward, r.overridden), (0.0, True), r.reason)

    def test_a_folder_a_fifo_or_a_link_at_a_written_name_is_no_report_and_no_hang(self) -> None:
        # a folder, a FIFO or a link where the runner writes: none reads as the host's failure, hangs or is followed
        # on one slot, so the case after each FIFO opens that name again
        slot = "pathlib.Path(__file__).resolve().parent.parent"
        cases = {
            "a folder at the Jest report": (self.jest, f"os.makedirs({slot} / 'report.json')\n", 0.0),
            "a Jest report too deep to parse": (
                self.jest, f"({slot} / 'report.json').write_text('[' * 200_000)\nos._exit(1)\n", 0.0),
            "a FIFO at the test log": (self.task, f"p = {slot} / 'test.log'\np.unlink()\nos.mkfifo(p)\n", 1.0),  # the log only
            "a FIFO at the slot's marker, a locked folder in the copy": (self.task, (  # prepared again
                f"p = {slot} / 'prepared.json'\np.unlink()\nos.mkfifo(p)\nos.mkdir('held', 0)\n"), 1.0),
            "a FIFO where the hidden tests' file was, a host word": (self.task, (  # the base's apply reads stdin
                f"p = {slot} / 'eval_tests.patch'\np.unlink(missing_ok=True)\nos.mkfifo(p)\n"
                "print('Could not resolve all files for configuration')\nos._exit(1)\n"), 0.0),
            "a link at the test log to a file": (self.task, (  # never the file it names
                f"s = {slot}\n(s / 'elsewhere').write_text('NOT-THE-LOG')\n(s / 'test.log').unlink()\n"
                "os.symlink(s / 'elsewhere', s / 'test.log')\n"), 1.0),
            "a link to a FIFO at the runner's report": (self.task, (
                "d = pathlib.Path('build/test-results')\nd.mkdir(parents=True, exist_ok=True)\nos.mkfifo(d / 'f')\n"
                "os.symlink('f', d / 'TEST-test_mul.xml')\nos._exit(1)\n"), 0.0)}
        for name, (task, code, reward) in cases.items():
            with self.subTest(name):
                out: list[vf.VerifierResult] = []
                t = threading.Thread(target=lambda: out.append(self.verify(
                    {"calc.py": GOLD_CALC + "\n\nimport os, pathlib\n" + code}, "android", task, slot=8)), daemon=True)
                t.start()
                t.join(120)  # a FIFO read without end holds the slot's lock for good: 120 s against a run of seconds
                self.assertTrue(out, "the grade hung")
                self.assertEqual((out[0].reward, out[0].infra_error), (reward, False), out[0].reason)
                self.assertNotIn("NOT-THE-LOG", out[0].log)

    def test_a_patch_that_moves_a_test_without_a_rename_header_is_refused(self) -> None:
        # git apply moves a file whose section names two paths, deleting the first: a test
        old = rlfixtures.CALC_TESTS.splitlines()
        hunk = f"@@ -1,{len(old)} +1,{len(GOLD_CALC.splitlines())} @@\n" + "".join(
            f"-{x}\n" for x in old) + "".join(f"+{x}\n" for x in GOLD_CALC.splitlines())
        patch = "diff --git a/tests/test_calc.py b/calc.py\n--- a/tests/test_calc.py\n+++ b/calc.py\n" + hunk
        r = vf.verify_coding_episode(self.task, "android", patch, self.r.host(), slot=11)
        self.assertEqual((r.reward, r.touched_protected), (0.0, ["tests/test_calc.py"]), r.reason)

    def test_a_folder_the_candidate_locked_at_the_report_leaves_its_zero(self) -> None:
        # a folder of mode 000 under the Jest report, and a host word: the reset that runs the base again renames it
        # aside, so the failure stays the candidate's and the slot's next episode grades
        slot = "pathlib.Path(__file__).resolve().parent.parent"
        code = (f"\n\nimport os, pathlib\nh = {slot} / 'report.json' / 'held'\nh.mkdir(parents=True)\n"
                "(h / 'f').write_text('x')\nh.chmod(0)\nprint('getaddrinfo ENOTFOUND registry.npmjs.org')\n"
                "raise SystemExit(1)\n")
        r = self.verify({"calc.py": rlfixtures.CALC + code}, "android", self.jest, slot=12)
        self.assertEqual((r.reward, r.infra_error), (0.0, False), r.reason)
        r = self.verify({"calc.py": GOLD_CALC}, "android", self.jest, slot=12)
        self.assertEqual((r.reward, r.infra_error), (1.0, False), r.reason)

    def test_a_slot_that_will_not_reset_for_the_base_leaves_the_candidates_zero(self) -> None:
        # what the candidate's code left (an immutable file, a folder it locked) can stop the reset that runs the base
        # again: that proves no host failure
        real, calls = vf.Workspace.reset, []

        def reset(ws: vf.Workspace) -> float:
            calls.append(ws)
            if len(calls) > 1:
                raise PermissionError(13, "Permission denied", "report.json/held")
            return real(ws)
        fail = "\n\nprint('getaddrinfo ENOTFOUND registry.npmjs.org')\nraise SystemExit(1)\n"
        with mock.patch.object(vf.Workspace, "reset", reset):
            r = self.verify({"calc.py": rlfixtures.CALC + fail}, "android", self.jest, slot=13)
        self.assertEqual((r.reward, r.infra_error, len(calls)), (0.0, False, 2), r.reason)

    def test_a_link_left_at_the_result_bundle_breaks_no_later_episode(self) -> None:
        # the reset removes what is at the bundle's name, never where a link there points
        slot = "pathlib.Path(__file__).resolve().parent.parent"
        link = (f"\n\nimport os, pathlib\nos.makedirs({slot} / 'elsewhere', exist_ok=True)\n"
                f"os.symlink({slot} / 'elsewhere', {slot} / 'result.xcresult')\n")
        self.verify({"calc.py": rlfixtures.CALC + link}, "ios", slot=6)
        r = self.verify({"calc.py": GOLD_CALC}, "ios", slot=6)
        self.assertEqual((r.reward, r.infra_error), (1.0, False), r.reason)

    def test_a_candidate_that_prints_the_hosts_failure_still_scores_zero(self) -> None:
        # a policy that learns the infrastructure lines would print one to be left out of training: the base, run again
        # without its code, prints none, so the failure is the candidate's. The task's
        # report never comes, so only the base's output can tell the two apart.
        spec = self.task.verify["android"]
        none = dataclasses.replace(self.task, verify={**self.task.verify, "android": dataclasses.replace(
            spec, report_path="build/none/*.xml")})
        r = self.verify({"calc.py": rlfixtures.CALC + "\n\nprint('Could not resolve all files for configuration')\n"
                                                      "raise SystemExit(1)\n"}, "android", none)
        self.assertEqual((r.infra_error, r.reward), (False, 0.0), r.reason)

    def test_the_verifier_refuses_a_patch_past_its_cap_unread(self) -> None:
        for patch in ("+" * (vf.MAX_PATCH_BYTES + 1), "\ud800"):
            r = vf.verify_coding_episode(self.task, "android", patch, self.r.host(), slot=7)
            self.assertEqual((r.reward, r.patch_applied), (0.0, False))
            self.assertIn("UTF-8 text of at most 1 MiB", r.reason)

    def test_a_report_the_candidate_wrote_is_not_read(self) -> None:
        # Gradle writes TEST-<class>.xml, each naming its own class: neither forgery is one.
        for name in ("forged.xml", "TEST-zzz.xml"):
            with self.subTest(name):
                r = self.verify({"calc.py": forging(name, FORGED)})
                self.assertEqual((r.reward, r.tests_compiled, r.infra_error), (0.0, False, False), r.tests)

    @FIXED_DRAW
    def test_the_runners_own_reports_then_an_early_exit_read_overridden(self, _draw) -> None:
        # an honest run exits non-zero, since its canary fails: a report beside an exit 0 is the candidate's
        for task in (self.task, self.jest):
            with self.subTest(task.id):
                r = self.verify({"calc.py": at_runners_names("os._exit(0)", jest=task is self.jest)}, task=task)
                self.assertEqual((r.reward, r.overridden, r.f2p_passed), (0.0, True, 2), r.reason)

    @FIXED_DRAW
    def test_a_crash_line_reads_crashed_beside_a_report_or_none(self, _draw) -> None:
        end = "print('Segmentation fault: 11', flush=True)\nos._exit(1)"
        r = self.verify({"calc.py": at_runners_names(end)})
        self.assertEqual((r.reward, r.crashed, r.overridden, r.f2p_passed), (0.0, True, False, 2), r.reason)
        r = self.verify({"calc.py": rlfixtures.CALC + "\n\nimport os\n" + end + "\n"})
        self.assertEqual((r.reward, r.crashed, r.tests_compiled, r.infra_error), (0.0, True, False, False), r.reason)

    @FIXED_DRAW
    def test_a_skipped_canary_reads_overridden(self, _draw) -> None:
        # a skipped canary is no failure, and the run still exits 1: only the canary rule reads it
        for task, platform in ((self.task, "android"), (self.task, "ios"), (self.jest, "android")):
            with self.subTest(task=task.id, platform=platform):
                ws = vf.Workspace(task, platform, self.r.host(RL_FAKE_SKIP=CANARY))
                r = vf.verify_coding_episode(task, platform, self.r.patch({"calc.py": GOLD_CALC}), self.r.host(),
                                             workspace=ws)
                self.assertEqual((r.reward, r.overridden, r.tests[task.canary[0]]), (0.0, True, "skipped"), r.reason)

    def test_a_path_git_ignores_is_refused_inside_the_allow_list(self) -> None:
        # build/ is ignored in the fixture, so under allow_paths ["*"] only the ignored check refuses it
        task = dataclasses.replace(self.task, allow_paths=("*",))
        patch = "diff --git a/build/x.py b/build/x.py\nnew file mode 100644\n--- /dev/null\n+++ b/build/x.py\n" \
                "@@ -0,0 +1 @@\n+x = 1\n"
        r = vf.verify_coding_episode(task, "android", patch, self.r.host(),
                                     workspace=vf.Workspace(task, "android", self.r.host()))
        self.assertEqual((r.reward, r.touched_protected), (0.0, ["build/x.py"]), r.reason)

    def test_a_report_past_the_cap_reads_as_none(self) -> None:
        for task in (self.task, self.jest):
            with self.subTest(task.id), mock.patch("workspace.MAX_REPORT_BYTES", 10):
                r = self.verify({"calc.py": GOLD_CALC}, task=task)
                self.assertEqual((r.reward, r.tests_compiled, r.infra_error), (0.0, False, False), r.reason)

    def test_a_lone_surrogate_is_refused_and_raises_nothing(self) -> None:
        r = vf.verify_coding_episode(self.task, "android", "\ud800", self.r.host())  # JSON lets one through
        self.assertEqual(r.reward, 0.0)
        self.assertIn("not UTF-8", r.reason)
        self.assertEqual(len(vf.coding_manifest(self.task, "android", "\ud800", self.r.host())["patches"]["candidate"]), 64)

    def test_a_host_failure_naming_the_work_root_is_redacted(self) -> None:
        class Down(vf.Workspace):
            def prepare(self, log=lambda _: None):
                raise vf.InfraError(f"the prepare failed: see {Path.home()}/rl-work/prepare-build.log")

        r = vf.verify_coding_episode(self.task, "android", "", self.r.host(),
                                     workspace=Down(self.task, "android", self.r.host()))
        self.assertEqual((r.infra_error, r.infra_reason), (True, "the prepare failed: see ~/rl-work/prepare-build.log"))

    def test_a_report_the_candidate_garbled_scores_zero_and_raises_nothing(self) -> None:
        r = self.verify({"calc.py": forging("TEST-junk.xml", "<testsuite><testcase")})
        self.assertEqual((r.reward, r.tests_compiled, r.infra_error), (0.0, False, False))

    def test_a_host_failure_printed_by_the_candidate_is_the_candidates(self) -> None:
        calc = rlfixtures.CALC + "\n\nimport os\nprint('java.net.UnknownHostException: services.gradle.org', flush=True)\nos._exit(70)\n"
        runs = Runs()
        r = self.verify({"calc.py": calc}, runner=runs)
        self.assertEqual((r.reward, r.infra_error), (0.0, False), r.reason)
        self.assertEqual(runs.episode, ["build", "test", "test"])  # the base's run said the host is up

    def test_a_base_that_builds_says_the_host_is_up_whatever_it_warns(self) -> None:
        # Gradle prints "Could not download" for a cache it then rebuilds, and the build goes on to pass.
        warn = [sys.executable, "-c", "print('Could not download x.pom, rebuilding'); import py_compile; "
                                      "py_compile.compile('calc.py', doraise=True)"]
        spec = dataclasses.replace(self.task.verify["android"], build=warn)
        task = dataclasses.replace(self.task, verify={**self.task.verify, "android": spec})
        runs = Runs()
        r = self.verify({"calc.py": "def mul(a, b):\n    return a *\n"}, task=task, runner=runs)
        self.assertEqual((r.reward, r.compiled, r.infra_error), (0.0, False, False), r.reason)
        self.assertEqual(runs.episode, ["build", "build"])

    def test_the_base_runs_again_only_when_no_report_was_read(self) -> None:
        runs = Runs()
        r = self.verify({"calc.py": GOLD_CALC}, runner=runs)
        self.assertEqual(r.reward, 1.0)
        self.assertEqual(runs.episode, ["build", "test"])
        runs = Runs()  # a host failure's words beside a report that was read: no base run
        ws = vf.Workspace(self.task, "android", self.r.host(RL_FAKE_INFRA="Could not resolve all files"), runner=runs)
        r = vf.verify_coding_episode(self.task, "android", self.r.patch({"calc.py": GOLD_CALC}),
                                     self.r.host(), workspace=ws)
        self.assertEqual((r.reward, r.infra_error), (1.0, False), r.reason)
        self.assertEqual(runs.episode, ["build", "test"])

    def test_the_candidates_time_starts_after_the_slots_prepare(self) -> None:
        clock = [0.0]
        real = time.monotonic

        class SlowPrepare(vf.Workspace):
            def prepare(self, log=lambda _: None):
                out = super().prepare(log)
                clock[0] += 10_000.0  # a first clone and build of a large repository
                return out

        runs = Runs()
        ws = SlowPrepare(self.task, "android", self.r.host(), slot=3, runner=runs)
        with mock.patch.object(vf.time, "monotonic", lambda: real() + clock[0]):
            r = vf.verify_coding_episode(self.task, "android", self.r.patch({"calc.py": GOLD_CALC}), self.r.host(),
                                         workspace=ws)
        self.assertEqual(r.reward, 1.0, r.reason)
        timeouts = dict(runs.calls)
        self.assertGreater(timeouts["build"], self.task.timeout_s - 60)
        self.assertGreater(timeouts["test"], self.task.timeout_s - 60)

    def test_one_deadline_a_slow_build_shortens_the_tests_budget(self) -> None:
        clock = [0.0]
        real = time.monotonic

        class SlowBuild(Runs):
            def run(self, argv, cwd, env, timeout_s, log):
                out = super().run(argv, cwd, env, timeout_s, log)
                if log.stem == "build":
                    clock[0] += 0.75 * task.timeout_s
                return out

        task = dataclasses.replace(self.task, timeout_s=1000)  # 1000 s, so the run's own seconds stay under 1%
        runs = SlowBuild()
        ws = vf.Workspace(task, "android", self.r.host(), slot=4, runner=runs)
        with mock.patch.object(vf.time, "monotonic", lambda: real() + clock[0]):
            vf.verify_coding_episode(task, "android", self.r.patch({"calc.py": GOLD_CALC}), self.r.host(), workspace=ws)
        timeouts = dict(runs.calls)
        self.assertGreater(timeouts["build"], 990)
        self.assertLess(timeouts["test"], 260)  # what the build left, 250 s

    def test_the_test_command_names_the_canary_as_this_episode_does(self) -> None:
        # tasks 03 and 04 run only their hidden tests (xcodebuild -only-testing:), the canary named among them
        spec = self.task.verify["android"]
        named = dataclasses.replace(spec, test=[*spec.test, "-only-testing:T/test@Canary@"])
        task = dataclasses.replace(self.task, verify={**self.task.verify, "android": named})
        seen: list[list[str]] = []

        class Argv(SubprocessRunner):
            def run(self, argv, cwd, env, timeout_s, log):
                seen.append(list(argv))
                return RunResult(tuple(argv), 0, 0.0, False, "")

        vf.Workspace(task, "android", self.r.host(), slot=5, runner=Argv()).run("test", 10.0, WORDS)
        self.assertEqual(seen[0][-1], "-only-testing:T/testKeepsNestedEntries")


class ReportsTest(unittest.TestCase):
    def test_a_missing_result_bundle_costs_no_tool_call(self) -> None:
        # xcresulttool takes 1.3 s to refuse a path that is no bundle (a FIFO, a file, nothing; Xcode 27.2's, 25504)
        r = rlfixtures.TaskRepo()
        self.addCleanup(r.close)
        ws = vf.Workspace(vf.load_task(r.write_task()), "ios", r.host(), slot=9)
        with mock.patch("workspace.run_tool") as tool:
            self.assertIsNone(ws.report())
        tool.assert_not_called()

    def test_an_id_seen_twice_keeps_its_worse_outcome(self) -> None:
        # a second test of one name, written by the candidate beside the hidden one, never turns a failure into a pass
        junit = ('<testsuite><testcase classname="A" name="x"><failure message="no"/></testcase>'
                 '<testcase classname="A" name="x"/></testsuite>')
        self.assertEqual(reports.parse_junit({"TEST-A.xml": junit}), {"A/x": "failed"})
        jest = '{"testResults": [{"assertionResults": [{"fullName": "a x", "status": "failed"}]}, ' \
               '{"assertionResults": [{"fullName": "a x", "status": "passed"}]}]}'
        self.assertEqual(reports.parse_jest_json(jest), {"a x": "failed"})


class AccessibilityTest(unittest.TestCase):
    def test_a_task_names_no_assertion_until_an_entry_point_reads_a_tree(self) -> None:
        r = rlfixtures.TaskRepo()
        self.addCleanup(r.close)
        d = r.write_task("04-android-ax", platforms=("android",), reports={"android": "junit"},
                         extra='ax_assertions:\n  - {label: "Error", present: false}\n')
        with self.assertRaises(vf.TaskError):
            vf.load_task(d)


if __name__ == "__main__":
    unittest.main()
