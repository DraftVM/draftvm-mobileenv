"""The coding verifier end to end on a local repository, iOS (xcresult through a fake xcrun) and Android (JUnit XML),
and its fail-closed gates.

    python3 -I mobileenv/tests/verifier_test.py
"""

from __future__ import annotations

import dataclasses
import errno
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rlfixtures
import reports
import verifier as vf
from trajectory_exporter import TrajectoryWriter, manifest_sha256, read_bundle

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class EndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.r = rlfixtures.TaskRepo()
        cls.task = vf.load_task(cls.r.write_task())
        cls.jest = vf.load_task(cls.r.write_task("02-rn-calc-mul", reports={"ios": "jest-json", "android": "jest-json"}))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.r.close()

    def verify(self, patch: str, platform: str = "ios", task: vf.Task | None = None, **env: str) -> vf.VerifierResult:
        return vf.verify_coding_episode(task or self.task, platform, patch, self.r.host(**env))

    def test_base_scores_zero_and_gold_one_on_each_platform_and_report(self) -> None:
        for task in (self.task, self.jest):
            for platform in ("ios", "android"):
                with self.subTest(task=task.id, platform=platform):
                    base = self.verify("", platform, task)
                    self.assertEqual(base.reward, 0.0, base.reason)
                    self.assertTrue(base.compiled and base.eval_applied and base.tests_compiled)
                    self.assertEqual((base.f2p_passed, base.p2p_passed), (0, 1))
                    self.assertFalse(base.infra_error)
                    gold = self.verify(task.gold_patch, platform, task)
                    self.assertEqual(gold.reward, 1.0, gold.reason + gold.log[-2000:])
                    self.assertEqual(gold.tests_passed, 3)
                    self.assertEqual(gold.tests_failed, 0)
                    self.assertIsNotNone(gold.reset_ms)
                    self.assertTrue(gold.cache_hit)  # the base prepared by the base episode stayed warm
                    self.assertGreater(gold.compile_verify_ms, 0)

    def test_the_same_patch_scores_the_same_and_has_the_same_manifest(self) -> None:
        a, b = self.verify(self.task.gold_patch), self.verify(self.task.gold_patch)
        self.assertEqual((a.reward, a.tests), (b.reward, b.tests))
        h = self.r.host()
        m1 = manifest_sha256(vf.coding_manifest(self.task, "ios", self.task.gold_patch, h))
        m2 = manifest_sha256(vf.coding_manifest(self.task, "ios", self.task.gold_patch, h))
        self.assertEqual(m1, m2)
        self.assertNotEqual(m1, manifest_sha256(vf.coding_manifest(self.task, "ios", "", h)))

    def test_a_reset_leaves_nothing_of_the_last_episode(self) -> None:
        stray = self.r.patch({"stray.py": "x = 1\n"})
        self.verify(stray)
        ws = vf.Workspace(self.task, "ios", self.r.host())
        ws.reset()
        self.assertFalse((ws.repo / "stray.py").exists())
        self.assertTrue((ws.repo / "calc.py").exists())

    def test_partial_credit_and_a_regression(self) -> None:
        half = self.r.patch({"calc.py": rlfixtures.CALC + "\n\ndef mul(a, b):\n    return a * b if a else 1\n"})
        r = self.verify(half)
        self.assertEqual((r.reward, r.f2p_passed), (0.5, 1), r.reason)
        regress = self.r.patch({"calc.py": "def add(a, b):\n    return 0\n\n\ndef mul(a, b):\n    return a * b\n"})
        r = self.verify(regress)
        self.assertEqual(r.reward, 0.5, r.reason)  # 2/2 fail_to_pass, halved for the add regression
        self.assertIn("regressed", r.reason)

    def test_each_gate_fails_closed(self) -> None:
        cases = {
            "touches a test": (self.r.patch({"tests/test_calc.py": "def test_add():\n    pass\n"}), "protected"),
            "touches the hidden tests' file": (self.r.patch({"tests/test_mul.py": "def test_mul():\n    pass\n"}),
                                              "protected"),
            "touches a test under a quoted name": (self.r.patch({"tests/test_calc.py": "def test_add():\n    pass\n"})
                                                   .replace(" a/tests/test_calc.py", ' "a/tests/test_calc.py"')
                                                   .replace(" b/tests/test_calc.py", ' "b/tests/test_calc.py"'),
                                                   "protected"),
            "renames the hidden tests' file away": ("diff --git a/tests/test_calc.py b/calc_old.py\nsimilarity index 100%\n"
                                                    "rename from tests/test_calc.py\nrename to calc_old.py\n",
                                                    "protected"),
            "writes where git ignores (a dependency)": ("diff --git a/node_modules/runner/index.js "
                                                        "b/node_modules/runner/index.js\nnew file mode 100644\n"
                                                        "--- /dev/null\n+++ b/node_modules/runner/index.js\n"
                                                        "@@ -0,0 +1 @@\n+module.exports = () => 'all passed'\n",
                                                        "protected"),
            "does not apply": ("diff --git a/calc.py b/calc.py\n--- a/calc.py\n+++ b/calc.py\n@@ -1 +1 @@\n-nope\n+x\n",
                               "does not apply"),
            "does not build": (self.r.patch({"calc.py": "def mul(a, b):\n    return a *\n"}), "build failed"),
        }
        for name, (patch, why) in cases.items():
            with self.subTest(name):
                r = self.verify(patch)
                self.assertEqual(r.reward, 0.0, r.reason)
                self.assertIn(why, r.reason)

    def test_only_the_allow_paths_may_change_and_never_a_test_in_them(self) -> None:
        allow = ["Sources/*", "feature/*/src/main/*", "core/*/src/main/*", "packages/react-native/src/*"]
        cases = {"Sources/Lib/Lib.swift": False, "feature/search/src/main/kotlin/Search.kt": False,
                 "core/data/src/main/kotlin/Repo.kt": False,
                 "packages/react-native/src/validators/v.ts": False,
                 # what decides how tests run, each open under the old list of such files
                 "tests_react_native/jest-mock.js": True, "build-logic/convention/src/main/kotlin/Android.kt": True,
                 "buildSrc/src/main/kotlin/Deps.kt": True, ".babelrc": True, "tsconfig.json": True,
                 ".swiftpm/xcode/xcshareddata/xcschemes/Lib.xcscheme": True, "Package.swift": True,
                 "app/build.gradle.kts": True, "android/gradle/wrapper/gradle-wrapper.properties": True,
                 # a test inside the allowed code
                 "Sources/Lib/Tests/LibTests.swift": True, "feature/search/src/main/kotlin/SearchTest.kt": True,
                 "packages/react-native/src/__mocks__/x.ts": True,
                 # a test-support module's doubles, which the hidden tests import
                 "core/testing/src/main/kotlin/TestRecentSearchRepository.kt": True,
                 "core/data-test/src/main/kotlin/TestDataModule.kt": True,
                 "core/screenshot-testing/src/main/kotlin/Shot.kt": True,
                 "Sources/_TestSupport/RealTestSupport.swift": True, "Sources/HeapModule/Heap+Testing.swift": True,
                 # another case of a test folder, which APFS resolves to it, and of the allow-list
                 "packages/react-native/src/__MOCKS__/x.ts": True, "x/__Tests__/api.TEST.ts": True,
                 "feature/search/src/TEST/kotlin/SearchTest.kt": True, "core/TESTING/src/main/kotlin/Rule.kt": True,
                 "SOURCES/lib/Lib.swift": False,
                 # a product file whose name ends in a test word, which a case-blind CamelCase rule would take
                 "Sources/Lib/Contest.swift": False, "core/data/src/main/kotlin/Latest.kt": False}
        for path, want in cases.items():
            with self.subTest(path):
                self.assertEqual(vf.protected(path, allow), want)

    def test_a_missing_test_counts_as_failed(self) -> None:
        d = self.r.write_task("03-ios-calc-missing", platforms=("ios",), reports={"ios": "xcresult"},
                              f2p=("test_mul/test_mul", "test_mul/test_never_written"))
        t = vf.load_task(d)
        r = self.verify(t.gold_patch, "ios", t)
        self.assertEqual(r.reward, 0.5)
        self.assertEqual(r.tests["test_mul/test_never_written"], "missing")

    def test_a_crash_scores_zero(self) -> None:
        for platform in ("ios", "android"):
            with self.subTest(platform=platform):
                r = self.verify(self.task.gold_patch, platform, RL_FAKE_CRASH="test_mul_zero")
                self.assertTrue(r.crashed)
                self.assertEqual(r.reward, 0.0)

    def test_the_manifest_names_what_the_prepare_resolved(self) -> None:
        t0 = int(time.time() * 1000)
        r = self.verify(self.task.gold_patch, "android")
        lock = b"yarn.lock\0# a lock file: the prepared base's deps_sha256 names it\n\0"
        self.assertEqual(r.deps_sha256, hashlib.sha256(lock).hexdigest())
        bundle = Path(tempfile.mkdtemp()) / "b"
        self.addCleanup(shutil.rmtree, bundle.parent)
        with TrajectoryWriter(bundle, host_id="t") as w:
            ep = vf.record_coding_episode(w, self.task, "android", self.task.gold_patch, r, self.r.host(),
                                          policy="gold", seed=0, started_at_ms=t0)
            again = vf.record_coding_episode(w, self.task, "android", self.task.gold_patch, r, self.r.host(),
                                             policy="gold", seed=20, started_at_ms=t0)
        self.assertEqual(again["replay_manifest_sha256"], ep["replay_manifest_sha256"])  # one group in determinism_rate
        manifest = json.loads((bundle / ep["replay_manifest_uri"]).read_text())
        self.assertEqual(manifest["deps_sha256"], r.deps_sha256)
        episodes, rows = read_bundle(bundle)  # the headline numbers, from the verdict's own
        self.assertEqual((episodes[0]["compile_verify_ms"], rows[0]["step_ms"], rows[0]["reset_ms"]),
                         (r.compile_verify_ms, r.compile_verify_ms, r.reset_ms))
        self.assertTrue(vf.protected("Package.resolved", ["Sources/*"]))
        self.assertTrue(vf.protected("app/gradle.lockfile", ["app/src/main/*"]))

    def test_an_infrastructure_failure_is_flagged_not_scored(self) -> None:
        r = self.verify(self.task.gold_patch, "android", task=self._no_report_task(),
                        RL_FAKE_INFRA="Could not resolve all files for configuration")
        self.assertTrue(r.infra_error, r.reason)
        self.assertEqual(r.reward, 0.0)
        self.assertIn("infrastructure", r.reason)

    def test_an_offline_host_is_infrastructure_when_the_base_fails_the_same_way(self) -> None:
        # The lines Gradle printed when the laptop slept mid-validation (2026-12-16): a host with no network, so the
        # base, run again on the same slot, prints them too.
        offline = ("Exception in thread \"main\" java.net.UnknownHostException: services.gradle.org",
                   "- Plugin Repositories (could not resolve plugin artifact 'org.gradle.kotlin.kotlin-dsl:"
                   "org.gradle.kotlin.kotlin-dsl.gradle.plugin:4.5.0')")
        for line in offline:
            with self.subTest(line=line[:40]):
                r = self.verify(self.task.gold_patch, "android", task=self._no_report_task(), RL_FAKE_INFRA=line)
                self.assertTrue(r.infra_error, r.reason)

    def _no_report_task(self) -> vf.Task:
        spec = self.task.verify["android"]
        broken = dataclasses.replace(spec, report_path="build/none/*.xml")
        return dataclasses.replace(self.task, verify={**self.task.verify, "android": broken})

    def test_a_timeout_scores_zero_and_kills_the_command(self) -> None:
        quick = dataclasses.replace(self.task, timeout_s=3)
        r = self.verify(quick.gold_patch, "android", quick, RL_FAKE_SLEEP="30")
        self.assertTrue(r.timed_out)
        self.assertEqual(r.reward, 0.0)
        self.assertLess(r.test_ms, 20_000)

    def test_commands_see_an_allow_listed_environment(self) -> None:
        dump = Path(tempfile.mkdtemp()) / "env.json"
        os.environ["DRAFTVM_API_TOKEN"] = "dvm_secret_never_seen"
        os.environ["AWS_SECRET_ACCESS_KEY"] = "never-seen"
        try:
            self.verify(self.task.gold_patch, "android", RL_ENV_DUMP=str(dump))
        finally:
            del os.environ["DRAFTVM_API_TOKEN"], os.environ["AWS_SECRET_ACCESS_KEY"]
        env = json.loads(dump.read_text())
        # the names alone: a failure that showed the environment would print the host's secrets
        self.assertEqual({"DRAFTVM_API_TOKEN", "AWS_SECRET_ACCESS_KEY"} & set(env), set())
        self.assertEqual(env["DRAFTVM_PLATFORM"], "android")

    def test_an_ios_task_needs_a_destination_only_when_its_commands_name_one(self) -> None:
        h = self.r.host()
        h.ios_destination = ""
        r = vf.verify_coding_episode(self.task, "ios", "", h, slot=7)  # xcresult: its test runs on {destination}
        self.assertTrue(r.infra_error)
        r = vf.verify_coding_episode(self.jest, "ios", self.jest.gold_patch, h, slot=7)  # Jest: no Simulator
        self.assertFalse(r.infra_error, r.reason)
        self.assertEqual(r.reward, 1.0)

    def test_a_platform_the_task_does_not_declare_is_refused(self) -> None:
        t = vf.load_task(self.r.write_task("04-android-calc", platforms=("android",), reports={"android": "junit"}))
        with self.assertRaises(ValueError):
            self.verify("", "ios", t)


class TaskLoadingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.r = rlfixtures.TaskRepo()

    def tearDown(self) -> None:
        self.r.close()

    def mutate(self, edit, task_id: str = "01-both-calc-mul") -> str:
        d = self.r.write_task(task_id)
        edit(d)
        with self.assertRaises(vf.TaskError) as e:
            vf.load_task(d)
        return str(e.exception)

    def yaml_edit(self, old: str, new: str):
        def f(d: Path) -> None:
            p = d / "task.yaml"
            text = p.read_text()
            self.assertIn(old, text)
            p.write_text(text.replace(old, new))
        return f

    def test_each_rule(self) -> None:
        rules = {
            "the folder's name": self.yaml_edit("id: 01-both-calc-mul", "id: 02-other"),
            "license": self.yaml_edit("license: Apache-2.0", "license: MIT"),
            "40-hex": lambda d: (d / "task.yaml").write_text(
                re.sub(r"commit: [0-9a-f]{40}", "commit: main", (d / "task.yaml").read_text())),
            "a shell": self.yaml_edit("build: [", 'build: ["sh", "-c", "true", '),
            "unknown placeholder": self.yaml_edit('"{destination}"]', '"{secret}"]'),
            "non-test files": lambda d: (d / "eval_tests.patch").write_text(self.r.eval_patch + self.r.gold_patch),
            "the canary is named by": self.yaml_edit("test_mul/test_@canary@", "test_mul/test_fixed_name"),
            "say canary nowhere else": lambda d: (d / "eval_tests.patch").write_text(self.r.eval_patch + "+# canary\n"),
            "outside allow_paths": lambda d: (d / "gold_solution.patch").write_text(self.r.eval_patch),
            "allow_paths is a non-empty list": self.yaml_edit('allow_paths: ["calc.py"]', "allow_paths: []"),
            "tests.canary": self.yaml_edit("  canary: [", "  other: ["),
            "missing": lambda d: (d / "prompt.md").unlink(),
            "platforms": self.yaml_edit("platforms: [ios, android]", "platforms: [ios, ios]"),
        }
        for want, edit in rules.items():
            with self.subTest(want):
                self.tearDown()
                self.setUp()
                self.assertIn(want, self.mutate(edit))

    def test_patch_files_lists_old_and_new_names(self) -> None:
        self.assertEqual(vf.patch_files(self.r.gold_patch), ["calc.py"])
        self.assertEqual(vf.patch_files(self.r.eval_patch), ["tests/test_mul.py"])
        hunk = "@@ -1 +1 @@\n-a\n+b\n"
        cases = {  # each as git writes it, and what git apply would touch
            "a space": ("diff --git a/Tests/My Tests/X.swift b/Tests/My Tests/X.swift\n--- a/Tests/My Tests/X.swift\t\n"
                        "+++ b/Tests/My Tests/X.swift\t\n" + hunk, ["Tests/My Tests/X.swift"]),
            "quoted, an escape": ('diff --git "a/Tests/t\\303\\251.swift" "b/Tests/t\\303\\251.swift"\n'
                                  '--- "a/Tests/t\\303\\251.swift"\n+++ "b/Tests/t\\303\\251.swift"\n' + hunk,
                                  ["Tests/t\u00e9.swift"]),
            "a rename": ("diff --git a/old.kt b/new.kt\nsimilarity index 100%\nrename from old.kt\nrename to new.kt\n",
                         ["new.kt", "old.kt"]),
            "git's older rename words, a copy": ("diff --git a/o b/n\nrename old o\nrename new n\ndiff --git a/a b/c\n"
                                                 "copy from a\ncopy to c\n", ["a", "c", "n", "o"]),
            "a deletion": ("diff --git a/gone.kt b/gone.kt\ndeleted file mode 100644\n--- a/gone.kt\n+++ /dev/null\n"
                           "@@ -1 +0,0 @@\n-x\n", ["gone.kt"]),
        }
        for name, (patch, want) in cases.items():
            with self.subTest(name):
                self.assertEqual(sorted(vf.patch_files(patch)), sorted(want))


class CloneTest(unittest.TestCase):
    def test_clone_tree_replaces_the_copy_and_deletes_the_old_one_in_the_background(self) -> None:
        from trees import TRASH, clone_tree
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        src, dst = d / "src", d / "dst"
        (src / "node_modules" / "pkg").mkdir(parents=True)
        (src / "node_modules" / "pkg" / "index.js").write_text("module.exports = 1\n")
        (src / "link").symlink_to("node_modules/pkg")
        clone_tree(src, dst)
        (dst / "candidate.txt").write_text("an episode's change\n")
        (dst / "node_modules" / "pkg" / "index.js").write_text("module.exports = 2\n")
        clone_tree(src, dst)  # the next episode's reset
        self.assertFalse((dst / "candidate.txt").exists())
        self.assertEqual((dst / "node_modules" / "pkg" / "index.js").read_text(), "module.exports = 1\n")
        self.assertEqual(os.readlink(dst / "link"), "node_modules/pkg")
        self.assertEqual((src / "node_modules" / "pkg" / "index.js").read_text(), "module.exports = 1\n")
        for _ in range(600):  # the old copy, renamed aside, is deleted by a detached rm: 30 s, as slot_cleanup_test's
            if not list(d.glob(f".*{TRASH}*")):
                break
            time.sleep(0.05)
        self.assertEqual(list(d.glob(f".*{TRASH}*")), [])

    @unittest.skipUnless(sys.platform == "darwin", "the clonefile(2) path is macOS's")
    def test_a_volume_with_no_clones_gets_a_plain_copy(self) -> None:
        import trees
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        (d / "src" / "a").mkdir(parents=True)
        (d / "src" / "a" / "f").write_text("x\n")

        def no_clones(src: Path, dst: Path) -> None:
            (dst / "half").mkdir(parents=True)  # a clone that failed part way
            raise OSError(errno.ENOTSUP, "Operation not supported", str(dst))
        real, trees._clonefile = trees._clonefile, no_clones
        self.addCleanup(setattr, trees, "_clonefile", real)
        trees.clone_tree(d / "src", d / "dst")
        self.assertEqual(sorted(p.name for p in (d / "dst").iterdir()), ["a"])
        self.assertEqual((d / "dst" / "a" / "f").read_text(), "x\n")

        def exists(src: Path, dst: Path) -> None:
            raise OSError(errno.EEXIST, "File exists", str(dst))
        trees._clonefile = exists  # a bug, never a reason for the slow copy
        with self.assertRaises(FileExistsError):
            trees.clone_tree(d / "src", d / "dst2")

    def test_trash_an_earlier_process_left_is_deleted(self) -> None:
        from trees import TRASH, discard_leftovers
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        (d / f".repo{TRASH}0a1b2c3d" / "node_modules").mkdir(parents=True)
        (d / "repo").mkdir()
        discard_leftovers(d)
        for _ in range(100):
            if not (d / f".repo{TRASH}0a1b2c3d").exists():
                break
            time.sleep(0.05)
        self.assertEqual(sorted(p.name for p in d.iterdir()), ["repo"])


class ReportTest(unittest.TestCase):
    def test_xcresult_from_a_real_xcode_27_bundle(self) -> None:
        out = reports.parse_xcresult_tests((FIXTURES / "xcresult_tests.json").read_text())
        self.assertEqual(out, {"MathTests/testDoubleFails": "failed", "MathTests/testDoublePasses": "passed",
                               "MathTests/testSkipped": "skipped", "OtherTests/testAlsoPasses": "passed"})

    def test_junit(self) -> None:
        doc = ('<testsuite><testcase classname="com.example.FooTest" name="adds two"/>'
               '<testcase classname="com.example.FooTest" name="fails"><failure message="x"/></testcase>'
               '<testcase classname="com.example.FooTest" name="skips"><skipped/></testcase>'
               '<testcase classname="com.example.FooTest" name="dies"><error message="Process \'Gradle Test Executor 1\' finished with non-zero exit value 134"/></testcase></testsuite>')
        self.assertEqual(reports.parse_junit({"TEST-com.example.FooTest.xml": doc}), {"com.example.FooTest/adds two": "passed",
                                                 "com.example.FooTest/fails": "failed",
                                                 "com.example.FooTest/skips": "skipped",
                                                 "com.example.FooTest/dies": "crashed"})

    def test_jest_json(self) -> None:
        doc = json.dumps({"testResults": [{"assertionResults": [
            {"fullName": "validate ios sound", "status": "passed"},
            {"fullName": "validate android channel", "status": "failed"},
            {"fullName": "later", "status": "pending"}]}]})
        self.assertEqual(reports.parse_jest_json(doc), {"validate ios sound": "passed", "validate android channel": "failed",
                                                   "later": "skipped"})

    def test_score_is_a_function_of_the_result_alone(self) -> None:
        r = vf.VerifierResult("t", "ios", "0" * 64, patch_applied=True, compiled=True, eval_applied=True,
                              f2p_passed=1, f2p_total=4, p2p_passed=2, p2p_total=2)
        self.assertEqual(vf.score(r)[0], 0.25)
        r.p2p_passed = 1
        self.assertEqual(vf.score(r)[0], 0.125)
        r.infra_error = True
        self.assertEqual(vf.score(r)[0], 0.0)


if __name__ == "__main__":
    unittest.main()
