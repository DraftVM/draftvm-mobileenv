"""The ten tasks of mobile-coding, offline: each loads under draftvm.rl.task.v1 (its licence, pinned commit,
test-only hidden tests, a reference fix that touches no test or build configuration), and the suite has its shape:
four iOS, three Android, three React Native on both.

    python3 -I mobileenv/tests/task_manifests_test.py
"""

from __future__ import annotations

import itertools
import os
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rlfixtures
import task_spec
import verifier as vf

SUITE = Path(__file__).resolve().parent.parent / "mobile-coding"


class SuiteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = vf.load_tasks(SUITE / "tasks")

    def test_ten_tasks_four_ios_three_android_three_on_both(self) -> None:
        kinds = [tuple(t.platforms) for t in self.tasks]
        self.assertEqual(len(self.tasks), 10)
        self.assertEqual(kinds.count(("ios",)), 4)
        self.assertEqual(kinds.count(("android",)), 3)
        self.assertEqual(sum(1 for k in kinds if set(k) == {"ios", "android"}), 3)

    def test_every_placeholder_a_manifest_may_name_has_a_value(self) -> None:
        # task_spec refuses any other name in a command, and values() fills these: one list, held so by this test
        host = vf.HostConfig(work_root=Path("/nonexistent"), host_id="t")
        for t in self.tasks:
            for p in t.platforms:
                self.assertEqual(sorted(vf.Workspace(t, p, host).values()), sorted(task_spec.PLACEHOLDERS), (t.id, p))

    def test_a_host_with_no_git_is_the_hosts_failure(self) -> None:
        # bounded and named, never a FileNotFoundError out of check-tasks or a grade
        with mock.patch.dict(os.environ, {"PATH": "/nonexistent"}), self.assertRaises(vf.InfraError):
            task_spec.patch_files("diff --git a/x b/x\n")

    def test_no_canary_name_is_a_hidden_tests(self) -> None:
        # every name the draw can make, in every form, against each task's own test ids: none is one of them
        for task in self.tasks:
            ids = set(task.fail_to_pass + task.pass_to_pass)
            for words in itertools.product(*task_spec.CANARY_WORDS):
                self.assertFalse({vf.fill_canary(c, words) for c in task.canary} & ids, (task.id, words))

    def test_the_canary_name_is_drawn_per_episode_and_never_says_canary(self) -> None:
        names = {vf.fill_canary("test@Canary@ @canary@ @canary words@", vf.canary_words()) for _ in range(200)}
        self.assertGreater(len(names), 100)
        self.assertFalse([n for n in names if "canary" in n.lower()])

    def test_ids_are_numbered_and_named_by_platform(self) -> None:
        for n, t in enumerate(self.tasks, 1):
            self.assertTrue(t.id.startswith(f"{n:02d}-"), t.id)
            kind = "rn" if len(t.platforms) == 2 else t.platforms[0]
            self.assertRegex(t.id, rf"^\d\d-{kind}-[a-z0-9-]+$")

    def test_each_report_fits_its_platform(self) -> None:
        for t in self.tasks:
            for p, spec in t.verify.items():
                with self.subTest(task=t.id, platform=p):
                    if len(t.platforms) == 2:
                        self.assertEqual(spec.report, "jest-json")
                    elif p == "ios":
                        self.assertEqual(spec.report, "xcresult")
                        self.assertIn("{destination}", " ".join(spec.test))
                    else:
                        self.assertEqual(spec.report, "junit")

    def test_licences_and_upstream_links(self) -> None:
        for t in self.tasks:
            with self.subTest(task=t.id):
                self.assertTrue(t.license.startswith("Apache-2.0"))
                if t.upstream:
                    self.assertRegex(t.upstream["url"], r"^https://github\.com/.+/(commit/[0-9a-f]{40}|pull/\d+)$")

    def test_prompts_name_no_hidden_test(self) -> None:
        for t in self.tasks:
            with self.subTest(task=t.id):
                words = len(t.prompt.split())
                self.assertTrue(20 <= words <= 400, words)
                for tid in t.fail_to_pass:
                    method = re.split(r"[/ ]", tid)[-1]
                    if len(method) > 12:
                        self.assertNotIn(method, t.prompt, "the prompt names a hidden test")
                self.assertNotRegex(t.prompt.lower(), r"draftvm")

    def test_patches_are_text_unified_diffs(self) -> None:
        for t in self.tasks:
            with self.subTest(task=t.id):
                for patch in (t.eval_patch, t.gold_patch):
                    self.assertTrue(patch.startswith("diff --git a/"), patch[:40])
                    self.assertTrue(patch.endswith("\n"))
                    self.assertNotIn("GIT binary patch", patch)

    def test_the_suite_readme_names_every_task(self) -> None:
        readme = (SUITE / "README.md").read_text(encoding="utf-8")
        for t in self.tasks:
            self.assertIn(t.id, readme)


if __name__ == "__main__":
    unittest.main()
