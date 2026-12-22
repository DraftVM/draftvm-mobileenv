"""The draftvm.rl.trajectory.v1 exporter: the Parquet round trip on iOS and Android rows, the schema in one file, the
replay manifest's hash, redaction, the artifact stores and summary.json's numbers.

    python3 -I mobileenv/tests/trajectory_exporter_test.py
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rlfixtures  # puts mobileenv on the path
import trajectory_exporter as te

VERIFIER = {"patch_sha256": "a" * 64, "reward": 1.0, "compiled": True, "compile_ms": 1200.0, "tests_passed": 3,
            "tests_failed": 0, "crashed": False, "timed_out": False, "infra_error": False, "reset_ms": 80.0,
            "compile_verify_ms": 4000.0, "cache_hit": True,
            "reward_components": {"version": "coding.v1", "f2p_passed": 2, "f2p_total": 2}}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Clock:
    def __init__(self, t: float = 1_800_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def tick(self, s: float) -> None:
        self.t += s


class WriterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="rl-bundle-"))
        self.clock = Clock()

    def tearDown(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)

    def writer(self, **kw) -> te.TrajectoryWriter:
        return te.TrajectoryWriter(self.dir / "b", host_id="mac-mini", run_id="run-test", clock=self.clock, **kw)

    def coding(self, w: te.TrajectoryWriter, platform: str, policy: str, reward: float, patch: str = "",
               infra: bool = False) -> dict:
        v = {**VERIFIER, "reward": reward, "infra_error": infra, "patch_sha256": _sha(patch)}
        t0 = w.now_ms()
        self.clock.tick(5)  # the verification
        ep = w.begin_episode(task_id=f"01-{platform}-demo", platform=platform, episode_kind="coding", policy=policy,
                             seed=0, started_at_ms=t0)
        ep.add_step(action_type="submit_patch", action_payload={"patch": patch}, reward_total=reward,
                    reward_components=v["reward_components"], terminated=True, truncated=False, infra_error=infra,
                    verifier=v, reset_ms=v["reset_ms"], step_ms=v["compile_verify_ms"], cache_hit=v["cache_hit"],
                    build_log_uri=ep.log_artifact("build.log", "ok\n"))
        return ep.end(manifest={"repo": {"url": "https://github.com/o/r", "commit": "c" * 40},
                                "patches": {"candidate": _sha(patch)}}, verifier=v, compile_verify_ms=v["compile_verify_ms"])

    def test_parquet_round_trip_on_both_platforms(self) -> None:
        with self.writer() as w:
            for p in ("ios", "android"):
                self.coding(w, p, "base", 0.0)
                self.coding(w, p, "gold", 1.0, "diff --git a/x b/x\n")
            ep = w.begin_episode(task_id="interactive-demo", platform="android", episode_kind="interactive",
                                 policy="scripted", seed=7)
            for i in range(3):
                self.clock.tick(1)
                ep.add_step(action_type="tap", action_payload={"action": "tap", "args": {"x": 1, "y": 2}},
                            reward_total=1.0 if i == 2 else 0.0, reward_components={"ax": []}, terminated=i == 2,
                            truncated=False, screenshot=rlfixtures.tiny_jpeg(4, 8),
                            ax_tree=[{"role": "SecureTextField", "label": "token=abc123", "value": "hunter2"}],
                            app_logs="token=abc123 started",
                            reset_ms=900.0 if i == 0 else None, step_ms=150.0 + i)
            ep.end(manifest={"device": {"platform": "android", "type": "Pixel 9"}, "actions": []})
        episodes, rows = te.read_bundle(self.dir / "b")
        self.assertEqual(len(episodes), 5)
        self.assertEqual(len(rows), 7)
        self.assertEqual({r["platform"] for r in rows}, {"ios", "android"})
        inter = [r for r in rows if r["episode_kind"] == "interactive"]
        self.assertEqual([r["step_idx"] for r in inter], [0, 1, 2])
        self.assertEqual(inter[0]["obs_app_logs"], "token=[REDACTED] started")
        self.assertEqual(json.loads(inter[0]["obs_ax_tree_json"]),
                         [{"role": "SecureTextField", "id": "", "label": "token=[REDACTED]", "value": ""}])
        shot = self.dir / "b" / inter[0]["obs_screenshot_uri"]
        self.assertEqual(shot.read_bytes(), rlfixtures.tiny_jpeg(4, 8))
        self.assertTrue(inter[0]["obs_screenshot_uri"].startswith("artifacts/run-test/interactive-demo/android/"))
        gold = [r for r in rows if r["action_type"] == "submit_patch" and r["reward_total"] == 1.0][0]
        self.assertEqual(json.loads(gold["action_payload_json"])["patch"], "diff --git a/x b/x\n")
        self.assertEqual(json.loads(gold["reward_components_json"])["version"], "coding.v1")
        self.assertTrue((self.dir / "b" / gold["build_log_uri"]).exists())
        manifest = self.dir / "b" / episodes[1]["replay_manifest_uri"]
        self.assertEqual(te.manifest_sha256(json.loads(manifest.read_text())), episodes[1]["replay_manifest_sha256"])

    def test_the_dataset_loads_with_hugging_face_datasets_when_installed(self) -> None:
        try:
            import datasets
        except ImportError:
            self.skipTest("datasets is not installed: pip install datasets")
        with self.writer() as w:
            self.coding(w, "ios", "gold", 1.0)
            self.coding(w, "android", "gold", 1.0)
        ds = datasets.load_dataset("parquet", data_files=str(self.dir / "b" / "trajectories.parquet"), split="train")
        self.assertEqual(ds.num_rows, 2)
        self.assertEqual(sorted(ds["platform"]), ["android", "ios"])

    def test_the_arrow_schema_is_the_json_schemas(self) -> None:
        schema = te.load_schema()
        arrow = te.arrow_schema(schema)
        self.assertEqual(arrow.names, list(schema["properties"]))
        for f in arrow:
            self.assertEqual(f.nullable, f.name not in schema["required"], f.name)
        issue_fields = ("episode_id task_id platform seed step_idx timestamp_ms obs_screenshot_uri obs_ax_tree_json "
                        "obs_app_logs action_type action_payload_json verifier_compiled verifier_compile_ms "
                        "verifier_tests_passed verifier_tests_failed verifier_crashed verifier_ax_assertions_json "
                        "reward_total reward_components_json terminated truncated reset_ms step_ms cache_hit "
                        "build_log_uri replay_manifest_sha256").split()
        self.assertEqual([f for f in issue_fields if f not in arrow.names], [])

    def test_a_bad_row_is_refused_before_it_is_written(self) -> None:
        w = self.writer()
        ep = w.begin_episode(task_id="t", platform="ios", episode_kind="coding", policy="p")
        ep.add_step(action_type="submit_patch", action_payload={}, reward_total=1.5, reward_components={},
                    terminated=True, truncated=False)
        with self.assertRaises(ValueError) as e:
            ep.end(manifest={})
        self.assertIn("above 1", str(e.exception))
        self.assertEqual((self.dir / "b" / "episodes.jsonl").read_text(), "")

    def test_a_bundle_folder_holds_one_run_and_an_empty_run_still_loads(self) -> None:
        self.writer().close()
        self.assertEqual(te.read_bundle(self.dir / "b"), ([], []))
        with self.assertRaises(FileExistsError):
            self.writer()
        with self.assertRaises(ValueError):
            te.TrajectoryWriter(self.dir / "c", host_id="ada's mac")

    def test_a_line_break_inside_a_text_does_not_break_the_file(self) -> None:
        with self.writer() as w:
            ep = w.begin_episode(task_id="t", platform="ios", episode_kind="coding", policy="two\u2028lines")
            ep.end(manifest={})
        self.assertEqual([e["policy"] for e in te.read_bundle(self.dir / "b")[0]], ["two\u2028lines"])

    def test_summary_by_platform(self) -> None:
        with self.writer() as w:
            for p in ("ios", "android"):
                for _ in range(2):
                    self.coding(w, p, "base", 0.0)
                    self.coding(w, p, "gold", 1.0, "g")
            self.coding(w, "android", "gold", 0.0, "g", infra=True)
        s = json.loads((self.dir / "b" / "summary.json").read_text())
        ios, android = s["by_platform"]["ios"], s["by_platform"]["android"]
        self.assertEqual(ios["episodes"], 4)
        self.assertEqual(ios["reset_p50_ms"], 80.0)
        self.assertEqual(ios["compile_verify_p50_ms"], 4000.0)
        self.assertEqual(ios["step_p50_ms"], 4000.0)  # read from the rows the writer kept
        self.assertEqual(ios["infra_error_rate"], 0.0)
        self.assertEqual(ios["determinism_rate"], 1.0)  # base twice the same, gold twice the same
        self.assertEqual(ios["determinism_groups"], 2)
        self.assertEqual(android["determinism_rate"], 1.0)  # gold's infrastructure repeat, 0.0, is no reward to compare
        self.assertEqual(ios["solved_rate"], 0.5)
        self.assertEqual(android["infra_error_rate"], 0.2)  # 1 of 5, and never scored
        self.assertEqual(android["reward_mean"], 0.5)
        self.assertEqual(s["overall"]["episodes"], 9)
        self.assertIn("ios/coding", s["by_platform_kind"])
        self.assertEqual(ios["rollouts_per_hour_per_host"], 720.0)  # 5 s an episode
        self.assertEqual(s["run_id"], "run-test")

    def test_an_episode_whose_rows_fail_is_in_neither_file(self) -> None:
        with self.writer() as w:
            self.coding(w, "ios", "gold", 1.0, "g")
            with mock.patch.object(te, "arrow_schema", side_effect=ValueError("a row Parquet refuses")):
                with self.assertRaises(ValueError):
                    self.coding(w, "ios", "gold", 1.0, "g")
            # a line no UTF-8 can hold, whose row Parquet takes: it fails before either
            with mock.patch.dict(VERIFIER, touched_protected=["\udcff"]), self.assertRaises(UnicodeEncodeError):
                self.coding(w, "ios", "gold", 1.0, "g")
        episodes, rows = te.read_bundle(self.dir / "b")
        self.assertEqual((len(episodes), len(rows)), (1, 1))

    def test_an_episode_after_the_close_touches_neither_file(self) -> None:
        # a server's step its shutdown outran wrote a Parquet with no footer
        # and one begun after it wrote its logs into the closed bundle
        with self.writer() as w:
            begun = w.begin_episode(task_id="01-ios-demo", platform="ios", episode_kind="coding", policy="gold")
        files = sorted((self.dir / "b").rglob("*"))
        with self.assertRaises(RuntimeError):
            self.coding(w, "ios", "gold", 1.0, "g")
        with self.assertRaises(RuntimeError):
            begun.end(manifest={"repo": {"url": "https://github.com/o/r", "commit": "c" * 40}})
        self.assertEqual(sorted((self.dir / "b").rglob("*")), files)
        episodes, rows = te.read_bundle(self.dir / "b")
        self.assertEqual((len(episodes), len(rows)), (0, 0))

    def test_rollouts_per_hour_count_the_time_episodes_ran(self) -> None:
        with self.writer() as w:
            first = self.coding(w, "ios", "gold", 1.0, "g")
            self.assertEqual(first["ended_at_ms"] - first["started_at_ms"], 5000)  # the verification, not the record
            self.clock.tick(100)  # the next task's prepare
            self.coding(w, "android", "gold", 1.0, "g")
            self.coding(w, "android", "gold", 1.0, "g")
            self.coding(w, "ios", "gold", 1.0, "g")
        s = json.loads((self.dir / "b" / "summary.json").read_text())
        self.assertEqual(s["by_platform"]["ios"]["rollouts_per_hour_per_host"], 720.0)  # 2 in 10 s, not 2 in 120 s
        self.assertEqual(s["by_platform"]["android"]["rollouts_per_hour_per_host"], 720.0)
        self.assertEqual(s["overall"]["rollouts_per_hour_per_host"], 720.0)
        with te.TrajectoryWriter(self.dir / "c", host_id="mac-mini", run_id="run-c", clock=self.clock) as w:
            # an infrastructure episode spends its 5 s and gives a trainer nothing
            self.coding(w, "ios", "gold", 1.0, "g")
            self.coding(w, "ios", "gold", 0.0, "g", infra=True)
        c = json.loads((self.dir / "c" / "summary.json").read_text())
        self.assertEqual(c["overall"]["rollouts_per_hour_per_host"], 360.0)
        # two slots at once: 0 to 10 s and 5 to 15 s, and 6 to 8 s inside them, ran 3 episodes in 15 s
        from trajectory_summary import _busy_ms
        self.assertEqual(_busy_ms([{"started_at_ms": 0, "ended_at_ms": 10_000},
                                   {"started_at_ms": 5_000, "ended_at_ms": 15_000},
                                   {"started_at_ms": 6_000, "ended_at_ms": 8_000},
                                   {"started_at_ms": 20_000, "ended_at_ms": 21_000}]), 16_000)


class PureTest(unittest.TestCase):
    def test_manifest_hash_is_canonical(self) -> None:
        a = {"b": 1, "a": {"y": [1, 2], "x": "é"}}
        b = {"a": {"x": "é", "y": [1, 2]}, "b": 1}
        self.assertEqual(te.manifest_sha256(a), te.manifest_sha256(b))
        self.assertEqual(te.canonical_json(a), '{"a":{"x":"é","y":[1,2]},"b":1}')
        # a known vector, so another implementation can check itself against this one
        self.assertEqual(te.manifest_sha256({"schema": "draftvm.rl.replay.v1", "seed": 0}),
                         "a0f8651c83824448bf30163e4ca15e4d8705897df378022e3d8f286872bd44ed")
        self.assertNotEqual(te.manifest_sha256({"seed": 0}), te.manifest_sha256({"seed": 1}))

    def test_redaction(self) -> None:
        home = os.path.expanduser("~")
        cases = {
            "Authorization: Bearer abc.def.ghi": "Authorization: Bearer [REDACTED]",
            "curl -H 'authorization: token ghp_" + "a" * 36 + "'": "curl -H 'authorization: token [REDACTED]'",
            "key AKIA" + "ABCDEFGHIJKLMNOP here": "key [REDACTED AWS KEY] here",  # split: the repo's secret scan
            "push with ghp_" + "b" * 36: "push with [REDACTED GITHUB TOKEN]",
            "DRAFTVM_TOKEN dvs_abcdefgh1234": "DRAFTVM_TOKEN [REDACTED DRAFTVM TOKEN]",
            "aws_secret_access_key = wJalrXUtnFEMI": "aws_secret_access_key = [REDACTED]",
            "PASSWORD: \"hunter2\"": "PASSWORD: \"[REDACTED]\"",
            "https://user:pw@git.example.com/x.git": "https://[REDACTED]@git.example.com/x.git",
            "mail ada@example.com now": "mail [REDACTED EMAIL] now",
            "/Users/ada/src/App.swift:3: error": "/Users/[user]/src/App.swift:3: error",
            "/home/ada/.gradle/caches": "/home/[user]/.gradle/caches",
            f"{home}/work/x.kt": "~/work/x.kt",
            "-----BEGIN RSA " + "PRIVATE KEY-----\nMIIE\n-----END RSA " + "PRIVATE KEY-----": "[REDACTED PRIVATE KEY]",
            "log -----BEGIN " + "PRIVATE KEY-----\nMIIE, cut here": "log [REDACTED PRIVATE KEY]",
            "host token dvh_abcdefghijklmnop": "host token [REDACTED DRAFTVM TOKEN]",
            # one secret, two patterns: the second leaves the first's mark whole
            "DRAFTVM_API_TOKEN=dvm_abcdefgh12345678": "DRAFTVM_API_TOKEN=[REDACTED DRAFTVM TOKEN]",
            "https://x-access-token:ghs_" + "A" * 24 + "@github.com/o/r":
                "https://x-access-token:[REDACTED GITHUB TOKEN]@github.com/o/r",
            "Built by Adas-MacBook-Pro.local": "Built by [host].local",
            "Compiling Lib.swift (12 of 40)": "Compiling Lib.swift (12 of 40)",
            "/Users/Shared/Xcode/x": "/Users/Shared/Xcode/x",
        }
        for src, want in cases.items():
            with self.subTest(src=src):
                self.assertEqual(te.redact(src), want)
                self.assertEqual(te.redact(te.redact(src)), want)

    def test_a_home_folder_that_is_a_link_is_redacted_by_either_name(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            home = Path(d).resolve() / "ada"
            real = Path(f"{home.parent}/disk{home}")  # the link's name is a part of it
            real.mkdir(parents=True)
            home.symlink_to(real)
            with mock.patch.dict(os.environ, {"HOME": str(home)}):
                self.assertEqual(te.redact(f"{home}/a {real}/b"), "~/a ~/b")
            with mock.patch.dict(os.environ, {"HOME": "/"}):
                self.assertEqual(te.redact("src/a.kt"), "src/a.kt")

    def test_redaction_of_one_long_line_takes_no_longer_than_its_length(self) -> None:
        # 4 MiB of one takes 2 s at most on an M1; before, 40 KB of `a.` took 42 s, and 10 KB of `token.` over 60 s
        for unit in ("a", "a.", "a-", "token.", "x.local-", "-----BEGIN " + "PRIVATE KEY-----"):
            code = f"from redaction import redact; redact({unit!r} * (2 ** 20 // {len(unit)}))"
            subprocess.run([sys.executable, "-c", code], cwd=Path(te.__file__).parent, check=True, timeout=60)

    def test_this_hosts_name_is_redacted(self) -> None:
        host = socket.gethostname().removesuffix(".local")
        if len(host) < 6 or host == "localhost":
            self.skipTest(f"the host's name {host!r} is too short or generic to redact")
        self.assertEqual(te.redact(f"ssh {host} ok"), "ssh [host] ok")

    def test_percentile_is_numpys_linear(self) -> None:
        self.assertEqual(te.percentile([1, 2, 3, 4], 50), 2.5)
        self.assertEqual(te.percentile([10, 20, 30, 40, 50], 95), 48.0)
        self.assertEqual(te.percentile([7], 95), 7.0)
        self.assertIsNone(te.percentile([], 50))

    def test_validate_covers_the_schema_subset(self) -> None:
        s = te.load_schema()
        self.assertTrue(any("missing" in e for e in te.validate({}, s)))
        self.assertTrue(any("unknown field" in e for e in te.validate({"nope": 1}, s)))
        self.assertTrue(any("must be" in e for e in te.validate({"platform": "windows"}, s["properties"]["platform"])))
        self.assertEqual(te.validate(True, {"type": "boolean"}), [])
        self.assertNotEqual(te.validate(True, {"type": "integer"}), [])  # a bool is not a number here
        self.assertNotEqual(te.validate(float("nan"), {"type": "number"}), [])


class StoreTest(unittest.TestCase):
    def test_local_keys_stay_inside_the_bundle(self) -> None:
        d = Path(tempfile.mkdtemp())
        try:
            s = te.LocalArtifactStore(d)
            self.assertEqual(s.put("run/a/b.txt", b"x"), "artifacts/run/a/b.txt")
            for bad in ("../x", "/etc/x", "a/../b", "a//b", ""):
                with self.assertRaises(ValueError):
                    s.put(bad, b"x")
        finally:
            shutil.rmtree(d)

    def test_s3_puts_under_the_prefix_through_the_client_it_is_given(self) -> None:
        calls = []

        class Fake:
            def put_object(self, **kw):
                calls.append(kw)

        s = te.S3ArtifactStore("rl-bundles", "/team/run1/", client=Fake())
        self.assertEqual(s.put("ep/build.log", b"log", "text/plain"), "s3://rl-bundles/team/run1/ep/build.log")
        self.assertEqual(calls, [{"Bucket": "rl-bundles", "Key": "team/run1/ep/build.log", "Body": b"log",
                                  "ContentType": "text/plain"}])
        with self.assertRaises(ValueError):
            te.S3ArtifactStore("Not_A_Bucket", client=Fake())
        self.assertIsInstance(te.store_for("local", Path("/tmp/x")), te.LocalArtifactStore)
        with self.assertRaises(ValueError):
            te.store_for("gs://x", Path("/tmp/x"))


if __name__ == "__main__":
    unittest.main()
