"""The OpenEnv HTTP contract of openenv_server.py on iOS and Android, against a fake grader and against the real verifier
on a local repository; and the verifiers adapter's plain parts through the same server.

    python3 -I mobileenv/tests/openenv_server_test.py
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rlfixtures
import openenv_server as srv
import verifier as vf
import verifiers_adapter as va
from trajectory_exporter import TrajectoryWriter, read_bundle


def call(url: str, method: str = "GET", body: object = None, token: str = "") -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        with e:
            return e.code, json.loads(e.read() or b"{}")


class FakeGrader:
    """Gold-like patches (containing "mul") score 1.0, anything else 0.0; records each call's slot."""

    def __init__(self, gate: threading.Event | None = None, slots: int = 1):
        self.calls: list[tuple[str, str, int]] = []
        self.gate = gate
        self.slots = vf.Slots(slots)

    def grade(self, task: vf.Task, platform: str, patch: str) -> vf.VerifierResult:
        with self.slots.take((task.id, platform)) as slot:
            self.calls.append((task.id, platform, slot))
            if self.gate:
                self.gate.wait(10)
        r = vf.VerifierResult(task.id, platform, "0" * 64, patch_applied=True, compiled=True, eval_applied=True,
                              tests_compiled=True, f2p_total=1, f2p_passed=1 if "mul" in patch else 0)
        r.reward, r.reason = vf.score(r)
        return r


class ContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.r = rlfixtures.TaskRepo()
        cls.r.write_task("01-ios-calc", platforms=("ios",), reports={"ios": "xcresult"})
        cls.r.write_task("02-android-calc", platforms=("android",), reports={"android": "junit"})
        cls.r.write_task("03-rn-calc", platforms=("ios", "android"), reports={"ios": "jest-json", "android": "jest-json"})
        cls.tasks = vf.load_tasks(cls.r.tasks)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.r.close()

    def start(self, grader=None, token: str | None = None, **kw) -> str:
        self.grader = grader or FakeGrader()
        self.env = srv.MobileCodingEnv(self.tasks, self.grader, **kw)
        httpd = srv.serve(self.env, "127.0.0.1", 0, token)
        self.addCleanup(rlfixtures.serve_in_thread(httpd))
        return f"http://127.0.0.1:{httpd.server_address[1]}"

    def test_health_metadata_schema(self) -> None:
        u = self.start()
        self.assertEqual(call(u + "/health"), (200, {"status": "healthy"}))
        st, meta = call(u + "/metadata")
        self.assertEqual((st, meta["name"]), (200, "draftvm-mobile-coding"))
        self.assertEqual(len(meta["tasks"]), 3)
        st, schema = call(u + "/schema")
        self.assertEqual(set(schema), {"action", "observation", "state", "reset"})

    def test_reset_step_state_on_each_platform(self) -> None:
        u = self.start()
        for task_id, platform in (("01-ios-calc", "ios"), ("02-android-calc", "android"), ("03-rn-calc", "ios"),
                                  ("03-rn-calc", "android")):
            with self.subTest(task=task_id, platform=platform):
                st, r = call(u + "/reset", "POST", {"task_id": task_id, "platform": platform})
                self.assertEqual(st, 200)
                self.assertEqual(set(r), {"observation", "reward", "done", "metadata"})
                self.assertEqual((r["reward"], r["done"]), (None, False))
                obs = r["observation"]
                self.assertEqual((obs["task_id"], obs["platform"]), (task_id, platform))
                self.assertIn("mul(a, b)", obs["prompt"])
                self.assertEqual(obs["repo"]["commit"], self.r.commit)
                eid = r["metadata"]["episode_id"]
                st, s = call(u + "/step", "POST", {"episode_id": eid,
                                                   "action": {"type": "submit_patch", "patch": "def mul"}})
                self.assertEqual((st, s["reward"], s["done"]), (200, 1.0, True))
                self.assertEqual(s["observation"]["verifier"]["platform"], platform)
                st, state = call(u + "/state?episode_id=" + eid)
                self.assertEqual((st, state["step_count"], state["done"], state["reward"]), (200, 1, True, 1.0))
                st, _ = call(u + "/step", "POST", {"episode_id": eid,
                                                   "action": {"type": "submit_patch", "patch": "again"}})
                self.assertEqual(st, 409)

    def test_reset_by_seed_is_deterministic_and_filters_by_platform(self) -> None:
        u = self.start()
        picks = [call(u + "/reset", "POST", {"seed": s})[1]["observation"]["task_id"] for s in (0, 1, 2, 3, 0)]
        self.assertEqual(picks[0], picks[4])
        self.assertEqual(len(set(picks[:4])), 3)  # four pairs: 01 ios, 02 android, 03 ios, 03 android
        for s in range(4):
            obs = call(u + "/reset", "POST", {"seed": s, "platform": "android"})[1]["observation"]
            self.assertEqual(obs["platform"], "android")

    def test_refusals(self) -> None:
        u = self.start()
        eid = call(u + "/reset", "POST", {"task_id": "01-ios-calc"})[1]["metadata"]["episode_id"]
        cases = [
            ("/step", {"episode_id": eid, "action": {"type": "tap"}}, 422),
            ("/step", {"episode_id": eid, "action": {"type": "submit_patch", "patch": 3}}, 422),
            ("/step", {"episode_id": "nope", "action": {"type": "submit_patch", "patch": ""}}, 404),
            ("/reset", {"task_id": "01-ios-calc", "platform": "android"}, 422),
            ("/reset", {"task_id": "99-none"}, 422),
            ("/reset", {"seed": -1}, 422),
            ("/reset", {"episode_id": eid}, 409),
            ("/verify", {"platform": "ios", "patch": ""}, 422),
            ("/nope", {}, 404),
        ]
        for path, body, want in cases:
            with self.subTest(path=path, body=body):
                self.assertEqual(call(u + path, "POST", body)[0], want)
        self.assertEqual(call(u + "/state?episode_id=nope")[0], 404)
        port = int(u.rsplit(":", 1)[1])
        with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:  # a length past the bound, no body sent
            sock.sendall(f"POST /reset HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {srv.MAX_BODY + 1}\r\n\r\n".encode())
            self.assertTrue(sock.recv(64).startswith(b"HTTP/1.1 413"))

    def test_verify_grades_without_an_episode(self) -> None:
        u = self.start()
        st, r = call(u + "/verify", "POST", {"task_id": "03-rn-calc", "platform": "android", "patch": "def mul"})
        self.assertEqual((st, r["reward"], r["verifier"]["platform"]), (200, 1.0, "android"))

    def test_a_token_guards_every_route_but_health(self) -> None:
        u = self.start(token="s3cret")
        self.assertEqual(call(u + "/health")[0], 200)
        self.assertEqual(call(u + "/metadata")[0], 401)
        self.assertEqual(call(u + "/metadata", token="wrong")[0], 401)
        self.assertEqual(call(u + "/metadata", token="s3cret")[0], 200)
        with self.assertRaises(SystemExit):
            srv.serve(self.env, "0.0.0.0", 0, None)

    def test_slots_bound_concurrent_verifications(self) -> None:
        gate = threading.Event()
        g = FakeGrader(gate, slots=2)
        u = self.start(grader=g)
        threads = [threading.Thread(target=call, args=(u + "/verify", "POST",
                                                        {"task_id": "01-ios-calc", "patch": "mul"})) for _ in range(3)]
        for t in threads:
            t.start()
        for _ in range(100):
            if len(g.calls) == 2:
                break
            threading.Event().wait(0.02)
        self.assertEqual(len(g.calls), 2)  # the third waits for a slot
        self.assertEqual(sorted(c[2] for c in g.calls), [0, 1])
        gate.set()
        for t in threads:
            t.join(10)
        self.assertEqual(len(g.calls), 3)

    def test_the_real_verifier_records_a_bundle(self) -> None:
        bundle = Path(tempfile.mkdtemp()) / "b"
        host = self.r.host()
        w = TrajectoryWriter(bundle, host_id="test-host")
        u = self.start(grader=vf.HostGrader(host), recorder=w)
        for task_id, platform in (("01-ios-calc", "ios"), ("02-android-calc", "android")):
            eid = call(u + "/reset", "POST", {"task_id": task_id})[1]["metadata"]["episode_id"]
            gold = self.env.tasks[task_id].gold_patch
            st, s = call(u + "/step", "POST", {"episode_id": eid, "action": {"type": "submit_patch", "patch": gold}})
            self.assertEqual((st, s["reward"]), (200, 1.0), s)
        # a patch the verifier refuses unread, here a lone surrogate, is recorded by its hash; one naming a path git
        # quotes as bytes that are not UTF-8 is recorded with that name as text
        octal = '"b/\\377"'
        not_utf8 = (f'diff --git "a/\\377" {octal}\nnew file mode 100644\n'
                    f'--- /dev/null\n+++ {octal}\n@@ -0,0 +1 @@\n+x\n')
        for patch in ("\ud800", not_utf8):
            eid = call(u + "/reset", "POST", {"task_id": "02-android-calc"})[1]["metadata"]["episode_id"]
            st, s = call(u + "/step", "POST", {"episode_id": eid, "action": {"type": "submit_patch", "patch": patch}})
            self.assertEqual((st, s["reward"]), (200, 0.0), s)
        w.close()
        episodes, rows = read_bundle(bundle)
        self.assertEqual([e["platform"] for e in episodes], ["ios", "android", "android", "android"])
        self.assertEqual([r["reward_total"] for r in rows], [1.0, 1.0, 0.0, 0.0])
        self.assertEqual(episodes[3]["verifier"]["touched_protected"], ["\ufffd"])
        self.assertEqual(json.loads(rows[2]["action_payload_json"]),
                         {"patch": None, "patch_sha256": vf.patch_sha256("\ud800")})
        shutil.rmtree(bundle.parent)

    def test_the_verifiers_adapter_grades_through_the_server(self) -> None:
        u = self.start()
        g = va.RemoteGrader(u, token="")
        self.assertEqual(g.reward("Here:\n```diff\ndef mul\n```\n", "02-android-calc", "android"), 1.0)
        self.assertEqual(g.reward("I could not do it.", "02-android-calc", "android"), 0.0)
        with self.assertRaises(ValueError):
            va.RemoteGrader("http://trainer.example:8000", token="t")


class ShutdownTest(unittest.TestCase):
    def test_sigterm_closes_the_recording_so_it_loads(self) -> None:
        r = rlfixtures.TaskRepo()
        self.addCleanup(r.close)
        r.write_task("02-android-calc", platforms=("android",), reports={"android": "junit"})
        bundle = r.tmp / "recording"
        argv = [sys.executable, "-I", str(Path(srv.__file__)), "--tasks-root", str(r.tasks), "--port", "0",
                "--record", str(bundle), "--work-root", str(r.work), "--host-id", "test-host"]
        with subprocess.Popen(argv, stderr=subprocess.PIPE, text=True) as p:
            try:
                ready = p.stderr.readline()  # written once it listens
                u = re.search(r"http://\S+", ready).group(0)
                eid = call(u + "/reset", "POST", {"task_id": "02-android-calc"})[1]["metadata"]["episode_id"]
                gold = (r.tasks / "02-android-calc" / "gold_solution.patch").read_text()
                st, s = call(u + "/step", "POST", {"episode_id": eid, "action": {"type": "submit_patch", "patch": gold}})
                self.assertEqual((st, s["reward"]), (200, 1.0), s)
                p.send_signal(signal.SIGTERM)  # as kill, docker stop and systemd stop it
                self.assertEqual(p.wait(timeout=60), 0)
            finally:
                p.kill()
        episodes, rows = read_bundle(bundle)  # the Parquet has its footer
        self.assertEqual([e["reward_total"] for e in episodes], [1.0])
        self.assertTrue((bundle / "summary.json").exists())


class VerifiersLibraryTest(unittest.TestCase):
    """verifiers' own v1 scoring (`Task.score`) drives the adapter's reward through this server's /verify, as a trainer's
    rollout would. Runs where verifiers is installed (pip install verifiers: its release wants Python 3.11 to 3.14)."""

    def test_task_score_reaches_the_verifier(self) -> None:
        try:
            import verifiers.v1 as vfl
            from verifiers.v1.trace import Trace, TraceTask
        except ImportError:
            self.skipTest("verifiers is not installed")
        import asyncio
        r = rlfixtures.TaskRepo()
        self.addCleanup(r.close)
        r.write_task("03-rn-calc", platforms=("ios", "android"), reports={"ios": "jest-json", "android": "jest-json"})
        tasks = vf.load_tasks(r.tasks)
        httpd = srv.serve(srv.MobileCodingEnv(tasks, vf.HostGrader(r.host())), "127.0.0.1", 0, None)
        self.addCleanup(rlfixtures.serve_in_thread(httpd))
        os.environ["DRAFTVM_RL_VERIFY_URL"] = f"http://127.0.0.1:{httpd.server_address[1]}"
        self.addCleanup(os.environ.pop, "DRAFTVM_RL_VERIFY_URL")
        self.addCleanup(setattr, va.MobileCodingTaskset, "tasks_root", va.MobileCodingTaskset.tasks_root)
        va.MobileCodingTaskset.tasks_root = r.tasks
        loaded = va.load_taskset().load()  # no grader: the RemoteGrader a `vf-run` load uses
        self.assertEqual([t.data.id for t in loaded], ["03-rn-calc:ios", "03-rn-calc:android"])

        async def score(task, reply: str) -> float:
            trace = Trace(task=TraceTask(type=type(task).__name__, data=task.data),
                          agent=vfl.AgentInfo(config=vfl.AgentConfig()), root_reply=reply)
            await task.score(trace)
            return trace.rewards["build_and_test"].score

        for t in loaded:
            with self.subTest(task=t.data.id):
                gold = f"The fix:\n```diff\n{tasks[0].gold_patch}```\n"
                self.assertEqual(asyncio.run(score(t, gold)), 1.0)
                self.assertEqual(asyncio.run(score(t, "I could not fix it.")), 0.0)

class AdapterTest(unittest.TestCase):
    def test_extract_patch(self) -> None:
        d = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
        self.assertEqual(va.extract_patch(f"Sure.\n```diff\n{d}```\nDone."), d)
        self.assertEqual(va.extract_patch(f"```diff\nold\n```\nthen\n```patch\n{d}```"), d)  # the last block
        self.assertEqual(va.extract_patch(d.rstrip("\n")), d)
        self.assertEqual(va.extract_patch("no diff here"), "")
        self.assertEqual(va.extract_patch(""), "")

    def test_rows_cover_each_task_and_platform(self) -> None:
        r = rlfixtures.TaskRepo()
        try:
            r.write_task("01-ios-calc", platforms=("ios",), reports={"ios": "xcresult"})
            r.write_task("03-rn-calc", platforms=("ios", "android"), reports={"ios": "jest-json", "android": "jest-json"})
            tasks = vf.load_tasks(r.tasks)
            rows = va.rows(tasks)
            self.assertEqual([(x["task_id"], x["platform"]) for x in rows],
                             [("01-ios-calc", "ios"), ("03-rn-calc", "ios"), ("03-rn-calc", "android")])
            self.assertIn(r.commit, rows[0]["prompt"])
            self.assertEqual(va.rows(tasks, ["android"])[0]["platform"], "android")
        finally:
            r.close()


if __name__ == "__main__":
    unittest.main()
