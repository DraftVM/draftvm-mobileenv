"""A MobileEnv session's life through a mock DraftVM API: the create that never waits, its reads until running, a 429, an
app that did not install and a session that ended under the env.

    python3 -I mobileenv/tests/mobile_session_test.py
"""

from __future__ import annotations

import asyncio
import json
import re
import socket
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rlfixtures
import mobile_backends
import mobile_http
import mobile_types
from mobile_env import MobileEnv, MobileEnvError

PIN = {"type": "Pixel 9", "runtime": "Android 15"}


class TokenTest(unittest.TestCase):
    def test_a_token_goes_over_https_or_to_this_machine_only(self) -> None:
        with self.assertRaises(ValueError):
            MobileEnv("android", device=PIN, base_url="http://10.0.0.5:8080", token="dvm_key")
        for url in ("https://api.example", "http://127.0.0.1:8080"):
            MobileEnv("android", device=PIN, base_url=url, token="dvm_key")

    def test_a_redirect_is_an_error_and_takes_the_token_nowhere(self) -> None:
        # urllib follows a 302 with every header but the body's
        url, seen, stop = rlfixtures.redirect_to_recorder()
        self.addCleanup(stop)
        env = MobileEnv("android", device=PIN, base_url=url, token="dvm_key", sleep=Sleeps())
        with self.assertRaises(MobileEnvError):
            asyncio.run(env.reset())
        self.assertEqual(seen, [])


class Sleeps:
    def __init__(self) -> None:
        self.waits: list[float] = []

    async def __call__(self, s: float) -> None:
        self.waits.append(s)


def keys(m: rlfixtures.MockDraftVM) -> list[str]:
    return [q["key"] for q in m.requests]


class SessionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.m = rlfixtures.MockDraftVM()
        self.sleep = Sleeps()

    def tearDown(self) -> None:
        self.m.close()

    def env(self, **kw) -> MobileEnv:
        return MobileEnv("android", device=PIN, base_url=self.m.url, token="dvm_key", sleep=self.sleep, **kw)

    def reset(self, env: MobileEnv, times: int = 1) -> MobileEnv:
        async def go():
            for _ in range(times):
                await env.reset()
        asyncio.run(go())
        return env

    def test_the_create_never_waits_and_the_session_is_read_until_it_runs(self) -> None:
        self.m.reads_until_running = 3
        env = self.reset(self.env())
        create = self.m.requests[0]
        self.assertNotIn("wait", create["body"])
        reads = [q for q in self.m.requests if q["key"] == "GET /v1/sessions/ses_1"]
        self.assertEqual(len(reads), 3)
        self.assertTrue(all(q["auth"] == "Bearer dvm_key" for q in reads))  # a Read route: the API key
        self.assertEqual(self.sleep.waits, [2.0, 2.0, 2.0])
        self.assertEqual(env.takeover_url(), "https://console.example/live/ses_1")
        acts = [q for q in self.m.requests if q["key"].endswith("/actions")]
        self.assertEqual(acts[0]["auth"], "Bearer dvs_session1")  # the create's token, which no read carries

    def test_a_session_still_provisioning_past_the_bound_is_ended(self) -> None:
        self.m.reads_until_running = 10 ** 6
        with self.assertRaisesRegex(MobileEnvError, "still provisioning after 1335 s"):
            self.reset(self.env())
        self.assertEqual(len(self.sleep.waits), 667)  # 22 minutes 15 s of 2 s polls
        self.assertEqual(keys(self.m)[-1], "POST /v1/sessions/ses_1/end")

    def test_a_read_that_fails_ends_the_session_it_created(self) -> None:
        self.m.plan["GET /v1/sessions/ses_1"] = [(500, {"code": "internal"}, {})]
        env = self.env()
        with self.assertRaises(MobileEnvError):
            self.reset(env)
        self.assertEqual(keys(self.m)[-1], "POST /v1/sessions/ses_1/end")
        self.assertEqual(env.session_id, "")

    def test_a_session_that_failed_while_provisioning_is_dropped_not_ended(self) -> None:
        self.m.plan["GET /v1/sessions/ses_1"] = [(200, {"id": "ses_1", "status": "failed", "reason": "boot"}, {})]
        env = self.env()
        with self.assertRaises(MobileEnvError) as e:
            self.reset(env)
        self.assertEqual(e.exception.code, "boot")
        self.assertNotIn("POST /v1/sessions/ses_1/end", keys(self.m))
        self.assertEqual(env.session_id, "")

    def test_a_429_is_sent_again_after_its_retry_after_under_the_same_key(self) -> None:
        self.m.plan["POST /v1/devices"] = [(429, {"code": "queue_full"}, {"Retry-After": "7"})] * 2
        self.reset(self.env())
        creates = [q for q in self.m.requests if q["key"] == "POST /v1/devices"]
        self.assertEqual(len(creates), 3)
        self.assertEqual(len({q["idem"] for q in creates}), 1)
        self.assertEqual(self.sleep.waits[:2], [7.0, 7.0])

    def test_a_429_past_the_queue_bound_is_an_error(self) -> None:
        self.m.plan["POST /v1/devices"] = [(429, {"code": "queue_full"}, {"Retry-After": "600"})]
        with self.assertRaises(MobileEnvError) as e:
            self.reset(self.env())
        self.assertEqual(e.exception.status, 429)
        self.assertEqual(keys(self.m), ["POST /v1/devices"])
        self.assertEqual(self.sleep.waits, [])

    def test_an_app_that_did_not_install_fails_the_create_and_ends_its_session(self) -> None:
        self.m.app = {"installed": False, "error": "install_failed", "detail": "simctl: no space"}
        env = self.env(app_sha256="a" * 64)
        with self.assertRaises(MobileEnvError) as e:
            self.reset(env)
        self.assertEqual(e.exception.code, "install_failed")
        self.assertEqual(keys(self.m)[-1], "POST /v1/sessions/ses_1/end")

    def test_a_session_that_ended_under_the_env_is_replaced_on_reset(self) -> None:
        cases = {"relaunch": ("actions", (409, {"code": "session_terminal"}, {})),
                 "relaunch, its token gone": ("actions", (401, {"code": "unauthorized"}, {}))}
        for mode, (route, answer) in cases.items():
            with self.subTest(mode=mode):
                self.m.requests.clear()
                env = self.reset(self.env(reset_mode="relaunch", app_sha256="a" * 64, launch={"bundleId": "com.example"}))
                first = env.session_id
                self.m.plan[f"POST /v1/sessions/{first}/{route}"] = [answer]
                obs, info = asyncio.run(env.reset())
                self.assertNotEqual(env.session_id, first)
                self.assertEqual(info["reset_mode"], "create")
                self.assertEqual(keys(self.m).count("POST /v1/devices"), 2)

    def test_another_refusal_on_reset_is_still_an_error(self) -> None:
        env = self.reset(self.env(reset_mode="relaunch", launch={"bundleId": "com.example"}))
        self.m.plan[f"POST /v1/sessions/{env.session_id}/actions"] = [(422, {"code": "key_reused"}, {})]
        with self.assertRaises(MobileEnvError):
            self.reset(env)
        self.assertEqual(keys(self.m).count("POST /v1/devices"), 1)


class TreeTest(unittest.TestCase):
    """An element's absence proves nothing on a tree the API never read."""

    def setUp(self) -> None:
        self.m = rlfixtures.MockDraftVM()
        self.addCleanup(self.m.close)

    def step_reward(self, tree_reason: str) -> float:
        self.m.tree, self.m.tree_reason = [], tree_reason
        env = MobileEnv("android", device=PIN, base_url=self.m.url, token="dvm_key", sleep=Sleeps(),
                        assertions=[{"label": "Error", "present": False}])

        async def go():
            await env.reset()
            return (await env.step({"action": "wait", "args": {"ms": 1}})).reward
        return asyncio.run(go())

    def test_absent_holds_only_on_a_tree_that_was_read(self) -> None:
        self.assertEqual(self.step_reward(""), 1.0)
        self.assertEqual(self.step_reward("noElements"), 1.0)  # read, and empty
        for reason in ("unread", "appHung"):
            with self.subTest(reason):
                self.assertEqual(self.step_reward(reason), 0.0)

    def test_an_assertion_that_names_nothing_is_refused(self) -> None:
        for bad in ({"lable": "Error", "present": False}, {"present": False}, {}, {"label": "x", "visible": True}):
            with self.subTest(bad), self.assertRaises(ValueError):
                MobileEnv("android", device=PIN, base_url=self.m.url, token="t", assertions=[bad])


class ResetLaunchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.m = rlfixtures.MockDraftVM()
        self.addCleanup(self.m.close)

    def env(self, **kw) -> MobileEnv:
        return MobileEnv("android", device=PIN, base_url=self.m.url, token="dvm_key", sleep=Sleeps(), **kw)

    def test_a_launch_without_an_app_is_a_step_after_the_create(self) -> None:
        # the API refuses launch without app; an app the device holds (Settings) is launched by a step
        launch = {"bundleId": "com.apple.Preferences"}
        asyncio.run(self.env(reset_mode="relaunch", launch=launch).reset())
        self.assertNotIn("launch", self.m.requests[0]["body"])
        acts = [q["body"]["steps"] for q in self.m.requests if q["key"].endswith("/actions")]
        self.assertEqual(acts[0], [{"action": "launch", "args": launch}])
        self.m.requests.clear()
        asyncio.run(self.env(app_sha256="a" * 64, launch=launch).reset())  # with its app, the create launches it
        self.assertEqual(self.m.requests[0]["body"]["launch"], launch)

    def test_a_reset_whose_launch_fails_is_an_error(self) -> None:
        # a step's failure is a result inside a 200: an app that crashed at launch never starts an episode
        async def go() -> None:
            env = self.env(reset_mode="relaunch", app_sha256="a" * 64, launch={"bundleId": "com.example"})
            await env.reset()
            self.m.plan[f"POST /v1/sessions/{env.session_id}/actions"] = [
                (200, {"steps": [{"action": "launch", "ok": False, "error": "crashed"}]}, {})]
            await env.reset()

        with self.assertRaises(MobileEnvError) as c:
            asyncio.run(go())
        self.assertEqual(c.exception.code, "crashed")

    def test_an_answer_that_is_not_json_is_a_mobile_env_error(self) -> None:
        self.m.plan["POST /v1/devices"] = [(201, b"<html>a proxy's page</html>", {})]  # infrastructure, never a crash
        with self.assertRaises(MobileEnvError):
            asyncio.run(self.env().reset())

    def test_a_device_rebuilt_under_the_policy_ends_the_episode_as_infrastructure(self) -> None:
        for change, value, lost in (("replaced", {"reason": "mac_lost"}, True), ("restarted", {}, True),
                                    ("interrupted", True, True), ("woke", True, False)):
            with self.subTest(change):
                async def go():
                    env = self.env(assertions=[{"label": "Sign in"}])
                    await env.reset()
                    self.m.plan[f"POST /v1/sessions/{env.session_id}/actions"] = [
                        (200, {"steps": [{"action": "tap", "ok": True}], "observation": self.m.observation(),
                               change: value}, {})]
                    return await env.step({"action": "tap", "args": {"x": 1, "y": 1}})

                r = asyncio.run(go())
                self.assertEqual((r.info["infra_error"], r.truncated, r.terminated, r.reward),
                                 (True, True, False, 0.0) if lost else (False, False, True, 1.0))

    def test_a_device_rebuilt_under_a_verify_is_infrastructure_too(self) -> None:
        # verify reads the same answer a step does, so it is held to the same rule
        async def go():
            env = self.env(assertions=[{"label": "Sign in"}])
            await env.reset()
            self.m.plan[f"POST /v1/sessions/{env.session_id}/actions"] = [
                (200, {"observation": self.m.observation(), "restarted": {}}, {})]
            return await env.verify()

        v = asyncio.run(go())
        self.assertEqual((v["reward"], v["infra_error"]), (0.0, True))


class CutAnswerTest(unittest.TestCase):
    """An answer cut mid-body is the network's: sent again under its key."""

    def serve(self, cut: bytes) -> tuple[str, list[bytes]]:
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        s.listen(4)
        self.addCleanup(s.close)
        heads: list[bytes] = []
        whole = b'{"steps":[],"observation":{}}'

        def loop() -> None:
            while True:
                try:
                    c, _ = s.accept()
                except OSError:
                    return
                with c:
                    data = b""
                    while b"\r\n\r\n" not in data:  # the whole request first, so the cut is the answer's alone
                        chunk = c.recv(65536)
                        if not chunk:
                            break
                        data += chunk
                    head, _, rest = data.partition(b"\r\n\r\n")
                    n = int(re.search(rb"(?i)content-length: *(\d+)", head).group(1))
                    while len(rest) < n:
                        rest += c.recv(65536)
                    heads.append(head)
                    c.sendall(cut if len(heads) == 1 else b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                              b"Content-Length: %d\r\n\r\n%s" % (len(whole), whole))

        threading.Thread(target=loop, daemon=True).start()
        return f"http://127.0.0.1:{s.getsockname()[1]}", heads

    def test_an_answer_cut_mid_body_is_sent_again_under_its_key(self) -> None:
        async def nosleep(_: float) -> None:
            pass

        cuts = {"short of its Content-Length": b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n{\"steps\":[",
                "a chunk cut": b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3e8\r\n{\"steps\":["}
        for name, cut in cuts.items():
            with self.subTest(name):
                url, heads = self.serve(cut)
                b = mobile_backends._APIBackend(url, "t", "ios", {"type": "x", "runtime": "y"}, "", None, {}, 10,
                                                nosleep)
                b.session = mobile_types.Session("ses_1", token="dvs_x")
                r, _ = asyncio.run(b._call("POST", "/v1/sessions/ses_1/actions", {"steps": []}, key="rl-k"))
                self.assertEqual(r, {"steps": [], "observation": {}})
                self.assertEqual([re.search(rb"(?i)idempotency-key: *(\S+)", h).group(1) for h in heads],
                                 [b"rl-k", b"rl-k"])


if __name__ == "__main__":
    unittest.main()
