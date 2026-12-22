"""MobileEnv against a mock DraftVM API, for iOS and Android.

    python3 -I mobileenv/tests/mobile_env_test.py
"""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rlfixtures
from mobile_env import MobileEnv, MobileEnvError, check_ax_assertions, ax_reward, validate_action

PINS = {"ios": {"type": "iPhone 17 Pro", "runtime": "iOS 27.0"}, "android": {"type": "Pixel 9", "runtime": "Android 15"}}


async def no_sleep(_: float) -> None:
    return None


def run(coro):
    return asyncio.run(coro)


class APIBackendTest(unittest.TestCase):
    def setUp(self) -> None:
        self.m = rlfixtures.MockDraftVM()

    def tearDown(self) -> None:
        self.m.close()

    def env(self, platform: str, **kw) -> MobileEnv:
        return MobileEnv(platform, device=PINS[platform], base_url=self.m.url, token="dvm_key", sleep=no_sleep,
                         **kw)

    def test_each_platform_resets_steps_and_closes_through_the_public_routes(self) -> None:
        for platform in ("ios", "android"):
            with self.subTest(platform=platform):
                self.m.requests.clear()
                assertions = [{"role": "Button", "label": "Sign in"}]

                async def episode():
                    env = self.env(platform, assertions=assertions)
                    obs, info = await env.reset(seed=3)
                    url = env.takeover_url()
                    r = await env.step({"action": "tap", "args": {"ref": "r1"}})
                    await env.close()
                    return env, obs, info, url, r

                env, obs, info, url, r = run(episode())
                create = self.m.requests[0]
                self.assertEqual(create["key"], "POST /v1/devices")
                self.assertEqual(create["body"]["device"], {"platform": platform, **PINS[platform]})
                self.assertNotIn("wait", create["body"])
                self.assertEqual(create["body"]["labels"], {"purpose": "rl"})
                self.assertEqual(create["auth"], "Bearer dvm_key")
                self.assertTrue(create["idem"].startswith("rl-"))
                # every call after the create drives the session with its own token, never the API key; the
                # reads while it provisions are a Read route, the key's
                for req in self.m.requests[1:]:
                    if req["key"].startswith("GET /v1/sessions/"):
                        self.assertEqual(req["auth"], "Bearer dvm_key")
                        continue
                    self.assertTrue(req["auth"].startswith("Bearer dvs_session"), req)
                    self.assertTrue(req["idem"], req)
                self.assertEqual(info["reset_mode"], "create")
                self.assertEqual(info["seed"], 3)
                self.assertGreaterEqual(info["reset_ms"], 0)
                self.assertEqual((obs.width, obs.height), (390, 844))
                self.assertEqual(obs.screenshot, rlfixtures.tiny_jpeg(390, 844))
                self.assertEqual(obs.tree[0]["frame"], {"x": 10, "y": 20, "width": 100, "height": 40})
                self.assertEqual(url, "https://console.example/live/" + env.session_id if env.session_id else url)
                self.assertTrue(url.startswith("https://console.example/live/ses_"))
                act = [q for q in self.m.requests if q["key"].endswith("/actions")]
                self.assertEqual(act[-1]["body"]["steps"], [{"action": "tap", "args": {"ref": "r1"}}])
                self.assertEqual(act[-1]["body"]["observe"]["tree"], "full")
                self.assertEqual(r.info["steps"], [{"action": "tap", "ok": True, "verified": True, "durationMs": 5}])
                self.assertEqual(r.reward, 1.0)
                self.assertTrue(r.terminated)
                self.assertFalse(r.truncated)
                self.assertEqual(self.m.requests[-1]["key"].rsplit("/", 1)[-1], "end")

    def test_a_retryable_answer_is_sent_again_under_the_same_key(self) -> None:
        self.m.plan["POST /v1/devices"] = [(503, {"code": "host_unreachable"}, {"Retry-After": "0"}),
                                           (409, {"code": "not_ready", "retryAfterS": 1}, {})]
        run(self.env("ios").reset())
        creates = [q for q in self.m.requests if q["key"] == "POST /v1/devices"]
        self.assertEqual(len(creates), 3)
        self.assertEqual(len({q["idem"] for q in creates}), 1)

    def test_a_refusal_is_an_error_with_its_code_and_is_not_retried(self) -> None:
        self.m.plan["POST /v1/devices"] = [(422, {"error": "no Pixel 9", "code": "pin_not_offered"}, {})]
        with self.assertRaises(MobileEnvError) as e:
            run(self.env("android").reset())
        self.assertEqual((e.exception.status, e.exception.code), (422, "pin_not_offered"))
        self.assertIn("no Pixel 9", str(e.exception))  # ErrorBody's error is the message, its code the code
        self.assertNotIn("{", str(e.exception))  # the field, not the raw body
        self.assertEqual(len(self.m.requests), 1)
        self.m.plan["POST /v1/devices"] = [(400, {"error": "device.platform is ios or android"}, {})]  # code is optional
        with self.assertRaises(MobileEnvError) as e:
            run(self.env("android").reset())
        self.assertEqual(e.exception.code, "")

    def test_a_session_that_ends_before_running_is_an_error(self) -> None:
        self.m.plan["POST /v1/devices"] = [(201, {"id": "ses_x", "status": "ended", "reason": "capacity"}, {})]
        with self.assertRaises(MobileEnvError):
            run(self.env("ios").reset())

    def test_relaunch_resets_by_one_launch_step_that_asks_no_observation(self) -> None:
        async def go():
            env = self.env("android", reset_mode="relaunch", launch={"bundleId": "com.example"})
            await env.reset()
            self.m.requests.clear()
            _, info = await env.reset()
            return info

        info = run(go())
        self.assertEqual(info["reset_mode"], "relaunch")
        acts = [q["body"] for q in self.m.requests if q["key"].endswith("/actions")]
        self.assertEqual(acts[0], {"steps": [{"action": "launch", "args": {"bundleId": "com.example"}}],
                                   "observe": {"tree": "none", "screenshot": "none", "settleMs": 300}})
        self.assertEqual(len(acts), 2)  # the launch, then the reset's one observation

    def test_recreate_ends_the_session_and_creates_another(self) -> None:
        async def two():
            env = self.env("ios")
            await env.reset()
            first = env.session_id
            _, info = await env.reset()
            return first, env.session_id, info

        first, second, info = run(two())
        self.assertNotEqual(first, second)
        self.assertEqual(info["reset_mode"], "recreate")
        keys = [q["key"] for q in self.m.requests]
        self.assertIn(f"POST /v1/sessions/{first}/end", keys)

    def test_a_crashed_app_ends_the_episode_with_no_reward(self) -> None:
        async def go():
            env = self.env("ios", assertions=[{"label": "Sign in"}])
            await env.reset()
            self.m.app_state = "crashed"
            return await env.step({"action": "tap", "args": {"x": 1, "y": 2}})

        r = run(go())
        self.assertEqual((r.reward, r.terminated), (0.0, True))
        self.assertTrue(r.info["crashed"])

    def test_max_steps_truncates(self) -> None:
        async def go():
            env = self.env("ios", assertions=[{"label": "Nowhere"}], max_steps=2)
            await env.reset()
            await env.step({"action": "wait", "args": {"ms": 10}})
            return await env.step({"action": "wait", "args": {"ms": 10}})

        r = run(go())
        self.assertEqual((r.terminated, r.truncated, r.reward), (False, True, 0.0))

    def test_keep_recent_screenshots_keeps_the_last_n(self) -> None:
        async def go():
            env = self.env("ios", keep_recent_screenshots=2)
            await env.reset()
            for _ in range(3):
                await env.step({"action": "wait", "args": {"ms": 1}})
            return env

        self.assertEqual(len(run(go()).recent_screenshots), 2)

    def test_verify_scores_a_fresh_observation(self) -> None:
        async def go():
            env = self.env("android", assertions=[{"id": "signin"}, {"label": "Error", "present": False}])
            await env.reset()
            return await env.verify()

        v = run(go())
        self.assertEqual(v["reward"], 1.0)
        self.assertEqual([c["passed"] for c in v["ax_assertions"]], [True, True])

    def test_the_base_url_and_token_are_checked(self) -> None:
        with self.assertRaises(ValueError):
            MobileEnv("ios", device=PINS["ios"], base_url="http://api.example.com", token="t")
        with self.assertRaises(ValueError):
            MobileEnv("ios", device=PINS["ios"], base_url="https://user:pw@api.example.com", token="t")
        with self.assertRaises(ValueError):
            MobileEnv("ios", device=PINS["ios"], base_url="https://api.example.com", token="")
        with self.assertRaises(ValueError):
            MobileEnv("windows", device=PINS["ios"], base_url="https://api.example.com", token="t")
        with self.assertRaises(ValueError):
            MobileEnv("ios", base_url="https://api.example.com", token="t")  # no device
        with self.assertRaises(ValueError):
            # the API has no install on a running session: no reset may ask for one
            MobileEnv("ios", device=PINS["ios"], base_url="https://api.example.com", token="t", reset_mode="reinstall")

    def test_step_before_reset_is_refused(self) -> None:
        with self.assertRaises(MobileEnvError):
            run(self.env("ios").step({"action": "wait", "args": {"ms": 1}}))


class PureTest(unittest.TestCase):
    TREE = [{"role": "Button", "label": "Sign in", "id": "signin", "value": ""},
            {"role": "StaticText", "label": "Welcome back, Ada", "id": "", "value": ""}]

    def test_assertions_match_every_given_field_exactly(self) -> None:
        checks = check_ax_assertions(self.TREE, [
            {"role": "Button", "label": "Sign in"},
            {"label_contains": "Welcome"},
            {"label": "Sign"},  # exact, so no
            {"label": "Error", "present": False},
            {"present": True},  # names nothing, so it matches nothing
        ])
        self.assertEqual([c["passed"] for c in checks], [True, True, False, True, False])
        self.assertEqual(ax_reward(checks), 0.6)
        self.assertEqual(ax_reward([]), 0.0)

    def test_actions_are_checked_before_anything_is_sent(self) -> None:
        self.assertEqual(validate_action({"action": "tap", "args": {"x": 1, "y": 2}}),
                         [{"action": "tap", "args": {"x": 1, "y": 2}}])
        for bad in ({"action": "rotate"}, [], [{"action": "wait"}] * 21, {"action": "tap", "args": [1, 2]}):
            with self.assertRaises(ValueError):
                validate_action(bad)


if __name__ == "__main__":
    unittest.main()
