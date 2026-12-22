"""MobileEnv: an async client for one DraftVM device session, iOS or Android, shaped for RL loops.

Actions, rewards and results: README.md, "MobileEnv: drive a live device".
"""

from __future__ import annotations

import asyncio
import collections
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the sibling modules, under python3 -I too

from mobile_backends import _APIBackend
from ax_assertions import ax_reward, check_ax_assertions, validate_assertions  # re-exported, as below
from mobile_types import (  # re-exported: mobile_env.py is the one module a policy imports
    ACTIONS, PLATFORMS, SETTLE_MS, MobileEnvError, Observation, StepResult, validate_action)

# Known limit: past this a reset answers what is on the screen, an app behind a system prompt among it, told by app_state.
# The API tells any app in front as foreground, so a relaunch of another app than the one in front is not waited for
# there; upgrade: its observation names the app
APP_SHOWN_S = 10.0


def require_start(obs: Observation, bundle_id: str) -> None:
    """The app an episode is scored on is in front, with an element to judge; else its failure is the platform's."""
    if not obs.tree or obs.app_state != "foreground":
        raise MobileEnvError(f"{bundle_id} is {obs.app_state} with {len(obs.tree)} elements after its reset: a 0.0 here "
                             "would judge nothing")


# ---------------------------------------------------------------------------------------------------------------------
# The environment


def _device_lost(answer: Mapping[str, Any]) -> bool:
    """The platform rebuilt the device under the policy (a new device, a Mac's reboot, a cut install): what
    follows is not the policy's doing, so it is infrastructure, never data. Present is enough: a restart comes as
    "restarted": {} (a change with no reason)."""
    return any(answer.get(k) not in (None, False) for k in ("replaced", "restarted", "interrupted"))


class MobileEnv:
    """One device session, reset between episodes, stepped by a policy.

    reset_mode says what a reset does after the first one, which creates the session:
    - "recreate" (the default): end the session and create another, its app installed at the create; a clean
      slate. The API installs no app on a running session, so no reset keeps the session's id.
    - "relaunch": terminate and launch the app; its data stays, so use it only for tasks that do not read it.
    """

    def __init__(self, platform: str = "ios", *, device: Mapping[str, str] | None = None, base_url: str | None = None,
                 token: str | None = None, app_sha256: str = "",
                 launch: Mapping[str, Any] | None = None, reset_mode: str | None = None,
                 assertions: Iterable[Mapping[str, Any]] = (), max_steps: int = 50, keep_recent_screenshots: int = 2,
                 labels: Mapping[str, str] | None = None, idle_minutes: int = 10, settle_ms: int = SETTLE_MS,
                 sleep: Callable = asyncio.sleep, clock: Callable[[], float] = time.monotonic):
        if platform not in PLATFORMS:
            raise ValueError(f"platform must be one of {PLATFORMS}")
        self.platform = platform
        self.assertions = validate_assertions(assertions)
        self.max_steps = max_steps
        self.settle_ms = settle_ms
        self.recent_screenshots: collections.deque[bytes] = collections.deque(maxlen=max(0, keep_recent_screenshots))
        self._clock = clock
        self.step_idx = 0
        base = base_url or os.environ.get("DRAFTVM_API_URL") or os.environ.get("DRAFTVM_API", "")
        tok = token or os.environ.get("DRAFTVM_API_TOKEN") or os.environ.get("DRAFTVM_TOKEN", "")
        if device is None:
            raise ValueError("name the device: device={'type': ..., 'runtime': ...}, as a Mac or host offers it")
        self._backend = _APIBackend(base, tok, platform, device, app_sha256, launch,
                                    {"purpose": "rl", **dict(labels or {})}, idle_minutes, sleep)
        self.reset_mode = reset_mode or "recreate"
        if self.reset_mode not in ("recreate", "relaunch"):
            raise ValueError("reset_mode: recreate or relaunch")

    @property
    def session_id(self) -> str:
        s = self._backend.session
        return s.id if s else ""

    @property
    def device(self) -> dict[str, Any]:
        """What a replay manifest says an episode ran on."""
        return dict(self._backend.device)

    def takeover_url(self) -> str:
        """The page that streams the device and lets a person take control: the session's liveUrl."""
        s = self._backend.session
        return s.live_url if s else ""

    async def reset(self, *, seed: int | None = None) -> tuple[Observation, dict[str, Any]]:
        """A clean episode: the device as reset_mode leaves it, then one observation. info carries reset_ms."""
        t0 = self._clock()
        b = self._backend
        detail: dict[str, Any] = {}
        mode = self.reset_mode if b.session is not None else "create"
        if mode == "relaunch":
            try:
                await b.relaunch()
            except MobileEnvError as e:
                # Its own token is 401 once the session has ended, and a terminal one 409: it ended under
                # the env (idle, its hard timeout, a person), so the reset is a new session, never the same error again.
                if e.status != 401 and e.code != "session_terminal":
                    raise
                b.session, mode = None, "create"
        if mode == "recreate":
            await b.end()
        if mode in ("create", "recreate"):
            _, detail = await b.create()
        obs, end = await b.observe(self.settle_ms), self._clock() + APP_SHOWN_S
        # A launch answers before its app is drawn: the app before it, or the home screen, stood there for the first
        # observation, and the episode's first tap went to it. In front
        # is not yet drawn: on iOS 27.0 the first screen was blank, with no element for the assertions to judge.
        while b.launch and (obs.app_state == "background" or (self.assertions and not obs.tree)) and self._clock() < end:
            obs = await b.observe(self.settle_ms)
        reset_ms = (self._clock() - t0) * 1000.0
        self.step_idx = 0
        self._remember(obs)
        return obs, {"reset_ms": reset_ms, "reset_mode": mode, "session_id": self.session_id, "seed": seed,
                     "detail": detail}

    async def step(self, action: Mapping[str, Any] | list[Mapping[str, Any]]) -> StepResult:
        """Runs the action's steps, observes, and scores the observation against the task's assertions."""
        if self._backend.session is None:
            raise MobileEnvError("reset before step")
        steps = validate_action(action)
        t0 = self._clock()
        obs, r = await self._backend.act(steps, settle_ms=self.settle_ms)
        step_ms = (self._clock() - t0) * 1000.0
        self.step_idx += 1
        self._remember(obs)
        checks, reward = self.score(obs)
        crashed = obs.app_state == "crashed"
        lost = _device_lost(r)
        terminated = not lost and (crashed or (bool(self.assertions) and reward == 1.0))
        truncated = lost or (not terminated and self.step_idx >= self.max_steps)
        info = {"step_ms": step_ms, "steps": r.get("steps", []), "ax_assertions": checks, "crashed": crashed,
                "step_idx": self.step_idx, "infra_error": lost,
                "recovery": {k: r[k] for k in ("woke", "replaced", "restarted", "interrupted") if k in r}}
        return StepResult(obs, 0.0 if crashed or lost else reward, terminated, truncated, info)

    def score(self, obs: Observation) -> tuple[list[dict[str, Any]], float]:
        """Each of the task's assertions checked on a screen, and the share that passed."""
        checks = check_ax_assertions(obs.tree, self.assertions, complete=obs.tree_complete)
        return checks, ax_reward(checks)

    async def verify(self, assertions: Iterable[Mapping[str, Any]] | None = None) -> dict[str, Any]:
        """A fresh observation scored against the assertions (the task's by default): reward 0.0 to 1.0, each check;
        infra_error, with reward 0.0, when the device was rebuilt under it, as a step's."""
        obs, r = await self._backend.act([], self.settle_ms)
        self._remember(obs)
        wanted = self.assertions if assertions is None else validate_assertions(assertions)
        checks = check_ax_assertions(obs.tree, wanted, complete=obs.tree_complete)
        crashed, lost = obs.app_state == "crashed", _device_lost(r)
        return {"reward": 0.0 if crashed or lost else ax_reward(checks), "ax_assertions": checks, "crashed": crashed,
                "app_state": obs.app_state, "infra_error": lost}

    def retarget(self, launch: Mapping[str, Any], assertions: Iterable[Mapping[str, Any]]) -> None:
        """The next episode's app and assertions, from its reset on: one session, one task after another."""
        self._backend.launch = dict(launch)
        self.assertions = validate_assertions(assertions)

    async def look(self, settle_ms: int = 0) -> Observation:
        """The screen and its tree now, with no step and no score: what a recorder reads."""
        return await self._backend.observe(settle_ms)

    async def frame(self) -> bytes:
        """The screen's JPEG now, alone, in look()'s pixels: one frame of a live capture."""
        return await self._backend.frame()

    async def close(self) -> None:
        await self._backend.end()

    def _remember(self, obs: Observation) -> None:
        if obs.screenshot and self.recent_screenshots.maxlen:
            self.recent_screenshots.append(obs.screenshot)

    async def __aenter__(self) -> "MobileEnv":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()
