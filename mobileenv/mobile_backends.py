"""MobileEnv's backend: a session through the DraftVM API's public routes. Coordinates are pixels of the last
screenshot. Stdlib HTTP only, each call made from a worker thread by MobileEnv.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import secrets
import time
import urllib.error
import urllib.parse
from typing import Any, Callable, Mapping

from bearer import refuse_token_in_clear
from mobile_http import RETRY_BUDGET_S, Answer, check_launch, element, error_of, parse_json, request, retry_wait
from mobile_types import SETTLE_MS, MobileEnvError, Observation, Session

# One attempt, under the API's own 60 s wait for the host: a stalled connection is dropped and sent again inside the key's
# window, where the repeat attaches to the action still running.
ATTEMPT_TIMEOUT_S = 30.0
# A create past a 429 (the account's Macs' slots all taken) is sent again after its Retry-After until this, and a
# session still provisioning is read every POLL_EVERY_S until RUNNING_BOUND_S: the line's wait, the device's 75 s
# ready deadline, the app's install and launch at 5 minutes each and a minute between.
QUEUE_BOUND_S = 600.0
POLL_EVERY_S = 2.0
RUNNING_BOUND_S = QUEUE_BOUND_S + 75.0 + 2 * 300.0 + 60.0
INLINE_JPEG = "data:image/jpeg;base64,"


class _APIBackend:
    """A session through the API's public routes."""

    def __init__(self, base: str, token: str, platform: str, device: Mapping[str, str], app_sha256: str,
                 launch: Mapping[str, Any] | None, labels: Mapping[str, str], idle_minutes: int, sleep: Callable):
        if not base or not token:
            raise ValueError("the API backend needs DRAFTVM_API_URL and DRAFTVM_API_TOKEN (or base_url and token)")
        parsed = urllib.parse.urlsplit(base)
        if parsed.scheme not in ("https", "http") or parsed.username or parsed.password:
            raise ValueError("base_url must be an http(s) URL without user info")
        refuse_token_in_clear(parsed)
        self.base = base.rstrip("/")
        self.api_token = token
        self.device = {"platform": platform, **dict(device)}
        self.app_sha256 = app_sha256
        self.launch = dict(launch) if launch else None
        self.labels = dict(labels)
        self.idle_minutes = idle_minutes
        self.session: Session | None = None
        self._sleep = sleep

    async def _call(self, method: str, path: str, body: Any = None, key: str = "", token: str = "",
                    timeout: float = ATTEMPT_TIMEOUT_S) -> tuple[Any, Mapping[str, str]]:
        answer = await self._send(method, path, body, key, token, timeout)
        return parse_json(answer.body, f"{method} {path}"), answer.headers

    async def _send(self, method: str, path: str, body: Any = None, key: str = "", token: str = "",
                    timeout: float = ATTEMPT_TIMEOUT_S) -> Answer:
        headers = {"Authorization": "Bearer " + (token or self._token()), "Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body, separators=(",", ":")).encode()
            headers["Content-Type"] = "application/json"
        if key:
            headers["Idempotency-Key"] = key
        start, backoff = time.monotonic(), 0.25
        while True:
            try:
                answer: Answer | None = await asyncio.to_thread(request, method, self.base + path, headers, data,
                                                                timeout)
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                answer, err = None, MobileEnvError(f"DraftVM API at {self.base}: {e}")
            else:
                if 200 <= answer.status < 300:
                    return answer
                err = error_of(answer, f"{method} {path}")
            wait = retry_wait(answer, err)
            if wait is None:
                raise err
            if wait == 0:
                wait, backoff = backoff, min(2 * backoff, 2.0)
            if time.monotonic() - start + wait >= RETRY_BUDGET_S:
                raise MobileEnvError(f"{err} (retried for {RETRY_BUDGET_S:.0f} s)", err.status)
            await self._sleep(wait)

    def _token(self) -> str:
        return self.session.token if self.session and self.session.token else self.api_token

    async def create(self) -> tuple[Session, dict[str, Any]]:
        """A running session, kept the moment the create answers so that close() ends it whatever happens next; the
        create never waits itself, so no proxy's bound meets a held request. One that ends
        first is dropped, and one whose app did not install or that is still provisioning at the bound is ended,
        each an error."""
        body: dict[str, Any] = {"device": self.device, "labels": self.labels}
        if self.idle_minutes:
            body["idleMinutes"] = self.idle_minutes
        if self.app_sha256:
            body["app"] = {"sha256": self.app_sha256}
            if self.launch:
                body["launch"] = self.launch  # how the app is launched: the API refuses one without its app (400)
        s = await self._create(body)
        self.session = Session(id=str(s["id"]), live_url=s.get("liveUrl", ""), token=s.get("sessionToken", ""))
        try:
            s = await self._until_running(s)
            if s.get("status") != "running":
                self.session = None  # ended or failed: nothing left to end
                raise MobileEnvError(f"session {s.get('id')} is {s.get('status')} ({s.get('reason', '')}), not "
                                     "running", code=str(s.get("reason", "")))
            _check_app(s.get("app"), f"session {s['id']}")
        except MobileEnvError:
            with contextlib.suppress(MobileEnvError):
                await self.end()  # one that fails keeps the session, for close() to end
            raise
        self.session.live_url = s.get("liveUrl") or self.session.live_url
        if self.launch and not self.app_sha256:
            await self.relaunch()  # an app the device already holds (Settings): launched by a step, as a reset does
        return self.session, {"boot_ms": s.get("bootMs"), "queue_ms": s.get("queueMs"), "app": s.get("app")}

    async def _create(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """POST /v1/devices under one key, so a repeat answers the first session; a 429 writes no session and is sent
        again after its Retry-After until QUEUE_BOUND_S."""
        key, start, backoff = _key(), time.monotonic(), 0.25
        while True:
            try:
                s, _ = await self._call("POST", "/v1/devices", body, key=key, token=self.api_token)
            except MobileEnvError as e:
                if e.status != 429:
                    raise
                wait, backoff = e.retry_after_s or backoff, min(2 * backoff, 2.0)
                if time.monotonic() - start + wait >= QUEUE_BOUND_S:
                    raise MobileEnvError(f"{e} (still past the account's Macs' slots after {QUEUE_BOUND_S:.0f} s)",
                                         429, e.code) from e
                await self._sleep(wait)
                continue
            if not isinstance(s, dict) or not s.get("id"):
                raise MobileEnvError(f"the API's answer to a create is no session: {str(s)[:200]}")
            return s

    async def _until_running(self, s: dict[str, Any]) -> dict[str, Any]:
        """The session read every POLL_EVERY_S while it provisions, at most RUNNING_BOUND_S of polls;
        each read is taken whole, its token the create's, which no read carries."""
        for _ in range(int(RUNNING_BOUND_S / POLL_EVERY_S)):
            if s.get("status") != "provisioning":
                return s
            await self._sleep(POLL_EVERY_S)
            read, _ = await self._call("GET", f"/v1/sessions/{_q(str(s['id']))}", token=self.api_token)
            if not isinstance(read, dict) or read.get("id") != s["id"]:
                raise MobileEnvError(f"the API's answer is no read of {s['id']}: {str(read)[:200]}")
            s = read
        if s.get("status") == "provisioning":
            raise MobileEnvError(f"session {s['id']} still provisioning after {RUNNING_BOUND_S:.0f} s, past every "
                                 "bound the API keeps")
        return s

    async def _actions(self, steps: list[dict[str, Any]], tree: str, shot: str, settle_ms: int) -> dict[str, Any]:
        assert self.session
        body = {"steps": steps, "observe": {"tree": tree, "screenshot": shot, "settleMs": settle_ms}}
        r, _ = await self._call("POST", f"/v1/sessions/{_q(self.session.id)}/actions", body, key=_key())
        return r

    async def act(self, steps: list[dict[str, Any]], settle_ms: int) -> tuple[Observation, dict[str, Any]]:
        """The steps, then one observation; the answer carries the steps' results and any recovery."""
        r = await self._actions(steps, "full", "full", settle_ms)
        return _api_observation(r), r

    async def relaunch(self) -> None:
        if not self.launch:
            raise ValueError("a relaunch reset needs launch={'bundleId': ...}")
        r = await self._actions([{"action": "launch", "args": self.launch}], "none", "none", SETTLE_MS)
        check_launch(r.get("steps"), f"session {self.session.id if self.session else ''}")

    async def observe(self, settle_ms: int) -> Observation:
        obs, _ = await self.act([], settle_ms)
        return obs

    async def frame(self) -> bytes:
        assert self.session
        return (await self._send("GET", f"/v1/sessions/{_q(self.session.id)}/screenshot?settleMs=0")).body

    async def end(self) -> None:
        if self.session is None:
            return
        try:
            await self._call("POST", f"/v1/sessions/{_q(self.session.id)}/end", {}, key=_key())
        except MobileEnvError as e:
            if e.status not in (401, 404, 409):  # already ended: its own token is 401, a terminal session 409
                raise
        self.session = None


def _check_app(app: Any, where: str) -> None:
    """An app the API answers installed false (app_invalid, install_failed, launch_failed...)
    fails the reset as infrastructure: the device is up, but not the episode's app."""
    if isinstance(app, Mapping) and app.get("installed") is False:
        raise MobileEnvError(f"{where}: the app is not installed ({app.get('error', '')}: {app.get('detail', '')})",
                             code=str(app.get("error", "")))


def _api_observation(r: Mapping[str, Any]) -> Observation:
    o = r.get("observation") or {}
    shot = o.get("screenshot") or {}
    jpeg = None
    url = str(shot.get("url", ""))
    if url.startswith(INLINE_JPEG):
        jpeg = base64.b64decode(url[len(INLINE_JPEG):])
    screen = o.get("screen") or {}
    return Observation(
        screenshot=jpeg,
        width=int(shot.get("width") or screen.get("width") or 0),
        height=int(shot.get("height") or screen.get("height") or 0),
        tree=[element(e, {k: int((e.get("frame") or {}).get(k, 0)) for k in ("x", "y", "width", "height")})
              for e in (o.get("tree") or [])],
        app_state=str(o.get("appState") or "unknown"),
        settled=bool(o.get("settled")),
        tree_truncated=bool(o.get("treeTruncated")),
        tree_reason=str(o.get("treeReason") or ""),
    )


def _key() -> str:
    return "rl-" + secrets.token_hex(16)


def _q(s: str) -> str:
    return urllib.parse.quote(s, safe="")
