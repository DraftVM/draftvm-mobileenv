"""An OpenEnv-compatible HTTP reward server for the mobile coding tasks, iOS and Android.

Routes, bodies and the loopback rule: README.md, "Use it from a trainer".
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hmac
import json
import os
import secrets
import socket
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))

import verifier as vf
from trajectory_exporter import TrajectoryWriter, stop_on_sigterm, store_for
from bearer import LOOPBACK

# A patch at its cap, JSON-escaped at worst (a control byte is six, \u00XX), and the rest of the body.
MAX_BODY = 6 * vf.MAX_PATCH_BYTES + (64 << 10)
# A connection's socket reads and writes bounded, and the connections served at once: a client that sends half a
# request holds a thread for at most this long, and no more than this many threads wait.
CONNECTION_TIMEOUT_S = 30
# A request's headers and body read within this, however its bytes are spaced: a body at its cap at 50 KB/s. The
# timeout above is per read, so a byte every 29 s alone kept a thread for good.
REQUEST_READ_S = 120
MAX_CONNECTIONS = 64  # a thread a connection: past the slots a host runs, and a flood's bound
NAME = "draftvm-mobile-coding"
VERSION = "0.1.0"
SUBMIT_HELP = 'Send the action {"type": "submit_patch", "patch": "..."}, its patch ' + vf.PATCH_RULES + "."

ACTION_SCHEMA = {"type": "object", "required": ["type", "patch"], "additionalProperties": False,
                 "properties": {"type": {"const": "submit_patch"}, "patch": {"type": "string", "maxLength": vf.MAX_PATCH_BYTES}}}
OBSERVATION_SCHEMA = {"type": "object", "properties": {
    "task_id": {"type": "string"}, "platform": {"enum": list(vf.PLATFORMS)}, "prompt": {"type": "string"},
    "repo": {"type": "object"}, "verifier": {"type": ["object", "null"]}}}
STATE_SCHEMA = {"type": "object", "properties": {"episode_id": {"type": "string"}, "step_count": {"type": "integer"},
                                                 "task_id": {"type": "string"}, "platform": {"type": "string"},
                                                 "done": {"type": "boolean"}}}


class BadRequest(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclasses.dataclass
class EpisodeState:
    episode_id: str
    task: vf.Task
    platform: str
    seed: int
    step_count: int = 0
    reward: float | None = None
    created: float = dataclasses.field(default_factory=time.time)

    @property
    def done(self) -> bool:
        return self.step_count > 0  # one submission an episode


class MobileCodingEnv:
    """The environment without its transport: what each route does."""

    def __init__(self, tasks: list[vf.Task], grader: vf.HostGrader, *, recorder: TrajectoryWriter | None = None,
                 max_episodes: int = 10_000, platforms: tuple[str, ...] = vf.PLATFORMS):
        self.platforms = platforms
        self.pairs = [(t, p) for t in sorted(tasks, key=lambda t: t.id) for p in t.platforms if p in platforms]
        if not self.pairs:
            raise ValueError("no task on these platforms")
        self.tasks = {t.id: t for t, _ in self.pairs}
        self.grader = grader
        self.recorder = recorder
        self.episodes: dict[str, EpisodeState] = {}
        self.lock = threading.Lock()
        self.record_lock = threading.Lock()
        # Known limit: episodes live in memory, the oldest dropped past max_episodes (a dropped one's step is 404); keep
        # them in a file when a trainer runs past 10,000 open episodes at once.
        self.max_episodes = max_episodes

    def _pick(self, seed: int | None, task_id: str | None, platform: str | None) -> tuple[vf.Task, str]:
        if task_id is not None:
            # a list is no key
            task = self.tasks.get(task_id) if isinstance(task_id, str) else None
            if task is None:
                raise BadRequest(422, f"unknown task_id {task_id!r}")
            served = [p for p in task.platforms if p in self.platforms]
            p = platform or served[0]
            if p not in served:
                raise BadRequest(422, f"{task_id} is served on {served}, not {p!r}")
            return task, p
        pairs = [(t, p) for t, p in self.pairs if platform is None or p == platform]
        if not pairs:
            raise BadRequest(422, f"no task declares {platform!r}")
        return pairs[(seed or 0) % len(pairs)]

    def reset(self, body: Mapping[str, Any]) -> dict[str, Any]:
        seed = body.get("seed")
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool) or seed < 0):
            raise BadRequest(422, "seed is an integer >= 0")
        eid = body.get("episode_id") or "ep-" + secrets.token_hex(8)
        if not isinstance(eid, str) or not 1 <= len(eid) <= 255:
            raise BadRequest(422, "episode_id is a string of at most 255 characters")
        platform = body.get("platform")
        if platform is not None and platform not in vf.PLATFORMS:
            raise BadRequest(422, f"platform is one of {list(vf.PLATFORMS)}")
        task, p = self._pick(seed, body.get("task_id"), platform)
        with self.lock:
            if eid in self.episodes:
                raise BadRequest(409, f"episode {eid} exists")
            if len(self.episodes) >= self.max_episodes:
                oldest = min(self.episodes.values(), key=lambda e: e.created)
                del self.episodes[oldest.episode_id]
            self.episodes[eid] = EpisodeState(eid, task, p, seed or 0)
        return {"observation": self._task_observation(task, p), "reward": None, "done": False,
                "metadata": {"episode_id": eid, "task_id": task.id, "platform": p}}

    def _task_observation(self, task: vf.Task, platform: str) -> dict[str, Any]:
        return {"task_id": task.id, "platform": platform, "title": task.title, "difficulty": task.difficulty,
                "prompt": task.prompt, "repo": {"url": task.repo_url, "commit": task.commit},
                "instructions": SUBMIT_HELP, "verifier": None}

    def step(self, body: Mapping[str, Any]) -> dict[str, Any]:
        eid = body.get("episode_id")
        with self.lock:
            ep = self.episodes.get(eid) if isinstance(eid, str) else None
            if ep is None:
                raise BadRequest(404, "unknown episode_id: reset first, and send its episode_id with each step")
            if ep.done:
                raise BadRequest(409, f"episode {eid} is done")
            patch = _patch_of(body.get("action"))
            ep.step_count += 1  # done from here: a second step is 409 even while this one runs
        t0 = self.recorder.now_ms() if self.recorder is not None else 0  # the host's part: grading, not the agent's
        result = self.grader.grade(ep.task, ep.platform, patch)
        ep.reward = result.reward
        if self.recorder is not None:
            with self.record_lock:
                vf.record_coding_episode(self.recorder, ep.task, ep.platform, patch, result, self.grader.host,
                                         policy="server", seed=ep.seed, started_at_ms=t0)
        obs = self._task_observation(ep.task, ep.platform)
        obs["verifier"] = result.to_json()
        return {"observation": obs, "reward": result.reward, "done": True,
                "metadata": {"episode_id": ep.episode_id, "truncated": result.timed_out,
                             "infra_error": result.infra_error, "reason": result.reason}}

    def verify(self, body: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(body.get("task_id"), str):
            raise BadRequest(422, "task_id is required")
        task, p = self._pick(None, body["task_id"], body.get("platform"))
        result = self.grader.grade(task, p, _patch(body.get("patch")))
        return {"reward": result.reward, "verifier": result.to_json()}

    def state(self, eid: str | None) -> dict[str, Any]:
        with self.lock:  # a reset may drop the oldest episode meanwhile
            ep = self.episodes.get(eid or "")
        if ep is None:
            raise BadRequest(404, "unknown episode_id")
        return {"episode_id": ep.episode_id, "step_count": ep.step_count, "task_id": ep.task.id,
                "platform": ep.platform, "done": ep.done, "reward": ep.reward}

    def metadata(self) -> dict[str, Any]:
        return {"name": NAME, "version": VERSION,
                "description": f"{len(self.tasks)} verifiable mobile coding tasks (iOS and Android): a patch is built "
                               "and tested on a real toolchain, the reward deterministic (no model judges it).",
                "tasks": [{"task_id": t.id, "platforms": [p for p in t.platforms if p in self.platforms],
                           "difficulty": t.difficulty} for t in self.tasks.values()]}

    def schema(self) -> dict[str, Any]:
        return {"action": ACTION_SCHEMA, "observation": OBSERVATION_SCHEMA, "state": STATE_SCHEMA,
                "reset": {"type": "object", "properties": {"seed": {"type": "integer", "minimum": 0},
                                                           "episode_id": {"type": "string"},
                                                           "task_id": {"type": "string"},
                                                           "platform": {"enum": list(vf.PLATFORMS)}}}}


def _patch_of(action: Any) -> str:
    if not isinstance(action, dict) or action.get("type") != "submit_patch" or set(action) != {"type", "patch"}:
        raise BadRequest(422, 'action is {"type": "submit_patch", "patch": "<git diff>"}')
    return _patch(action["patch"])


def _patch(patch: Any) -> str:
    """A patch as it enters: any string. One too large or not UTF-8 is the verifier's to score 0.0, as LocalGrader
    does, never a 422 a trainer drops; MAX_BODY bounds its bytes."""
    if isinstance(patch, str):
        return patch
    raise BadRequest(422, "patch is a string: a git diff")


def make_handler(env: MobileCodingEnv, token: str | None) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = f"{NAME}/{VERSION}"
        protocol_version = "HTTP/1.1"
        timeout = CONNECTION_TIMEOUT_S

        def handle_one_request(self) -> None:
            self.reading = threading.Timer(REQUEST_READ_S, self._cut)  # a thread a request, MAX_CONNECTIONS at most
            self.reading.daemon = True
            self.reading.start()
            try:
                super().handle_one_request()
            except OSError:  # the deadline shut the socket, or the client went: there is no one to answer
                self.close_connection = True
            finally:
                self.reading.cancel()

        def _cut(self) -> None:
            with contextlib.suppress(OSError):
                self.connection.shutdown(socket.SHUT_RDWR)

        def log_message(self, fmt: str, *args: Any) -> None:  # one line per request, never a body
            sys.stderr.write(f"{self.address_string()} {self.command} {self.path.split('?')[0]} {args[1] if len(args) > 1 else ''}\n")

        def _send(self, status: int, body: Any) -> None:
            data = json.dumps(body, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            if not token:  # loopback only, so a request naming another host was sent by a page (DNS rebinding)
                return (urllib.parse.urlsplit("//" + self.headers.get("Host", "")).hostname or "") in LOOPBACK
            got = self.headers.get("Authorization", "")
            return hmac.compare_digest(got.encode(), f"Bearer {token}".encode())

        def _body(self) -> dict[str, Any]:
            if "Transfer-Encoding" in self.headers:  # else read as no body
                raise BadRequest(411, "send the body with a Content-Length, not chunked")
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                raise BadRequest(400, "Content-Length is a number")
            if n > MAX_BODY or n < 0:
                raise BadRequest(413 if n > 0 else 400, f"body over {MAX_BODY >> 20} MiB" if n > 0 else "Content-Length is negative")
            if self.headers.get_content_type() != "application/json":  # what no page sends cross-site unasked
                raise BadRequest(415, "Content-Type is application/json")
            raw = self.rfile.read(n) if n else b"{}"
            self.reading.cancel()  # read in time: the grade that follows may take its own hour
            try:
                v = json.loads(raw or b"{}")
            except ValueError:
                raise BadRequest(400, "body is not JSON")
            if not isinstance(v, dict):
                raise BadRequest(400, "body is a JSON object")
            return v

        def _dispatch(self, routes: Mapping[str, Callable[[], Any]]) -> None:
            path = urllib.parse.urlsplit(self.path).path
            try:
                if path != "/health" and not self._authorized():
                    raise BadRequest(401, "a bearer token is required" if token else "the Host is not this machine")
                fn = routes.get(path)
                if fn is None:
                    raise BadRequest(404, f"no route {self.command} {path}")
                self._send(200, fn())
            except BadRequest as e:
                self.close_connection = True  # a body refused unread cannot be left to read as the next request
                self._send(e.status, {"detail": str(e)})
            except Exception as e:  # an infrastructure failure, never a stack trace on the wire
                sys.stderr.write(f"error on {path}: {type(e).__name__}: {e}\n")
                self._send(500, {"detail": f"internal error: {type(e).__name__}"})

        def do_GET(self) -> None:
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            self._dispatch({"/health": lambda: {"status": "healthy"}, "/metadata": env.metadata,
                            "/schema": env.schema, "/state": lambda: env.state((q.get("episode_id") or [""])[0])})

        def do_POST(self) -> None:
            self._dispatch({"/reset": lambda: env.reset(self._body()), "/step": lambda: env.step(self._body()),
                            "/verify": lambda: env.verify(self._body())})

    return Handler


class _Server(ThreadingHTTPServer):
    """A thread a connection, at most MAX_CONNECTIONS at once: one past it is closed unread."""

    daemon_threads = True

    def __init__(self, *a: Any, **kw: Any):
        super().__init__(*a, **kw)
        self.open = threading.BoundedSemaphore(MAX_CONNECTIONS)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self.open.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.open.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.open.release()


def serve(env: MobileCodingEnv, host: str, port: int, token: str | None) -> ThreadingHTTPServer:
    if host not in LOOPBACK and not token:
        raise SystemExit("a patch is code this host runs: listen on loopback, or set OPENENV_TOKEN for another address")
    return _Server((host, port), make_handler(env, token))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OpenEnv HTTP reward server for DraftVM's mobile coding tasks")
    ap.add_argument("--tasks-root", default=str(vf.TASKS_ROOT))
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--slots", type=int, default=1, help="verifications at once (each slot is a working copy)")
    ap.add_argument("--platform", choices=vf.PLATFORMS, action="append", help="serve only these platforms")
    ap.add_argument("--record", help="a new bundle folder: every graded step recorded as a trajectory")
    ap.add_argument("--artifacts", default="local", help="local, or s3://bucket/prefix for the recorded artifacts")
    vf.add_host_args(ap)
    a = ap.parse_args(argv)
    host = vf.host_from_args(a)
    tasks = [t for t in vf.load_tasks(a.tasks_root) if not a.platform or set(t.platforms) & set(a.platform)]
    recorder = None
    if a.record:
        recorder = TrajectoryWriter(a.record, store_for(a.artifacts, Path(a.record)), host_id=host.host_id)
    grader = vf.HostGrader(host, a.slots, log=lambda m: sys.stderr.write(m + "\n"))
    env = MobileCodingEnv(tasks, grader, recorder=recorder, platforms=tuple(a.platform or vf.PLATFORMS))
    httpd = serve(env, a.bind, a.port, os.environ.get("OPENENV_TOKEN"))
    stop_on_sigterm()
    sys.stderr.write(f"{NAME}: {len(tasks)} tasks on http://{a.bind}:{httpd.server_address[1]}\n")
    sys.stderr.flush()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        vf.kill_running()  # a verification still running: its commands, never orphans under launchd
        if recorder is not None:
            with env.record_lock:  # a step being recorded finishes first
                recorder.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
