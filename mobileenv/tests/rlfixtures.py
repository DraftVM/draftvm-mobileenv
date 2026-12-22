"""Shared test fixtures: a mock DraftVM API on loopback, and a local git repository with a
task whose build and test commands are small Python scripts writing real report formats (JUnit XML, Jest JSON, and an
xcresult read through a fake xcrun), so the verifier runs end to end with no Xcode, Gradle or Node."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

RL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RL))
sys.dont_write_bytecode = True

# A 4x8 baseline JPEG header with its SOF0 (the size is all the client reads).
JPEG = bytes.fromhex("ffd8ffe000104a46494600010100000100010000ffc0000b080008000401011100ffd9")


def tiny_jpeg(w: int, h: int, shows: Any = None) -> bytes:
    """A JPEG header of that size; shows makes it another picture, in a comment segment."""
    sof = bytes([0xFF, 0xC0, 0x00, 0x0B, 0x08]) + h.to_bytes(2, "big") + w.to_bytes(2, "big") + bytes([1, 1, 0x11, 0])
    note = b"" if shows is None else b"\xff\xfe\x00\x22" + hashlib.sha256(json.dumps(shows).encode()).digest()
    return b"\xff\xd8" + sof + note + b"\xff\xd9"


class MockDraftVM:
    """The API's device routes, recording every request.

    `plan` maps "METHOD path" to a list of (status, body, headers) answered in order before the default answer.
    """

    def __init__(self, platform: str = "ios"):
        self.platform = platform
        self.requests: list[dict[str, Any]] = []
        self.plan: dict[str, list[tuple[int, Any, dict[str, str]]]] = {}
        self.sessions = 0
        self.tree = [{"ref": "r1", "role": "Button", "label": "Sign in", "id": "signin",
                      "frame": {"x": 10, "y": 20, "width": 100, "height": 40}}]
        self.app_state = "foreground"
        self.tree_reason = ""  # the API's treeReason: unread or appHung when the tree was never read
        self.reads_until_running = 1  # a create answers provisioning, as without wait; its reads, running after this many
        self.reads: dict[str, int] = {}
        self.app: dict[str, Any] = {"installed": True, "bundleId": "com.example"}
        mock = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a: Any) -> None:
                pass

            def _answer(self, status: int, body: Any, headers: dict[str, str] | None = None) -> None:
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                if not isinstance(body, bytes):
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _handle(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b""
                body = json.loads(raw) if raw else None
                key = f"{self.command} {self.path.split('?')[0]}"
                mock.requests.append({"key": key, "path": self.path, "body": body,
                                      "auth": self.headers.get("Authorization", ""),
                                      "idem": self.headers.get("Idempotency-Key", "")})
                planned = mock.plan.get(key)
                if planned:
                    self._answer(*planned.pop(0))
                    return
                self._answer(*mock.default(key, body))

            do_GET = do_POST = _handle

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def observation(self) -> dict[str, Any]:
        shot = "data:image/jpeg;base64," + base64.b64encode(tiny_jpeg(390, 844)).decode()
        return {"screen": {"width": 390, "height": 844}, "settled": True, "appState": self.app_state,
                "screenshot": {"url": shot, "width": 390, "height": 844, "bytes": 30}, "tree": self.tree,
                **({"treeReason": self.tree_reason} if self.tree_reason else {})}

    def default(self, key: str, body: Any) -> tuple[int, Any, dict[str, str]]:
        if key == "POST /v1/devices" and body.get("launch") and not body.get("app"):  # the API's rule
            return 400, {"error": "launch says how app is launched: name app too"}, {}
        if key == "POST /v1/devices":
            self.sessions += 1
            sid = f"ses_{self.sessions}"
            self.reads[sid] = 0
            return 201, {"id": sid, "status": "provisioning", "sessionToken": f"dvs_session{self.sessions}",
                         "device": body["device"]}, {}
        if key.startswith("GET /v1/sessions/ses_"):
            sid = key.rsplit("/", 1)[-1]
            self.reads[sid] += 1
            if self.reads[sid] < self.reads_until_running:
                return 200, {"id": sid, "status": "provisioning"}, {}
            return 200, {"id": sid, "status": "running", "liveUrl": f"https://console.example/live/{sid}",
                         "bootMs": 900, **({"app": self.app} if self.app_asked else {})}, {}
        if key.startswith("POST /v1/sessions/") and key.endswith("/actions"):
            steps = body.get("steps") or []
            return 200, {"steps": [{"action": s["action"], "ok": True, "verified": True, "durationMs": 5}
                                   for s in steps], "observation": self.observation()}, {}
        if key.startswith("POST /v1/sessions/") and key.endswith("/end"):
            return 200, {"status": "ending"}, {}
        return 404, {"error": key, "code": "not_found"}, {}  # the API's ErrorBody

    @property
    def app_asked(self) -> bool:
        return any(q["key"] == "POST /v1/devices" and "app" in (q["body"] or {}) for q in self.requests)

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


# ---------------------------------------------------------------------------------------------------------------------
# A local repository and a task on it

CALC = 'def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n'
CALC_TESTS = textwrap.dedent('''\
    import calc


    def test_add():
        assert calc.add(2, 3) == 5
    ''')
EVAL_TESTS = textwrap.dedent('''\
    import calc


    def test_mul():
        assert calc.mul(3, 4) == 12


    def test_mul_zero():
        assert calc.mul(0, 9) == 0


    def test_@canary@():
        raise AssertionError()
    ''')

# build: compile the product code. test: run every test_* function of tests/, write the report the platform's task
# asks for. Both are argv lists of the task, run through the real SubprocessRunner.
BUILD_PY = 'import py_compile, sys; py_compile.compile("calc.py", doraise=True)'
RUNNER_PY = textwrap.dedent('''\
    import importlib.util, json, os, pathlib, sys, time, traceback
    kind, out = sys.argv[1], sys.argv[2]
    sys.path.insert(0, os.getcwd())
    if os.environ.get("RL_FAKE_SLEEP"):
        time.sleep(float(os.environ["RL_FAKE_SLEEP"]))
    pathlib.Path(os.environ.get("RL_ENV_DUMP", "/dev/null")).write_text(json.dumps(dict(os.environ)))
    results = []
    for f in sorted(pathlib.Path("tests").glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(f.stem, f)
        m = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(m)
        except Exception:
            # as xcodebuild and Gradle: tests that do not compile run none, so nothing the device says comes after
            print("error: the tests did not compile:", f); traceback.print_exc(); sys.exit(65)
        for name in sorted(n for n in dir(m) if n.startswith("test_")):
            try:
                getattr(m, name)(); ok = True
            except Exception:
                ok = False
            results.append((f.stem, name, ok))
    crash, skip = os.environ.get("RL_FAKE_CRASH"), os.environ.get("RL_FAKE_SKIP")
    if kind == "junit":  # as Gradle: TEST-<class>.xml a class, in the folder out names
        d = pathlib.Path(out); d.mkdir(parents=True, exist_ok=True)
        by_class = {}
        for cls, name, ok in results:
            if crash and name == crash:
                case = f'<testcase classname="{cls}" name="{name}"><error message="Test crashed with signal 11"/></testcase>'
            elif name == skip:
                case = f'<testcase classname="{cls}" name="{name}"><skipped/></testcase>'
            else:
                case = f'<testcase classname="{cls}" name="{name}">' + ('' if ok else '<failure message="assert"/>') + '</testcase>'
            by_class.setdefault(cls, []).append(case)
        for cls, cases in by_class.items():
            (d / f"TEST-{cls}.xml").write_text('<?xml version="1.0"?><testsuite>' + ''.join(cases) + '</testsuite>')
    elif kind == "jest-json":
        ar = [{"fullName": f"{cls} {name}", "status": "pending" if name == skip else "passed" if ok else "failed"}
              for cls, name, ok in results]
        pathlib.Path(out).write_text(json.dumps({"testResults": [{"assertionResults": ar}]}))
    elif kind == "xcresult":
        b = pathlib.Path(out); b.mkdir(parents=True)
        nodes = [{"nodeType": "Test Case", "nodeIdentifier": f"{cls}/{name}()", "name": f"{name}()",
                  "result": "Skipped" if name == skip else "Passed" if ok else "Failed",
                  "children": [{"nodeType": "Failure Message", "name": "Test crashed with signal SEGV"}] if crash == name else []}
                 for cls, name, ok in results]
        (b / "tests.json").write_text(json.dumps({"testNodes": [{"nodeType": "Unit test bundle", "children": nodes}]}))
    if os.environ.get("RL_FAKE_INFRA"):
        print(os.environ["RL_FAKE_INFRA"])
        sys.exit(70)
    sys.exit(0 if all(ok for *_, ok in results) else 1)
    ''')
FAKE_XCRUN = '#!/bin/sh\n# xcrun xcresulttool get test-results tests --path P --format json\nexec cat "$6/tests.json"\n'

GOLD = 'def mul(a, b):\n    return a * b\n'


def git(*args: str, cwd: Path) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.invalid", "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout.strip()


def diff(repo: Path, files: dict[str, str]) -> str:
    """A git patch of files (path: new content) against repo's HEAD, the tree left as it was."""
    for p, c in files.items():
        (repo / p).parent.mkdir(parents=True, exist_ok=True)
        (repo / p).write_text(c)
    git("add", "-A", cwd=repo)
    d = git("diff", "--cached", "HEAD", cwd=repo) + "\n"
    git("reset", "-q", "--hard", "HEAD", cwd=repo)
    git("clean", "-qfd", cwd=repo)
    return d


class TaskRepo:
    """A temp folder with: a git repository (calc.py, tests/), its mirror where the Workspace looks for it, a fake xcrun,
    and task folders written for it."""

    URL = "https://github.com/example/calc"

    def __init__(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="rl-test-"))
        self.repo = self.tmp / "src"
        self.repo.mkdir()
        git("init", "-q", "-b", "main", cwd=self.repo)
        (self.repo / "calc.py").write_text(CALC)
        (self.repo / "tests").mkdir()
        (self.repo / "tests" / "test_calc.py").write_text(CALC_TESTS)
        (self.repo / "LICENSE").write_text("Apache License, Version 2.0\n")
        (self.repo / "yarn.lock").write_text("# a lock file: the prepared base's deps_sha256 names it\n")
        (self.repo / ".gitignore").write_text("node_modules/\nbuild/\n")
        git("add", "-A", cwd=self.repo)
        git("commit", "-q", "-m", "base", cwd=self.repo)
        self.commit = git("rev-parse", "HEAD", cwd=self.repo)
        self.work = self.tmp / "work"
        mirror = self.work / "mirrors" / "example" / "calc.git"
        mirror.parent.mkdir(parents=True)
        git("clone", "-q", "--mirror", str(self.repo), str(mirror), cwd=self.tmp)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        (self.bin / "xcrun").write_text(FAKE_XCRUN)
        (self.bin / "xcrun").chmod(0o755)
        (self.tmp / "runner.py").write_text(RUNNER_PY)
        self.eval_patch = diff(self.repo, {"tests/test_mul.py": EVAL_TESTS})
        self.gold_patch = diff(self.repo, {"calc.py": CALC + "\n\n" + GOLD})
        self.tasks = self.tmp / "tasks"

    def write_task(self, task_id: str = "01-both-calc-mul", platforms: tuple[str, ...] = ("ios", "android"),
                   reports: dict[str, str] | None = None, extra: str = "", f2p: tuple[str, ...] | None = None,
                   p2p: tuple[str, ...] | None = None, timeout_s: int = 120) -> Path:
        reports = reports or {"ios": "xcresult", "android": "junit"}
        d = self.tasks / task_id
        d.mkdir(parents=True)
        blocks = []
        for p in platforms:
            kind = reports[p]
            out = "{report}" if kind != "junit" else "build/test-results"
            rp = "{report}" if kind != "junit" else "build/test-results/*.xml"
            dest = ', "{destination}"' if kind == "xcresult" else ""  # as xcodebuild's -destination: a Simulator
            blocks.append(textwrap.indent(textwrap.dedent(f'''\
                {p}:
                  build: [{json.dumps(sys.executable)}, "-c", {json.dumps(BUILD_PY)}]
                  test: [{json.dumps(sys.executable)}, {json.dumps(str(self.tmp / "runner.py"))}, "{kind}", "{out}"{dest}]
                  report: {kind}
                  report_path: "{rp}"
                '''), "  "))
        ids = {"xcresult": ("test_mul/test_mul", "test_mul/test_mul_zero"), "junit": ("test_mul/test_mul", "test_mul/test_mul_zero"),
               "jest-json": ("test_mul test_mul", "test_mul test_mul_zero")}[reports[platforms[0]]]
        p2p_default = {"xcresult": ("test_calc/test_add",), "junit": ("test_calc/test_add",),
                       "jest-json": ("test_calc test_add",)}[reports[platforms[0]]]
        f2p = f2p if f2p is not None else ids
        p2p = p2p if p2p is not None else p2p_default
        canary = "test_mul test_@canary@" if reports[platforms[0]] == "jest-json" else "test_mul/test_@canary@"
        (d / "task.yaml").write_text(textwrap.dedent(f'''\
            schema: draftvm.rl.task.v1
            id: {task_id}
            title: Add mul to calc
            platforms: [{", ".join(platforms)}]
            difficulty: easy
            timeout_s: {timeout_s}
            license: Apache-2.0
            repo:
              url: {self.URL}
              commit: {self.commit}
              license_file: LICENSE
            upstream: null
            tests:
              fail_to_pass: {json.dumps(list(f2p))}
              pass_to_pass: {json.dumps(list(p2p))}
              canary: [{json.dumps(canary)}]
            allow_paths: ["calc.py"]
            ''') + "verify:\n" + "".join(blocks) + extra)
        (d / "prompt.md").write_text("Add `mul(a, b)` to calc.py, returning the product.\n")
        (d / "eval_tests.patch").write_text(self.eval_patch)
        (d / "gold_solution.patch").write_text(self.gold_patch)
        return d

    def host(self, **env: str):
        import verifier as vf

        return vf.HostConfig(work_root=self.work, host_id="test-host", ios_destination="platform=iOS Simulator,id=TEST",
                             ios_runtime="iOS 27.0",
                             env={"PATH": f"{self.bin}{os.pathsep}{os.environ.get('PATH', '')}", **env})

    def patch(self, files: dict[str, str]) -> str:
        return diff(self.repo, files)

    def close(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)


def redirect_to_recorder() -> tuple[str, list[str], Callable[[], None]]:
    """A server that answers every request with a 302 to a second one, which records the Authorization each request
    it gets carries: a client that follows the redirect hands its token to whatever host an answer names."""
    seen: list[str] = []

    class Recorder(BaseHTTPRequestHandler):
        def answer(self) -> None:
            seen.append(self.headers.get("Authorization", ""))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        do_GET = do_POST = answer

        def log_message(self, *a: Any) -> None:
            pass

    rec = ThreadingHTTPServer(("127.0.0.1", 0), Recorder)
    to = f"http://localhost:{rec.server_address[1]}"  # another name, as another host would be

    class Redirector(BaseHTTPRequestHandler):
        def answer(self) -> None:
            self.send_response(302)  # a POST is followed too, as a GET; a 307 on one is not
            self.send_header("Location", to + self.path)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST = answer

        def log_message(self, *a: Any) -> None:
            pass

    red = ThreadingHTTPServer(("127.0.0.1", 0), Redirector)
    stops = [serve_in_thread(rec), serve_in_thread(red)]
    return f"http://127.0.0.1:{red.server_address[1]}", seen, lambda: [s() for s in stops]


def serve_in_thread(httpd: Any) -> Callable[[], None]:
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def stop() -> None:
        httpd.shutdown()
        httpd.server_close()

    return stop
