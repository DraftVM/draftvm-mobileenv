"""The verifier's slot: its working copy restored by a copy-on-write clone of its prepared base, the locks two
slots share (the bare mirror, the Simulator a test run takes), the task's commands run in it (commands.py), and the
test report found and handed to its parser (reports.py).
"""

from __future__ import annotations

import contextlib
import dataclasses
import glob as globmod
import hashlib
import json
import os
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from commands import (MIRROR_TIMEOUT_S, TOOL_TIMEOUT_S, InfraError, RunResult, SubprocessRunner, run_tool, expand,
                      file_lock, read_regular)
from reports import parse_jest_json, parse_junit, parse_xcresult_tests
from task_spec import Task, fill_canary
from trees import clone_tree, discard, discard_leftovers

# What the candidate's code can reach is asked of os.path, never Path.is_dir or exists: before Python 3.14 those raise
# PermissionError on a link to what this user cannot read
LOCK_FILES = ("Package.resolved", "yarn.lock", "package-lock.json", "gradle.lockfile")
LOCK_FILE_MAX = 16 << 20  # 30 times the largest the tasks resolve (task 09's yarn.lock, 550 KB)
ENV_ALLOW = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "USER", "LOGNAME", "SHELL", "TERM")
# The largest real report is Gradle's 55 KB and Jest's 10 KB (2026-12-17); the candidate's code can write one, sparse
# and free to it, so past this it reads as no report.
MAX_REPORT_BYTES = 16 << 20
# A cold prepare fetches what each episode's build then reuses (Android's took 101.5 to 170.7 s on an M1
# Mac mini): its setup and its build each get this many of an episode's budget, which leaves a slow
# network room and stops a hung one.
PREPARE_TIMEOUTS = 2

# Every git call of a grade reads none of its user's files: a filter or a hook there would run in it, and an ignore would
# change its verdict. git reads ~/.config/git/ignore and attributes whatever GIT_CONFIG_GLOBAL says.
# The host's own env wins: a mirror behind a
# proxy names its file by GIT_CONFIG_GLOBAL, never a GIT_CONFIG_COUNT, which would take the last two rules' place.
GIT_ENV = {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "GIT_ATTR_NOSYSTEM": "1",
           "GIT_CONFIG_COUNT": "2", "GIT_CONFIG_KEY_0": "core.excludesFile", "GIT_CONFIG_VALUE_0": "/dev/null",
           "GIT_CONFIG_KEY_1": "core.attributesFile", "GIT_CONFIG_VALUE_1": "/dev/null"}


# ---------------------------------------------------------------------------------------------------------------------
# The host and its commands


@dataclasses.dataclass
class HostConfig:
    work_root: Path
    host_id: str
    ios_destination: str = ""  # platform=iOS Simulator,id=<udid>
    ios_runtime: str = ""  # recorded in the replay manifest, e.g. "iOS 27.0"
    env: Mapping[str, str] = dataclasses.field(default_factory=dict)  # DEVELOPER_DIR, JAVA_HOME, GRADLE_USER_HOME...

    def __post_init__(self) -> None:
        # absolute, as its commands run in folders of their own; and no link on it now, so one seen later was put there
        self.work_root = Path(os.path.realpath(self.work_root))

    def command_env(self, extra: Mapping[str, str]) -> dict[str, str]:
        env = {k: os.environ[k] for k in ENV_ALLOW if k in os.environ}
        env.update(self.env)
        env.update(extra)
        return env


class Slots:
    """N slots; a verification takes the lowest free slot of its task and platform, so each slot's working copy is
    used by one episode at a time and stays warm for the next."""

    def __init__(self, n: int):
        self.sem = threading.Semaphore(n)
        self.lock = threading.Lock()
        self.busy: set[tuple[str, str, int]] = set()
        self.n = n

    @contextlib.contextmanager
    def take(self, key: tuple[str, str]) -> Iterator[int]:
        self.sem.acquire()
        with self.lock:
            i = next(i for i in range(self.n) if (*key, i) not in self.busy)  # the semaphore leaves one free
            self.busy.add((*key, i))
        try:
            yield i
        finally:
            with self.lock:
                self.busy.discard((*key, i))
            self.sem.release()


# ---------------------------------------------------------------------------------------------------------------------
# The workspace: a mirror, a prepared base per slot, and the slot's working copy


def toolchain(report: str, host: HostConfig) -> dict[str, str]:
    """The versions that change a build of this report kind on this host; an absent tool is recorded as absent. Run
    twice an episode (the slot's key and the replay manifest), 0.02 to 0.07 s each (an M1 Mac mini, 2026-12-20, n = 18, the
    first call the slowest), against an episode's ten seconds and more."""
    env = host.command_env({})
    java = f"{env['JAVA_HOME']}/bin/java" if env.get("JAVA_HOME") else "java"  # as gradlew picks it
    cmds = {"xcresult": {"xcode": ["xcodebuild", "-version"]}, "junit": {"java": [java, "-version"]},
            "jest-json": {"node": ["node", "--version"]}}[report]
    out = {}
    for name, argv in cmds.items():
        try:
            # A version manager's java or node (jenv, nodenv, asdf) answers by the folder it runs in: here the work root,
            # which gives each caller the version a build under it uses, and no file of a candidate's a say.
            host.work_root.mkdir(parents=True, exist_ok=True)
            # 60 s: past any cold start (0.07 s above), so only a tool that hangs reaches it
            p = subprocess.run(argv, cwd=host.work_root, capture_output=True, text=True, env=env, timeout=60)
            out[name] = " ".join((p.stdout + p.stderr).split())[:120]
        except (OSError, subprocess.TimeoutExpired):
            out[name] = "absent"
    if report == "xcresult" and host.ios_runtime:
        out["ios_runtime"] = host.ios_runtime
    return out


REPO, DD = "repo", "dd"  # in a slot's folder: the working copy, and Xcode's DerivedData


class Workspace:
    """A task's working copy for one platform in one slot (a slot is one episode at a time). The prepared base is set
    up and built at the working copy's own path, then kept as a clone; each reset clones it back, so absolute paths in
    build products stay valid and a build after a reset is incremental."""

    def __init__(self, task: Task, platform: str, host: HostConfig, slot: int = 0, runner: SubprocessRunner | None = None):
        self.task, self.platform, self.slot = task, platform, slot
        self.host = dataclasses.replace(host, env={**GIT_ENV, **host.env})
        self.spec = task.verify[platform]
        self.runner = runner or SubprocessRunner()
        org_repo = task.repo_url.removeprefix("https://github.com/")
        self.mirror = host.work_root / "mirrors" / (org_repo + ".git")
        self.dir = host.work_root / "slots" / task.id / platform / f"slot{slot}"
        self.repo = self.dir / REPO
        self.dd = self.dir / DD
        self.prepared_base = self.dir / "prepared-base"
        self.prepared_dd = self.dir / "prepared-dd"
        self.marker = self.dir / "prepared.json"

    @contextlib.contextmanager
    def locked(self) -> Iterator[None]:
        """The slot held for one episode, against another thread or process given the same slot (a LocalGrader's
        concurrent rewards, a server and a sweep on one work root)."""
        with file_lock(self.dir.with_name(self.dir.name + ".lock")):
            yield

    @property
    def mirror_lock(self) -> Path:
        """Every slot and task on the repository, and every process on this work root, around the mirror's clone and
        fetch and the slot's fetch from it: two fetches into one mirror race on its refs."""
        return self.mirror.with_name(self.mirror.name + ".lock")

    @property
    def destination_lock(self) -> Path:
        """One test run at a time on the host's Simulator, across every slot and process on this work root: two
        xcodebuild test runs on one device fail each other."""
        name = hashlib.sha256(self.host.ios_destination.encode()).hexdigest()[:16]
        return self.host.work_root / "locks" / f"destination-{name}.lock"

    def values(self) -> dict[str, str]:
        return {"workdir": str(self.repo), "platform": self.platform, "destination": self.host.ios_destination,
                "derived_data": str(self.dd), "report": str(self._report_path())}

    def _report_path(self) -> Path:
        return self.dir / ("result.xcresult" if self.spec.report == "xcresult" else "report.json")

    def env(self) -> dict[str, str]:
        v = self.values()
        extra = {k: expand([x], v)[0] for k, x in self.spec.env.items()}
        extra["DRAFTVM_PLATFORM"] = self.platform
        return self.host.command_env(extra)

    def _key(self) -> dict[str, Any]:
        # the toolchain the replay manifest names (an update keeps the paths): a base built by another is built again
        return {"commit": self.task.commit, "verify": self.spec.to_json(),
                "destination": self.host.ios_destination if self.needs_destination() else "",
                "toolchain": toolchain(self.spec.report, self.host)}

    def prepared(self) -> bool:
        got = read_regular(self.marker, 1 << 16)  # a FIFO the candidate's code left blocked
        # Designed out: a marker it wrote that the JSON parser raises on: the bytes are compared, never parsed
        return (got is not None and got[0] == json.dumps(self._key()).encode() and os.path.isdir(self.prepared_base)
                and not any(p.is_symlink() for p in (self.prepared_base, self.prepared_dd)))  # a copy would keep a link

    def deps_sha256(self) -> str | None:
        """What the prepare resolved, named: SHA-256 over the lock files at the prepared base's root (SwiftPM's
        Package.resolved, which a prepare writes when the repository has none; yarn's, npm's, Gradle's). A dependency
        that follows a branch resolves to another revision on another day; this puts that in the replay manifest."""
        h, found = hashlib.sha256(), False
        for name in LOCK_FILES:
            # bounded, through no link (the candidate's code can write it). Known limit: lock files that differ
            # only past LOCK_FILE_MAX, 30 times any the tasks resolve, hash alike; upgrade: hash the rest in chunks
            got = read_regular(self.prepared_base / name, LOCK_FILE_MAX)
            if got is not None:
                h.update(name.encode() + b"\0" + got[0] + b"\0")
                found = True
        return h.hexdigest() if found else None

    def needs_destination(self) -> bool:
        """A task whose commands name {destination}: an xcodebuild on a Simulator. A Jest task on ios needs none."""
        return any("{destination}" in a for argv in (self.spec.setup or (), self.spec.build, self.spec.test) for a in argv)

    def prepare(self, log: Callable[[str], None] = lambda _: None) -> dict[str, Any]:
        """The prepared base: the pinned commit checked out, set up and built. Idempotent; an infra failure raises."""
        if self.needs_destination() and not self.host.ios_destination:
            raise InfraError("this task's commands run on an iOS Simulator: give the host's ios_destination")
        if self.prepared():
            return {"prepared": "kept"}
        t0 = time.monotonic()
        self.dir.mkdir(parents=True, exist_ok=True)
        self._no_link_on_the_way()
        discard_leftovers(self.dir)
        for p in (self.repo, self.dd, self.prepared_base, self.prepared_dd):
            if os.path.lexists(p):
                discard(p)  # a rename: a folder it cannot read still goes
        self.marker.unlink(missing_ok=True)
        with file_lock(self.mirror_lock):
            self._mirror()
            # the pinned commit alone, never a clone: the mirror holds the fix
            self._git(["init", "--quiet", str(self.repo)], self.dir)
            # v2, whatever the user's git says: v0 refuses a commit that is no branch's tip. No FETCH_HEAD: it names the
            # mirror.
            self._git(["-c", "protocol.version=2", "fetch", "--quiet", "--depth", "1", "--no-write-fetch-head",
                       self.mirror.as_uri(), self.task.commit], self.repo)
        self._git(["-c", "advice.detachedHead=false", "checkout", "--quiet", self.task.commit], self.repo)
        out: dict[str, Any] = {}
        budget = self.task.timeout_s * PREPARE_TIMEOUTS
        for name, argv in (("setup", self.spec.setup), ("build", self.spec.build)):
            if not argv:
                continue
            r = self.runner.run(expand(argv, self.values()), self.repo, self.env(), budget, self.dir / f"prepare-{name}.log")
            out[f"{name}_ms"] = r.duration_ms
            log(f"prepare {self.task.id}/{self.platform}: {name} exit {r.exit_code} in {r.duration_ms / 1000:.1f} s")
            if r.exit_code != 0 or r.timed_out:
                raise InfraError(f"prepare {name} failed at base (exit {r.exit_code}); see {self.dir}/prepare-{name}.log")
        clone_tree(self.repo, self.prepared_base)
        if os.path.exists(self.dd):
            clone_tree(self.dd, self.prepared_dd)
        self.marker.write_bytes(json.dumps(self._key()).encode())
        out["prepare_ms"] = (time.monotonic() - t0) * 1000.0
        return out

    def _no_link_on_the_way(self) -> None:
        """Before a delete in the slot: the candidate's code could have put a link for its folder, or any above it, to
        have what it names deleted. One put there after this look is not covered."""
        if os.path.realpath(self.dir) != str(self.dir):
            raise InfraError(f"{self.dir}: a link on the way to the slot")

    def _mirror(self) -> None:
        if not os.path.exists(self.mirror):
            part = self.mirror.with_name(self.mirror.name + ".part")  # a clone cut off by a kill is no mirror
            if os.path.lexists(part):
                discard(part)
            self._git(["clone", "--quiet", "--mirror", self.task.repo_url, str(part)], part.parent, MIRROR_TIMEOUT_S)
            part.rename(self.mirror)
        r = run_tool(["git", "-C", str(self.mirror), "cat-file", "-e", self.task.commit + "^{commit}"], self.mirror,
                  self.host.command_env({}))
        if r.returncode != 0:
            self._git(["fetch", "--quiet", "origin", self.task.commit], self.mirror, MIRROR_TIMEOUT_S)

    def _git(self, args: list[str], cwd: Path, timeout_s: float = TOOL_TIMEOUT_S) -> None:
        r = run_tool(["git", *args], cwd, self.host.command_env({"GIT_TERMINAL_PROMPT": "0"}), timeout_s)
        if r.returncode != 0:
            raise InfraError(f"git {' '.join(args[:2])} failed: {r.stderr.decode(errors='replace').strip()[-500:]}")

    def reset(self) -> float:
        """The working copy back to the prepared base; ms taken."""
        t0 = time.monotonic()
        self._no_link_on_the_way()
        clone_tree(self.prepared_base, self.repo)
        if os.path.exists(self.prepared_dd):
            clone_tree(self.prepared_dd, self.dd)
        elif os.path.lexists(self.dd):
            discard(self.dd)
        # the last grade's: its hidden tests' output, one `cat ../test.log` away from an agent that works in this slot
        for p in (self._report_path(), self.dir / "build.log", self.dir / "test.log"):
            if os.path.isdir(p) and not p.is_symlink():  # whatever is at its name, a link too, which exists() would follow
                discard(p)  # renamed: a folder it cannot read stops no reset
            else:
                with contextlib.suppress(FileNotFoundError):
                    p.unlink()
        return (time.monotonic() - t0) * 1000.0

    def ignored(self, paths: list[str]) -> list[str]:
        """The paths git ignores in the reset working copy: dependencies and build output (node_modules, build/,
        .gradle/). `git apply` writes there too, and a patch to node_modules/jest could pass every hidden test, so a
        candidate may not. A tracked file is never reported, whatever the ignore rules say."""
        if not paths:
            return []
        r = run_tool(["git", "check-ignore", "-z", "--stdin"], self.repo, self.host.command_env({}),
                  data=b"\0".join(os.fsencode(p) for p in paths) + b"\0")
        if r.returncode not in (0, 1):  # 1: none ignored
            raise InfraError(f"git check-ignore failed: {r.stderr.decode(errors='replace').strip()[-300:]}")
        return [os.fsdecode(x) for x in r.stdout.split(b"\0") if x]

    def apply(self, patch: str) -> tuple[bool, str]:
        # Designed out: a patch file in the slot, which named the hidden tests to the candidate's code and blocked the
        # grade as a FIFO: the patch goes on stdin
        for args in (["apply", "--check", "--whitespace=nowarn", "-"], ["apply", "--whitespace=nowarn", "-"]):
            r = run_tool(["git", *args], self.repo, self.host.command_env({}), data=patch.encode("utf-8"))
            if r.returncode != 0:
                return False, r.stderr.decode(errors="replace").strip()[-2000:]
        return True, ""

    # Known limit: the candidate's build and tests run as this process's user, so its code can write the slot, its prepared
    # base and the report path (README.md, Security).
    def run(self, which: str, timeout_s: float, canary: Sequence[str] = ()) -> RunResult:
        """The build or the test command, the canary's name of the episode filled in (an -only-testing naming it)."""
        argv = [fill_canary(a, canary) for a in expand(self.spec.build if which == "build" else self.spec.test,
                                                         self.values())]
        shared = which == "test" and self.needs_destination()
        held = file_lock(self.destination_lock) if shared else contextlib.nullcontext()
        with held:
            return self.runner.run(argv, self.repo, self.env(), timeout_s, self.dir / f"{which}.log")

    def _junit_files(self) -> list[Path]:
        """Gradle's own reports, TEST-<class>.xml under the task's glob: any other XML there is no report of Gradle's,
        and a candidate's product code runs in the test JVM and could write one. The glob is
        matched under the working copy (root_dir), so a [ or * in the work root's path is never read as a pattern."""
        names = globmod.glob(self.spec.report_path, root_dir=self.repo, recursive=True)
        return sorted(self.repo / n for n in names if Path(n).name.startswith("TEST-") and n.endswith(".xml"))

    def report(self) -> dict[str, str] | None:
        """Each test id's outcome from the report the test command wrote; None when there is none, or none readable
        (the candidate's to answer for: its code runs in the tests and can garble, swap or block what they write)."""
        path = self._report_path()
        try:
            if self.spec.report == "junit":
                texts, left = {}, MAX_REPORT_BYTES
                for f in self._junit_files():
                    got = read_regular(f, left)
                    if got is None or len(got[0]) > left:
                        return None
                    texts[f.name], left = got[0].decode("utf-8", "replace"), left - len(got[0])
                return parse_junit(texts) if texts else None
            if self.spec.report == "jest-json":
                got = read_regular(path, MAX_REPORT_BYTES)
                if got is None or len(got[0]) > MAX_REPORT_BYTES:
                    return None
                return parse_jest_json(got[0].decode("utf-8", "replace"))
            if not os.path.isdir(path):  # a result bundle is a folder; False, not a raise, in a locked one
                return None
            r = run_tool(["xcrun", "xcresulttool", "get", "test-results", "tests", "--path", str(path), "--format",
                          "json"], Path("/"), self.env())  # not the working copy, which the candidate's code can lock
            return parse_xcresult_tests(r.stdout.decode("utf-8", "replace")) if r.returncode == 0 else None
        except (ValueError, ET.ParseError, AttributeError, TypeError, RecursionError):  # the last: nested 200,000 deep
            return None

    def clear_reports(self) -> None:
        for f in self._junit_files() if self.spec.report == "junit" else ():
            f.unlink()
