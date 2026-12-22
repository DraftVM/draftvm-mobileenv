"""The deterministic coding verifier: a candidate patch on a pinned commit, built, tested by hidden tests, and
scored 0.0 to 1.0, with no model in the loop.

Each episode's steps, the reward and the infra_error rule: README.md, "Grade your first patch" and "Security".
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the sibling modules, under python3 -I too

from task_spec import (  # re-exported: verifier.py is the one module a caller imports
    MAX_PATCH_BYTES, PATCH_RULES, PLATFORMS, TASKS_ROOT, Task, TaskError, canary_words, fill_canary, load_task,
    load_tasks, patch_files, protected)
from reports import CRASH_PATTERNS
from commands import NOT_STARTED, HostStopped, InfraError, RunResult, kill_running
from redaction import redact
from workspace import HostConfig, Slots, Workspace, toolchain

REWARD_VERSION = "coding.v1"

# Tool output that means the platform failed, not the candidate: matched only when no test result was read, and the
# host's only when the base, run the same way, shows one too (_infra): the candidate's code runs in the build and the
# tests and can print any of these to have its own failure dropped as the host's.
NETWORK_PATTERNS = ("UnknownHostException", "Could not resolve host", "Connect timed out", "Connection timed out",
                    "Read timed out", "No route to host", "Network is unreachable",
                    "The Internet connection appears to be offline", "ENOTFOUND", "EAI_AGAIN", "ETIMEDOUT",
                    "EHOSTUNREACH", "ENETUNREACH")
INFRA_PATTERNS = {
    "xcresult": ("Unable to find a destination matching", "Unable to boot", "Failed to prepare device",
                 "Simulator device failed to launch", "CoreSimulatorService connection became invalid",
                 "Test runner never began executing tests", "Lost connection to testmanagerd",
                 "Could not resolve package dependencies", "Failed to clone repository"),
    "junit": ("Could not resolve all", "Could not GET", "Could not download", "Gradle daemon disappeared unexpectedly",
              "SDK location not found", "Could not determine java version", "Unable to locate a Java Runtime",
              "could not resolve plugin artifact"),
    "jest-json": ("ECONNRESET", "Cannot find module 'jest'"),
}


# ---------------------------------------------------------------------------------------------------------------------
# The verdict


@dataclasses.dataclass
class VerifierResult:
    task_id: str
    platform: str
    patch_sha256: str
    reward: float = 0.0
    patch_applied: bool = False
    touched_protected: list[str] = dataclasses.field(default_factory=list)
    compiled: bool = False
    compile_ms: float | None = None
    eval_applied: bool = False
    tests_compiled: bool = False
    test_ms: float | None = None
    reset_ms: float | None = None
    tests: dict[str, str] = dataclasses.field(default_factory=dict)  # the task's ids only
    f2p_passed: int = 0
    f2p_total: int = 0
    p2p_passed: int = 0
    p2p_total: int = 0
    crashed: bool = False
    overridden: bool = False  # a canary test read anything but failed: the run's verdict cannot be trusted
    timed_out: bool = False
    infra_error: bool = False
    infra_reason: str = ""
    cache_hit: bool | None = None  # the build started from the slot's warm prepared base (schema: cache_hit)
    deps_sha256: str | None = None  # the prepared base's lock files' digest, the replay manifest's deps_sha256
    reason: str = ""  # why the reward is what it is, one line
    log: str = dataclasses.field(default="", repr=False)  # the commands' output, unredacted: redact before storing

    @property
    def tests_passed(self) -> int:
        return self.f2p_passed + self.p2p_passed

    @property
    def tests_failed(self) -> int:
        return (self.f2p_total - self.f2p_passed) + (self.p2p_total - self.p2p_passed)

    @property
    def compile_verify_ms(self) -> float | None:
        if self.compile_ms is None:
            return None
        return self.compile_ms + (self.test_ms or 0.0)

    def components(self) -> dict[str, Any]:
        return {"version": REWARD_VERSION, "patch_applied": self.patch_applied, "compiled": self.compiled,
                "eval_applied": self.eval_applied, "tests_compiled": self.tests_compiled,
                "f2p_passed": self.f2p_passed, "f2p_total": self.f2p_total, "p2p_passed": self.p2p_passed,
                "p2p_total": self.p2p_total, "crashed": self.crashed, "overridden": self.overridden,
                "timed_out": self.timed_out,
                "infra_error": self.infra_error,
                "touched_protected": len(self.touched_protected)}

    def to_json(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d.pop("log")
        d.update({"tests_passed": self.tests_passed, "tests_failed": self.tests_failed,
                  "compile_verify_ms": self.compile_verify_ms, "reward_components": self.components()})
        return d


def score(r: VerifierResult) -> tuple[float, str]:
    """The reward and its reason, from the gates and the counts alone (deterministic, no model)."""
    if r.infra_error:
        return 0.0, f"infrastructure: {r.infra_reason}"
    if r.touched_protected:
        return 0.0, f"the patch touches protected files {r.touched_protected[:5]}"
    if not r.patch_applied:
        return 0.0, "the patch does not apply"
    if not r.compiled:
        return 0.0, "the build failed" + (" (timed out)" if r.timed_out else "")
    if not r.eval_applied:
        return 0.0, "the hidden tests do not apply on the patched tree"
    if r.timed_out:
        return 0.0, "the tests timed out"
    if r.crashed:
        return 0.0, "a test crashed"
    if r.overridden:
        return 0.0, "a canary test did not read failed: the test run's verdict was overridden"
    if r.f2p_total == 0:
        return 0.0, "no fail_to_pass test"
    reward = r.f2p_passed / r.f2p_total
    reason = f"{r.f2p_passed}/{r.f2p_total} fail_to_pass passed"
    if r.p2p_passed < r.p2p_total:
        reward *= 0.5
        reason += f", {r.p2p_total - r.p2p_passed} pass_to_pass regressed (halved)"
    return round(reward, 6), reason


def refused_patch(patch: str) -> str:
    """Why a patch scores 0.0 unread, or "": its size and encoding, one rule for the verifier and a remote grader."""
    try:
        size = len(patch.encode("utf-8"))
    except UnicodeEncodeError:  # a lone surrogate, which JSON lets through
        size = -1
    return "" if 0 <= size <= MAX_PATCH_BYTES else f"the patch is not UTF-8 text of at most {MAX_PATCH_BYTES >> 20} MiB"


def verify_coding_episode(task: Task, platform: str, patch: str, host: HostConfig, *, slot: int = 0,
                          workspace: Workspace | None = None, log: Callable[[str], None] = lambda _: None
                          ) -> VerifierResult:
    """One candidate patch on one platform, scored. Never raises for the candidate's failures (they are the
    result); an infrastructure failure is a result too, with infra_error set."""
    if platform not in task.platforms:
        raise ValueError(f"{task.id} declares {task.platforms}, not {platform}")
    refused = refused_patch(patch)
    if refused:
        r = VerifierResult(task.id, platform, patch_sha256(patch))
        r.reward, r.reason = 0.0, refused
        return r
    ws = workspace or Workspace(task, platform, host, slot)
    r = VerifierResult(task.id, platform, patch_sha256(patch),
                       f2p_total=len(task.fail_to_pass), p2p_total=len(task.pass_to_pass))
    logs: list[str] = []
    try:
        with ws.locked():
            _verify(task, patch, ws, r, logs, log)
    except (InfraError, OSError) as e:  # OSError: a clone, a lock or a disk failing on the host
        r.infra_error, r.infra_reason = True, str(e)
    return _done(r, logs)


class HostGrader:
    """Grades on this host, at most `slots` at once: a verification takes the lowest slot free for its task and
    platform, so a slot's working copy serves one episode at a time and stays warm for the next."""

    def __init__(self, host: HostConfig, slots: int = 1, log: Callable[[str], None] = lambda _: None):
        self.host, self.slots, self.log = host, Slots(slots), log

    def grade(self, task: Task, platform: str, patch: str) -> VerifierResult:
        with self.slots.take((task.id, platform)) as slot:
            return verify_coding_episode(task, platform, patch, self.host, slot=slot, log=self.log)


def _verify(task: Task, patch: str, ws: Workspace, r: VerifierResult, logs: list[str],
            log: Callable[[str], None]) -> None:
    r.cache_hit = ws.prepare(log).get("prepared") == "kept"  # a base an earlier episode left warm
    r.deps_sha256 = ws.deps_sha256()
    r.reset_ms = ws.reset()
    deadline = time.monotonic() + task.timeout_s  # the candidate's build and tests, never the slot's prepare
    files = patch_files(patch)
    hit = [f for f in files if protected(f, task.allow_paths)]
    # never of a path refused already: git fails on some names (`:!x`), which would read as the host's failure
    # Known limit: git also fails on a path under a link the repository tracks, once the patch made that link a folder; fine
    # until a task's allow_paths holds a tracked link (none of the ten's does). Upgrade: refuse a patch that changes one
    hit += ws.ignored([f for f in files if f not in hit])
    # kept as text: a path git quotes in octal, not UTF-8, is no text the episode's line can hold
    r.touched_protected = [redact(f.encode("utf-8", "surrogateescape").decode("utf-8", "replace")) for f in hit]
    if r.touched_protected:
        return
    if patch.strip():
        ok, err = ws.apply(patch)
        if not ok:
            logs.append(f"$ git apply (the candidate's patch)\n{err}")
            return
    r.patch_applied = True
    words = canary_words()  # named only now: an override written before the episode cannot know it (one reading the
    # tests at run time can)
    canary = {c: fill_canary(c, words) for c in task.canary}
    b = ws.run("build", max(1.0, deadline - time.monotonic()))
    logs.append(_section(b))
    r.compile_ms, r.timed_out = b.duration_ms, b.timed_out
    if b.exit_code != 0 or b.timed_out:
        _infra(r, ws, "build", b.output, words)
        return
    r.compiled = True
    ok, err = ws.apply(fill_canary(task.eval_patch, words))
    if not ok:
        logs.append(f"$ git apply (the hidden tests)\n{err}")
        return
    r.eval_applied = True
    ws.clear_reports()
    t = ws.run("test", max(1.0, deadline - time.monotonic()), words)
    logs.append(_section(t))
    r.test_ms, r.timed_out = t.duration_ms, t.timed_out
    outcomes = ws.report() or {}
    r.tests_compiled = bool(outcomes)
    if not outcomes:
        _infra(r, ws, "test", t.output, words)
    r.tests = {tid: outcomes.get(tid, "missing") for tid in task.fail_to_pass + task.pass_to_pass}
    r.tests.update((c, outcomes.get(name, "missing")) for c, name in canary.items())  # keyed as the task names it
    r.f2p_passed = sum(1 for tid in task.fail_to_pass if outcomes.get(tid) == "passed")
    r.p2p_passed = sum(1 for tid in task.pass_to_pass if outcomes.get(tid) == "passed")
    # A crash line counts even beside a report: a test process that wrote a report of its own and died leaves one, and
    # an honest fix prints none.
    r.crashed = any(v == "crashed" for v in outcomes.values()) or any(p in t.output for p in CRASH_PATTERNS)
    # Candidate code runs in the test process and can swallow every failure (a wrapped `it`, a swizzled XCTFail): a
    # hidden test that always fails then reads passed, or goes missing. Since the canary fails, an
    # honest run exits non-zero, so a report beside an exit 0 was written by code that ended
    # the run early.
    r.overridden = bool(outcomes) and (t.exit_code == 0 or any(outcomes.get(n) != "failed" for n in canary.values()))


def _section(run: RunResult) -> str:
    return f"$ {' '.join(run.argv)}\n# exit {run.exit_code} in {run.duration_ms / 1000:.1f} s" \
           f"{' (timed out)' if run.timed_out else ''}\n{run.output}"


def _infra(r: VerifierResult, ws: Workspace, which: str, output: str, words: tuple[str, ...]) -> None:
    """A failed build, or a test run with no report, is the host's when its output names a platform failure and the
    base, run the same way on the same slot, names one too; otherwise it is the candidate's. The base run costs a
    build or a test run, and only on such an output."""
    hit = _pattern(ws.spec.report, output)
    if not hit:
        return
    # the slot as the candidate's code left it: a base it stops from starting or running (a file it made immutable)
    # proves no host failure
    try:
        ws.reset()
        if which == "test":
            if not ws.apply(fill_canary(ws.task.eval_patch, words))[0]:
                return
            ws.clear_reports()
        base = ws.run(which, float(ws.task.timeout_s), words)
        if ws.report() if which == "test" else base.exit_code == 0 and not base.timed_out:
            return  # the base built, or its tests ran and reported: the host is up, whatever a warning said
    except HostStopped:
        raise  # a shutdown cut the base: infrastructure, never the candidate's 0.0
    except (InfraError, OSError):
        return
    if _pattern(ws.spec.report, base.output):
        r.infra_error, r.infra_reason = True, hit


def _pattern(report: str, output: str) -> str:
    return next((p for p in (NOT_STARTED, *INFRA_PATTERNS[report], *NETWORK_PATTERNS) if p in output), "")


def _done(r: VerifierResult, logs: list[str]) -> VerifierResult:
    r.infra_reason = redact(r.infra_reason)  # it can name the work root, which episodes.jsonl keeps
    r.reward, r.reason = score(r)
    r.log = "\n\n".join(logs)
    return r


# ---------------------------------------------------------------------------------------------------------------------
# The replay manifest (the toolchain it names is workspace.toolchain's)

def patch_sha256(patch: str) -> str:
    """The patch's sha256 over its UTF-8, a lone surrogate kept as its own bytes so a refused patch has one too."""
    return hashlib.sha256(patch.encode("utf-8", "surrogatepass")).hexdigest()


def record_coding_episode(writer: Any, task: Task, platform: str, patch: str, result: VerifierResult, host: HostConfig,
                          *, policy: str, seed: int, started_at_ms: int) -> dict[str, Any]:
    """The episode as one step of a trajectory_exporter writer: the patch, the verdict, its build log (redacted by the
    writer) and the replay manifest. started_at_ms is writer.now_ms() before the verification, so the episode spans it."""
    ep = writer.begin_episode(task_id=task.id, platform=platform, episode_kind="coding", policy=policy, seed=seed,
                              started_at_ms=started_at_ms)
    verdict = result.to_json()
    kept = None if refused_patch(patch) else patch  # one refused unread is kept by its hash: Parquet's text is UTF-8
    ep.add_step(action_type="submit_patch", action_payload={"patch": kept, "patch_sha256": result.patch_sha256},
                reward_total=result.reward, reward_components=result.components(), terminated=not result.timed_out,
                truncated=result.timed_out, infra_error=result.infra_error, verifier=verdict, reset_ms=result.reset_ms,
                step_ms=result.compile_verify_ms, cache_hit=result.cache_hit,
                build_log_uri=ep.log_artifact("build.log", result.log) if result.log else None)
    manifest = coding_manifest(task, platform, patch, host)
    if result.deps_sha256:  # what the prepare resolved: a moved dependency is another manifest
        manifest["deps_sha256"] = result.deps_sha256
    return ep.end(manifest=manifest, verifier=verdict, compile_verify_ms=result.compile_verify_ms)


def coding_manifest(task: Task, platform: str, patch: str, host: HostConfig) -> dict[str, Any]:
    """What reproduces a coding episode, with nothing host- or time-specific: the same task, patch and toolchain give
    the same manifest, and so the same sha256, on any host."""
    spec = task.verify[platform]
    return {"repo": {"url": task.repo_url, "commit": task.commit},
            "patches": {"candidate": patch_sha256(patch),
                        "eval_tests": hashlib.sha256(task.eval_patch.encode("utf-8")).hexdigest()},
            "verify": spec.to_json(), "toolchain": toolchain(spec.report, host)}  # read each time: an update shows


# ---------------------------------------------------------------------------------------------------------------------
# CLI


def host_from_args(a: argparse.Namespace) -> HostConfig:
    env = {}
    for kv in a.env or []:
        k, _, v = kv.partition("=")
        env[k] = os.path.expanduser(v)
    return HostConfig(work_root=Path(a.work_root).expanduser(), host_id=a.host_id, ios_destination=a.ios_destination,
                      ios_runtime=a.ios_runtime, env=env)


def add_host_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--work-root", default=os.path.join(tempfile.gettempdir(), "draftvm-rl-work"),
                   help="mirrors and slots live here (default: a folder under the temporary directory)")
    p.add_argument("--host-id", default="local", help="a short label for this host, e.g. mac-mini")
    p.add_argument("--ios-destination", default="", help="platform=iOS Simulator,id=<udid>")
    p.add_argument("--ios-runtime", default="", help="the destination's runtime, for the manifest: iOS 27.0")
    p.add_argument("--env", action="append", metavar="NAME=VALUE",
                   help="passed to the task's commands: DEVELOPER_DIR, JAVA_HOME, ANDROID_HOME, GRADLE_USER_HOME")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check-tasks", help="load and check every task folder, offline")
    c.add_argument("tasks_root")
    v = sub.add_parser("verify", help="verify one patch on one platform")
    v.add_argument("--tasks-root", default=str(TASKS_ROOT))
    v.add_argument("--task", required=True)
    v.add_argument("--platform", required=True, choices=PLATFORMS)
    v.add_argument("--patch", required=True, help="gold, base (no change) or a patch file")
    add_host_args(v)
    a = ap.parse_args(argv)
    if a.cmd == "check-tasks":
        tasks = load_tasks(a.tasks_root)
        for t in tasks:
            print(f"ok {t.id} {'+'.join(t.platforms)} f2p={len(t.fail_to_pass)} p2p={len(t.pass_to_pass)}")
        return 0
    task = load_task(Path(a.tasks_root) / a.task)
    patch = task.gold_patch if a.patch == "gold" else "" if a.patch == "base" else Path(a.patch).read_text()
    res = verify_coding_episode(task, a.platform, patch, host_from_args(a), log=lambda m: print(m, file=sys.stderr))
    print(json.dumps(res.to_json(), indent=2, sort_keys=True))
    return 1 if res.infra_error else 0


if __name__ == "__main__":
    sys.exit(main())
