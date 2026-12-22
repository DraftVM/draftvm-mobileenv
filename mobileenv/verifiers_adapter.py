"""The mobile coding tasks as a Prime Intellect `verifiers` environment: the same tasks and the same verdict as
the OpenEnv server, so one suite runs on both.

"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol

sys.path.insert(0, str(Path(__file__).resolve().parent))

import verifier as vfy
from bearer import TOKEN_OPENER, refuse_token_in_clear

TASKS_ROOT = vfy.TASKS_ROOT
SYSTEM_PROMPT = f"You are fixing a mobile codebase. Reply, in a ```diff fenced block, with {vfy.PATCH_RULES}."

_FENCE = re.compile(r"```(?:diff|patch)[^\n]*\n(.*?)```", re.S)


def extract_patch(reply: str) -> str:
    """The diff in a reply: the last ```diff (or ```patch) block, else the reply itself when it starts as a diff, else
    "" (which applies to nothing and scores 0.0)."""
    blocks = _FENCE.findall(reply or "")
    if blocks:
        patch = blocks[-1]
    elif re.match(r"\s*(diff --git |--- a/)", reply or ""):
        patch = reply.strip()
    else:
        return ""
    return patch if patch.endswith("\n") else patch + "\n"


def user_prompt(task: vfy.Task, platform: str) -> str:
    return (f"Repository: {task.repo_url} at commit {task.commit}\nPlatform: {platform}\n\n{task.prompt.strip()}\n")


def rows(tasks: Iterable[vfy.Task], platforms: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """One row per task and platform, in task order: the dataset a trainer iterates."""
    want = set(platforms) if platforms else None
    out = []
    for t in sorted(tasks, key=lambda t: t.id):
        for p in t.platforms:
            if want is None or p in want:
                out.append({"task_id": t.id, "platform": p, "system": SYSTEM_PROMPT, "prompt": user_prompt(t, p),
                            "difficulty": t.difficulty})
    return out


class Grader(Protocol):
    def reward(self, reply: str, task_id: str, platform: str) -> float:
        """The verifier's reward, or vfy.InfraError when it flagged the episode infra_error: verifiers records a
        reward that raises as the rollout's error (its errors.py, "a bad rollout is data, not a crash"), so a trainer
        leaves it out instead of learning a 0.0 the platform caused."""
        ...


def _reward(verdict: Mapping[str, Any], task_id: str, platform: str) -> float:
    if verdict.get("infra_error"):
        raise vfy.InfraError(f"{task_id} on {platform}: infrastructure, not the patch: {verdict.get('infra_reason')}")
    return float(verdict["reward"])


class RemoteGrader:
    """Grades through the OpenEnv server's POST /verify: the training node needs no Xcode or Android toolchain."""

    def __init__(self, url: str | None = None, token: str | None = None, timeout_s: float = 3600.0):
        self.url = (url or os.environ.get("DRAFTVM_RL_VERIFY_URL", "")).rstrip("/")
        if not self.url:
            raise ValueError("give the OpenEnv server's URL, or set DRAFTVM_RL_VERIFY_URL")
        u = urllib.parse.urlsplit(self.url)
        self.token = token if token is not None else os.environ.get("OPENENV_TOKEN", "")
        if self.token:
            refuse_token_in_clear(u)
        self.timeout_s = timeout_s

    def verdict(self, patch: str, task_id: str, platform: str) -> dict[str, Any]:
        body = json.dumps({"task_id": task_id, "platform": platform, "patch": patch}).encode()
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(self.url + "/verify", data=body, headers=headers, method="POST")
        with TOKEN_OPENER.open(req, timeout=self.timeout_s) as resp:  # the configured server
            return json.loads(resp.read())

    def reward(self, reply: str, task_id: str, platform: str) -> float:
        patch = extract_patch(reply)
        if vfy.refused_patch(patch):  # 0.0 unread, as the verifier scores it, and never a body past the server's cap
            return 0.0
        return _reward(self.verdict(patch, task_id, platform)["verifier"], task_id, platform)


class LocalGrader:
    """Grades in this process, on this host's toolchain (a Mac for iOS), `slots` at once as the server's --slots."""

    def __init__(self, host: vfy.HostConfig, tasks_root: Path | str = TASKS_ROOT, slots: int = 1):
        self.tasks = {t.id: t for t in vfy.load_tasks(tasks_root)}
        self.local = vfy.HostGrader(host, slots)

    def reward(self, reply: str, task_id: str, platform: str) -> float:
        r = self.local.grade(self.tasks[task_id], platform, extract_patch(reply))
        return _reward(r.to_json(), task_id, platform)


try:  # verifiers is optional: only a trainer needs it, and its release wants Python 3.11 to 3.14
    import verifiers.v1 as v1
except ImportError:  # pragma: no cover - exercised where verifiers is installed
    v1 = None

if v1 is not None:  # pragma: no cover - exercised where verifiers is installed

    class MobileCodingData(v1.TaskData):
        task_id: str
        platform: str

    class MobileCodingTask(v1.Task[MobileCodingData]):
        # Known limit: one grader a process, a class attribute since verifiers deep-copies a task (defer_scoring) and a
        # LocalGrader's locks do not copy; a second load_taskset with another grader replaces the first's. Key it by
        # taskset when one process trains on two.
        grader: Grader | None = None

        @v1.reward
        async def build_and_test(self, trace: Any) -> float:
            g = type(self).grader or RemoteGrader()  # vf-run builds it from its config alone: DRAFTVM_RL_VERIFY_URL
            return await asyncio.to_thread(g.reward, trace.last_reply, self.data.task_id, self.data.platform)

    class MobileCodingTaskset(v1.Taskset[MobileCodingTask, v1.TasksetConfig]):
        """`vf-run` loads it by its package's id; DRAFTVM_RL_PLATFORMS (ios,android) narrows the platforms."""

        tasks_root: Path = TASKS_ROOT
        platforms: tuple[str, ...] | None = None  # load_taskset's; under vf-run, DRAFTVM_RL_PLATFORMS

        def load(self) -> list[MobileCodingTask]:
            want = self.platforms or [p for p in os.environ.get("DRAFTVM_RL_PLATFORMS", "").split(",") if p] or None
            return [MobileCodingTask(MobileCodingData(id=f"{r['task_id']}:{r['platform']}", name=r["task_id"],
                                                      system_prompt=r["system"], prompt=r["prompt"],
                                                      task_id=r["task_id"], platform=r["platform"]),
                                     self.config.task)
                    for r in rows(vfy.load_tasks(self.tasks_root), want)]


def load_taskset(grader: Grader | None = None, platforms: Iterable[str] | None = None) -> Any:
    """The Taskset built in code rather than by `vf-run`: an explicit grader (LocalGrader on a Mac), and platforms."""
    if v1 is None:
        raise ImportError("pip install verifiers (Python 3.11 to 3.14) to build the Taskset")
    MobileCodingTask.grader = grader
    ts = MobileCodingTaskset(v1.TasksetConfig())
    ts.platforms = tuple(platforms) if platforms else None
    return ts


__all__ = ["load_taskset", "extract_patch", "rows", "RemoteGrader", "LocalGrader", "SYSTEM_PROMPT"] + (
    ["MobileCodingTaskset", "MobileCodingTask", "MobileCodingData"] if v1 is not None else [])


def _dump(argv: list[str]) -> int:
    """`python3 verifiers_adapter.py [platform ...]`: the rows as JSON lines, for a look or a dataset file."""
    for r in rows(vfy.load_tasks(TASKS_ROOT), argv or None):
        print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(_dump(sys.argv[1:]))
