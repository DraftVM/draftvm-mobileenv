"""Harbor 0.30.0's side of harbor_draftvm for tests: its environment contract as harbor_contract.json records it, a
stand-in with that contract where Harbor is not installed (CI does not install its 115 packages, 495 MB), and an
exported task's environment on rlfixtures' local repository.

CI has no Harbor. After a change to the plugin, the exporter or Harbor's version, run them by hand against the real one
in a venv holding harbor_draftvm (its README); a contract that moved fails as a diff against
harbor_contract.json:

    for t in harbor_paths harbor_draftvm export_harbor_tasks; do venv/bin/python -I tests/${t}_test.py; done
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import importlib.util
import inspect
import json
import logging
import os
import sys
import time
import types
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rlfixtures

CONTRACT = Path(__file__).resolve().parent / "harbor_contract.json"
LIVE = importlib.util.find_spec("harbor") is not None
METHODS = ("__init__", "type", "capabilities", "preflight", "_validate_definition", "start", "stop", "exec",
           "upload_file", "upload_dir", "download_file", "download_dir", "_merge_env", "_resolve_user")


def describe() -> dict[str, Any]:
    from harbor.environments.base import BaseEnvironment, ExecResult
    from harbor.environments.capabilities import EnvironmentCapabilities
    from harbor.models.trial.paths import EnvironmentPaths

    def parameters(name: str) -> list[list[str]]:
        f = inspect.getattr_static(BaseEnvironment, name)
        f = f.fget if isinstance(f, property) else getattr(f, "__func__", f)
        return [[p.name, p.kind.name, "" if p.default is p.empty else repr(getattr(p.default, "value", p.default))]
                for p in inspect.signature(f).parameters.values()]

    return {"methods": {m: parameters(m) for m in METHODS}, "abstract": sorted(BaseEnvironment.__abstractmethods__),
            "ExecResult": sorted(ExecResult.__annotations__),
            "EnvironmentCapabilities": sorted(EnvironmentCapabilities.__annotations__),
            "logs": sorted(str(p) for p in vars(EnvironmentPaths()).values() if str(p.parent) == "/logs")}


def stand_in() -> None:
    contract = json.loads(CONTRACT.read_text())

    class EnvironmentOptions:
        def __init__(self, **kw: Any):
            unknown = [k for k in kw if not hasattr(type(self), k)]
            if unknown:
                raise ValueError(f"Unknown option {unknown}")
            self.__dict__.update(kw)

    class BaseEnvironment(ABC):
        locals().update({m: abstractmethod(lambda self: None) for m in contract["abstract"]})
        options_model: Any = None

        def __init__(self, environment_dir, environment_name, session_id, trial_paths, task_env_config,
                     persistent_env=None, **kwargs):
            self.options = type(self).options_model(**kwargs)
            self.environment_dir, self.default_user = environment_dir, None
            self.logger = logging.getLogger("harbor")
            self._persistent_env = persistent_env or {}
            self._validate_definition()

        @classmethod
        def preflight(cls, kwargs=None):
            cls.options_model(**(kwargs or {}))

        def _merge_env(self, env):
            return {**self._persistent_env, **(env or {})} or None

        def _resolve_user(self, user):
            return user if user is not None else self.default_user

    ExecResult, EnvironmentCapabilities = (
        dataclasses.make_dataclass(n, [(f, Any, None) for f in contract[n]]) for n in ("ExecResult", "EnvironmentCapabilities"))

    for name, found in {"harbor": {}, "harbor.environments": {}, "harbor.environments.base": {
            "BaseEnvironment": BaseEnvironment, "ExecResult": ExecResult}, "harbor.environments.capabilities": {
            "EnvironmentCapabilities": EnvironmentCapabilities}, "harbor.environments.options": {
            "EnvironmentOptions": EnvironmentOptions}}.items():
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__dict__.update(found)


if not LIVE:
    stand_in()
logging.getLogger("asyncio").setLevel(logging.ERROR)  # unittest's debug loop names each callback past 0.1 s


class HarborRepo(rlfixtures.TaskRepo):
    def __init__(self) -> None:
        super().__init__()
        self.work_root = self.tmp.resolve() / "hw"
        self.work_root.mkdir()
        self.work.rename(self.work_root / "harbor")
        self.exported = self.tmp / "exported"
        self.trials = 0

    def export(self) -> None:
        import export_harbor_tasks
        from task_spec import load_tasks

        export_harbor_tasks.export(load_tasks(self.tasks), self.exported)

    def environment(self, name: str, env: dict[str, str] | None = None, **options: Any) -> Any:
        from harbor_draftvm import DraftVMEnvironment

        options = {"work_root": str(self.work_root), "ios_destination": "platform=iOS Simulator,id=TEST", **options}
        host = {"PATH": f"{self.bin}{os.pathsep}{os.environ.get('PATH', '')}", **(env or {})}
        self.trials += 1
        if not LIVE:
            return DraftVMEnvironment(self.exported / name / "environment", name, f"trial-{self.trials}", None, None,
                                      persistent_env=host, **options)
        from harbor.models.task.config import EnvironmentConfig
        from harbor.models.trial.paths import TrialPaths

        paths = TrialPaths(self.tmp / f"trial-{self.trials}")
        paths.mkdir()
        return DraftVMEnvironment(self.exported / name / "environment", name, f"trial-{self.trials}", paths,
                                  EnvironmentConfig(), persistent_env=host, **options)


@contextlib.asynccontextmanager
async def started(environment: Any, **start: Any):
    """The environment started, and stopped as Harbor stops it whatever happened, a failed start included."""
    try:
        await environment.start(**{"force_build": False, **start})
        yield environment
    finally:
        await environment.stop(delete=True)


async def until(ready: Callable[[], bool]) -> None:
    end = time.monotonic() + 120  # far past any step waited for here, on a starved host too: only a broken one ends so
    while not ready():
        if time.monotonic() > end:
            raise AssertionError("still not so after 120 s")
        await asyncio.sleep(0.02)


async def cancelled(task: asyncio.Task) -> None:
    """A trial cancelled as Harbor's own exit does it: again and again, until it is over."""
    while not task.done():
        task.cancel()
        await asyncio.sleep(0.02)
    assert task.cancelled()


async def solve(environment: Any, task: Path) -> None:
    """What Harbor's oracle agent does."""
    await environment.upload_dir(task / "solution", "/solution")
    await environment.exec("chmod +x /solution/solve.sh", user="root")
    r = await environment.exec("(/solution/solve.sh) > /logs/agent/oracle.txt 2>&1")
    if r.return_code != 0:
        raise AssertionError((await environment.exec("cat /logs/agent/oracle.txt")).stdout)


async def verify(environment: Any, task: Path, out: Path) -> dict[str, str]:
    """What Harbor's verifier does; the files it downloads."""
    r = await environment.exec("rm -f -- /logs/verifier/reward.txt /logs/verifier/reward.json", user="root")
    if r.return_code != 0:
        raise RuntimeError(f"Failed to remove verifier reward files: {r.stderr}")
    await environment.upload_dir(task / "tests", "/tests")
    await environment.exec("chmod +x /tests/test.sh", user="root")
    await environment.exec("(/tests/test.sh) > /logs/verifier/test-stdout.txt 2>&1")
    await environment.download_dir("/logs/verifier", out)
    return {p.name: p.read_text() for p in out.iterdir() if p.is_file()}
