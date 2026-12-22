"""DraftVMEnvironment: a Harbor environment (harbor 0.30.0) whose trial runs in a copy-on-write slot of this host, a Mac
for iOS tasks, instead of a container. README.md says what that gives up.
"""

from __future__ import annotations

import asyncio
import dataclasses
import fcntl
import getpass
import itertools
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import IO, Any, Callable, Mapping, Sequence

from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.environments.options import EnvironmentOptions

from commands import KILL_GRACE_S, end_group
from task_spec import load_task
from trees import discard_leftovers
from workspace import DD, HostConfig

from . import slot as slots
from .paths import TransferRefused, TrialFolders, copy_file, copy_tree, make_folder, own_folder, remove

DEFINITION = "draftvm.json"
STOP_GRACE_S = KILL_GRACE_S + 20  # a grade stopped by its timeout gives the command under it the first, then exits itself
OUTPUT_KEEP_BYTES = 16 << 20  # of each stream, its tail: a command's output is the agent's to fill


class DraftVMOptions(EnvironmentOptions):
    """What `--ek NAME=VALUE` sets (README.md)."""

    work_root: str = "~/.cache/draftvm-harbor.noindex"
    ios_destination: str = ""
    ios_runtime: str = ""


def _work_root(options: DraftVMOptions) -> Path:
    # Designed out: a sweep or a reward server on this work root resetting a trial's slot between its commands (they
    # know the verifier's lock alone, not the trial's): the trials' slots are in a folder of their own.
    root = Path(options.work_root).expanduser().resolve() / "harbor"
    if not re.fullmatch(r"[\w./@+-]+", str(root), re.ASCII):
        raise ValueError(f"work_root {root}: letters, digits and ./@+_- only, as a trial's commands name it unquoted")
    return root


@dataclasses.dataclass(frozen=True)
class _Held:
    """A trial's hold on its slot, from start to stop."""

    own: int  # a lock of this process's alone
    lent: int  # one its commands hold too, so that a killed Harbor's slot is its orphans' until they end
    slot: slots.Slot
    folders: TrialFolders


class DraftVMEnvironment(BaseEnvironment):
    options_model = DraftVMOptions
    options: DraftVMOptions

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._held: _Held | None = None

    @staticmethod
    def type() -> str:
        return "draftvm"

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        return EnvironmentCapabilities()  # none: a task that asks for no network, a GPU or compose is refused by Harbor

    @classmethod
    def preflight(cls, kwargs: dict[str, Any] | None = None) -> None:
        super().preflight(kwargs)
        _work_root(cls.options_model(**(kwargs or {})))
        missing = [tool for tool in ("bash", "git") if shutil.which(tool) is None]
        if sys.platform not in ("darwin", "linux") or missing:
            raise SystemExit(f"draftvm runs on macOS or Linux with bash and git (missing here: {missing or sys.platform})")

    def _validate_definition(self) -> None:
        path = self.environment_dir / DEFINITION
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.task = load_task(self.environment_dir.parent / "tests" / str(raw["task"]))
            self.platform = str(raw["platform"])
            if self.platform not in self.task.platforms or not re.fullmatch(r"[\w-]+", self.task.id, re.ASCII):
                raise ValueError(f"no platform {self.platform} of a task {self.task.id}")
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise ValueError(f"{path}: no task export_harbor_tasks.py wrote: {e}") from e

    async def start(self, force_build: bool) -> None:
        base = _work_root(self.options)
        slot = slots.Slot(str(base), self.platform, 0, self.options.ios_destination, self.options.ios_runtime,
                          sorted(self._persistent_env))
        at = slot.folders(self.task).slot[:-1]
        base.mkdir(parents=True, exist_ok=True)
        make_folder(base, at)
        own, lent, number = _free_slot(base.joinpath(*at))
        slot = dataclasses.replace(slot, number=number)
        folders = slot.folders(self.task)
        self._held = _Held(own, lent, slot, folders)
        own_folder(base, folders.slot)
        discard_leftovers(base.joinpath(*folders.slot))
        remove(base, folders.root)
        if force_build:
            slot.workspace(self.task, {}).marker.unlink(missing_ok=True)
        r = await self._run([sys.executable, "-I", slots.__file__, "prepare", str(self.task.root.resolve())], Path("/"),
                            self._persistent_env, None)
        self.logger.debug("prepare: %s", r.stdout)
        if r.return_code != 0:
            raise RuntimeError(f"the slot's prepare failed: {(r.stderr or '')[-2000:]}")

    async def stop(self, delete: bool) -> None:
        """The slot given back: with delete, the trial's folders and its working copy go, and the prepared base stays,
        as an image does, for the next trial."""
        if self._held is None:
            return
        held, self._held = self._held, None
        try:
            if delete:
                for at in (held.folders.root, held.folders.workdir, (*held.folders.slot, DD)):
                    remove(held.folders.base, at)
        finally:
            os.close(held.own)
            os.close(held.lent)

    async def exec(self, command: str, cwd: str | None = None, env: dict[str, str] | None = None,
                   timeout_sec: int | None = None, user: str | int | None = None) -> ExecResult:
        user = self._resolve_user(user)
        if user not in (None, "root", 0, getpass.getuser(), os.getuid()):  # root owns a container; here, nobody new
            raise ValueError(f"user {user}: a slot's commands run as this process's user")
        folders = self._trial()
        merged = self._merge_env({k: folders.command(v) for k, v in (env or {}).items()}) or {}
        at = folders.host(cwd or ".")
        if cwd is None and not (os.path.isdir(at) and os.access(at, os.X_OK)):  # the agent's doing, still to be graded
            at = folders.host("/tmp")
        return await self._run(["bash", "-c", folders.command(command)], at, merged, timeout_sec)

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        source, folders = Path(source_path), self._trial()
        await _to_its_end(copy_file, source.parent.resolve(), (source.name,), folders.base, folders.parts(target_path))

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        folders = self._trial()
        if folders.parts(target_dir) == folders.parts("/tests"):
            # Harbor's verifier begins, with the one tests folder an exported task has. Designed out: a grade stopped by
            # what the agent left in the folders it uses, a trial error in place of a 0.0: they are new ones.
            for name in ("/tests", "/logs/verifier"):
                folders.renew(name)
        left_out = await _to_its_end(copy_tree, Path(source_dir).resolve(), (), folders.base, folders.parts(target_dir))
        if left_out:
            raise TransferRefused(f"{source_dir}: no file or folder to read: {left_out[:20]}")

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        target, folders = Path(target_path), self._trial()
        target.parent.mkdir(parents=True, exist_ok=True)
        await _to_its_end(copy_file, folders.base, folders.parts(source_path), target.parent.resolve(), (target.name,))

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        target, folders = Path(target_dir), self._trial()
        target.mkdir(parents=True, exist_ok=True)
        left_out = await _to_its_end(copy_tree, folders.base, folders.parts(source_dir), target.resolve(), ())
        if left_out:
            self.logger.warning("%s: left out, as no file or folder to read: %s", source_dir, left_out[:20])

    def _trial(self) -> TrialFolders:
        if self._held is None:
            raise RuntimeError("the environment is not started")
        self._held.folders.put_back()
        return self._held.folders

    async def _run(self, argv: Sequence[str], cwd: Path, env: Mapping[str, str], timeout_sec: float | None) -> ExecResult:
        own = {slots.SLOT: json.dumps(dataclasses.asdict(self._held.slot)),
               "DRAFTVM_HARBOR_PYTHON": sys.executable, "DRAFTVM_HARBOR_GRADER": slots.__file__}
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            # Known limit: until this returns, a cancel ends the command alone; a child it started by then keeps the lock, so
            # the next trial takes another slot. Upgrade: subprocess.Popen, waited for in a thread.
            p = await asyncio.create_subprocess_exec(
                *argv, cwd=cwd, env=HostConfig(Path("/"), "", env=env).command_env(own), stdin=asyncio.subprocess.DEVNULL,
                stdout=out, stderr=err, start_new_session=True,
                pass_fds=(self._held.lent,))
            try:
                code = await asyncio.wait_for(p.wait(), timeout_sec)
            except asyncio.TimeoutError as e:
                raise RuntimeError(f"Command timed out after {timeout_sec} seconds") from e
            finally:
                await _to_its_end(end_group, p.pid, STOP_GRACE_S)
                await p.wait()
            return ExecResult(stdout=_tail(out), stderr=_tail(err), return_code=code)


def _free_slot(folder: Path) -> tuple[int, int, int]:
    """Both locks of the lowest slot no one holds, and its number. Two, since any process a lock was passed to can
    unlock it for all that hold it. Known limit: a command can delete the files, and the next trial then shares its slot;
    until it runs as a user who cannot."""
    for number in itertools.count():
        held: list[int] = []
        try:
            for name in ("trial-lock", "commands-lock"):
                at = folder / f"slot{number}.{name}"
                held.append(os.open(at, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600))
                fcntl.flock(held[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
            return held[0], held[1], number
        except OSError as e:
            for fd in held:
                os.close(fd)
            # a command can take the mode of the lock it holds away too: that slot is taken, not the host broken
            if not isinstance(e, BlockingIOError) and not (held and isinstance(e, PermissionError)):
                raise


async def _to_its_end(work: Callable[..., Any], *args: Any) -> Any:
    """work(*args) in a thread, waited for however often this is cancelled: Harbor cancels a trial at its timeout, at
    Ctrl-C and, as asyncio.run ends at a SIGTERM, more than once. Designed out: a slot given back while a copy or a
    command of its trial still runs in it: a cancel reaches the caller only once the work is over."""
    done, cancelled = asyncio.get_running_loop().run_in_executor(None, work, *args), None
    while not done.done():
        try:
            await asyncio.wait([done])
        except asyncio.CancelledError as e:
            cancelled = e
    try:
        return done.result()
    finally:
        if cancelled:
            raise cancelled


def _tail(f: IO[bytes]) -> str:
    size = os.fstat(f.fileno()).st_size  # never a seek: what the command left running writes at the same offset
    tail = os.pread(f.fileno(), OUTPUT_KEEP_BYTES, max(0, size - OUTPUT_KEEP_BYTES))
    return ("[... cut ...]\n" if size > OUTPUT_KEEP_BYTES else "") + tail.decode("utf-8", "replace")
