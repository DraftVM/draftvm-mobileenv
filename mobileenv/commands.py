"""A task's commands: each in its own process group with its output in a file, bounded, and killed with its
group at its timeout, on any exception that stops the wait, or by kill_running() at a server's shutdown; git and xcrun
bounded the same way, a missing or hung tool the host's failure; and the files the candidate's code can replace (a
report, a log, a lock) read and locked without following or waiting on what it put there.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import os
import signal
import stat
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Iterable, Iterator, Mapping, Sequence

LOG_KEEP_BYTES = 2 << 20  # a log's tail kept: the largest seen was 0.9 MiB, and the candidate's code writes this one
# A git or xcrun call bounded so a hung tool is an infrastructure failure, never a hang: a
# local call well past its seconds, and a mirror's clone or fetch past a large repository's on a slow link.
TOOL_TIMEOUT_S = 300.0
MIRROR_TIMEOUT_S = 3600.0
KILL_GRACE_S = 10.0  # a test runner's time to exit on SIGTERM (Gradle writes its reports) before SIGKILL
NOT_STARTED = "draftvm: cannot start"  # the runner's own line when the host cannot start a task's command


class InfraError(RuntimeError):
    """The host failed (a mirror, a checkout, a base build): no candidate was judged."""


class HostStopped(InfraError):
    """kill_running() stopped the host: whatever ran was cut, and no guard reads that as anything but infrastructure."""


@dataclasses.dataclass
class RunResult:
    argv: tuple[str, ...]
    exit_code: int
    duration_ms: float
    timed_out: bool
    output: str


_LIVE: set[subprocess.Popen] = set()  # each command running now, for kill_running(); its writers hold _LIVE_LOCK
_LIVE_LOCK = threading.Lock()
_STOPPED = threading.Event()  # set by kill_running(): no command starts after it


def kill_running() -> None:
    """Every command still running killed with its group, and none started after: a server's handler threads die with
    the process without their own cleanup, and a test runner they started would run on under launchd; a handler that
    goes on to its next command meets an InfraError instead."""
    with _LIVE_LOCK:
        _STOPPED.set()
        live = list(_LIVE)
    for p in live:
        stop_group(p)


class SubprocessRunner:
    """Runs one argv in its own process group, output to a file, the whole group killed at the timeout and on any
    exception that stops the wait (a SIGTERM turned KeyboardInterrupt, stop_on_sigterm)."""

    def run(self, argv: Sequence[str], cwd: Path, env: Mapping[str, str], timeout_s: float, log: Path) -> RunResult:
        t0 = time.monotonic()
        timed_out = False
        with contextlib.suppress(FileNotFoundError):
            log.unlink()  # a FIFO a stray process left at its name would block the open below
        with open(log, "wb") as out:
            with _LIVE_LOCK:  # started and listed under kill_running()'s lock: it sees the command or refuses it
                if _STOPPED.is_set():
                    raise HostStopped("the host is stopping: no command starts")
                try:
                    p = subprocess.Popen(list(argv), cwd=cwd, env=dict(env), stdin=subprocess.DEVNULL, stdout=out,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                except OSError as e:
                    out.write(f"{NOT_STARTED} {argv[0]}: {e}\n".encode())
                    out.flush()
                    return RunResult(tuple(argv), 127, 0.0, False, log.read_text(errors="replace"))
                _LIVE.add(p)
            try:
                code = p.wait(timeout=max(1.0, timeout_s))
            except subprocess.TimeoutExpired:
                timed_out = True
                stop_group(p)
                code = p.wait()
            except BaseException:
                stop_group(p)
                raise
            finally:
                with _LIVE_LOCK:
                    _LIVE.discard(p)
        if _STOPPED.is_set():  # killed by kill_running() mid-run: its exit reads as a failing test, never trust it
            raise HostStopped(f"the host stopped while {Path(argv[0]).name} ran")
        # the tail: the candidate's code writes this log, a sparse 64 GiB free to it, and can swap it for a FIFO
        data, size = read_regular(log, LOG_KEEP_BYTES, tail=True) or (b"[the log is no regular file]\n", 0)
        if size > LOG_KEEP_BYTES:
            data = b"[... cut ...]\n" + data
        return RunResult(tuple(argv), code, (time.monotonic() - t0) * 1000.0, timed_out,
                         data.decode("utf-8", "replace"))


def read_regular(path: Path, limit: int, *, tail: bool = False) -> tuple[bytes, int] | None:
    """A file the candidate's code can replace (a report, a log), read without going where it points: never through a
    link, never blocking on a FIFO, at most limit + 1 bytes, or the last limit with tail. Its bytes and its size, or
    None when it is missing, no regular file or cannot be read so (a folder, a FIFO or a link to /dev/zero at a report's
    name raised, hung or read without end; a FIFO with a writer held open read as None, no bytes at all)."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        if tail:
            os.lseek(fd, max(0, st.st_size - limit), os.SEEK_SET)
        with os.fdopen(fd, "rb", closefd=False) as f:
            return f.read(limit if tail else limit + 1), st.st_size
    except OSError:
        return None
    finally:
        os.close(fd)


def stop_group(p: subprocess.Popen) -> None:
    end_group(p.pid, KILL_GRACE_S, p.poll)  # the leader reaped, or its zombie keeps the group alive to the probe
    p.wait()


def end_group(pid: int, grace_s: float, reap: Callable[[], object] = lambda: None) -> None:
    """SIGTERM to the group, then SIGKILL to what is left of it after the grace: its leader's exit ends nothing, since
    a member that ignores SIGTERM (a test worker, the candidate's own child) outlives it."""
    # Nothing left this user can signal: ESRCH for an empty group, EPERM on macOS when it holds only zombies (XNU's
    # killpg1 finds them and signals none). One live member this user owns makes the call succeed.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGTERM)
        end = time.monotonic() + grace_s
        while time.monotonic() < end:
            reap()
            os.killpg(pid, 0)
            time.sleep(0.05)
        os.killpg(pid, signal.SIGKILL)


@contextlib.contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """path's lock held across processes and threads alike: flock(2) is per open file, and each holder opens its own.
    A FIFO, a folder or a link the candidate's code put at its name is refused as the host's failure, never waited on;
    a lock file it renamed or linked there is a lock like any other, and one this host already holds waits for ever
    (open until the candidate runs as a user of its own)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o644)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise InfraError(f"{path} is no lock file: something else is at its name; delete it")
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def run_tool(argv: Sequence[str], cwd: Path, env: Mapping[str, str], timeout_s: float = TOOL_TIMEOUT_S,
          data: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    """git or xcrun, bounded: a tool missing or hung is the host's failure (InfraError), never an escape or a hang."""
    try:
        return subprocess.run(list(argv), cwd=cwd, env=dict(env), input=data, capture_output=True, timeout=timeout_s)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise InfraError(f"{argv[0]} {argv[1] if len(argv) > 1 else ''}: {e}") from e


def expand(argv: Iterable[str], values: Mapping[str, str]) -> list[str]:
    out = []
    for a in argv:
        for k, v in values.items():
            a = a.replace("{" + k + "}", v)
        out.append(a)
    return out
