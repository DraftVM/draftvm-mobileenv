"""Where a trial's files live on the host, and every copy and delete of them confined there.

Harbor names files as in a container (/tests, /logs/verifier); a host has no such folders, so each trial gets one folder
that stands for `/`. The agent's code can put a link at any name in it, so a transfer looks each name up in the folder
it has already opened and never goes through a link.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import os
import re
import secrets
import stat
from pathlib import Path, PurePosixPath
from typing import Iterable, Iterator

from trees import discard
from workspace import REPO

# The names under / that Harbor and its agents use (0.30.0: models/trial/paths.py, agents/installed/, and the transfer
# archives environments/base.py packs in /tmp).
VIRTUAL = ("logs", "tests", "solution", "runtime", "installed-agent", "tmp")
LOGS = ("logs/agent", "logs/user-agent", "logs/verifier", "logs/artifacts")
# One transfer's bounds, since the agent's code writes what is downloaded (a sparse file is free to it): far past a
# trial's logs and a task's tests, short of filling a Mac's disk.
MAX_BYTES = 2 << 30
MAX_ENTRIES = 100_000
MAX_DEPTH = 64  # each folder is opened again from the top, so a deep tree's cost grows with its square
# What opening a name says of a link, a socket, and a file the agent locked or deleted since it was listed.
_NOT_READ = (errno.ELOOP, errno.ENXIO, errno.EOPNOTSUPP, errno.EACCES, errno.EPERM, errno.ENOENT)

Parts = tuple[str, ...]


class TransferRefused(ValueError):
    """A path outside the trial's own folders, a link on the way to one, or a transfer past its bounds."""


@dataclasses.dataclass(frozen=True)
class TrialFolders:
    base: Path
    slot: Parts

    @property
    def root(self) -> Parts:
        return (*self.slot, "trial")

    @property
    def workdir(self) -> Parts:
        return (*self.slot, REPO)

    def parts(self, path: str) -> Parts:
        p = PurePosixPath(path)
        if ".." in p.parts:
            raise TransferRefused(f"{path}: a path may not go up")
        p = self.base.joinpath(*self.workdir) / p  # an absolute path stays itself
        for own in (self.root, self.workdir):
            if p.is_relative_to(self.base.joinpath(*own)):
                return p.relative_to(self.base).parts
        if not p.is_relative_to(self.base) and p.parts[1:2] and p.parts[1] in VIRTUAL:
            return (*self.root, *p.parts[1:])
        raise TransferRefused(f"{path}: outside the trial's folders (the working copy and /{', /'.join(VIRTUAL)})")

    def host(self, path: str) -> Path:
        return self.base.joinpath(*self.parts(path))

    def put_back(self) -> None:
        """Every folder that stands for one of the container's, there and writable, whatever the agent did to it: in a
        container they are mounts, which its commands cannot take away."""
        own_folder(self.base, self.root)
        for name in (*VIRTUAL, *LOGS):
            own_folder(self.base, self.parts(f"/{name}"))

    def renew(self, name: str) -> None:
        """A new folder at name: the old one goes, with whatever was left in it."""
        remove(self.base, self.parts(name))
        own_folder(self.base, self.parts(name))

    def command(self, text: str) -> str:
        """Known limit: a quoted variable beside a virtual name ("$PWD"/tests) reads as the virtual path, which no command
        Harbor 0.30.0 sends has; upgrade: split the command as a shell would, once one does."""
        here = str(self.base.joinpath(*self.root))
        return re.sub(rf"(?<![\w./\\~*?\-}})\]])(?:({re.escape(str(self.base))})|(/(?:{'|'.join(VIRTUAL)})))(?![\w.-])",
                      lambda m: m[1] or here + m[2], text)


@contextlib.contextmanager
def _folder(base: Path, parts: Parts, create: bool = False) -> Iterator[int]:
    """base is a resolved path, so a link on it was put there since."""
    if os.path.realpath(base) != str(base):
        raise TransferRefused(f"{base}: a link on the way")
    fd = os.open(base, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for name in parts:
            if create:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(name, 0o755, dir_fd=fd)
            try:
                below = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except OSError as e:
                if e.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise TransferRefused(f"{name}: a link or a file where a folder belongs") from e
                raise
            os.close(fd)
            fd = below
        yield fd
    finally:
        os.close(fd)


def _put(folder: int, name: str, chunks: Iterable[bytes], mode: int) -> int:
    with contextlib.suppress(FileNotFoundError):
        if not stat.S_ISREG(os.stat(name, dir_fd=folder, follow_symlinks=False).st_mode):
            raise TransferRefused(f"{name}: a link or a folder where a file belongs")
    part = f".{secrets.token_hex(8)}.part"
    fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=folder)
    try:
        with os.fdopen(fd, "wb") as f:
            f.writelines(chunks)
            os.fchmod(fd, mode)
            size = f.tell()
        os.rename(part, name, src_dir_fd=folder, dst_dir_fd=folder)
        return size
    except BaseException:
        os.unlink(part, dir_fd=folder)
        raise


def _chunks(fd: int, room: int) -> Iterator[bytes]:
    while data := os.read(fd, 1 << 20):
        room -= len(data)
        if room < 0:
            raise TransferRefused(f"more than {MAX_BYTES >> 30} GiB in one transfer")
        yield data


def _copy(src: int, name: str, dst: int, to: str, room: int) -> int | None:
    """The file's size, or None for what is none to read: a link, a socket, one locked or deleted meanwhile."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=src)
    except OSError as e:
        if e.errno not in _NOT_READ:
            raise
        return None
    try:
        mode = os.fstat(fd).st_mode
        return _put(dst, to, _chunks(fd, room), mode & 0o777) if stat.S_ISREG(mode) else None
    finally:
        os.close(fd)


def copy_file(src_base: Path, src: Parts, dst_base: Path, dst: Parts) -> None:
    with _folder(src_base, src[:-1]) as a, _folder(dst_base, dst[:-1], create=True) as b:
        if _copy(a, src[-1], b, dst[-1], MAX_BYTES) is None:
            raise TransferRefused(f"{src[-1]}: a link, or no file to read")


def copy_tree(src_base: Path, src: Parts, dst_base: Path, dst: Parts) -> list[str]:
    """src's files into dst, over what is there; what in src is no file or folder to read, named and not copied.
    Designed out: running out of macOS's 256 descriptors: each folder is opened from its base, a few at any depth."""
    left_out: list[str] = []
    todo, entries, room = [()], 0, MAX_BYTES
    while todo:
        at = todo.pop()
        if len(at) > MAX_DEPTH:
            raise TransferRefused(f"{'/'.join(at)}: more than {MAX_DEPTH} folders deep")
        with _folder(src_base, (*src, *at)) as a, _folder(dst_base, (*dst, *at), create=True) as b, os.scandir(a) as found:
            for e in found:
                entries += 1
                if entries > MAX_ENTRIES:
                    raise TransferRefused(f"more than {MAX_ENTRIES} files in one transfer")
                if e.is_dir(follow_symlinks=False) and os.access(e.name, os.R_OK | os.X_OK, dir_fd=a):
                    todo.append((*at, e.name))
                elif (size := _copy(a, e.name, b, e.name, room)) is None:
                    left_out.append("/".join((*at, e.name)))
                else:
                    room -= size
    return left_out


def make_folder(base: Path, parts: Parts) -> None:
    with _folder(base, parts, create=True):
        pass


def own_folder(base: Path, parts: Parts) -> None:
    """base/parts as a folder to use: a link, a file or a locked folder the agent left at its name goes."""
    try:
        with _folder(base, parts, create=True) as fd:
            os.fchmod(fd, 0o755)
    except (TransferRefused, PermissionError):
        remove(base, parts)
        make_folder(base, parts)


def write_file(base: Path, parts: Parts, data: bytes) -> None:
    with _folder(base, parts[:-1]) as folder:
        _put(folder, parts[-1], [data], 0o644)


def remove(base: Path, parts: Parts) -> None:
    """Known limit: discard() renames by path, so a link put on the way after the check is followed, as one put above base
    after its own is by every transfer; nothing but the agent's own code, which can delete as much itself, could put
    one, until it runs as a user of its own."""
    if not parts or not set(parts).isdisjoint(("", ".", "..")):
        raise TransferRefused(f"{base}/{'/'.join(parts)}: only a name under the work root is deleted")
    with contextlib.suppress(FileNotFoundError), _folder(base, parts[:-1]):
        discard(base.joinpath(*parts))
