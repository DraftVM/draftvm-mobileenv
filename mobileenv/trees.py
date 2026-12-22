"""A slot's trees copied and removed: a copy-on-write clone of a prepared base, and a delete that renames now
and removes in the background what the candidate's code locked in the tree, as far as its known limits below, never
through a link.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import os
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

from commands import InfraError

# A plain copy where no clone exists: `cp -c -R` copied the 81,425-entry React Native base in 14 s.
COPY_TIMEOUT_S = 1800.0


def clone_tree(src: Path, dst: Path) -> None:
    """dst as a copy-on-write clone of src. On macOS one clonefile(2) call clones the whole tree in the kernel: on a
    React Native base of 81,425 entries it took 0.7 to 1.4 s where `cp -c -R`, a clone a file, took 13.5 to 14.0
    s. Elsewhere a reflink copy where the filesystem has
    one. An old dst is renamed aside at once and deleted out of the episode's way (`discard`)."""
    if os.path.lexists(dst):  # a dangling link too, where clonefile would follow it to make the copy
        discard(dst)
    if sys.platform == "darwin":
        try:
            _clonefile(src, dst)
        except OSError as e:
            if e.errno not in (errno.EXDEV, errno.ENOTSUP):  # EEXIST (a link put at dst) and the rest raise
                raise
            # another volume, or a filesystem with no clones, where `cp -c` fails too: a plain copy
            if os.path.exists(dst):
                shutil.rmtree(dst)
            _copy(["cp", "-R", str(src), str(dst)])
    else:
        _copy(["cp", "-a", "--reflink=auto", str(src), str(dst)])


def _copy(argv: list[str]) -> None:
    try:
        subprocess.run(argv, check=True, capture_output=True, timeout=COPY_TIMEOUT_S)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:  # the host's, as a failed clone is
        raise InfraError(f"{' '.join(argv[:2])} failed: {e}") from e


def _clonefile(src: Path, dst: Path) -> None:
    # clonefile(2) discourages it on a folder: the kernel locks the source tree for the whole clone (Apple DTS,
    # developer.apple.com/forums/thread/784446; sound "in controlled circumstances", thread 862522), and nothing but the
    # candidate's code writes a slot's prepared base after its prepare, so the lock, about a second on 81,425
    # entries, blocks no one. Known limit: flags 0 follow a dangling link put at dst after the discard; upgrade:
    # CLONE_NOFOLLOW, and cp -T.
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    if libc.clonefile(os.fsencode(src), os.fsencode(dst), 0) != 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e), str(dst))


TRASH = ".trash-"


def discard(path: Path) -> None:
    """path gone from its name now, its files deleted in the background: renamed to a sibling `.<name>.trash-<hex>`
    (one rename, 0 ms), then a detached, niced `rm -rf` that outlives this process. Deleting the old working copy
    file by file was 4.3 to 4.8 s of a React Native reset."""
    trash = path.with_name(f".{path.name}{TRASH}{secrets.token_hex(4)}")
    try:
        os.rename(path, trash)
    except PermissionError:
        if sys.platform != "darwin":
            raise
        # the candidate's `chflags uchg .` or deny ACL on the name itself; -h: a link's own, never its target's, but
        # under it chmod opens the folder, which an ACL that denies list, or mode 000, refuses
        acl = ["/bin/chmod", *(["-h"] if path.is_symlink() else []), "-N"]
        with contextlib.suppress(subprocess.TimeoutExpired):  # the rename says if one could not
            for clear in (["/usr/bin/chflags", "-h", "0"], acl):
                subprocess.run([*clear, str(path)], capture_output=True, timeout=10)
        os.rename(path, trash)
    _remove_in_background(trash)


def discard_leftovers(folder: Path) -> None:
    """Trash an earlier process left (it exited before its rm finished), deleted in the background."""
    for t in folder.glob(f".*{TRASH}*"):
        _remove_in_background(t)


def _remove_in_background(path: Path) -> None:
    if path.is_symlink():  # removed, never walked
        with contextlib.suppress(OSError):  # a link carrying its own flag or ACL stays as trash
            path.unlink()
        return
    # Passes in a shell that exits at once (waited on here; launchd adopts them), each clearing flags and modes and
    # deleting what it reached: no one order clears every mix of mode 000 and immutable or append-only (chmod fails on
    # an immutable folder, chflags cannot descend a mode-000 one). Inside, neither follows a link; chflags is macOS's.
    # Known limit: eight locked levels and no ACL (chmod -N follows a link even under -R); deeper nesting or a deny ACL
    # inside stays, a link put at the name after the check above is walked by GNU chmod, a hard-linked file's flags and
    # owner bits go.
    # Upgrade: one no-follow walk clearing each entry first.
    subprocess.run(["nice", "-n", "10", "sh", "-c", '{ for _ in 1 2 3 4 5 6 7 8; do chflags -R nouchg,nouappnd "$1"; '
                    'chmod -R u+rwx "$1"; rm -rf "$1"; [ -e "$1" ] || [ -L "$1" ] || break; done; } '
                    '< /dev/null > /dev/null 2>&1 &', "sh", str(path)], check=True, start_new_session=True)
