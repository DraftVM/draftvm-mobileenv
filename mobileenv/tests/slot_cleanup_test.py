"""What a slot cleans up and what it reads back from its prepared base: a discarded tree deleted whatever the
candidate's code locked in it, an earlier process's trash, and the lock files' digest the replay manifest carries.

    python3 -I mobileenv/tests/slot_cleanup_test.py
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rlfixtures
import verifier as vf
import trees
from trees import TRASH

# What a test's own cleanup runs, since a red run leaves what it planted, up to the eight-level chain and past it
WIPE = 'for _ in $(seq 12); do chflags -R nouchg,nouappnd "$1"; chmod -R u+rwx "$1"; rm -rf "$1"; done'


def acl_and_flags(path: Path) -> str:
    return subprocess.run(["ls", "-leO", str(path)], capture_output=True, text=True).stdout


class SlotCleanupTest(unittest.TestCase):
    def setUp(self) -> None:
        self.r = rlfixtures.TaskRepo()
        self.addCleanup(self.r.close)
        self.task = vf.load_task(self.r.write_task())

    def planted(self) -> tuple[Path, Path, Path]:
        """A tree to discard, and a file outside it that a link in it names."""
        d = Path(tempfile.mkdtemp(prefix="rl-discard-"))
        self.addCleanup(subprocess.run, ["sh", "-c", WIPE, "sh", str(d)], stderr=subprocess.DEVNULL)
        t, outside = d / "t", d / "outside"
        t.mkdir()
        outside.write_text("x")
        (t / "link").symlink_to(outside)
        return d, t, outside

    def assert_discarded(self, d: Path) -> None:
        def left() -> list[str]:
            return [p.name for p in d.iterdir() if not p.name.startswith("outside")]
        end = time.monotonic() + 30
        while left() and time.monotonic() < end:
            time.sleep(0.05)
        self.assertEqual(left(), [])

    def test_a_discarded_folder_goes_whatever_its_modes(self) -> None:
        # folders the candidate's code set to mode 000, nested, stop a bare rm -rf: each episode's trash would stay
        # and fill the disk; the file a link in it names stays
        d, t, outside = self.planted()
        (t / "held" / "held").mkdir(parents=True)
        (t / "held" / "held" / "f").write_text("x")
        (t / "held" / "held").chmod(0)
        (t / "held").chmod(0)
        trees.discard(t)
        self.assert_discarded(d)
        self.assertEqual(outside.read_text(), "x")

    @unittest.skipUnless(hasattr(os, "chflags"), "user flags and ACLs are macOS's, so CI's Linux job cannot plant them: "
                         "run it on a Mac")
    def test_a_discarded_folder_goes_whatever_its_flags_and_a_linked_files_acl_stays(self) -> None:
        # files and folders made immutable or append-only, nested each way with mode 000; chmod -N follows a link even
        # under -R, so the delete clears no ACL: a file outside that a link names keeps its ACL and mode, and another
        # its flag (apart: macOS refuses chmod -N and a mode change on an append-only file, which would hide them)
        d, t, outside = self.planted()
        for rel in ("fixed_dir/held", "held2/fixed_dir", "appended_dir"):
            (t / rel).mkdir(parents=True)
            (t / rel / "f").write_text("x")
        for f in ("fixed", "appended"):
            (t / f).write_text("x")
        for f in ("fixed", "held2/fixed_dir/f", "fixed_dir"):
            os.chflags(t / f, stat.UF_IMMUTABLE)
        for f in ("appended", "appended_dir/f", "appended_dir"):
            os.chflags(t / f, stat.UF_APPEND)
        subprocess.run(["chmod", "+a", "everyone deny write", str(outside)], check=True)
        flagged = d / "outside-flagged"
        flagged.write_text("x")
        os.chflags(flagged, stat.UF_APPEND)
        (t / "link2").symlink_to(flagged)
        for f in ("fixed_dir/held", "held2"):
            (t / f).chmod(0)
        chain = [t / "c" / "/".join(f"c{k}" for k in range(n)) for n in range(1, 9)]  # eight levels, each locked twice
        (chain[-1] / "f").parent.mkdir(parents=True)
        (chain[-1] / "f").write_text("x")
        for level in reversed(chain):
            level.chmod(0)
            os.chflags(level, stat.UF_IMMUTABLE)
        # and the folder itself, which no rename then moves, for two reasons; nor a link with both of its own
        link = d / "link3"
        link.symlink_to(outside)
        for at, deny in ((t, "everyone deny delete,list"), (link, "everyone deny delete")):
            subprocess.run(["chmod", "-h", "+a", deny, str(at)], check=True)
            os.lchflags(at, stat.UF_IMMUTABLE)
        before = acl_and_flags(outside), acl_and_flags(flagged)
        trees.discard(t)
        trees.discard(link)
        self.assert_discarded(d)
        self.assertEqual((acl_and_flags(outside), acl_and_flags(flagged)), before)

    def test_a_link_at_a_discarded_or_cloned_name_is_removed_and_what_it_names_stays(self) -> None:
        # GNU chmod -R follows a link given as its argument: `ln -s ~` at the working copy's name must not open every
        # file under ~ at the next reset; and clonefile follows a dangling link at its destination to make the copy
        d, _, _ = self.planted()
        target = d / "target"
        (target / "sub").mkdir(parents=True)
        (target / "sub" / "f").write_text("x")
        (target / "sub" / "f").chmod(0o400)
        (d / "repo").symlink_to(target)
        trees.discard(d / "repo")
        end = time.monotonic() + 30  # a delete in the background would walk the link after discard returns
        while any(p.name.startswith(".repo") for p in d.iterdir()) and time.monotonic() < end:
            time.sleep(0.05)
        self.assertEqual([p.name for p in d.iterdir() if p.name.startswith(".repo") or p.name == "repo"], [])
        self.assertEqual(stat.S_IMODE((target / "sub" / "f").stat().st_mode), 0o400)
        (d / "copy").symlink_to(d / "nowhere")
        trees.clone_tree(target, d / "copy")
        self.assertFalse(os.path.lexists(d / "nowhere"))
        self.assertTrue((d / "copy").is_dir() and not (d / "copy").is_symlink())
        (target / "sub" / "f").chmod(0o600)

    def test_a_dangling_link_at_the_working_copy_or_its_build_folder_goes_at_a_prepare_and_a_reset(self) -> None:
        # a prepare must not fail on it every time, and a reset must not leave the next build writing where it names
        ws = vf.Workspace(self.task, "ios", self.r.host())
        ws.dir.mkdir(parents=True)
        nowhere = self.r.tmp / "nowhere"
        ws.repo.symlink_to(nowhere)
        ws.prepare()
        self.assertTrue(ws.repo.is_dir() and not ws.repo.is_symlink())
        self.assertFalse(os.path.lexists(ws.dd) or ws.prepared_dd.exists())  # so the reset's own dd branch runs
        ws.dd.symlink_to(nowhere)
        ws.reset()
        self.assertFalse(ws.dd.is_symlink())
        self.assertFalse(os.path.lexists(nowhere))

    def test_a_slot_swapped_for_a_link_has_nothing_it_names_deleted(self) -> None:
        ws = vf.Workspace(self.task, "android", self.r.host())
        ws.prepare()
        theirs = self.r.tmp / "theirs"
        # the slot's folder, the platform's, the task's, the slots', the work root
        for at in (ws.dir, *list(ws.dir.parents)[:4]):
            at.rename(theirs)
            at.symlink_to(theirs)
            for kept in (True, False):
                if not kept:
                    ws.marker.unlink()  # so that the prepare would build again
                for act in (ws.prepare, ws.reset)[kept:]:
                    with self.assertRaisesRegex(vf.InfraError, "a link on the way to the slot"):
                        act()
            self.assertTrue(ws.repo.is_dir() and ws.prepared_base.is_dir(), at)
            at.unlink()
            theirs.rename(at)
            ws.prepare()

    def test_a_link_at_the_prepared_base_is_unprepared_and_the_next_prepare_builds_it_again(self) -> None:
        # the candidate's code can move the base aside and leave a link at its name: a copy that keeps a link as a link
        # (cp -a on Linux, cp -R on macOS without clones) would point the working copy at the base
        ws = vf.Workspace(self.task, "android", self.r.host())
        ws.prepare()
        aside = ws.dir / ".b"
        ws.prepared_base.rename(aside)
        ws.prepared_base.symlink_to(aside)
        self.assertFalse(ws.prepared())
        ws.prepare()
        ws.reset()
        self.assertFalse(ws.prepared_base.is_symlink() or ws.repo.is_symlink())
        self.assertTrue(ws.prepared())
        ws.prepared_dd.mkdir()  # a real build folder keeps the base prepared, as on every iOS slot
        self.assertTrue(ws.prepared())
        ws.prepared_dd.rmdir()
        ws.prepared_dd.symlink_to(aside)  # the build folder's copy too: a dd that is a link would carry builds over
        self.assertFalse(ws.prepared())

    def test_a_link_to_what_cannot_be_read_stops_no_reset_and_no_prepare(self) -> None:
        # CI's Python 3.13 raises PermissionError from Path.is_dir on one; 3.14 and later answer False
        ws = vf.Workspace(self.task, "android", self.r.host())
        ws.prepare()
        shut = self.r.tmp / "shut"
        shut.mkdir(mode=0)
        self.addCleanup(shut.chmod, 0o700)
        logs = [ws.dir / "test.log", ws.dir / "build.log"]
        for p in logs:
            p.symlink_to(shut / "x")
        ws.reset()
        self.assertEqual([p for p in logs if p.is_symlink()], [])
        ws.prepared_base.rename(ws.dir / ".b")
        ws.prepared_base.symlink_to(shut / "x")
        ws.prepare()
        self.assertTrue(ws.prepared())

    def test_a_mirror_whose_clone_was_killed_is_cloned_again(self) -> None:
        shutil.rmtree(self.r.work / "mirrors")
        here = self.r.tmp / "gitconfig"
        here.write_text(f'[url "{self.r.repo.as_uri()}"]\n\tinsteadOf = {self.r.URL}\n')
        killed = self.r.bin / "git"  # dies as a SIGKILL or a power cut leaves it: a part of a mirror, uncleaned
        killed.write_text('#!/bin/sh\nfor to; do :; done\nmkdir -p "$to/objects"\nkill -9 $$\n')
        killed.chmod(0o755)
        ws = vf.Workspace(self.task, "android", self.r.host(GIT_CONFIG_GLOBAL=str(here)))
        with self.assertRaisesRegex(vf.InfraError, "git clone"):
            ws.prepare()
        self.assertEqual(len(list(ws.mirror.parent.glob("*/objects"))), 1)
        killed.unlink()
        ws.prepare()
        self.assertEqual((ws.repo / "calc.py").read_text(), rlfixtures.CALC)

    def test_a_marker_that_is_not_the_prepares_own_is_unprepared(self) -> None:
        ws = vf.Workspace(self.task, "android", self.r.host())
        ws.prepare()
        own = ws.marker.read_text()
        for text in ("[" * 60_000, own[:-1], own.replace(self.task.commit, "0" * 40)):  # the first raised on Python 3.13
            ws.marker.write_text(text)
            self.assertFalse(ws.prepared(), text[:80])
        ws.marker.write_text(own)
        self.assertTrue(ws.prepared())

    def test_a_fifo_held_open_at_a_slot_file_reads_as_no_file(self) -> None:
        # a process the candidate's code left can hold a FIFO's write end at the slot's marker or a lock
        # file's name: a read that does not block then gets no bytes at all, which is no file, never a TypeError
        ws = vf.Workspace(self.task, "android", self.r.host())
        ws.prepared_base.mkdir(parents=True)
        for p in (ws.marker, ws.prepared_base / "yarn.lock"):
            os.mkfifo(p)
            self.addCleanup(os.close, os.open(p, os.O_RDWR | os.O_NONBLOCK))
        self.assertFalse(ws.prepared())
        self.assertIsNone(ws.deps_sha256())

    @unittest.skipIf(os.geteuid() == 0, "root unlinks in a read-only folder")
    def test_a_link_that_will_not_go_stays_as_trash_and_is_never_walked(self) -> None:
        # a link at a trash name in a folder the candidate's code made read-only: the unlink fails, nothing raises, and
        # no pass runs on the link, which GNU chmod -R would follow to what it names
        d, _, outside = self.planted()
        slot = d / "slot"
        slot.mkdir()
        stuck = slot / f".repo{TRASH}stuck"
        stuck.symlink_to(outside)
        slot.chmod(0o555)
        with mock.patch.object(trees.subprocess, "run", side_effect=AssertionError("a pass ran on a link")):
            trees.discard_leftovers(slot)
        self.assertTrue(stuck.is_symlink())

    def test_a_prepare_deletes_an_earlier_processs_trash(self) -> None:
        ws = vf.Workspace(self.task, "android", self.r.host())
        left = ws.dir / f".repo{TRASH}dead"
        left.mkdir(parents=True)
        (left / "f").write_text("x")
        ws.prepare()
        end = time.monotonic() + 30
        while left.exists() and time.monotonic() < end:
            time.sleep(0.05)
        self.assertFalse(left.exists())

    def test_the_lock_files_digest_names_each_change_and_follows_no_link(self) -> None:
        # the candidate's code can write the prepared base: a link at a lock file's name is read as
        # no lock file, never followed to what it names
        ws = vf.Workspace(self.task, "android", self.r.host())
        ws.prepared_base.mkdir(parents=True)
        lock = ws.prepared_base / "yarn.lock"
        self.assertIsNone(ws.deps_sha256())
        lock.write_text("a@1\n")
        first = ws.deps_sha256()
        lock.write_text("a@2\n")
        self.assertNotIn(ws.deps_sha256(), (None, first))
        (self.r.tmp / "elsewhere.lock").write_text("a@1\n")
        lock.unlink()
        lock.symlink_to(self.r.tmp / "elsewhere.lock")
        self.assertIsNone(ws.deps_sha256())


if __name__ == "__main__":
    unittest.main()
