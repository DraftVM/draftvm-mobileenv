"""harbor_draftvm's paths: every copy and delete confined to the trial's own folders, whatever the agent left in them.

    python3 -I mobileenv/tests/harbor_paths_test.py
"""

from __future__ import annotations

import contextlib
import errno
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harbor_draftvm import paths
from harbor_draftvm.paths import TransferRefused, TrialFolders, copy_file, copy_tree, remove, write_file


class PathsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="harbor-paths-")).resolve()
        self.addCleanup(subprocess.run, ["rm", "-rf", str(self.tmp)])
        self.base = self.tmp / "work"
        self.f = TrialFolders(self.base, ("slots", "t", "ios", "slot0"))
        self.root, self.repo = self.base.joinpath(*self.f.root), self.base.joinpath(*self.f.workdir)
        for d in (self.root / "logs" / "verifier", self.repo):
            d.mkdir(parents=True)
        self.outside = self.tmp / "outside"
        self.outside.mkdir()
        (self.outside / "kept").write_text("kept")

    def assert_outside_untouched(self) -> None:
        self.assertEqual({p.name: p.read_text() for p in self.outside.iterdir()}, {"kept": "kept"})

    def test_an_environment_path_is_one_of_the_trials_own(self) -> None:
        for path, host in {"/tests/test.sh": self.root / "tests/test.sh", "/logs": self.root / "logs",
                           "/tmp/.hb-transfer-1": self.root / "tmp/.hb-transfer-1", "src/a.swift": self.repo / "src/a.swift",
                           ".": self.repo, str(self.repo / "a"): self.repo / "a",
                           str(self.root / "logs"): self.root / "logs"}.items():
            self.assertEqual(self.f.host(path), host, path)

    def test_every_other_path_is_refused(self) -> None:
        for path in ("/etc/passwd", "/", "/testsuite/x", "/tests/../../x", "../slot1/repo/a", "a/../../b", "/logs/..",
                     str(self.base), str(self.base / "slots/t/ios/slot1/repo/a"), str(self.repo.parent / "prepared-base"),
                     str(self.repo) + "2/a"):
            with self.assertRaises(TransferRefused, msg=path):
                self.f.parts(path)

    def test_a_command_names_the_trials_folders(self) -> None:
        root = str(self.root)
        for text, want in {
                "(/tests/test.sh) > /logs/verifier/test-stdout.txt 2>&1":
                    f"({root}/tests/test.sh) > {root}/logs/verifier/test-stdout.txt 2>&1",
                "tar czf '/tmp/.hb-1.tgz' --dir=/logs": f"tar czf '{root}/tmp/.hb-1.tgz' --dir={root}/logs",
                "PATH=$PATH:/installed-agent/bin x": f"PATH=$PATH:{root}/installed-agent/bin x"}.items():
            self.assertEqual(self.f.command(text), want)
        for same in ("cat tests/a ./tests/a ../logs/b src/logs/c", "ls /testsuite /logs.old /tmpfs", "${PWD}/tests/a",
                     "$(pwd)/tests", f"cat {root}/tests/a {self.repo}/logs/b", "curl https://example.com/logs/1"):
            self.assertEqual(self.f.command(same), same)

    def test_a_work_root_under_a_virtual_name_stays(self) -> None:
        f = TrialFolders(Path("/tmp/w"), ("slots",))
        self.assertEqual(f.command("cat /tmp/w/slots/repo/a /tmp/a /tmp/w2"),
                         "cat /tmp/w/slots/repo/a /tmp/w/slots/trial/tmp/a /tmp/w/slots/trial/tmp/w2")
        self.assertEqual(f.parts("/tmp/a"), ("slots", "trial", "tmp", "a"))
        for path in ("/tmp/w", "/tmp/w/slots/prepared-base", "/tmp/w/trials/t/logs"):
            with self.assertRaises(TransferRefused, msg=path):
                f.parts(path)

    def test_a_link_the_agent_left_takes_no_upload_out(self) -> None:
        src = self.tmp / "src"
        (src / "sub").mkdir(parents=True)
        (src / "kept").write_text("new")
        (src / "sub" / "kept").write_text("new")
        (self.root / "tests").symlink_to(self.outside)
        with self.assertRaises(TransferRefused):
            copy_tree(src, (), self.base, self.f.parts("/tests"))
        (self.root / "solution").mkdir()
        (self.root / "solution" / "sub").symlink_to(self.outside)
        with self.assertRaises(TransferRefused):
            copy_tree(src, (), self.base, self.f.parts("/solution"))
        (self.root / "logs" / "kept").symlink_to(self.outside / "kept")
        for upload in (lambda: copy_file(src, ("kept",), self.base, self.f.parts("/logs/kept")),
                       lambda: write_file(self.base, self.f.parts("/logs/kept"), b"new"),
                       lambda: write_file(self.base, self.f.parts("/tests/kept"), b"new")):
            with self.assertRaises(TransferRefused):
                upload()
        self.assert_outside_untouched()
        self.assertEqual([p.name for p in (self.root / "logs").iterdir() if p.name.endswith(".part")], [])

    def test_a_link_in_what_is_uploaded_is_refused(self) -> None:
        src = self.tmp / "src"
        src.mkdir()
        (src / "link").symlink_to(self.outside / "kept")
        self.assertEqual(copy_tree(src, (), self.base, self.f.parts("/tests")), ["link"])
        self.assertEqual(list((self.root / "tests").iterdir()), [])
        with self.assertRaises(TransferRefused):
            copy_file(src, ("link",), self.base, self.f.parts("/tests/a"))

    def test_a_download_reads_nothing_outside(self) -> None:
        out, v = self.tmp / "out", self.root / "logs" / "verifier"
        out.mkdir()
        (v / "link").symlink_to(self.outside / "kept")
        (v / "folder").symlink_to(self.outside)
        os.mkfifo(v / "fifo")
        (v / "real").write_text("real")
        with socket.socket(socket.AF_UNIX) as sock, contextlib.chdir(v):  # a socket's path is at most 104 bytes
            sock.bind("socket")
        self.assertEqual(sorted(copy_tree(self.base, self.f.parts("/logs"), out, ())),
                         ["verifier/fifo", "verifier/folder", "verifier/link", "verifier/socket"])
        self.assertEqual([p.name for p in (out / "verifier").iterdir()], ["real"])
        for source in ("/logs/verifier/link", "/logs/verifier/folder/kept", "/logs/verifier/fifo"):
            with self.assertRaises(TransferRefused, msg=source):
                copy_file(self.base, self.f.parts(source), out, ("a",))
        with self.assertRaises(TransferRefused):
            copy_tree(self.base, self.f.parts("/logs/verifier/folder"), out, ())

    def test_a_file_locked_or_deleted_meanwhile_is_left_out_and_a_fault_of_the_hosts_is_not(self) -> None:
        out, opened = self.tmp / "out", os.open
        out.mkdir()
        for name in ("locked", "gone", "real"):
            (self.root / "logs" / name).write_text(name)
        shut = self.root / "logs" / "shut"
        shut.mkdir(mode=0)
        self.addCleanup(shut.chmod, 0o700)  # or setUp's `rm -rf` leaves it

        def fails(**codes: int) -> object:
            def open_(path: object, *args: object, **kw: object) -> int:
                if path in codes:
                    raise OSError(codes[path], os.strerror(codes[path]))
                return opened(path, *args, **kw)
            return mock.patch.object(paths.os, "open", open_)

        with fails(locked=errno.EACCES, gone=errno.ENOENT):
            self.assertEqual(sorted(copy_tree(self.base, self.f.parts("/logs"), out, ())), ["gone", "locked", "shut"])
        self.assertEqual((out / "real").read_text(), "real")
        with fails(real=errno.EMFILE), self.assertRaises(OSError):
            copy_tree(self.base, self.f.parts("/logs"), out, ())

    def test_a_trials_folders_are_put_back(self) -> None:
        self.f.put_back()
        logs = self.root / "logs"
        for harm in (lambda: shutil.rmtree(self.root), lambda: (shutil.rmtree(self.root), self.root.symlink_to(self.outside)),
                     lambda: (shutil.rmtree(logs), logs.symlink_to(self.outside)),
                     lambda: (shutil.rmtree(logs), logs.write_text("a file")), lambda: logs.chmod(0),
                     lambda: (logs / "verifier").chmod(0o555)):
            harm()
            self.f.put_back()
            (logs / "verifier" / "kept").write_text("kept")
            self.f.put_back()
            self.assertEqual((logs / "verifier" / "kept").read_text(), "kept")
            (logs / "verifier" / "kept").unlink()
        self.assert_outside_untouched()

    def test_a_transfer_is_bounded(self) -> None:
        logs, out = self.root / "logs", self.tmp / "out"
        out.mkdir()
        for i in range(4):
            (logs / f"f{i}").write_bytes(b"x" * 10)
        for name, value in (("MAX_BYTES", 39), ("MAX_ENTRIES", 4), ("MAX_DEPTH", 0)):  # 4 files and verifier/
            with mock.patch.object(paths, name, value), self.assertRaises(TransferRefused, msg=name):
                copy_tree(self.base, self.f.parts("/logs"), out, ())
        self.assertEqual([p.name for p in out.iterdir() if p.name.endswith(".part")], [])
        with mock.patch.multiple(paths, MAX_BYTES=40, MAX_ENTRIES=5, MAX_DEPTH=1):
            copy_tree(self.base, self.f.parts("/logs"), out, ())

    def test_a_file_keeps_its_mode_and_replaces_the_one_there(self) -> None:
        src = self.tmp / "a.sh"
        src.write_text("new")
        src.chmod(0o755)
        (self.root / "logs" / "a.sh").write_text("a longer old one")
        copy_file(self.tmp, ("a.sh",), self.base, self.f.parts("/logs/a.sh"))
        self.assertEqual((self.root / "logs" / "a.sh").read_text(), "new")
        self.assertEqual((self.root / "logs" / "a.sh").stat().st_mode & 0o777, 0o755)
        (self.tmp / "out").mkdir()
        copy_tree(self.base, self.f.parts("/logs"), self.tmp / "out", ())
        self.assertEqual((self.tmp / "out" / "a.sh").stat().st_mode & 0o777, 0o755)

    def test_a_delete_stays_under_the_work_root_and_follows_no_link(self) -> None:
        for parts in ((), ("..", "outside"), ("trials", "..", "..", "outside"), ("trials", ""), (".",)):
            with self.assertRaises(TransferRefused, msg=parts):
                remove(self.base, parts)
        self.repo.rmdir()
        self.repo.symlink_to(self.outside)
        remove(self.base, self.f.workdir)
        self.assertFalse(os.path.lexists(self.repo))
        (self.base / "slots" / "t" / "android").symlink_to(self.outside)
        with self.assertRaises(TransferRefused):
            remove(self.base, ("slots", "t", "android", "kept"))
        self.assert_outside_untouched()
        remove(self.base, self.f.root)
        self.assertFalse(self.root.exists())
        remove(self.base, self.f.root)

    def test_a_link_at_the_work_root_or_above_it_is_followed_by_nothing(self) -> None:
        theirs = self.tmp / "theirs"
        base = self.tmp / "above" / "work"
        for at in (base, base.parent):
            (base / "trial").mkdir(parents=True)
            (base / "trial" / "kept").write_text("kept")
            at.rename(theirs)
            at.symlink_to(theirs)
            for act in (lambda: remove(base, ("trial",)), lambda: write_file(base, ("trial", "kept"), b"mine"),
                        lambda: copy_file(self.outside, ("kept",), base, ("trial", "new")),
                        lambda: copy_tree(base, ("trial",), self.tmp, ("out",))):
                with self.assertRaisesRegex(TransferRefused, "a link on the way"):
                    act()
            self.assertEqual([(p.name, p.read_text()) for p in base.joinpath("trial").iterdir()], [("kept", "kept")])
            self.assertFalse((self.tmp / "out").exists())
            at.unlink()
            subprocess.run(["rm", "-rf", str(theirs)], check=True)


if __name__ == "__main__":
    unittest.main()
