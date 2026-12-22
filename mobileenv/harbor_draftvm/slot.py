"""A trial's slot, and the two steps a child process runs in it, so that Harbor can stop either at any time:

    python3 -I slot.py prepare <task folder>   the working copy at the pinned commit, set up and built
    python3 -I slot.py grade <task folder>     its change graded, the reward in /logs/verifier

The environment hands the slot over in DRAFTVM_HARBOR_SLOT; an exported task's tests/test.sh runs the grade.
"""

from __future__ import annotations

import dataclasses
import json
import os
import signal
import sys
import tempfile
from pathlib import Path
from typing import Mapping

if not __package__:  # run by its path, under -I, which leaves its folder out
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harbor_draftvm.paths import TrialFolders, write_file
from commands import InfraError, read_regular, run_tool
from redaction import redact
from verifier import MAX_PATCH_BYTES, VerifierResult, patch_sha256, verify_coding_episode
from task_spec import Task, load_task
from workspace import HostConfig, Workspace

SLOT = "DRAFTVM_HARBOR_SLOT"
MAX_CHANGED_BYTES = 64 << 20  # diff-tree holds each changed file in memory; the tasks' own are source files


@dataclasses.dataclass(frozen=True)
class Slot:
    work_root: str
    platform: str
    number: int
    ios_destination: str
    ios_runtime: str
    env_names: list[str]

    def workspace(self, task: Task, env: Mapping[str, str]) -> Workspace:
        return Workspace(task, self.platform, HostConfig(
            Path(self.work_root), "harbor", self.ios_destination, self.ios_runtime,
            {k: env[k] for k in self.env_names if k in env}), self.number)

    def folders(self, task: Task) -> TrialFolders:
        base = Path(self.work_root)
        return TrialFolders(base, self.workspace(task, {}).dir.relative_to(base).parts)


def candidate_patch(ws: Workspace) -> tuple[str, str]:
    if not ws.prepared():
        raise InfraError("the slot's prepared base is gone")
    if os.path.islink(ws.repo):  # git would read what it names, outside the trial
        return "", "the working copy is a link"
    git_dir = ws.prepared_base / ".git"
    with tempfile.TemporaryDirectory(prefix="draftvm-harbor-") as d:
        tmp = Path(d)
        (tmp / "objects").mkdir()

        def git(*args: str, tree: Path = ws.prepared_base) -> str:
            env = ws.host.command_env({"GIT_DIR": str(git_dir), "GIT_WORK_TREE": str(tree),
                                       "GIT_INDEX_FILE": str(tmp / "index"), "GIT_OBJECT_DIRECTORY": str(tmp / "objects"),
                                       "GIT_ALTERNATE_OBJECT_DIRECTORIES": str(git_dir / "objects")})
            r = run_tool(["git", *args], Path("/"), env)
            if r.returncode != 0:
                raise InfraError(f"git {args[0]}: {r.stderr.decode('utf-8', 'replace').strip()[-500:]}")
            return r.stdout.decode("utf-8", "replace").strip()

        git("read-tree", ws.task.commit)
        git("add", "-A")
        trees = [git("write-tree")]
        try:
            git("add", "-A", tree=ws.repo)
        except InfraError as e:  # the base passed the same just before: no fault of the host's
            return "", f"git cannot read the working copy: {e}"
        trees.append(git("write-tree"))
        base, mine = (set(git("ls-tree", "-r", "-l", t).split("\n")) for t in trees)  # mode, type, id, size, tab, name
        sizes = (line.partition("\t")[0].split()[-1] for line in mine - base if line)
        changed = sum(int(size) for size in sizes if size != "-")  # a nested repository has none
        if changed > MAX_CHANGED_BYTES:
            return "", f"the changed files hold {changed >> 20} MiB, more than {MAX_CHANGED_BYTES >> 20}"
        git("diff-tree", "-r", "-p", "--binary", "--no-renames", f"--output={tmp / 'patch'}", *trees)
        got = read_regular(tmp / "patch", MAX_PATCH_BYTES)
        if got is None:
            raise InfraError("git diff-tree wrote no patch")
        return got[0].decode("utf-8", "surrogateescape"), ""


def grade(ws: Workspace, folders: TrialFolders) -> int:
    """The verdict beside Harbor's reward files. An infrastructure failure writes neither of those, so Harbor records
    the trial as an error (RewardFileNotFoundError) and no trainer learns from a 0.0 the host caused."""
    try:
        patch, unreadable = candidate_patch(ws)
        r = verify_coding_episode(ws.task, ws.platform, patch, ws.host, workspace=ws) if not unreadable else \
            VerifierResult(ws.task.id, ws.platform, patch_sha256(""), reason=redact(unreadable))
        r.cache_hit = None  # the trial's own start prepared the base, warm or cold
    except (InfraError, OSError) as e:
        r = VerifierResult(ws.task.id, ws.platform, patch_sha256(""), infra_error=True, infra_reason=redact(str(e)))

    def write(name: str, text: str) -> None:
        write_file(folders.base, folders.parts(f"/logs/verifier/{name}"), text.encode("utf-8", "replace"))

    # The tests ran the candidate's code, which can reach its own verdict's folder. Designed out: what it left there (a
    # folder at the reward's name, more files than Harbor can download) making a trial error of its 0.0: it goes, whole.
    folders.put_back()
    folders.renew("/logs/verifier")
    write("verdict.json", json.dumps(r.to_json(), indent=2, sort_keys=True) + "\n")
    write("grade.log", redact(r.log) + "\n")
    # the file Harbor sent this process's output to, which went with the old folder
    write("test-stdout.txt", f"infra_error: {r.infra_reason}\n" if r.infra_error else f"reward {r.reward}: {r.reason}\n")
    if r.infra_error:
        return 1
    write("reward.txt", f"{r.reward}\n")
    write("reward.json", json.dumps({"reward": r.reward}) + "\n")
    return 0


def main(argv: list[str]) -> int:
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    slot, task = Slot(**json.loads(os.environ[SLOT])), load_task(argv[1])
    ws = slot.workspace(task, os.environ)
    if argv[0] == "grade":
        return grade(ws, slot.folders(task))
    try:
        ws.prepare(lambda line: print(line, flush=True))
        ws.reset()
    except (InfraError, OSError) as e:
        print(redact(str(e)), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
