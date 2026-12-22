#!/usr/bin/env python3
"""The mobile coding tasks as Harbor task folders, one a platform, for harbor_draftvm's environment:

    python3 export_harbor_tasks.py --out ~/harbor-tasks

The same tasks give the same bytes. harbor_draftvm/README.md says how Harbor runs them.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the sibling modules, under python3 -I too

from commands import MIRROR_TIMEOUT_S
from task_spec import TASKS_ROOT, Task, load_tasks
from workspace import PREPARE_TIMEOUTS

LICENSE = Path(__file__).resolve().parent / "mobile-coding" / "LICENSE"
TASK_FILES = ("task.yaml", "prompt.md", "eval_tests.patch", "gold_solution.patch")
AGENT_TIMEOUT_S = 3600  # an hour; Harbor's --agent-timeout-multiplier changes it for a run

SOLVE_SH = """\
#!/bin/bash
# The reference fix, applied to the working copy: what Harbor's oracle agent runs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
git apply --whitespace=nowarn "$here/gold_solution.patch"
"""

TEST_SH = """\
#!/bin/bash
# Grades the working copy's change since the trial began with DraftVM's verifier (mobileenv/verifier.py), which
# writes /logs/verifier/reward.json and reward.txt, or neither when the host failed.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${DRAFTVM_HARBOR_GRADER:?this task runs with harbor run -e harbor_draftvm:DraftVMEnvironment}"
exec "$DRAFTVM_HARBOR_PYTHON" -I "$DRAFTVM_HARBOR_GRADER" grade "$here/@id@"
"""

RULES = """\

## Where you work, and how it is graded

- Your working directory is the repository at commit `{commit}`, its dependencies fetched and built once.
- Change only the product code: the files matching {allow} (a `*` matches subfolders too). A change to any other file,
  a new one included, scores 0.0: leave the tests and the build configuration as they are, and delete any scratch file
  you made.
- The working directory is graded as you leave it, committed or not: {platform} tests you cannot see are built and run,
  and decide the score.
"""


def task_toml(task: Task, name: str, platform: str) -> str:
    q = lambda text: json.dumps(text, ensure_ascii=False)
    return f"""\
schema_version = "1.4"

[task]
name = {q("draftvm/" + name)}
description = {q(task.title)}
keywords = ["mobile", "coding", {q(platform)}]

[metadata]
difficulty = {q(task.difficulty)}
platform = {q(platform)}
license = {q(task.license)}
repository = {q(task.repo_url)}
commit = {q(task.commit)}

[agent]
timeout_sec = {AGENT_TIMEOUT_S}.0

[verifier]
# the candidate's build and tests, the base's after an output that names a host failure, and the resets between
timeout_sec = {2 * task.timeout_s + 600}.0
environment_mode = "shared"

[environment]
# a cold slot: the repository's first clone (an hour at most) and its setup and build (twice timeout_s each)
build_timeout_sec = {2 * PREPARE_TIMEOUTS * task.timeout_s + int(MIRROR_TIMEOUT_S)}.0
"""


def files(task: Task, platform: str, name: str) -> dict[str, tuple[bytes, int]]:
    allow = ", ".join(f"`{a}`" for a in task.allow_paths)
    definition = {"task": task.id, "platform": platform}
    text = {"task.toml": task_toml(task, name, platform),
            "instruction.md": task.prompt.rstrip("\n") + "\n" + RULES.format(
                commit=task.commit, allow=allow, platform={"ios": "iOS", "android": "Android"}[platform]),
            "environment/draftvm.json": json.dumps(definition, indent=2) + "\n",
            "solution/gold_solution.patch": task.gold_patch}
    scripts = {"solution/solve.sh": SOLVE_SH, "tests/test.sh": TEST_SH.replace("@id@", task.id)}
    out = {path: (t.encode("utf-8"), 0o644) for path, t in text.items()}
    out |= {path: (t.encode("utf-8"), 0o755) for path, t in scripts.items()}
    out |= {f"tests/{task.id}/{f}": ((task.root / f).read_bytes(), 0o644) for f in TASK_FILES}
    return out | {"LICENSE": (LICENSE.read_bytes(), 0o644)}


def export(tasks: list[Task], out: Path) -> list[str]:
    part = out.with_name(f".{out.name}.part-{secrets.token_hex(4)}")
    names = []
    try:
        for task in tasks:
            for platform in task.platforms:
                name = task.id if len(task.platforms) == 1 else f"{task.id}-{platform}"
                for path, (data, mode) in files(task, platform, name).items():
                    to = part / name / path
                    to.parent.mkdir(parents=True, exist_ok=True)
                    to.write_bytes(data)
                    to.chmod(mode)
                names.append(name)
        os.rename(part, out)
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise
    return names


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, type=Path, help="a new or empty folder for the Harbor task folders")
    a = ap.parse_args(argv)
    out = a.out.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        names = export(load_tasks(TASKS_ROOT), out)
    except OSError as e:
        print(f"export_harbor_tasks: {e}", file=sys.stderr)
        return 1
    print("\n".join(names))
    return 0


if __name__ == "__main__":
    sys.exit(main())
