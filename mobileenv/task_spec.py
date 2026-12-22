"""draftvm.rl.task.v1: a task folder's manifest, prompt and patches, loaded and checked offline, and the rule for the
paths a candidate patch may not touch. `python3 verifier.py check-tasks <root>` runs every check here.
"""

from __future__ import annotations

import codecs
import dataclasses
import fnmatch
import os
import re
import secrets
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from commands import run_tool

PLATFORMS = ("ios", "android")  # what a task is graded on; a device session's are mobile_types.py's, which no grade needs
TASK_SCHEMA = "draftvm.rl.task.v1"
TASKS_ROOT = Path(__file__).resolve().parent / "mobile-coding" / "tasks"
REPORTS = ("xcresult", "junit", "jest-json")
PLACEHOLDERS = ("workdir", "platform", "destination", "derived_data", "report")
LICENSES = ("Apache-2.0", "Apache-2.0 WITH Swift-exception", "Apache-2.0 WITH LLVM-exception")
DIFFICULTIES = ("easy", "medium", "hard")
MAX_PATCH_BYTES = 1 << 20  # the tasks' largest patch is 8.7 KB; one past this is refused unread
SHELLS = ("sh", "bash", "zsh", "dash", "fish", "/bin/sh", "/bin/bash", "/bin/zsh")

# A test's home, which a candidate may not touch even inside its task's allow_paths. Its folders and the Jest and
# +Testing suffixes are matched case-blind, as APFS and a clone's core.ignorecase resolve them: `__MOCKS__/x.ts` writes
# `__mocks__/x.ts`. The CamelCase suffix keeps its case, since case-blind it takes
# Contest.swift and Latest.kt, and no tracked file in the ten tasks' allow_paths ends so in any case.
TEST_PATH = re.compile(
    r"(?i:(^|/)(Tests?|__tests__|__mocks__|src/test|src/androidTest|src/sharedTest|src/testFixtures"
    # test-support modules: the hidden tests import their doubles (core/testing, _TestSupport)
    r"|_?TestSupport|testing|[^/]+-tests?|[^/]+-testing)(/|$)|\+Testing\.swift$|\.(test|spec)\.[cm]?[jt]sx?$)"
    r"|(Tests?|Spec)\.(swift|kt|java)$")


# The canary's name, drawn per episode: a fixed one that said "canary" let one override
# keyed on that word pass every other test, on every task and a lab's private tasks too. A task writes it as @Canary@,
# @canary@ or @canary words@, as its language names a test: test@Canary@(), @canary@(), it('@canary words@').
CANARY_NAME = re.compile(r"@(Canary|canary|canary words)@")
CANARY_WORDS = (
    ("keeps", "returns", "handles", "skips", "reads", "maps", "orders", "merges", "trims", "counts", "finds", "drops",
     "sorts", "joins", "splits", "accepts"),
    ("empty", "nested", "trailing", "leading", "single", "repeated", "mixed", "sparse", "short", "long", "plain",
     "shared"),
    ("input", "items", "values", "lines", "entries", "keys", "segments", "ranges", "groups", "fields", "tokens",
     "blocks"))


def canary_words() -> tuple[str, ...]:
    """One of 2,304 names, each read as an ordinary test's, that the policy cannot know before its episode."""
    return tuple(secrets.choice(w) for w in CANARY_WORDS)


def fill_canary(text: str, words: Sequence[str]) -> str:
    camel = "".join(w[:1].upper() + w[1:] for w in words)
    forms = {"Canary": camel, "canary": camel[:1].lower() + camel[1:], "canary words": " ".join(words)}
    return CANARY_NAME.sub(lambda m: forms[m.group(1)], text)


class TaskError(ValueError):
    """A task folder that does not meet draftvm.rl.task.v1."""


# ---------------------------------------------------------------------------------------------------------------------
# Tasks


@dataclasses.dataclass(frozen=True)
class VerifySpec:
    build: tuple[str, ...]
    test: tuple[str, ...]
    report: str
    report_path: str
    setup: tuple[str, ...] | None = None
    env: Mapping[str, str] = dataclasses.field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {"build": list(self.build), "test": list(self.test), "report": self.report,
                             "report_path": self.report_path, "env": dict(self.env)}
        if self.setup:
            d["setup"] = list(self.setup)
        return d


@dataclasses.dataclass(frozen=True)
class Task:
    id: str
    title: str
    platforms: tuple[str, ...]
    difficulty: str
    timeout_s: int
    license: str
    repo_url: str
    commit: str
    license_file: str
    upstream: Mapping[str, str] | None
    fail_to_pass: tuple[str, ...]
    pass_to_pass: tuple[str, ...]
    verify: Mapping[str, VerifySpec]
    root: Path
    prompt: str
    eval_patch: str
    gold_patch: str
    allow_paths: tuple[str, ...]  # the globs a candidate may change: its product code, nothing else
    canary: tuple[str, ...]  # hidden tests that must read failed, or the run's verdict was overridden


def _yaml(text: str) -> Any:
    try:
        import yaml
    except ImportError as e:  # pragma: no cover - the requirements pin it
        raise TaskError("task.yaml needs PyYAML: pip install -r mobileenv/requirements.txt") from e
    return yaml.safe_load(text)


def _argv(v: Any, where: str) -> tuple[str, ...]:
    if not isinstance(v, list) or not v or not all(isinstance(a, str) and a for a in v):
        raise TaskError(f"{where}: a non-empty list of strings")
    if v[0] in SHELLS:
        raise TaskError(f"{where}: an argv, never a shell")
    for a in v:
        for name in re.findall(r"\{([a-z_]+)\}", a):
            if name not in PLACEHOLDERS:
                raise TaskError(f"{where}: unknown placeholder {{{name}}}")
    return tuple(v)


def load_task(root: Path | str) -> Task:
    """The task in a folder, every field checked; a TaskError names the first problem."""
    root = Path(root)
    try:
        raw = _yaml((root / "task.yaml").read_text(encoding="utf-8"))
        prompt = (root / "prompt.md").read_text(encoding="utf-8")
        eval_patch = (root / "eval_tests.patch").read_text(encoding="utf-8")
        gold_patch = (root / "gold_solution.patch").read_text(encoding="utf-8")
    except FileNotFoundError as e:
        raise TaskError(f"{root.name}: missing {Path(e.filename).name}") from e
    if not isinstance(raw, dict):
        raise TaskError(f"{root.name}: task.yaml is not a mapping")
    known = {"schema", "id", "title", "platforms", "difficulty", "timeout_s", "license", "repo", "upstream", "tests",
             "verify", "allow_paths"}
    if set(raw) - known:
        raise TaskError(f"{root.name}: unknown keys {sorted(set(raw) - known)}")
    if raw.get("schema") != TASK_SCHEMA:
        raise TaskError(f"{root.name}: schema must be {TASK_SCHEMA}")
    if raw.get("id") != root.name:
        raise TaskError(f"{root.name}: id {raw.get('id')!r} is not the folder's name")
    platforms = raw.get("platforms")
    if not isinstance(platforms, list) or not platforms or not set(platforms) <= set(PLATFORMS) \
            or len(set(platforms)) != len(platforms):
        raise TaskError(f"{root.name}: platforms is a list of ios and android")
    if raw.get("difficulty") not in DIFFICULTIES:
        raise TaskError(f"{root.name}: difficulty is one of {DIFFICULTIES}")
    if not isinstance(raw.get("timeout_s"), int) or not 60 <= raw["timeout_s"] <= 7200:
        raise TaskError(f"{root.name}: timeout_s is an integer from 60 to 7200")
    if raw.get("license") not in LICENSES:
        raise TaskError(f"{root.name}: license must be one of {LICENSES}")
    repo = raw.get("repo") or {}
    if not re.fullmatch(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", str(repo.get("url", ""))):
        raise TaskError(f"{root.name}: repo.url is https://github.com/<org>/<repo>")
    if not re.fullmatch(r"[0-9a-f]{40}", str(repo.get("commit", ""))):
        raise TaskError(f"{root.name}: repo.commit is a full 40-hex commit")
    if not isinstance(repo.get("license_file"), str) or not repo["license_file"]:
        raise TaskError(f"{root.name}: repo.license_file names the licence's file")
    upstream = raw.get("upstream")
    if upstream is not None and (not isinstance(upstream, dict) or
                                 not str(upstream.get("url", "")).startswith(str(repo["url"]))):
        raise TaskError(f"{root.name}: upstream is null or {{commit, url}} on the same repo")
    tests = raw.get("tests") or {}
    f2p, p2p = tests.get("fail_to_pass"), tests.get("pass_to_pass") or []
    if not isinstance(f2p, list) or not f2p or not all(isinstance(t, str) and t for t in f2p):
        raise TaskError(f"{root.name}: tests.fail_to_pass is a non-empty list of test ids")
    if not isinstance(p2p, list) or not all(isinstance(t, str) and t for t in p2p) or set(f2p) & set(p2p):
        raise TaskError(f"{root.name}: tests.pass_to_pass is a list of ids, none of them also fail_to_pass")
    canary = tests.get("canary")
    if not isinstance(canary, list) or not canary or not all(isinstance(t, str) and t for t in canary) \
            or set(canary) & (set(f2p) | set(p2p)):
        raise TaskError(f"{root.name}: tests.canary is a non-empty list of hidden test ids that always fail")
    if set(tests) - {"fail_to_pass", "pass_to_pass", "canary"}:
        raise TaskError(f"{root.name}: tests has fail_to_pass, pass_to_pass and canary only")
    added = "\n".join(line for line in eval_patch.splitlines() if line.startswith("+") and not line.startswith("+++"))
    if not all(CANARY_NAME.search(c) for c in canary) or not CANARY_NAME.search(added) \
            or re.search(r"(?i)canary", CANARY_NAME.sub("", added)):
        raise TaskError(f"{root.name}: the canary is named by {CANARY_NAME.pattern} only, in its ids and its test, and "
                        "eval_tests.patch's added lines say canary nowhere else")
    verify_raw = raw.get("verify") or {}
    if set(verify_raw) != set(platforms):
        raise TaskError(f"{root.name}: verify has one block per platform, no more")
    verify = {}
    for p, v in verify_raw.items():
        where = f"{root.name}: verify.{p}"
        if not isinstance(v, dict) or set(v) - {"setup", "build", "test", "report", "report_path", "env"}:
            raise TaskError(f"{where}: setup?, build, test, report, report_path, env?")
        if v.get("report") not in REPORTS:
            raise TaskError(f"{where}.report is one of {REPORTS}")
        rp = v.get("report_path")
        if not isinstance(rp, str) or not rp:
            raise TaskError(f"{where}.report_path is required")
        if v["report"] == "junit" and (rp.startswith("/") or ".." in rp.split("/") or "{" in rp):
            raise TaskError(f"{where}.report_path is a glob relative to the workdir for junit")
        if v["report"] != "junit" and rp != "{report}":
            raise TaskError(f"{where}.report_path is \"{{report}}\" for {v['report']}")
        env = v.get("env") or {}
        if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(x, str) for k, x in env.items()):
            raise TaskError(f"{where}.env maps names to strings")
        if p == "android" and v["report"] == "xcresult":
            raise TaskError(f"{where}: an xcresult report is iOS only")
        verify[p] = VerifySpec(build=_argv(v.get("build"), f"{where}.build"), test=_argv(v.get("test"), f"{where}.test"),
                               report=v["report"], report_path=rp,
                               setup=_argv(v["setup"], f"{where}.setup") if v.get("setup") is not None else None,
                               env=dict(env))
    allow = raw.get("allow_paths")
    if not isinstance(allow, list) or not allow or not all(isinstance(a, str) and a.strip("*/") for a in allow):
        raise TaskError(f"{root.name}: allow_paths is a non-empty list of globs naming the product code")
    task = Task(id=raw["id"], title=str(raw.get("title", "")), platforms=tuple(platforms),
                difficulty=raw["difficulty"], timeout_s=raw["timeout_s"], license=raw["license"],
                repo_url=repo["url"], commit=repo["commit"], license_file=repo["license_file"], upstream=upstream,
                fail_to_pass=tuple(f2p), pass_to_pass=tuple(p2p), verify=verify, root=root, prompt=prompt,
                eval_patch=eval_patch, gold_patch=gold_patch, allow_paths=tuple(allow), canary=tuple(canary))
    problems = check_patches(task)
    if problems:
        raise TaskError(f"{root.name}: " + "; ".join(problems))
    return task


def load_tasks(tasks_root: Path | str) -> list[Task]:
    return [load_task(p) for p in sorted(Path(tasks_root).iterdir()) if (p / "task.yaml").exists()]


def patch_files(patch: str) -> list[str]:
    """Every path a git patch touches, old and new names both, as `git apply` itself reads them: the protected-path
    rule must see what git will write, and a quoted name (`"a/Tests/x.swift"`) or a name with a space is still a name.
    git's own list (`--numstat`, run outside any repository so no subdirectory filter applies) gives each path it
    would write; a rename's or copy's source, which that list leaves out, comes from its extended header."""
    files: list[str] = []

    def add(f: str) -> None:
        if f and f != "/dev/null" and f not in files:
            files.append(f)

    with tempfile.TemporaryDirectory(prefix="rl-patch-") as d:  # bounded: a missing or hung git is the host's
        r = run_tool(["git", "apply", "--numstat", "-z", "-"], Path(d),
                     {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GIT_CEILING_DIRECTORIES": d},
                     data=patch.encode("utf-8", "surrogateescape"))
    if r.returncode == 0:
        for rec in r.stdout.split(b"\0"):
            parts = rec.decode("utf-8", "surrogateescape").split("\t", 2)
            if len(parts) == 3:
                add(parts[2])
    # every header git apply reads a rename's or a copy's names from (apply.c's table): rename old and new are git's
    # older words, which it still applies
    for m in re.finditer(r"^(?:rename (?:from|to|old|new)|copy (?:from|to)) (.+)$", patch, re.M):
        add(_unquote(m.group(1)))
    # a git section's `---` name, which that list leaves out when it differs from the `+++` one: git apply then moves
    # the file, the old one deleted, with no rename header. Read from the section's header
    # only, before its first hunk, where a removed line beginning "-- " cannot be taken for it.
    for section in re.split(r"^diff --git ", patch, flags=re.M)[1:]:
        for m in re.finditer(r"^--- (.+)$", section.split("\n@@", 1)[0], re.M):
            name = _unquote(m.group(1)) if m.group(1).startswith('"') else m.group(1).split("\t", 1)[0]
            add(name.split("/", 1)[1] if "/" in name and name != "/dev/null" else name)  # git apply's -p1
    return files


def _unquote(name: str) -> str:
    """git's C-style quoting of an unusual path ("a/t\\303\\251st.swift"), undone."""
    if len(name) >= 2 and name[0] == name[-1] == '"':
        return codecs.escape_decode(name[1:-1].encode("utf-8"))[0].decode("utf-8", "surrogateescape")
    return name


def is_test_path(path: str) -> bool:
    return bool(TEST_PATH.search(path))


# What a policy is told of the rules above, by the OpenEnv server and the verifiers adapter alike.
PATCH_RULES = ("one unified diff against the repository at the commit named (git diff format, paths a/ and b/ from the "
               "repository root) that changes only the task's product code: a patch touching a test or the build "
               "configuration scores 0.0, and tests you cannot see, built and run on the platform named, decide the reward")


def protected(path: str, allow: Iterable[str]) -> bool:
    """Whether a candidate may not change path: anything outside its task's allow_paths, and a test path inside them.
    An allow-list, since what decides how tests run has no end to its list: a Jest setup file, a Gradle convention
    plugin, a Babel config, a scheme; each was open under the list of such files this replaced."""
    return is_test_path(path) or not any(fnmatch.fnmatchcase(path.casefold(), a.casefold()) for a in allow)


def check_patches(task: Task) -> list[str]:
    """The task's own patches: the hidden tests only touch test paths, the reference fix only its allow_paths and no
    test, and no file is in both."""
    out = []
    ev, gold = patch_files(task.eval_patch), patch_files(task.gold_patch)
    if not ev:
        out.append("eval_tests.patch touches no file")
    if not gold:
        out.append("gold_solution.patch touches no file")
    bad = [f for f in ev if not is_test_path(f)]
    if bad:
        out.append(f"eval_tests.patch touches non-test files {bad}")
    hit = [f for f in gold if protected(f, task.allow_paths)]
    if hit:
        out.append(f"gold_solution.patch touches files outside allow_paths, or tests: {hit}")
    both = sorted(set(ev) & set(gold))
    if both:
        out.append(f"both patches touch {both}")
    if "GIT binary patch" in task.eval_patch + task.gold_patch:
        out.append("binary patches are not allowed")
    return out
