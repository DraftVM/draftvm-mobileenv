"""The draftvm.rl.trajectory.v1 exporter: episodes.jsonl, trajectories.parquet, a replay manifest per episode,
the artifacts they point at, and summary.json.

The bundle's files and how it loads: README.md, "Export a dataset".
"""

from __future__ import annotations

import json
import re
import secrets
import signal
import sys
import time
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the sibling modules, under python3 -I too

from trajectory_schema import (  # re-exported: the one module a caller imports
    SCHEMA_VERSION, arrow_schema, canonical_json, json_lines, load_schema, manifest_sha256, redact_tree, validate)
from redaction import redact  # re-exported
from artifact_store import ArtifactStore, LocalArtifactStore, S3ArtifactStore, store_for  # re-exported
from trajectory_summary import percentile, summarize

EPISODE_VERSION = "draftvm.rl.episode.v1"
REPLAY_VERSION = "draftvm.rl.replay.v1"


def stop_on_sigterm() -> None:
    """SIGTERM (kill, docker stop, systemd), or SIGHUP (its terminal closed) unless nohup ignores that, raises
    KeyboardInterrupt in the main thread, as Ctrl-C does, so the caller's finally closes its TrajectoryWriter: a Parquet
    file loads only once closed, its footer written. A job a script starts with & ignores SIGINT, so SIGTERM is how it
    is stopped. Only the first does: the next would cut that finally short."""
    taken = [signal.SIGTERM]
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
        taken.append(signal.SIGHUP)

    def stop(signum: int, frame: Any) -> None:
        for s in taken:
            signal.signal(s, lambda *_: None)
        raise KeyboardInterrupt(f"signal {signum}")
    for s in taken:
        signal.signal(s, stop)


# ---------------------------------------------------------------------------------------------------------------------
# The writer


class Episode:
    """One episode being recorded: steps in order, then end()."""

    def __init__(self, writer: "TrajectoryWriter", episode_id: str, task_id: str, platform: str, episode_kind: str,
                 policy: str, seed: int, started_at_ms: int | None = None):
        self.w = writer
        self.episode_id, self.task_id, self.platform = episode_id, task_id, platform
        self.episode_kind, self.policy, self.seed = episode_kind, policy, seed
        self.started_at_ms = writer.now_ms() if started_at_ms is None else started_at_ms
        self.rows: list[dict[str, Any]] = []
        self.ended = False

    def artifact(self, name: str, data: bytes, content_type: str) -> str:
        # every episode's write starts here, its manifest before its line: after the close, a step a server's shutdown
        # outran writes nothing: neither a Parquet left with no footer nor an episode's logs in a closed bundle
        if self.w.closed:
            raise RuntimeError("the recording is closed")
        key = f"{self.w.run_id}/{self.task_id}/{self.platform}/{self.episode_id}/{name}"
        return self.w.store.put(key, data, content_type)

    def log_artifact(self, name: str, text: str) -> str:
        return self.artifact(name, redact(text).encode("utf-8"), "text/plain; charset=utf-8")

    def add_step(self, *, action_type: str, action_payload: Any, reward_total: float, reward_components: Mapping[str, Any],
                 terminated: bool, truncated: bool, infra_error: bool = False, timestamp_ms: int | None = None,
                 screenshot: bytes | None = None, ax_tree: Any = None, app_logs: str | None = None,
                 verifier: Mapping[str, Any] | None = None, ax_assertions: Any = None, reset_ms: float | None = None,
                 step_ms: float | None = None, cache_hit: bool | None = None, build_log_uri: str | None = None
                 ) -> dict[str, Any]:
        if self.ended:
            raise RuntimeError("the episode has ended")
        idx = len(self.rows)
        v = verifier or {}
        row = {
            "schema_version": SCHEMA_VERSION,
            "episode_id": self.episode_id,
            "task_id": self.task_id,
            "platform": self.platform,
            "episode_kind": self.episode_kind,
            "seed": self.seed,
            "step_idx": idx,
            "timestamp_ms": self.w.now_ms() if timestamp_ms is None else timestamp_ms,
            "obs_screenshot_uri": self.artifact(f"step-{idx:04d}.jpg", screenshot, "image/jpeg") if screenshot else None,
            "obs_ax_tree_json": canonical_json(redact_tree(ax_tree)) if ax_tree is not None else None,
            "obs_app_logs": redact(app_logs) if app_logs is not None else None,
            "action_type": action_type,
            "action_payload_json": canonical_json(action_payload),
            "verifier_compiled": v.get("compiled"),
            "verifier_compile_ms": v.get("compile_ms"),
            "verifier_tests_passed": v.get("tests_passed"),
            "verifier_tests_failed": v.get("tests_failed"),
            "verifier_crashed": v.get("crashed"),
            "verifier_ax_assertions_json": canonical_json(ax_assertions) if ax_assertions is not None else None,
            "reward_total": float(reward_total),
            "reward_components_json": canonical_json(reward_components),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "infra_error": bool(infra_error),
            "reset_ms": reset_ms,
            "step_ms": step_ms,
            "cache_hit": cache_hit,
            "build_log_uri": build_log_uri,
            "host_id": self.w.host_id,
            "replay_manifest_sha256": "0" * 64,  # set by end(), when the manifest is known
        }
        self.rows.append(row)
        return row

    def end(self, *, manifest: Mapping[str, Any], verifier: Mapping[str, Any] | None = None,
            compile_verify_ms: float | None = None) -> dict[str, Any]:
        if self.ended:
            raise RuntimeError("the episode has ended")
        # No seed: the episode row keeps it, and the same task and patch at two seeds is one manifest (determinism_rate).
        manifest = {"schema": REPLAY_VERSION, "task_id": self.task_id, "platform": self.platform,
                    "episode_kind": self.episode_kind, **dict(manifest)}
        errs = validate(manifest, self.w.schema["$defs"]["replay_manifest"])
        if errs:
            raise ValueError("replay manifest: " + "; ".join(errs))
        digest = manifest_sha256(manifest)
        uri = self.artifact("replay_manifest.json", (canonical_json(manifest) + "\n").encode(), "application/json")
        for r in self.rows:
            r["replay_manifest_sha256"] = digest
            errs = validate(r, self.w.schema)
            if errs:
                raise ValueError(f"step {r['step_idx']}: " + "; ".join(errs))
        last = self.rows[-1] if self.rows else None
        first = self.rows[0] if self.rows else None
        ep = {
            "schema_version": EPISODE_VERSION,
            "episode_id": self.episode_id,
            "task_id": self.task_id,
            "platform": self.platform,
            "episode_kind": self.episode_kind,
            "policy": self.policy,
            "seed": self.seed,
            "host_id": self.w.host_id,
            "started_at_ms": self.started_at_ms,
            "ended_at_ms": self.w.now_ms(),
            "steps": len(self.rows),
            "reward_total": last["reward_total"] if last else 0.0,
            "terminated": last["terminated"] if last else False,
            "truncated": last["truncated"] if last else False,
            "infra_error": any(r["infra_error"] for r in self.rows),
            "reset_ms": first["reset_ms"] if first else None,
            "compile_verify_ms": compile_verify_ms,
            "cache_hit": first["cache_hit"] if first else None,
            "replay_manifest_uri": uri,
            "replay_manifest_sha256": digest,
            "verifier": dict(verifier) if verifier is not None else None,
        }
        errs = validate(ep, self.w.schema["$defs"]["episode"])
        if errs:
            raise ValueError("episode: " + "; ".join(errs))
        self.ended = True
        self.w._episode_done(ep, self.rows)
        return ep


class TrajectoryWriter:
    """Streams episodes to <bundle>/episodes.jsonl and their rows to <bundle>/trajectories.parquet, one row group an
    episode, and writes summary.json on close. A bundle folder holds one run: an existing episodes.jsonl is refused."""

    def __init__(self, bundle: Path | str, store: ArtifactStore | None = None, *, host_id: str, run_id: str | None = None,
                 clock=time.time):
        self.bundle = Path(bundle)
        self.bundle.mkdir(parents=True, exist_ok=True)
        if (self.bundle / "episodes.jsonl").exists():
            raise FileExistsError(f"{self.bundle} already holds a run's episodes.jsonl: use a new folder")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}", host_id):
            raise ValueError("host_id: a short label such as mac-mini, never a hostname with a user's name")
        self.store = store or LocalArtifactStore(self.bundle)
        self.host_id = host_id
        self.run_id = run_id or time.strftime("run-%Y%m%dt%H%M%Sz", time.gmtime()) + "-" + secrets.token_hex(3)
        self.schema = load_schema()
        self._clock = clock
        self._jsonl = (self.bundle / "episodes.jsonl").open("xb")
        self._pq_writer = None
        self._count = 0
        self.closed = False

    def now_ms(self) -> int:
        return int(self._clock() * 1000)

    def begin_episode(self, *, task_id: str, platform: str, episode_kind: str, policy: str, seed: int = 0,
                      started_at_ms: int | None = None) -> Episode:
        """started_at_ms: when the episode began on this writer's clock (now_ms()), if before this call."""
        self._count += 1
        eid = f"{self.run_id.lower()}-{self._count:05d}"
        return Episode(self, eid, task_id, platform, episode_kind, policy, seed, started_at_ms)

    def _episode_done(self, ep: dict[str, Any], rows: list[dict[str, Any]]) -> None:
        # encoded first and written last: a line that cannot be UTF-8, or a row group that fails, leaves neither file
        # changed
        line = (canonical_json(ep) + "\n").encode("utf-8")
        if rows:
            import pyarrow as pa
            import pyarrow.parquet as pq

            schema = arrow_schema(self.schema)
            if self._pq_writer is None:
                # Known limit: a hard kill (SIGKILL, a crash) leaves this file without its footer, so it does not load;
                # the episodes survive in episodes.jsonl. Shard it every N episodes once a recording run must survive
                # one
                self._pq_writer = pq.ParquetWriter(self.bundle / "trajectories.parquet", schema)
            self._pq_writer.write_table(pa.Table.from_pylist(rows, schema=schema))
        self._jsonl.write(line)
        self._jsonl.flush()

    def close(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if self.closed:
            raise RuntimeError("closed already")
        self.closed = True
        self._jsonl.close()
        import pyarrow.parquet as pq

        if self._pq_writer is None:  # no episode: an empty file with the schema, so every bundle loads
            pq.write_table(arrow_schema(self.schema).empty_table(), self.bundle / "trajectories.parquet")
        else:
            self._pq_writer.close()
        # summary.json is read from the two files just closed: nothing kept beside them, so any bundle re-summarizes
        episodes = json_lines((self.bundle / "episodes.jsonl").read_text(encoding="utf-8"))
        rows = pq.read_table(self.bundle / "trajectories.parquet", columns=["episode_id", "step_ms"]).to_pylist()
        summary = summarize(episodes, rows, {"run_id": self.run_id, **dict(extra or {})})
        (self.bundle / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return summary

    def __enter__(self) -> "TrajectoryWriter":
        return self

    def __exit__(self, *exc: Any) -> None:
        if not self.closed:
            self.close()


def read_bundle(bundle: Path | str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The bundle's episodes and rows, each checked against the schema: what a test or a lab runs before training."""
    import pyarrow.parquet as pq

    bundle = Path(bundle)
    schema = load_schema()
    episodes = json_lines((bundle / "episodes.jsonl").read_text(encoding="utf-8"))
    table = pq.read_table(bundle / "trajectories.parquet")
    if not table.schema.equals(arrow_schema(schema), check_metadata=False):
        raise ValueError("trajectories.parquet's schema is not schemas/trajectory_v1.json's")
    rows = table.to_pylist()
    for r in rows:
        errs = validate(r, schema)
        if errs:
            raise ValueError(f"row {r.get('episode_id')}/{r.get('step_idx')}: " + "; ".join(errs))
    for e in episodes:
        errs = validate(e, schema["$defs"]["episode"])
        if errs:
            raise ValueError(f"episode {e.get('episode_id')}: " + "; ".join(errs))
    return episodes, rows

