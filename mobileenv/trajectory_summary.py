"""summary.json's numbers: per platform and per platform and kind, reset and compile-and-verify percentiles,
rollouts per hour per host, the infrastructure error rate and the determinism rate.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

from mobile_types import PLATFORMS
from trajectory_schema import SCHEMA_VERSION

SUMMARY_VERSION = "draftvm.rl.summary.v1"


# ---------------------------------------------------------------------------------------------------------------------
# Statistics


def percentile(values: Iterable[float], q: float) -> float | None:
    """The q-th percentile (0 to 100) by linear interpolation between closest ranks (numpy's default); None when empty."""
    xs = sorted(float(v) for v in values)
    if not xs:
        return None
    pos = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo), 3)


def _busy_ms(episodes: list[Mapping[str, Any]]) -> int:
    """The time the episodes ran: the union of their intervals, so slots running at once count once, and a gap no
    episode ran in (a task's prepare, another platform's episodes) counts not at all."""
    total, start, end = 0, None, None
    for s, e in sorted((x["started_at_ms"], x["ended_at_ms"]) for x in episodes):
        if end is None or s > end:
            total += 0 if end is None else end - start
            start, end = s, e
        else:
            end = max(end, e)
    return total + (0 if end is None else end - start)


def _metrics(episodes: list[Mapping[str, Any]], step_ms: list[float]) -> dict[str, Any]:
    n = len(episodes)
    good = [e for e in episodes if not e["infra_error"]]
    resets = [e["reset_ms"] for e in good if e.get("reset_ms") is not None]
    cv = [e["compile_verify_ms"] for e in good if e.get("compile_verify_ms") is not None]
    hits = [e["cache_hit"] for e in good if e.get("cache_hit") is not None]
    by_host: dict[str, list[Mapping[str, Any]]] = {}
    for e in episodes:
        by_host.setdefault(e["host_id"], []).append(e)
    rates = []
    for eps in by_host.values():
        busy_h = _busy_ms(eps) / 3_600_000
        if busy_h > 0:  # the scored episodes a trainer gets; an infrastructure one still spent the host's time
            rates.append(sum(1 for e in eps if not e["infra_error"]) / busy_h)
    groups: dict[str, set[float]] = {}
    counts: dict[str, int] = {}
    for e in good:
        groups.setdefault(e["replay_manifest_sha256"], set()).add(round(float(e["reward_total"]), 9))
        counts[e["replay_manifest_sha256"]] = counts.get(e["replay_manifest_sha256"], 0) + 1
    repeated = [k for k, c in counts.items() if c >= 2]
    return {
        "episodes": n,
        "reset_p50_ms": percentile(resets, 50),
        "reset_p95_ms": percentile(resets, 95),
        "compile_verify_p50_ms": percentile(cv, 50),
        "compile_verify_p95_ms": percentile(cv, 95),
        "step_p50_ms": percentile(step_ms, 50),
        "rollouts_per_hour_per_host": round(sum(rates) / len(rates), 2) if rates else None,
        "hosts": sorted(by_host),
        "infra_error_rate": round((n - len(good)) / n, 4) if n else None,
        "determinism_rate": round(sum(1 for k in repeated if len(groups[k]) == 1) / len(repeated), 4) if repeated else None,
        "determinism_groups": len(repeated),
        "reward_mean": round(sum(float(e["reward_total"]) for e in good) / len(good), 4) if good else None,
        "solved_rate": round(sum(1 for e in good if float(e["reward_total"]) == 1.0) / len(good), 4) if good else None,
        "cache_hit_rate": round(sum(hits) / len(hits), 4) if hits else None,
    }


def summarize(episodes: list[Mapping[str, Any]], rows: list[Mapping[str, Any]], extra: Mapping[str, Any] | None = None
              ) -> dict[str, Any]:
    """summary.json: the metrics overall, by platform (ios, android) and by platform and kind ("ios/coding").

    rollouts_per_hour_per_host is a host's scored episodes (infrastructure ones left out) over the time all of them
    ran (the union of their intervals: a task's prepare and the other platform's episodes are left out, slots in
    parallel count once), averaged over the hosts; determinism_rate is the share of replay manifests run twice or more
    whose rewards were all equal; infra_error_rate counts the platform's failures, which never score the policy.
    """
    step_ms: dict[str, list[float]] = {}
    for r in rows:
        if r.get("step_ms") is not None:
            step_ms.setdefault(r["episode_id"], []).append(float(r["step_ms"]))

    def metrics(eps: list[Mapping[str, Any]]) -> dict[str, Any]:
        good = {e["episode_id"] for e in eps if not e["infra_error"]}
        return _metrics(eps, [v for k in good for v in step_ms.get(k, [])])

    out: dict[str, Any] = {"schema": SUMMARY_VERSION, "trajectory_schema": SCHEMA_VERSION,
                           "overall": metrics(list(episodes)), "by_platform": {}, "by_platform_kind": {}}
    for p in PLATFORMS:
        out["by_platform"][p] = metrics([e for e in episodes if e["platform"] == p])
        for k in ("coding", "interactive"):
            eps = [e for e in episodes if e["platform"] == p and e["episode_kind"] == k]
            if eps:
                out["by_platform_kind"][f"{p}/{k}"] = metrics(eps)
    if extra:
        out.update(extra)
    return out
