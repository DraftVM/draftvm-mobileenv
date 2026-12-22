"""The task suite's proof and its numbers: every task's base must score 0.0 and its reference patch 1.0 on each
declared platform, repeated, and the episodes are exported as a draftvm.rl.trajectory.v1 bundle with summary.json.

    python3 run_task_sweep.py --out ~/rl-bundles/sweep-1 --work-root ~/rl-work --host-id mac-mini \\
        --platform ios --ios-destination 'platform=iOS Simulator,id=<udid>' --ios-runtime 'iOS 27.0' \\
        --env DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer --repeats 2 --throughput 3

Per task and platform: the slot's base is prepared once (clone, setup, build at the pinned commit: timed apart, never
counted as a reset), then `--repeats` rounds of base and gold, then `--throughput` more gold episodes back to back. Each
episode is reset from the prepared base, verified and recorded. validation.json lists each expectation and whether it
held; the exit status is 1 when any did not, or an episode failed on the platform's side.

`--interactive N` adds N interactive episodes on a DraftVM device through MobileEnv (`--api-device`): reset, a fixed
scripted sequence of steps, recorded step by step, to measure the device's reset and step time beside the coding
loop's.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import verifier as vf
from trajectory_exporter import TrajectoryWriter, canonical_json, redact, stop_on_sigterm, store_for
from mobile_env import MobileEnv


def log(msg: str) -> None:
    sys.stderr.write(time.strftime("%H:%M:%S ") + msg + "\n")
    sys.stderr.flush()


def sweep_coding(tasks: list[vf.Task], platforms: list[str] | None, host: vf.HostConfig, writer: TrajectoryWriter,
                 repeats: int, throughput: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validation rows (one per expectation) and the prepare times, the episodes written to writer."""
    checks: list[dict[str, Any]] = []
    prepares: list[dict[str, Any]] = []
    for task in tasks:
        for platform in task.platforms:
            if platforms and platform not in platforms:
                continue
            ws = vf.Workspace(task, platform, host)
            try:
                with ws.locked():  # a server on the same work root may be grading on this slot
                    prep = ws.prepare(log)
            except vf.InfraError as e:
                log(f"{task.id}/{platform}: prepare failed: {e}")
                checks.append({"task_id": task.id, "platform": platform, "policy": "prepare", "expected": None,
                               "reward": None, "ok": False, "reason": redact(str(e))})  # it names the slot's folder
                continue
            prepares.append({"task_id": task.id, "platform": platform, **prep})
            plan = [p for _ in range(repeats) for p in ("base", "gold")] + ["gold"] * throughput
            for i, policy in enumerate(plan):
                patch = task.gold_patch if policy == "gold" else ""
                t0 = writer.now_ms()
                res = vf.verify_coding_episode(task, platform, patch, host, workspace=ws, log=log)
                vf.record_coding_episode(writer, task, platform, patch, res, host, policy=policy, seed=0, started_at_ms=t0)
                expected = 1.0 if policy == "gold" else 0.0
                ok = res.reward == expected and not res.infra_error
                log(f"{task.id}/{platform} #{i + 1} {policy}: reward {res.reward} ({res.reason}); reset "
                    f"{res.reset_ms or 0:.0f} ms, build {res.compile_ms or 0:.0f} ms, tests {res.test_ms or 0:.0f} ms"
                    f"{'' if ok else '  <-- NOT ' + str(expected)}")
                checks.append({"task_id": task.id, "platform": platform, "policy": policy, "expected": expected,
                               "reward": res.reward, "ok": ok, "reason": res.reason, "tests": res.tests,
                               "infra_error": res.infra_error})
    return checks, prepares


SCRIPT = [  # a fixed, app-agnostic sequence: points as shares of the screen, made pixels at each step
    ("swipe", {"from": (0.5, 0.75), "to": (0.5, 0.35), "durationMs": 300}),
    ("tap", {"at": (0.5, 0.5)}),
    ("swipe", {"from": (0.5, 0.35), "to": (0.5, 0.75), "durationMs": 300}),
    ("wait", {"ms": 200}),
]


def scripted_action(i: int, width: int, height: int) -> dict[str, Any]:
    name, a = SCRIPT[i % len(SCRIPT)]

    def px(p: tuple[float, float]) -> dict[str, int]:
        return {"x": round(p[0] * width), "y": round(p[1] * height)}

    if name == "tap":
        return {"action": "tap", "args": px(a["at"])}
    if name == "swipe":
        return {"action": "swipe", "args": {"from": px(a["from"]), "to": px(a["to"]), "durationMs": a["durationMs"]}}
    return {"action": name, "args": dict(a)}


async def sweep_interactive(env: Any, writer: TrajectoryWriter, episodes: int, steps: int, task_id: str,
                            device: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    try:
        for n in range(episodes):
            ep = writer.begin_episode(task_id=task_id, platform=env.platform, episode_kind="interactive",
                                      policy="scripted", seed=n)
            try:
                obs, info = await env.reset(seed=n)
            except Exception as e:  # the platform failed: an infra episode, recorded, never a reward
                ep.add_step(action_type="reset", action_payload={}, reward_total=0.0,
                            reward_components={"error": redact(str(e))[:200]}, terminated=False, truncated=True,
                            infra_error=True)
                out.append(ep.end(manifest={"device": device, "actions": []}))
                log(f"interactive #{n + 1}: reset failed: {e}")
                continue
            actions = []
            reset_ms = info["reset_ms"]
            for i in range(steps):
                action = scripted_action(i, obs.width, obs.height)
                actions.append(action)
                t0 = writer.now_ms()
                try:
                    r = await env.step(action)
                except Exception as e:
                    ep.add_step(action_type=action["action"], action_payload=action, reward_total=0.0,
                                reward_components={"error": redact(str(e))[:200]}, terminated=False, truncated=True,
                                infra_error=True, timestamp_ms=t0, reset_ms=reset_ms if i == 0 else None)
                    log(f"interactive #{n + 1} step {i + 1}: {e}")
                    break
                obs = r.observation
                ep.add_step(action_type=action["action"], action_payload=action, reward_total=r.reward,
                            reward_components={"ax": r.info["ax_assertions"], "crashed": r.info["crashed"]},
                            terminated=r.terminated, truncated=r.truncated or i == steps - 1, timestamp_ms=t0,
                            infra_error=r.info["infra_error"], screenshot=obs.screenshot, ax_tree=obs.tree,
                            ax_assertions=r.info["ax_assertions"], reset_ms=reset_ms if i == 0 else None,
                            step_ms=r.info["step_ms"])
                if r.terminated or r.truncated:
                    break
            out.append(ep.end(manifest={"device": device, "actions": actions}))
            log(f"interactive #{n + 1}: reset {reset_ms:.0f} ms ({info['reset_mode']}), {len(actions)} steps")
    finally:
        await env.close()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tasks-root", default=str(vf.TASKS_ROOT))
    ap.add_argument("--task", action="append", help="only these task ids")
    ap.add_argument("--platform", action="append", choices=vf.PLATFORMS, help="only these platforms")
    ap.add_argument("--repeats", type=int, default=2, help="rounds of base and gold per task and platform")
    ap.add_argument("--throughput", type=int, default=0, help="gold episodes after the rounds, back to back")
    ap.add_argument("--out", required=True, help="a new folder for the bundle")
    ap.add_argument("--artifacts", default="local", help="local, or s3://bucket/prefix")
    ap.add_argument("--interactive", type=int, default=0, help="interactive episodes on a device")
    ap.add_argument("--interactive-steps", type=int, default=8)
    ap.add_argument("--api-device", help='the device to ask DraftVM for, as JSON, e.g. {"type": "iPhone 17 Pro", "runtime": "iOS 26.5"}')
    ap.add_argument("--api-platform", choices=vf.PLATFORMS, default="ios")
    ap.add_argument("--bundle-id", help="the app each episode starts in")
    ap.add_argument("--app-sha256", default="", help="an uploaded app (POST /v1/assets) each new session installs")
    ap.add_argument("--reset-mode", choices=("recreate", "relaunch"),
                    help="what a reset after the first does (default recreate)")
    ap.add_argument("--skip-coding", action="store_true")
    vf.add_host_args(ap)
    a = ap.parse_args(argv)
    host = vf.host_from_args(a)
    tasks = vf.load_tasks(a.tasks_root)
    if a.task:
        tasks = [t for t in tasks if t.id in set(a.task)]
        missing = set(a.task) - {t.id for t in tasks}
        if missing:
            ap.error(f"unknown task ids {sorted(missing)}")
    if a.interactive and not a.api_device:
        ap.error("--interactive needs --api-device")
    out = Path(a.out).expanduser()
    stop_on_sigterm()
    writer = TrajectoryWriter(out, store_for(a.artifacts, out), host_id=host.host_id)
    started = time.time()
    checks: list[dict[str, Any]] = []
    prepares: list[dict[str, Any]] = []
    interactive: list[dict[str, Any]] = []
    try:
        if not a.skip_coding:
            checks, prepares = sweep_coding(tasks, a.platform, host, writer, a.repeats, a.throughput)
        if a.interactive:
            pin = json.loads(a.api_device)
            env = MobileEnv(a.api_platform, device=pin, app_sha256=a.app_sha256, reset_mode=a.reset_mode,
                            launch={"bundleId": a.bundle_id} if a.bundle_id else None)
            device = {"platform": a.api_platform, **pin}
            interactive = asyncio.run(sweep_interactive(env, writer, a.interactive, a.interactive_steps,
                                                        "interactive-scripted", device))
    except BaseException:  # Ctrl-C, SIGTERM, a bug: what ran is kept, in a bundle that loads
        writer.close({"interrupted": True, "host": {"host_id": host.host_id}})
        raise
    infra = any(e["infra_error"] for e in interactive)
    summary = writer.close({"host": {"host_id": host.host_id, "ios_runtime": host.ios_runtime},
                            "prepare": prepares, "wall_s": round(time.time() - started, 1),
                            "validation_ok": bool(checks or interactive) and all(c["ok"] for c in checks) and not infra})
    (out / "validation.json").write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    bad = [c for c in checks if not c["ok"]]
    log(f"bundle {out}: {summary['overall']['episodes']} episodes, {len(checks) - len(bad)}/{len(checks)} expectations "
        f"held; summary.json {canonical_json(summary['by_platform'])[:400]}")
    for c in bad:
        log(f"FAILED {c['task_id']}/{c['platform']} {c['policy']}: reward {c['reward']}, expected {c['expected']}: "
            f"{c['reason']}")
    if not checks and not interactive:
        log("nothing ran: no task matched the selection, and no interactive episode was asked for")
    return 1 if bad or infra or not (checks or interactive) else 0


if __name__ == "__main__":
    sys.exit(main())
