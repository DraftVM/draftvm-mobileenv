# DraftVM MobileEnv

Reinforcement learning environments for mobile coding agents, on iOS and Android. An agent writes a patch, a real Xcode, Gradle or Jest build tests it, and the reward is a number from 0.0 to 1.0. No model decides the score.

[![CI](https://github.com/DraftVM/draftvm-mobileenv/actions/workflows/ci.yml/badge.svg)](https://github.com/DraftVM/draftvm-mobileenv/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

| What you get | Runs on |
|---|---|
| **10 coding tasks:** 4 in Swift, 3 in Kotlin, 3 in React Native. Nine are real fixes from open-source projects, one we wrote on top of one. All have hidden tests | your own Mac; the Kotlin and React Native ones also on Linux |
| **A grader** that builds the patch, runs the hidden tests and returns the reward | the same machine |
| **A reward server** that speaks OpenEnv's HTTP format, and an adapter for Prime Intellect `verifiers` | the same machine, called by your trainer |
| **A [Harbor](https://github.com/harbor-framework/harbor) plugin** for the same tasks | the same machine |
| **Dataset export** to Parquet and JSONL, which Hugging Face `datasets` loads | anywhere |
| **`MobileEnv`**, a client that taps, types and reads the screen of a live device | needs a [DraftVM](https://draftvm.com) account; iOS today |

Everything except `MobileEnv` works without an account.

## Grade your first patch

You need Python 3.11 or newer, git, and the tools the task uses: Node with Corepack for React Native, a JDK 21 and the Android SDK for Kotlin, Xcode for Swift.

```sh
git clone https://github.com/DraftVM/draftvm-mobileenv && cd draftvm-mobileenv/mobileenv
python3 -m venv ~/.mobileenv && . ~/.mobileenv/bin/activate
pip install --require-hashes -r requirements.txt

# the code before the fix: reward 0.0
python verifier.py verify --task 09-rn-notifee-trigger-alarm-type --platform android --patch base --work-root ~/rl-work.noindex
# the project's own fix: reward 1.0
python verifier.py verify --task 09-rn-notifee-trigger-alarm-type --platform android --patch gold --work-root ~/rl-work.noindex
```

Give `--patch` a file to grade your agent's diff. The first run of a task downloads and builds the project, so it is slower than the ones after it.

For a Swift task, add a Simulator: `--ios-destination 'platform=iOS Simulator,id=<udid>'`. `xcrun simctl list devices` prints the ids. For a Kotlin task, add `--env JAVA_HOME=<your JDK 21> --env ANDROID_HOME=<your Android SDK>`.

[All ten tasks, and how to add one](mobileenv/mobile-coding/README.md)

## Use it from a trainer

**OpenEnv.** Start the reward server on the machine that builds:

```sh
python openenv_server.py --port 8000 --platform android --work-root ~/rl-work.noindex \
  --env JAVA_HOME="$JAVA_HOME" --env ANDROID_HOME="$ANDROID_HOME"
```

That serves the Kotlin and React Native tasks. To serve the Swift ones too, leave out `--platform` and add `--ios-destination`, as above.

`POST /reset` returns a task's prompt. `POST /step` takes `{"episode_id": ..., "action": {"type": "submit_patch", "patch": "<git diff>"}}` and returns the reward. It listens on this machine only. If your trainer runs elsewhere, use an ssh tunnel, or set `OPENENV_TOKEN` and put an https proxy in front.

**Prime Intellect `verifiers`.** Point `DRAFTVM_RL_VERIFY_URL` at that server and use `MobileCodingTaskset` from `verifiers_adapter.py`. [configs/prime_mobile_env.toml](mobileenv/configs/prime_mobile_env.toml) is a ready config.

**Harbor.** See [harbor_draftvm](mobileenv/harbor_draftvm/README.md).

When the machine fails and not the patch, the result says `infra_error`. Drop that episode: its 0.0 says nothing about the model.

## Export a dataset

```sh
python run_task_sweep.py --out ~/rl-bundles/run-1 --platform android --repeats 2 --work-root ~/rl-work.noindex \
  --env JAVA_HOME="$JAVA_HOME" --env ANDROID_HOME="$ANDROID_HOME"
```

This grades each task before and after its fix, checks that the rewards are 0.0 and 1.0, and writes `trajectories.parquet`, `episodes.jsonl` and `summary.json`. The columns are in [trajectory_v1.json](mobileenv/schemas/trajectory_v1.json).

## MobileEnv: drive a live device

```python
from mobile_env import MobileEnv

env = MobileEnv("ios", device={"type": "iPhone 17 Pro", "runtime": "iOS 26.5"},
                app_sha256="<your uploaded app>", launch={"bundleId": "com.example"},
                assertions=[{"id": "welcome", "present": True}])
obs, info = await env.reset()       # a screenshot and the accessibility tree
r = await env.step({"action": "tap", "args": {"x": 540, "y": 1180}})
r.reward, r.terminated, r.truncated, r.info
env.takeover_url()                  # a page where a person can watch or take over
await env.close()
```

- **Reward:** the share of your accessibility checks that hold on the screen. A crashed app scores 0.0.
- **Actions:** `tap`, `swipe`, `type`, `key`, `button`, `open_url`, `launch`, `terminate`, `wait`, `set_text`, `scroll_to`. Points are pixels of the last screenshot.
- **Results:** Gymnasium's five values. It is not a `gymnasium.Env` subclass.
- **Access:** set `DRAFTVM_API_URL` and `DRAFTVM_API_TOKEN`. To get them, [write to us](mailto:hello@draftvm.com?subject=MobileEnv). Android devices are not available through the API yet.

For RL, the devices run on Macs you own. We help you set that up.

## Run it at scale with DraftVM

One machine is enough to try the tasks. A training run needs many graders side by side, and your own private tasks.

- **Android and React Native:** we plan to host the grader for you on Linux machines used only by you. It isn't available yet. The `verifiers` adapter already sends patches to a web address, so moving to it would mean changing `DRAFTVM_RL_VERIFY_URL`.
- **iOS:** we set DraftVM up on your own Macs, with live simulators your agent can control and you can watch.

[Write to us](mailto:hello@draftvm.com?subject=MobileEnv%20at%20scale) for early access.

## What we measured

On 17 December 2026 we graded every task on an M1 Mac mini with 16 GB, before and after its fix: 78 episodes, all 78 with the expected reward, and the same patch always got the same reward.

| Tasks | Graded an hour, one at a time |
|---|---|
| Swift, on the iOS Simulator | about 68 |
| Kotlin | about 386 |
| React Native | about 363 |

This checks the tasks and the grader. We have not trained a model with them yet.

## Security: read this before you train

**The grader is not a sandbox.** A patch is code, and it runs as the user who started the grader.

- Run it as a separate user with no credentials, on a machine you use only for this.
- A model that looks for shortcuts can find some. The reference fix and the hidden tests are files on the same machine, and a patch can tamper with later grades. The grader blocks the simple tricks: editing tests, writing a fake report, making every test pass.
- Delete the work folder between training runs.
- A React Native patch that kills its own test process can hold the grader until the task's 30-minute limit.

The hidden tests and fixes are public in this repository, so do not use these ten tasks alone as a held-out benchmark.

To report a security problem, see [SECURITY.md](SECURITY.md).

## License

[Apache-2.0](LICENSE). Each task's tests and fix are based on the project it names, under that project's licence, recorded in its `task.yaml`. We are not affiliated with those projects, or with Harbor, OpenEnv, Prime Intellect or Hugging Face.
