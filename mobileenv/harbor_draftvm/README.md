# harbor-draftvm

A [Harbor](https://github.com/harbor-framework/harbor) environment that runs a DraftVM coding task's trial on your own
Mac (iOS and Android tasks) or Linux host (Android tasks), in a copy-on-write slot of the repository instead of a
container. Xcode and the iOS Simulator do not run in a Linux container, so a task graded by `xcodebuild test` needs a
Mac. Harbor's own `use-computer` environment rents one, as a hosted sandbox; this one is for a Mac you have.

Harbor loads it from outside its own tree by its import path, `harbor_draftvm:DraftVMEnvironment`; Harbor itself is not
changed. Apache-2.0, the grader modules its wheel carries included (`pyproject.toml` lists them). It is for `harbor`
0.30.0, the version its contract was recorded from ([`tests/harbor_contract.json`](../tests/harbor_contract.json)).

## Run the ten mobile tasks

```bash
python3.13 -m venv venv && venv/bin/pip install ./mobileenv/harbor_draftvm   # Harbor needs Python 3.12 or newer
venv/bin/python mobileenv/export_harbor_tasks.py --out ~/harbor-tasks        # ten tasks, 13 folders: one a platform

cat > host.yaml <<'YAML'
environment:
  kwargs:
    ios_destination: platform=iOS Simulator,id=<udid>
  env:
    DEVELOPER_DIR: /Applications/Xcode.app/Contents/Developer
    JAVA_HOME: <a JDK 21>
    ANDROID_HOME: <the Android SDK>
YAML
venv/bin/harbor run -p ~/harbor-tasks -a oracle -e harbor_draftvm:DraftVMEnvironment -c host.yaml -n 1
```

`-a oracle` applies each task's reference fix and scores 1.0; `-a nop` changes nothing and scores 0.0. Run both before
any agent: they check the host. Harbor sends usage events unless `HARBOR_TELEMETRY=0` is set.

`host.yaml` is a Harbor job file holding what is this host's alone. A `kwargs` entry can be `--ek NAME=VALUE` on the
command line instead; `harbor run` has no flag for `env`.

| In `host.yaml` | What it is |
|---|---|
| `kwargs.work_root` | where the mirrors and slots are kept; the default is `~/.cache/draftvm-harbor.noindex`. The path may hold letters, digits and `./@+_-` only |
| `kwargs.ios_destination` | `xcodebuild`'s `-destination` for the iOS tasks; needed for them |
| `kwargs.ios_runtime` | the Simulator runtime's name: another one prepares the slots again |
| `env` | variables for every command, the grade's included: `DEVELOPER_DIR`, `JAVA_HOME`, `ANDROID_HOME`, `GRADLE_USER_HOME`, and `GIT_CONFIG_GLOBAL` when git needs your proxy's settings (a grade's git reads no user configuration otherwise). Of your shell's own variables only `PATH`, `HOME` and the rest of `ENV_ALLOW` ([`workspace.py`](../workspace.py)) reach one |

The first trial of a task clones its repository and builds it once; each later trial starts from a copy-on-write copy of
that base. `--force-build` prepares it again. Trials of one task at the same time take a slot each.

## What a trial does

1. **Start:** the trial takes the task's lowest free slot and gets a fresh copy of its prepared base: the pinned commit
   only, with no later history of the repository in it.
2. **The agent** works in that copy. Harbor's container paths (`/tests`, `/logs`, `/solution`, `/tmp` and the rest of
   `paths.py`'s list) stand for folders of this trial's own, in commands and in transfers.
3. **The grade:** `tests/test.sh` takes the copy's change since the trial began (the pinned commit and what its setup
   and build wrote), committed or not, and hands it to [`verifier.py`](../verifier.py). That applies the change to a
   clean copy, refuses one outside the task's `allow_paths`, adds the hidden tests with a random canary in them, builds,
   tests and scores.
4. **The reward** goes to `/logs/verifier/reward.json` and `reward.txt`, with `verdict.json` and `grade.log` beside
   them. When the host failed and not the candidate (`infra_error`), neither reward file is written and Harbor records
   the trial as an error, so a failed Simulator never teaches a model that its fix was wrong. `verdict.json` then says
   `infra_error`; an error without one can be the agent's own (Security, below). The mean Harbor prints counts an error
   as 0: take it over the trials that have a reward.

## Security

**Run it as a user of its own, on a Mac or Linux host you dedicate to it, with no credentials on it.** A slot is a
folder, not a sandbox: until each slot has an OS user of its own,
every command of the agent runs as the user who ran `harbor`, with that user's files, keychain and network.

- Such a user has no SSH keys, cloud or registry logins, browser profiles or signing identities, and is no
  administrator. A value in the file's `env` reaches the candidate's code too, so no key goes there.
- The agent can read what that user can: the exported folder holds each task's hidden tests and reference fix, and so
  does the work root's mirror. A training run on this environment relies on the model not looking for them on the host.
  The same holds for the slot's prepared base, which the agent could change under the grade.
- As in any environment that a Harbor verifier shares with its agent, a process the agent leaves running can rewrite
  `reward.json` after the grade and before Harbor reads it. An agent can also delete its slot's lock files, and with two
  trials of one task at once (`-k` with `-n`) be graded on the other's change. A training run on this environment relies
  on the model doing neither.
- An agent can turn its own 0.0 into a trial error: a folder named `reward.txt` does it in any environment, a lock on a
  folder inside its own does it here, and so does a read-only disk image mounted on one, which can fail later trials of
  its task too until you unmount it. A change above its folders can read as the host's failure, and reach or stop any
  task's trials, until you delete `<work_root>/harbor` and what it left above that, such as a version manager's
  `.java-version`. So count an agent's errors, not only its rewards.
- What is confined is the plugin itself. Each upload, download and delete stays in the trial's own folders: a path that
  goes up or elsewhere is refused, no link is followed, an agent's links and special files are left out of a download,
  and one transfer is at most 2 GiB and 100,000 files (`paths.py`).
- `user=` is not supported: a command asked to run as another user than yours, or root, is refused, and root is you.

## Limits

- Only the folders `export_harbor_tasks.py` writes run here. Any other Harbor task is refused at its start.
- Only Harbor's `oracle` and `nop` agents have been run here. An installed agent's setup script runs on the host itself.
- The agent's change is every difference from the prepared base that git can list and does not ignore, so a right fix
  scores 0.0 for a file outside the task's `allow_paths` that a build left (`.kotlin/`, from a Gradle build cut off
  midway) or that `git clean -fd` took away (one the setup wrote).
- Files a command makes with `mktemp` go to your own temporary folder and stay there after the trial; those it
  names under `/tmp` are the trial's and go with it.
- Container paths are replaced in the text of a command, in a here-document of it too, and not inside a script the
  command runs, nor in the `env` you configure for an agent. `--mounts` does nothing here.
- What a command leaves running in its process group ends with it. A process that starts a session of its own does not:
  Gradle's daemon stays to keep the next build warm, and so would one the agent detached. Stop the daemons with
  `./gradlew --stop` when a run is over. A process that still holds what the trial's commands had open (an agent whose
  Harbor was killed) keeps its slot until it ends, and the next trial takes another, whose first start is a cold one. A
  Harbor you stop waits for its trials' commands to end, up to 30 s: a second Ctrl-C does not shorten that.
- iOS trials at the same time share the one Simulator of `ios_destination`. Their grades take turns on it, and the wait
  counts toward the verifier's timeout: raise `--verifier-timeout-multiplier` with `-n`. An agent's own `xcodebuild
  test` takes no turn, nor does a sweep or a reward server ([README](../../README.md)) on that Simulator, and two
  test runs on one device fail each other: with an agent that tests, run iOS tasks at `-n 1` on a Simulator of their own.
- No network policy, and no CPU, memory, disk or GPU limits: a task that asks for one is refused by Harbor, or gets the
  whole host.
- `--no-delete` keeps a trial's folders until the slot's next trial.

Not on PyPI yet: install it from this repository, as above.
