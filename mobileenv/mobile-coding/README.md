# mobile-coding

Ten verifiable mobile coding tasks for RL environments: four in Swift, graded on an iOS Simulator; three in Kotlin,
graded by Gradle's unit tests; and three in React Native's TypeScript layer, graded for iOS and for Android. Nine are
changes that were merged into an Apache-2.0 repository (six bug fixes, and three small features in 08 to 10), pinned
to the commit before; 06 was written for this suite on one of those repositories. The hidden tests fail before the fix
and pass with it. Each task is a manifest, a prompt and two patches, and `mobileenv/verifier.py` grades it with no
model in the loop.

The task files are Apache-2.0 ([LICENSE](LICENSE)). The tests and fixes in each task's patches are based on the repository
it names, under that repository's licence, recorded in its `task.yaml`.

| Task | Platforms | Repository | Graded by | fail_to_pass / pass_to_pass |
|---|---|---|---|---|
| 01-ios-swift-markdown-html-escaping | ios | swiftlang/swift-markdown | XCTest (xcresult) | 1 / 5 |
| 02-ios-swift-algorithms-chunked-by-consecutive | ios | apple/swift-algorithms | XCTest (xcresult) | 1 / 9 |
| 03-ios-swift-numerics-hyperbolic-overflow-signs | ios | apple/swift-numerics | XCTest (xcresult) | 1 / 7 |
| 04-ios-swift-collections-rope-shared-leaf-distance | ios | apple/swift-collections | XCTest (xcresult) | 2 / 10 |
| 05-android-nowinandroid-search-blank-query | android | android/nowinandroid | JUnit (Gradle) | 3 / 6 |
| 06-android-architecture-samples-clear-completed-none | android | android/architecture-samples | JUnit (Gradle) | 2 / 6 |
| 07-android-nowinandroid-search-no-loading-flicker | android | android/nowinandroid | JUnit (Gradle) | 2 / 5 |
| 08-rn-notifee-android-alarm-permission-settings | ios, android | invertase/notifee | Jest | 5 / 7 |
| 09-rn-notifee-trigger-alarm-type | ios, android | invertase/notifee | Jest | 6 / 7 |
| 10-rn-notifee-ios-foreground-banner-list | ios, android | invertase/notifee | Jest | 5 / 7 |

## A task

```
tasks/<id>/task.yaml            draftvm.rl.task.v1: the repository and commit, the test ids, the commands per platform
tasks/<id>/prompt.md            what the policy reads: the behaviour to change, never the hidden tests
tasks/<id>/eval_tests.patch     the hidden tests, applied after the candidate's patch; touches tests only
tasks/<id>/gold_solution.patch  the reference fix; touches no test and no build or test configuration
```

`task.yaml`'s commands take placeholders: `{workdir}`, `{platform}`, `{destination}` (the iOS Simulator),
`{derived_data}` and `{report}`. They run as an argument list, never through a shell.

## Quickstart

The grader is `verifier.py`, one folder up; from there, with Python 3.11 or newer and `pip install -r
requirements.txt`, and the platform's toolchain on the host (Xcode for iOS, a JDK and the Android SDK for Android,
Node 22 or 24 with Corepack for React Native):

```sh
python3 verifier.py check-tasks mobile-coding/tasks          # every manifest, offline
python3 verifier.py verify --task 09-rn-notifee-trigger-alarm-type \
  --platform android --patch base                                     # 0.0: the commit before the fix
python3 verifier.py verify --task 09-rn-notifee-trigger-alarm-type \
  --platform android --patch gold                                     # 1.0: the reference fix
python3 openenv_server.py   # the tasks served over HTTP, on loopback
```

`verify` takes a patch file in place of `base` or `gold`, and prints the verdict as JSON; an iOS task also needs
`--ios-destination 'platform=iOS Simulator,id=<udid>'`. `run_task_sweep.py` runs base and gold on
every task and platform and exports the episodes. A Kotlin task needs `--env JAVA_HOME=<a JDK 21>` and
`--env ANDROID_HOME=<the Android SDK>` on every command here, the server's included.

## What each platform's grade means

- **iOS (01 to 04).** Swift packages built and tested by `xcodebuild` for an iOS Simulator destination, read from the
  result bundle (`xcresulttool`). They prove a Swift change on the iOS toolchain and runtime, not an app's screens: no
  task here has an app, and the grader checks no screen yet.
- **Android (05 to 07).** Kotlin view models graded by Gradle's JVM unit tests (JUnit XML); they need no emulator. A
  check on a device (instrumentation, UI Automator, logcat) needs an Android emulator or device, which no task here
  uses. The Android Gradle plugin downloads the SDK platforms and build tools it lacks on the first build (android-34,
  android-35 and build-tools 34.0.0, 443 MB): install them with `sdkmanager` when the host is set up, so a prepare
  never depends on the network.
- **React Native (08 to 10).** The TypeScript layer graded by the library's Jest suite. The verifier sets
  `DRAFTVM_PLATFORM` to `ios` or `android` for each run, and the hidden tests read it to set `Platform.OS` (they refuse
  to run without it), so each platform's run takes that platform's code paths; 08 has a test whose expectation differs
  between the two. Each run has a working copy of its own. A native build of the library is not part of the grade, and
  neither run needs a Simulator or an emulator.

## Adding a task

Take a merged fix from an Apache-2.0 repository whose tests can tell the fix from the code before it. Pin the parent
commit, split the change into the tests (`eval_tests.patch`) and the rest (`gold_solution.patch`), write the prompt as
an issue would (the behaviour, the files, never the tests' names), and list each test the fix makes pass as
`fail_to_pass` and the neighbours that must keep passing as `pass_to_pass`. Add the canary to the tests: one that
calls the code the fix changes, then fails, named `test@Canary@` (Swift), `@canary@` (Kotlin) or `'@canary words@'`
(Jest), and listed under `canary` by that name; the verifier names it for each episode, and the word canary appears
nowhere else in the tests. Then `check-tasks`, and a sweep:
`--patch base` must give 0.0 and `--patch gold` 1.0 on every platform the task declares, twice.
