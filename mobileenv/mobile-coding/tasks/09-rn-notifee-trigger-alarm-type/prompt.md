# Let timestamp triggers choose the Android AlarmManager method

This repository is Notifee, a React Native notifications library (TypeScript package `packages/react-native/src`).
A `TimestampTrigger` accepts `alarmManager?: boolean | TimestampTriggerAlarmManager`, where
`TimestampTriggerAlarmManager` today only has `allowWhileIdle?: boolean`. Let apps pick the AlarmManager method.

1. In `types/Trigger.ts`, export an enum `AlarmType` with these members, in this order (numeric values 0 to 4):
   `SET`, `SET_AND_ALLOW_WHILE_IDLE`, `SET_EXACT`, `SET_EXACT_AND_ALLOW_WHILE_IDLE`, `SET_ALARM_CLOCK`. Add an
   optional `type?: AlarmType` to `TimestampTriggerAlarmManager`, and mark `allowWhileIdle` as deprecated in its doc
   comment.
2. In `validators/validateTrigger.ts`, when `alarmManager` is `true` or an object, the validated trigger's
   `alarmManager` becomes an object with only a `type` key (no `allowWhileIdle` key any more):
   - default `AlarmType.SET_EXACT`;
   - `allowWhileIdle: true` gives `AlarmType.SET_EXACT_AND_ALLOW_WHILE_IDLE`;
   - an explicit `type` takes precedence over `allowWhileIdle`;
   - a `type` that is not an `AlarmType` value throws an `Error` whose message contains `'alarmManager.type'`.
3. `alarmManager: false` or no `alarmManager` keeps today's behaviour (no `alarmManager` in the result).

Everything else `validateTrigger` does stays as it is.
