# Expose Android's exact-alarm permission in Notifee's JavaScript API

This repository is Notifee, a React Native notifications library. Work in the TypeScript package
`packages/react-native/src`. Android 12 lets users revoke an app's permission to schedule exact alarms, which
trigger notifications need. Assume the native modules already provide what is described below; change only the
TypeScript layer.

1. In `types/NotificationAndroid.ts`, export an enum `AndroidNotificationSetting` with `NOT_SUPPORTED = -1`,
   `DISABLED = 0` and `ENABLED = 1`, and an interface `AndroidNotificationSettings { alarm: AndroidNotificationSetting }`.
2. Add `android: AndroidNotificationSettings` to the `NotificationSettings` interface (`types/Notification.ts`).
3. In the API module (`NotifeeApiModule.ts`), `getNotificationSettings()` and `requestPermission()` always resolve
   to `{ authorizationStatus, ios, android }`:
   - on Android, the native `getNotificationSettings()` result now carries `android`: pass it through, and keep
     filling `ios` with the existing default values;
   - on iOS, return the native result's `authorizationStatus` and `ios` unchanged and add
     `android: { alarm: AndroidNotificationSetting.ENABLED }`.
4. Add `openAlarmPermissionSettings(): Promise<void>` to the `Module` interface (`types/Module.ts`) and the API
   module: on Android it calls the native module's `openAlarmPermissionSettings()`; on iOS it resolves without calling
   native code.

The platform checks must use the package's existing `isAndroid` / `isIOS` helpers from `src/utils`, like the
surrounding methods do.
