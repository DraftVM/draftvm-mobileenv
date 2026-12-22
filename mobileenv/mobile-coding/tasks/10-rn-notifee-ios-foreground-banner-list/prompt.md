# Add `banner` and `list` to iOS foreground presentation options

This repository is Notifee, a React Native notifications library (TypeScript package `packages/react-native/src`).
iOS 14 deprecated the `alert` foreground presentation option in favour of `banner` (show the notification as a
banner) and `list` (show it in Notification Center). Notifee does not support them yet.

1. In `types/NotificationIOS.ts`, add optional `banner?: boolean` and `list?: boolean` to
   `IOSForegroundPresentationOptions`, and note in `alert`'s doc comment that it is deprecated since iOS 14.
2. In `validators/validateIOSNotification.ts`:
   - the default `foregroundPresentationOptions` becomes
     `{ alert: true, badge: true, sound: true, banner: true, list: true }` (so `validateIOSNotification()` with no
     argument, and the `ios` block `validateNotification` returns on iOS, include `banner` and `list`);
   - explicit boolean `banner` and `list` values are copied into the result, like `alert`, `badge` and `sound`;
   - a non-boolean `banner` throws `"'notification.ios.foregroundPresentationOptions.banner' expected a boolean value."`,
     and a non-boolean `list` throws the same message with `list`.

The other options and validations stay as they are.
