import Constants, { ExecutionEnvironment } from "expo-constants";
import { AppState, Platform } from "react-native";
import type { Incident } from "./messages";
import { native } from "./nativeAlarm";

const ALARM_CHANNEL = "seizure-alarm";
const LOST_CHANNEL = "device-lost";
const ALARM_ID = "seizure-alarm";
const LOST_ID = "device-lost";
const VIBRATION = [0, 700, 500, 700, 500, 700];

const supported = Platform.OS === "android" && Constants.executionEnvironment !== ExecutionEnvironment.StoreClient;

type Notifications = typeof import("expo-notifications");
type Service = typeof import("react-native-background-actions").default;

let notif: Notifications | undefined;
let service: Service | undefined;
let release: (() => void) | undefined;

function load() {
  if (!supported) return false;
  try {
    notif ??= require("expo-notifications");
    service ??= require("react-native-background-actions").default;
    return true;
  } catch (e) {
    console.log("[background] native modules unavailable", e);
    return false;
  }
}

export const isBackgrounded = () => AppState.currentState !== "active";

export function isScreenOn(): boolean {
  try {
    return native?.isInteractive() ?? true;
  } catch {
    return true;
  }
}

export const needsNotification = () => isBackgrounded() || !isScreenOn();

async function setupChannels(n: Notifications) {
  const base = {
    importance: n.AndroidImportance.MAX,
    lockscreenVisibility: n.AndroidNotificationVisibility.PUBLIC,
    vibrationPattern: VIBRATION,
    enableVibrate: true,
    audioAttributes: { usage: n.AndroidAudioUsage.ALARM, contentType: n.AndroidAudioContentType.SONIFICATION },
  };
  await n.setNotificationChannelAsync(ALARM_CHANNEL, { ...base, name: "Seizure alarms", sound: "alarm.wav" });
  await n.setNotificationChannelAsync(LOST_CHANNEL, {
    ...base,
    name: "Device connection lost",
    sound: "device_lost.wav",
    vibrationPattern: [0, 200, 150, 200, 150, 200],
  });
}

export async function startListening(): Promise<void> {
  if (!load() || !notif || !service) return;
  try {
    const perm = await notif.getPermissionsAsync();
    if (!perm.granted && perm.canAskAgain) await notif.requestPermissionsAsync();
    await setupChannels(notif);
    if (service.isRunning()) return;
    await service.start(
      () => new Promise<void>((resolve) => (release = resolve)),
      {
        taskName: "SeizureAlarmListener",
        taskTitle: "Listening for seizure alarms",
        taskDesc: "Keep this notification to receive alarms while the screen is off.",
        taskIcon: { name: "notification_icon", type: "drawable" },
        color: "#D64545",
        linkingURI: "seizureapp://caregiver",
        foregroundServiceType: ["specialUse"],
      },
    );
  } catch (e) {
    console.log("[background] start failed", e);
  }
}

export async function stopListening(): Promise<void> {
  if (!supported || !service) return;
  try {
    release?.();
    release = undefined;
    labelHold = false;
    await service.stop();
    cancelAlarm();
    cancelDeviceLost();
  } catch (e) {
    console.log("[background] stop failed", e);
  }
}

let ringing = false;
let posted: { title: string; body: string } | undefined;
const ALARM_TEXT = (inc: Incident) => ({ title: "Possible seizure", body: `Patient ${inc.pid}. Tap to open and acknowledge.` });

function post(tag: string, channelId: string, title: string, body: string, insistent: boolean, silent: boolean): boolean {
  if (!load() || !native) return false;
  try {
    return native.post(tag, channelId, title, body, insistent, silent);
  } catch (e) {
    console.log("[background] notify failed", e);
    return false;
  }
}

let labelHold = false;

export function holdAlarmWindow(on: boolean): void {
  labelHold = on;
}

export function releaseAlarmWindow(): void {
  if (!labelHold) return;
  labelHold = false;
  try {
    native?.setAlarmWindow(false);
  } catch {}
}

export function notifyAlarm(inc: Incident): void {
  labelHold = false;
  const t = ALARM_TEXT(inc);
  try {
    native?.setAlarmWindow(true);
    native?.raiseAlarmVolume();
    if (!isScreenOn()) native?.wakeScreen();
  } catch {}
  posted = post(ALARM_ID, ALARM_CHANNEL, t.title, t.body, true, ringing) ? t : undefined;
}

export function setAlarmRinging(on: boolean): void {
  ringing = on;
  try {
    if (on) native?.raiseAlarmVolume();
    else native?.restoreAlarmVolume();
  } catch {}
  if (on && posted) post(ALARM_ID, ALARM_CHANNEL, posted.title, posted.body, false, true);
}

export const notifyDeviceLost = (inc: Incident) =>
  void post(LOST_ID, LOST_CHANNEL, "Device connection lost", `Patient ${inc.pid}: the patch is not responding.`, false, false);

export function cancelAlarm(): void {
  posted = undefined;
  try {
    if (!labelHold) native?.setAlarmWindow(false);
    native?.cancel(ALARM_ID);
    native?.restoreAlarmVolume();
  } catch {}
}

export function cancelDeviceLost(): void {
  try {
    native?.cancel(LOST_ID);
  } catch {}
}
