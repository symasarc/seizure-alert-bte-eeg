import { Stack, router, usePathname } from "expo-router";
import { useEffect, useRef } from "react";
import { cancelAlarm, cancelDeviceLost, needsNotification, notifyAlarm, notifyDeviceLost, startListening, stopListening } from "../../background";
import { Vibration } from "react-native";
import { shouldPromptSetup } from "../../backgroundSetup";
import { playDeviceLostSound } from "../../alarmSound";
import { shouldAlertDeviceLost } from "../../logic";
import { C } from "../../theme";
import { CaregiverProvider, useNow, useStore } from "../../store";

function AlarmWatcher() {
  const { alarm } = useStore();
  const path = usePathname();
  const pathRef = useRef(path);
  pathRef.current = path;
  const id = alarm?.id;
  useEffect(() => {
    if (id && pathRef.current !== "/caregiver/alarm") router.navigate("/caregiver/alarm");
    if (alarm && needsNotification()) notifyAlarm(alarm);
    if (!alarm) cancelAlarm();
  }, [id]);
  return null;
}

function BackgroundListener() {
  const { configured } = useStore();
  useEffect(() => {
    if (!configured) return;
    startListening();
    shouldPromptSetup().then((p) => p && router.push("/caregiver/background-setup"));
    return () => {
      stopListening();
    };
  }, [configured]);
  return null;
}

const LOST_PATTERN = [0, 200, 150, 200, 150, 200];

function DeviceLostAlerter() {
  const { alarm, lostAlert, rank } = useStore();
  const nowMs = useNow(5000);
  const last = useRef<{ id: string; ms: number } | undefined>(undefined);
  useEffect(() => {
    if (!lostAlert) {
      last.current = undefined;
      cancelDeviceLost();
      return;
    }
    if (alarm) return;
    const prev = last.current?.id === lostAlert.id ? last.current.ms : undefined;
    if (shouldAlertDeviceLost(lostAlert, false, prev, nowMs, rank)) {
      last.current = { id: lostAlert.id, ms: nowMs };
      Vibration.vibrate(LOST_PATTERN);
      playDeviceLostSound();
      if (needsNotification()) notifyDeviceLost(lostAlert);
    }
  }, [lostAlert?.id, lostAlert?.state, !!alarm, nowMs]);
  return null;
}

export default function CaregiverLayout() {
  return (
    <CaregiverProvider>
      <BackgroundListener />
      <AlarmWatcher />
      <DeviceLostAlerter />
      <Stack screenOptions={{ headerStyle: { backgroundColor: C.bg }, headerTintColor: C.ink, contentStyle: { backgroundColor: C.bg } }}>
        <Stack.Screen name="(tabs)" options={{ headerShown: false }} />
        <Stack.Screen name="alarm" options={{ headerShown: false, gestureEnabled: false, animation: "fade" }} />
        <Stack.Screen name="label" options={{ title: "Event label", headerBackVisible: false, gestureEnabled: false }} />
        <Stack.Screen name="missed" options={{ title: "Missed seizure" }} />
        <Stack.Screen name="settings" options={{ title: "Settings" }} />
        <Stack.Screen name="background-setup" options={{ title: "Background alarm setup" }} />
        <Stack.Screen name="live" options={{ title: "Connection test" }} />
      </Stack>
    </CaregiverProvider>
  );
}
