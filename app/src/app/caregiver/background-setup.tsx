import { router } from "expo-router";
import { useEffect, useState } from "react";
import { AppState, ScrollView, Text } from "react-native";
import { SetupStatus, markSetupSeen, readStatus, setupAvailable } from "../../backgroundSetup";
import { native } from "../../nativeAlarm";
import { C } from "../../theme";
import { Button } from "../../ui";

export default function BackgroundSetup() {
  const [st, setSt] = useState<SetupStatus>(readStatus);
  useEffect(() => {
    markSetupSeen();
    const sub = AppState.addEventListener("change", (s) => s === "active" && setSt(readStatus()));
    return () => sub.remove();
  }, []);
  const ok = (v: boolean) => (v ? "done" : "not set");
  const body = { color: C.ink, fontSize: 16, lineHeight: 23 } as const;
  return (
    <ScrollView contentContainerStyle={{ padding: 20, gap: 12 }}>
      <Text style={{ color: C.ink, fontSize: 22, fontWeight: "800" }}>Background alarm setup</Text>
      <Text style={body}>
        To receive alarms while the screen is off, the phone must not stop this app in the background. Please set:
      </Text>
      <Text style={body}>{"•"} Battery: No restrictions</Text>
      <Text style={body}>
        {"•"} On some brands (Honor, Huawei, Xiaomi, Samsung): App launch: Manage manually, with all toggles on
      </Text>
      <Text style={body}>{"•"} Allow full-screen notifications so the alarm opens over the lock screen</Text>
      {setupAvailable() ? (
        <>
          <Text style={{ color: C.muted, fontSize: 14 }}>
            Battery optimization exemption: {ok(st.batteryExempt)}
            {"\n"}Full-screen alarm: {ok(st.fullScreen)}
          </Text>
          <Button title="Allow background activity" onPress={() => native?.requestIgnoreBatteryOptimizations()} />
          {!st.fullScreen && <Button title="Allow full-screen alarm" secondary onPress={() => native?.openFullScreenIntentSettings()} />}
          <Button title="Open app settings" secondary onPress={() => native?.openAppSettings()} />
        </>
      ) : (
        <Text style={{ color: C.muted, fontSize: 14 }}>Available only in the installed Android app.</Text>
      )}
      <Button title="Close" secondary onPress={() => (router.canGoBack() ? router.back() : router.replace("/caregiver"))} />
    </ScrollView>
  );
}
