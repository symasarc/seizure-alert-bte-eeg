import { Tabs, router } from "expo-router";
import { useState } from "react";
import { Pressable, Text, View } from "react-native";
import { StatusPill } from "../../../components";
import { clock } from "../../../logic";
import { useStore } from "../../../store";
import { C } from "../../../theme";
import { useTopInset } from "../../../ui";

const SettingsButton = () => (
  <Pressable onPress={() => router.push("/caregiver/settings")} style={{ minHeight: 44, minWidth: 44, justifyContent: "center", paddingHorizontal: 12 }}>
    <Text style={{ color: C.accent, fontSize: 16, fontWeight: "600" }}>Settings</Text>
  </Pressable>
);

function DeviceBanner() {
  const { lostAlert, reconnectPid, ack, rank } = useStore();
  const top = useTopInset();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  if (!lostAlert && !reconnectPid) return null;
  if (!lostAlert) {
    return (
      <View style={{ backgroundColor: C.bannerOk, paddingTop: top + 10, paddingBottom: 10, paddingHorizontal: 16 }}>
        <Text style={{ color: "#fff", fontSize: 16, fontWeight: "700" }}>Device reconnected</Text>
      </View>
    );
  }
  const onAck = async () => {
    setBusy(true);
    setError("");
    try {
      await ack(lostAlert);
    } catch (e: any) {
      setError(e?.message ?? "Could not send");
    }
    setBusy(false);
  };
  return (
    <View style={{ backgroundColor: C.bannerWarn, paddingTop: top + 10, paddingBottom: 12, paddingHorizontal: 16, gap: 8 }}>
      <Text style={{ color: "#fff", fontSize: 18, fontWeight: "800" }}>Device disconnected</Text>
      <Text style={{ color: "#fff", fontSize: 14 }}>
        Patient {lostAlert.pid}: no signal from the patch. Lost at {clock(lostAlert.start_ts)}.
        {rank === 2
          ? " Caregiver 1 did not respond within 10 min."
          : lostAlert.state === "escalated"
            ? " Also forwarded to the next caregiver."
            : ""}
      </Text>
      {!!error && <Text style={{ color: "#fff", fontSize: 13 }}>{error}</Text>}
      <Pressable
        onPress={onAck}
        disabled={busy}
        style={{ backgroundColor: "#fff", minHeight: 48, borderRadius: 12, alignItems: "center", justifyContent: "center", opacity: busy ? 0.6 : 1 }}
      >
        <Text style={{ color: C.bannerWarn, fontSize: 17, fontWeight: "800" }}>Seen</Text>
      </Pressable>
    </View>
  );
}

export default function TabsLayout() {
  return (
    <View style={{ flex: 1 }}>
      <DeviceBanner />
      <TabsInner />
    </View>
  );
}

function TabsInner() {
  const hasBanner = !!useStore().lostAlert || !!useStore().reconnectPid;
  return (
    <Tabs
      screenOptions={{
        headerStatusBarHeight: hasBanner ? 0 : undefined,
        headerStyle: { backgroundColor: C.bg },
        headerShadowVisible: false,
        headerTintColor: C.ink,
        headerLeft: () => (
          <View style={{ flexDirection: "row", alignItems: "center", gap: 4, paddingLeft: 4 }}>
            <StatusPill />
          </View>
        ),
        headerRight: () => (
          <View style={{ paddingRight: 4 }}>
            <SettingsButton />
          </View>
        ),
        sceneStyle: { backgroundColor: C.bg },
        tabBarActiveTintColor: C.accent,
        tabBarInactiveTintColor: C.muted,
        tabBarStyle: { backgroundColor: C.card, borderTopColor: C.border, height: 60 },
        tabBarLabelStyle: { fontSize: 14, fontWeight: "600", marginBottom: 8 },
        tabBarIconStyle: { display: "none" },
      }}
    >
      <Tabs.Screen name="index" options={{ title: "Now" }} />
      <Tabs.Screen name="history" options={{ title: "History" }} />
      <Tabs.Screen name="device" options={{ title: "Device" }} />
    </Tabs>
  );
}
