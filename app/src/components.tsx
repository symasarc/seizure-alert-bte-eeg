import { Text, View } from "react-native";
import { Status } from "./mqtt";
import { useStore } from "./store";
import { C } from "./theme";

export const AUTH_MSG = "Wrong username or password. Check the settings.";

export const STATUS_TR: Record<Status, string> = {
  connecting: "Connecting",
  connected: "Connected",
  reconnecting: "Reconnecting",
  offline: "Cannot reach the broker",
  error: "Cannot reach the broker",
  closed: "Not connected",
  unauthorized: AUTH_MSG,
};

export function StatusPill() {
  const { status, configured } = useStore();
  const text = configured ? STATUS_TR[status] : "Setup required";
  const color = status === "connected" ? C.ok : status === "connecting" || status === "reconnecting" ? C.warn : C.alarm;
  return (
    <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
      <View style={{ width: 10, height: 10, borderRadius: 5, backgroundColor: configured ? color : C.alarm }} />
      <Text style={{ color: C.ink, fontSize: 14 }}>{text}</Text>
    </View>
  );
}

export function DeviceLostCard({ pid, since }: { pid: string; since?: string }) {
  return (
    <View style={{ backgroundColor: C.alarm, borderRadius: 14, padding: 16, gap: 4 }}>
      <Text style={{ color: "#fff", fontSize: 22, fontWeight: "700" }}>Device disconnected</Text>
      <Text style={{ color: "#fff", fontSize: 15 }}>
        Patient {pid}: no signal from the patch.{since ? ` Lost at ${since}.` : ""}
      </Text>
    </View>
  );
}
