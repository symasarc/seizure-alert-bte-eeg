import { router } from "expo-router";
import { useEffect, useState } from "react";
import { Alert, ScrollView, Text, View } from "react-native";
import { stopListening } from "../../background";
import { DEFAULTS, Settings, loadSettings, saveSettings } from "../../settings";
import { useStore } from "../../store";
import { AUTH_MSG, STATUS_TR } from "../../components";
import { C } from "../../theme";
import { Button, Chip, Field } from "../../ui";

export default function CaregiverSettings() {
  const { reload, status } = useStore();
  const [s, setS] = useState<Settings>(DEFAULTS);
  const [saved, setSaved] = useState(false);
  useEffect(() => void loadSettings().then(setS), []);
  const set = (k: keyof Settings) => (v: string) => {
    setSaved(false);
    setS((p) => ({ ...p, [k]: v }));
  };
  const logout = () =>
    Alert.alert("Log out?", "This phone will no longer receive alarms for this patient.", [
      { text: "Cancel", style: "cancel" },
      {
        text: "Log out",
        style: "destructive",
        onPress: async () => {
          const cleared = { ...(await loadSettings()), password: "", pids: "" };
          await saveSettings(cleared);
          reload();
          await stopListening();
          router.replace("/");
        },
      },
    ]);
  return (
    <ScrollView contentContainerStyle={{ padding: 20, gap: 4 }} keyboardShouldPersistTaps="handled">
      <Field label="Broker address" placeholder="ws://<computer-IP>:9001" value={s.brokerUrl} onChangeText={set("brokerUrl")} keyboardType="url" />
      <Field label="Username" value={s.username} onChangeText={set("username")} />
      <Field label="Password" value={s.password} onChangeText={set("password")} revealable />
      <Field label="Patient ID (comma-separated if several)" value={s.pids} onChangeText={set("pids")} />
      <Text style={{ color: C.muted, fontSize: 14, marginTop: 8 }}>Order</Text>
      <View style={{ flexDirection: "row", gap: 8, flexWrap: "wrap", marginBottom: 8 }}>
        {([[1, "Caregiver 1 (immediate)"], [2, "Caregiver 2 (when forwarded)"]] as const).map(([r, t]) => (
          <Chip
            key={r}
            text={t}
            selected={s.rank === r}
            onPress={() => {
              setSaved(false);
              setS((p) => ({ ...p, rank: r }));
            }}
          />
        ))}
      </View>
      <Button
        title="Save and connect"
        onPress={() => {
          const t = { ...s, brokerUrl: s.brokerUrl.trim(), username: s.username.trim(), pids: s.pids.trim() };
          setS(t);
          saveSettings(t).then(() => {
            setSaved(true);
            reload();
          });
        }}
      />
      {saved && (
        <Text style={{ marginTop: 6, color: status === "unauthorized" || status === "error" || status === "offline" ? C.alarm : C.ok }}>
          {status === "unauthorized" ? AUTH_MSG : status === "error" || status === "offline" ? STATUS_TR[status] : "Saved"}
        </Text>
      )}
      <Button title="Background alarm setup" secondary style={{ marginTop: 16 }} onPress={() => router.push("/caregiver/background-setup")} />
      <Button title="Connection test" secondary style={{ marginTop: 8 }} onPress={() => router.push("/caregiver/live")} />
      <Button title="Log out" secondary style={{ marginTop: 24, borderColor: C.alarm }} onPress={logout} />
    </ScrollView>
  );
}
