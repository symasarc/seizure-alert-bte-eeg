import { router, useLocalSearchParams } from "expo-router";
import { useEffect, useState } from "react";
import { Pressable, ScrollView, Text, View } from "react-native";
import { releaseAlarmWindow } from "../../background";
import { Label, clock, dayClock, shortId } from "../../logic";
import { useStore } from "../../store";
import { C } from "../../theme";
import { Button, Card, Muted } from "../../ui";

const OPTIONS: { label: Label; text: string }[] = [
  { label: "true", text: "Real seizure" },
  { label: "false", text: "False alarm" },
];

export default function LabelScreen() {
  const { id, fromAlarm } = useLocalSearchParams<{ id: string; fromAlarm?: string }>();
  const { history, label } = useStore();
  const entry = history.find((e) => e.id === id);
  const [sel, setSel] = useState<Label | undefined>(entry?.label);
  useEffect(() => (fromAlarm ? releaseAlarmWindow : undefined), [fromAlarm]);
  if (!entry) return <Muted>Event not found.</Muted>;
  const save = () => {
    if (!sel) return;
    label(entry.id, sel);
    router.dismissTo("/caregiver/history");
  };
  return (
    <ScrollView contentContainerStyle={{ padding: 20, gap: 14 }}>
      <Text style={{ color: C.ink, fontSize: 24, fontWeight: "700" }}>Event #{shortId(entry.id)}</Text>
      <Card>
        <Text style={{ color: C.ink, fontSize: 16 }}>Patient {entry.pid}</Text>
        <Muted>Started: {dayClock(entry.start_ts)}</Muted>
        <Muted>Alarm count: {entry.n_alarms}</Muted>
        {entry.ackedAt ? (
          <Muted>
            Acknowledged by: {entry.ackedBy || "this device"} · {clock(entry.ackedAt)}
          </Muted>
        ) : entry.state === "acked" || entry.state === "closed" ? (
          <Muted>Acknowledged</Muted>
        ) : null}
      </Card>
      <Text style={{ color: C.ink, fontSize: 20, fontWeight: "600" }}>What happened?</Text>
      <View style={{ gap: 10 }}>
        {OPTIONS.map((o) => (
          <Pressable
            key={o.label}
            onPress={() => setSel(o.label)}
            style={{
              minHeight: 56, borderRadius: 14, borderWidth: 2, justifyContent: "center", paddingHorizontal: 16,
              borderColor: sel === o.label ? C.accent : C.border, backgroundColor: C.card,
            }}
          >
            <Text style={{ color: C.ink, fontSize: 18, fontWeight: sel === o.label ? "700" : "500" }}>{o.text}</Text>
          </Pressable>
        ))}
      </View>
      <Button title="Save" onPress={save} disabled={!sel} />
      <Muted>If there is no internet, it is kept on this phone and sent to the cloud when a connection is available.</Muted>
    </ScrollView>
  );
}
