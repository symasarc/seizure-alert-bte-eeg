import { router } from "expo-router";
import { useState } from "react";
import { ScrollView, Text, View } from "react-native";
import { clock, parseClock } from "../../logic";
import { now } from "../../messages";
import { parsePids } from "../../settings";
import { useStore } from "../../store";
import { C } from "../../theme";
import { Button, Chip, Field, Muted } from "../../ui";

const PRESETS = [
  { text: "Now", min: 0 },
  { text: "10 min ago", min: 10 },
  { text: "30 min ago", min: 30 },
  { text: "1 hour ago", min: 60 },
];

export default function Missed() {
  const { settings, reportMissed } = useStore();
  const pids = parsePids(settings?.pids ?? "");
  const [pid, setPid] = useState(pids[0] ?? "");
  const [preset, setPreset] = useState(0);
  const [text, setText] = useState("");
  const typed = text ? parseClock(text, now()) : undefined;
  const invalid = !!text && typed === undefined;
  const ts = text ? typed : now() - PRESETS[preset].min * 60;
  const save = () => {
    if (ts === undefined || !pid) return;
    reportMissed(pid, ts);
    router.replace("/caregiver/history");
  };
  return (
    <ScrollView contentContainerStyle={{ padding: 20, gap: 14 }} keyboardShouldPersistTaps="handled">
      <Text style={{ color: C.ink, fontSize: 20, fontWeight: "600" }}>When did the seizure occur?</Text>
      {pids.length > 1 && (
        <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 8 }}>
          {pids.map((p) => (
            <Chip key={p} text={`Patient ${p}`} selected={pid === p} onPress={() => setPid(p)} />
          ))}
        </View>
      )}
      <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 8 }}>
        {PRESETS.map((p, i) => (
          <Chip
            key={p.text}
            text={p.text}
            selected={!text && preset === i}
            onPress={() => {
              setText("");
              setPreset(i);
            }}
          />
        ))}
      </View>
      <Field label="Or enter a time (HH:MM)" value={text} onChangeText={setText} keyboardType="numbers-and-punctuation" placeholder="14:30" />
      {invalid && <Text style={{ color: C.alarm }}>Invalid time format.</Text>}
      {ts !== undefined && <Muted>Time to be recorded: {clock(ts)}</Muted>}
      <Button title="Submit" onPress={save} disabled={ts === undefined || !pid} />
    </ScrollView>
  );
}
