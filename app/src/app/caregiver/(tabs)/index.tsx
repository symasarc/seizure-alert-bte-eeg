import { router } from "expo-router";
import { ScrollView, Text, View } from "react-native";
import { DeviceLostCard } from "../../../components";
import { chipText, clock, dayClock } from "../../../logic";
import { parsePids } from "../../../settings";
import { useStore } from "../../../store";
import { C } from "../../../theme";
import { Button, Card, Muted, Pill, labelColor } from "../../../ui";

export default function Now() {
  const { configured, settings, devices, history, ready, forwarded } = useStore();
  if (!ready) return null;
  if (!configured)
    return (
      <ScrollView contentContainerStyle={{ padding: 20, gap: 12 }}>
        <Card>
          <Text style={{ color: C.ink, fontSize: 18, fontWeight: "600" }}>Connection settings missing</Text>
          <Muted>Enter the broker address, username and patient ID.</Muted>
        </Card>
        <Button title="Open settings" onPress={() => router.push("/caregiver/settings")} />
      </ScrollView>
    );
  const pids = parsePids(settings!.pids);
  return (
    <ScrollView contentContainerStyle={{ padding: 20, gap: 12 }}>
      {pids.map((pid) => {
        const d = devices[pid];
        const last = history.find((e) => e.pid === pid && e.kind === "incident");
        return (
          <Card key={pid}>
            <Text style={{ color: C.ink, fontSize: 20, fontWeight: "700" }}>Patient {pid}</Text>
            {d?.lost ? (
              <DeviceLostCard pid={pid} since={clock(d.lostTs)} />
            ) : (
              <Text style={{ color: C.ok, fontSize: 16, fontWeight: "600" }}>
                {d?.conn === "online" || d?.hb ? "No alarm, patch connected" : "Waiting for patch status"}
              </Text>
            )}
            {forwarded?.pid === pid && <Muted>Possible seizure - forwarded to caregiver 1</Muted>}
            {last && (
              <>
                <Muted>
                  Last event: {dayClock(last.start_ts)} · {last.n_alarms} alarm(s)
                </Muted>
                {last.label ? (
                  <View style={{ flexDirection: "row", alignItems: "center", gap: 8 }}>
                    <Text style={{ color: C.ink, fontSize: 15 }}>Last label:</Text>
                    <Pill text={chipText(last)} color={labelColor(last.label)} />
                  </View>
                ) : (
                  <Pill
                    text={chipText(last)}
                    color={C.accent}
                    onPress={() => router.push({ pathname: "/caregiver/label", params: { id: last.id } })}
                  />
                )}
              </>
            )}
          </Card>
        );
      })}
    </ScrollView>
  );
}
