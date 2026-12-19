import { router } from "expo-router";
import { FlatList, Pressable, Text, View } from "react-native";
import { chipText, dayClock, shortId } from "../../../logic";
import { useStore } from "../../../store";
import { C } from "../../../theme";
import { Button, Card, Muted, Pill, labelColor } from "../../../ui";

export default function History() {
  const { history } = useStore();
  return (
    <FlatList
      data={history}
      keyExtractor={(e) => e.id}
      contentContainerStyle={{ padding: 20, gap: 10 }}
      ListHeaderComponent={
        <View style={{ marginBottom: 6 }}>
          <Button title="Seizure occurred but no alarm" onPress={() => router.push("/caregiver/missed")} secondary />
        </View>
      }
      ListEmptyComponent={<Muted>No events yet.</Muted>}
      renderItem={({ item: e }) => {
        const open = !e.label && e.kind === "incident";
        return (
          <Pressable disabled={!open} onPress={() => router.push({ pathname: "/caregiver/label", params: { id: e.id } })}>
            <Card>
              <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <View style={{ flex: 1 }}>
                  <Text style={{ color: C.ink, fontSize: 16, fontWeight: "600" }}>{dayClock(e.start_ts)}</Text>
                  <Muted>
                    Patient {e.pid}
                    {e.kind === "incident" ? ` · ${e.n_alarms} alarm(s) · #${shortId(e.id)}` : " · reported"}
                    {e.label && !e.sent ? " · not sent" : ""}
                  </Muted>
                </View>
                <Pill text={chipText(e)} color={labelColor(e.label)} />
              </View>
            </Card>
          </Pressable>
        );
      }}
    />
  );
}
