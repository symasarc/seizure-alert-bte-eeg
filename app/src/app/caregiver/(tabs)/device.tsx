import { ScrollView, Text, View } from "react-native";
import { DeviceLostCard, STATUS_TR } from "../../../components";
import { clock } from "../../../logic";
import { parsePids } from "../../../settings";
import { useNow, useStore } from "../../../store";
import { C } from "../../../theme";
import { Card, Muted } from "../../../ui";

const Row = ({ k, v, color }: { k: string; v: string; color?: string }) => (
  <View style={{ flexDirection: "row", justifyContent: "space-between", minHeight: 28, alignItems: "center" }}>
    <Text style={{ color: C.muted, fontSize: 15 }}>{k}</Text>
    <Text style={{ color: color ?? C.ink, fontSize: 15, fontWeight: "600" }}>{v}</Text>
  </View>
);

export default function Device() {
  const { configured, settings, devices, status } = useStore();
  const nowMs = useNow(1000);
  const pids = configured ? parsePids(settings!.pids) : [];
  return (
    <ScrollView contentContainerStyle={{ padding: 20, gap: 12 }}>
      <Card>
        <Row k="Broker connection" v={configured ? STATUS_TR[status] : "Setup required"} color={status === "connected" ? C.ok : C.alarm} />
      </Card>
      {pids.map((pid) => {
        const d = devices[pid];
        const age = d?.hb ? Math.max(0, Math.round((nowMs - d.hb.rx) / 1000)) : undefined;
        const conn = d?.lost ? "Disconnected" : d?.conn === "online" ? "Online" : d?.conn === "offline" ? "Offline" : "Unknown";
        return (
          <View key={pid} style={{ gap: 12 }}>
            {d?.lost && <DeviceLostCard pid={pid} since={clock(d.lostTs)} />}
            <Card>
              <Text style={{ color: C.ink, fontSize: 18, fontWeight: "700" }}>Patch · Patient {pid}</Text>
              <Row k="Connection" v={conn} color={conn === "Online" ? C.ok : conn === "Unknown" ? C.muted : C.alarm} />
              <Row k="Last signal" v={age === undefined ? "none yet" : `${age} s ago`} />
              <Row k="Threshold" v={d?.hb ? d.hb.threshold.toFixed(2) : "-"} />
            </Card>
          </View>
        );
      })}
      <Card style={{ backgroundColor: "#FFF7E6", borderColor: "#E8D3A0" }}>
        <Muted>If the patch sends no signal for 15 s, a "Device disconnected" warning appears here.</Muted>
      </Card>
    </ScrollView>
  );
}
