import { useEffect, useRef, useState } from "react";
import { FlatList, Text, View } from "react-native";
import { Incident, Incoming } from "../../messages";
import { Handle, caregiverConnection } from "../../connection";
import { Status } from "../../mqtt";
import { Button } from "../../ui";
import { loadSettings, parsePids } from "../../settings";

interface Row {
  key: string;
  topic: string;
  text: string;
}

const STATUS_TR: Record<Status, string> = {
  connecting: "Connecting...",
  connected: "Connected",
  reconnecting: "Reconnecting...",
  offline: "Offline",
  error: "Error",
  closed: "Connection closed",
  unauthorized: "Wrong username or password. Check the settings.",
};

const summarize = (m: Incoming) => JSON.stringify(m.msg);

export default function Live() {
  const [status, setStatus] = useState<Status>("connecting");
  const [detail, setDetail] = useState("");
  const [rows, setRows] = useState<Row[]>([]);
  const [incidents, setIncidents] = useState<Record<string, Incident>>({});
  const [acked, setAcked] = useState<Record<string, boolean>>({});
  const client = useRef<Handle | undefined>(undefined);
  const seq = useRef(0);

  useEffect(() => {
    let c: Handle | undefined;
    let cancelled = false;
    const push = (topic: string, text: string) =>
      setRows((r) => [{ key: String(seq.current++), topic, text }, ...r].slice(0, 200));
    loadSettings().then((s) => {
      if (cancelled) return;
      const pids = parsePids(s.pids);
      if (!s.brokerUrl || !s.username || !pids.length) {
        setStatus("error");
        setDetail("Fill in the settings first (broker address, username, patient ID).");
        return;
      }
      try {
        c = client.current = caregiverConnection.acquire(
        { url: s.brokerUrl, username: s.username, password: s.password, pids },
        {
          onStatus: (st, d) => {
            setStatus(st);
            if (d) setDetail(`Last error: ${d}`);
          },
          onMessage: (m, t) => {
            push(t, summarize(m));
            if (m.kind === "incident") setIncidents((p) => ({ ...p, [m.msg.id]: m.msg }));
          },
          onError: (e, t) => {
            setDetail(`Last error: ${e.message}`);
            push(t ?? "-", `! ${e.message}`);
          },
        },
      );
      } catch (e: any) {
        console.log("[mqtt] connect threw", e?.message, e?.stack);
        setStatus("error");
        setDetail(`Last error: ${e?.message ?? e}`);
      }
    });
    return () => {
      cancelled = true;
      c?.release();
    };
  }, []);

  return (
    <View style={{ flex: 1, backgroundColor: "#fff" }}>
      <View style={{ padding: 14, backgroundColor: status === "connected" ? "#d8f3dc" : "#fde2e2" }}>
        <Text style={{ fontWeight: "700" }}>{STATUS_TR[status]}</Text>
        {!!detail && <Text>{detail}</Text>}
      </View>
      {Object.values(incidents).map((i) => {
        const done = acked[i.id] || i.state === "acked";
        return (
          <View key={i.id} style={{ padding: 10, borderBottomWidth: 1, borderColor: "#eee", gap: 6 }}>
            <Text style={{ fontWeight: "700" }}>
              {i.pid}: {i.type} / {i.state} / {i.n_alarms} alarm(s)
            </Text>
            {done ? (
              <Text style={{ color: "green" }}>Acknowledged</Text>
            ) : (
              <Button
                title="Seen"
                onPress={() =>
                  client.current?.client()?.publishAck(i.pid, i.id).then(
                    () => setAcked((p) => ({ ...p, [i.id]: true })),
                    (e) => setDetail(`Last error: ${e.message}`),
                  )
                }
              />
            )}
          </View>
        );
      })}
      <FlatList
        data={rows}
        ListEmptyComponent={<Text style={{ padding: 14, color: "#777" }}>No messages yet.</Text>}
        renderItem={({ item }) => (
          <View style={{ padding: 10, borderBottomWidth: 1, borderColor: "#eee" }}>
            <Text style={{ fontWeight: "600" }}>{item.topic}</Text>
            <Text style={{ fontSize: 12 }}>{item.text}</Text>
          </View>
        )}
      />
    </View>
  );
}
