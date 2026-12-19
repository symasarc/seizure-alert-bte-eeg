import { router } from "expo-router";
import { useMemo, useState } from "react";
import { Pressable, Text, TextInput, View } from "react-native";
import { api } from "../../api";
import { usePoll } from "../../doctor";
import { Cell, Col, ErrorBox, H1, Page, Pill, Table } from "../../doctorUi";
import { MODE_TEXT, Mode, Stats, ago, computeStats, deviceLost, modeOf } from "../../doctorLogic";
import { C } from "../../theme";
import { Button, Muted } from "../../ui";

interface Row {
  pid: string;
  stats: Stats;
  threshold: number | null;
  mode: Mode;
  lost: boolean;
  last: number | null;
}

const MODE_COLOR: Record<Mode, string> = { auto: C.ok, locked: C.accent, warming: C.warn };

async function loadRows(c: Parameters<typeof api.patients>[0]): Promise<Row[]> {
  const list = await api.patients(c);
  const now = Date.now() / 1000;
  return Promise.all(
    list.map(async (p) => {
      const [inc, fb, cfg] = await Promise.all([api.incidents(c, p.pid, 500), api.feedback(c, p.pid), api.config(c, p.pid)]);
      return {
        pid: p.pid,
        stats: computeStats(inc, fb, now),
        threshold: cfg.threshold,
        mode: modeOf(cfg),
        lost: deviceLost(inc),
        last: p.last,
      };
    }),
  );
}

export default function Patients() {
  const { data, error, loading, refresh } = usePoll(loadRows, "patients");
  const [q, setQ] = useState("");
  const rows = useMemo(() => (data ?? []).filter((r) => r.pid.toLowerCase().includes(q.trim().toLowerCase())), [data, q]);
  const now = Date.now() / 1000;
  const open = (pid: string) => router.push({ pathname: "/doctor/[pid]", params: { pid } });

  const cols: Col<Row>[] = [
    {
      title: "Patient",
      width: 130,
      render: (r) => (
        <Pressable onPress={() => open(r.pid)}>
          <Text style={{ color: C.accent, fontSize: 16, fontWeight: "700" }}>{r.pid}</Text>
        </Pressable>
      ),
    },
    { title: "Alarms / hour", width: 120, render: (r) => <Cell>{r.stats.alarmsPerHour.toFixed(1)}</Cell> },
    { title: "Real", width: 90, render: (r) => <Cell>{r.stats.real}</Cell> },
    { title: "False", width: 90, render: (r) => <Cell>{r.stats.falseAlarm}</Cell> },
    { title: "Missed", width: 100, render: (r) => <Cell color={r.stats.missed ? C.danger : C.ink}>{r.stats.missed}</Cell> },
    { title: "Threshold", width: 80, render: (r) => <Cell>{r.threshold == null ? "—" : r.threshold.toFixed(2)}</Cell> },
    {
      title: "Status",
      width: 220,
      render: (r) => (
        <View style={{ flexDirection: "row", gap: 6, flexWrap: "wrap" }}>
          <Pill text={MODE_TEXT[r.mode]} color={MODE_COLOR[r.mode]} />
          {r.lost && <Pill text="Patch disconnected" color={C.danger} />}
        </View>
      ),
    },
    { title: "Last event", width: 120, render: (r) => <Cell color={C.muted}>{ago(r.last, now)}</Cell> },
  ];

  return (
    <Page onRefresh={refresh} loading={loading}>
      <View style={{ flexDirection: "row", alignItems: "flex-end", gap: 12, flexWrap: "wrap" }}>
        <View style={{ flex: 1, minWidth: 200, gap: 2 }}>
          <H1>Patients</H1>
          <Muted>Last 7 days. Labels come from caregivers.</Muted>
        </View>
        <Button title={loading ? "Refreshing…" : "Refresh"} secondary onPress={refresh} />
      </View>
      <TextInput
        value={q}
        onChangeText={setQ}
        placeholder="Search patient ID"
        placeholderTextColor="#8A8D96"
        autoCapitalize="none"
        style={{ borderWidth: 1, borderColor: C.border, backgroundColor: C.card, borderRadius: 12, padding: 10, minHeight: 44, fontSize: 16, color: C.ink }}
      />
      {error && <ErrorBox text={error} />}
      <Table cols={cols} rows={rows} keyOf={(r) => r.pid} empty={data ? "No patients found" : "Loading…"} />
    </Page>
  );
}
