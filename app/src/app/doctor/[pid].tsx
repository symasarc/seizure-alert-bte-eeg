import { router, useLocalSearchParams } from "expo-router";
import { useState } from "react";
import { Pressable, Switch, Text, TextInput, View } from "react-native";
import { ConfigRow, FeedbackRow, IncidentRow, ThresholdRow, api } from "../../api";
import { errorText, useDoctor, usePoll } from "../../doctor";
import { Cell, Col, ErrorBox, H1, H2, Page, Pill, Segmented, Stat, Table } from "../../doctorUi";
import {
  LABEL_TEXT, MODE_DESC, MODE_TEXT, STATE_TEXT, clock, computeStats, modeOf, parseThreshold, reasonText,
} from "../../doctorLogic";
import { C } from "../../theme";
import { Button, Card, Muted } from "../../ui";

interface Data {
  cfg: ConfigRow;
  hist: ThresholdRow[];
  inc: IncidentRow[];
  fb: FeedbackRow[];
}

interface EventRow {
  key: string;
  ts: number;
  alarm: string;
  state: string;
  label: string | null;
}

const LABEL_COLOR: Record<string, string> = { true: C.ok, false: C.warn, missed: C.danger };
const NO_LABEL = "none";
type EvFilter = "seizure" | "device" | "all";
const EV_OPTIONS: { key: EvFilter; label: string }[] = [
  { key: "seizure", label: "Seizure" },
  { key: "device", label: "Device" },
  { key: "all", label: "All" },
];
const isSeizure = (i: IncidentRow) => i.type === "seizure";

function toEvents(inc: IncidentRow[], fb: FeedbackRow[], filter: EvFilter): EventRow[] {
  const sel = inc.filter((i) => (filter === "all" ? true : filter === "seizure" ? isSeizure(i) : !isSeizure(i)));
  const ev: EventRow[] = sel.map((i) => ({
    key: i.id,
    ts: i.start_ts,
    alarm:
      i.type === "seizure" ? `${i.n_alarms} alarm(s)` : i.type === "device_lost" ? "Patch lost" : i.type === "device_back" ? "Patch back" : i.type,
    state: STATE_TEXT[i.state] ?? i.state,
    label: i.type === "seizure" ? i.label : NO_LABEL,
  }));
  if (filter !== "device")
    for (const f of fb)
      if (f.label === "missed") ev.push({ key: f.id, ts: f.ts, alarm: "No alarm", state: "—", label: "missed" });
  return ev.sort((a, b) => b.ts - a.ts);
}

const input = { borderWidth: 1, borderColor: C.border, borderRadius: 12, padding: 10, minHeight: 44, fontSize: 16, color: C.ink, backgroundColor: C.card } as const;

export default function PatientDetail() {
  const { pid } = useLocalSearchParams<{ pid: string }>();
  const { conn } = useDoctor();
  const { data, error, loading, refresh } = usePoll<Data>(
    async (c) => {
      const [cfg, hist, inc, fb] = await Promise.all([
        api.config(c, pid),
        api.thresholds(c, pid),
        api.incidents(c, pid, 200),
        api.feedback(c, pid),
      ]);
      return { cfg, hist, inc, fb };
    },
    pid,
  );
  const [val, setVal] = useState("");
  const [note, setNote] = useState("");
  const [evFilter, setEvFilter] = useState<EvFilter>("seizure");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);

  const run = async (fn: () => Promise<unknown>, okText: string) => {
    setBusy(true);
    try {
      await fn();
      setMsg({ ok: true, text: okText });
      await refresh();
      return true;
    } catch (e) {
      setMsg({ ok: false, text: errorText(e) });
      return false;
    } finally {
      setBusy(false);
    }
  };

  const cfg = data?.cfg;
  const mode = cfg ? modeOf(cfg) : null;
  const stats = data ? computeStats(data.inc, data.fb, Date.now() / 1000) : null;
  const parsed = parseThreshold(val);

  const apply = async () => {
    if (!conn || parsed == null) return setMsg({ ok: false, text: "Threshold must be between 0 and 1" });
    const n = note.trim();
    if (await run(() => api.setConfig(conn, pid, parsed, n ? `doctor: ${n}` : "doctor", true), "Threshold applied and locked")) {
      setVal("");
      setNote("");
    }
  };

  const toggleLock = (v: boolean) => {
    if (conn) void run(() => (v ? api.lock(conn, pid) : api.unlock(conn, pid)), v ? "Threshold locked" : "Threshold unlocked");
  };

  const histCols: Col<ThresholdRow>[] = [
    { title: "Time", width: 130, render: (r) => <Cell>{clock(r.ts)}</Cell> },
    { title: "Threshold", width: 80, render: (r) => <Cell bold>{r.threshold == null ? "—" : r.threshold.toFixed(2)}</Cell> },
    { title: "Version", width: 80, render: (r) => <Cell color={C.muted}>{r.version}</Cell> },
    { title: "Reason", width: 260, render: (r) => <Cell>{reasonText(r.reason)}</Cell> },
  ];

  const evCols: Col<EventRow>[] = [
    { title: "Time", width: 130, render: (r) => <Cell>{clock(r.ts)}</Cell> },
    { title: "Alarm", width: 130, render: (r) => <Cell>{r.alarm}</Cell> },
    { title: "Acknowledgement", width: 120, render: (r) => <Cell>{r.state}</Cell> },
    {
      title: "Caregiver label",
      width: 160,
      render: (r) =>
        r.label === NO_LABEL ? (
          <Cell color={C.muted}>—</Cell>
        ) : r.label ? (
          <Pill text={LABEL_TEXT[r.label] ?? r.label} color={LABEL_COLOR[r.label] ?? C.muted} />
        ) : (
          <Pill text="Pending" color={C.muted} />
        ),
    },
  ];

  return (
    <Page onRefresh={refresh} loading={loading}>
      <Pressable onPress={() => (router.canGoBack() ? router.back() : router.replace("/doctor"))}>
        <Text style={{ color: C.accent, fontSize: 15 }}>‹ Patients</Text>
      </Pressable>
      <View style={{ flexDirection: "row", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
        <View style={{ flex: 1, minWidth: 200 }}>
          <H1>Patient {pid}</H1>
        </View>
        <Button title={loading ? "Refreshing…" : "Refresh"} secondary onPress={refresh} />
      </View>
      {error && <ErrorBox text={error} />}

      {stats && (
        <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 12 }}>
          <Stat color={C.accent} label="Alarms / hour" value={stats.alarmsPerHour.toFixed(1)} hint="last 7 days" />
          <Stat color={C.ok} label="Detected seizures" value={String(stats.real)} hint="caregiver: real" />
          <Stat color={C.warn} label="Unlabeled events" value={String(stats.unlabeled)} hint="awaiting caregiver response" />
        </View>
      )}

      {cfg && mode && (
        <Card style={{ gap: 8, padding: 16 }}>
          <H2>Alarm threshold</H2>
          <View style={{ flexDirection: "row", alignItems: "baseline", gap: 12, flexWrap: "wrap" }}>
            <Text style={{ fontSize: 36, fontWeight: "700", color: C.ink }}>{cfg.threshold == null ? "—" : cfg.threshold.toFixed(2)}</Text>
            <Pill text={MODE_TEXT[mode]} color={mode === "locked" ? C.accent : mode === "auto" ? C.ok : C.warn} />
          </View>
          <Muted>{MODE_DESC[mode]}</Muted>
          <View style={{ flexDirection: "row", alignItems: "center", gap: 10 }}>
            <Switch value={cfg.locked} disabled={busy} trackColor={{ true: C.accent, false: C.border }} onValueChange={toggleLock} />
            <Text style={{ color: C.ink, fontSize: 16 }}>Lock threshold</Text>
          </View>
          <View style={{ height: 1, backgroundColor: C.border }} />
          <Text style={{ color: C.muted, fontSize: 13 }}>Set manually (0–1)</Text>
          <View style={{ flexDirection: "row", gap: 8, alignItems: "center" }}>
            <TextInput
              value={val}
              onChangeText={setVal}
              placeholder="0.70"
              placeholderTextColor="#8A8D96"
              keyboardType="decimal-pad"
              {...({ type: "number", min: 0, max: 1, step: 0.01 } as object)}
              style={[input, { width: 90 }]}
            />
            <TextInput value={note} onChangeText={setNote} placeholder="Note (optional)" placeholderTextColor="#8A8D96" style={[input, { flex: 1, minWidth: 0 }]} />
            <Button title="Apply" onPress={apply} disabled={busy || parsed == null} style={{ minHeight: 44 }} />
          </View>
          <Muted>Saving a manual value locks the threshold.</Muted>
          {msg && <Text style={{ color: msg.ok ? C.ok : C.danger, fontSize: 14 }}>{msg.text}</Text>}
        </Card>
      )}

      <H2>Threshold history</H2>
      <Table cols={histCols} rows={data ? [...data.hist].reverse() : []} keyOf={(r) => `${r.ts}-${r.version}-${r.reason}`} empty="No records" />

      <H2>Events</H2>
      <Segmented options={EV_OPTIONS} value={evFilter} onChange={setEvFilter} />
      <Table cols={evCols} rows={data ? toEvents(data.inc, data.fb, evFilter) : []} keyOf={(r) => r.key} empty="No events" />
    </Page>
  );
}
