import { Conn, Heartbeat, Incident } from "./messages";

export type Label = "true" | "false" | "missed";

export const ESCALATE_S = 60;
export const HISTORY_MAX = 200;
export const DEVICE_LOST_S = 15;
export const DEVICE_LOST_REMIND_S = 300;
export const RECONNECT_NOTICE_S = 6;

export function applyIncident(map: Record<string, Incident>, inc: Incident): Record<string, Incident> {
  const cur = map[inc.id];
  if (cur && inc.ts < cur.ts) return map;
  return { ...map, [inc.id]: inc };
}

export type Rank = 1 | 2;

export const parseRank = (v: unknown): Rank => (v === 2 || v === "2" ? 2 : 1);

export const rankReached = (inc: Incident, rank: Rank) => inc.level >= rank - 1;

const isLive = (i: Incident, acked: Record<string, boolean>) => (i.state === "open" || i.state === "escalated") && !acked[i.id];

export function activeAlarm(map: Record<string, Incident>, acked: Record<string, boolean>, rank: Rank = 1): Incident | undefined {
  return Object.values(map)
    .filter((i) => i.type === "seizure" && isLive(i, acked) && rankReached(i, rank))
    .sort((a, b) => b.start_ts - a.start_ts)[0];
}

export function activeDeviceLost(map: Record<string, Incident>, acked: Record<string, boolean>, rank: Rank = 1): Incident | undefined {
  return Object.values(map)
    .filter((i) => i.type === "device_lost" && isLive(i, acked) && rankReached(i, rank))
    .sort((a, b) => b.start_ts - a.start_ts)[0];
}

export function pendingForwarded(map: Record<string, Incident>, acked: Record<string, boolean>, rank: Rank): Incident | undefined {
  if (rank === 1) return undefined;
  return Object.values(map)
    .filter((i) => i.type === "seizure" && isLive(i, acked) && !rankReached(i, rank))
    .sort((a, b) => b.start_ts - a.start_ts)[0];
}

export function shouldAlertDeviceLost(
  inc: Incident | undefined,
  acked: boolean,
  lastAlertMs: number | undefined,
  nowMs: number,
  rank: Rank = 1,
): boolean {
  if (!inc || inc.type !== "device_lost" || acked || (inc.state !== "open" && inc.state !== "escalated")) return false;
  if (!rankReached(inc, rank)) return false;
  return lastAlertMs === undefined || nowMs - lastAlertMs >= DEVICE_LOST_REMIND_S * 1000;
}

export function isReconnect(prev: Incident | undefined, next: Incident): boolean {
  return next.type === "device_lost" && next.state === "closed" && !!prev && prev.state !== "closed";
}

export function countdown(inc: Incident, nowS: number) {
  const elapsed = Math.min(ESCALATE_S, Math.max(0, nowS - inc.start_ts));
  return { escalated: inc.state === "escalated", secondsLeft: Math.ceil(ESCALATE_S - elapsed) };
}

export interface DeviceState {
  conn?: string;
  connTs: number;
  lost: boolean;
  lostTs: number;
  hb?: { rx: number; ts: number; t_dev: number; threshold: number; battery: number };
}

export const emptyDevice = (): DeviceState => ({ connTs: 0, lost: false, lostTs: 0 });

export type DeviceInput =
  | { kind: "conn"; msg: Conn }
  | { kind: "heartbeat"; msg: Heartbeat }
  | { kind: "incident"; msg: Incident };

export function applyDevice(
  devs: Record<string, DeviceState>,
  m: DeviceInput,
  rxMs: number,
): Record<string, DeviceState> {
  const pid = m.msg.pid;
  const d = devs[pid] ?? emptyDevice();
  let n = d;
  if (m.kind === "conn") {
    if (m.msg.ts >= d.connTs) n = { ...d, conn: m.msg.state, connTs: m.msg.ts };
  } else if (m.kind === "heartbeat") {
    n = { ...d, hb: { rx: rxMs, ts: m.msg.ts, t_dev: m.msg.t_dev, threshold: m.msg.threshold, battery: m.msg.battery } };
  } else if (m.msg.type === "device_lost" || m.msg.type === "device_back") {
    if (m.msg.ts >= d.lostTs) {
      const lost = m.msg.type === "device_lost" && m.msg.state !== "closed";
      n = lost && d.lost ? d : { ...d, lost, lostTs: m.msg.ts };
    }
  } else return devs;
  return n === d ? devs : { ...devs, [pid]: n };
}

export interface HistoryEntry {
  id: string;
  pid: string;
  kind: "incident" | "missed";
  start_ts: number;
  last_ts: number;
  n_alarms: number;
  state: string;
  ts?: number;
  label?: Label;
  fbId?: string;
  sent?: boolean;
  ackedBy?: string;
  ackedAt?: number;
}

export function sortHistory(h: HistoryEntry[]): HistoryEntry[] {
  return [...h].sort((a, b) => b.start_ts - a.start_ts).slice(0, HISTORY_MAX);
}

export function upsertIncident(h: HistoryEntry[], inc: Incident): HistoryEntry[] {
  if (inc.type !== "seizure") return h;
  const cur = h.find((e) => e.id === inc.id);
  if (cur?.ts !== undefined && inc.ts < cur.ts) return h;
  const next: HistoryEntry = {
    ...cur,
    ts: inc.ts,
    id: inc.id,
    pid: inc.pid,
    kind: "incident",
    start_ts: inc.start_ts,
    last_ts: inc.last_ts,
    n_alarms: inc.n_alarms,
    state: inc.state,
  };
  return sortHistory([...h.filter((e) => e.id !== inc.id), next]);
}

export function markAcked(h: HistoryEntry[], id: string, by: string, at: number): HistoryEntry[] {
  return h.map((e) => (e.id === id ? { ...e, ackedBy: by, ackedAt: at } : e));
}

export function setLabel(h: HistoryEntry[], id: string, label: Label, fbId: string): HistoryEntry[] {
  return h.map((e) => (e.id === id ? { ...e, label, fbId, sent: false } : e));
}

export function addMissed(h: HistoryEntry[], pid: string, eventTs: number, fbId: string): HistoryEntry[] {
  const e: HistoryEntry = {
    id: fbId, pid, kind: "missed", start_ts: eventTs, last_ts: eventTs, n_alarms: 0, state: "closed",
    label: "missed", fbId, sent: false,
  };
  return sortHistory([...h, e]);
}

export const markSent = (h: HistoryEntry[], fbId: string): HistoryEntry[] =>
  h.map((e) => (e.fbId === fbId ? { ...e, sent: true } : e));

export const pendingFeedback = (h: HistoryEntry[]) => h.filter((e) => e.label && e.fbId && !e.sent);

export function chipText(e: HistoryEntry): string {
  if (e.label === "true") return "Real";
  if (e.label === "false") return "False alarm";
  if (e.label === "missed") return "Missed";
  return "Awaiting label";
}

export function parseHistory(raw: string | null): HistoryEntry[] {
  if (!raw) return [];
  try {
    const v = JSON.parse(raw);
    return Array.isArray(v) ? sortHistory(v.filter((e) => e && typeof e.id === "string")) : [];
  } catch {
    return [];
  }
}

export function estimateTDev(hb: DeviceState["hb"], eventTs: number): number {
  return hb ? Math.max(0, hb.t_dev - (hb.rx / 1000 - eventTs)) : 0;
}

export function parseClock(text: string, nowS: number): number | undefined {
  const m = /^(\d{1,2})[:.](\d{2})$/.exec(text.trim());
  if (!m) return undefined;
  const h = Number(m[1]);
  const min = Number(m[2]);
  if (h > 23 || min > 59) return undefined;
  const d = new Date(nowS * 1000);
  d.setHours(h, min, 0, 0);
  let t = d.getTime() / 1000;
  if (t > nowS + 60) t -= 86400;
  return t;
}

const pad = (n: number) => String(n).padStart(2, "0");

export function clock(ts: number): string {
  const d = new Date(ts * 1000);
  return `${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

export function dayClock(ts: number): string {
  const d = new Date(ts * 1000);
  return `${pad(d.getDate())}.${pad(d.getMonth() + 1)} ${clock(ts)}`;
}

export const shortId = (id: string) => id.slice(0, 6).toUpperCase();
