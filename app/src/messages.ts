// Mirrors seizure_iot/src/seizure_iot/system/messages.py (format version 1).
export const VERSION = 1;
export const ROOT = "patient";

export type Kind = "alarm" | "heartbeat" | "conn" | "config" | "incident" | "ack" | "feedback" | "summary";

interface Base {
  v: number;
  pid: string;
  ts: number;
}

export interface Alarm extends Base {
  id: string;
  t_dev: number;
  prob: number;
  threshold: number;
}

export interface Heartbeat extends Base {
  t_dev: number;
  prob_max: number;
  threshold: number;
  battery: number;
}

export interface Conn extends Base {
  state: "online" | "offline" | string;
}

export interface Incident extends Base {
  id: string;
  type: "seizure" | "device_lost" | "device_back" | string;
  state: "open" | "acked" | "escalated" | "closed" | string;
  start_ts: number;
  last_ts: number;
  n_alarms: number;
  alarm_ids: string[];
  level: number;
  t_dev_start: number;
  t_dev_last: number;
}

export interface Ack extends Base {
  incident_id: string;
  by: string;
}

export interface Feedback extends Base {
  id: string;
  incident_id: string;
  label: "true" | "false" | "missed";
  event_ts: number;
  event_t_dev: number;
  by: string;
}

export type Incoming =
  | { kind: "alarm"; msg: Alarm }
  | { kind: "heartbeat"; msg: Heartbeat }
  | { kind: "conn"; msg: Conn }
  | { kind: "incident"; msg: Incident };

export const topic = (pid: string, kind: Kind) => `${ROOT}/${pid}/${kind}`;

export function parseTopic(t: string): { pid: string; kind: string } {
  const [root, pid, kind] = t.split("/");
  if (root !== ROOT || !pid || !kind) throw new Error(`unknown topic ${t}`);
  return { pid, kind };
}

export const newId = () =>
  Array.from({ length: 12 }, () => Math.floor(Math.random() * 16).toString(16)).join("");

export const now = () => Date.now() / 1000;

export function decode(t: string, payload: string): Incoming {
  const { pid, kind } = parseTopic(t);
  const msg = JSON.parse(payload);
  if (msg.v !== VERSION) throw new Error(`unsupported message version ${msg.v}`);
  if (msg.pid !== pid) throw new Error(`pid mismatch: topic ${pid} vs body ${msg.pid}`);
  if (kind !== "alarm" && kind !== "heartbeat" && kind !== "conn" && kind !== "incident")
    throw new Error(`unexpected kind ${kind}`);
  return { kind, msg } as Incoming;
}
