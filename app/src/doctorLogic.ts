import { ConfigRow, FeedbackRow, IncidentRow } from "./api";

export const WEEK_S = 7 * 24 * 3600;

export interface Stats {
  alarmsPerHour: number;
  real: number;
  falseAlarm: number;
  missed: number;
  unlabeled: number;
}

export function computeStats(incidents: IncidentRow[], feedback: FeedbackRow[], nowS: number): Stats {
  const from = nowS - WEEK_S;
  const seizures = incidents.filter((i) => i.type === "seizure" && i.start_ts >= from);
  const alarms = seizures.reduce((a, i) => a + i.n_alarms, 0);
  const first = seizures.reduce((m, i) => Math.min(m, i.start_ts), nowS);
  const hours = Math.min(WEEK_S / 3600, Math.max(1, (nowS - first) / 3600));
  const fb = feedback.filter((f) => f.ts >= from);
  const n = (l: string) => fb.filter((f) => f.label === l).length;
  return {
    alarmsPerHour: alarms / hours,
    real: n("true"),
    falseAlarm: n("false"),
    missed: n("missed"),
    unlabeled: seizures.filter((i) => i.label == null).length,
  };
}

export type Mode = "locked" | "warming" | "auto";

export function modeOf(cfg: ConfigRow): Mode {
  if (cfg.locked) return "locked";
  return cfg.threshold == null ? "warming" : "auto";
}

export const MODE_TEXT: Record<Mode, string> = {
  auto: "Automatic",
  locked: "Locked",
  warming: "Warming up",
};

export const MODE_DESC: Record<Mode, string> = {
  auto: "The threshold is updated automatically from caregiver labels.",
  locked: "Threshold locked: labels are recorded but the threshold does not change automatically.",
  warming: "No threshold is set until enough history (2 hours) is collected.",
};

export function deviceLost(incidents: IncidentRow[]): boolean {
  const last = incidents
    .filter((i) => i.type === "device_lost" || i.type === "device_back")
    .reduce<IncidentRow | null>((m, i) => (!m || i.start_ts > m.start_ts ? i : m), null);
  return last?.type === "device_lost";
}

export function reasonText(reason: string): string {
  if (reason.startsWith("doctor: ")) return `doctor: ${reason.slice(8)}`;
  switch (reason) {
    case "feedback":
      return "feedback";
    case "doctor":
      return "doctor";
    case "lock":
      return "locked";
    case "unlock":
      return "unlocked";
    case "initial":
    case "calibrated":
    case "":
      return "initial";
    default:
      return reason;
  }
}

export const STATE_TEXT: Record<string, string> = {
  open: "Pending",
  acked: "Acknowledged",
  escalated: "Escalated",
  closed: "Closed",
};

export const LABEL_TEXT: Record<string, string> = {
  true: "Real",
  false: "False alarm",
  missed: "Missed",
};

export function ago(ts: number | null | undefined, nowS: number): string {
  if (ts == null) return "—";
  const d = Math.max(0, nowS - ts);
  if (d < 60) return "just now";
  if (d < 3600) return `${Math.floor(d / 60)} min ago`;
  if (d < 86400) return `${Math.floor(d / 3600)} h ago`;
  return `${Math.floor(d / 86400)} d ago`;
}

export function clock(ts: number): string {
  const d = new Date(ts * 1000);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${p(d.getDate())}.${p(d.getMonth() + 1)} ${p(d.getHours())}:${p(d.getMinutes())}`;
}

export function parseThreshold(s: string): number | null {
  const v = Number(s.trim().replace(",", "."));
  return s.trim() !== "" && Number.isFinite(v) && v >= 0 && v <= 1 ? v : null;
}
