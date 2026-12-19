export type IncidentType = "seizure" | "device_lost" | "device_back";
export type IncidentState = "open" | "acked" | "escalated" | "closed";
export type Label = "true" | "false" | "missed";

export interface PatientRow {
  pid: string;
  incidents: number;
  seizure_incidents: number | null;
  last: number | null;
  locked: boolean;
}

export interface IncidentRow {
  id: string;
  type: IncidentType | string;
  state: IncidentState | string;
  start_ts: number;
  last_ts: number;
  n_alarms: number;
  level: number;
  label: Label | null;
}

export interface FeedbackRow {
  id: string;
  incident_id: string;
  label: Label | string;
  event_t_dev: number;
  by: string;
  ts: number;
}

export interface ConfigRow {
  pid: string;
  threshold: number | null;
  version: number;
  reason?: string;
  ts?: number;
  locked: boolean;
}

export interface ThresholdRow {
  ts: number;
  version: number;
  threshold: number | null;
  reason: string;
  locked: number;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export interface Conn {
  baseUrl: string;
  token: string;
}

const TIMEOUT_MS = 8000;

async function call<T>(c: Conn, method: string, path: string, body?: unknown): Promise<T> {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), TIMEOUT_MS);
  let res: Response;
  try {
    res = await fetch(c.baseUrl.replace(/\/+$/, "") + path, {
      method,
      signal: ctl.signal,
      headers: { "X-Token": c.token, "ngrok-skip-browser-warning": "1", ...(body === undefined ? {} : { "Content-Type": "application/json" }) },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch (e) {
    throw new ApiError(0, ctl.signal.aborted ? "timeout" : "network");
  } finally {
    clearTimeout(timer);
  }
  if (!res.ok) {
    let detail = "";
    try {
      detail = (await res.json()).detail ?? "";
    } catch {}
    throw new ApiError(res.status, String(detail));
  }
  return (await res.json()) as T;
}

const p = (pid: string) => `/patients/${encodeURIComponent(pid)}`;

export const api = {
  patients: (c: Conn) => call<PatientRow[]>(c, "GET", "/patients"),
  incidents: (c: Conn, pid: string, limit = 100) => call<IncidentRow[]>(c, "GET", `${p(pid)}/incidents?limit=${limit}`),
  feedback: (c: Conn, pid: string) => call<FeedbackRow[]>(c, "GET", `${p(pid)}/feedback`),
  config: (c: Conn, pid: string) => call<ConfigRow>(c, "GET", `${p(pid)}/config`),
  setConfig: (c: Conn, pid: string, threshold: number, reason = "doctor", lock?: boolean) =>
    call<{ version: number; locked: boolean }>(c, "PUT", `${p(pid)}/config`, {
      threshold,
      reason,
      ...(lock !== undefined && { lock }),
    }),
  lock: (c: Conn, pid: string, reason = "") => call<{ locked: boolean }>(c, "POST", `${p(pid)}/lock`, { reason }),
  unlock: (c: Conn, pid: string, reason = "") => call<{ locked: boolean }>(c, "POST", `${p(pid)}/unlock`, { reason }),
  thresholds: (c: Conn, pid: string) => call<ThresholdRow[]>(c, "GET", `${p(pid)}/thresholds`),
};
