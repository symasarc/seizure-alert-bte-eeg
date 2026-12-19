import "./polyfills";
import mqtt, { MqttClient } from "mqtt";
import { Ack, Feedback, Incoming, Kind, VERSION, decode, newId, now, topic } from "./messages";

export type Status = "connecting" | "connected" | "reconnecting" | "offline" | "error" | "closed" | "unauthorized";

// CONNACK refusal codes: MQTT 3.1.1 bad credentials / not authorized (4, 5), MQTT 5 equivalents (134, 135).
const AUTH_CODES = new Set([4, 5, 134, 135]);

export interface CaregiverConfig {
  url: string;
  username: string;
  password: string;
  pids: string[];
  clientId?: string;
}

export interface Handlers {
  onStatus?: (s: Status, detail?: string) => void;
  onMessage?: (m: Incoming, topic: string) => void;
  onError?: (e: Error, topic?: string) => void;
}

// Caregiver read set (mqtt_auth.CAREGIVER_READ) with QoS from messages.py.
const SUBSCRIPTIONS: [Kind, 0 | 1][] = [
  ["alarm", 1],
  ["incident", 1],
  ["conn", 1],
  ["heartbeat", 0],
];

export type FeedbackInput = Partial<Omit<Feedback, "v" | "pid" | "ts" | "label">> & { label: Feedback["label"] };

export interface CaregiverClient {
  id: number;
  client: MqttClient;
  publishAck(pid: string, incidentId: string): Promise<void>;
  publishFeedback(pid: string, f: FeedbackInput): Promise<void>;
  end(): void;
}

let seq = 0;
const errText = (e: any) => `${e?.message ?? e}${e?.stack ? "\n" + e.stack : ""}`;

// Logs raw WebSocket lifecycle (separates RN networking failures from mqtt.js failures).
const wsFactory = (log: (...a: unknown[]) => void) => (url: string, protocols: string[]) => {
  log("ws open ->", url, protocols);
  const ws = new WebSocket(url, protocols);
  ws.addEventListener("open", () => log("ws onopen", url));
  ws.addEventListener("error", (e: any) => log("ws onerror", url, e?.message ?? JSON.stringify(e)));
  ws.addEventListener("close", (e: any) => log("ws onclose", url, e?.code, e?.reason));
  return ws;
};

export function connectCaregiver(cfg: CaregiverConfig, h: Handlers = {}): CaregiverClient {
  const id = ++seq;
  const log = (...a: unknown[]) => console.log(`[mqtt#${id}]`, ...a);
  h.onStatus?.("connecting");
  log("connect", cfg.url, "user", cfg.username, "pids", cfg.pids.join(","));
  const client = mqtt.connect(cfg.url, {
    ...(typeof navigator !== "undefined" && navigator.product === "ReactNative" ? { createWebsocket: wsFactory(log) } : {}),
    username: cfg.username,
    password: cfg.password,
    clientId: cfg.clientId ?? `app-${cfg.username}-${newId().slice(0, 6)}`,
    protocolVersion: 4,
    clean: true,
    keepalive: 30,
    reconnectPeriod: 3000,
    connectTimeout: 10000,
    resubscribe: true,
  });

  client.on("connect", () => {
    log("connected");
    h.onStatus?.("connected");
    for (const pid of cfg.pids) {
      for (const [kind, qos] of SUBSCRIPTIONS) {
        client.subscribe(topic(pid, kind), { qos }, (err, granted) => {
          if (err) h.onError?.(err, topic(pid, kind));
          else if (granted?.some((g) => g.qos === 128)) h.onError?.(new Error("subscribe refused"), topic(pid, kind));
        });
      }
    }
  });
  let rejected = false;
  const status = (s: Status, d?: string) => {
    if (!rejected) h.onStatus?.(s, d);
  };
  client.on("reconnect", () => status("reconnecting"));
  client.on("offline", () => {
    log("offline");
    status("offline");
  });
  client.on("close", () => {
    log("close");
    status("closed");
  });
  client.on("error", (e) => {
    log("error", errText(e));
    if (!rejected && AUTH_CODES.has((e as any)?.code)) {
      rejected = true;
      h.onStatus?.("unauthorized", e?.message ?? String(e));
      client.end(true);
      return;
    }
    status("error", e?.message ?? String(e));
  });
  client.on("message", (t, payload) => {
    try {
      h.onMessage?.(decode(t, payload.toString()), t);
    } catch (e) {
      h.onError?.(e as Error, t);
    }
  });

  const publish = (t: string, body: object) =>
    new Promise<void>((resolve, reject) =>
      client.publish(t, JSON.stringify(body), { qos: 1, retain: false }, (err) => (err ? reject(err) : resolve())),
    );

  return {
    id,
    client,
    publishAck: (pid, incidentId) => {
      const body: Ack = { v: VERSION, pid, ts: now(), incident_id: incidentId, by: cfg.username };
      return publish(topic(pid, "ack"), body);
    },
    publishFeedback: (pid, f) => {
      const body: Feedback = {
        id: newId(),
        incident_id: "",
        event_ts: 0,
        event_t_dev: 0,
        by: cfg.username,
        ...f,
        v: VERSION,
        pid,
        ts: now(),
      };
      return publish(topic(pid, "feedback"), body);
    },
    end: () => client.end(true),
  };
}
