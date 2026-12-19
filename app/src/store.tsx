import AsyncStorage from "@react-native-async-storage/async-storage";
import { ReactNode, createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import {
  DeviceState, HistoryEntry, Label, RECONNECT_NOTICE_S, activeAlarm, activeDeviceLost, pendingForwarded, isReconnect, addMissed, applyDevice, applyIncident, estimateTDev, markAcked,
  markSent, parseHistory, pendingFeedback, setLabel, upsertIncident,
} from "./logic";
import { Incident, newId, now } from "./messages";
import { Handle, caregiverConnection } from "./connection";
import { Status } from "./mqtt";
import { Settings, loadSettings, parsePids } from "./settings";

const HISTORY_KEY = "history.v1";
const SEND_TIMEOUT_MS = 8000;

interface Store {
  ready: boolean;
  configured: boolean;
  settings?: Settings;
  status: Status;
  detail: string;
  incidents: Record<string, Incident>;
  devices: Record<string, DeviceState>;
  history: HistoryEntry[];
  alarm?: Incident;
  lostAlert?: Incident;
  forwarded?: Incident;
  rank: 1 | 2;
  reconnectPid?: string;
  reload(): void;
  ack(inc: Incident): Promise<void>;
  label(id: string, label: Label): void;
  reportMissed(pid: string, eventTs: number): void;
}

const Ctx = createContext<Store | undefined>(undefined);

export const useStore = () => {
  const v = useContext(Ctx);
  if (!v) throw new Error("CaregiverProvider missing");
  return v;
};

const withTimeout = <T,>(p: Promise<T>, ms: number) =>
  Promise.race([p, new Promise<never>((_, rej) => setTimeout(() => rej(new Error("Could not send: no connection")), ms))]);

export function CaregiverProvider({ children }: { children: ReactNode }) {
  const [settings, setSettings] = useState<Settings>();
  const [reloadKey, setReloadKey] = useState(0);
  const [status, setStatus] = useState<Status>("closed");
  const [detail, setDetail] = useState("");
  const [incidents, setIncidents] = useState<Record<string, Incident>>({});
  const [devices, setDevices] = useState<Record<string, DeviceState>>({});
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [acked, setAcked] = useState<Record<string, boolean>>({});
  const [reconnectPid, setReconnectPid] = useState<string>();
  const [historyLoaded, setHistoryLoaded] = useState(false);
  const client = useRef<Handle | undefined>(undefined);
  const inflight = useRef(new Set<string>());
  const historyRef = useRef<HistoryEntry[]>([]);
  const incidentsRef = useRef<Record<string, Incident>>({});
  const devicesRef = useRef<Record<string, DeviceState>>({});
  historyRef.current = history;
  incidentsRef.current = incidents;
  devicesRef.current = devices;

  useEffect(() => {
    AsyncStorage.getItem(HISTORY_KEY).then((raw) => {
      setHistory(parseHistory(raw));
      setHistoryLoaded(true);
    });
  }, []);

  useEffect(() => {
    if (historyLoaded) AsyncStorage.setItem(HISTORY_KEY, JSON.stringify(history));
  }, [history, historyLoaded]);

  useEffect(() => {
    loadSettings().then(setSettings);
  }, [reloadKey]);

  const configured = !!settings && !!settings.brokerUrl && !!settings.username && !!settings.password && parsePids(settings.pids).length > 0;

  const flush = useCallback(() => {
    const c = client.current?.client();
    if (!c || !c.client.connected) return;
    for (const e of pendingFeedback(historyRef.current)) {
      const fbId = e.fbId!;
      if (inflight.current.has(fbId)) continue;
      inflight.current.add(fbId);
      const missed = e.kind === "missed";
      const fb = {
        id: fbId,
        incident_id: missed ? "" : e.id,
        label: e.label!,
        event_ts: missed ? e.start_ts : 0,
        event_t_dev: missed ? estimateTDev(devicesRef.current[e.pid]?.hb, e.start_ts) : 0,
      };
      withTimeout(c.publishFeedback(e.pid, fb), SEND_TIMEOUT_MS)
        .then(() => setHistory((h) => markSent(h, fbId)))
        .catch(() => {})
        .finally(() => inflight.current.delete(fbId));
    }
  }, []);

  useEffect(() => {
    if (!settings || !configured) {
      setStatus("closed");
      return;
    }
    const handle = caregiverConnection.acquire(
      { url: settings.brokerUrl, username: settings.username, password: settings.password, pids: parsePids(settings.pids) },
      {
        onStatus: (st, d) => {
          setStatus(st);
          if (st === "connected") {
            setDetail("");
            flush();
          } else if (d) setDetail(d);
        },
        onMessage: (m) => {
          if (m.kind === "incident") {
            if (isReconnect(incidentsRef.current[m.msg.id], m.msg)) setReconnectPid(m.msg.pid);
            setIncidents((p) => applyIncident(p, m.msg));
            setHistory((h) => upsertIncident(h, m.msg));
          }
          if (m.kind !== "alarm") setDevices((p) => applyDevice(p, m, Date.now()));
        },
        onError: (e) => setDetail(e.message),
      },
    );
    client.current = handle;
    return () => {
      handle.release();
      if (client.current === handle) client.current = undefined;
    };
  }, [settings, configured, flush]);

  useEffect(() => {
    if (!reconnectPid) return;
    const t = setTimeout(() => setReconnectPid(undefined), RECONNECT_NOTICE_S * 1000);
    return () => clearTimeout(t);
  }, [reconnectPid]);

  useEffect(() => {
    if (status === "connected") flush();
  }, [history, status, flush]);

  const rank = settings?.rank ?? 1;

  const value = useMemo<Store>(
    () => ({
      ready: !!settings && historyLoaded,
      configured,
      settings,
      status,
      detail,
      incidents,
      devices,
      history,
      alarm: activeAlarm(incidents, acked, rank),
      lostAlert: activeDeviceLost(incidents, acked, rank),
      forwarded: pendingForwarded(incidents, acked, rank),
      rank,
      reconnectPid,
      reload: () => {
        caregiverConnection.retry();
        setReloadKey((k) => k + 1);
      },
      async ack(inc) {
        const c = client.current?.client();
        if (!c) throw new Error("Could not send: no connection");
        await withTimeout(c.publishAck(inc.pid, inc.id), SEND_TIMEOUT_MS);
        setAcked((p) => ({ ...p, [inc.id]: true }));
        setHistory((h) => markAcked(h, inc.id, settings?.username ?? "", now()));
      },
      label: (id, label) => setHistory((h) => setLabel(h, id, label, newId())),
      reportMissed: (pid, eventTs) => setHistory((h) => addMissed(h, pid, eventTs, newId())),
    }),
    [settings, historyLoaded, configured, status, detail, incidents, devices, history, acked, reconnectPid, rank],
  );

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useNow(intervalMs = 1000) {
  const [t, setT] = useState(Date.now());
  useEffect(() => {
    const i = setInterval(() => setT(Date.now()), intervalMs);
    return () => clearInterval(i);
  }, [intervalMs]);
  return t;
}
