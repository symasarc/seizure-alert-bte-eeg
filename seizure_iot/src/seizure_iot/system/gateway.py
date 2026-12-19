"""Phone layer (fog gateway) for one patient. Works on the home network without internet:
- alarms within MERGE_S (device time) become one incident -> published to caregivers (app, dashboard)
- no ack within ESCALATE_S -> escalate to the next caregiver level (up to MAX_LEVEL)
- patch Last Will (conn offline) or no heartbeat for HEARTBEAT_TIMEOUT_S -> 'device_lost' incident;
  unacked for DEVICE_LOST_ESCALATE_S -> escalated (level 1); closed again when the patch is back
- incidents and caregiver feedback go to the cloud through a persistent outbox (store-and-forward)
Timers are in device seconds; with a replay at `speed` x real time they run speed x faster."""
import collections
import json
import sqlite3
import threading
import time

import paho.mqtt.client as mqtt

from . import messages as m

MERGE_S = 120.0
ESCALATE_S = 60.0
MAX_LEVEL = 2
HEARTBEAT_TIMEOUT_S = 15.0
HEARTBEAT_TIMEOUT_MIN_WALL_S = 1.0   # accelerated replays: disk reads can pause the patch longer than 15 s / speed
CLOSE_AFTER_S = 300.0
DEVICE_LOST_ESCALATE_S = 600.0
RESTART_BACKOFF_S = 5.0
CONFIG_POLL_S = 30.0      # wall seconds between config checks with the cloud


def http_cloud(base_url, token, timeout=3.0):
    """Returns (send(kind, body) -> bool, get_config(pid) -> dict | None) talking to the cloud API.
    send() is False on network errors, 5xx and auth errors 401/403 (kept in outbox, retried: a wrong token must not
    silently delete data); only a malformed message (400/422) is dropped."""
    import urllib.error
    import urllib.request

    def call(method, path, data=None):
        req = urllib.request.Request(base_url.rstrip("/") + path, method=method,
                                     data=None if data is None else json.dumps(data).encode(),
                                     headers={"X-Token": token, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")

    def send(kind, body):
        try:
            return call("POST", "/ingest", {"kind": kind, "body": body})[0] == 200
        except urllib.error.HTTPError as e:
            return e.code in (400, 422)
        except (urllib.error.URLError, OSError, TimeoutError):
            return False

    def get_config(pid):
        try:
            return call("GET", f"/patients/{pid}/config")[1]
        except (urllib.error.URLError, OSError, TimeoutError, ValueError):
            return None

    return send, get_config


class Outbox:
    """Persistent FIFO queue (SQLite). flush() sends in order with send(kind, body) -> bool; stops at first failure."""

    def __init__(self, path):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS outbox (id INTEGER PRIMARY KEY, kind TEXT, body TEXT, ts REAL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT)")
        self.db.commit()
        self.lock = threading.Lock()

    def set_state(self, key, value):
        with self.lock:
            if value is None:
                self.db.execute("DELETE FROM state WHERE key = ?", (key,))
            else:
                self.db.execute("INSERT OR REPLACE INTO state (key, value) VALUES (?, ?)", (key, value))
            self.db.commit()

    def get_state(self, key):
        with self.lock:
            row = self.db.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, kind, body):
        with self.lock:
            self.db.execute("INSERT INTO outbox (kind, body, ts) VALUES (?, ?, ?)", (kind, body, time.time()))
            self.db.commit()

    def __len__(self):
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM outbox").fetchone()[0]

    def flush(self, send):
        sent = 0
        while True:
            with self.lock:
                row = self.db.execute("SELECT id, kind, body FROM outbox ORDER BY id LIMIT 1").fetchone()
            if row is None:
                return sent
            try:
                ok = send(row[1], row[2])
            except Exception:
                ok = False
            if not ok:
                return sent
            with self.lock:
                self.db.execute("DELETE FROM outbox WHERE id = ?", (row[0],))
                self.db.commit()
            sent += 1

    def close(self):
        self.db.close()


class Gateway:
    def __init__(self, pid, outbox_path, cloud_send=None, host="localhost", port=1883, speed=1.0, log=None,
                 cloud_config=None, username=None, password=None):
        self.pid, self.speed = pid, max(speed, 1e-9)
        self.outbox = Outbox(outbox_path)
        self.cloud_send = cloud_send
        self.cloud_config = cloud_config      # pid -> {"threshold", "version", "reason"} | None
        self.config_version = 0
        self.log = log or (lambda *a, **k: None)
        self.incident = self._restore_incident()
        self.lost_inc = self._restore_incident("lost_incident")
        self.last_hb = None           # wall time of last heartbeat / conn online
        self.device_lost = self.lost_inc is not None
        self.lock = threading.RLock()
        self.stop_evt = threading.Event()
        self.host, self.port = host, port
        self._credentials = (username, password)
        self.connected = threading.Event()
        self._last_restart = 0.0
        self._seen_alarms = collections.deque(maxlen=256)
        self.c = self._make_client()

    def _make_client(self):
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"gateway-{self.pid}",
                        clean_session=False)
        if self._credentials[0]:
            c.username_pw_set(*self._credentials)
        c.reconnect_delay_set(1, 10)
        c.on_connect = self._on_connect
        c.on_message = self._on_message
        return c

    def _start_client(self):
        self.c.connect_async(self.host, self.port, keepalive=10)
        self.c.loop_start()

    def _close_client(self):
        for fn in (self.c.loop_stop, self.c.disconnect):
            try:
                fn()
            except (OSError, ValueError, RuntimeError, AttributeError):
                pass

    def _watchdog(self):
        t = getattr(self.c, "_thread", False)
        if t is not None and (t is False or t.is_alive()):
            return
        if time.time() - self._last_restart < RESTART_BACKOFF_S:
            return
        self._last_restart = time.time()
        self.log("mqtt_restart")
        self._close_client()
        self.connected.clear()
        self.c = self._make_client()
        self._start_client()

    def _restore_incident(self, key="incident"):
        raw = self.outbox.get_state(key)
        if not raw:
            return None
        try:
            inc = m.Incident.from_json(raw)
        except (ValueError, KeyError, TypeError):
            return None
        if inc.state == "closed":
            return None
        inc.opened = inc.start_ts
        return inc

    def wall(self, device_s):
        return device_s / self.speed

    # --- MQTT
    def _on_connect(self, client, userdata, flags, rc, props=None):
        if rc.is_failure:
            return
        for k in ("alarm", "heartbeat", "conn", "ack", "feedback", "summary"):
            client.subscribe(m.topic(self.pid, k), qos=1)
        self.connected.set()

    def _on_message(self, client, userdata, msg):
        if not msg.payload:
            return
        try:
            x = m.decode(msg.topic, msg.payload)
        except (ValueError, KeyError):
            return
        with self.lock:
            if isinstance(x, m.Alarm):
                self._on_alarm(x)
            elif isinstance(x, m.Heartbeat):
                self._alive()
            elif isinstance(x, m.Conn):
                self._alive() if x.state == "online" else self._lost("last_will")
            elif isinstance(x, m.Ack):
                self._on_ack(x)
            elif isinstance(x, (m.Feedback, m.Summary)):
                self.outbox.put(x.KIND, x.to_json())

    def _publish(self, msg):
        self.c.publish(msg.topic, msg.to_json(), qos=msg.QOS, retain=msg.RETAIN)
        if isinstance(msg, m.Incident):
            self.outbox.put("incident", msg.to_json())
            if msg.type == "seizure" and msg is self.incident:
                self.outbox.set_state("incident", None if msg.state == "closed" else msg.to_json())
            elif msg.type == "device_lost" and msg is self.lost_inc:
                self.outbox.set_state("lost_incident", None if msg.state == "closed" else msg.to_json())
        self.log("publish", kind=msg.KIND, **({"state": msg.state, "type": msg.type, "n": msg.n_alarms}
                                              if isinstance(msg, m.Incident) else {}))

    # --- logic (called under lock)
    def _on_alarm(self, a):
        known = self.incident.alarm_ids if self.incident else ()
        if a.id in self._seen_alarms or a.id in known:
            return
        self._seen_alarms.append(a.id)
        now = time.time()
        inc = self.incident
        if inc and inc.state != "closed" and now - inc.last_ts <= self.wall(MERGE_S):
            inc.n_alarms += 1
            inc.alarm_ids.append(a.id)
            inc.last_ts, inc.t_dev_last = now, a.t_dev
        else:
            if inc and inc.state != "closed":             # a new incident ends the previous one
                inc.state, inc.ts = "closed", now
                self._publish(inc)
            inc = self.incident = m.Incident(self.pid, type="seizure", start_ts=now, last_ts=now, n_alarms=1,
                                             alarm_ids=[a.id], t_dev_start=a.t_dev, t_dev_last=a.t_dev)
            inc.opened = now
        inc.ts = now
        self._publish(inc)
        self.log("alarm_in", alarm_id=a.id, latency_ms=1000 * (now - a.ts))

    def _on_ack(self, ack):
        for inc in (self.incident, self.lost_inc):
            if inc and inc.id == ack.incident_id and inc.state in ("open", "escalated"):
                inc.state, inc.ts = "acked", time.time()
                self._publish(inc)

    def _alive(self):
        self.last_hb = time.time()
        if self.device_lost:
            self.device_lost = False
            lost, self.lost_inc = self.lost_inc, None
            if lost:
                lost.state, lost.ts, lost.last_ts = "closed", self.last_hb, self.last_hb
                self._publish(lost)
                self.outbox.set_state("lost_incident", None)
            self._publish(m.Incident(self.pid, type="device_back", state="closed", start_ts=self.last_hb,
                                     last_ts=self.last_hb))

    def _lost(self, why):
        if not self.device_lost:
            self.device_lost = True
            now = time.time()
            inc = self.lost_inc = m.Incident(self.pid, type="device_lost", start_ts=now, last_ts=now)
            inc.opened = now
            self._publish(inc)
            self.log("device_lost", why=why)

    def _tick(self):
        now = time.time()
        inc = self.incident
        if inc and inc.state in ("open", "escalated"):
            due = getattr(inc, "opened", inc.start_ts) + self.wall(ESCALATE_S) * (inc.level + 1)
            if now >= due and inc.level < MAX_LEVEL:
                inc.level += 1
                inc.state, inc.ts = "escalated", now
                self._publish(inc)
        if inc and inc.state != "closed" and now - inc.last_ts >= self.wall(CLOSE_AFTER_S):
            inc.state, inc.ts = "closed", now
            self._publish(inc)
        lost = self.lost_inc
        if lost and lost.state == "open" and now >= lost.opened + self.wall(DEVICE_LOST_ESCALATE_S):
            lost.level, lost.state, lost.ts = 1, "escalated", now
            self._publish(lost)
        hb_timeout = max(self.wall(HEARTBEAT_TIMEOUT_S), HEARTBEAT_TIMEOUT_MIN_WALL_S)
        if self.last_hb is not None and not self.device_lost and now - self.last_hb > hb_timeout:
            self._lost("heartbeat_timeout")

    # --- run
    def start(self, timeout=10.0):
        self._start_client()
        self.connected.wait(timeout)
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _check_config(self):
        cfg = self.cloud_config(self.pid)
        if cfg and cfg.get("threshold") is not None and cfg.get("version", 0) > self.config_version:
            self.config_version = cfg["version"]
            self._publish(m.Config(self.pid, threshold=cfg["threshold"], version=cfg["version"],
                                   reason=cfg.get("reason") or ""))
            self.log("config_push", threshold=cfg["threshold"], version=cfg["version"])

    def _loop(self):
        next_flush = next_cfg = 0.0
        while not self.stop_evt.wait(min(0.1, max(self.wall(1.0), 0.01))):
            self._watchdog()
            with self.lock:
                self._tick()
            if self.cloud_send and time.time() >= next_flush:
                n = self.outbox.flush(self.cloud_send)
                if n:
                    self.log("outbox_flush", n=n)
                next_flush = time.time() + (0.2 if n or not len(self.outbox) else 2.0)
            if self.cloud_config and time.time() >= next_cfg:
                self._check_config()
                next_cfg = time.time() + CONFIG_POLL_S

    def stop(self):
        self.stop_evt.set()
        self.thread.join(2)
        self._close_client()
        self.outbox.close()
