"""Simulated patch device on MQTT: replays a recording through PatchEngine, publishes alarm/heartbeat/conn,
applies threshold updates from config. If an alarm cannot be delivered (no broker link or no PUBACK within
LOCAL_FALLBACK_S) the patch raises a local alarm itself. Paho reconnects automatically and keeps QoS 1 messages
queued while offline (store-and-forward on the device)."""
import json
import threading
import time
from pathlib import Path

import numpy as np
import paho.mqtt.client as mqtt

from . import messages as m
from .patch import PatchEngine

LOCAL_FALLBACK_S = 2.0
HEARTBEAT_S = 5.0          # device seconds
WARMUP_S = 300.0           # device seconds processed without alarms: the 5 min context must settle after a cold
                           # start (a real patch runs continuously; a replay starting mid-recording does not)
WARMUP_HB_MIN_S = 0.25     # wall seconds between heartbeats during the unpaced warm-up
SUMMARY_S = 3600.0         # device seconds per shadow-threshold summary


def recording_source(rec, start_s=0.0, stop_s=None, chunk_s=1.0, block_s=60.0):
    """Yields (t_dev_end, raw chunk) of chunk_s seconds from a Recording, read in blocks."""
    from .. import seizeit2
    stop_s = rec.duration_s if stop_s is None else min(stop_s, rec.duration_s)
    n = int(round(chunk_s * rec.fs))
    s = max(0.0, start_s)
    while s < stop_s:
        x, _ = seizeit2.load_eeg(rec, s, min(s + block_s, stop_s))
        if x.shape[1] == 0:
            return
        for i in range(0, x.shape[1], n):
            yield s + (i + x[:, i:i + n].shape[1]) / rec.fs, x[:, i:i + n]
        s += block_s


class PatchNode:
    def __init__(self, pid, fs, host="localhost", port=1883, speed=60.0, threshold=None, log_path=None,
                 model_path=None, dataset="seizeit2", warmup_s=WARMUP_S, username=None, password=None):
        self.pid, self.speed, self.warmup_s = pid, speed, warmup_s
        kw = {} if model_path is None else {"model_path": model_path}
        self.engine = PatchEngine(fs, dataset=dataset, threshold=threshold, **kw)
        self.config_version = -1
        self.pace_t0 = None                  # wall time when pacing started (end of warm-up)
        self.log_path = Path(log_path) if log_path else None
        self.events = []
        self.connected = threading.Event()
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"patch-{pid}")
        if username:
            self.c.username_pw_set(username, password)
        self.c.will_set(m.topic(pid, "conn"), m.Conn(pid, state="offline").to_json(), qos=1, retain=True)
        self.c.reconnect_delay_set(1, 10)
        self.c.max_queued_messages_set(10000)
        self.c.on_connect = self._on_connect
        self.c.on_disconnect = lambda *a: self.connected.clear()
        self.c.on_message = self._on_message
        self.host, self.port = host, port

    # --- MQTT callbacks
    def _on_connect(self, client, userdata, flags, rc, props=None):
        if rc.is_failure:
            return
        client.subscribe(m.topic(self.pid, "config"), qos=1)
        self._publish(m.Conn(self.pid, state="online"))
        self.connected.set()

    def _on_message(self, client, userdata, msg):
        try:
            cfg = m.decode(msg.topic, msg.payload)
        except (ValueError, KeyError, json.JSONDecodeError):
            return
        if isinstance(cfg, m.Config) and cfg.version > self.config_version:
            self.config_version = cfg.version
            self.engine.set_threshold(cfg.threshold)
            self._log("config", threshold=cfg.threshold, version=cfg.version)

    # --- helpers
    def _publish(self, msg):
        return self.c.publish(msg.topic, msg.to_json(), qos=msg.QOS, retain=msg.RETAIN)

    def _log(self, kind, **kw):
        e = dict(kind=kind, wall=time.time(), **kw)
        self.events.append(e)
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(e) + "\n")

    def start(self, timeout=10.0):
        self.c.connect_async(self.host, self.port, keepalive=10)
        self.c.loop_start()
        if not self.connected.wait(timeout):
            self._log("connect_timeout")

    def stop(self, clean=True):
        if clean:
            self._publish(m.Conn(self.pid, state="offline")).wait_for_publish(2)
            self.c.disconnect()
        self.c.loop_stop()

    def _alarm(self, step):
        a = m.Alarm(self.pid, t_dev=self.t_off + step.t, prob=step.prob, threshold=self.engine.threshold)
        info = self._publish(a)
        delivered = False
        if self.connected.is_set():
            try:
                info.wait_for_publish(LOCAL_FALLBACK_S)
                delivered = info.is_published()
            except (RuntimeError, ValueError):
                delivered = False
        self._log("alarm", id=a.id, t_dev=a.t_dev, prob=step.prob, ts=a.ts, delivered=delivered)
        if not delivered:
            self._log("local_alarm", id=a.id, t_dev=a.t_dev)

    def _summary(self, t_end):
        if self.sum_start is None or t_end <= self.sum_start:
            return
        th = self.engine.shadow.th
        s = m.Summary(self.pid, t_start=self.sum_start, t_end=t_end, thresholds=[float(x) for x in th],
                      edges=[[round(t, 1) for t in e] for e in self.sum_edges], threshold=self.engine.threshold)
        self._publish(s)
        self._log("summary", t_start=s.t_start, t_end=s.t_end, n_edges=sum(len(e) for e in s.edges))
        self.sum_start, self.sum_edges = t_end, [[] for _ in th]

    def run(self, source):
        """source yields (t_dev_end, chunk). Warm-up runs unpaced; afterwards paced to speed x real time
        (speed=0: as fast as possible). During warm-up heartbeats are sent at a low wall-clock rate only."""
        self.sum_start, self.sum_edges = None, [[] for _ in self.engine.shadow.th]
        self.pace_t0 = None
        pace = None
        t_dev, next_hb = None, None
        prob_max, last_hb_wall = 0.0, 0.0
        warm_hb_s = max(HEARTBEAT_S / self.speed, WARMUP_HB_MIN_S) if self.speed else HEARTBEAT_S
        for t_dev, chunk in source:
            if next_hb is None:
                next_hb = t_dev + HEARTBEAT_S
                self.t_off = t_dev - chunk.shape[1] / self.engine.fs   # engine time 0 = replay start
            for step in self.engine.push(chunk):
                prob_max = max(prob_max, step.prob)
                if step.t < self.warmup_s:
                    continue
                if self.sum_start is None:
                    self.sum_start = self.t_off + step.t
                for i in step.shadow:
                    self.sum_edges[i].append(self.t_off + step.t)
                if step.alarm:
                    self._alarm(step)
            if self.sum_start is not None and t_dev - self.sum_start >= SUMMARY_S:
                self._summary(t_dev)
            if pace is None and t_dev - self.t_off >= self.warmup_s:
                pace, self.pace_t0 = (time.monotonic(), t_dev), time.time()
                next_hb = t_dev + HEARTBEAT_S
            if pace is None:
                now = time.monotonic()
                if now - last_hb_wall >= warm_hb_s:
                    self._publish(m.Heartbeat(self.pid, t_dev=t_dev, prob_max=prob_max,
                                              threshold=self.engine.threshold))
                    last_hb_wall, prob_max = now, 0.0
                continue
            if t_dev >= next_hb:
                self._publish(m.Heartbeat(self.pid, t_dev=t_dev, prob_max=prob_max, threshold=self.engine.threshold))
                next_hb, prob_max = next_hb + HEARTBEAT_S, 0.0
            if self.speed:
                wait = pace[0] + (t_dev - pace[1]) / self.speed - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
        if t_dev is not None:
            self._summary(t_dev)
        return self.events


def synthetic_source(seconds, fs=256, seed=0, amp=30.0):
    g = np.random.default_rng(seed)
    for s in range(int(seconds)):
        yield float(s + 1), g.normal(scale=amp, size=(2, fs))
