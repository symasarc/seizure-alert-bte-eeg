"""Shared helpers for the measurement scripts (Step 11): temporary broker, controllable cloud server, MQTT tap,
statistics, result files and the seizure-segment replay harness. All measurements use an anonymous temporary
Mosquitto on a free local port; nothing here touches the regular broker or its users file."""
import csv
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import paho.mqtt.client as mqtt

os.environ["MQTT_USERS_FILE"] = str(Path(tempfile.gettempdir()) / "no_such_mqtt_users_file")   # anonymous broker

from seizure_iot import config, seizeit2                                    # noqa: E402
from seizure_iot.system import messages as m, mqtt_auth                      # noqa: E402
from seizure_iot.system.cloud import create_app, personalize                 # noqa: E402
from seizure_iot.system.gateway import Gateway, http_cloud                   # noqa: E402

OUT = config.RESULTS / "measure"
SCRIPTS = Path(__file__).resolve().parent
PY = sys.executable
TOKEN = "gateway-secret"
TOL_S = 60.0


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def wait_port(port, timeout=10.0):
    t = time.time()
    while time.time() - t < timeout:
        try:
            socket.create_connection(("127.0.0.1", port), 0.5).close()
            return True
        except OSError:
            time.sleep(0.05)
    return False


class Broker:
    """Anonymous temporary Mosquitto. stop() kills only this process (by PID)."""

    def __init__(self, port=None):
        self.port = port or free_port()
        self.dir = Path(tempfile.mkdtemp(prefix="meas_broker_"))
        (self.dir / "m.conf").write_text(f"listener {self.port} 127.0.0.1\nallow_anonymous true\n")
        self.proc = None

    def start(self):
        exe = mqtt_auth.find_mosquitto()
        self.proc = subprocess.Popen([exe, "-c", str(self.dir / "m.conf")], stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        if not wait_port(self.port):
            raise RuntimeError("temporary mosquitto did not start")
        return self

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()

    def __enter__(self):
        return self.start()

    def __exit__(self, *a):
        self.stop()


class Cloud:
    """In-process cloud API that can be stopped and restarted on the same port and DB. on_ingest(kind, body, t)."""

    def __init__(self, db_path, on_ingest=None):
        self.port = free_port()
        self.app = create_app(db_path, on_feedback=personalize)
        self.store = self.app.state.store
        real = self.store.ingest

        def ingest(kind, body):
            r = real(kind, body)
            if on_ingest:
                on_ingest(kind, body, time.perf_counter())
            return r

        self.store.ingest = ingest
        self.srv = self.thread = None

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def start(self):
        import uvicorn
        self.srv = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="error"))
        self.thread = threading.Thread(target=self.srv.run, daemon=True)
        self.thread.start()
        while not self.srv.started:
            time.sleep(0.02)
        return self

    def stop(self):
        if self.srv:
            self.srv.should_exit = True
            self.thread.join(10)
            self.srv = None


class Proxy:
    """TCP proxy to the broker. drop=True discards all traffic in both directions but keeps the sockets open
    (silent link loss: no FIN/RST reaches either side)."""

    def __init__(self, target_port):
        self.target, self.drop, self.socks = target_port, False, []
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(8)
        self.port = self.srv.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                c, _ = self.srv.accept()
                u = socket.create_connection(("127.0.0.1", self.target))
            except OSError:
                return
            self.socks += [c, u]
            threading.Thread(target=self._pipe, args=(c, u), daemon=True).start()
            threading.Thread(target=self._pipe, args=(u, c), daemon=True).start()

    def _pipe(self, a, b):
        try:
            while d := a.recv(65536):
                if not self.drop:
                    b.sendall(d)
        except OSError:
            pass

    def close(self):
        for x in [self.srv, *self.socks]:
            try:
                x.close()
            except OSError:
                pass


class Tap:
    """Subscribes to patient/# and records (wall time, topic, payload size, qos)."""

    def __init__(self, host, port, flt="patient/#"):
        self.msgs = []
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"tap-{time.time_ns()}")
        ready = threading.Event()
        self.c.on_connect = lambda c, *a: (c.subscribe(flt, qos=1), ready.set())
        self.c.on_message = self._on
        self.c.connect(host, port)
        self.c.loop_start()
        ready.wait(5)
        time.sleep(0.2)

    def _on(self, c, u, msg):
        kind = ""
        if msg.topic.endswith("/incident") and msg.payload:
            d = json.loads(msg.payload)
            kind = f"{d['type']}/{d['state']}"
        self.msgs.append((time.time(), msg.topic, len(msg.payload), msg.qos, kind))

    def close(self):
        self.c.loop_stop()
        self.c.disconnect()


def mqtt_wire(topic, payload_len, qos):
    """Approximate MQTT 3.1.1 bytes for one PUBLISH (+ PUBACK for QoS 1)."""
    rem = 2 + len(topic) + (2 if qos else 0) + payload_len
    return 1 + (1 if rem < 128 else 2 if rem < 16384 else 3) + rem + (4 if qos else 0)


def stats(x):
    a = np.asarray(x, float)
    if not len(a):
        return {"n": 0}
    return {"n": int(len(a)), "mean": round(float(a.mean()), 2), "p50": round(float(np.percentile(a, 50)), 2),
            "p99": round(float(np.percentile(a, 99)), 2), "max": round(float(a.max()), 2)}


def table(rows, cols):
    w = [max(len(str(c)), *(len(str(r.get(c, ""))) for r in rows)) for c in cols]
    line = lambda r: "  ".join(str(r.get(c, "")).ljust(n) for c, n in zip(cols, w))
    print(line({c: c for c in cols}))
    for r in rows:
        print(line(r))


def save(name, obj, csv_rows=None):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1), encoding="utf-8")
    if csv_rows:
        fields = list(dict.fromkeys(k for r in csv_rows for k in r))
        with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(csv_rows)
    print(f"written: {OUT / (name + '.json')}")


def conn_client(host, port, cid, subs=(), on_message=None, will=None):
    ready = threading.Event()
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cid)
    if will:
        c.will_set(*will)
    c.on_connect = lambda cl, *a: ([cl.subscribe(t, qos=1) for t in subs], ready.set())
    if on_message:
        c.on_message = on_message
    c.connect(host, port, keepalive=10)
    c.loop_start()
    ready.wait(5)
    return c


def pick_segments(before=600.0, after=180.0, warm=300.0):
    """Round-robin over validation subjects: first seizure of each recording with seizures -> replay segment."""
    per = {}
    for r in seizeit2.list_recordings(split="val"):
        if r.n_seizures:
            per.setdefault(r.subject, []).append(r)
    out, rnd = [], 0
    while any(len(v) > rnd for v in per.values()):
        for sub in sorted(per):
            if len(per[sub]) > rnd:
                r = per[sub][rnd]
                on = min(e.onset for e in r.seizures)
                start = max(0.0, on - before)
                out.append(dict(subject=r.subject, run=r.run, start=start, stop=min(r.duration_s, on + after),
                                warm=min(warm, start),
                                seizures=[(e.onset, e.offset) for e in r.seizures]))
        rnd += 1
    return out


def run_replay(min_alarms=60, speed=60.0, model=None, timeout=3600, gw_speed=1.0, broker_port=None):
    """Replays seizure segments (patch worker process) through broker -> gateway -> caregiver / cloud until
    min_alarms were raised. Returns raw per-event timestamps (time.perf_counter, comparable across processes)."""
    pid = f"m{time.time_ns() % 10**8}"
    segs = pick_segments()
    tmp = Path(tempfile.mkdtemp(prefix="meas_replay_"))
    (tmp / "segs.json").write_text(json.dumps(segs))
    rec = dict(inc_pub={}, gw_rx={}, cg_rx={}, ingest={}, put={}, http={}, caregiver=[])
    first_seen = set()

    with Broker(broker_port) as br:
        host, port = "127.0.0.1", br.port
        cloud = Cloud(tmp / "cloud.db", on_ingest=lambda k, b, t: rec["ingest"].setdefault(f"{k}|{b}", t)).start()
        real_send, get_cfg = http_cloud(cloud.url, TOKEN)

        def send(kind, body):
            t0 = time.perf_counter()
            ok = real_send(kind, body)
            rec["http"].setdefault(f"{kind}|{body}", (t0, time.perf_counter(), len(body)))
            return ok

        gw = Gateway(pid, tmp / "outbox.db", cloud_send=send, cloud_config=get_cfg, host=host, port=port,
                     speed=gw_speed)
        real_put, real_pub, real_alarm = gw.outbox.put, gw.c.publish, gw._on_alarm

        def put(kind, body):
            rec["put"].setdefault(f"{kind}|{body}", time.perf_counter())
            return real_put(kind, body)

        def pub(topic, payload=None, qos=0, retain=False, **kw):
            if topic.endswith("/incident"):
                d = json.loads(payload)
                if d["alarm_ids"]:
                    rec["inc_pub"].setdefault(d["alarm_ids"][-1], time.perf_counter())
            return real_pub(topic, payload, qos, retain, **kw)

        def on_alarm(a):
            rec["gw_rx"].setdefault(a.id, time.perf_counter())
            return real_alarm(a)

        gw.outbox.put, gw.c.publish, gw._on_alarm = put, pub, on_alarm

        def cg_msg(c, u, msg):
            t = time.perf_counter()
            if msg.payload:
                d = json.loads(msg.payload)
                if d.get("alarm_ids"):
                    rec["cg_rx"].setdefault(d["alarm_ids"][-1], t)

        gw.start()
        care = conn_client(host, port, f"caregiver-{pid}", [m.topic(pid, "incident")], cg_msg)
        tap = Tap(host, port)
        out = tmp / "worker.jsonl"
        cmd = [PY, str(SCRIPTS / "measure_patch_worker.py"), "--pid", pid, "--host", host, "--port", str(port),
               "--speed", str(speed), "--segments", str(tmp / "segs.json"), "--out", str(out),
               "--until-alarms", str(min_alarms)]
        if model:
            cmd += ["--model", str(model)]
        t0 = time.time()
        subprocess.run(cmd, check=True, timeout=timeout)
        time.sleep(3.0)
        for _ in range(100):
            if not len(gw.outbox):
                break
            time.sleep(0.2)
        tap.close()
        care.loop_stop()
        care.disconnect()
        gw.stop()
        cloud.stop()
    worker = [json.loads(x) for x in out.read_text().splitlines()]
    return dict(pid=pid, speed=speed, wall_s=time.time() - t0, rec=rec, worker=worker, tap=tap.msgs)
