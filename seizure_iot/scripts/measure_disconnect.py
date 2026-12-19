"""Step 11d: time until the phone layer reports 'device_lost' (measured at the caregiver client), real timeouts
(gateway speed 1: heartbeat timeout 15 s, MQTT keepalive 10 s).
 kill          patch process killed abruptly (TerminateProcess): OS closes the socket, broker publishes the Last Will
 heartbeat     TCP stays up (keepalive pings continue) but heartbeats stop: gateway heartbeat timeout
 silent_link   link silently dropped (no FIN/RST, proxy discards traffic): broker keepalive expiry (1.5 x 10 s)
               vs gateway heartbeat timeout, whichever comes first
Example: python scripts/measure_disconnect.py --trials 10"""
import argparse
import random
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from measure_common import PY, SCRIPTS, Broker, Proxy, conn_client, save, stats, table
from seizure_iot.system import messages as m
from seizure_iot.system.gateway import HEARTBEAT_TIMEOUT_S, Gateway
from seizure_iot.system.patch_node import HEARTBEAT_S, PatchNode, synthetic_source


class Probe:
    """Gateway + caregiver client for one pid; records when device_lost reaches the caregiver."""

    def __init__(self, host, port, pid):
        self.pid, self.lost, self.why, self.evt = pid, None, None, threading.Event()
        self.gw = Gateway(pid, Path(tempfile.mkdtemp(prefix="meas_dc_")) / "ob.db", host=host, port=port, speed=1.0,
                          log=self._log)
        self.gw.start()
        self.care = conn_client(host, port, f"caregiver-{pid}", [m.topic(pid, "incident")], self._on)

    def _log(self, event, **kw):
        if event == "device_lost":
            self.why = kw.get("why")

    def _on(self, c, u, msg):
        t = time.perf_counter()
        if msg.payload and m.decode(msg.topic, msg.payload).type == "device_lost" and self.lost is None:
            self.lost = t
            self.evt.set()

    def wait_alive(self, timeout=30):
        t = time.time()
        while self.gw.last_hb is None and time.time() - t < timeout:
            time.sleep(0.05)
        return self.gw.last_hb is not None

    def get_why(self, timeout=1.0):
        t = time.time()
        while self.why is None and time.time() - t < timeout:
            time.sleep(0.02)
        return self.why

    def close(self):
        self.care.loop_stop()
        self.gw.stop()


def trial_kill(host, port, i):
    pid = f"k{i}x{time.time_ns() % 10**7}"
    pr = Probe(host, port, pid)
    errf = open(Path(tempfile.mkdtemp(prefix="meas_dc_log_")) / f"worker_{pid}.err", "w")
    p = subprocess.Popen([PY, str(SCRIPTS / "measure_patch_worker.py"), "--idle", "--pid", pid, "--host", host,
                          "--port", str(port)], stdout=subprocess.DEVNULL, stderr=errf)
    alive = pr.wait_alive()
    time.sleep(HEARTBEAT_S + random.uniform(0, HEARTBEAT_S))
    t_kill = time.perf_counter()
    p.kill()
    ok = pr.evt.wait(40)
    why = (pr.get_why() if ok else pr.why) if alive else "worker_not_alive"
    r = dict(mode="kill", trial=i, detect_s=(pr.lost - t_kill) if ok else None, why=why, worker_stderr=errf.name)
    p.wait()
    errf.close()
    pr.close()
    return r


def trial_heartbeat(host, port, i):
    pid = f"h{i}x{time.time_ns() % 10**7}"
    pr = Probe(host, port, pid)
    c = conn_client(host, port, f"patch-{pid}", will=(m.topic(pid, "conn"), m.Conn(pid, state="offline").to_json(), 1, True))
    c.publish(m.topic(pid, "conn"), m.Conn(pid, state="online").to_json(), qos=1, retain=True)
    pr.wait_alive()
    t_hb = time.perf_counter()
    for _ in range(2 + i % 2):
        c.publish(m.topic(pid, "heartbeat"), m.Heartbeat(pid).to_json(), qos=0)
        t_hb = time.perf_counter()
        time.sleep(HEARTBEAT_S)
    gap = random.uniform(0, HEARTBEAT_S)
    time.sleep(gap)
    t_stop = time.perf_counter()
    ok = pr.evt.wait(40)
    r = dict(mode="heartbeat", trial=i, detect_s=(pr.lost - t_stop) if ok else None,
             since_last_heartbeat_s=(pr.lost - t_hb) if ok else None, why=pr.get_why() if ok else pr.why)
    c.disconnect()
    c.loop_stop()
    pr.close()
    return r


def trial_silent(host, port, i):
    pid = f"s{i}x{time.time_ns() % 10**7}"
    proxy = Proxy(port)
    pr = Probe(host, port, pid)
    node = PatchNode(pid, 256, host, proxy.port, speed=1.0, warmup_s=0)
    node.start()
    threading.Thread(target=node.run, args=(synthetic_source(80),), daemon=True).start()
    pr.wait_alive()
    time.sleep(HEARTBEAT_S + random.uniform(0, HEARTBEAT_S))
    proxy.drop = True
    t_cut = time.perf_counter()
    ok = pr.evt.wait(40)
    r = dict(mode="silent_link", trial=i, detect_s=(pr.lost - t_cut) if ok else None, why=pr.get_why() if ok else pr.why)
    node.c.loop_stop()
    proxy.close()
    pr.close()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    a = ap.parse_args()
    res = []
    with Broker() as br:
        host, port = "127.0.0.1", br.port
        for i in range(a.trials):
            res.append(trial_kill(host, port, i))
        with ThreadPoolExecutor(2 * a.trials) as ex:
            fs = [ex.submit(f, host, port, i) for f in (trial_heartbeat, trial_silent) for i in range(a.trials)]
            res += [f.result() for f in fs]
    summ = []
    for mode in ("kill", "heartbeat", "silent_link"):
        r = [x for x in res if x["mode"] == mode]
        d = [x["detect_s"] for x in r if x["detect_s"] is not None]
        why = {}
        for x in r:
            why[x["why"]] = why.get(x["why"], 0) + 1
        summ.append(dict(mode=mode, trials=len(r), detected=len(d), mean_s=round(sum(d) / len(d), 2) if d else None,
                         max_s=round(max(d), 2) if d else None, min_s=round(min(d), 2) if d else None, why=why))
    table(summ, ["mode", "trials", "detected", "min_s", "mean_s", "max_s", "why"])
    print(f"gateway heartbeat timeout {HEARTBEAT_TIMEOUT_S} s, patch heartbeat every {HEARTBEAT_S} s, keepalive 10 s")
    save("disconnect", dict(summary=summ, trials=res), res)


if __name__ == "__main__":
    main()
