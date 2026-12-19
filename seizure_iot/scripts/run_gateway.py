"""Standalone phone gateway. Example: python scripts/run_gateway.py --pid demo --host 127.0.0.1 --verbose
Needs only paho-mqtt and the standard library. Cloud token: env SA_GATEWAY_TOKEN."""
import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "src"):
    if (_p / "seizure_iot").is_dir():
        sys.path.insert(0, str(_p))
        break
if (HERE / "broker" / "users.local").exists():
    os.environ.setdefault("MQTT_USERS_FILE", str(HERE / "broker" / "users.local"))

from seizure_iot.system import mqtt_auth
from seizure_iot.system.gateway import Gateway, http_cloud


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", required=True)
    ap.add_argument("--outbox", default=None, help="SQLite outbox path (default ./outbox_<pid>.db)")
    ap.add_argument("--cloud", default=None, help="cloud API base URL")
    ap.add_argument("--verbose", action="store_true", help="print gateway log")
    mqtt_auth.add_broker_args(ap)
    a = ap.parse_args()

    kw = {}
    if a.cloud:
        token = os.environ.get("SA_GATEWAY_TOKEN")
        if not token:
            token = "gateway-secret"
            print("warning: SA_GATEWAY_TOKEN not set, using the default token", flush=True)
        kw["cloud_send"], kw["cloud_config"] = http_cloud(a.cloud, token)
    log = (lambda k, **v: print("[gw]", k, v, flush=True)) if a.verbose else None
    gw = Gateway(a.pid, a.outbox or f"outbox_{a.pid}.db", host=a.host, port=a.port, speed=1.0, log=log, **kw,
                 **mqtt_auth.credentials("gateway"))
    gw.start()
    print(f"gateway {a.pid} -> mqtt {a.host}:{a.port}" + (f", cloud {a.cloud}" if a.cloud else ""), flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    gw.stop()
    print("gateway stopped", flush=True)


if __name__ == "__main__":
    main()
