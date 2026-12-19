"""Builds dist/phone_gateway.zip (gateway + broker config for Termux). Run: python scripts/make_phone_bundle.py [--cloud-url URL]"""
import argparse
import json
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "seizure_iot"
BROKER = ROOT / "broker"
OUT = ROOT / "dist" / "phone_gateway.zip"
TOP = "phone_gateway"

CONF = """# Phone broker. @DIR@ is replaced by start.sh with the bundle directory.
allow_anonymous false
password_file @DIR@/broker/passwd
acl_file @DIR@/broker/acl
persistence false
log_dest stdout

listener 1883
"""

START = r"""#!/data/data/com.termux/files/usr/bin/bash
cd "$(dirname "$0")" || exit 1
DIR="$(pwd)"
export MQTT_USERS_FILE="$DIR/broker/users.local"
termux-wake-lock 2>/dev/null
chmod 600 broker/passwd broker/acl broker/users.local 2>/dev/null
sed "s|@DIR@|$DIR|g" broker/mosquitto.conf > broker/mosquitto.run.conf
mosquitto -c broker/mosquitto.run.conf > broker/mosquitto.log 2>&1 &
echo $! > broker/mosquitto.pid
python ws_mqtt_bridge.py > broker/ws_bridge.log 2>&1 &
echo $! > broker/ws_bridge.pid
sleep 1
echo "Phone addresses:"
(ip -4 addr 2>/dev/null || ifconfig 2>/dev/null) | grep -o 'inet [0-9.]*' | grep -v ' 127\.'
python run_gateway.py --pid "${1:-demo}" --host 127.0.0.1 --verbose "${@:2}"
"""

STOP = r"""#!/data/data/com.termux/files/usr/bin/bash
cd "$(dirname "$0")" || exit 1
PATTERNS="run_gateway.py ws_mqtt_bridge.py mosquitto.run.conf"
pids_of() {
  pgrep -f "$1" 2>/dev/null || ps -ef 2>/dev/null | grep -F "$1" | grep -v grep | awk '{print $2}'
}
kill_all() {
  for p in $PATTERNS; do
    for pid in $(pids_of "$p"); do [ "$pid" != "$$" ] && kill "$1" "$pid" 2>/dev/null; done
  done
}
for f in broker/ws_bridge.pid broker/mosquitto.pid; do
  [ -f "$f" ] && kill "$(cat "$f")" 2>/dev/null
done
kill_all -TERM
sleep 1
kill_all -KILL
sleep 0.3
rm -f broker/mosquitto.pid broker/ws_bridge.pid
termux-wake-unlock 2>/dev/null
left=""
for p in $PATTERNS; do
  for pid in $(pids_of "$p"); do [ "$pid" != "$$" ] && left="$left $p:$pid"; done
done
if [ -n "$left" ]; then echo "still running:$left"; else echo "all stopped (nothing left)"; fi
"""

START_CLOUD = r"""#!/data/data/com.termux/files/usr/bin/bash
cd "$(dirname "$0")" || exit 1
PID="${1:-demo}"
URL="${SA_CLOUD_URL:-@CLOUD_URL@}"
if [ -z "$URL" ]; then echo "error: set SA_CLOUD_URL" >&2; exit 1; fi
if [ -n "$SA_GATEWAY_TOKEN" ]; then
  SRC="environment"
elif [ -s gateway_token.txt ]; then
  SA_GATEWAY_TOKEN="$(tr -d '\r\n ' < gateway_token.txt)"; SRC="gateway_token.txt (bundle)"
elif [ -s "$HOME/storage/downloads/gateway_token.txt" ]; then
  SA_GATEWAY_TOKEN="$(tr -d '\r\n ' < "$HOME/storage/downloads/gateway_token.txt")"; SRC="~/storage/downloads/gateway_token.txt"
else
  echo "error: no gateway token (set SA_GATEWAY_TOKEN or provide gateway_token.txt)" >&2
  exit 1
fi
export SA_GATEWAY_TOKEN
echo "Cloud URL: $URL"
echo "Token source: $SRC"
exec bash start.sh "$PID" --cloud "$URL"
"""

README = """Copy phone_gateway.zip to the phone (Downloads folder).
In Termux: pkg install python mosquitto unzip && pip install paho-mqtt websockets
Run termux-setup-storage once and allow access.
cd ~ && unzip -o ~/storage/downloads/phone_gateway.zip
cd phone_gateway
bash start.sh demo      (argument is the patient id)
Point the PC patch simulation at the phone IP printed by start.sh, port 1883.
Cloud forwarding: SA_GATEWAY_TOKEN=<token> bash start.sh demo --cloud http://<pc-ip>:8000
Cloud forwarding (token + cloud URL built in): bash start_cloud.sh demo
Stop with Ctrl+C, then bash stop.sh
Caregiver app (MQTT over WebSocket) connects to port 9001 (ws_mqtt_bridge.py, TCP 1883 stays plain).
Logs: broker/mosquitto.log, broker/ws_bridge.log. Outbox: outbox_<pid>.db
The bundle contains broker passwords: do not share it.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud-url", default=os.environ.get("SA_CLOUD_URL", ""), help="cloud URL baked into start_cloud.sh (default: $SA_CLOUD_URL, may stay empty)")
    args = ap.parse_args()
    for f in ("passwd", "acl"):
        if (BROKER / f).stat().st_mtime < (BROKER / "users.local").stat().st_mtime:
            print(f"warning: broker/{f} is older than users.local; run broker/make_auth.py first")
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        def add(src, name):
            z.write(src, f"{TOP}/{name}")

        def put(name, text, mode=0o644):
            zi = zipfile.ZipInfo(f"{TOP}/{name}", (2026, 1, 1, 0, 0, 0))
            zi.external_attr = mode << 16
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, text.replace("\r\n", "\n").encode("utf-8"))

        add(SRC / "__init__.py", "seizure_iot/__init__.py")
        add(SRC / "system" / "__init__.py", "seizure_iot/system/__init__.py")
        for f in ("messages", "gateway", "mqtt_auth"):
            add(SRC / "system" / f"{f}.py", f"seizure_iot/system/{f}.py")
        add(ROOT / "scripts" / "run_gateway.py", "run_gateway.py")
        add(ROOT / "scripts" / "ws_mqtt_bridge.py", "ws_mqtt_bridge.py")
        for f in ("passwd", "acl", "users.local"):
            add(BROKER / f, f"broker/{f}")
        put("broker/mosquitto.conf", CONF)
        put("start.sh", START, 0o755)
        put("stop.sh", STOP, 0o755)
        put("start_cloud.sh", START_CLOUD.replace("@CLOUD_URL@", args.cloud_url), 0o755)
        try:
            token = json.loads((BROKER / "cloud_tokens.local").read_text(encoding="utf-8"))["gateway"]
            put("gateway_token.txt", token + "\n", 0o600)
        except (OSError, KeyError, ValueError) as e:
            print(f"warning: gateway_token.txt skipped ({e})")
        put("README_PHONE.txt", README)
    print(f"wrote {OUT}")
    print("WARNING: the zip contains broker passwords; do not share or commit it.")


if __name__ == "__main__":
    main()
