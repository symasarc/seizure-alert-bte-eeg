"""MQTT users, ACL generation and client credentials.
Users file (untracked, one per line): `name password [pid,pid]`. Roles come from the name:
patch-<pid>, caregiver-<name> (pids in 3rd column), gateway, admin. The ACL follows the topic contract in messages.py."""
import os
import re
import shutil
from pathlib import Path

from . import messages as m

BROKER_DIR = Path(__file__).resolve().parents[3] / "broker"
USERS_FILE = BROKER_DIR / "users.local"
MOSQUITTO_DIR = Path(r"C:\Program Files\mosquitto")

PATCH_WRITE = ("alarm", "heartbeat", "conn", "summary")
PATCH_READ = ("config",)
GATEWAY_READ = ("alarm", "heartbeat", "conn", "ack", "feedback", "summary")
GATEWAY_WRITE = ("incident", "config")
CAREGIVER_READ = ("alarm", "incident", "conn", "heartbeat")
CAREGIVER_WRITE = ("ack", "feedback")


def read_users(path=None):
    """Returns {name: (password, [pids])}."""
    path = Path(os.environ.get("MQTT_USERS_FILE") or path or USERS_FILE)
    users = {}
    if not path.exists():
        return users
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) >= 2 and not p[0].startswith("#"):
            users[p[0]] = (p[1], p[2].split(",") if len(p) > 2 else [])
    return users


def credentials(name, path=None):
    """kwargs {username, password} from env MQTT_PW_<NAME> or the users file; {} means no auth."""
    pw = os.environ.get("MQTT_PW_" + re.sub(r"\W", "_", name).upper())
    if pw is None and name in (users := read_users(path)):
        pw = users[name][0]
    return {} if pw is None else {"username": name, "password": pw}


def apply(client, name):
    """Sets credentials on a paho client when available."""
    c = credentials(name)
    if c:
        client.username_pw_set(c["username"], c["password"])


def _rules(access, pids, kinds):
    return [f"topic {access} {m.topic(p, k)}" for p in pids for k in kinds]


def acl_text(users):
    """users: {name: (password, pids)} -> Mosquitto ACL file text."""
    out = []
    for name, (_, pids) in users.items():
        role, _, rest = name.partition("-")
        out.append(f"user {name}")
        if role == "patch":
            out += _rules("write", [rest], PATCH_WRITE) + _rules("read", [rest], PATCH_READ)
        elif role == "caregiver":
            pids = pids or [rest]
            out += _rules("read", pids, CAREGIVER_READ) + _rules("write", pids, CAREGIVER_WRITE)
        elif role == "gateway":
            out += _rules("read", ["+"], GATEWAY_READ) + _rules("write", ["+"], GATEWAY_WRITE)
        elif role == "admin":
            out.append(f"topic readwrite {m.ROOT}/#")
        else:
            raise ValueError(f"unknown role in user name {name!r}")
        out.append("")
    return "\n".join(out)


def find_mosquitto(exe="mosquitto"):
    p = MOSQUITTO_DIR / f"{exe}.exe"
    return str(p) if p.exists() else shutil.which(exe)


def add_broker_args(ap):
    """Adds --host/--port (defaults: env MQTT_HOST/MQTT_PORT, else localhost:1883)."""
    ap.add_argument("--host", default=os.environ.get("MQTT_HOST", "localhost"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("MQTT_PORT", 1883)))
