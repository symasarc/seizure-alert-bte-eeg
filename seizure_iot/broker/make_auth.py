"""Writes broker/passwd (via mosquitto_passwd) and broker/acl from broker/users.local.
Usage: python broker/make_auth.py [users_file]"""
import subprocess
import sys
from pathlib import Path

from seizure_iot.system import mqtt_auth

HERE = Path(__file__).resolve().parent


def main():
    users_file = sys.argv[1] if len(sys.argv) > 1 else None
    users = mqtt_auth.read_users(users_file)
    if not users:
        sys.exit("no users found: create broker/users.local (see broker/users.example)")
    exe = mqtt_auth.find_mosquitto("mosquitto_passwd")
    if not exe:
        sys.exit("mosquitto_passwd not found")
    passwd = HERE / "passwd"
    passwd.unlink(missing_ok=True)
    for i, (name, (pw, _)) in enumerate(users.items()):
        subprocess.run([exe, "-b"] + (["-c"] if i == 0 else []) + [str(passwd), name, pw], check=True)
    (HERE / "acl").write_text(mqtt_auth.acl_text(users), encoding="utf-8")
    print(f"wrote {passwd.name} and acl for {len(users)} users")


if __name__ == "__main__":
    main()
