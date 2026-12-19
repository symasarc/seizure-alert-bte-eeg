"""Cloud server (FastAPI + SQLite). Stores incidents, shadow summaries and caregiver feedback; serves the app
(caregiver: own patient, doctor: all patients) and the phone layer (ingest + config). Personalization: cloud_policy.py.
Run: uvicorn seizure_iot.system.cloud:app --port 8000   (DB path: env SA_CLOUD_DB, tokens: env SA_TOKENS)."""
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import BaseModel

from .. import config
from . import messages as m

DEFAULT_DB = config.RESULTS / "cloud" / "cloud.db"
DEFAULT_CORS = ",".join(f"http://{h}:{p}" for h in ("localhost", "127.0.0.1") for p in (8081, 19006, 3000, 5173))
# token -> (role, pid or "*"). Demo tokens; real deployment: per-user secrets.
DEFAULT_TOKENS = {"gateway-secret": ("gateway", "*"), "doctor-secret": ("doctor", "*")}

DEFAULT_WEB_DIR = Path(__file__).resolve().parents[3].parent / "app" / "dist"
API_PREFIXES = ("patients", "ingest", "docs", "redoc", "openapi.json")


class SpaFiles(StaticFiles):
    async def get_response(self, path, scope):
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as e:
            parts = path.replace("\\", "/").split("/")
            if e.status_code != 404 or parts[0] in API_PREFIXES or "." in parts[-1]:
                raise
            return await super().get_response("index.html", scope)


SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents (id TEXT PRIMARY KEY, pid TEXT, type TEXT, state TEXT, start_ts REAL,
    last_ts REAL, n_alarms INTEGER, level INTEGER, t_dev_start REAL, t_dev_last REAL, updated REAL, body TEXT);
CREATE TABLE IF NOT EXISTS feedback (id TEXT PRIMARY KEY, pid TEXT, incident_id TEXT, label TEXT,
    event_t_dev REAL, by TEXT, ts REAL, body TEXT);
CREATE TABLE IF NOT EXISTS summaries (pid TEXT, t_start REAL, t_end REAL, threshold REAL, body TEXT,
    PRIMARY KEY (pid, t_start));
CREATE TABLE IF NOT EXISTS configs (pid TEXT PRIMARY KEY, threshold REAL, version INTEGER, reason TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS caregivers (token TEXT PRIMARY KEY, pid TEXT, name TEXT);
CREATE TABLE IF NOT EXISTS locks (pid TEXT PRIMARY KEY, locked INTEGER, ts REAL);
CREATE TABLE IF NOT EXISTS config_history (pid TEXT, ts REAL, version INTEGER, threshold REAL, reason TEXT, locked INTEGER);
"""


class Store:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()

    def q(self, sql, args=()):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def x(self, sql, args=()):
        with self.lock:
            self.db.execute(sql, args)
            self.db.commit()

    def ingest(self, kind, body):
        msg = m.TYPES[kind].from_json(body)
        if isinstance(msg, m.Incident):
            # same incident id arrives several times (open, merged, acked, escalated, closed): keep the latest
            self.x("""INSERT INTO incidents VALUES (?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
                      state=excluded.state, last_ts=excluded.last_ts, n_alarms=excluded.n_alarms, level=excluded.level,
                      t_dev_last=excluded.t_dev_last, updated=excluded.updated, body=excluded.body
                      WHERE excluded.updated >= incidents.updated""",
                   (msg.id, msg.pid, msg.type, msg.state, msg.start_ts, msg.last_ts, msg.n_alarms, msg.level,
                    msg.t_dev_start, msg.t_dev_last, msg.ts, body))
        elif isinstance(msg, m.Feedback):
            self.x("INSERT OR REPLACE INTO feedback VALUES (?,?,?,?,?,?,?,?)",
                   (msg.id, msg.pid, msg.incident_id, msg.label, msg.event_t_dev, msg.by, msg.ts, body))
        elif isinstance(msg, m.Summary):
            self.x("INSERT OR REPLACE INTO summaries VALUES (?,?,?,?,?)",
                   (msg.pid, msg.t_start, msg.t_end, msg.threshold, body))
        else:
            raise ValueError(f"cloud does not ingest {kind}")
        return msg

    def config(self, pid):
        r = self.q("SELECT * FROM configs WHERE pid = ?", (pid,))
        return r[0] if r else None

    def set_config(self, pid, threshold, reason):
        cur = self.config(pid)
        v = (cur["version"] + 1) if cur else 1
        self.x("INSERT OR REPLACE INTO configs VALUES (?,?,?,?,?)", (pid, threshold, v, reason, time.time()))
        self.x("INSERT INTO config_history VALUES (?,?,?,?,?,?)",
               (pid, time.time(), v, threshold, reason, int(self.locked(pid))))
        return v

    def locked(self, pid):
        r = self.q("SELECT locked FROM locks WHERE pid = ?", (pid,))
        return bool(r and r[0]["locked"])

    def set_locked(self, pid, locked, reason):
        """A locked patient's threshold is not changed by caregiver feedback (cloud_policy.update_patient)."""
        self.x("INSERT OR REPLACE INTO locks VALUES (?,?,?)", (pid, int(locked), time.time()))
        cur = self.config(pid)
        self.x("INSERT INTO config_history VALUES (?,?,?,?,?,?)",
               (pid, time.time(), cur["version"] if cur else 0, cur["threshold"] if cur else None,
                reason or ("lock" if locked else "unlock"), int(locked)))


def create_app(db_path=None, tokens=None, on_feedback=None, web_dir=None):
    """on_feedback(store, pid) is called after feedback/summary ingest (personalization hook)."""
    store = Store(db_path or os.environ.get("SA_CLOUD_DB", DEFAULT_DB))
    toks = dict(tokens or json.loads(os.environ.get("SA_TOKENS", "null") or "null") or DEFAULT_TOKENS)
    app = FastAPI(title="Seizure alert cloud")
    app.state.store = store
    origins = [o.strip() for o in os.environ.get("SA_CORS_ORIGINS", DEFAULT_CORS).split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])

    def who(x_token: str = Header(...)):
        if x_token in toks:
            return toks[x_token]
        r = store.q("SELECT pid FROM caregivers WHERE token = ?", (x_token,))
        if r:
            return ("caregiver", r[0]["pid"])
        raise HTTPException(401, "bad token")

    def allow(user, pid, roles):
        role, scope = user
        if role not in roles or (scope != "*" and scope != pid):
            raise HTTPException(403, "not allowed")

    class Envelope(BaseModel):
        kind: str
        body: str

    @app.post("/ingest")
    def ingest(env: Envelope, user=Depends(who)):
        allow(user, "*", ("gateway",))
        try:
            msg = store.ingest(env.kind, env.body)
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e))
        if on_feedback and env.kind in ("feedback", "summary"):
            on_feedback(store, msg.pid)
        return {"ok": True}

    @app.get("/patients")
    def patients(user=Depends(who)):
        allow(user, "*", ("doctor",))
        rows = store.q("""SELECT p.pid AS pid, COUNT(i.id) AS incidents,
                                 COALESCE(SUM(i.type='seizure'), 0) AS seizure_incidents, MAX(i.updated) AS last
                          FROM (SELECT pid FROM incidents UNION SELECT pid FROM configs) p
                          LEFT JOIN incidents i ON i.pid = p.pid GROUP BY p.pid ORDER BY p.pid""")
        for r in rows:
            r["locked"] = store.locked(r["pid"])
        return rows

    @app.get("/patients/{pid}/incidents")
    def incidents(pid: str, limit: int = 100, user=Depends(who)):
        allow(user, pid, ("doctor", "caregiver"))
        return store.q("""SELECT i.id, i.type, i.state, i.start_ts, i.last_ts, i.n_alarms, i.level, f.label
                          FROM incidents i LEFT JOIN feedback f ON f.incident_id = i.id
                          WHERE i.pid = ? ORDER BY i.start_ts DESC LIMIT ?""", (pid, limit))

    @app.get("/patients/{pid}/feedback")
    def feedback(pid: str, user=Depends(who)):
        allow(user, pid, ("doctor", "caregiver"))
        return store.q("SELECT id, incident_id, label, event_t_dev, by, ts FROM feedback WHERE pid = ? ORDER BY ts",
                       (pid,))

    @app.get("/patients/{pid}/config")
    def config(pid: str, user=Depends(who)):
        allow(user, pid, ("doctor", "caregiver", "gateway"))
        return {**(store.config(pid) or {"pid": pid, "threshold": None, "version": 0}), "locked": store.locked(pid)}

    class SetConfig(BaseModel):
        threshold: float
        reason: str = "doctor"
        lock: bool | None = None

    @app.put("/patients/{pid}/config")
    def set_config(pid: str, body: SetConfig, user=Depends(who)):
        allow(user, pid, ("doctor",))
        version = store.set_config(pid, body.threshold, body.reason)
        if body.lock is not None:
            store.set_locked(pid, body.lock, "")
        return {"version": version, "locked": store.locked(pid)}

    class LockBody(BaseModel):
        reason: str = ""

    @app.post("/patients/{pid}/lock")
    def lock(pid: str, body: LockBody = LockBody(), user=Depends(who)):
        allow(user, pid, ("doctor",))
        store.set_locked(pid, True, body.reason)
        return {"locked": True}

    @app.post("/patients/{pid}/unlock")
    def unlock(pid: str, body: LockBody = LockBody(), user=Depends(who)):
        allow(user, pid, ("doctor",))
        store.set_locked(pid, False, body.reason)
        return {"locked": False}

    @app.get("/patients/{pid}/thresholds")
    def thresholds(pid: str, user=Depends(who)):
        allow(user, pid, ("doctor",))
        return store.q("SELECT ts, version, threshold, reason, locked FROM config_history WHERE pid = ? ORDER BY rowid",
                       (pid,))

    web = Path(web_dir or os.environ.get("SA_WEB_DIR") or DEFAULT_WEB_DIR)
    if (web / "index.html").is_file():
        app.mount("/", SpaFiles(directory=web, html=True), name="web")
    return app


def personalize(store, pid):
    from .cloud_policy import update_patient
    update_patient(store, pid)


app = create_app(on_feedback=personalize) if os.environ.get("SA_CLOUD_AUTOSTART", "1") == "1" else None
