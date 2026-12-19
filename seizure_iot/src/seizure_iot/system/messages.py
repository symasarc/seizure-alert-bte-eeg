"""MQTT topics and JSON message formats shared by patch, phone (gateway), cloud, caregiver app and dashboard.
The MQTT topics and payload formats are defined in this module (the cloud HTTP API is described in docs/API.md). Every message has: v (format version), pid, ts (sender wall clock, epoch s)."""
import json
import time
import uuid
from dataclasses import asdict, dataclass, field, fields

VERSION = 1
ROOT = "patient"


def topic(pid, kind):
    return f"{ROOT}/{pid}/{kind}"


def parse_topic(t):
    root, pid, kind = t.split("/", 2)
    if root != ROOT:
        raise ValueError(f"unknown topic {t}")
    return pid, kind


def new_id():
    return uuid.uuid4().hex[:12]


@dataclass
class Msg:
    pid: str
    ts: float = field(default_factory=time.time)
    v: int = VERSION

    KIND = ""
    QOS = 0
    RETAIN = False

    def to_json(self):
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, s):
        d = json.loads(s)
        if d.get("v") != VERSION:
            raise ValueError(f"unsupported message version {d.get('v')}")
        names = {f.name for f in fields(cls)}
        return cls(**{k: d[k] for k in names if k in d})

    @property
    def topic(self):
        return topic(self.pid, self.KIND)


@dataclass
class Alarm(Msg):
    """patch -> phone: the k-of-n rule fired (one message per rising edge)."""
    id: str = field(default_factory=new_id)
    t_dev: float = 0.0          # seconds since recording start (device clock)
    prob: float = 0.0
    threshold: float = 0.0
    KIND, QOS = "alarm", 1


@dataclass
class Heartbeat(Msg):
    """patch -> phone, every few seconds: device is alive (+ short summary)."""
    t_dev: float = 0.0
    prob_max: float = 0.0        # max probability since last heartbeat
    threshold: float = 0.0
    battery: float = 1.0
    KIND = "heartbeat"


@dataclass
class Conn(Msg):
    """patch online/offline. 'offline' is also registered as MQTT Last Will -> broker publishes it on unclean drop."""
    state: str = "online"
    KIND, QOS, RETAIN = "conn", 1, True


@dataclass
class Config(Msg):
    """cloud -> patch: per-patient alarm threshold (retained: a reconnecting patch gets the latest one)."""
    threshold: float = 0.5
    version: int = 0
    reason: str = ""
    KIND, QOS, RETAIN = "config", 1, True


@dataclass
class Incident(Msg):
    """phone -> caregiver app / dashboard / cloud. Alarms within MERGE_S are one incident.
    type: seizure | device_lost | device_back. state: open -> acked | escalated -> closed."""
    id: str = field(default_factory=new_id)
    type: str = "seizure"
    state: str = "open"
    start_ts: float = 0.0
    last_ts: float = 0.0
    n_alarms: int = 0
    alarm_ids: list = field(default_factory=list)
    level: int = 0               # escalation level (0 = first caregiver)
    t_dev_start: float = 0.0     # device time of first / last alarm (for cloud personalization)
    t_dev_last: float = 0.0
    KIND, QOS, RETAIN = "incident", 1, False


@dataclass
class Ack(Msg):
    """caregiver app -> phone: I am on it (stops escalation)."""
    incident_id: str = ""
    by: str = ""
    KIND, QOS = "ack", 1


@dataclass
class Feedback(Msg):
    """caregiver app -> cloud. label: true (real seizure) | false (false alarm) | missed (seizure without alarm)."""
    id: str = field(default_factory=new_id)
    incident_id: str = ""        # empty for 'missed'
    label: str = "true"
    event_ts: float = 0.0        # for 'missed': approximate seizure time (wall clock)
    event_t_dev: float = 0.0     # same in device time (filled by the phone layer / simulator)
    by: str = ""
    KIND, QOS = "feedback", 1


@dataclass
class Summary(Msg):
    """patch -> phone -> cloud, hourly: for each candidate threshold, device times at which the alarm rule
    WOULD have fired (shadow rule). No EEG. Lets the cloud pick a per-patient threshold."""
    t_start: float = 0.0         # device time span covered
    t_end: float = 0.0
    thresholds: list = field(default_factory=list)
    edges: list = field(default_factory=list)      # edges[i] = list of device times for thresholds[i]
    threshold: float = 0.0       # threshold in use
    KIND, QOS = "summary", 1


TYPES = {c.KIND: c for c in (Alarm, Heartbeat, Conn, Config, Incident, Ack, Feedback, Summary)}


def decode(topic_str, payload):
    pid, kind = parse_topic(topic_str)
    msg = TYPES[kind].from_json(payload)
    if msg.pid != pid:
        raise ValueError(f"pid mismatch: topic {pid} vs body {msg.pid}")
    return msg
