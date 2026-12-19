import assert from "node:assert/strict";
import {
  activeAlarm, activeDeviceLost, addMissed, isReconnect, shouldAlertDeviceLost, applyDevice, applyIncident, countdown, markAcked, markSent, parseClock, parseHistory,
  pendingFeedback, pendingForwarded, setLabel, upsertIncident, parseRank,
} from "../src/logic";
import { Incident } from "../src/messages";

const inc = (o: Partial<Incident> = {}): Incident => ({
  v: 1, pid: "p7", ts: 100, id: "inc1", type: "seizure", state: "open", start_ts: 100, last_ts: 100,
  n_alarms: 1, alarm_ids: [], level: 0, t_dev_start: 0, t_dev_last: 0, ...o,
});

let m = applyIncident({}, inc());
assert.equal(activeAlarm(m, {})?.id, "inc1");
assert.equal(activeAlarm(m, { inc1: true }), undefined);
m = applyIncident(m, inc({ ts: 90, state: "closed" }));
assert.equal(m.inc1.state, "open");
m = applyIncident(m, inc({ ts: 120, state: "escalated", level: 1 }));
assert.equal(activeAlarm(m, {})?.state, "escalated");
m = applyIncident(m, inc({ ts: 130, state: "acked" }));
assert.equal(activeAlarm(m, {}), undefined);
assert.equal(activeAlarm(applyIncident({}, inc({ type: "device_lost" })), {}), undefined);

assert.deepEqual(countdown(inc(), 110), { escalated: false, secondsLeft: 50 });
assert.equal(countdown(inc(), 500).secondsLeft, 0);
assert.equal(countdown(inc(), 50).secondsLeft, 60);
assert.equal(countdown(inc({ state: "escalated" }), 110).escalated, true);

let d = applyDevice({}, { kind: "incident", msg: inc({ type: "device_lost", ts: 10 }) }, 0);
assert.equal(d.p7.lost, true);
d = applyDevice(d, { kind: "incident", msg: inc({ type: "device_back", ts: 5 }) }, 0);
assert.equal(d.p7.lost, true);
d = applyDevice(d, { kind: "incident", msg: inc({ type: "device_back", ts: 20 }) }, 0);
assert.equal(d.p7.lost, false);
d = applyDevice(d, { kind: "conn", msg: { v: 1, pid: "p7", ts: 30, state: "offline" } }, 0);
assert.equal(d.p7.conn, "offline");
d = applyDevice(d, { kind: "heartbeat", msg: { v: 1, pid: "p7", ts: 31, t_dev: 5, prob_max: 0, threshold: 0.4, battery: 0.9 } }, 5000);
assert.equal(d.p7.hb?.threshold, 0.4);
assert.equal(applyDevice(d, { kind: "incident", msg: inc() }, 0), d);

let h = upsertIncident([], inc({ start_ts: 100 }));
h = upsertIncident(h, inc({ id: "inc2", start_ts: 300 }));
assert.deepEqual(h.map((e) => e.id), ["inc2", "inc1"]);
h = upsertIncident(h, inc({ n_alarms: 3, state: "acked", ts: 200 }));
assert.equal(h.find((e) => e.id === "inc1")?.n_alarms, 3);
assert.equal(upsertIncident(h, inc({ type: "device_lost", id: "x" })), h);
h = setLabel(h, "inc1", "false", "fb1");
h = addMissed(h, "p7", 200, "fb2");
assert.deepEqual(h.map((e) => e.id), ["inc2", "fb2", "inc1"]);
assert.deepEqual(pendingFeedback(h).map((e) => e.fbId).sort(), ["fb1", "fb2"]);
h = markSent(h, "fb1");
assert.deepEqual(pendingFeedback(h).map((e) => e.fbId), ["fb2"]);
h = upsertIncident(h, inc({ n_alarms: 4, ts: 210 }));
assert.equal(h.find((e) => e.id === "inc1")?.label, "false");
h = upsertIncident(h, inc({ n_alarms: 2, ts: 150 }));
assert.equal(h.find((e) => e.id === "inc1")?.n_alarms, 4);
h = markAcked(h, "inc1", "me", 220);
h = upsertIncident(h, inc({ n_alarms: 5, state: "closed", ts: 230 }));
const e1 = h.find((e) => e.id === "inc1");
assert.deepEqual([e1?.n_alarms, e1?.state, e1?.ackedBy, e1?.label], [5, "closed", "me", "false"]);

assert.deepEqual(parseHistory(JSON.stringify(h)), h);
assert.deepEqual(parseHistory("not json"), []);
assert.deepEqual(parseHistory(null), []);

const t = new Date(2026, 0, 1, 12, 0).getTime() / 1000;
assert.equal(parseClock("11:30", t), t - 1800);
assert.equal(parseClock("23:00", t), t - 13 * 3600);
assert.equal(parseClock("25:00", t), undefined);
assert.equal(parseClock("abc", t), undefined);
console.log("LOGIC OK");

import { createConnectionManager } from "../src/connection";

(async () => {
  const made: { cfg: any; ended: boolean; h: any }[] = [];
  const mgr = createConnectionManager((cfg, h) => {
    const rec = { cfg, ended: false, h };
    made.push(rec);
    return { id: made.length, client: {} as any, end: () => (rec.ended = true), publishAck: async () => {}, publishFeedback: async () => {} };
  }, 20);
  const cfg = { url: "ws://x", username: "u", password: "p", pids: ["p7"] };
  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
  const seen: string[] = [];
  const a = mgr.acquire(cfg, { onStatus: (s) => seen.push("a:" + s) });
  a.release();
  const b = mgr.acquire({ ...cfg, pids: ["p7"] }, { onStatus: (s) => seen.push("b:" + s) });
  await sleep(60);
  assert.equal(made.length, 1);
  assert.equal(made[0].ended, false);
  made[0].h.onStatus("connected");
  const c = mgr.acquire(cfg, { onStatus: (s) => seen.push("c:" + s) });
  assert.equal(made.length, 1);
  assert.ok(seen.includes("b:connected") && seen.includes("c:connected"));
  b.release();
  c.release();
  await sleep(60);
  assert.equal(made[0].ended, true);
  assert.equal(mgr.active(), false);
  mgr.acquire(cfg, {});
  assert.equal(made.length, 2);
  mgr.acquire({ ...cfg, password: "q" }, {});
  assert.equal(made.length, 3);
  assert.equal(made[1].ended, true);
  console.log("CONNECTION OK");
})();

const lost = (o: Partial<Incident> = {}) => inc({ id: "dl1", type: "device_lost", ...o });
const lm = applyIncident({}, lost());
assert.equal(activeDeviceLost(lm, {})?.id, "dl1");
assert.equal(activeDeviceLost(lm, { dl1: true }), undefined);
assert.equal(activeAlarm(lm, {}), undefined);
assert.equal(activeDeviceLost(applyIncident(lm, lost({ ts: 200, state: "escalated", level: 1 })), {})?.level, 1);
assert.equal(activeDeviceLost(applyIncident(lm, lost({ ts: 200, state: "acked" })), {}), undefined);
assert.equal(activeDeviceLost(applyIncident(lm, lost({ ts: 200, state: "closed" })), {}), undefined);
assert.equal(activeDeviceLost(applyIncident({}, inc()), {}), undefined);

const T0 = 1_000_000;
assert.equal(shouldAlertDeviceLost(lost(), false, undefined, T0), true);
assert.equal(shouldAlertDeviceLost(lost(), false, T0, T0 + 299_000), false);
assert.equal(shouldAlertDeviceLost(lost(), false, T0, T0 + 300_000), true);
assert.equal(shouldAlertDeviceLost(lost({ state: "escalated" }), false, T0, T0 + 301_000), true);
assert.equal(shouldAlertDeviceLost(lost(), true, undefined, T0), false);
assert.equal(shouldAlertDeviceLost(lost({ state: "acked" }), false, undefined, T0), false);
assert.equal(shouldAlertDeviceLost(lost({ state: "closed" }), false, T0, T0 + 999_000), false);
assert.equal(shouldAlertDeviceLost(inc(), false, undefined, T0), false);
assert.equal(shouldAlertDeviceLost(undefined, false, undefined, T0), false);

assert.equal(isReconnect(lost(), lost({ state: "closed" })), true);
assert.equal(isReconnect(lost({ state: "acked" }), lost({ state: "closed" })), true);
assert.equal(isReconnect(undefined, lost({ state: "closed" })), false);
assert.equal(isReconnect(lost({ state: "closed" }), lost({ state: "closed" })), false);
assert.equal(isReconnect(lost(), lost({ state: "escalated" })), false);
assert.equal(isReconnect(inc(), inc({ state: "closed" })), false);

let dl = applyDevice({}, { kind: "incident", msg: lost({ ts: 10 }) }, 0);
assert.equal(dl.p7.lost, true);
dl = applyDevice(dl, { kind: "incident", msg: lost({ ts: 40, state: "escalated" }) }, 0);
assert.equal(dl.p7.lost, true);
assert.equal(dl.p7.lostTs, 10);
dl = applyDevice(dl, { kind: "incident", msg: lost({ ts: 50, state: "closed" }) }, 0);
assert.equal(dl.p7.lost, false);

const sz = (o: Partial<Incident> = {}) => applyIncident({}, inc(o));
assert.equal(activeAlarm(sz(), {}, 1)?.id, "inc1");
assert.equal(activeAlarm(sz(), {}, 2), undefined);
assert.equal(activeAlarm(sz({ state: "escalated", level: 1 }), {}, 1)?.id, "inc1");
assert.equal(activeAlarm(sz({ state: "escalated", level: 1 }), {}, 2)?.id, "inc1");
assert.equal(activeAlarm(sz({ state: "escalated", level: 1 }), { inc1: true }, 2), undefined);
assert.equal(activeAlarm(sz({ state: "acked", level: 1 }), {}, 2), undefined);
assert.equal(activeAlarm(sz({ state: "closed", level: 1 }), {}, 2), undefined);
assert.equal(pendingForwarded(sz(), {}, 2)?.id, "inc1");
assert.equal(pendingForwarded(sz(), {}, 1), undefined);
assert.equal(pendingForwarded(sz({ state: "escalated", level: 1 }), {}, 2), undefined);
assert.equal(pendingForwarded(sz(), { inc1: true }, 2), undefined);

const dlost = (o: Partial<Incident> = {}) => inc({ type: "device_lost", id: "dl9", ...o });
const dmap = (o: Partial<Incident> = {}) => applyIncident({}, dlost(o));
assert.equal(activeDeviceLost(dmap(), {}, 1)?.id, "dl9");
assert.equal(activeDeviceLost(dmap(), {}, 2), undefined);
assert.equal(activeDeviceLost(dmap({ state: "escalated", level: 1 }), {}, 2)?.id, "dl9");
assert.equal(activeDeviceLost(dmap({ state: "acked", level: 1 }), {}, 2), undefined);
assert.equal(shouldAlertDeviceLost(dlost(), false, undefined, T0, 1), true);
assert.equal(shouldAlertDeviceLost(dlost(), false, undefined, T0, 2), false);
assert.equal(shouldAlertDeviceLost(dlost({ state: "escalated", level: 1 }), false, undefined, T0, 2), true);
assert.equal(shouldAlertDeviceLost(dlost({ state: "escalated", level: 1 }), false, T0, T0 + 299_000, 2), false);
assert.equal(shouldAlertDeviceLost(dlost({ state: "escalated", level: 1 }), true, undefined, T0, 2), false);
assert.equal(parseRank(2), 2);
assert.equal(parseRank(undefined), 1);
