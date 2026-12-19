// Run against a throwaway cloud: see "Doctor web" in README.md. Env: CLOUD_URL, DOCTOR_TOKEN, CAREGIVER_TOKEN, CAREGIVER_PID, GATEWAY_TOKEN.
import assert from "node:assert/strict";
import { ApiError, Conn, api } from "../src/api";
import { computeStats, deviceLost, modeOf, parseThreshold, reasonText } from "../src/doctorLogic";

const url = process.env.CLOUD_URL ?? "http://127.0.0.1:8000";
const need = (k: string) => process.env[k] ?? assert.fail(`env ${k} missing`);
const doctor: Conn = { baseUrl: url, token: need("DOCTOR_TOKEN") };
const caregiver: Conn = { baseUrl: url, token: need("CAREGIVER_TOKEN") };
const cgPid = need("CAREGIVER_PID");
const gateway = need("GATEWAY_TOKEN");

const now = Date.now() / 1000;
const id = () => Math.random().toString(16).slice(2, 14).padEnd(12, "0");

async function ingest(kind: string, body: object) {
  const r = await fetch(`${url}/ingest`, {
    method: "POST",
    headers: { "X-Token": gateway, "Content-Type": "application/json" },
    body: JSON.stringify({ kind, body: JSON.stringify({ v: 1, ts: now, ...body }) }),
  });
  assert.equal(r.status, 200, `ingest ${kind}: ${r.status}`);
}

const incident = (pid: string, o: object) =>
  ingest("incident", { pid, state: "acked", type: "seizure", alarm_ids: [], level: 0, n_alarms: 2, ...o });
const feedback = (pid: string, incident_id: string, label: string, t = 0) =>
  ingest("feedback", { pid, id: id(), incident_id, label, event_ts: now, event_t_dev: t, by: "anne", ts: now });

async function expectStatus(p: Promise<unknown>, status: number) {
  try {
    await p;
  } catch (e) {
    assert.ok(e instanceof ApiError, "ApiError expected");
    assert.equal((e as ApiError).status, status);
    return;
  }
  assert.fail(`expected HTTP ${status}`);
}

async function seed(pid: string) {
  const th = [0.3, 0.5, 0.7, 0.9];
  const edges = [
    Array.from({ length: 30 }, (_, k) => 300 * (k + 1)),
    Array.from({ length: 12 }, (_, k) => 800 * k + 50),
    [1000, 3000, 5000, 7000],
    [2000],
  ];
  for (let h = 0; h < 3; h++) {
    const s = h * 3600;
    await ingest("summary", {
      pid, t_start: s, t_end: s + 3600, thresholds: th, threshold: 0.5,
      edges: edges.map((e) => e.filter((t) => t >= s && t < s + 3600)),
    });
  }
  const ids = [id(), id(), id(), id(), id()];
  for (let k = 0; k < ids.length; k++)
    await incident(pid, {
      id: ids[k], start_ts: now - 600 * (k + 1), last_ts: now - 600 * (k + 1) + 30, ts: now - 600 * (k + 1) + 30,
      t_dev_start: 1000 * (k + 1), t_dev_last: 1000 * (k + 1) + 30, n_alarms: k + 1,
    });
  await feedback(pid, ids[0], "false", 1000);
  await feedback(pid, ids[1], "true", 2000);
  return ids;
}

async function main() {
  const pid = "p1";
  const ids = await seed(pid);
  await incident("p2", {
    id: id(), start_ts: now - 300, last_ts: now - 300, ts: now - 300, t_dev_start: 10, t_dev_last: 10, state: "open",
  });
  await incident("p2", {
    id: id(), type: "device_lost", start_ts: now - 100, last_ts: now - 100, ts: now - 100, n_alarms: 0, state: "open",
  });

  // doctor lists patients
  const pats = await api.patients(doctor);
  assert.deepEqual(pats.map((p) => p.pid), ["p1", "p2"]);
  assert.equal(pats[0].incidents, 5);
  assert.equal(pats[0].locked, false);

  const inc = await api.incidents(doctor, pid, 100);
  const fb = await api.feedback(doctor, pid);
  assert.equal(inc.length, 5);
  assert.equal(inc.filter((i) => i.label === "false").length, 1);
  assert.equal(inc.filter((i) => i.label === "true").length, 1);
  const st = computeStats(inc, fb, Date.now() / 1000);
  assert.equal([st.real, st.falseAlarm, st.missed, st.unlabeled].join(), "1,1,0,3");
  assert.ok(st.alarmsPerHour > 0);

  const p2inc = await api.incidents(doctor, "p2");
  assert.equal(deviceLost(p2inc), true);
  assert.equal(modeOf(await api.config(doctor, "p2")), "warming");

  // automatic threshold from feedback
  const c0 = await api.config(doctor, pid);
  assert.equal(c0.threshold, 0.5);
  assert.equal(modeOf(c0), "auto");

  // lock: a missed seizure that would lower the threshold must not change it
  assert.deepEqual(await api.lock(doctor, pid), { locked: true });
  assert.equal(modeOf(await api.config(doctor, pid)), "locked");
  await feedback(pid, "", "missed", 9000);
  const c1 = await api.config(doctor, pid);
  assert.equal(c1.threshold, 0.5);
  assert.equal(c1.version, c0.version);
  assert.equal((await api.patients(doctor)).find((p) => p.pid === pid)?.locked, true);
  assert.equal((await api.feedback(doctor, pid)).filter((f) => f.label === "missed").length, 1);

  // manual set works while locked
  const put = await api.setConfig(doctor, pid, 0.7, "after review");
  assert.equal(put.locked, true);
  assert.equal(put.version, c0.version + 1);

  // unlock, then feedback may change the threshold again
  assert.deepEqual(await api.unlock(doctor, pid), { locked: false });
  await feedback(pid, ids[2], "false", 3000);
  const c2 = await api.config(doctor, pid);
  assert.equal(c2.locked, false);
  assert.notEqual(c2.threshold, 0.7, "automatic update resumes after unlock");

  // manual set appears in history
  await api.setConfig(doctor, pid, 0.65);
  const hist = await api.thresholds(doctor, pid);
  const reasons = hist.map((h) => h.reason);
  for (const r of ["feedback", "lock", "after review", "unlock", "doctor"]) assert.ok(reasons.includes(r), `history lacks ${r}: ${reasons}`);
  assert.equal(hist[hist.length - 1].threshold, 0.65);
  assert.equal(reasonText("lock"), "locked");
  assert.equal(parseThreshold("0,65"), 0.65);
  assert.equal(parseThreshold("1.5"), null);

  // roles and tokens
  await expectStatus(api.patients(caregiver), 403);
  await expectStatus(api.setConfig(caregiver, cgPid, 0.9), 403);
  await expectStatus(api.lock(caregiver, cgPid), 403);
  await expectStatus(api.thresholds(caregiver, cgPid), 403);
  await expectStatus(api.patients({ ...doctor, token: "nope" }), 401);
  await expectStatus(api.patients({ baseUrl: "http://127.0.0.1:1", token: "x" }), 0);
  assert.ok(Array.isArray(await api.incidents(caregiver, cgPid)));
  await expectStatus(api.incidents(caregiver, "p2"), 403);

  console.log("doctor-api-test: OK");
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
