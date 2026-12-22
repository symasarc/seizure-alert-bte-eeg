// Run against a temporary broker: BROKER_WS=ws://127.0.0.1:19001 BROKER_TCP=127.0.0.1:18883 MQTT_PW=change-me npm run test:mqtt
import { execFileSync } from "node:child_process";
import assert from "node:assert/strict";
import mqtt from "mqtt";
import { connectCaregiver } from "../src/mqtt";
import { Incoming, VERSION, newId, now } from "../src/messages";

const WS = process.env.BROKER_WS ?? "ws://127.0.0.1:19001";
const [HOST, PORT] = (process.env.BROKER_TCP ?? "127.0.0.1:18883").split(":");
const PW = process.env.MQTT_PW ?? "change-me";
const PUB = process.env.MOSQUITTO_PUB ?? "C:\\Program Files\\mosquitto\\mosquitto_pub.exe";
const PID = "p7";

const pub = (user: string, t: string, body: object, qos = 1) =>
  execFileSync(PUB, ["-h", HOST, "-p", PORT, "-u", user, "-P", PW, "-q", String(qos), "-t", t, "-m", JSON.stringify(body)]);

const wait = <T>(p: Promise<T>, ms: number, what: string) =>
  Promise.race([p, new Promise<never>((_, rej) => setTimeout(() => rej(new Error(`timeout: ${what}`)), ms))]);

async function main() {
  const received: Incoming[] = [];
  const errors: string[] = [];
  let gotAlarm!: (m: Incoming) => void;
  const alarmP = new Promise<Incoming>((r) => (gotAlarm = r));
  let connected!: () => void;
  const connP = new Promise<void>((r) => (connected = r));

  const cg = connectCaregiver(
    { url: WS, username: "caregiver-anne", password: PW, pids: [PID] },
    {
      onStatus: (s) => s === "connected" && connected(),
      onMessage: (m) => {
        received.push(m);
        if (m.kind === "alarm") gotAlarm(m);
      },
      onError: (e, t) => errors.push(`${t}: ${e.message}`),
    },
  );
  await wait(connP, 5000, "caregiver connect");
  await new Promise((r) => setTimeout(r, 500));

  const gw = mqtt.connect(`mqtt://${HOST}:${PORT}`, { username: "gateway", password: PW });
  const acks: any[] = [];
  const fbs: any[] = [];
  await new Promise<void>((r) => gw.on("connect", () => r()));
  gw.on("message", (t, p) => (t.endsWith("/ack") ? acks : fbs).push(JSON.parse(p.toString())));
  await gw.subscribeAsync([`patient/${PID}/ack`, `patient/${PID}/feedback`], { qos: 1 });

  const alarm = { v: VERSION, pid: PID, ts: now(), id: newId(), t_dev: 12.5, prob: 0.93, threshold: 0.5 };
  pub("patch-p7", `patient/${PID}/alarm`, alarm);
  const got = await wait(alarmP, 5000, "alarm delivery");
  assert.equal(got.kind, "alarm");
  assert.deepEqual(got.msg, alarm);
  console.log("OK alarm received over ws");

  pub("gateway", `patient/${PID}/incident`, {
    v: VERSION, pid: PID, ts: now(), id: "inc1", type: "seizure", state: "open", start_ts: now(), last_ts: now(),
    n_alarms: 1, alarm_ids: [alarm.id], level: 0, t_dev_start: 12.5, t_dev_last: 12.5,
  });
  await wait(new Promise<void>((r) => { const i: ReturnType<typeof setInterval> = setInterval(() => received.some((m) => m.kind === "incident") && (clearInterval(i), r()), 50); }), 5000, "incident");
  console.log("OK incident received over ws");

  await cg.publishAck(PID, "inc1");
  await cg.publishFeedback(PID, { incident_id: "inc1", label: "true" });
  await wait(new Promise<void>((r) => { const i: ReturnType<typeof setInterval> = setInterval(() => acks.length && fbs.length && (clearInterval(i), r()), 50); }), 5000, "ack/feedback");
  assert.equal(acks[0].incident_id, "inc1");
  assert.equal(acks[0].by, "caregiver-anne");
  assert.equal(acks[0].v, VERSION);
  assert.equal(fbs[0].label, "true");
  console.log("OK ack + feedback received by gateway", JSON.stringify(acks[0]));

  const nBefore = received.length;
  pub("admin", "patient/other/alarm", { v: VERSION, pid: "other", ts: now(), id: "x", t_dev: 0, prob: 1, threshold: 0.5 });
  await new Promise((r) => setTimeout(r, 800));
  assert.equal(received.length, nBefore);
  console.log("OK no delivery from non-allowed patient");

  const dropped = new Promise<void>((r) => cg.client.once("close", () => r()));
  const reconnected = new Promise<void>((r) => cg.client.once("connect", () => r()));
  (cg.client as any).stream?.destroy();
  await wait(dropped, 5000, "close");
  await wait(reconnected, 10000, "reconnect");
  await new Promise((r) => setTimeout(r, 500));
  const alarm2 = { ...alarm, id: newId() };
  const n2 = received.length;
  pub("patch-p7", `patient/${PID}/alarm`, alarm2);
  await wait(new Promise<void>((r) => { const i: ReturnType<typeof setInterval> = setInterval(() => received.length > n2 && (clearInterval(i), r()), 50); }), 5000, "alarm after reconnect");
  console.log("OK reconnect + resubscribe");

  assert.deepEqual(errors, []);
  cg.end();
  gw.end(true);
  console.log("ALL PASSED");
}

main().catch((e) => {
  console.error("FAILED", e);
  process.exit(1);
});
