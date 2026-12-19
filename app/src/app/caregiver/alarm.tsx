import { router } from "expo-router";
import { useEffect, useRef, useState } from "react";
import { AppState, BackHandler, Pressable, Text, Vibration, View } from "react-native";
import { holdAlarmWindow, isScreenOn, setAlarmRinging } from "../../background";
import { startAlarmSound } from "../../alarmSound";
import { ESCALATE_S, clock, countdown } from "../../logic";
import { useNow, useStore } from "../../store";
import { C } from "../../theme";
import { useTopInset } from "../../ui";

const PATTERN = [0, 700, 500, 700, 500];

export default function Alarm() {
  const { alarm, ack, rank } = useStore();
  const nowMs = useNow(500);
  const top = useTopInset();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const leaving = useRef(false);
  const last = useRef(alarm);
  if (alarm) last.current = alarm;
  const inc = alarm ?? last.current;
  const active = !!alarm;
  const [go, setGo] = useState(() => AppState.currentState === "active" && isScreenOn());
  useEffect(() => {
    if (!go && AppState.currentState === "active" && isScreenOn()) setGo(true);
  }, [nowMs, go]);
  useEffect(() => {
    if (!go || !active) return;
    Vibration.vibrate(PATTERN, true);
    const stopSound = startAlarmSound();
    setAlarmRinging(true);
    return () => {
      setAlarmRinging(false);
      Vibration.cancel();
      stopSound();
    };
  }, [go, active]);

  useEffect(() => {
    const sub = BackHandler.addEventListener("hardwareBackPress", () => !leaving.current);
    return () => sub.remove();
  }, []);

  useEffect(() => {
    if (!alarm && !leaving.current) router.dismissTo("/caregiver");
  }, [alarm]);

  if (!inc) return <View style={{ flex: 1, backgroundColor: C.alarm }} />;
  const cd = countdown(inc, nowMs / 1000);

  const onAck = async () => {
    setBusy(true);
    setError("");
    leaving.current = true;
    holdAlarmWindow(true);
    try {
      await ack(inc);
      Vibration.cancel();
      router.replace({ pathname: "/caregiver/label", params: { id: inc.id, fromAlarm: "1" } });
    } catch (e: any) {
      holdAlarmWindow(false);
      leaving.current = false;
      setBusy(false);
      setError(e?.message ?? "Could not send");
    }
  };

  return (
    <View style={{ flex: 1, backgroundColor: C.alarm, padding: 24, paddingTop: top + 24, justifyContent: "space-between" }}>
      <View style={{ gap: 14, marginTop: 40 }}>
        <Text style={{ color: "#fff", fontSize: 40, fontWeight: "800" }}>Possible seizure</Text>
        <Text style={{ color: "#fff", fontSize: 20, fontWeight: "600" }}>
          Patient {inc.pid} · {clock(inc.start_ts)}
        </Text>
        <Text style={{ color: "#fff", fontSize: 18, lineHeight: 26 }}>
          The patch detected seizure signs 6 times in the last 10 seconds. Please go to the patient.
        </Text>
        <Text style={{ color: "#FFD9D5", fontSize: 16 }}>
          {rank === 2
            ? `Caregiver 1 did not respond within ${ESCALATE_S} s.`
            : cd.escalated
            ? "The alarm was also forwarded to the next caregiver. Acknowledge if you are with the patient."
            : `If not acknowledged within ${cd.secondsLeft} s, the alarm will be forwarded to the next caregiver`}
        </Text>
      </View>
      <View style={{ gap: 12 }}>
        {!!error && <Text style={{ color: "#fff", fontSize: 15 }}>{error}</Text>}
        <Pressable
          onPress={onAck}
          disabled={busy}
          style={{ backgroundColor: "#fff", minHeight: 64, borderRadius: 16, alignItems: "center", justifyContent: "center", opacity: busy ? 0.6 : 1 }}
        >
          <Text style={{ color: C.alarm, fontSize: 22, fontWeight: "800" }}>Seen, I am with the patient</Text>
        </Pressable>
        <Text style={{ color: "#FFD9D5", fontSize: 14, textAlign: "center" }}>Received over the home network · no internet needed</Text>
      </View>
    </View>
  );
}
