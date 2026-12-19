import { createAudioPlayer, setAudioModeAsync } from "expo-audio";
import { native } from "./nativeAlarm";

export function startAlarmSound(): () => void {
  try {
    if (native?.startRing()) return () => native?.stopRing();
  } catch (e) {
    console.log("[alarm] native ring failed", e);
  }
  let player: ReturnType<typeof createAudioPlayer> | undefined;
  let stopped = false;
  (async () => {
    try {
      await setAudioModeAsync({
        playsInSilentMode: true,
        interruptionMode: "doNotMix",
        interruptionModeAndroid: "doNotMix",
        shouldPlayInBackground: false,
        allowsRecording: false,
      });
      if (stopped) return;
      player = createAudioPlayer(require("../assets/sounds/alarm.wav"));
      player.loop = true;
      player.volume = 1;
      player.play();
    } catch (e) {
      console.log("[alarm] sound failed", e);
    }
  })();
  return () => {
    stopped = true;
    try {
      player?.pause();
      player?.remove();
    } catch (e) {
      console.log("[alarm] sound stop failed", e);
    }
  };
}

export function playDeviceLostSound(): void {
  (async () => {
    let player: ReturnType<typeof createAudioPlayer> | undefined;
    try {
      await setAudioModeAsync({
        playsInSilentMode: true,
        interruptionMode: "duckOthers",
        interruptionModeAndroid: "duckOthers",
        shouldPlayInBackground: false,
        allowsRecording: false,
      });
      player = createAudioPlayer(require("../assets/sounds/device_lost.wav"));
      player.loop = false;
      player.volume = 0.6;
      player.play();
      const p = player;
      setTimeout(() => {
        try {
          p.remove();
        } catch {}
      }, 3000);
    } catch (e) {
      console.log("[device-lost] sound failed", e);
    }
  })();
}
