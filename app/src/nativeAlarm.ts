import { requireOptionalNativeModule } from "expo";
import { Platform } from "react-native";

interface Native {
  post(tag: string, channelId: string, title: string, body: string, insistent: boolean, silent: boolean): boolean;
  startRing(): boolean;
  stopRing(): void;
  raiseAlarmVolume(): void;
  restoreAlarmVolume(): void;
  isInteractive(): boolean;
  setAlarmWindow(on: boolean): void;
  wakeScreen(): void;
  cancel(tag: string): void;
  canUseFullScreenIntent(): boolean;
  openFullScreenIntentSettings(): void;
  isIgnoringBatteryOptimizations(): boolean;
  requestIgnoreBatteryOptimizations(): void;
  openAppSettings(): void;
}

export const native: Native | null = Platform.OS === "android" ? requireOptionalNativeModule<Native>("SeizureAlarm") : null;
