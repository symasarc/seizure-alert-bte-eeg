import AsyncStorage from "@react-native-async-storage/async-storage";
import Constants, { ExecutionEnvironment } from "expo-constants";
import { Platform } from "react-native";
import { native } from "./nativeAlarm";

const SEEN_KEY = "bgsetup.seen.v1";

export const setupAvailable = () =>
  Platform.OS === "android" && Constants.executionEnvironment !== ExecutionEnvironment.StoreClient && !!native;

export interface SetupStatus {
  batteryExempt: boolean;
  fullScreen: boolean;
}

export function readStatus(): SetupStatus {
  try {
    return {
      batteryExempt: native?.isIgnoringBatteryOptimizations() ?? true,
      fullScreen: native?.canUseFullScreenIntent() ?? true,
    };
  } catch {
    return { batteryExempt: true, fullScreen: true };
  }
}

export async function shouldPromptSetup(): Promise<boolean> {
  if (!setupAvailable()) return false;
  const s = readStatus();
  if (s.batteryExempt && s.fullScreen) return false;
  return (await AsyncStorage.getItem(SEEN_KEY)) !== "1";
}

export const markSetupSeen = () => AsyncStorage.setItem(SEEN_KEY, "1");
