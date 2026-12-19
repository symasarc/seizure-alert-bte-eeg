import { Platform } from "react-native";
import AsyncStorage from "@react-native-async-storage/async-storage";

export interface Settings {
  brokerUrl: string;
  username: string;
  password: string;
  pids: string;
  cloudUrl: string;
  doctorToken: string;
  rank: 1 | 2;
}

export const DEFAULTS: Settings = {
  brokerUrl: "",
  username: "",
  password: "",
  pids: "",
  cloudUrl: "http://localhost:8000",
  doctorToken: "",
  rank: 1,
};

const KEY = "settings.v1";

export async function loadSettings(): Promise<Settings> {
  const raw = await AsyncStorage.getItem(KEY);
  const webOrigin = Platform.OS === "web" && typeof window !== "undefined" ? { cloudUrl: window.location.origin } : {};
  const v = { ...DEFAULTS, ...webOrigin, ...(raw ? JSON.parse(raw) : {}) };
  return { ...v, rank: v.rank === 2 ? 2 : 1 };
}

export const saveSettings = (s: Settings) => AsyncStorage.setItem(KEY, JSON.stringify(s));

export const parsePids = (s: string) => s.split(/[\s,]+/).filter(Boolean);
