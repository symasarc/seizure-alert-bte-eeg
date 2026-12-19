import { useFocusEffect } from "expo-router";
import { ReactNode, createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { ApiError, Conn, api } from "./api";
import { loadSettings, saveSettings } from "./settings";

interface Ctx {
  ready: boolean;
  conn: Conn | null;
  cloudUrl: string;
  login: (cloudUrl: string, token: string) => Promise<string | null>;
  logout: () => Promise<void>;
}

const DoctorCtx = createContext<Ctx>(null as unknown as Ctx);
export const useDoctor = () => useContext(DoctorCtx);

export function errorText(e: unknown): string {
  if (!(e instanceof ApiError)) return "Beklenmeyen hata";
  if (e.status === 401) return "Invalid token";
  if (e.status === 403) return "This account is not a doctor account";
  if (e.status === 0) return e.message === "timeout" ? "Server did not respond" : "Could not reach the server";
  return `Server error (${e.status})`;
}

export function DoctorProvider({ children }: { children: ReactNode }) {
  const [ready, setReady] = useState(false);
  const [cloudUrl, setCloudUrl] = useState("");
  const [token, setToken] = useState("");

  useEffect(() => {
    loadSettings().then((s) => {
      setCloudUrl(s.cloudUrl);
      setToken(s.doctorToken);
      setReady(true);
    });
  }, []);

  const login = useCallback(async (url: string, tok: string) => {
    const c = { baseUrl: url.trim(), token: tok.trim() };
    if (!c.baseUrl || !c.token) return "Adres ve token gerekli";
    try {
      await api.patients(c);
    } catch (e) {
      return errorText(e);
    }
    const s = await loadSettings();
    await saveSettings({ ...s, cloudUrl: c.baseUrl, doctorToken: c.token });
    setCloudUrl(c.baseUrl);
    setToken(c.token);
    return null;
  }, []);

  const logout = useCallback(async () => {
    const s = await loadSettings();
    await saveSettings({ ...s, doctorToken: "" });
    setToken("");
  }, []);

  const conn = cloudUrl && token ? { baseUrl: cloudUrl, token } : null;
  return <DoctorCtx.Provider value={{ ready, conn, cloudUrl, login, logout }}>{children}</DoctorCtx.Provider>;
}

export function usePoll<T>(load: (c: Conn) => Promise<T>, key: string, everyMs = 10000) {
  const { conn } = useDoctor();
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const fn = useRef(load);
  fn.current = load;
  const seq = useRef(0);

  const refresh = useCallback(async () => {
    if (!conn) return;
    const n = ++seq.current;
    setLoading(true);
    try {
      const d = await fn.current(conn);
      if (n === seq.current) {
        setData(d);
        setError(null);
      }
    } catch (e) {
      if (n === seq.current) setError(errorText(e));
    } finally {
      if (n === seq.current) setLoading(false);
    }
  }, [conn?.baseUrl, conn?.token, key]);

  useFocusEffect(
    useCallback(() => {
      refresh();
      const t = setInterval(refresh, everyMs);
      return () => clearInterval(t);
    }, [refresh, everyMs]),
  );

  return { data, error, loading, refresh };
}
