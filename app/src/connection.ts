import { CaregiverClient, CaregiverConfig, Handlers, Status, connectCaregiver } from "./mqtt";

type Connect = (cfg: CaregiverConfig, h: Handlers) => CaregiverClient;

export interface Handle {
  release(): void;
  client(): CaregiverClient | undefined;
}

const keyOf = (c: CaregiverConfig) => JSON.stringify([c.url, c.username, c.password, c.pids]);

// Keeps at most one live connection. Consumers attach listeners; the client is closed only when the
// configuration changes or the last listener has been gone for graceMs (survives effect re-runs).
export function createConnectionManager(connect: Connect, graceMs = 500) {
  const listeners = new Set<Handlers>();
  let cur: { key: string; client: CaregiverClient } | undefined;
  let status: Status = "closed";
  let detail: string | undefined;
  let timer: ReturnType<typeof setTimeout> | undefined;

  const each = (f: (h: Handlers) => void) => [...listeners].forEach(f);
  const stop = () => {
    cur?.client.end();
    cur = undefined;
    status = "closed";
    detail = undefined;
  };

  function acquire(cfg: CaregiverConfig, h: Handlers): Handle {
    if (timer) clearTimeout(timer);
    timer = undefined;
    const key = keyOf(cfg);
    if (cur && cur.key !== key) stop();
    listeners.add(h);
    if (cur) h.onStatus?.(status, detail);
    else {
      const client = connect(cfg, {
        onStatus: (s, d) => {
          status = s;
          detail = d;
          each((l) => l.onStatus?.(s, d));
        },
        onMessage: (m, t) => each((l) => l.onMessage?.(m, t)),
        onError: (e, t) => each((l) => l.onError?.(e, t)),
      });
      cur = { key, client };
    }
    const mine = cur;
    return {
      client: () => (cur === mine ? cur.client : undefined),
      release() {
        if (!listeners.delete(h) || listeners.size) return;
        if (timer) clearTimeout(timer);
        timer = setTimeout(() => {
          timer = undefined;
          if (!listeners.size) stop();
        }, graceMs);
      },
    };
  }

  // Drops a connection rejected for bad credentials so the next acquire retries (called on settings save).
  const retry = () => {
    if (status === "unauthorized") stop();
  };

  return { acquire, retry, active: () => !!cur };
}

export const caregiverConnection = createConnectionManager(connectCaregiver);
