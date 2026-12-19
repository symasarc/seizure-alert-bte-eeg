import { Buffer } from "buffer";

const g = globalThis as any;
if (!g.Buffer) g.Buffer = Buffer;
if (!g.process) g.process = { env: {}, nextTick: (f: (...a: unknown[]) => void, ...a: unknown[]) => setTimeout(() => f(...a), 0) };
if (!g.process.env) g.process.env = {};
