import { mkdirSync, writeFileSync } from "node:fs";

const RATE = 22050;
const tones: [number, number][] = [[880, 0.22], [660, 0.22], [880, 0.22], [660, 0.22]];
const gap = 0.12;
const samples: number[] = [];
for (const [f, d] of tones) {
  const n = Math.round(d * RATE);
  for (let i = 0; i < n; i++) {
    const env = Math.min(1, i / 200, (n - i) / 200);
    samples.push(0.8 * env * Math.sin((2 * Math.PI * f * i) / RATE));
  }
  for (let i = 0; i < Math.round(gap * RATE); i++) samples.push(0);
}
const data = Buffer.alloc(samples.length * 2);
samples.forEach((s, i) => data.writeInt16LE(Math.round(s * 32767), i * 2));
const h = Buffer.alloc(44);
h.write("RIFF", 0);
h.writeUInt32LE(36 + data.length, 4);
h.write("WAVEfmt ", 8);
h.writeUInt32LE(16, 16);
h.writeUInt16LE(1, 20);
h.writeUInt16LE(1, 22);
h.writeUInt32LE(RATE, 24);
h.writeUInt32LE(RATE * 2, 28);
h.writeUInt16LE(2, 32);
h.writeUInt16LE(16, 34);
h.write("data", 36);
h.writeUInt32LE(data.length, 40);
mkdirSync("assets/sounds", { recursive: true });
writeFileSync("assets/sounds/alarm.wav", Buffer.concat([h, data]));
