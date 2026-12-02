const demoUrls = new Map<string, string>();

function hashSeed(value: string): number {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function writeAscii(view: DataView, offset: number, text: string): void {
  for (let index = 0; index < text.length; index += 1) {
    view.setUint8(offset + index, text.charCodeAt(index));
  }
}

function makeDemoWav(objectId: string, durationMs: number): Blob {
  const sampleRate = 16_000;
  const sampleCount = Math.max(1, Math.round((durationMs / 1000) * sampleRate));
  const buffer = new ArrayBuffer(44 + sampleCount * 2);
  const view = new DataView(buffer);
  const seed = hashSeed(objectId);
  const baseFrequency = 150 + (seed % 170);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + sampleCount * 2, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(view, 36, "data");
  view.setUint32(40, sampleCount * 2, true);

  for (let index = 0; index < sampleCount; index += 1) {
    const time = index / sampleRate;
    const normalized = index / sampleCount;
    const fade = Math.min(1, normalized * 18, (1 - normalized) * 18);
    const phraseEnvelope = 0.55 + 0.45 * Math.sin(Math.PI * 2.7 * time) ** 2;
    const signal =
      Math.sin(2 * Math.PI * baseFrequency * time) +
      0.28 * Math.sin(2 * Math.PI * baseFrequency * 2.03 * time) +
      0.12 * Math.sin(2 * Math.PI * baseFrequency * 3.11 * time);
    const sample = Math.max(
      -1,
      Math.min(1, signal * 0.14 * fade * phraseEnvelope),
    );
    view.setInt16(44 + index * 2, Math.round(sample * 32767), true);
  }

  return new Blob([buffer], {type: "audio/wav"});
}

export function audioUrl(objectId: string, durationMs: number): string {
  if (!import.meta.env.DEV) return `/api/audio/${objectId}`;

  const cached = demoUrls.get(objectId);
  if (cached) return cached;
  const url = URL.createObjectURL(makeDemoWav(objectId, durationMs));
  demoUrls.set(objectId, url);
  return url;
}
