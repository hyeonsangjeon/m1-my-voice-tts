const waveformCache = new Map<string, number[]>();
const BAR_COUNT = 126;

function waveformFor(key: string): number[] {
  const cached = waveformCache.get(key);
  if (cached) return cached;

  let seed = 0;
  for (let index = 0; index < key.length; index += 1) {
    seed = (Math.imul(seed, 31) + key.charCodeAt(index)) >>> 0;
  }
  const values = Array.from({length: BAR_COUNT}, (_, index) => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    const noise = (seed & 0xffff) / 0xffff;
    const phrase = Math.sin(((index + 2) / BAR_COUNT) * Math.PI * 6.5) ** 2;
    return 14 + Math.round((0.28 + 0.72 * phrase) * (12 + noise * 22));
  });
  waveformCache.set(key, values);
  return values;
}

interface WaveformProps {
  objectId: string;
  progress: number;
  active: boolean;
  label: string;
  onSeek: (ratio: number) => void;
}

export function Waveform({objectId, progress, active, label, onSeek}: WaveformProps) {
  const values = waveformFor(objectId);
  const clampedProgress = Math.max(0, Math.min(1, progress));
  return (
    <div className={`waveform${active ? " waveform--active" : ""}`}>
      <div className="waveform-bars" aria-hidden="true">
        {values.map((height, index) => (
          <span
            key={`${objectId}-${index}`}
            className={index / values.length <= clampedProgress ? "waveform-bar--played" : undefined}
            style={{height: `${height}%`}}
          />
        ))}
        {active ? <i className="waveform-playhead" style={{left: `${clampedProgress * 100}%`}} /> : null}
      </div>
      <input
        type="range"
        min="0"
        max="1000"
        step="1"
        value={Math.round(clampedProgress * 1000)}
        disabled={!active}
        aria-label={`${label} 재생 위치`}
        onChange={(event) => onSeek(Number(event.currentTarget.value) / 1000)}
      />
    </div>
  );
}
