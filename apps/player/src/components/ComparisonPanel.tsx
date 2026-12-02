import type {AudioAsset, SynthesisArtifact} from "../../shared/contracts";
import type {EvaluationSample} from "../catalog";
import type {AudioPlayerState, AudioSource} from "../useAudioPlayer";
import {PauseIcon, PlayIcon} from "./Icons";
import {Waveform} from "./Waveform";

interface ComparisonPanelProps {
  sample: EvaluationSample;
  zeroShot: SynthesisArtifact | null;
  fineTuned: SynthesisArtifact | null;
  playerState: AudioPlayerState;
  onToggle: (source: AudioSource) => Promise<void>;
  onSeek: (objectId: string, ratio: number) => void;
  onInspectArtifact: (artifact: SynthesisArtifact) => void;
}

interface TransportRowProps {
  label: string;
  audio: AudioAsset;
  playerState: AudioPlayerState;
  onToggle: (source: AudioSource) => Promise<void>;
  onSeek: (objectId: string, ratio: number) => void;
  onActivate?: () => void;
}

function formatClock(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "00:00";
  const whole = Math.floor(seconds);
  const minutes = Math.floor(whole / 60);
  const remainder = whole % 60;
  return `${String(minutes).padStart(2, "0")}:${String(remainder).padStart(2, "0")}`;
}

function TransportRow({
  label,
  audio,
  playerState,
  onToggle,
  onSeek,
  onActivate,
}: TransportRowProps) {
  const active = playerState.objectId === audio.object_id;
  const playing = active && playerState.playing;
  const duration = active ? playerState.duration : audio.duration_ms / 1000;
  const currentTime = active ? playerState.currentTime : 0;
  const progress = duration > 0 ? currentTime / duration : 0;

  return (
    <section className={`transport-row${playing ? " transport-row--playing" : ""}`} aria-label={label}>
      <h3>{label}</h3>
      <button
        className="transport-button"
        type="button"
        aria-label={`${label} ${playing ? "일시 정지" : "재생"}`}
        onClick={() => {
          onActivate?.();
          void onToggle({objectId: audio.object_id, durationMs: audio.duration_ms});
        }}
      >
        {playing ? <PauseIcon /> : <PlayIcon />}
      </button>
      <Waveform
        objectId={audio.object_id}
        progress={progress}
        active={active}
        label={label}
        onSeek={(ratio) => onSeek(audio.object_id, ratio)}
      />
      <time className="transport-time">
        {formatClock(currentTime)} / {formatClock(duration)}
      </time>
      {active && playerState.error ? <span className="sr-only" aria-live="polite">재생할 수 없습니다.</span> : null}
    </section>
  );
}

export function ComparisonPanel({
  sample,
  zeroShot,
  fineTuned,
  playerState,
  onToggle,
  onSeek,
  onInspectArtifact,
}: ComparisonPanelProps) {
  return (
    <section className="comparison-panel" aria-labelledby="comparison-heading">
      <h2 id="comparison-heading">비교 듣기</h2>
      <div className="transport-list">
        <TransportRow
          label="원본"
          audio={sample.reference.playback_audio}
          playerState={playerState}
          onToggle={onToggle}
          onSeek={onSeek}
        />
        {zeroShot ? (
          <TransportRow
            label="Zero-shot"
            audio={zeroShot.playback_audio}
            playerState={playerState}
            onToggle={onToggle}
            onSeek={onSeek}
            onActivate={() => onInspectArtifact(zeroShot)}
          />
        ) : null}
        {fineTuned ? (
          <TransportRow
            label="Fine-tuned"
            audio={fineTuned.playback_audio}
            playerState={playerState}
            onToggle={onToggle}
            onSeek={onSeek}
            onActivate={() => onInspectArtifact(fineTuned)}
          />
        ) : null}
      </div>
    </section>
  );
}
