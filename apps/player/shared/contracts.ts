export type Language = "ko-KR" | "en-US";
export type SynthesisVariant = "zero_shot" | "fine_tuned";

export interface AudioAsset {
  object_id: string;
  sha256: string;
  byte_size: number;
  media_type: "audio/wav" | "audio/ogg";
  codec: "pcm_s16le" | "opus";
  sample_rate_hz: number;
  channels: 1 | 2;
  sample_width_bits: number | null;
  frame_count: number;
  duration_ms: number;
}

export interface PlaybackAudioAsset extends AudioAsset {
  media_type: "audio/ogg";
  codec: "opus";
  sample_rate_hz: 48_000;
  channels: 1;
  sample_width_bits: null;
  source_audio_sha256: string;
}

export interface TextArtifact {
  text_id: string;
  content: string;
}

export interface SynthesisArtifact {
  schema_version: "t07-synthesis-artifact.v1";
  artifact_id: string;
  run_id: string;
  evaluation_item_id: string;
  sample_id: string;
  variant: SynthesisVariant;
  model: {
    model_id: string;
    family: string;
    display_name: string;
  };
  checkpoint: {
    checkpoint_id: string;
    kind: "base" | "full_finetune" | "lora" | "merged_adapter";
    display_name: string;
    training_step: number | null;
    epoch: number | null;
  };
  language: Language;
  text: TextArtifact;
  reference: {
    reference_id: string;
    language: Language;
    transcript: TextArtifact | null;
    audio: AudioAsset;
    playback_audio: PlaybackAudioAsset;
  };
  generated_audio: AudioAsset;
  playback_audio: PlaybackAudioAsset;
  settings: {
    config_id: string;
    config_sha256: string;
    conditioning_mode: "reference_audio" | "checkpoint_only";
    seed: number;
    temperature: number | null;
    top_p: number | null;
    top_k: number | null;
    repetition_penalty: number | null;
    guidance_scale: number | null;
    max_new_tokens: number | null;
    inference_steps: number | null;
    speed: number;
    precision: "fp32" | "fp16" | "bf16" | "int8" | "int4";
    streaming: false;
  };
  metrics: {
    metric_profile_id: string;
    metric_profile_sha256: string;
    cer: number | null;
    wer: number | null;
    speaker_similarity: number | null;
  };
}

export interface PlayerCatalog {
  schema_version: "t07-player-catalog.v1";
  catalog_id: string;
  artifacts: SynthesisArtifact[];
}

const ARTIFACT_KEYS = [
  "schema_version",
  "artifact_id",
  "run_id",
  "evaluation_item_id",
  "sample_id",
  "variant",
  "model",
  "checkpoint",
  "language",
  "text",
  "reference",
  "generated_audio",
  "playback_audio",
  "settings",
  "metrics",
] as const;
const AUDIO_KEYS = [
  "object_id",
  "sha256",
  "byte_size",
  "media_type",
  "codec",
  "sample_rate_hz",
  "channels",
  "sample_width_bits",
  "frame_count",
  "duration_ms",
] as const;
const PLAYBACK_AUDIO_KEYS = [...AUDIO_KEYS, "source_audio_sha256"] as const;
const CHECKPOINT_KEYS = [
  "checkpoint_id",
  "kind",
  "display_name",
  "training_step",
  "epoch",
] as const;
const METRIC_KEYS = [
  "metric_profile_id",
  "metric_profile_sha256",
  "cer",
  "wer",
  "speaker_similarity",
] as const;
const REFERENCE_KEYS = [
  "reference_id",
  "language",
  "transcript",
  "audio",
  "playback_audio",
] as const;
const SETTINGS_KEYS = [
  "config_id",
  "config_sha256",
  "conditioning_mode",
  "seed",
  "temperature",
  "top_p",
  "top_k",
  "repetition_penalty",
  "guidance_scale",
  "max_new_tokens",
  "inference_steps",
  "speed",
  "precision",
  "streaming",
] as const;

const ARTIFACT_ID_PATTERN = /^syn_[0-9a-f]{32}$/;
const CATALOG_ID_PATTERN = /^cat_[0-9a-f]{32}$/;
const CHECKPOINT_ID_PATTERN = /^ckp_[0-9a-f]{32}$/;
const CONFIG_ID_PATTERN = /^cfg_[0-9a-f]{32}$/;
const EVALUATION_ITEM_ID_PATTERN = /^eval_[0-9a-f]{32}$/;
const FAMILY_PATTERN = /^[a-z][a-z0-9_]{1,63}$/;
const METRIC_PROFILE_ID_PATTERN = /^met_[0-9a-f]{32}$/;
const MODEL_ID_PATTERN = /^mdl_[0-9a-f]{32}$/;
const OBJECT_ID_PATTERN = /^obj_[0-9a-f]{32}$/;
const REFERENCE_ID_PATTERN = /^ref_[0-9a-f]{32}$/;
const RUN_ID_PATTERN = /^run_[0-9a-f]{32}$/;
const SAMPLE_ID_PATTERN = /^[a-z]{2,8}-[a-z0-9][a-z0-9_-]{0,31}$/;
const SHA256_PATTERN = /^[0-9a-f]{64}$/;
const TEXT_ID_PATTERN = /^txt_[0-9a-f]{32}$/;
const SAFE_DISPLAY_NAME_PATTERN = /^(?! )(?!.* $)(?!.*(?:https?:\/\/|\/|\\|[?#]))[^\u0000-\u001F\u007F\u202A-\u202E\u2066-\u2069]+$/i;
const SAFE_TEXT_PATTERN = /^(?=.*\S)[^\u0000-\u001F\u007F]+$/;
const OPUS_SAMPLE_RATES = new Set([8_000, 12_000, 16_000, 24_000, 48_000]);
const PLAYBACK_DURATION_TOLERANCE_MS = 100;

interface AudioLimits {
  maxByteSize: number;
  maxDurationMs: number;
  maxFrameCount: number;
  playback: boolean;
}

const GENERATED_AUDIO_LIMITS: AudioLimits = {
  maxByteSize: 104_857_600,
  maxDurationMs: 300_000,
  maxFrameCount: 57_600_000,
  playback: false,
};
const PLAYBACK_AUDIO_LIMITS: AudioLimits = {
  ...GENERATED_AUDIO_LIMITS,
  maxFrameCount: 14_400_000,
  playback: true,
};
const REFERENCE_AUDIO_LIMITS: AudioLimits = {
  maxByteSize: 52_428_800,
  maxDurationMs: 60_000,
  maxFrameCount: 57_600_000,
  playback: false,
};
const REFERENCE_PLAYBACK_AUDIO_LIMITS: AudioLimits = {
  ...REFERENCE_AUDIO_LIMITS,
  maxFrameCount: 2_880_000,
  playback: true,
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function hasExactKeys(value: Record<string, unknown>, keys: readonly string[]): boolean {
  const actualKeys = Object.keys(value);
  return (
    actualKeys.length === keys.length &&
    keys.every((key) => Object.prototype.hasOwnProperty.call(value, key))
  );
}

function hasPattern(value: unknown, pattern: RegExp): value is string {
  return typeof value === "string" && pattern.test(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isIntegerBetween(value: unknown, minimum: number, maximum: number): value is number {
  return Number.isInteger(value) && (value as number) >= minimum && (value as number) <= maximum;
}

function isNullableFiniteBetween(
  value: unknown,
  minimum: number,
  maximum: number,
  exclusiveMinimum = false,
): value is number | null {
  return (
    value === null ||
    (isFiniteNumber(value) &&
      (exclusiveMinimum ? value > minimum : value >= minimum) &&
      value <= maximum)
  );
}

function isNullableIntegerBetween(
  value: unknown,
  minimum: number,
  maximum: number,
): value is number | null {
  return value === null || isIntegerBetween(value, minimum, maximum);
}

function hasCodePointLength(value: string, minimum: number, maximum: number): boolean {
  let length = 0;
  for (const _character of value) {
    length += 1;
    if (length > maximum) return false;
  }
  return length >= minimum && length <= maximum;
}

function isSafeDisplayName(value: unknown): value is string {
  return (
    typeof value === "string" &&
    hasCodePointLength(value, 1, 100) &&
    SAFE_DISPLAY_NAME_PATTERN.test(value)
  );
}

function isLanguage(value: unknown): value is Language {
  return value === "ko-KR" || value === "en-US";
}

function isTextArtifact(value: unknown): value is TextArtifact {
  if (!isRecord(value) || !hasExactKeys(value, ["text_id", "content"])) return false;
  return (
    hasPattern(value.text_id, TEXT_ID_PATTERN) &&
    typeof value.content === "string" &&
    hasCodePointLength(value.content, 1, 1_000) &&
    SAFE_TEXT_PATTERN.test(value.content)
  );
}

function hasValidAudio(value: unknown, limits: AudioLimits): value is AudioAsset {
  if (
    !isRecord(value) ||
    !hasExactKeys(value, limits.playback ? PLAYBACK_AUDIO_KEYS : AUDIO_KEYS)
  ) {
    return false;
  }

  if (
    !hasPattern(value.object_id, OBJECT_ID_PATTERN) ||
    !hasPattern(value.sha256, SHA256_PATTERN) ||
    !isIntegerBetween(value.byte_size, 1, limits.maxByteSize) ||
    !isIntegerBetween(value.sample_rate_hz, 8_000, 192_000) ||
    !isIntegerBetween(value.channels, 1, 2) ||
    !isIntegerBetween(value.frame_count, 1, limits.maxFrameCount) ||
    !isIntegerBetween(value.duration_ms, 1, limits.maxDurationMs)
  ) {
    return false;
  }

  const expectedDurationMs = Math.floor(
    (value.frame_count * 1_000 + Math.floor(value.sample_rate_hz / 2)) /
      value.sample_rate_hz,
  );
  if (value.duration_ms !== expectedDurationMs) return false;

  const isWav =
    value.media_type === "audio/wav" &&
    value.codec === "pcm_s16le" &&
    value.sample_width_bits === 16;
  const isOgg =
    value.media_type === "audio/ogg" &&
    value.codec === "opus" &&
    OPUS_SAMPLE_RATES.has(value.sample_rate_hz) &&
    value.sample_width_bits === null;
  if (!isWav && !isOgg) return false;

  return (
    !limits.playback ||
    (isOgg &&
      value.sample_rate_hz === 48_000 &&
      value.channels === 1 &&
      hasPattern(value.source_audio_sha256, SHA256_PATTERN))
  );
}

function isModel(value: unknown): value is SynthesisArtifact["model"] {
  if (!isRecord(value) || !hasExactKeys(value, ["model_id", "family", "display_name"])) {
    return false;
  }
  return (
    hasPattern(value.model_id, MODEL_ID_PATTERN) &&
    hasPattern(value.family, FAMILY_PATTERN) &&
    isSafeDisplayName(value.display_name)
  );
}

function isCheckpoint(value: unknown): value is SynthesisArtifact["checkpoint"] {
  if (!isRecord(value) || !hasExactKeys(value, CHECKPOINT_KEYS)) return false;
  return (
    hasPattern(value.checkpoint_id, CHECKPOINT_ID_PATTERN) &&
    (value.kind === "base" ||
      value.kind === "full_finetune" ||
      value.kind === "lora" ||
      value.kind === "merged_adapter") &&
    isSafeDisplayName(value.display_name) &&
    (value.training_step === null ||
      (Number.isSafeInteger(value.training_step) && (value.training_step as number) >= 0)) &&
    (value.epoch === null ||
      (isFiniteNumber(value.epoch) &&
        value.epoch >= 0 &&
        value.epoch <= Number.MAX_SAFE_INTEGER))
  );
}

function isReference(value: unknown): value is SynthesisArtifact["reference"] {
  if (!isRecord(value) || !hasExactKeys(value, REFERENCE_KEYS)) return false;
  return (
    hasPattern(value.reference_id, REFERENCE_ID_PATTERN) &&
    isLanguage(value.language) &&
    (value.transcript === null || isTextArtifact(value.transcript)) &&
    hasValidAudio(value.audio, REFERENCE_AUDIO_LIMITS) &&
    hasValidAudio(value.playback_audio, REFERENCE_PLAYBACK_AUDIO_LIMITS)
  );
}

function isSettings(value: unknown): value is SynthesisArtifact["settings"] {
  if (!isRecord(value) || !hasExactKeys(value, SETTINGS_KEYS)) return false;
  return (
    hasPattern(value.config_id, CONFIG_ID_PATTERN) &&
    hasPattern(value.config_sha256, SHA256_PATTERN) &&
    (value.conditioning_mode === "reference_audio" ||
      value.conditioning_mode === "checkpoint_only") &&
    isIntegerBetween(value.seed, 0, 4_294_967_295) &&
    isNullableFiniteBetween(value.temperature, 0, 5, true) &&
    isNullableFiniteBetween(value.top_p, 0, 1, true) &&
    isNullableIntegerBetween(value.top_k, 0, 100_000) &&
    isNullableFiniteBetween(value.repetition_penalty, 0, 10, true) &&
    isNullableFiniteBetween(value.guidance_scale, 0, 100) &&
    isNullableIntegerBetween(value.max_new_tokens, 1, 1_000_000) &&
    isNullableIntegerBetween(value.inference_steps, 1, 10_000) &&
    isFiniteNumber(value.speed) &&
    value.speed >= 0.25 &&
    value.speed <= 4 &&
    (value.precision === "fp32" ||
      value.precision === "fp16" ||
      value.precision === "bf16" ||
      value.precision === "int8" ||
      value.precision === "int4") &&
    value.streaming === false
  );
}

function isMetrics(value: unknown): value is SynthesisArtifact["metrics"] {
  if (!isRecord(value) || !hasExactKeys(value, METRIC_KEYS)) return false;
  return (
    hasPattern(value.metric_profile_id, METRIC_PROFILE_ID_PATTERN) &&
    hasPattern(value.metric_profile_sha256, SHA256_PATTERN) &&
    (value.cer === null || (isFiniteNumber(value.cer) && value.cer >= 0)) &&
    (value.wer === null || (isFiniteNumber(value.wer) && value.wer >= 0)) &&
    isNullableFiniteBetween(value.speaker_similarity, -1, 1)
  );
}

function isArtifact(value: unknown): value is SynthesisArtifact {
  if (!isRecord(value) || !hasExactKeys(value, ARTIFACT_KEYS)) return false;
  if (
    value.schema_version !== "t07-synthesis-artifact.v1" ||
    !hasPattern(value.artifact_id, ARTIFACT_ID_PATTERN) ||
    !hasPattern(value.run_id, RUN_ID_PATTERN) ||
    !hasPattern(value.evaluation_item_id, EVALUATION_ITEM_ID_PATTERN) ||
    !hasPattern(value.sample_id, SAMPLE_ID_PATTERN) ||
    (value.variant !== "zero_shot" && value.variant !== "fine_tuned") ||
    !isModel(value.model) ||
    !isCheckpoint(value.checkpoint) ||
    !isLanguage(value.language) ||
    !isTextArtifact(value.text) ||
    !isReference(value.reference) ||
    !hasValidAudio(value.generated_audio, GENERATED_AUDIO_LIMITS) ||
    !hasValidAudio(value.playback_audio, PLAYBACK_AUDIO_LIMITS) ||
    !isSettings(value.settings) ||
    !isMetrics(value.metrics)
  ) {
    return false;
  }

  if (value.language === "ko-KR") {
    if (!value.sample_id.startsWith("ko-") || value.metrics.wer !== null) return false;
  } else if (!value.sample_id.startsWith("en-") || value.metrics.cer !== null) {
    return false;
  }

  if (value.variant === "zero_shot") {
    if (value.checkpoint.kind !== "base") return false;
  } else if (value.checkpoint.kind === "base") {
    return false;
  }

  const generatedAudio = value.generated_audio;
  const playbackAudio = value.playback_audio as PlaybackAudioAsset;
  const reference = value.reference;
  const generatedDiffersFromReference = [
    reference.audio,
    reference.playback_audio,
  ].every(
    (referenceAudio) =>
      generatedAudio.object_id !== referenceAudio.object_id &&
      playbackAudio.object_id !== referenceAudio.object_id &&
      generatedAudio.sha256 !== referenceAudio.sha256 &&
      playbackAudio.sha256 !== referenceAudio.sha256,
  );
  const playbackProvenanceMatches =
    playbackAudio.source_audio_sha256 === generatedAudio.sha256 &&
    reference.playback_audio.source_audio_sha256 === reference.audio.sha256;
  const playbackDurationsMatch =
    Math.abs(playbackAudio.duration_ms - generatedAudio.duration_ms) <=
      PLAYBACK_DURATION_TOLERANCE_MS &&
    Math.abs(
      reference.playback_audio.duration_ms - reference.audio.duration_ms,
    ) <= PLAYBACK_DURATION_TOLERANCE_MS;

  return (
    generatedDiffersFromReference &&
    playbackProvenanceMatches &&
    playbackDurationsMatch
  );
}

function sameText(left: TextArtifact, right: TextArtifact): boolean {
  return left.text_id === right.text_id && left.content === right.content;
}

function sameAudio(left: AudioAsset, right: AudioAsset): boolean {
  return (
    left.object_id === right.object_id &&
    left.sha256 === right.sha256 &&
    left.byte_size === right.byte_size &&
    left.media_type === right.media_type &&
    left.codec === right.codec &&
    left.sample_rate_hz === right.sample_rate_hz &&
    left.channels === right.channels &&
    left.sample_width_bits === right.sample_width_bits &&
    left.frame_count === right.frame_count &&
    left.duration_ms === right.duration_ms
  );
}

function sameReference(
  left: SynthesisArtifact["reference"],
  right: SynthesisArtifact["reference"],
): boolean {
  const sameTranscript =
    left.transcript === null
      ? right.transcript === null
      : right.transcript !== null && sameText(left.transcript, right.transcript);
  return (
    left.reference_id === right.reference_id &&
    left.language === right.language &&
    sameTranscript &&
    sameAudio(left.audio, right.audio) &&
    sameAudio(left.playback_audio, right.playback_audio)
  );
}

function sameModel(
  left: SynthesisArtifact["model"],
  right: SynthesisArtifact["model"],
): boolean {
  return left.family === right.family && left.display_name === right.display_name;
}

function sameCheckpoint(
  left: SynthesisArtifact["checkpoint"],
  right: SynthesisArtifact["checkpoint"],
): boolean {
  return (
    left.kind === right.kind &&
    left.display_name === right.display_name &&
    left.training_step === right.training_step &&
    left.epoch === right.epoch
  );
}

function candidateKey(artifact: SynthesisArtifact): string {
  return artifact.variant === "zero_shot"
    ? `zero_shot:${artifact.model.model_id}`
    : `fine_tuned:${artifact.model.model_id}:${artifact.checkpoint.checkpoint_id}`;
}

export function isPlayerCatalog(value: unknown): value is PlayerCatalog {
  if (!isRecord(value) || !hasExactKeys(value, ["schema_version", "catalog_id", "artifacts"])) {
    return false;
  }
  if (
    value.schema_version !== "t07-player-catalog.v1" ||
    !hasPattern(value.catalog_id, CATALOG_ID_PATTERN) ||
    !Array.isArray(value.artifacts) ||
    value.artifacts.length < 1 ||
    value.artifacts.length > 10_000 ||
    !value.artifacts.every(isArtifact)
  ) {
    return false;
  }

  const artifacts = value.artifacts;
  const artifactIds = new Set<string>();
  const baseCheckpointByModel = new Map<string, string>();
  const candidateAudioOwners = new Map<string, string>();
  const audioByObjectId = new Map<string, AudioAsset>();
  const checkpointsById = new Map<string, SynthesisArtifact["checkpoint"]>();
  const checkpointModels = new Map<string, string>();
  const configHashes = new Map<string, string>();
  const metricProfileHashes = new Map<string, string>();
  const modelsById = new Map<string, SynthesisArtifact["model"]>();
  const referencesById = new Map<string, SynthesisArtifact["reference"]>();
  const referenceAudioHashes = new Set<string>();
  const referenceObjectIds = new Set<string>();
  const sampleEvaluationIds = new Map<string, string>();
  const textContentById = new Map<string, string>();
  const evaluationGroups = new Map<
    string,
    {
      representative: SynthesisArtifact;
      candidates: Set<string>;
      hasFineTuned: boolean;
      hasZeroShot: boolean;
      modelVariants: Map<string, {hasFineTuned: boolean; hasZeroShot: boolean}>;
    }
  >();

  for (const artifact of artifacts) {
    referenceAudioHashes.add(artifact.reference.audio.sha256);
    referenceAudioHashes.add(artifact.reference.playback_audio.sha256);
    referenceObjectIds.add(artifact.reference.audio.object_id);
    referenceObjectIds.add(artifact.reference.playback_audio.object_id);
  }

  for (const artifact of artifacts) {
    if (artifactIds.has(artifact.artifact_id)) return false;
    artifactIds.add(artifact.artifact_id);

    const previousModel = modelsById.get(artifact.model.model_id);
    if (previousModel && !sameModel(previousModel, artifact.model)) return false;
    modelsById.set(artifact.model.model_id, artifact.model);

    const previousCheckpoint = checkpointsById.get(artifact.checkpoint.checkpoint_id);
    if (previousCheckpoint && !sameCheckpoint(previousCheckpoint, artifact.checkpoint)) return false;
    checkpointsById.set(artifact.checkpoint.checkpoint_id, artifact.checkpoint);

    const previousCheckpointModel = checkpointModels.get(artifact.checkpoint.checkpoint_id);
    if (previousCheckpointModel && previousCheckpointModel !== artifact.model.model_id) {
      return false;
    }
    checkpointModels.set(artifact.checkpoint.checkpoint_id, artifact.model.model_id);

    if (artifact.variant === "zero_shot") {
      const previousBaseCheckpoint = baseCheckpointByModel.get(artifact.model.model_id);
      if (
        previousBaseCheckpoint &&
        previousBaseCheckpoint !== artifact.checkpoint.checkpoint_id
      ) {
        return false;
      }
      baseCheckpointByModel.set(
        artifact.model.model_id,
        artifact.checkpoint.checkpoint_id,
      );
    }

    const previousConfigHash = configHashes.get(artifact.settings.config_id);
    if (previousConfigHash && previousConfigHash !== artifact.settings.config_sha256) {
      return false;
    }
    configHashes.set(artifact.settings.config_id, artifact.settings.config_sha256);

    const previousMetricHash = metricProfileHashes.get(artifact.metrics.metric_profile_id);
    if (
      previousMetricHash &&
      previousMetricHash !== artifact.metrics.metric_profile_sha256
    ) {
      return false;
    }
    metricProfileHashes.set(
      artifact.metrics.metric_profile_id,
      artifact.metrics.metric_profile_sha256,
    );

    const previousEvaluationId = sampleEvaluationIds.get(artifact.sample_id);
    if (previousEvaluationId && previousEvaluationId !== artifact.evaluation_item_id) {
      return false;
    }
    sampleEvaluationIds.set(artifact.sample_id, artifact.evaluation_item_id);

    const texts = artifact.reference.transcript
      ? [artifact.text, artifact.reference.transcript]
      : [artifact.text];
    for (const text of texts) {
      const previousContent = textContentById.get(text.text_id);
      if (previousContent !== undefined && previousContent !== text.content) return false;
      textContentById.set(text.text_id, text.content);
    }

    const previousReference = referencesById.get(artifact.reference.reference_id);
    if (previousReference && !sameReference(previousReference, artifact.reference)) return false;
    referencesById.set(artifact.reference.reference_id, artifact.reference);

    for (const audio of [
      artifact.reference.audio,
      artifact.reference.playback_audio,
      artifact.generated_audio,
      artifact.playback_audio,
    ]) {
      const previous = audioByObjectId.get(audio.object_id);
      if (previous && !sameAudio(previous, audio)) return false;
      audioByObjectId.set(audio.object_id, audio);
    }

    for (const objectId of [
      artifact.generated_audio.object_id,
      artifact.playback_audio.object_id,
    ]) {
      if (referenceObjectIds.has(objectId)) return false;
      const owner = candidateAudioOwners.get(objectId);
      if (owner && owner !== artifact.artifact_id) return false;
      candidateAudioOwners.set(objectId, artifact.artifact_id);
    }

    if (
      referenceAudioHashes.has(artifact.generated_audio.sha256) ||
      referenceAudioHashes.has(artifact.playback_audio.sha256)
    ) {
      return false;
    }

    const key = candidateKey(artifact);
    const group = evaluationGroups.get(artifact.evaluation_item_id);
    if (!group) {
      evaluationGroups.set(artifact.evaluation_item_id, {
        representative: artifact,
        candidates: new Set([key]),
        hasFineTuned: artifact.variant === "fine_tuned",
        hasZeroShot: artifact.variant === "zero_shot",
        modelVariants: new Map([
          [
            artifact.model.model_id,
            {
              hasFineTuned: artifact.variant === "fine_tuned",
              hasZeroShot: artifact.variant === "zero_shot",
            },
          ],
        ]),
      });
      continue;
    }

    const representative = group.representative;
    if (
      artifact.sample_id !== representative.sample_id ||
      artifact.language !== representative.language ||
      !sameText(artifact.text, representative.text) ||
      !sameReference(artifact.reference, representative.reference) ||
      artifact.metrics.metric_profile_id !== representative.metrics.metric_profile_id ||
      artifact.metrics.metric_profile_sha256 !== representative.metrics.metric_profile_sha256 ||
      group.candidates.has(key)
    ) {
      return false;
    }
    group.candidates.add(key);
    group.hasFineTuned ||= artifact.variant === "fine_tuned";
    group.hasZeroShot ||= artifact.variant === "zero_shot";
    const modelVariants = group.modelVariants.get(artifact.model.model_id) ?? {
      hasFineTuned: false,
      hasZeroShot: false,
    };
    modelVariants.hasFineTuned ||= artifact.variant === "fine_tuned";
    modelVariants.hasZeroShot ||= artifact.variant === "zero_shot";
    group.modelVariants.set(artifact.model.model_id, modelVariants);
  }

  return [...evaluationGroups.values()].every(
    (group) =>
      group.hasZeroShot &&
      [...group.modelVariants.values()].every(
        (variants) => !variants.hasFineTuned || variants.hasZeroShot,
      ),
  );
}
