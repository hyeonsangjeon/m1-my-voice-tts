import {execFileSync} from "node:child_process";
import {createHash, randomBytes} from "node:crypto";
import {mkdir, readFile, readdir, stat, writeFile} from "node:fs/promises";
import path from "node:path";

import {isPlayerCatalog} from "../shared/contracts.ts";

const [, , fixtureArgument, outputArgument] = process.argv;
if (!fixtureArgument || !outputArgument) {
  throw new Error(
    "Usage: node scripts/build-synthetic-demo.mjs <fixture.json> <empty-output-directory>",
  );
}

const fixturePath = path.resolve(fixtureArgument);
const outputDirectory = path.resolve(outputArgument);
const catalog = JSON.parse(await readFile(fixturePath, "utf8"));
if (!isPlayerCatalog(catalog)) {
  throw new Error("Input fixture does not match the player catalog contract");
}

const demoText = new Map([
  [
    "ko-0128",
    {
      sampleId: "ko-demo-001",
      content: "현재 재생되는 음성은 배포 확인용 합성 데모 톤입니다.",
    },
  ],
  [
    "ko-1042",
    {
      sampleId: "ko-demo-002",
      content:
        "실제 학습 결과는 데이터 정제와 모델 학습 후 이 자리에 표시됩니다.",
    },
  ],
  [
    "en-0001",
    {
      sampleId: "en-demo-001",
      content: "This is a synthetic deployment test tone, not a trained voice.",
    },
  ],
]);

for (const artifact of catalog.artifacts) {
  if (!demoText.has(artifact.sample_id)) {
    throw new Error(
      `Synthetic demo supports only the public fixture samples; found ${artifact.sample_id}`,
    );
  }
}

await mkdir(outputDirectory, {recursive: true});
if ((await readdir(outputDirectory)).length > 0) {
  throw new Error("Synthetic demo output directory must be empty");
}

const rotatedIds = new Map();
function rotateOpaqueIds(value) {
  if (Array.isArray(value)) {
    for (const item of value) rotateOpaqueIds(item);
    return;
  }
  if (!value || typeof value !== "object") return;

  for (const [key, child] of Object.entries(value)) {
    if (
      typeof child === "string" &&
      /^(cat|syn|run|eval|mdl|ckp|txt|ref|obj|cfg|met)_[0-9a-f]{32}$/.test(
        child,
      )
    ) {
      let replacement = rotatedIds.get(child);
      if (!replacement) {
        replacement = `${child.slice(0, child.indexOf("_") + 1)}${randomBytes(16).toString("hex")}`;
        rotatedIds.set(child, replacement);
      }
      value[key] = replacement;
    } else {
      rotateOpaqueIds(child);
    }
  }
}
rotateOpaqueIds(catalog);

for (const artifact of catalog.artifacts) {
  const demo = demoText.get(artifact.sample_id);
  if (!demo) throw new Error(`Missing demo text for ${artifact.sample_id}`);
  artifact.sample_id = demo.sampleId;
  artifact.model.family = "other_tts";
  artifact.model.display_name = "Synthetic deployment demo";
  artifact.checkpoint.display_name =
    artifact.variant === "zero_shot"
      ? "Synthetic baseline tone"
      : "Synthetic trained placeholder";
  artifact.text.content = demo.content;
  artifact.reference.transcript = null;
  artifact.metrics.cer = null;
  artifact.metrics.wer = null;
  artifact.metrics.speaker_similarity = null;
}

const audioByObjectId = new Map();
for (const artifact of catalog.artifacts) {
  for (const audio of [artifact.reference.playback_audio, artifact.playback_audio]) {
    const existing = audioByObjectId.get(audio.object_id);
    if (existing && existing.duration_ms !== audio.duration_ms) {
      throw new Error(`Conflicting duration for ${audio.object_id}`);
    }
    audioByObjectId.set(audio.object_id, audio);
  }
}

const metadataByObjectId = new Map();
const sortedAudio = [...audioByObjectId.values()].sort((left, right) =>
  left.object_id.localeCompare(right.object_id),
);

for (const [index, audio] of sortedAudio.entries()) {
  const shard = audio.object_id.slice(4, 6);
  const audioDirectory = path.join(outputDirectory, "audio", shard);
  await mkdir(audioDirectory, {recursive: true});
  const outputPath = path.join(audioDirectory, `${audio.object_id}.opus`);
  const durationSeconds = audio.duration_ms / 1000;
  const frequency = 180 + index * 37;

  execFileSync(
    "ffmpeg",
    [
      "-hide_banner",
      "-loglevel",
      "error",
      "-f",
      "lavfi",
      "-i",
      `sine=frequency=${frequency}:sample_rate=48000:duration=${durationSeconds}`,
      "-af",
      `afade=t=in:st=0:d=0.05,afade=t=out:st=${Math.max(0, durationSeconds - 0.05)}:d=0.05`,
      "-ac",
      "1",
      "-c:a",
      "libopus",
      "-b:a",
      "64k",
      "-application",
      "audio",
      "-y",
      outputPath,
    ],
    {stdio: "inherit"},
  );

  const bytes = await readFile(outputPath);
  const probe = JSON.parse(
    execFileSync(
      "ffprobe",
      [
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_frames",
        "-show_entries",
        "frame=nb_samples",
        "-of",
        "json",
        outputPath,
      ],
      {encoding: "utf8"},
    ),
  );
  const frameCount = probe.frames.reduce(
    (total, frame) => total + Number(frame.nb_samples),
    0,
  );
  const file = await stat(outputPath);
  metadataByObjectId.set(audio.object_id, {
    byte_size: file.size,
    duration_ms: Math.round((frameCount / 48_000) * 1000),
    frame_count: frameCount,
    sha256: createHash("sha256").update(bytes).digest("hex"),
  });
}

function applyPlaybackMetadata(audio) {
  const metadata = metadataByObjectId.get(audio.object_id);
  if (!metadata) throw new Error(`Missing generated audio for ${audio.object_id}`);
  Object.assign(audio, metadata);
}

function canonicalFromPlayback(audio) {
  const {source_audio_sha256: _source, ...canonical} = audio;
  return canonical;
}

for (const artifact of catalog.artifacts) {
  applyPlaybackMetadata(artifact.reference.playback_audio);
  artifact.reference.audio = canonicalFromPlayback(
    artifact.reference.playback_audio,
  );
  artifact.reference.playback_audio.source_audio_sha256 =
    artifact.reference.audio.sha256;

  applyPlaybackMetadata(artifact.playback_audio);
  artifact.generated_audio = canonicalFromPlayback(artifact.playback_audio);
  artifact.playback_audio.source_audio_sha256 = artifact.generated_audio.sha256;
}

if (!isPlayerCatalog(catalog)) {
  throw new Error("Generated synthetic catalog does not match the player contract");
}

const catalogDirectory = path.join(outputDirectory, "catalog");
await mkdir(catalogDirectory, {recursive: true});
await writeFile(
  path.join(catalogDirectory, "t07-player-catalog.v1.json"),
  `${JSON.stringify(catalog, null, 2)}\n`,
  {encoding: "utf8", flag: "wx"},
);

console.log(
  `Created ${metadataByObjectId.size} synthetic Opus objects and one validated catalog.`,
);
