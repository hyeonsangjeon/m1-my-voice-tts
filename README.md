# m1-my-voice-tts

[English](README.md) | [한국어](README.ko.md)

An open-source, privacy-first Korean/English cross-lingual TTS engineering pipeline—from deterministic audio derivation and multi-ASR consensus QA to a local listening evaluation player and Apple Silicon `MLX-Audio` presets—with zero raw voice data committed to Git.

Single-speaker voice datasets carry biometric risk and silently degrade TTS training when clipped utterances, bad labels, or drift between resampled audio and evaluation manifests go unnoticed. This repository keeps public pipeline code, JSON schemas, and a fail-closed artifact guard in Git while keeping raw recordings, private manifests, and model weights strictly local. A 5-minute CC0 synthetic demo lets anyone run the end-to-end offline pipeline without personal audio or cloud credentials.

```text
  Source TAR + Ground Truth + 4 ASR CSVs (Private archive OR CC0 synthetic fixture)
       │
       ▼
  [T01] Ingest Manifest ────────► Streams TAR WAV headers in memory, verifies PCM16 & SHA-256
       │
       ▼
  [T02] Audio Derivation ───────► Deterministic 44.1 / 24 / 16 kHz mono WAVs (--verify-only)
       │
       ▼
  [T03] Multi-ASR Consensus QA ─► 4-ASR shortfall/boundary + audio checks → P1–P4 queue (auto_drop=false)
       │
       ▼
  [MLX-Audio / Matrix Runner] ──► Apple Silicon Qwen3-TTS 0.6B & 1.7B presets + immutable zero-shot runs
       │
       ▼
  [T07] Voice Lab Player ───────► Reference vs Zero-shot vs Fine-tuned listening UI (Local / Cloudflare Access+R2)
       │
  [CI Guard] scripts/ci/guard-repository.sh blocks audio/video/archives/weights/secrets/private schemas
```

## Architecture & Pipeline Stages

| Stage | Entrypoint | Role | Output Contract |
| --- | --- | --- | --- |
| **T01 Ingest** | `m1-voice-build-manifest` (`scripts/data/build_ingest_manifest.py`) | Joins TAR WAV headers with ground-truth and 4 ASR CSVs (`aws_transcribe`, `whisper_{base,medium,large}`) without extracting the archive | `t01-source-manifest.v1` JSONL + `.meta.json` |
| **T02 Derivation** | `m1-voice-build-derivatives` (`scripts/data/build_audio_derivatives.py`) | Extracts the left channel of verified dual-mono sources into immutable 44.1 / 24 / 16 kHz mono PCM16 WAVs (`ffmpeg` + Python fingerprinted) | `t02-audio-derivatives.v1` + `--verify-only` check |
| **T03 Consensus QA** | `m1-voice-build-qa` (`scripts/data/build_qa_manifest.py`) | Computes character shortfall, prefix/suffix omission consensus across 2 ASR families, `-40 dBFS` boundary silence, RMS/clipping, and duration z-scores | `t03-qa-metrics.v1` + P1–P4 `t03-review-queue.v1` (`auto_drop_eligible=false`) |
| **T07 Voice Lab Player** | `apps/player` (`npm --prefix apps/player run dev`) | Interactive React 19 + Vite A/B evaluation player with 1–5 ratings, language-specific issue tags, and optional private Cloudflare Worker + Access + R2 backend | `t07-player-catalog.v1`, `t07-synthesis-artifact.v1`, `t07-evaluation-notes.v2` |
| **Apple Silicon MLX-Audio & Zero-Shot Runner** | `m1-voice-mlx-preset` (`scripts/inference/run_mlx_audio_preset.py`), `scripts/experiments/run_qwen_zero_shot_matrix.py` | Checked-in Qwen3-TTS 0.6B/1.7B local presets (`presets/mlx_audio/`) plus an immutable, resumable multi-seed experiment runner enforcing offline Hugging Face env vars | `mlx-audio-preset-v1.schema.json`, `qwen-zero-shot-matrix-config-v1.schema.json` |
| **Repository Privacy Guard** | `bash scripts/ci/guard-repository.sh` | Fail-closed check rejecting audio, video (`.mp4`/`.mov`), TAR archives, model weights, secrets, >50 MiB files, private schemas, and unapproved T07 fixtures | Exit `0` clean / exit `1` rejected |

### What This Repository Verifies vs. Does Not Prove

- **Verified offline in CI (zero accounts, zero personal voice)**: Deterministic T01/T02/T03 pipeline mechanics, `ffmpeg` 44.1/24/16 kHz derivation and `--verify-only` convergence, 4-ASR consensus triage ordering with `auto_drop_eligible=false`, T07 JSON Schema and cross-record semantic validation, Voice Lab UI and Cloudflare Worker auth/R2 unit tests, `MLX-Audio` preset schema/plan/offline-mock checks, and repository artifact guard rules.
- **Not proved by offline tests or synthetic fixtures**: Live TTS voice naturalness (MOS), speaker similarity, Korean CER, English WER, or Apple Silicon inference latency/RTF for Qwen3-TTS or VoxCPM2 weights. Those numbers are **not measured** in CI and remain `null` until you supply local model weights and run live inference.
- **QA signal boundary**: T03 currently enables energy-based boundary silence (`-40 dBFS`) and unweighted PCM RMS/clipping checks; neural VAD and forced alignment are not yet implemented, which is why `auto_drop_eligible` stays `false` on every record.

## 5-Minute Reproducible Demo (Zero Personal Voice)

Everything in this walkthrough runs locally on a CC0 synthetic fixture with no cloud account, no Hugging Face model download, and no personal voice files.

### Prerequisites

- [`uv`](https://docs.astral.sh/uv/) (resolves pinned Python 3.11 against `uv.lock`)
- `ffmpeg` on `PATH`
- Node.js 24+ and `npm` (optional, for the interactive Voice Lab player)

### 1. Run the End-to-End Synthetic Data & QA Pipeline

```bash
uv sync --python 3.11 --frozen --extra contracts
uv run --python 3.11 --frozen --extra contracts m1-voice-run-demo --output-dir "$(mktemp -d)"
```

You can also invoke the script path directly with `uv run --python 3.11 --frozen --extra contracts python scripts/demo/run_synthetic_demo.py --output-dir "$(mktemp -d)"`.

Inside the isolated temporary directory (outside Git), the demo:

1. Synthesizes CC0 dual-mono 44.1 kHz PCM16 WAVs, `synthetic-cc0.tar`, and 4 mock ASR CSVs via `ffmpeg` from [`fixtures/public/synthetic-demo-corpus.public.json`](fixtures/public/synthetic-demo-corpus.public.json).
2. Runs **T01** ingest and validates `t01-source-manifest.jsonl` against [`schemas/t01-source-manifest-v1.schema.json`](schemas/t01-source-manifest-v1.schema.json).
3. Runs **T02** derivation into `44.1 kHz`, `24 kHz`, and `16 kHz` mono WAVs, then executes `--verify-only` to confirm immutable convergence.
4. Runs **T03** multi-ASR consensus QA, producing a strength-ordered P1/P2/P3 review queue where every record preserves `auto_drop_eligible=false`.

### 2. Launch the Local Voice Lab Evaluation Player

```bash
npm --prefix apps/player ci && npm --prefix apps/player run dev
```

Open `http://127.0.0.1:4173`. Local development mode loads the public-safe fixture [`fixtures/public/t07-player-catalog.public.json`](fixtures/public/t07-player-catalog.public.json) and browser-synthesized tones—no personal audio, email address, or Cloudflare Access token is required.

### Scope of the 5-Minute Demo

- **Proves**: Deterministic TAR ingest, multi-rate `ffmpeg` derivation + idempotency verification, multi-ASR consensus queue prioritization, JSON Schema contract checks, and Voice Lab UI rendering on your machine.
- **Does not prove**: Live TTS audio quality, cross-lingual pronunciation, speaker similarity, CER/WER, or Apple Silicon inference speed (audio is `ffmpeg`/browser-synthesized tones and ASR inputs are mock transcripts).

## Apple Silicon `MLX-Audio` Local Inference Presets

Checked-in presets under `presets/mlx_audio/` standardize local Qwen3-TTS inference on Apple Silicon without committing weights or personal prompts:

- [`presets/mlx_audio/qwen3-tts-0.6b-m1-local.json`](presets/mlx_audio/qwen3-tts-0.6b-m1-local.json) — 16 GB+ Apple Silicon local baseline (24 kHz, `ko`/`en`, `repetition_penalty=1.5`)
- [`presets/mlx_audio/qwen3-tts-1.7b-m1-local.json`](presets/mlx_audio/qwen3-tts-1.7b-m1-local.json) — 24 GB+ Apple Silicon higher-capacity preset (24 kHz, `ko`/`en`, `repetition_penalty=1.5`)

CLI entrypoint: `m1-voice-mlx-preset` ([`scripts/inference/run_mlx_audio_preset.py`](scripts/inference/run_mlx_audio_preset.py)), validated against [`schemas/mlx-audio-preset-v1.schema.json`](schemas/mlx-audio-preset-v1.schema.json).

### Deterministic Offline Verification (No Live Weights Required)

```bash
# List checked-in presets and hardware requirements
uv run --python 3.11 --frozen --extra contracts m1-voice-mlx-preset --list-presets

# Validate preset schema, runtime probe, and generation plan without loading weights
uv run --python 3.11 --frozen --extra contracts m1-voice-mlx-preset --preset qwen3-tts-0.6b-m1-local --plan-only

# Inspect all --offline-mock and --live options
uv run --python 3.11 --frozen --extra contracts m1-voice-mlx-preset --help
```

Running `--offline-mock` validates the request/receipt contract without live weights and emits a synthetic tone WAV plus a JSON receipt tagged `execution_mode="offline_mock_no_live_weights"` with all quality/latency metrics set to `null`.

### Live Local Weights Execution (User-Supplied Snapshot)

To synthesize real speech locally on Apple Silicon:

1. Install `mlx-audio==0.5.1` in your local Apple Silicon environment and download a Qwen3-TTS Hugging Face snapshot to a gitignored local directory.
2. Run `m1-voice-mlx-preset --preset qwen3-tts-0.6b-m1-local --live` (or `qwen3-tts-1.7b-m1-local`) with your local `--model-snapshot` and 24 kHz mono PCM16 `--ref-audio`.
3. Runtime execution forces `HF_HUB_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, and `TRANSFORMERS_OFFLINE=1` so weights load locally without outbound telemetry, and fails closed if `mlx-audio` or the snapshot directory is missing.

No MOS, RTF, CER, or WER benchmark numbers are reported here because live weights are not executed in CI. See [`docs/MLX_AUDIO_PRESET.md`](docs/MLX_AUDIO_PRESET.md) for preset contracts and [`docs/QWEN_ZERO_SHOT.md`](docs/QWEN_ZERO_SHOT.md) for the immutable multi-seed zero-shot matrix runner (`scripts/experiments/run_qwen_zero_shot_matrix.py`).

## Local Listening Evaluation Player (Voice Lab)

![Voice Lab desktop concept](docs/design/voice-lab-desktop-concept.png)

`apps/player` provides a single-screen listening interface for comparing checkpoints before and after fine-tuning:

- **A/B comparison**: Plays **Reference**, **Zero-shot**, and **Fine-tuned** tracks side by side for each evaluation sentence with Korean/English filters (`전체`, `한국어`, `English`) and single-active-audio transport/seek.
- **Structured evaluation (`v2`)**: Records a primary verdict, four 1–5 dimension scores, language-specific issue tags, and optional notes. Unmeasured (`null`) CER, WER, or speaker-similarity metrics render explicitly as unmeasured (`측정 전`) instead of `0`.
- **Optional private Cloudflare deployment**: Runs as one Cloudflare Worker with Static Assets (`run_worker_first=true`), Cloudflare Access (GitHub OAuth restricted to a single verified owner email) + Worker-side JWT validation, and a private R2 bucket serving opaque `obj_*` Opus files (`Cache-Control: private, no-store`, single byte Range, ETag-guarded `PUT /api/notes`). See [`docs/CLOUDFLARE_PLAYER.md`](docs/CLOUDFLARE_PLAYER.md) and [`apps/player/README.md`](apps/player/README.md).

## Cross-Lingual EN/KO Comparison Audio

Zero personal voice recordings are committed to this repository; `scripts/ci/guard-repository.sh` blocks all tracked audio and video binaries.

No 15-second EN/KO voice-cloning comparison clip is bundled inside Git. Once live `MLX-Audio` weights are run locally against a **non-personal** reference (such as a CC0 public-domain speaker, an explicitly consented non-personal reference, or a synthetic baseline), an optional `.ogg`/`.opus`/`.wav` comparison sample can be published as a **GitHub Release** asset and linked in this section alongside its exact preset, model revision, and source-voice license.

## Privacy Boundary & Troubleshooting

| Data Tier | Location | Examples |
| --- | --- | --- |
| **Private (never in Git)** | Local `0700`/`0600` directories or private R2/Azure storage | Raw WAV/TAR archives, derived audio, `.mp4`/`.mov`, private T01/T02/T03/T07/Qwen manifests, evaluation notes, checkpoints, `.env`/`.dev.vars` |
| **Public-safe fixtures (in Git)** | `fixtures/public/`, `presets/mlx_audio/`, `schemas/` | CC0 synthetic demo spec, SHA-256-pinned T07 UI catalog fixture, MLX-Audio presets, JSON schemas |
| **Aggregated docs (in Git)** | `docs/` | Schema contracts, anonymized reference dataset audit stats, operational guides |

### Common Failure Modes

- **`bash scripts/ci/guard-repository.sh` exits `1`**: Prints the offending tracked file path and rule (`forbidden artifact extension`, `private schema record`, `unapproved public T07 fixture content`, or `>50 MiB`). Untrack or remove the file before committing.
- **Missing `ffmpeg`**: `m1-voice-run-demo` and `M1_REQUIRE_FFMPEG_TESTS=1` unit tests check for `ffmpeg` before derivation and fail with an explicit missing-binary error. Install `ffmpeg` (e.g., `brew install ffmpeg` or `apt-get install ffmpeg`) and rerun.
- **Host Python version mismatch**: If your default `python3` is not 3.11, pass `--python 3.11` to `uv sync` and `uv run`.
- **Missing `mlx-audio` or local snapshot in `--live` mode**: Fails closed before any network call and prints local installation/snapshot requirements. Use `--plan-only` or `--offline-mock` when testing without live weights.
- **HTTP `401` on Cloudflare Worker deployment**: Expected fail-closed behavior when Cloudflare Access JWT headers or Worker secrets (`TEAM_DOMAIN`, `POLICY_AUD`, `ALLOWED_EMAIL`) are absent or mismatched.

## Korean Speech Ecosystem

Related open-source repositories in the same Korean speech workflow:

- [`hyeonsangjeon/computing-Korean-STT-error-rates`](https://github.com/hyeonsangjeon/computing-Korean-STT-error-rates) — Python package for Korean STT CER, WER, CRR, keyword/NER, and normalization evaluation (MIT, ★73).
- [`hyeonsangjeon/job-transcribe`](https://github.com/hyeonsangjeon/job-transcribe) — Korean ASR/STT multi-engine benchmark analysis whose Whisper and AWS Transcribe CSV outputs match the T01/T03 ingest and consensus QA input format.

## Documentation Index

| Document | Topic |
| --- | --- |
| [`docs/DATA_INGEST.md`](docs/DATA_INGEST.md) | T01 deterministic source manifest contract |
| [`docs/DATA_DERIVATION.md`](docs/DATA_DERIVATION.md) | T02 deterministic 44.1 / 24 / 16 kHz mono derivation and `--verify-only` |
| [`docs/DATA_QA.md`](docs/DATA_QA.md) | T03 multi-ASR consensus QA metrics and P1–P4 review queue (`auto_drop=false`) |
| [`docs/DATA_AUDIT.md`](docs/DATA_AUDIT.md) | Anonymized reference corpus audit and manual QA labels (`keep`/`correct_text`/`retrim`/`drop`) |
| [`docs/MLX_AUDIO_PRESET.md`](docs/MLX_AUDIO_PRESET.md) | Apple Silicon `MLX-Audio` local presets (offline verification vs. live execution) |
| [`docs/QWEN_ZERO_SHOT.md`](docs/QWEN_ZERO_SHOT.md) | Immutable, resumable Qwen3-TTS zero-shot matrix runner |
| [`docs/EVAL_ARTIFACTS.md`](docs/EVAL_ARTIFACTS.md) | T07 synthesis artifact schema and player catalog validation |
| [`docs/CLOUDFLARE_PLAYER.md`](docs/CLOUDFLARE_PLAYER.md) | Private Cloudflare Worker + Access + R2 player deployment and cost guardrail |
| [`docs/MODEL_RESEARCH.md`](docs/MODEL_RESEARCH.md) | Cross-lingual TTS model comparison and evaluation gates |
| [`docs/AZURE_GPU.md`](docs/AZURE_GPU.md) | Manual `workflow_dispatch` Azure GPU training and deallocate guardrails |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Engineering milestones |
| [`docs/design/VOICE_LAB.md`](docs/design/VOICE_LAB.md) | Voice Lab visual and interaction specification |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Local development setup, verification commands, and privacy checklist |
| [`SECURITY.md`](SECURITY.md) | Security advisory reporting and voice/biometric privacy policy |

## Verification Commands

```bash
# Repository artifact & privacy guard
bash scripts/ci/guard-repository.sh

# Full Python unit & contract suite (requires ffmpeg)
M1_REQUIRE_FFMPEG_TESTS=1 uv run --python 3.11 --frozen --extra contracts python -m unittest discover -s tests -p 'test_*.py'

# Voice Lab player & Cloudflare Worker checks
npm --prefix apps/player run typecheck
npm --prefix apps/player test
npm --prefix apps/player run validate:catalog -- ../../fixtures/public/t07-player-catalog.public.json
npm --prefix apps/player run build
(cd apps/player && npx wrangler deploy --dry-run --outdir "$(mktemp -d)")
```

## License

Code is distributed under the [MIT License](LICENSE). This repository contains no voice datasets or model weights; external TTS/ASR models and any user-supplied audio remain subject to their respective licenses and speaker consent requirements.

