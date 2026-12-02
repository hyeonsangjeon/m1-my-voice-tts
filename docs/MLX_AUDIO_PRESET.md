# Apple Silicon MLX-Audio Local Presets

This guide documents the checked-in Apple Silicon (`darwin` / `arm64`) local inference presets and CLI adapter for **Qwen3-TTS Base** models using [`mlx-audio`](https://github.com/Blaizzy/mlx-audio) (`0.5.1`).

All presets and adapters are **strictly offline-first**:

- No model weights are bundled in Git.
- Live inference never auto-downloads weights over the network (`HF_HUB_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `TRANSFORMERS_OFFLINE=1`, `TOKENIZERS_PARALLELISM=false`).
- Both checked-in presets align with the verified `mlx-audio==0.5.1` contract used by [`scripts/experiments/run_qwen_zero_shot_matrix.py`](../scripts/experiments/run_qwen_zero_shot_matrix.py) (see [`QWEN_ZERO_SHOT.md`](QWEN_ZERO_SHOT.md)).

---

## Explicit Verification Boundary

This repository maintains a hard boundary between deterministic offline CI verification and local live-weight execution on Apple Silicon:

| Track | Scope | Executed in CI? | Weights Required | Reported Quality Metrics (`MOS`, `RTF`, `CER`, `WER`) |
| --- | --- | --- | --- | --- |
| **(A) Deterministic Offline Verification** | JSON Schema Draft 2020-12 validation (`schemas/mlx-audio-preset-v1.schema.json`), `--list-presets`, `--plan-only`, `--offline-mock` synthetic 24 kHz tone + sibling receipt, and injected-backend `--live` adapter tests | **Yes** (CPU, stdlib + `jsonschema`) | **No** | Strictly `null` (`live_weights_executed: false`, `metrics_status: "unmeasured_offline"`) |
| **(B) Unexecuted Live `MLX-Audio` Weights on Apple Silicon** | Real zero-shot synthesis via `--live` on macOS `arm64` with `mlx-audio==0.5.1` and locally fetched Qwen3-TTS Base weights | **No** (user-run locally) | **Yes** (local `--model-snapshot`) | **Zero benchmark claims are reported or fabricated in this repository.** Live receipts record runtime metadata (`wall_latency_seconds`, `processing_time_seconds`, `token_count`, `peak_memory_gb`) while leaving `mos`, `cer`, and `wer` as `null` for downstream evaluation. |

Every checked-in preset under `presets/mlx_audio/` is schema-locked to:

- `"live_weights_executed": false`
- `"metrics_status": "unmeasured_offline"`
- `"reported_metrics": {"mos": null, "rtf": null, "cer": null, "wer": null}`

Any attempt to put non-`null` benchmark values into a checked-in preset fails both JSON Schema validation and runtime preset loading.

---

## Preset Comparison

| Field | `qwen3-tts-0.6b-m1-local` | `qwen3-tts-1.7b-m1-local` |
| --- | --- | --- |
| Preset file | `presets/mlx_audio/qwen3-tts-0.6b-m1-local.json` | `presets/mlx_audio/qwen3-tts-1.7b-m1-local.json` |
| Canonical Hugging Face repo ID | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` |
| Model family / variant | `qwen3_tts` / `base` | `qwen3_tts` / `base` |
| Recommended Apple Silicon unified memory | `16 GB+` (smoke checks & compact experiments) | `24 GB+` (primary local zero-shot evaluation) |
| Pinned `mlx-audio` contract | `0.5.1` | `0.5.1` |
| Required runtime packages | `miniaudio`, `mlx`, `mlx-audio`, `numpy`, `tokenizers`, `transformers` | `miniaudio`, `mlx`, `mlx-audio`, `numpy`, `tokenizers`, `transformers` |
| Network policy | `loopback_offline_only` | `loopback_offline_only` |
| Output & reference WAV contract | `24,000 Hz`, mono (`1 ch`), `16-bit` PCM (`3,000–30,000 ms`) | `24,000 Hz`, mono (`1 ch`), `16-bit` PCM (`3,000–30,000 ms`) |
| Supported languages (default) | `ko` (`korean`), `en` (`english`) | `ko` (`korean`), `en` (`english`) |
| Generation defaults | `temperature=0.7`, `top_k=50`, `top_p=0.95`, `repetition_penalty=1.5`, `max_tokens=1024`, `stream=false`, `seed=42` | `temperature=0.7`, `top_k=50`, `top_p=0.95`, `repetition_penalty=1.5`, `max_tokens=1024`, `stream=false`, `seed=42` |
| ICL repetition penalty floor | `>= 1.5` (enforced explicitly) | `>= 1.5` (enforced explicitly) |
| Verification status | `unmeasured_offline` (`reported_metrics`: all `null`) | `unmeasured_offline` (`reported_metrics`: all `null`) |

> **Local snapshot note:** Presets declare the canonical `Qwen/Qwen3-TTS-12Hz-*-Base` repository IDs, but live execution always loads from a local directory supplied via `--model-snapshot`. You may pass either a locally downloaded official Qwen3-TTS Base snapshot or a locally verified MLX community bf16/quantized conversion (for example `mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16`) as long as the loaded model satisfies the `qwen3_tts` / `base` / 24 kHz / reference-encoder contract.

---

## Step-by-Step Offline Verification (No Weights Needed)

You can run the full offline verification path on macOS or Linux CPU using only Python 3.11+ standard library. From a repository checkout, invoke either `python3 scripts/inference/run_mlx_audio_preset.py` or (once installed via `uv sync`) `uv run m1-voice-mlx-preset`.

### 1. List checked-in presets

```bash
python3 scripts/inference/run_mlx_audio_preset.py --list-presets
# Machine-readable JSON:
python3 scripts/inference/run_mlx_audio_preset.py --list-presets --json
```

### 2. Validate a preset and probe the local runtime (`--plan-only`)

```bash
python3 scripts/inference/run_mlx_audio_preset.py \
  --preset qwen3-tts-0.6b-m1-local \
  --plan-only \
  --lang ko \
  --seed 42
```

To also validate a 24 kHz mono PCM16 reference WAV against `reference_audio_contract` without loading any model weights:

```bash
python3 scripts/inference/run_mlx_audio_preset.py \
  --preset qwen3-tts-0.6b-m1-local \
  --plan-only \
  --ref-audio path/to/local-ref-24k-mono.wav
```

### 3. Run the deterministic offline mock (`--offline-mock`)

This generates a deterministic 24 kHz mono PCM16 synthetic sine-tone WAV (zero personal voice data) plus a sibling `<output>.receipt.json` explicitly tagged `"execution_mode": "offline_mock_no_live_weights"` and `"live_weights_executed": false`:

```bash
python3 scripts/inference/run_mlx_audio_preset.py \
  --preset qwen3-tts-0.6b-m1-local \
  --offline-mock \
  --lang en \
  --text "Deterministic offline verification sample." \
  --seed 42 \
  --output ./outputs/mlx-offline-check.wav
```

Inspect the sibling receipt at `./outputs/mlx-offline-check.wav.receipt.json` (both `outputs/` and `*.wav` are Git-ignored).

---

## Step-by-Step Local Apple Silicon Live Setup & Execution

Live weight synthesis requires an Apple Silicon Mac (`darwin` / `arm64`) with an isolated local Python environment.

### 1. Create a dedicated local Apple Silicon MLX runtime

Keep MLX dependencies in a local virtual environment outside Git so CPU CI remains fast and dependency-light:

```bash
uv venv .venv-mlx --python 3.11
source .venv-mlx/bin/activate
uv pip install "mlx-audio==0.5.1"
```

Verify the six required runtime packages (`miniaudio`, `mlx`, `mlx-audio==0.5.1`, `numpy`, `tokenizers`, `transformers`) appear as installed and `live_runtime_ready: true`:

```bash
python3 scripts/inference/run_mlx_audio_preset.py \
  --preset qwen3-tts-0.6b-m1-local \
  --plan-only
```

### 2. Prepare a 24 kHz mono PCM16 reference WAV (3–30 seconds)

Either derive canonical 24 kHz audio from your private corpus using the T02 derivative builder (`scripts/data/build_audio_derivatives.py`, see [`DATA_DERIVATION.md`](DATA_DERIVATION.md)), or convert a single clean reference clip locally with `ffmpeg`:

```bash
ffmpeg -i private-source.wav \
  -ar 24000 -ac 1 -c:a pcm_s16le \
  ./outputs/ref-24k-mono.wav
```

Validate the reference clip before loading weights:

```bash
python3 scripts/inference/run_mlx_audio_preset.py \
  --preset qwen3-tts-0.6b-m1-local \
  --plan-only \
  --ref-audio ./outputs/ref-24k-mono.wav
```

### 3. Download Qwen3-TTS Base weights once into a local Git-ignored directory

Live inference fails closed if `--model-snapshot` does not exist and **never** fetches from Hugging Face automatically. Download your chosen snapshot explicitly in a separate step into a local cache directory outside Git (for example `../local-models/qwen3-tts-0.6b-base`):

```bash
huggingface-cli download Qwen/Qwen3-TTS-12Hz-0.6B-Base \
  --local-dir ../local-models/qwen3-tts-0.6b-base
```

For the larger 1.7B preset on 24 GB+ Macs, fetch `Qwen/Qwen3-TTS-12Hz-1.7B-Base` into `../local-models/qwen3-tts-1.7b-base`.

### 4. Execute local offline `--live` inference

```bash
python3 scripts/inference/run_mlx_audio_preset.py \
  --preset qwen3-tts-0.6b-m1-local \
  --live \
  --model-snapshot ../local-models/qwen3-tts-0.6b-base \
  --ref-audio ./outputs/ref-24k-mono.wav \
  --ref-text "Exact single-line transcript of your reference clip." \
  --text "Synthesize this test sentence locally on Apple Silicon." \
  --lang en \
  --repetition-penalty 1.5 \
  --seed 42 \
  --output ./outputs/live-sample.wav
```

During `--live`, the adapter enforces `HF_HUB_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `TRANSFORMERS_OFFLINE=1`, and `TOKENIZERS_PARALLELISM=false`, checks `mlx-audio==0.5.1`, verifies the loaded model contract (`qwen3_tts`, `base`, `24000 Hz`, reference encoder present, target `lang_code` supported), passes `repetition_penalty >= 1.5` explicitly, and writes `./outputs/live-sample.wav` plus `./outputs/live-sample.wav.receipt.json`.

### 5. Scaling up to multi-reference / multi-seed matrices

For multi-reference, multi-target, multi-temperature, and multi-seed experiments with immutable content-addressed staging, `0600`/`0700` file-permission checks, snapshot tree hashing, and crash-safe resume, use [`scripts/experiments/run_qwen_zero_shot_matrix.py`](../scripts/experiments/run_qwen_zero_shot_matrix.py) as documented in [`QWEN_ZERO_SHOT.md`](QWEN_ZERO_SHOT.md).

---

## Voice Privacy & Artifact Hygiene

- **Never commit** reference audio, generated `.wav` files, `.receipt.json` files containing local experiment hashes, personal transcripts, or downloaded model weights into Git.
- Keep all local inputs, model snapshots, and generated outputs inside Git-ignored directories (such as `outputs/` or a private directory outside the repository checkout).
- Repository CI enforces these boundaries via [`scripts/ci/guard-repository.sh`](../scripts/ci/guard-repository.sh) and [`.gitignore`](../.gitignore).
