# Contributing to m1-my-voice-tts

Thank you for contributing. This repository keeps public TTS engineering code, deterministic tests, and JSON schemas strictly separated from private speech data and model weights.

## Local Development Setup

### Prerequisites

- **Python 3.11** managed via [`uv`](https://docs.astral.sh/uv/) (CI pins Python 3.11 against `uv.lock`; always pass `--python 3.11` if your host default Python is a different version)
- **`ffmpeg`** installed on `PATH` (required by T02 audio derivation tests and the synthetic demo)
- **Node.js 24+** and `npm` (required for `apps/player` UI and Cloudflare Worker checks)

### Install Dependencies

```bash
# Python project + JSON Schema contract dependencies (pinned Python 3.11)
uv sync --python 3.11 --frozen --extra contracts

# Voice Lab player and Worker dependencies
npm --prefix apps/player ci
```

## Verification Commands Before Opening a PR

Run all checks below before submitting a pull request. Every command runs locally with zero personal voice data and zero cloud credentials.

### 1. Repository Privacy & Artifact Guard

```bash
bash scripts/ci/guard-repository.sh
```

### 2. Python Unit & Contract Tests (with `ffmpeg` Required)

```bash
M1_REQUIRE_FFMPEG_TESTS=1 uv run --python 3.11 --frozen --extra contracts python -m unittest discover -s tests -p 'test_*.py'
```

### 3. Synthetic CC0 Demo & Offline Preset Smoke Checks

```bash
# End-to-end synthetic demo (T01 -> T02 + --verify-only -> T03 mock 4-ASR QA) in an isolated temp dir
uv run --python 3.11 --frozen --extra contracts m1-voice-run-demo --output-dir "$(mktemp -d)"

# Equivalent direct script invocation:
# uv run --python 3.11 --frozen --extra contracts python scripts/demo/run_synthetic_demo.py --output-dir "$(mktemp -d)"

# Offline Apple Silicon MLX-Audio preset check (no live weights required)
uv run --python 3.11 --frozen --extra contracts m1-voice-mlx-preset --list-presets
```

### 4. Voice Lab Player & Cloudflare Worker Checks (`apps/player`)

```bash
npm --prefix apps/player run typecheck
npm --prefix apps/player test
npm --prefix apps/player run validate:catalog -- ../../fixtures/public/t07-player-catalog.public.json
npm --prefix apps/player run build
(cd apps/player && npx wrangler deploy --dry-run --outdir "$(mktemp -d)")
```

## Privacy & Repository Hygiene Checklist

Confirm every item before committing or opening a pull request:

- [ ] **Zero personal audio, archives, or weights**: no `.wav`, `.tar`, `.tar.gz`, `.tgz`, `.flac`, `.mp3`, `.ogg`, `.opus`, `.m4a`, `.aac`, `.webm`, `.pcm`, `.ckpt`, `.pt`, `.pth`, or `.safetensors` files
- [ ] **Zero video files**: no `.mp4` or `.mov` files committed to Git
- [ ] **Zero PII or private dataset data**: no personal email addresses, private transcripts, raw private utterance IDs, or private T01/T02/T03/T07/Qwen manifests
- [ ] **Zero local machine artifacts**: no personal macOS or Linux home-directory absolute paths, and no host-specific binary or inode hashes in documentation or tests
- [ ] **Zero personal deployment URLs or secrets**: no live personal `*.workers.dev` hostnames, Access AUDs, `.env`, or `.dev.vars` files
- [ ] **Pinned public T07 fixture intact**: do not alter `fixtures/public/t07-player-catalog.public.json` unless intentionally updating both `approved_public_t07_fixture_sha256` in `scripts/ci/guard-repository.sh` and the contract test suite
- [ ] **Zero fabricated benchmarks**: do not add MOS, RTF, CER, WER, or latency numbers for unexecuted model weights; offline mock outputs must keep unmeasured fields as `null`

## Engineering Guidelines

- **Schema-first contracts**: Keep `schemas/*.schema.json` closed (`additionalProperties: false` where appropriate) and pair structural schema checks with cross-record semantic tests.
- **No silent auto-drop**: T03 QA prioritizes manual listening (`auto_drop_eligible = false`). Do not introduce automatic sample deletion without an explicitly reviewed multi-signal contract.
- **Thin CLI wrappers**: Place reusable logic under `src/m1_voice_tts/` and keep `scripts/` wrappers thin.
- **Offline CI determinism**: Unit tests and player checks must never require cloud tokens, live R2 buckets, or downloaded Hugging Face weights.
- **Documentation parity**: If you change CLI flags, schemas, or user-facing behavior, update the relevant `docs/*.md` guide and keep `README.md` and `README.ko.md` aligned.

## Submitting Changes

1. Create a focused branch for one logical change.
2. Run the verification commands in this guide and note which checks passed in your PR description.
3. Confirm the Privacy & Repository Hygiene Checklist.
4. For security or privacy vulnerabilities, follow [`SECURITY.md`](SECURITY.md) instead of opening a public issue or PR.
