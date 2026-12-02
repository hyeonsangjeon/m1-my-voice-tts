# Security and Voice Privacy Policy

## Supported Scope

Security reports apply to the current `main` branch of `hyeonsangjeon/m1-my-voice-tts`:

- Python data ingest, audio derivation, multi-ASR QA, demo, and inference preset code (`src/m1_voice_tts/`, `scripts/`, `schemas/`, `presets/mlx_audio/`)
- Listening evaluation player and Cloudflare Worker (`apps/player/`)
- Repository privacy and artifact guard (`scripts/ci/guard-repository.sh`)

Third-party model weights (such as Qwen3-TTS, VoxCPM2, or CosyVoice3), external ASR APIs, and user-managed cloud accounts are outside this repository's scope.

## Reporting a Vulnerability

Please report security vulnerabilities or privacy boundary bypasses privately through **GitHub Private Security Advisories**:

- Open a private report via the repository **Security** tab -> **Report a vulnerability** (`https://github.com/hyeonsangjeon/m1-my-voice-tts/security/advisories/new`).
- Do **not** disclose unpatched vulnerabilities in public GitHub issues, pull requests, or discussions.
- Do **not** attach personal voice recordings, private transcripts, API keys, Access tokens, or private deployment URLs to vulnerability reports.

When submitting a report, include:

1. Affected file path or component (for example, `apps/player/worker/` or `scripts/ci/guard-repository.sh`)
2. Minimal reproduction steps using synthetic or redacted inputs
3. Expected versus observed behavior and security impact
4. Suggested mitigation, if available

This is an individual open-source project maintained on a best-effort basis. Valid reports will be acknowledged privately and coordinated before public disclosure.

## Voice and Biometric Data Privacy Policy

Human speech recordings are biometric data that can be used for speaker identification and voice cloning. This repository is engineered to separate public pipeline code from private voice assets.

### Zero Raw Voice or Private Artifacts in Git

The following categories are excluded by [`.gitignore`](.gitignore) and rejected in CI by [`scripts/ci/guard-repository.sh`](scripts/ci/guard-repository.sh):

- **Audio, archive, and video files**: `.tar`, `.tar.gz`, `.tgz`, `.wav`, `.flac`, `.mp3`, `.ogg`, `.opus`, `.m4a`, `.aac`, `.webm`, `.pcm`, `.mp4`, `.mov`
- **Model checkpoints and weights**: `.ckpt`, `.pt`, `.pth`, `.safetensors`
- **Secrets and private keys**: `.pem`, `.key`, `.env`, `.env.*` (except `.env.example`), `.dev.vars`, `.dev.vars.*` (except `.dev.vars.example`)
- **Private data and run directories**: `manifests/private/`, `data/` (except tracked Python source under `scripts/data/` and `src/m1_voice_tts/data/`), `datasets/`, `audio/`, `checkpoints/`, `artifacts/`, `outputs/`, `runs/`, `wandb/`
- **Oversized files**: any tracked file exceeding 50 MiB
- **Private manifest and note schemas**: `t01-source-manifest.v1`, `t02-audio-derivatives*.v1`, `t03-qa-*.v1`, `t03-review-queue.v1`, `t07-evaluation-notes.v1/v2`, and `qwen-zero-shot-matrix-*.private.v1` (inspected structurally even if renamed, nested, UTF-16 encoded, or truncated)
- **Unapproved T07 synthesis catalogs**: any `t07-synthesis-artifact.v1` record outside the SHA-256-pinned public fixture [`fixtures/public/t07-player-catalog.public.json`](fixtures/public/t07-player-catalog.public.json)

### Fail-Closed Private Listening Player (`apps/player`)

Optional production deployments of the Voice Lab evaluation player enforce defense-in-depth for private listening:

- **Cloudflare Access boundary**: GitHub OAuth IdP restricted to a single verified owner email policy (`preview_urls = false`, no bypass rules, no service tokens).
- **Worker-side JWT validation**: `assets.run_worker_first = true` routes both static UI assets and `/api/*` endpoints through the Worker, which independently verifies `Cf-Access-Jwt-Assertion` (signature, issuer, audience, expiry, token type, and verified email).
- **Fail-closed default**: Missing secrets (`TEAM_DOMAIN`, `POLICY_AUD`, `ALLOWED_EMAIL`) or invalid/absent Access headers return HTTP `401` across all routes, preventing accidental public exposure during setup.
- **Private R2 storage isolation**: Audio and catalogs are accessed only through the Worker's `PRIVATE_AUDIO` R2 binding (`r2.dev` and public bucket access disabled), mapped via opaque `obj_<128-bit hex>` IDs with no bucket listing API. Responses return `Cache-Control: private, no-store`, fixed `audio/ogg` Content-Type for audio, same-origin `Origin` checks, ETag conditional writes (`409` on conflict), and Worker observability logging disabled.

See [`docs/CLOUDFLARE_PLAYER.md`](docs/CLOUDFLARE_PLAYER.md) for deployment controls.

### Local Inference Isolation

The Apple Silicon `MLX-Audio` presets (`presets/mlx_audio/`) and the Qwen zero-shot matrix runner enforce offline Hugging Face environment variables (`HF_HUB_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `TRANSFORMERS_OFFLINE=1`) and keep private configs, reference audio, and generated WAV outputs in `0700`/`0600` directories outside Git.

### Contributor Rules for Issues and Pull Requests

- **Never** upload personal voice clips, third-party speech samples, private transcripts, raw private utterance IDs, personal deployment URLs, or local filesystem paths in GitHub issues, pull requests, screenshots, or tests.
- Use only the public CC0 synthetic corpus fixture ([`fixtures/public/synthetic-demo-corpus.public.json`](fixtures/public/synthetic-demo-corpus.public.json)), the pinned UI fixture ([`fixtures/public/t07-player-catalog.public.json`](fixtures/public/t07-player-catalog.public.json)), or browser-synthesized tones when reproducing bugs.
- If private voice data or credentials are committed locally by mistake, do not push; remove them from local Git history first. If accidental exposure reaches a public fork or PR, rotate affected secrets immediately and file a private Security Advisory so exposure can be contained.
