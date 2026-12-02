# Qwen zero-shot matrix experiments

The tracked runner executes a reproducible Qwen3-TTS zero-shot matrix while
keeping reference audio, transcripts, target text, local paths, hashes, and
generated WAV files outside Git.

```bash
python3 scripts/experiments/run_qwen_zero_shot_matrix.py --help
```

## Private configuration

Create the configuration under a Git-ignored private directory and set its mode
to `0600`. The input, output, and model-cache roots must be private `0700`
directories. Every private file must be regular, and every private path must be
a non-symlink entry owned by the process's effective user ID. The configuration
must satisfy
[`qwen-zero-shot-matrix-config-v1.schema.json`](../schemas/qwen-zero-shot-matrix-config-v1.schema.json)
and records:

- an immutable run ID;
- the exact model repository, revision, snapshot-tree SHA-256, and output sample
  rate;
- the expected Python/platform/package fingerprint, including `mlx`,
  `mlx-audio`, `miniaudio`, `numpy`, `tokenizers`, and `transformers`
  (`mlx-audio` is currently pinned to `0.5.1`);
- reference IDs, relative WAV paths, WAV SHA-256 values, PCM properties, and
  reference transcripts;
- target IDs, ISO language labels, matching Qwen language codes, and target
  text;
- temperatures, seeds, the exact expected matrix size, and generation settings.

The item count must equal:

```text
references × targets × temperatures × seeds
```

Do not commit the private configuration, a redacted copy derived from it, or any
runner output. Reference transcripts and target text must be non-empty,
trimmed, single-line strings without control characters. The repository guard
rejects all six private runner document schemas even when they are nested,
renamed, escaped, UTF-16 encoded, truncated, or contain duplicate JSON keys.

The language pair is not free-form. The runner accepts these exact mappings:

| ISO label | Qwen language code |
| --- | --- |
| `de` | `german` |
| `en` | `english` |
| `es` | `spanish` |
| `fr` | `french` |
| `it` | `italian` |
| `ja` | `japanese` |
| `ko` | `korean` |
| `pt` | `portuguese` |
| `ru` | `russian` |
| `zh` | `chinese` |

## Validate before synthesis

Run the plan first. It validates ownership and permissions, configuration
shape, the six-package runtime fingerprint, the pinned model snapshot,
canonical PCM reference WAV identities and properties, and the exact matrix
without loading the synthesis backend. Snapshot tree hashing uses an
unambiguous canonical record format, including filenames, so filesystem names
cannot collide through delimiters.

```bash
umask 077
python3 scripts/experiments/run_qwen_zero_shot_matrix.py \
  --config "$private_qwen_config" \
  --input-root "$private_audio_root" \
  --output-root "$private_run_root" \
  --model-snapshot "$private_model_snapshot" \
  --model-cache-root "$private_model_cache" \
  --plan-only
```

Only run the same command without `--plan-only` after the plan matches the
intended experiment. Synthesis forces Hugging Face/Transformers offline and
telemetry-disabled environment variables, verifies Qwen3-TTS architecture and
Base mode after loading, checks supported language codes, and rejects an
unsupported backend contract. The effective ICL repetition penalty is passed
explicitly instead of relying on a hidden library clamp. Third-party backend
stdout and stderr are suppressed at the OS file-descriptor boundary so local
paths or private text cannot leak into CI or task logs.

## Immutable output and recovery

Each item receives a content-addressed ID derived from the pinned inputs,
generation settings, normalized runtime fingerprint, and runner contract
version. Verified references are copied into the private staging area before
the backend receives a path, preventing a source-file swap during synthesis.
WAV and receipt files are synchronized before they become visible. A completed
run is published with the operating system's atomic no-replace rename primitive
on supported macOS and Linux hosts and is never overwritten.

If the process stops, rerun the identical command. Valid receipts are reused,
safe pre-state staging remnants are recovered, and inconsistent or foreign
state fails closed. The runner rechecks the private configuration, model
snapshot, reference WAVs, plan, receipts, and generated metadata immediately
before publishing the final directory.

The output remains a private experiment artifact. It is not uploaded to R2 and
does not update the production player catalog. Player publication is a separate
reviewed workflow described in
[`CLOUDFLARE_PLAYER.md`](CLOUDFLARE_PLAYER.md).

## Next listening batch

After the current 48 samples are classified, the next compact diagnostic batch
is planned as two references, four English diagnostic sentences, one Korean
guardrail sentence, two temperatures, and two new seeds: 40 generated samples
in total (32 English and 8 Korean). This keeps the listening load manageable
while testing English pronunciation, stress, pace, pitch, and Korean stability.
