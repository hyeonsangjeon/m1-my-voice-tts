#!/usr/bin/env bash
set -euo pipefail
shopt -s nocasematch

approved_public_t07_fixture_sha256="4843b193de86d1a9e37b60770309828de948ca86a1e9ae002a22b5d22294f93d"

contains_t01_manifest_record() {
  contains_private_schema_record "$1" "t01-source-manifest.v1"
}

contains_t07_manifest_record() {
  contains_private_schema_record "$1" "t07-synthesis-artifact.v1"
}

contains_private_derivative_or_qa_record() {
  contains_private_schema_record \
    "$1" \
    "t02-audio-derivatives.v1" \
    "t02-audio-derivatives-summary.v1" \
    "t03-qa-metrics.v1" \
    "t03-qa-summary.v1" \
    "t03-review-queue.v1"
}

contains_private_schema_record() {
  python3 - "$@" <<'PY'
import json
import re
import sys


PRIVATE_SCHEMA_VERSIONS = set(sys.argv[2:])


class JsonObjectPairs:
    def __init__(self, pairs):
        self.pairs = pairs


def contains_record(value):
    if isinstance(value, JsonObjectPairs):
        for key, child in value.pairs:
            if (
                key == "schema_version"
                and isinstance(child, str)
                and child in PRIVATE_SCHEMA_VERSIONS
            ):
                return True
            if contains_record(child):
                return True
        return False
    if isinstance(value, list):
        return any(contains_record(child) for child in value)
    return False


JSON_STRING_PAIR = re.compile(
    r'("(?:\\.|[^"\\])*")\s*:\s*("(?:\\.|[^"\\])*")'
)


def contains_direct_private_pair(text):
    for match in JSON_STRING_PAIR.finditer(text):
        try:
            key = json.loads(match.group(1))
            child = json.loads(match.group(2))
        except json.JSONDecodeError:
            continue
        if key == "schema_version" and child in PRIVATE_SCHEMA_VERSIONS:
            return True
    return False


def parse_json(value):
    return json.loads(value, object_pairs_hook=JsonObjectPairs)


try:
    with open(sys.argv[1], "rb") as handle:
        payload = handle.read()
except OSError:
    raise SystemExit(2)

try:
    document = parse_json(payload)
except (json.JSONDecodeError, UnicodeError):
    document = None
if document is not None and contains_record(document):
    raise SystemExit(0)

try:
    text = payload.decode(json.detect_encoding(payload))
except (LookupError, UnicodeError):
    # Exit 3 is the only clean "not a matching private document" sentinel.
    # Unhandled Python errors normally exit 1, which the shell treats as unsafe.
    raise SystemExit(3)

for line in text.splitlines():
    if not line.strip():
        continue
    try:
        record = parse_json(line)
    except json.JSONDecodeError:
        continue
    if contains_record(record):
        raise SystemExit(0)

if text.lstrip().startswith(("{", "[")) and contains_direct_private_pair(text):
    raise SystemExit(0)

raise SystemExit(3)
PY
}

contains_private_evaluation_notes_record() {
  contains_private_schema_record \
    "$1" \
    "t07-evaluation-notes.v1" \
    "t07-evaluation-notes.v2"
}

contains_private_qwen_zero_shot_record() {
  contains_private_schema_record \
    "$1" \
    "qwen-zero-shot-matrix-config.private.v1" \
    "qwen-zero-shot-matrix-state.private.v1" \
    "qwen-zero-shot-matrix-item.private.v1" \
    "qwen-zero-shot-matrix-metadata.private.v1" \
    "qwen-zero-shot-matrix-catalog.private.v1" \
    "qwen-zero-shot-matrix-summary.private.v1"
}

reject_tracked_path() {
  local reason=$1
  local path=$2
  echo "Forbidden tracked private/artifact content: $reason" >&2
  printf '%s\n' "$path" >&2
  exit 1
}

max_bytes=$((50 * 1024 * 1024))
while IFS= read -r -d '' path; do
  basename=${path##*/}

  case "$basename" in
    *.tar|*.tar.gz|*.tgz|*.wav|*.flac|*.mp3|*.ogg|*.opus|*.m4a|*.aac|*.webm|*.pcm|*.mp4|*.mov|*.ckpt|*.pt|*.pth|*.safetensors|*.pem|*.key)
      reject_tracked_path "forbidden artifact extension" "$path"
      ;;
  esac

  case "$basename" in
    .env.example)
      ;;
    .env|.env.*)
      reject_tracked_path "private environment file" "$path"
      ;;
  esac

  case "$basename" in
    .dev.vars.example)
      ;;
    .dev.vars|.dev.vars.*)
      reject_tracked_path "private Worker variables file" "$path"
      ;;
  esac

  qualified_path="/$path/"
  allowed_data_code=false
  shopt -u nocasematch
  case "$path" in
    scripts/data/*.py|src/m1_voice_tts/data/*.py)
      allowed_data_code=true
      ;;
  esac
  shopt -s nocasematch
  case "$qualified_path" in
    */manifests/private/*)
      reject_tracked_path "manifests/private directory" "$path"
      ;;
    */data/*)
      if [[ "$allowed_data_code" != true ]]; then
        reject_tracked_path "data directory" "$path"
      fi
      ;;
    */datasets/*)
      reject_tracked_path "datasets directory" "$path"
      ;;
    */audio/*)
      reject_tracked_path "audio directory" "$path"
      ;;
    */checkpoints/*)
      reject_tracked_path "checkpoints directory" "$path"
      ;;
    */artifacts/*)
      reject_tracked_path "artifacts directory" "$path"
      ;;
    */outputs/*)
      reject_tracked_path "outputs directory" "$path"
      ;;
    */runs/*)
      reject_tracked_path "runs directory" "$path"
      ;;
    */wandb/*)
      reject_tracked_path "wandb directory" "$path"
      ;;
  esac

  size=$(wc -c < "$path" | tr -d ' ')
  if (( size > max_bytes )); then
    echo "Tracked file exceeds 50 MiB: $path ($size bytes)" >&2
    exit 1
  fi

  if contains_t01_manifest_record "$path"; then
    reject_tracked_path "T01 private manifest record" "$path"
  else
    scan_status=$?
    if (( scan_status != 3 )); then
      echo "Unable to safely inspect tracked file for a T01 manifest" >&2
      printf '%s\n' "$path" >&2
      exit 1
    fi
  fi

  if contains_private_derivative_or_qa_record "$path"; then
    reject_tracked_path "T02/T03 private derivative or QA record" "$path"
  else
    scan_status=$?
    if (( scan_status != 3 )); then
      echo "Unable to safely inspect tracked file for a T02/T03 private record" >&2
      printf '%s\n' "$path" >&2
      exit 1
    fi
  fi

  if contains_private_evaluation_notes_record "$path"; then
    reject_tracked_path "T07 private evaluation notes document" "$path"
  else
    scan_status=$?
    if (( scan_status != 3 )); then
      echo "Unable to safely inspect tracked file for T07 private evaluation notes" >&2
      printf '%s\n' "$path" >&2
      exit 1
    fi
  fi

  if contains_private_qwen_zero_shot_record "$path"; then
    reject_tracked_path "Qwen zero-shot private run document" "$path"
  else
    scan_status=$?
    if (( scan_status != 3 )); then
      echo "Unable to safely inspect tracked file for a Qwen zero-shot private run document" >&2
      printf '%s\n' "$path" >&2
      exit 1
    fi
  fi

  if contains_t07_manifest_record "$path"; then
    if [ "$path" != "fixtures/public/t07-player-catalog.public.json" ]; then
      reject_tracked_path "T07 synthesis artifact outside the approved public-safe fixture" "$path"
    fi
    fixture_sha256=$(python3 - "$path" <<'PY'
import hashlib
import sys

with open(sys.argv[1], "rb") as handle:
    print(hashlib.sha256(handle.read()).hexdigest())
PY
)
    if [[ "$fixture_sha256" != "$approved_public_t07_fixture_sha256" ]]; then
      reject_tracked_path "unapproved public T07 fixture content" "$path"
    fi
  else
    scan_status=$?
    if (( scan_status != 3 )); then
      echo "Unable to safely inspect tracked file for a T07 manifest" >&2
      printf '%s\n' "$path" >&2
      exit 1
    fi
  fi
done < <(git ls-files -z)

echo "Repository artifact guard passed."
