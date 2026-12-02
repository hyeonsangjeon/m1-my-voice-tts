"""End-to-end 5-minute reproducible synthetic demo pipeline (CC0-1.0, offline).

Exercises the real T01 ingest, T02 deterministic audio derivation (with
verify-only idempotency check), T03 multi-ASR consensus QA, optional schema
validation, and optional T07 synthetic player bundle build using only synthetic
harmonic audio generated via ffmpeg and the public CC0 corpus specification.
"""

from __future__ import annotations

import argparse
from array import array
import csv
from dataclasses import dataclass
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any, Mapping, Sequence, TextIO
import wave

from m1_voice_tts.data.derive import (
    DERIVATIVE_PROFILES,
    DeriveError,
    build_derivatives,
    filesystem_state_sha256,
)
from m1_voice_tts.data.ingest import (
    AsrInput,
    IngestError,
    SOURCE_PROFILES,
    build_manifest,
)
from m1_voice_tts.data.qa import (
    REQUIRED_ASR_SOURCES as QA_REQUIRED_ASR_SOURCES,
    QaError,
    build_qa,
)


CORPUS_SCHEMA_VERSION = "synthetic-demo-corpus.public.v1"
DEMO_SUMMARY_SCHEMA_VERSION = "synthetic-demo-summary.public.v1"
DEFAULT_CORPUS_RELATIVE_PATH = Path("fixtures/public/synthetic-demo-corpus.public.json")
DEFAULT_T07_FIXTURE_RELATIVE_PATH = Path("fixtures/public/t07-player-catalog.public.json")
VOICE_LAB_PLAYER_COMMAND = "npm --prefix apps/player ci && npm --prefix apps/player run dev"
VOICE_LAB_PLAYER_URL = "http://127.0.0.1:4173"
REQUIRED_ASR_SOURCES: tuple[str, ...] = tuple(sorted(QA_REQUIRED_ASR_SOURCES))

_FILE_NAME_RE = re.compile(r"^[0-9a-f]{32}\.wav$")
_DATASET_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")


class DemoError(ValueError):
    """Structured error raised by the synthetic demo pipeline."""


@dataclass(frozen=True)
class SyntheticDataset:
    """Paths and fingerprints of the generated synthetic source dataset."""

    workspace_dir: Path
    archive_path: Path
    metadata_path: Path
    asr_paths: Mapping[str, Path]
    utterance_count: int
    total_frame_count: int
    archive_sha256: str
    archive_byte_size: int


def _error(code: str, stage: str, detail: str) -> DemoError:
    return DemoError(f"code={code} stage={stage} {detail}")


def find_repository_root() -> Path:
    """Locate the repository root containing fixtures/ and schemas/."""

    module_root = Path(__file__).resolve().parents[2]
    if (module_root / DEFAULT_CORPUS_RELATIVE_PATH).is_file():
        return module_root
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / DEFAULT_CORPUS_RELATIVE_PATH).is_file():
            return candidate
    return module_root


def _default_output_dir() -> Path:
    cwd = Path.cwd()
    if (cwd / "pyproject.toml").is_file() or (cwd / ".git").exists():
        return cwd / "outputs" / "synthetic-demo"
    return cwd / "synthetic-demo-output"


def _jsonschema_available() -> bool:
    return importlib.util.find_spec("jsonschema") is not None


def _ensure_private_dir(path: Path) -> None:
    try:
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        if path.is_symlink() or not path.is_dir():
            raise OSError("not a directory")
        os.chmod(path, 0o700)
    except OSError as exc:
        raise _error("OUTPUT_DIR", "workspace", "cannot create private 0700 directory") from exc


def _write_private_bytes(path: Path, payload: bytes) -> None:
    descriptor = -1
    try:
        _ensure_private_dir(path.parent)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(path, flags, 0o600)
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        if descriptor >= 0:
            os.close(descriptor)
        raise _error("OUTPUT_WRITE", "workspace", "cannot write private 0600 file") from exc


def _prepare_output_directory(
    output_dir: Path, *, force_clean: bool, repo_root: Path
) -> Path:
    try:
        if output_dir.is_symlink():
            raise _error("OUTPUT_DIR", "workspace", "output directory cannot be a symlink")
        if output_dir.exists() and not output_dir.is_dir():
            raise _error("OUTPUT_DIR", "workspace", "output path exists and is not a directory")
    except DemoError:
        raise
    except OSError as exc:
        raise _error("OUTPUT_DIR", "workspace", "cannot inspect output directory") from exc

    if output_dir.exists():
        try:
            has_entries = any(output_dir.iterdir())
        except OSError as exc:
            raise _error("OUTPUT_DIR", "workspace", "cannot read output directory") from exc
        if has_entries:
            if not force_clean:
                raise _error(
                    "OUTPUT_NOT_EMPTY",
                    "workspace",
                    "output directory is not empty; pass an empty directory or --force-clean",
                )
            resolved = output_dir.resolve()
            resolved_cwd = Path.cwd().resolve()
            resolved_repo = repo_root.resolve()
            protected = {
                Path("/").resolve(),
                Path.home().resolve(),
                resolved_cwd,
                resolved_repo,
            }
            if (
                resolved in protected
                or resolved in resolved_repo.parents
                or resolved in resolved_cwd.parents
            ):
                raise _error(
                    "UNSAFE_CLEAN_TARGET",
                    "workspace",
                    "refusing to clean a protected directory",
                )
            for child in list(output_dir.iterdir()):
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()
    _ensure_private_dir(output_dir)
    return output_dir


def load_corpus_spec(corpus_path: Path) -> dict[str, Any]:
    """Load and validate the public CC0 synthetic demo corpus specification."""

    try:
        if not corpus_path.is_file():
            raise _error("CORPUS_UNREADABLE", "corpus", "corpus specification file not found")
        raw = json.loads(corpus_path.read_text(encoding="utf-8"))
    except DemoError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise _error("CORPUS_INVALID", "corpus", "cannot parse corpus JSON") from exc

    if not isinstance(raw, dict):
        raise _error("CORPUS_INVALID", "corpus", "corpus root must be a JSON object")
    if raw.get("schema_version") != CORPUS_SCHEMA_VERSION:
        raise _error(
            "CORPUS_SCHEMA",
            "corpus",
            f"expected schema_version={CORPUS_SCHEMA_VERSION}",
        )
    if raw.get("license") != "CC0-1.0" or raw.get("synthetic_only") is not True:
        raise _error(
            "CORPUS_LICENSE",
            "corpus",
            "corpus must declare license=CC0-1.0 and synthetic_only=true",
        )
    dataset_id = raw.get("dataset_id")
    if (
        not isinstance(dataset_id, str)
        or not _DATASET_ID_RE.fullmatch(dataset_id)
        or dataset_id in SOURCE_PROFILES
    ):
        raise _error("CORPUS_INVALID", "corpus", "dataset_id must be a non-private identifier")

    audio_format = raw.get("audio_format")
    if not isinstance(audio_format, dict) or (
        audio_format.get("sample_rate_hz") != 44_100
        or audio_format.get("channels") != 2
        or audio_format.get("sample_width_bits") != 16
        or audio_format.get("dual_mono") is not True
    ):
        raise _error(
            "CORPUS_INVALID",
            "corpus",
            "audio_format must specify 44100 Hz stereo PCM16 dual_mono",
        )

    asr_sources = raw.get("asr_sources")
    if not isinstance(asr_sources, list) or sorted(asr_sources) != list(REQUIRED_ASR_SOURCES):
        raise _error(
            "CORPUS_INVALID",
            "corpus",
            "asr_sources must match the 4 required T03 ASR keys",
        )

    utterances = raw.get("utterances")
    if not isinstance(utterances, list) or not utterances:
        raise _error("CORPUS_INVALID", "corpus", "utterances must be a non-empty list")

    seen_names: set[str] = set()
    for index, item in enumerate(utterances, start=1):
        if not isinstance(item, dict):
            raise _error("CORPUS_INVALID", "corpus", f"utterance[{index}] must be an object")
        file_name = item.get("file_name")
        utterance_id = item.get("utterance_id")
        if (
            not isinstance(file_name, str)
            or not _FILE_NAME_RE.fullmatch(file_name)
            or utterance_id != file_name[:-4]
            or file_name in seen_names
        ):
            raise _error("CORPUS_INVALID", "corpus", f"invalid file_name at utterance[{index}]")
        seen_names.add(file_name)

        ground_truth = item.get("ground_truth")
        if not isinstance(ground_truth, str) or not ground_truth.strip() or "\x00" in ground_truth:
            raise _error("CORPUS_INVALID", "corpus", f"invalid ground_truth at utterance[{index}]")

        synth = item.get("synthesis")
        if not isinstance(synth, dict):
            raise _error("CORPUS_INVALID", "corpus", f"missing synthesis params at utterance[{index}]")
        freq = synth.get("base_frequency_hz")
        spoken_ms = synth.get("spoken_duration_ms")
        lead_ms = synth.get("leading_silence_ms")
        trail_ms = synth.get("trailing_silence_ms")
        amp = synth.get("amplitude_scale")
        if (
            isinstance(freq, bool)
            or not isinstance(freq, (int, float))
            or not math.isfinite(freq)
            or freq <= 0
            or isinstance(spoken_ms, bool)
            or not isinstance(spoken_ms, int)
            or spoken_ms <= 0
            or isinstance(lead_ms, bool)
            or not isinstance(lead_ms, int)
            or lead_ms < 0
            or isinstance(trail_ms, bool)
            or not isinstance(trail_ms, int)
            or trail_ms < 0
            or isinstance(amp, bool)
            or not isinstance(amp, (int, float))
            or not math.isfinite(amp)
            or amp <= 0.0
            or amp > 0.95
        ):
            raise _error("CORPUS_INVALID", "corpus", f"invalid synthesis params at utterance[{index}]")

        asr = item.get("asr")
        if not isinstance(asr, dict) or set(asr) != set(REQUIRED_ASR_SOURCES):
            raise _error("CORPUS_INVALID", "corpus", f"ASR keyset mismatch at utterance[{index}]")
        for asr_name in REQUIRED_ASR_SOURCES:
            entry = asr[asr_name]
            if not isinstance(entry, dict):
                raise _error("CORPUS_INVALID", "corpus", f"invalid ASR entry at utterance[{index}]")
            transcript = entry.get("transcript")
            cer = entry.get("legacy_cer")
            if (
                not isinstance(transcript, str)
                or not transcript.strip()
                or "\x00" in transcript
                or isinstance(cer, bool)
                or not isinstance(cer, (int, float))
                or not math.isfinite(cer)
                or cer < 0.0
                or cer > 1.0
            ):
                raise _error(
                    "CORPUS_INVALID",
                    "corpus",
                    f"invalid ASR values for {asr_name} at utterance[{index}]",
                )

    return raw


def verify_dual_mono_wav(payload: bytes, *, file_name: str) -> int:
    """Verify 44.1 kHz stereo PCM16 WAV with sample-identical left/right channels."""

    if (
        len(payload) < 12
        or payload[:4] != b"RIFF"
        or payload[8:12] != b"WAVE"
        or int.from_bytes(payload[4:8], "little") + 8 != len(payload)
    ):
        raise _error("INVALID_WAV", "stage1", f"invalid RIFF header for {file_name}")
    try:
        with wave.open(io.BytesIO(payload), "rb") as wav_file:
            if wav_file.getcomptype() != "NONE":
                raise _error("INVALID_WAV", "stage1", f"compressed WAV for {file_name}")
            sample_rate = wav_file.getframerate()
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            frame_count = wav_file.getnframes()
            frames = wav_file.readframes(frame_count + 1)
    except DemoError:
        raise
    except (EOFError, wave.Error, RuntimeError, ValueError, OverflowError) as exc:
        raise _error("INVALID_WAV", "stage1", f"cannot parse WAV for {file_name}") from exc

    if (
        sample_rate != 44_100
        or channels != 2
        or sample_width != 2
        or frame_count <= 0
        or len(frames) != frame_count * 4
    ):
        raise _error("INVALID_WAV_FORMAT", "stage1", f"format mismatch for {file_name}")

    samples = array("h")
    samples.frombytes(frames)
    if sys.byteorder != "little":
        samples.byteswap()
    if samples[0::2] != samples[1::2]:
        raise _error(
            "NON_DUAL_MONO_WAV",
            "stage1",
            f"left and right channels differ for {file_name}",
        )
    return frame_count


def _resolve_executable(executable: str, *, stage: str, name: str) -> str:
    resolved = shutil.which(executable)
    if resolved is None:
        raise _error("TOOLCHAIN_UNAVAILABLE", stage, f"{name} executable not found on PATH")
    return resolved


def _synthesize_wav_bytes(
    *,
    ffmpeg_path: str,
    staging_path: Path,
    file_name: str,
    base_frequency_hz: float,
    spoken_duration_ms: int,
    leading_silence_ms: int,
    trailing_silence_ms: int,
    amplitude_scale: float,
) -> tuple[bytes, int]:
    spoken_seconds = spoken_duration_ms / 1_000.0
    fade_seconds = min(0.005, spoken_seconds / 4.0)
    fade_out_start = max(0.0, spoken_seconds - fade_seconds)
    f1 = base_frequency_hz
    f2 = 2.0 * base_frequency_hz
    f3 = 3.0 * base_frequency_hz
    expression = (
        f"{amplitude_scale:.6f}*(0.65+0.35*sin(2*PI*4.5*t))*"
        f"(0.60*sin(2*PI*{f1:.6f}*t)+0.25*sin(2*PI*{f2:.6f}*t)+0.15*sin(2*PI*{f3:.6f}*t))"
    )
    filters = [
        f"afade=t=in:st=0:d={fade_seconds:.6f}",
        f"afade=t=out:st={fade_out_start:.6f}:d={fade_seconds:.6f}",
    ]
    if leading_silence_ms > 0:
        filters.append(f"adelay={leading_silence_ms}:all=1")
    if trailing_silence_ms > 0:
        filters.append(f"apad=pad_dur={trailing_silence_ms}ms")
    filters.append("pan=stereo|c0=c0|c1=c0")

    command = [
        ffmpeg_path,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "lavfi",
        "-i",
        f"aevalsrc={expression}:s=44100:d={spoken_seconds:.6f}:c=mono",
        "-af",
        ",".join(filters),
        "-map_metadata",
        "-1",
        "-fflags",
        "+bitexact",
        "-flags:a",
        "+bitexact",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        os.fspath(staging_path),
    ]
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise _error("SYNTHESIS_FAILED", "stage1", f"ffmpeg failed for {file_name}") from exc
    if result.returncode != 0:
        raise _error("SYNTHESIS_FAILED", "stage1", f"ffmpeg exited {result.returncode} for {file_name}")

    try:
        os.chmod(staging_path, 0o600)
        payload = staging_path.read_bytes()
    except OSError as exc:
        raise _error("SYNTHESIS_FAILED", "stage1", f"cannot read synthesized WAV for {file_name}") from exc

    frame_count = verify_dual_mono_wav(payload, file_name=file_name)
    return payload, frame_count


def _format_csv_bytes(fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(fieldnames), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8")


def generate_synthetic_dataset(
    corpus: Mapping[str, Any],
    workspace_dir: Path,
    *,
    ffmpeg_executable: str = "ffmpeg",
) -> SyntheticDataset:
    """Synthesize dual-mono WAV TAR, metadata.csv, and 4 mock ASR CSVs."""

    ffmpeg_path = _resolve_executable(ffmpeg_executable, stage="stage1", name="ffmpeg")
    _ensure_private_dir(workspace_dir)
    staging_dir = workspace_dir / ".wav-staging"
    _ensure_private_dir(staging_dir)

    utterances = sorted(corpus["utterances"], key=lambda item: item["file_name"])
    archive_path = workspace_dir / "synthetic-cc0.tar"
    total_frame_count = 0

    tar_buffer = io.BytesIO()
    try:
        with tarfile.open(fileobj=tar_buffer, mode="w") as archive:
            for item in utterances:
                file_name = item["file_name"]
                synth = item["synthesis"]
                wav_path = staging_dir / file_name
                payload, frame_count = _synthesize_wav_bytes(
                    ffmpeg_path=ffmpeg_path,
                    staging_path=wav_path,
                    file_name=file_name,
                    base_frequency_hz=float(synth["base_frequency_hz"]),
                    spoken_duration_ms=int(synth["spoken_duration_ms"]),
                    leading_silence_ms=int(synth["leading_silence_ms"]),
                    trailing_silence_ms=int(synth["trailing_silence_ms"]),
                    amplitude_scale=float(synth["amplitude_scale"]),
                )
                total_frame_count += frame_count
                member = tarfile.TarInfo(name=file_name)
                member.size = len(payload)
                member.mtime = 0
                member.mode = 0o600
                member.uid = 0
                member.gid = 0
                member.uname = ""
                member.gname = ""
                archive.addfile(member, io.BytesIO(payload))
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    archive_bytes = tar_buffer.getvalue()
    _write_private_bytes(archive_path, archive_bytes)

    metadata_rows = [
        {
            "file_name": item["file_name"],
            "ground_truth": item["ground_truth"],
            "word_lenth": len(item["ground_truth"]),
        }
        for item in utterances
    ]
    metadata_path = workspace_dir / "metadata.csv"
    _write_private_bytes(
        metadata_path,
        _format_csv_bytes(("file_name", "ground_truth", "word_lenth"), metadata_rows),
    )

    asr_paths: dict[str, Path] = {}
    for asr_name in REQUIRED_ASR_SOURCES:
        asr_rows = [
            {
                "file_name": item["file_name"],
                "ground_truth": item["ground_truth"],
                "word_lenth": len(item["ground_truth"]),
                "transcribe_sentence": item["asr"][asr_name]["transcript"],
                "cer": f"{float(item['asr'][asr_name]['legacy_cer']):.4f}",
            }
            for item in utterances
        ]
        csv_path = workspace_dir / f"{asr_name}.csv"
        _write_private_bytes(
            csv_path,
            _format_csv_bytes(
                ("file_name", "ground_truth", "word_lenth", "transcribe_sentence", "cer"),
                asr_rows,
            ),
        )
        asr_paths[asr_name] = csv_path

    return SyntheticDataset(
        workspace_dir=workspace_dir,
        archive_path=archive_path,
        metadata_path=metadata_path,
        asr_paths=asr_paths,
        utterance_count=len(utterances),
        total_frame_count=total_frame_count,
        archive_sha256=hashlib.sha256(archive_bytes).hexdigest(),
        archive_byte_size=len(archive_bytes),
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def validate_stage_schemas(
    *,
    repo_root: Path,
    t01_manifest_path: Path,
    t02_run_root: Path,
    t03_metrics_path: Path,
    t03_queue_path: Path,
    t03_summary_path: Path,
) -> dict[str, Any]:
    """Validate T01, T02, and T03 outputs against repository JSON Schemas."""

    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise _error(
            "JSONSCHEMA_MISSING",
            "schema_validation",
            "jsonschema package is not installed; install contracts extra or omit --validate-schemas",
        ) from exc

    schemas_dir = repo_root / "schemas"
    schema_files = {
        "t01_source_manifest": schemas_dir / "t01-source-manifest-v1.schema.json",
        "t02_audio_derivatives": schemas_dir / "t02-audio-derivatives-v1.schema.json",
        "t02_audio_derivatives_summary": schemas_dir / "t02-audio-derivatives-summary-v1.schema.json",
        "t03_qa_metrics": schemas_dir / "t03-qa-metrics-v1.schema.json",
        "t03_review_queue": schemas_dir / "t03-review-queue-v1.schema.json",
        "t03_qa_summary": schemas_dir / "t03-qa-summary-v1.schema.json",
    }
    validators: dict[str, Any] = {}
    for key, schema_path in schema_files.items():
        if not schema_path.is_file():
            raise _error("SCHEMA_MISSING", "schema_validation", f"missing schema {schema_path.name}")
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        validators[key] = Draft202012Validator(schema)

    def _validate_records(key: str, records: Sequence[Mapping[str, Any]]) -> int:
        validator = validators[key]
        for index, record in enumerate(records, start=1):
            errors = list(validator.iter_errors(record))
            if errors:
                raise _error(
                    "SCHEMA_VALIDATION_FAILED",
                    "schema_validation",
                    f"{key} record {index} failed: {errors[0].message}",
                )
        return len(records)

    t01_records = _read_jsonl(t01_manifest_path)
    t02_records = _read_jsonl(t02_run_root / "manifest.jsonl")
    t02_summary = json.loads((t02_run_root / "manifest.meta.json").read_text(encoding="utf-8"))
    t03_metrics = _read_jsonl(t03_metrics_path)
    t03_queue = _read_jsonl(t03_queue_path)
    t03_summary = json.loads(t03_summary_path.read_text(encoding="utf-8"))

    validated_counts = {
        "t01_source_manifest": _validate_records("t01_source_manifest", t01_records),
        "t02_audio_derivatives": _validate_records("t02_audio_derivatives", t02_records),
        "t02_audio_derivatives_summary": _validate_records(
            "t02_audio_derivatives_summary", [t02_summary]
        ),
        "t03_qa_metrics": _validate_records("t03_qa_metrics", t03_metrics),
        "t03_review_queue": _validate_records("t03_review_queue", t03_queue),
        "t03_qa_summary": _validate_records("t03_qa_summary", [t03_summary]),
    }
    return {
        "status": "passed",
        "validated_counts": validated_counts,
    }


def _run_player_bundle_stage(
    *,
    repo_root: Path,
    output_dir: Path,
    node_executable: str,
) -> dict[str, Any]:
    node_path = _resolve_executable(node_executable, stage="stage5", name="node")
    _resolve_executable("ffprobe", stage="stage5", name="ffprobe")

    build_script = repo_root / "apps" / "player" / "scripts" / "build-synthetic-demo.mjs"
    validate_script = repo_root / "apps" / "player" / "scripts" / "validate-catalog.mjs"
    fixture_path = repo_root / DEFAULT_T07_FIXTURE_RELATIVE_PATH
    for required_path, label in (
        (build_script, "build-synthetic-demo.mjs"),
        (validate_script, "validate-catalog.mjs"),
        (fixture_path, "t07-player-catalog.public.json"),
    ):
        if not required_path.is_file():
            raise _error("PLAYER_ASSET_MISSING", "stage5", f"missing {label}")

    bundle_dir = output_dir / "t07-player-demo"
    if bundle_dir.exists():
        raise _error("OUTPUT_NOT_EMPTY", "stage5", "t07-player-demo output directory already exists")

    build_result = subprocess.run(
        [node_path, os.fspath(build_script), os.fspath(fixture_path), os.fspath(bundle_dir)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if build_result.returncode != 0:
        raise _error(
            "PLAYER_BUNDLE_FAILED",
            "stage5",
            f"build-synthetic-demo.mjs exited {build_result.returncode}",
        )

    catalog_path = bundle_dir / "catalog" / "t07-player-catalog.v1.json"
    validate_result = subprocess.run(
        [node_path, os.fspath(validate_script), os.fspath(catalog_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if validate_result.returncode != 0:
        raise _error(
            "PLAYER_CATALOG_INVALID",
            "stage5",
            f"validate-catalog.mjs exited {validate_result.returncode}",
        )

    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    artifacts = catalog.get("artifacts", [])
    return {
        "enabled": True,
        "bundle_validated": True,
        "catalog_relative_path": catalog_path.relative_to(output_dir).as_posix(),
        "artifact_count": len(artifacts),
    }


def _emit(stream: TextIO | None, line: str) -> None:
    if stream is not None:
        stream.write(f"{line}\n")
        stream.flush()


def run_demo(
    *,
    output_dir: Path,
    corpus_path: Path | None = None,
    repo_root: Path | None = None,
    force_clean: bool = False,
    with_player_bundle: bool = False,
    validate_schemas: bool | None = None,
    ffmpeg_executable: str = "ffmpeg",
    node_executable: str = "node",
    progress_stream: TextIO | None = None,
) -> dict[str, Any]:
    """Run the full offline CC0 synthetic demo pipeline and return path-safe summary."""

    total_start = time.monotonic()
    resolved_repo_root = (repo_root or find_repository_root()).resolve()
    resolved_corpus_path = (
        corpus_path if corpus_path is not None else resolved_repo_root / DEFAULT_CORPUS_RELATIVE_PATH
    )
    corpus = load_corpus_spec(resolved_corpus_path)
    workspace_root = _prepare_output_directory(
        output_dir, force_clean=force_clean, repo_root=resolved_repo_root
    )

    timings: dict[str, float] = {}
    total_stages = 5 if with_player_bundle else 4

    # Stage 1: Synthetic dual-mono WAV TAR + CSV generation
    _emit(
        progress_stream,
        f"[1/{total_stages}] Generating CC0 synthetic audio archive and 4-ASR CSVs ({len(corpus['utterances'])} utterances)...",
    )
    stage_start = time.monotonic()
    source_dir = workspace_root / "source"
    dataset = generate_synthetic_dataset(
        corpus, source_dir, ffmpeg_executable=ffmpeg_executable
    )
    timings["stage1_synthetic_dataset"] = round(time.monotonic() - stage_start, 3)
    _emit(
        progress_stream,
        f"      done in {timings['stage1_synthetic_dataset']:.3f}s "
        f"(utterances={dataset.utterance_count}, frames={dataset.total_frame_count}, dual_mono=verified)",
    )

    # Stage 2: T01 Deterministic Ingest
    _emit(progress_stream, f"[2/{total_stages}] Running T01 deterministic source ingest...")
    stage_start = time.monotonic()
    manifests_dir = workspace_root / "manifests"
    _ensure_private_dir(manifests_dir)
    t01_manifest_path = manifests_dir / "t01-source-manifest.jsonl"
    t01_summary_path = manifests_dir / "t01-source-manifest.jsonl.meta.json"
    t01_summary = build_manifest(
        archive_path=dataset.archive_path,
        metadata_path=dataset.metadata_path,
        asr_inputs=[
            AsrInput(name=name, path=path)
            for name, path in sorted(dataset.asr_paths.items())
        ],
        output_path=t01_manifest_path,
        summary_path=t01_summary_path,
        dataset_id=corpus["dataset_id"],
        expected_count=dataset.utterance_count,
        expected_sample_rate_hz=44_100,
        expected_channels=2,
        expected_sample_width_bits=16,
        expected_dual_mono=True,
    )
    timings["stage2_t01_ingest"] = round(time.monotonic() - stage_start, 3)
    _emit(
        progress_stream,
        f"      done in {timings['stage2_t01_ingest']:.3f}s "
        f"(records={t01_summary['record_count']}, asr_sources={len(t01_summary['asr_sources'])})",
    )

    # Stage 3: T02 Deterministic Audio Derivation + verify-only idempotency check
    _emit(
        progress_stream,
        f"[3/{total_stages}] Running T02 deterministic audio derivation (44.1k/24k/16k) + verify-only idempotency check...",
    )
    stage_start = time.monotonic()
    t02_output_root = workspace_root / "t02-audio"
    t02_summary = build_derivatives(
        archive_path=dataset.archive_path,
        source_manifest_path=t01_manifest_path,
        source_summary_path=t01_summary_path,
        output_root=t02_output_root,
        ffmpeg_executable=ffmpeg_executable,
        allow_output_outside_private=True,
        verify_only=False,
    )
    t02_run_root = t02_output_root / t02_summary["derivation_id"]
    state_before = filesystem_state_sha256(t02_run_root)
    t02_verified = build_derivatives(
        archive_path=dataset.archive_path,
        source_manifest_path=t01_manifest_path,
        source_summary_path=t01_summary_path,
        output_root=t02_output_root,
        ffmpeg_executable=ffmpeg_executable,
        allow_output_outside_private=True,
        verify_only=True,
    )
    state_after = filesystem_state_sha256(t02_run_root)
    if t02_verified != t02_summary or state_before != state_after:
        raise _error(
            "IDEMPOTENCY_FAILED",
            "stage3",
            "T02 verify-only rerun did not match the initial immutable derivation",
        )
    timings["stage3_t02_derive"] = round(time.monotonic() - stage_start, 3)
    _emit(
        progress_stream,
        f"      done in {timings['stage3_t02_derive']:.3f}s "
        f"(derivation_id={t02_summary['derivation_id']}, profiles={len(DERIVATIVE_PROFILES)}, idempotency=verified)",
    )

    # Stage 4: T03 Multi-ASR Consensus QA (offline mock mode)
    _emit(progress_stream, f"[4/{total_stages}] Running T03 multi-ASR consensus QA (offline mock mode)...")
    stage_start = time.monotonic()
    t03_metrics_path = manifests_dir / "t03-qa-metrics.jsonl"
    t03_queue_path = manifests_dir / "t03-review-queue.jsonl"
    t03_summary_path = manifests_dir / "t03-qa-metrics.jsonl.meta.json"
    t03_summary = build_qa(
        archive_path=dataset.archive_path,
        source_manifest_path=t01_manifest_path,
        source_summary_path=t01_summary_path,
        metrics_output_path=t03_metrics_path,
        queue_output_path=t03_queue_path,
        summary_output_path=t03_summary_path,
        allow_output_outside_private=True,
    )
    metrics_records = _read_jsonl(t03_metrics_path)
    queue_records = _read_jsonl(t03_queue_path)
    if (
        t03_summary["policy"]["auto_drop"] is not False
        or any(rec["review"]["auto_drop_eligible"] is not False for rec in metrics_records)
        or any(rec["auto_drop_eligible"] is not False for rec in queue_records)
    ):
        raise _error(
            "AUTO_DROP_INVARIANT_FAILED",
            "stage4",
            "every T03 record must keep auto_drop_eligible=false",
        )
    priority_counts = {
        "p1": int(t03_summary["priority_counts"].get("1", 0)),
        "p2": int(t03_summary["priority_counts"].get("2", 0)),
        "p3": int(t03_summary["priority_counts"].get("3", 0)),
        "p4": int(t03_summary["priority_counts"].get("4", 0)),
    }
    timings["stage4_t03_qa"] = round(time.monotonic() - stage_start, 3)
    _emit(
        progress_stream,
        f"      done in {timings['stage4_t03_qa']:.3f}s "
        f"(records={t03_summary['record_count']}, queue={t03_summary['queue_record_count']}, "
        f"p1={priority_counts['p1']} p2={priority_counts['p2']} "
        f"p3={priority_counts['p3']} p4={priority_counts['p4']}, auto_drop_eligible=false)",
    )

    # Optional JSON Schema validation
    stage_start = time.monotonic()
    if validate_schemas is False:
        schema_validation: dict[str, Any] = {
            "status": "skipped_by_flag",
            "validated_counts": {},
        }
    elif validate_schemas is True or _jsonschema_available():
        _emit(progress_stream, "[check] Validating T01/T02/T03 outputs against JSON Schemas...")
        schema_validation = validate_stage_schemas(
            repo_root=resolved_repo_root,
            t01_manifest_path=t01_manifest_path,
            t02_run_root=t02_run_root,
            t03_metrics_path=t03_metrics_path,
            t03_queue_path=t03_queue_path,
            t03_summary_path=t03_summary_path,
        )
        _emit(progress_stream, "        schema validation passed.")
    else:
        schema_validation = {
            "status": "skipped_missing_jsonschema",
            "validated_counts": {},
        }
        _emit(
            progress_stream,
            "[check] Schema validation skipped (optional 'jsonschema' package not installed).",
        )
    timings["schema_validation"] = round(time.monotonic() - stage_start, 3)

    # Stage 5 (Optional): T07 Synthetic Player Bundle
    stage_start = time.monotonic()
    if with_player_bundle:
        _emit(progress_stream, "[5/5] Building and validating T07 synthetic player demo bundle...")
        player_stage = _run_player_bundle_stage(
            repo_root=resolved_repo_root,
            output_dir=workspace_root,
            node_executable=node_executable,
        )
        timings["stage5_t07_player_bundle"] = round(time.monotonic() - stage_start, 3)
        _emit(
            progress_stream,
            f"      done in {timings['stage5_t07_player_bundle']:.3f}s "
            f"(artifacts={player_stage['artifact_count']}, catalog=validated)",
        )
    else:
        player_stage = {
            "enabled": False,
            "bundle_validated": False,
            "catalog_relative_path": None,
            "artifact_count": None,
        }
        timings["stage5_t07_player_bundle"] = 0.0

    timings["total"] = round(time.monotonic() - total_start, 3)

    summary: dict[str, Any] = {
        "schema_version": DEMO_SUMMARY_SCHEMA_VERSION,
        "corpus": {
            "schema_version": corpus["schema_version"],
            "dataset_id": corpus["dataset_id"],
            "license": corpus["license"],
            "synthetic_only": True,
            "utterance_count": dataset.utterance_count,
        },
        "stages": {
            "stage1_synthetic_dataset": {
                "archive_relative_path": dataset.archive_path.relative_to(workspace_root).as_posix(),
                "metadata_relative_path": dataset.metadata_path.relative_to(workspace_root).as_posix(),
                "asr_relative_paths": {
                    name: path.relative_to(workspace_root).as_posix()
                    for name, path in sorted(dataset.asr_paths.items())
                },
                "utterance_count": dataset.utterance_count,
                "total_frame_count": dataset.total_frame_count,
                "archive_sha256": dataset.archive_sha256,
                "archive_byte_size": dataset.archive_byte_size,
                "dual_mono_verified": True,
            },
            "stage2_t01_ingest": {
                "dataset_id": t01_summary["dataset_id"],
                "record_count": t01_summary["record_count"],
                "total_frame_count": t01_summary["total_frame_count"],
                "asr_sources": t01_summary["asr_sources"],
                "manifest_relative_path": t01_manifest_path.relative_to(workspace_root).as_posix(),
                "summary_relative_path": t01_summary_path.relative_to(workspace_root).as_posix(),
                "manifest_sha256": t01_summary["manifest"]["sha256"],
            },
            "stage3_t02_derive": {
                "derivation_id": t02_summary["derivation_id"],
                "record_count": t02_summary["record_count"],
                "profiles": sorted(DERIVATIVE_PROFILES),
                "profile_totals": t02_summary["profile_totals"],
                "manifest_relative_path": (t02_run_root / "manifest.jsonl")
                .relative_to(workspace_root)
                .as_posix(),
                "summary_relative_path": (t02_run_root / "manifest.meta.json")
                .relative_to(workspace_root)
                .as_posix(),
                "idempotency_verified": True,
                "filesystem_state_unchanged": True,
                "filesystem_state_sha256": state_after,
            },
            "stage4_t03_qa": {
                "record_count": t03_summary["record_count"],
                "queue_record_count": t03_summary["queue_record_count"],
                "auto_drop_eligible_all_false": True,
                "priority_counts": priority_counts,
                "reason_counts": t03_summary["reason_counts"],
                "duration_model": t03_summary["duration_model"],
                "metrics_relative_path": t03_metrics_path.relative_to(workspace_root).as_posix(),
                "review_queue_relative_path": t03_queue_path.relative_to(workspace_root).as_posix(),
                "summary_relative_path": t03_summary_path.relative_to(workspace_root).as_posix(),
                "queue_items": [
                    {
                        "utterance_id": item["utterance_id"],
                        "priority_class": item["priority_class"],
                        "reasons": item["reasons"],
                        "auto_drop_eligible": item["auto_drop_eligible"],
                    }
                    for item in queue_records
                ],
            },
            "schema_validation": schema_validation,
            "stage5_t07_player_bundle": player_stage,
        },
        "voice_lab_player": {
            "command": VOICE_LAB_PLAYER_COMMAND,
            "url": VOICE_LAB_PLAYER_URL,
            "bundle_built": player_stage["enabled"],
            "bundle_validated": player_stage["bundle_validated"],
            "catalog_relative_path": player_stage["catalog_relative_path"],
            "artifact_count": player_stage["artifact_count"],
        },
        "timings_seconds": timings,
    }

    _emit(
        progress_stream,
        f"\nSynthetic demo complete in {timings['total']:.3f}s.\n"
        f"Local Voice Lab player: {VOICE_LAB_PLAYER_COMMAND}\n"
        f"Open in browser:        {VOICE_LAB_PLAYER_URL}",
    )
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the offline CC0-1.0 synthetic demo pipeline "
            "(ffmpeg synthetic WAV/TAR -> T01 ingest -> T02 derive -> T03 QA -> optional T07 player bundle)."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Target workspace directory (defaults to ./outputs/synthetic-demo inside a repo checkout).",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="Path to the public CC0 synthetic corpus JSON (defaults to fixtures/public/synthetic-demo-corpus.public.json).",
    )
    parser.add_argument(
        "--force-clean",
        action="store_true",
        help="Clean existing files inside --output-dir before running.",
    )
    parser.add_argument(
        "--with-player-bundle",
        action="store_true",
        help="Also build and validate the T07 synthetic Opus player bundle via Node.",
    )
    schema_group = parser.add_mutually_exclusive_group()
    schema_group.add_argument(
        "--validate-schemas",
        dest="validate_schemas",
        action="store_true",
        default=None,
        help="Require JSON Schema validation of T01/T02/T03 outputs (enabled automatically when jsonschema is installed).",
    )
    schema_group.add_argument(
        "--no-validate-schemas",
        dest="validate_schemas",
        action="store_false",
        help="Skip JSON Schema validation even if jsonschema is installed.",
    )
    parser.add_argument(
        "--ffmpeg",
        default="ffmpeg",
        help="ffmpeg executable name or path (default: ffmpeg).",
    )
    parser.add_argument(
        "--node",
        default="node",
        help="node executable name or path for --with-player-bundle (default: node).",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Print only a path-safe JSON summary to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    output_dir = args.output_dir if args.output_dir is not None else _default_output_dir()
    try:
        summary = run_demo(
            output_dir=output_dir,
            corpus_path=args.corpus,
            force_clean=args.force_clean,
            with_player_bundle=args.with_player_bundle,
            validate_schemas=args.validate_schemas,
            ffmpeg_executable=args.ffmpeg,
            node_executable=args.node,
            progress_stream=None if args.json_output else sys.stdout,
        )
    except (DemoError, IngestError, DeriveError, QaError) as exc:
        print(f"synthetic demo failed: {exc}", file=sys.stderr)
        return 2

    if args.json_output:
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
