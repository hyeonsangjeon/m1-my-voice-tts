"""Build a deterministic private source manifest without extracting the WAV archive."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
import tempfile
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence
import wave


SCHEMA_VERSION = "t01-source-manifest.v1"
DEFAULT_DATASET_ID = "custom"
DEFAULT_OUTPUT = Path("manifests/private/t01-source-manifest.jsonl")
DEFAULT_MAX_AUDIO_MEMBER_BYTES = 32 * 1024 * 1024

_FILE_NAME_RE = re.compile(r"^[0-9a-f]{32}\.wav$")
_ASR_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_DATASET_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_INTEGER_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_IGNORED_INDEX_COLUMNS = {"", "Unnamed: 0"}


class IngestError(ValueError):
    """A safe, structured input-validation error."""


class SafeArgumentParser(argparse.ArgumentParser):
    """Convert argparse failures into path-free structured errors."""

    def error(self, message: str) -> None:
        del message
        raise _error("INVALID_ARGUMENT", "cli", "argument parsing failed")


@dataclass(frozen=True)
class AsrInput:
    """A logical ASR source name and its private CSV path."""

    name: str
    path: Path


@dataclass(frozen=True)
class SourceProfile:
    """Pinned identity and invariants for a known source dataset."""

    dataset_id: str
    expected_count: int
    archive_sha256: str
    metadata_sha256: str
    asr_sha256: Mapping[str, str]
    sample_rate_hz: int
    channels: int
    sample_width_bits: int
    total_frame_count: int
    dual_mono: bool


@dataclass(frozen=True)
class TextRecord:
    ground_truth: str
    raw_char_count: int


@dataclass(frozen=True)
class AsrRecord:
    transcript: str
    legacy_cer: float


@dataclass(frozen=True)
class AudioRecord:
    byte_size: int
    sha256: str
    sample_rate_hz: int
    channels: int
    sample_width_bits: int
    frame_count: int
    dual_mono: bool


NLP_VOICE_3922_PROFILE = SourceProfile(
    dataset_id="nlp_voice_3922",
    expected_count=3922,
    archive_sha256=("ac7c2a55938614af843717448475d4331b3fa70f88edb35f489910a5561f9262"),
    metadata_sha256=(
        "d53ca4c6611fda27036f80a5538f092385ac5d0993409b35f749d11dd2766a12"
    ),
    asr_sha256=MappingProxyType(
        {
            "aws_transcribe": (
                "9b97d739b613e107e8110364e1d5919ee00b23a322db6f7ebb3f9330cbca18a0"
            ),
            "whisper_base": (
                "49cacff6ba052acba73833d9df488f9ba263b966d46219e9f5804ead405d9822"
            ),
            "whisper_medium": (
                "8f461bb566442fc57389b7f2d13e44572fec7f10fcfe214f7d75c6f31bec6b4d"
            ),
            "whisper_large": (
                "845c9ad82782ba9ef9e10a4b453b904c3db289358e40409a7186a7991dcb91f3"
            ),
        }
    ),
    sample_rate_hz=44_100,
    channels=2,
    sample_width_bits=16,
    total_frame_count=768_347_244,
    dual_mono=True,
)

SOURCE_PROFILES = MappingProxyType(
    {NLP_VOICE_3922_PROFILE.dataset_id: NLP_VOICE_3922_PROFILE}
)


def _error(code: str, source: str, detail: str) -> IngestError:
    return IngestError(f"code={code} source={source} {detail}")


def _validate_source_file(path: Path, source: str) -> None:
    try:
        is_file = path.is_file()
    except OSError as exc:
        raise _error("SOURCE_UNREADABLE", source, "cannot inspect source") from exc
    if not is_file:
        raise _error("SOURCE_UNREADABLE", source, "source is not a readable file")


def _validate_sha256(value: str, source: str) -> str:
    normalized = value.lower()
    if not _SHA256_RE.fullmatch(normalized):
        raise _error(
            "SOURCE_FINGERPRINT", source, "expected SHA-256 must be 64 hex characters"
        )
    return normalized


def _sha256_file(path: Path, source: str) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise _error(
            "SOURCE_UNREADABLE", source, "failed while reading source"
        ) from exc
    return digest.hexdigest()


def _file_size(path: Path, source: str) -> int:
    try:
        return path.stat().st_size
    except OSError as exc:
        raise _error("SOURCE_UNREADABLE", source, "cannot inspect source size") from exc


def _verify_source_stable(
    path: Path, *, source: str, sha256: str, byte_size: int
) -> None:
    """Bind parsed content to the fingerprint even if a source changes mid-run."""

    if _file_size(path, source) != byte_size or _sha256_file(path, source) != sha256:
        raise _error("SOURCE_CHANGED", source, "source changed while being read")


def _paths_collide(left: Path, right: Path) -> bool:
    try:
        if left.resolve(strict=False) == right.resolve(strict=False):
            return True
        if left.exists() and right.exists() and os.path.samefile(left, right):
            return True
    except OSError as exc:
        raise _error("OUTPUT_PATH", "manifest", "cannot inspect output path") from exc
    return False


def _validate_output_paths(
    *, output_path: Path, summary_path: Path, input_paths: Sequence[Path]
) -> None:
    destinations = (output_path, summary_path)
    if _paths_collide(output_path, summary_path):
        raise _error(
            "OUTPUT_PATH", "manifest", "manifest and summary paths must differ"
        )
    for destination in destinations:
        try:
            if destination.is_symlink() or (
                destination.exists() and not destination.is_file()
            ):
                raise _error("OUTPUT_PATH", "manifest", "output must be a regular file")
        except OSError as exc:
            raise _error(
                "OUTPUT_PATH", "manifest", "cannot inspect output path"
            ) from exc
        for source_path in input_paths:
            if _paths_collide(destination, source_path):
                raise _error(
                    "OUTPUT_PATH", "manifest", "output collides with an input source"
                )


def _check_expected_sha256(actual: str, expected: str | None, source: str) -> None:
    if expected is None:
        return
    normalized = _validate_sha256(expected, source)
    if actual != normalized:
        raise _error("SOURCE_FINGERPRINT", source, "SHA-256 mismatch")


def _validate_columns(
    fieldnames: Sequence[str] | None,
    *,
    required: set[str],
    source: str,
) -> set[str]:
    if fieldnames is None:
        raise _error("INVALID_COLUMNS", source, "CSV header is missing")
    if len(fieldnames) != len(set(fieldnames)):
        raise _error("INVALID_COLUMNS", source, "CSV header contains duplicate columns")
    columns = set(fieldnames)
    missing = sorted(required - columns)
    unknown = sorted(columns - required - _IGNORED_INDEX_COLUMNS)
    if missing:
        raise _error("INVALID_COLUMNS", source, f"missing_count={len(missing)}")
    if unknown:
        raise _error("INVALID_COLUMNS", source, f"unknown_count={len(unknown)}")
    return columns


def _validate_file_name(raw: str | None, source: str, row_number: int) -> str:
    if raw is None or not _FILE_NAME_RE.fullmatch(raw):
        raise _error("INVALID_FILE_NAME", source, f"row={row_number}")
    return raw


def _parse_raw_length(raw: str | None, source: str, row_number: int) -> int:
    if raw is None or not _INTEGER_RE.fullmatch(raw):
        raise _error("INVALID_LENGTH", source, f"row={row_number}")
    return int(raw)


def _open_csv(path: Path, source: str) -> Any:
    try:
        return path.open("r", encoding="utf-8-sig", newline="")
    except (OSError, UnicodeError) as exc:
        raise _error("SOURCE_UNREADABLE", source, "cannot open CSV") from exc


def _load_ground_truth(path: Path) -> dict[str, TextRecord]:
    source = "ground_truth"
    records: dict[str, TextRecord] = {}
    casefold_names: set[str] = set()
    try:
        with _open_csv(path, source) as handle:
            reader = csv.DictReader(handle)
            _validate_columns(
                reader.fieldnames,
                required={"file_name", "ground_truth", "word_lenth"},
                source=source,
            )
            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise _error("INVALID_ROW", source, f"row={row_number}")
                file_name = _validate_file_name(
                    row.get("file_name"), source, row_number
                )
                folded = file_name.casefold()
                if file_name in records or folded in casefold_names:
                    raise _error("DUPLICATE_ID", source, f"row={row_number}")
                ground_truth = row.get("ground_truth")
                if (
                    ground_truth is None
                    or not ground_truth.strip()
                    or "\x00" in ground_truth
                ):
                    raise _error("INVALID_TEXT", source, f"row={row_number}")
                raw_char_count = _parse_raw_length(
                    row.get("word_lenth"), source, row_number
                )
                if raw_char_count != len(ground_truth):
                    raise _error("LENGTH_CONFLICT", source, f"file_name={file_name}")
                records[file_name] = TextRecord(
                    ground_truth=ground_truth,
                    raw_char_count=raw_char_count,
                )
                casefold_names.add(folded)
    except (UnicodeError, csv.Error) as exc:
        raise _error("SOURCE_UNREADABLE", source, "CSV is not valid UTF-8") from exc
    return records


def _parse_cer(raw: str | None, source: str, row_number: int) -> float:
    if raw is None or raw != raw.strip() or not raw:
        raise _error("INVALID_CER", source, f"row={row_number}")
    try:
        value = float(raw)
    except ValueError as exc:
        raise _error("INVALID_CER", source, f"row={row_number}") from exc
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise _error("INVALID_CER", source, f"row={row_number}")
    return 0.0 if value == 0.0 else value


def _load_asr(
    asr_input: AsrInput,
    ground_truth: Mapping[str, TextRecord],
) -> dict[str, AsrRecord]:
    source = f"asr.{asr_input.name}"
    required = {
        "file_name",
        "ground_truth",
        "word_lenth",
        "transcribe_sentence",
        "cer",
    }
    records: dict[str, AsrRecord] = {}
    casefold_names: set[str] = set()
    try:
        with _open_csv(asr_input.path, source) as handle:
            reader = csv.DictReader(handle)
            _validate_columns(reader.fieldnames, required=required, source=source)
            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise _error("INVALID_ROW", source, f"row={row_number}")
                file_name = _validate_file_name(
                    row.get("file_name"), source, row_number
                )
                folded = file_name.casefold()
                if file_name in records or folded in casefold_names:
                    raise _error("DUPLICATE_ID", source, f"row={row_number}")
                canonical = ground_truth.get(file_name)
                if canonical is not None:
                    if row.get("ground_truth") != canonical.ground_truth:
                        raise _error("LABEL_CONFLICT", source, f"file_name={file_name}")
                    raw_char_count = _parse_raw_length(
                        row.get("word_lenth"), source, row_number
                    )
                    if raw_char_count != canonical.raw_char_count:
                        raise _error(
                            "LENGTH_CONFLICT", source, f"file_name={file_name}"
                        )
                transcript = row.get("transcribe_sentence")
                if (
                    transcript is None
                    or not transcript.strip()
                    or "\x00" in transcript
                    or transcript.strip() == "ER01"
                ):
                    raise _error("EMPTY_TRANSCRIPT", source, f"row={row_number}")
                records[file_name] = AsrRecord(
                    transcript=transcript,
                    legacy_cer=_parse_cer(row.get("cer"), source, row_number),
                )
                casefold_names.add(folded)
    except (UnicodeError, csv.Error) as exc:
        raise _error("SOURCE_UNREADABLE", source, "CSV is not valid UTF-8") from exc
    return records


def _canonical_tar_file_name(member_name: str, member_index: int) -> str:
    source = "audio_archive"
    if "\\" in member_name:
        raise _error("UNSAFE_TAR_MEMBER", source, f"member_index={member_index}")
    path = PurePosixPath(member_name)
    if path.is_absolute() or ".." in path.parts or len(path.parts) != 1:
        raise _error("UNSAFE_TAR_MEMBER", source, f"member_index={member_index}")
    file_name = path.parts[0]
    if member_name not in {file_name, f"./{file_name}"}:
        raise _error("UNSAFE_TAR_MEMBER", source, f"member_index={member_index}")
    return _validate_file_name(file_name, source, member_index)


def _inspect_wav(
    payload: bytes,
    *,
    member_size: int,
    file_name: str,
    expected_sample_rate_hz: int,
    expected_channels: int,
    expected_sample_width_bits: int,
    expected_dual_mono: bool,
) -> AudioRecord:
    source = "audio_archive"
    if len(payload) != member_size:
        raise _error("INVALID_WAV", source, f"file_name={file_name}")
    if (
        len(payload) < 12
        or payload[:4] != b"RIFF"
        or payload[8:12] != b"WAVE"
        or int.from_bytes(payload[4:8], "little") + 8 != len(payload)
    ):
        raise _error("INVALID_WAV", source, f"file_name={file_name}")
    try:
        with wave.open(io.BytesIO(payload), "rb") as wav_file:
            if wav_file.getcomptype() != "NONE":
                raise _error("INVALID_WAV", source, f"file_name={file_name}")
            sample_rate_hz = wav_file.getframerate()
            channels = wav_file.getnchannels()
            sample_width_bits = wav_file.getsampwidth() * 8
            frame_count = wav_file.getnframes()
            if frame_count <= 0:
                raise _error("INVALID_WAV", source, f"file_name={file_name}")
            frames = wav_file.readframes(frame_count + 1)
    except IngestError:
        raise
    except (EOFError, wave.Error, RuntimeError, ValueError, OverflowError) as exc:
        raise _error("INVALID_WAV", source, f"file_name={file_name}") from exc
    expected_frame_bytes = frame_count * channels * (sample_width_bits // 8)
    if len(frames) != expected_frame_bytes:
        raise _error("INVALID_WAV", source, f"file_name={file_name}")
    if (
        sample_rate_hz != expected_sample_rate_hz
        or channels != expected_channels
        or sample_width_bits != expected_sample_width_bits
    ):
        raise _error("INVALID_WAV_FORMAT", source, f"file_name={file_name}")
    sample_width_bytes = sample_width_bits // 8
    dual_mono = channels == 2 and all(
        frames[offset :: channels * sample_width_bytes]
        == frames[sample_width_bytes + offset :: channels * sample_width_bytes]
        for offset in range(sample_width_bytes)
    )
    if expected_dual_mono and not dual_mono:
        raise _error("INVALID_WAV_CHANNELS", source, f"file_name={file_name}")
    return AudioRecord(
        byte_size=member_size,
        sha256=hashlib.sha256(payload).hexdigest(),
        sample_rate_hz=sample_rate_hz,
        channels=channels,
        sample_width_bits=sample_width_bits,
        frame_count=frame_count,
        dual_mono=dual_mono,
    )


def _load_audio(
    archive_path: Path,
    *,
    expected_sample_rate_hz: int,
    expected_channels: int,
    expected_sample_width_bits: int,
    expected_dual_mono: bool,
    max_audio_member_bytes: int,
) -> dict[str, AudioRecord]:
    source = "audio_archive"
    records: dict[str, AudioRecord] = {}
    try:
        with tarfile.open(archive_path, mode="r:*") as archive:
            for member_index, member in enumerate(archive, start=1):
                if not member.isfile():
                    raise _error(
                        "UNSAFE_TAR_MEMBER", source, f"member_index={member_index}"
                    )
                if member.size <= 0 or member.size > max_audio_member_bytes:
                    raise _error(
                        "AUDIO_MEMBER_SIZE", source, f"member_index={member_index}"
                    )
                file_name = _canonical_tar_file_name(member.name, member_index)
                if file_name in records:
                    raise _error("DUPLICATE_ID", source, f"member_index={member_index}")
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise _error("INVALID_WAV", source, f"file_name={file_name}")
                with extracted:
                    payload = extracted.read()
                records[file_name] = _inspect_wav(
                    payload,
                    member_size=member.size,
                    file_name=file_name,
                    expected_sample_rate_hz=expected_sample_rate_hz,
                    expected_channels=expected_channels,
                    expected_sample_width_bits=expected_sample_width_bits,
                    expected_dual_mono=expected_dual_mono,
                )
    except IngestError:
        raise
    except (OSError, tarfile.TarError, EOFError, RuntimeError, ValueError) as exc:
        raise _error("SOURCE_UNREADABLE", source, "cannot read TAR archive") from exc
    return records


def _format_ids(ids: Iterable[str]) -> str:
    return ",".join(sorted(ids)[:5])


def _validate_keyset(
    canonical_ids: set[str],
    candidate_ids: set[str],
    *,
    source: str,
) -> None:
    missing = canonical_ids - candidate_ids
    extra = candidate_ids - canonical_ids
    if missing or extra:
        detail = (
            f"missing_count={len(missing)} extra_count={len(extra)} "
            f"missing_sample=[{_format_ids(missing)}] extra_sample=[{_format_ids(extra)}]"
        )
        raise _error("KEYSET_MISMATCH", source, detail)


def _record_to_json(
    file_name: str,
    dataset_id: str,
    text: TextRecord,
    audio: AudioRecord,
    asr_records: Mapping[str, Mapping[str, AsrRecord]],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "file_name": file_name,
        "utterance_id": file_name[:-4],
        "audio": {
            "byte_size": audio.byte_size,
            "sha256": audio.sha256,
            "sample_rate_hz": audio.sample_rate_hz,
            "channels": audio.channels,
            "sample_width_bits": audio.sample_width_bits,
            "frame_count": audio.frame_count,
            "dual_mono": audio.dual_mono,
        },
        "text": {
            "ground_truth": text.ground_truth,
            "raw_char_count": text.raw_char_count,
        },
        "asr": {
            name: {
                "transcript": source_records[file_name].transcript,
                "legacy_cer": source_records[file_name].legacy_cer,
            }
            for name, source_records in sorted(asr_records.items())
        },
    }


def _json_line(record: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _summary_bytes(summary: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            summary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        )
        + "\n"
    ).encode("utf-8")


def _stage_private(path: Path, payload: bytes) -> str:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        try:
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "wb") as handle:
                descriptor = -1
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            return temporary_name
        except BaseException:
            if descriptor >= 0:
                os.close(descriptor)
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise
    except OSError as exc:
        raise _error(
            "OUTPUT_WRITE", "manifest", "cannot atomically write output"
        ) from exc


def _write_manifest_pair(
    *,
    output_path: Path,
    manifest_payload: bytes,
    summary_path: Path,
    summary_payload: bytes,
) -> None:
    """Stage both files, then publish the summary last as the commit marker."""

    staged_manifest: str | None = None
    staged_summary: str | None = None
    try:
        staged_manifest = _stage_private(output_path, manifest_payload)
        staged_summary = _stage_private(summary_path, summary_payload)
        os.replace(staged_manifest, output_path)
        staged_manifest = None
        os.replace(staged_summary, summary_path)
        staged_summary = None
    except IngestError:
        raise
    except OSError as exc:
        raise _error(
            "OUTPUT_WRITE", "manifest", "cannot atomically publish output"
        ) from exc
    finally:
        for temporary_name in (staged_manifest, staged_summary):
            if temporary_name is not None:
                try:
                    os.unlink(temporary_name)
                except FileNotFoundError:
                    pass


def build_manifest(
    *,
    archive_path: Path,
    metadata_path: Path,
    asr_inputs: Sequence[AsrInput],
    output_path: Path,
    summary_path: Path | None = None,
    profile: SourceProfile | None = None,
    dataset_id: str | None = None,
    expected_count: int | None = None,
    expected_archive_sha256: str | None = None,
    expected_metadata_sha256: str | None = None,
    expected_asr_sha256: Mapping[str, str] | None = None,
    expected_sample_rate_hz: int | None = None,
    expected_channels: int | None = None,
    expected_sample_width_bits: int | None = None,
    expected_total_frame_count: int | None = None,
    expected_dual_mono: bool | None = None,
    max_audio_member_bytes: int = DEFAULT_MAX_AUDIO_MEMBER_BYTES,
) -> dict[str, Any]:
    """Validate all sources and atomically write a canonical UTF-8 JSONL manifest."""

    if profile is not None:
        registered_profile = SOURCE_PROFILES.get(profile.dataset_id)
        if registered_profile is None or profile != registered_profile:
            raise _error(
                "INVALID_PROFILE",
                "profile",
                "source profile is not a registered canonical profile",
            )
        profile = registered_profile
        supplied_asr_sha256 = dict(expected_asr_sha256 or {})
        expected_values = {
            "dataset_id": (dataset_id, profile.dataset_id),
            "expected_count": (expected_count, profile.expected_count),
            "expected_archive_sha256": (
                expected_archive_sha256,
                profile.archive_sha256,
            ),
            "expected_metadata_sha256": (
                expected_metadata_sha256,
                profile.metadata_sha256,
            ),
            "expected_sample_rate_hz": (
                expected_sample_rate_hz,
                profile.sample_rate_hz,
            ),
            "expected_channels": (expected_channels, profile.channels),
            "expected_sample_width_bits": (
                expected_sample_width_bits,
                profile.sample_width_bits,
            ),
            "expected_total_frame_count": (
                expected_total_frame_count,
                profile.total_frame_count,
            ),
            "expected_dual_mono": (expected_dual_mono, profile.dual_mono),
        }
        for field, (supplied, pinned) in expected_values.items():
            if supplied is not None and supplied != pinned:
                raise _error("PROFILE_CONFLICT", "profile", f"field={field}")
        if supplied_asr_sha256 and supplied_asr_sha256 != dict(profile.asr_sha256):
            raise _error("PROFILE_CONFLICT", "profile", "field=expected_asr_sha256")
        dataset_id = profile.dataset_id
        expected_count = profile.expected_count
        expected_archive_sha256 = profile.archive_sha256
        expected_metadata_sha256 = profile.metadata_sha256
        expected_asr_sha256 = dict(profile.asr_sha256)
        expected_sample_rate_hz = profile.sample_rate_hz
        expected_channels = profile.channels
        expected_sample_width_bits = profile.sample_width_bits
        expected_total_frame_count = profile.total_frame_count
        expected_dual_mono = profile.dual_mono
    else:
        if dataset_id is None:
            dataset_id = DEFAULT_DATASET_ID
        if dataset_id in SOURCE_PROFILES:
            raise _error(
                "PROFILE_REQUIRED",
                "profile",
                "known dataset ID requires its pinned source profile",
            )
        if expected_sample_rate_hz is None:
            expected_sample_rate_hz = 44_100
        if expected_channels is None:
            expected_channels = 2
        if expected_sample_width_bits is None:
            expected_sample_width_bits = 16
        expected_dual_mono = bool(expected_dual_mono)

    if not _DATASET_ID_RE.fullmatch(dataset_id):
        raise _error("INVALID_DATASET_ID", "profile", "dataset ID is invalid")
    if expected_count is not None and expected_count <= 0:
        raise _error("INVALID_ARGUMENT", "profile", "expected count must be positive")
    if expected_total_frame_count is not None and expected_total_frame_count <= 0:
        raise _error(
            "INVALID_ARGUMENT", "profile", "expected frame count must be positive"
        )
    if (
        expected_sample_rate_hz <= 0
        or expected_channels <= 0
        or expected_sample_width_bits <= 0
        or expected_sample_width_bits % 8 != 0
        or max_audio_member_bytes <= 0
    ):
        raise _error("INVALID_ARGUMENT", "profile", "audio format values are invalid")
    if not asr_inputs:
        raise _error("MISSING_SOURCE", "asr", "at least one ASR source is required")
    if len({source.name for source in asr_inputs}) != len(asr_inputs):
        raise _error("DUPLICATE_SOURCE", "asr", "ASR source names must be unique")
    for source in asr_inputs:
        if not _ASR_NAME_RE.fullmatch(source.name):
            raise _error("INVALID_SOURCE_NAME", "asr", "ASR source name is invalid")
    if profile is not None:
        supplied_names = {source.name for source in asr_inputs}
        required_names = set(profile.asr_sha256)
        if supplied_names != required_names:
            raise _error(
                "MISSING_SOURCE",
                "asr",
                f"missing_count={len(required_names - supplied_names)} "
                f"extra_count={len(supplied_names - required_names)}",
            )

    resolved_summary_path = summary_path or output_path.with_name(
        f"{output_path.name}.meta.json"
    )
    input_paths = [archive_path, metadata_path, *(source.path for source in asr_inputs)]
    _validate_output_paths(
        output_path=output_path,
        summary_path=resolved_summary_path,
        input_paths=input_paths,
    )

    _validate_source_file(archive_path, "audio_archive")
    _validate_source_file(metadata_path, "ground_truth")
    for source in asr_inputs:
        _validate_source_file(source.path, f"asr.{source.name}")

    archive_size = _file_size(archive_path, "audio_archive")
    metadata_size = _file_size(metadata_path, "ground_truth")
    archive_sha256 = _sha256_file(archive_path, "audio_archive")
    metadata_sha256 = _sha256_file(metadata_path, "ground_truth")
    _check_expected_sha256(archive_sha256, expected_archive_sha256, "audio_archive")
    _check_expected_sha256(metadata_sha256, expected_metadata_sha256, "ground_truth")

    expected_asr_sha256 = dict(expected_asr_sha256 or {})
    unknown_fingerprints = sorted(
        set(expected_asr_sha256) - {source.name for source in asr_inputs}
    )
    if unknown_fingerprints:
        raise _error(
            "SOURCE_FINGERPRINT",
            "asr",
            f"unknown_source_count={len(unknown_fingerprints)}",
        )

    asr_fingerprints: dict[str, dict[str, Any]] = {}
    for source in sorted(asr_inputs, key=lambda item: item.name):
        digest = _sha256_file(source.path, f"asr.{source.name}")
        _check_expected_sha256(
            digest, expected_asr_sha256.get(source.name), f"asr.{source.name}"
        )
        byte_size = _file_size(source.path, f"asr.{source.name}")
        asr_fingerprints[source.name] = {
            "sha256": digest,
            "byte_size": byte_size,
        }

    ground_truth = _load_ground_truth(metadata_path)
    if expected_count is not None and len(ground_truth) != expected_count:
        raise _error(
            "EXPECTED_COUNT",
            "ground_truth",
            f"expected={expected_count} actual={len(ground_truth)}",
        )

    asr_records = {
        source.name: _load_asr(source, ground_truth)
        for source in sorted(asr_inputs, key=lambda item: item.name)
    }
    canonical_ids = set(ground_truth)
    for name, records in sorted(asr_records.items()):
        _validate_keyset(canonical_ids, set(records), source=f"asr.{name}")

    audio_records = _load_audio(
        archive_path,
        expected_sample_rate_hz=expected_sample_rate_hz,
        expected_channels=expected_channels,
        expected_sample_width_bits=expected_sample_width_bits,
        expected_dual_mono=expected_dual_mono,
        max_audio_member_bytes=max_audio_member_bytes,
    )
    _validate_keyset(canonical_ids, set(audio_records), source="audio_archive")
    total_frame_count = sum(record.frame_count for record in audio_records.values())
    if (
        expected_total_frame_count is not None
        and total_frame_count != expected_total_frame_count
    ):
        raise _error(
            "EXPECTED_FRAMES",
            "audio_archive",
            f"expected={expected_total_frame_count} actual={total_frame_count}",
        )

    _verify_source_stable(
        archive_path,
        source="audio_archive",
        sha256=archive_sha256,
        byte_size=archive_size,
    )
    _verify_source_stable(
        metadata_path,
        source="ground_truth",
        sha256=metadata_sha256,
        byte_size=metadata_size,
    )
    asr_path_by_name = {source.name: source.path for source in asr_inputs}
    for name, fingerprint in sorted(asr_fingerprints.items()):
        _verify_source_stable(
            asr_path_by_name[name],
            source=f"asr.{name}",
            sha256=fingerprint["sha256"],
            byte_size=fingerprint["byte_size"],
        )

    manifest_payload = b"".join(
        _json_line(
            _record_to_json(
                file_name,
                dataset_id,
                ground_truth[file_name],
                audio_records[file_name],
                asr_records,
            )
        )
        for file_name in sorted(canonical_ids)
    )
    manifest_sha256 = hashlib.sha256(manifest_payload).hexdigest()
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "record_count": len(canonical_ids),
        "total_frame_count": total_frame_count,
        "asr_sources": sorted(asr_records),
        "manifest": {
            "sha256": manifest_sha256,
            "byte_size": len(manifest_payload),
        },
        "source_fingerprints": {
            "audio_archive": {
                "sha256": archive_sha256,
                "byte_size": archive_size,
            },
            "ground_truth": {
                "sha256": metadata_sha256,
                "byte_size": metadata_size,
            },
            "asr": asr_fingerprints,
        },
    }

    _write_manifest_pair(
        output_path=output_path,
        manifest_payload=manifest_payload,
        summary_path=resolved_summary_path,
        summary_payload=_summary_bytes(summary),
    )
    return summary


def _parse_assignment(raw: str, *, kind: str) -> tuple[str, str]:
    name, separator, value = raw.partition("=")
    if not separator or not _ASR_NAME_RE.fullmatch(name) or not value:
        raise _error("INVALID_ARGUMENT", kind, "expected NAME=VALUE")
    return name, value


def _parse_asr_inputs(raw_values: Sequence[str]) -> list[AsrInput]:
    sources: list[AsrInput] = []
    seen: set[str] = set()
    for raw in raw_values:
        name, path = _parse_assignment(raw, kind="asr")
        if name in seen:
            raise _error("DUPLICATE_SOURCE", "asr", "ASR source names must be unique")
        sources.append(AsrInput(name=name, path=Path(path)))
        seen.add(name)
    return sources


def _parse_asr_fingerprints(raw_values: Sequence[str]) -> dict[str, str]:
    fingerprints: dict[str, str] = {}
    for raw in raw_values:
        name, digest = _parse_assignment(raw, kind="asr_fingerprint")
        if name in fingerprints:
            raise _error(
                "DUPLICATE_SOURCE",
                "asr_fingerprint",
                "fingerprint names must be unique",
            )
        fingerprints[name] = _validate_sha256(digest, f"asr.{name}")
    return fingerprints


def _argument_parser() -> argparse.ArgumentParser:
    parser = SafeArgumentParser(
        description="Build a deterministic, private source manifest from one WAV TAR and CSV sources."
    )
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument(
        "--asr",
        action="append",
        required=True,
        metavar="NAME=CSV",
        help="Repeat for each ASR source.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path)
    parser.add_argument(
        "--profile",
        choices=[*sorted(SOURCE_PROFILES), "custom"],
        default=NLP_VOICE_3922_PROFILE.dataset_id,
        help="Pinned known-source profile; use 'custom' only for other datasets.",
    )
    parser.add_argument("--dataset-id")
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--expected-archive-sha256")
    parser.add_argument("--expected-metadata-sha256")
    parser.add_argument(
        "--expected-asr-sha256",
        action="append",
        default=[],
        metavar="NAME=SHA256",
    )
    parser.add_argument("--expected-sample-rate-hz", type=int)
    parser.add_argument("--expected-channels", type=int)
    parser.add_argument("--expected-sample-width-bits", type=int)
    parser.add_argument("--expected-total-frame-count", type=int)
    parser.add_argument(
        "--expect-dual-mono",
        action="store_true",
        default=None,
        help="Require byte-identical left and right PCM channels.",
    )
    parser.add_argument(
        "--max-audio-member-bytes",
        type=int,
        default=DEFAULT_MAX_AUDIO_MEMBER_BYTES,
    )
    parser.add_argument(
        "--allow-output-outside-private",
        action="store_true",
        help="Explicitly permit output outside ./manifests/private.",
    )
    return parser


def _validate_cli_output_location(
    output_path: Path, summary_path: Path | None, *, allow_external: bool
) -> None:
    if allow_external:
        return
    private_root = Path("manifests/private").resolve(strict=False)
    destinations = (
        output_path,
        summary_path or output_path.with_name(f"{output_path.name}.meta.json"),
    )
    try:
        for destination in destinations:
            destination.resolve(strict=False).relative_to(private_root)
    except (OSError, ValueError) as exc:
        raise _error(
            "OUTPUT_PATH",
            "manifest",
            "output must stay under manifests/private unless explicitly allowed",
        ) from exc


def main(argv: Sequence[str] | None = None) -> int:
    parser = _argument_parser()
    try:
        arguments = parser.parse_args(argv)
        _validate_cli_output_location(
            arguments.output,
            arguments.summary,
            allow_external=arguments.allow_output_outside_private,
        )
        summary = build_manifest(
            archive_path=arguments.archive,
            metadata_path=arguments.metadata,
            asr_inputs=_parse_asr_inputs(arguments.asr),
            output_path=arguments.output,
            summary_path=arguments.summary,
            profile=SOURCE_PROFILES.get(arguments.profile),
            dataset_id=arguments.dataset_id,
            expected_count=arguments.expected_count,
            expected_archive_sha256=arguments.expected_archive_sha256,
            expected_metadata_sha256=arguments.expected_metadata_sha256,
            expected_asr_sha256=_parse_asr_fingerprints(arguments.expected_asr_sha256),
            expected_sample_rate_hz=arguments.expected_sample_rate_hz,
            expected_channels=arguments.expected_channels,
            expected_sample_width_bits=arguments.expected_sample_width_bits,
            expected_total_frame_count=arguments.expected_total_frame_count,
            expected_dual_mono=arguments.expect_dual_mono,
            max_audio_member_bytes=arguments.max_audio_member_bytes,
        )
    except IngestError as exc:
        print(f"manifest build failed: {exc}", file=sys.stderr)
        return 2
    except Exception:
        print(
            "manifest build failed: code=INTERNAL_ERROR source=manifest "
            "unexpected processing failure",
            file=sys.stderr,
        )
        return 2
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
