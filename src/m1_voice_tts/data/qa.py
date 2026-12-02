"""Build deterministic private audio/text QA metrics and a review queue."""

from __future__ import annotations

import argparse
from array import array
import difflib
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import statistics
import sys
import tarfile
import tempfile
from typing import Any, Iterable, Mapping, Sequence
import unicodedata
import wave


METRICS_SCHEMA_VERSION = "t03-qa-metrics.v1"
QUEUE_SCHEMA_VERSION = "t03-review-queue.v1"
SUMMARY_SCHEMA_VERSION = "t03-qa-summary.v1"
SOURCE_SCHEMA_VERSION = "t01-source-manifest.v1"
REQUIRED_ASR_SOURCES = frozenset(
    {
        "aws_transcribe",
        "whisper_base",
        "whisper_medium",
        "whisper_large",
    }
)

DEFAULT_SOURCE_MANIFEST = Path("manifests/private/t01-source-manifest.jsonl")
DEFAULT_METRICS_OUTPUT = Path("manifests/private/t03-qa-metrics.jsonl")
DEFAULT_QUEUE_OUTPUT = Path("manifests/private/t03-review-queue.jsonl")

SHORTFALL_MIN_CHARS = 2
SHORTFALL_MIN_BASIS_POINTS = 1_000
BOUNDARY_MIN_MISSING_CHARS = 2
SILENCE_FRAME_MS = 10
SILENCE_THRESHOLD_MILLIDBFS = -40_000
LONG_SILENCE_MS = 250
DURATION_OUTLIER_Z_MILLI = 3_500
QUIET_RMS_MILLIDBFS = -35_000
NEAR_CLIP_ABS = 32_736
NEAR_CLIP_RATIO_PPM = 100
NEAR_CLIP_RUN = 3

_FILE_NAME_RE = re.compile(r"^[0-9a-f]{32}\.wav$")
_DATASET_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SOURCE_RECORD_KEYS = {
    "schema_version",
    "dataset_id",
    "file_name",
    "utterance_id",
    "audio",
    "text",
    "asr",
}
_SOURCE_AUDIO_KEYS = {
    "byte_size",
    "sha256",
    "sample_rate_hz",
    "channels",
    "sample_width_bits",
    "frame_count",
    "dual_mono",
}
_SOURCE_TEXT_KEYS = {"ground_truth", "raw_char_count"}
_SOURCE_ASR_RECORD_KEYS = {"transcript", "legacy_cer"}


class QaError(ValueError):
    """A path- and transcript-free QA validation failure."""


class SafeArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        del message
        raise _error("INVALID_ARGUMENT", "cli", "argument parsing failed")


def _error(code: str, source: str, detail: str) -> QaError:
    return QaError(f"code={code} source={source} {detail}")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path, source: str) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise _error("SOURCE_UNREADABLE", source, "cannot read source") from exc
    return digest.hexdigest()


def _file_size(path: Path, source: str) -> int:
    try:
        return path.stat().st_size
    except OSError as exc:
        raise _error("SOURCE_UNREADABLE", source, "cannot inspect source") from exc


def _verify_source_stable(
    path: Path, *, source: str, byte_size: int, sha256: str
) -> None:
    if _file_size(path, source) != byte_size or _sha256_file(path, source) != sha256:
        raise _error("SOURCE_CHANGED", source, "source changed while read")


def _validate_source_file(path: Path, source: str) -> None:
    try:
        valid = path.is_file() and not path.is_symlink()
    except OSError as exc:
        raise _error("SOURCE_UNREADABLE", source, "cannot inspect source") from exc
    if not valid:
        raise _error("SOURCE_UNREADABLE", source, "source is not a regular file")


def _load_summary(path: Path) -> dict[str, Any]:
    _validate_source_file(path, "source_summary")
    try:
        payload = path.read_bytes()
        value = json.loads(payload.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise _error("INVALID_SUMMARY", "source_summary", "summary is invalid") from exc
    if not isinstance(value, dict):
        raise _error("INVALID_SUMMARY", "source_summary", "summary must be an object")
    return value


def _require_int(value: Any, source: str, field: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise _error("INVALID_MANIFEST", source, f"field={field}")
    return value


def _require_string(value: Any, source: str, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise _error("INVALID_MANIFEST", source, f"field={field}")
    return value


def _load_source_manifest(
    path: Path, summary: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], bytes, str]:
    _validate_source_file(path, "source_manifest")
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise _error("SOURCE_UNREADABLE", "source_manifest", "cannot read source") from exc
    manifest_meta = summary.get("manifest")
    if not isinstance(manifest_meta, dict):
        raise _error("INVALID_SUMMARY", "source_summary", "manifest metadata missing")
    expected_size = _require_int(
        manifest_meta.get("byte_size"), "source_summary", "manifest.byte_size", minimum=1
    )
    expected_sha = _require_string(
        manifest_meta.get("sha256"), "source_summary", "manifest.sha256"
    )
    actual_sha = _sha256_bytes(payload)
    if (
        len(payload) != expected_size
        or not _SHA256_RE.fullmatch(expected_sha)
        or actual_sha != expected_sha
    ):
        raise _error("SOURCE_FINGERPRINT", "source_manifest", "summary mismatch")
    dataset_id = _require_string(
        summary.get("dataset_id"), "source_summary", "dataset_id"
    )
    if not _DATASET_ID_RE.fullmatch(dataset_id):
        raise _error("INVALID_SUMMARY", "source_summary", "dataset ID is invalid")

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    try:
        text = payload.decode("utf-8")
        if payload and not text.endswith("\n"):
            raise _error("INVALID_MANIFEST", "source_manifest", "final newline missing")
        for line_number, line in enumerate(text.splitlines(), start=1):
            value = json.loads(line)
            if not isinstance(value, dict):
                raise _error(
                    "INVALID_MANIFEST", "source_manifest", f"line={line_number}"
                )
            if set(value) != _SOURCE_RECORD_KEYS:
                raise _error(
                    "INVALID_MANIFEST", "source_manifest", f"line={line_number}"
                )
            if value.get("schema_version") != SOURCE_SCHEMA_VERSION:
                raise _error(
                    "INVALID_MANIFEST", "source_manifest", f"line={line_number}"
                )
            if value.get("dataset_id") != dataset_id:
                raise _error(
                    "INVALID_MANIFEST", "source_manifest", f"line={line_number}"
                )
            file_name = value.get("file_name")
            if not isinstance(file_name, str) or not _FILE_NAME_RE.fullmatch(file_name):
                raise _error(
                    "INVALID_MANIFEST", "source_manifest", f"line={line_number}"
                )
            if file_name in seen:
                raise _error("DUPLICATE_ID", "source_manifest", f"line={line_number}")
            if value.get("utterance_id") != file_name[:-4]:
                raise _error(
                    "INVALID_MANIFEST", "source_manifest", f"line={line_number}"
                )
            audio = value.get("audio")
            text_record = value.get("text")
            asr = value.get("asr")
            if (
                not isinstance(audio, dict)
                or set(audio) != _SOURCE_AUDIO_KEYS
                or not isinstance(text_record, dict)
                or set(text_record) != _SOURCE_TEXT_KEYS
                or not isinstance(asr, dict)
                or set(asr) != REQUIRED_ASR_SOURCES
            ):
                raise _error(
                    "INVALID_MANIFEST", "source_manifest", f"line={line_number}"
                )
            ground_truth = text_record.get("ground_truth")
            raw_char_count = text_record.get("raw_char_count")
            if (
                not isinstance(ground_truth, str)
                or not ground_truth
                or isinstance(raw_char_count, bool)
                or not isinstance(raw_char_count, int)
                or raw_char_count != len(ground_truth)
            ):
                raise _error(
                    "INVALID_MANIFEST", "source_manifest", f"line={line_number}"
                )
            for asr_name, asr_record in asr.items():
                if (
                    not isinstance(asr_name, str)
                    or not isinstance(asr_record, dict)
                    or set(asr_record) != _SOURCE_ASR_RECORD_KEYS
                ):
                    raise _error(
                        "INVALID_MANIFEST", "source_manifest", f"line={line_number}"
                    )
                transcript = asr_record.get("transcript")
                legacy_cer = asr_record.get("legacy_cer")
                if (
                    not isinstance(transcript, str)
                    or not transcript
                    or isinstance(legacy_cer, bool)
                    or not isinstance(legacy_cer, (int, float))
                    or not math.isfinite(legacy_cer)
                    or legacy_cer < 0
                    or legacy_cer > 1
                ):
                    raise _error(
                        "INVALID_MANIFEST", "source_manifest", f"line={line_number}"
                    )
            for field, expected in (
                ("sample_rate_hz", 44_100),
                ("channels", 2),
                ("sample_width_bits", 16),
            ):
                if audio.get(field) != expected:
                    raise _error(
                        "INVALID_MANIFEST", "source_manifest", f"line={line_number}"
                    )
            if audio.get("dual_mono") is not True:
                raise _error(
                    "INVALID_MANIFEST", "source_manifest", f"line={line_number}"
                )
            _require_int(audio.get("byte_size"), "source_manifest", "audio.byte_size", minimum=1)
            _require_int(audio.get("frame_count"), "source_manifest", "audio.frame_count", minimum=1)
            audio_sha = _require_string(
                audio.get("sha256"), "source_manifest", "audio.sha256"
            )
            if not _SHA256_RE.fullmatch(audio_sha):
                raise _error(
                    "INVALID_MANIFEST", "source_manifest", f"line={line_number}"
                )
            seen.add(file_name)
            records.append(value)
    except QaError:
        raise
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise _error("INVALID_MANIFEST", "source_manifest", "manifest is invalid") from exc

    if [record["file_name"] for record in records] != sorted(seen):
        raise _error("INVALID_MANIFEST", "source_manifest", "records are not sorted")
    expected_count = _require_int(
        summary.get("record_count"), "source_summary", "record_count", minimum=1
    )
    if len(records) != expected_count:
        raise _error("EXPECTED_COUNT", "source_manifest", "record count mismatch")
    return records, payload, actual_sha


def normalize_for_length(value: str) -> str:
    """NFKC/casefold text, retaining Unicode letters and numbers only."""

    return "".join(
        character
        for character in unicodedata.normalize("NFKC", value).casefold()
        if character.isalnum()
    )


def _signed_ratio_basis_points(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        return 0
    sign = -1 if numerator < 0 else 1
    return sign * ((abs(numerator) * 10_000 + denominator // 2) // denominator)


def _common_prefix_length(left: str, right: str) -> int:
    length = 0
    for left_character, right_character in zip(left, right):
        if left_character != right_character:
            break
        length += 1
    return length


def _common_suffix_length(left: str, right: str) -> int:
    length = 0
    for left_character, right_character in zip(reversed(left), reversed(right)):
        if left_character != right_character:
            break
        length += 1
    return length


def alignment_evidence(ground_truth: str, transcript: str) -> dict[str, int]:
    """Return stable boundary evidence from a character sequence alignment."""

    matcher = difflib.SequenceMatcher(
        isjunk=None, a=ground_truth, b=transcript, autojunk=False
    )
    blocks = [block for block in matcher.get_matching_blocks() if block.size > 0]
    matched = sum(block.size for block in blocks)
    prefix_omission = 0
    suffix_omission = 0
    if blocks:
        first = blocks[0]
        last = blocks[-1]
        if first.b == 0:
            prefix_omission = first.a
        if last.b + last.size == len(transcript):
            suffix_omission = len(ground_truth) - (last.a + last.size)
    return {
        "matched_char_count": matched,
        "match_coverage_basis_points": _signed_ratio_basis_points(
            matched, len(ground_truth)
        ),
        "strict_prefix_match_char_count": _common_prefix_length(
            ground_truth, transcript
        ),
        "strict_suffix_match_char_count": _common_suffix_length(
            ground_truth, transcript
        ),
        "aligned_prefix_omission_char_count": prefix_omission,
        "aligned_suffix_omission_char_count": suffix_omission,
    }


def _asr_family(name: str) -> str:
    return "whisper" if name.startswith("whisper_") else name.split("_", 1)[0]


def _text_metrics(record: Mapping[str, Any]) -> dict[str, Any]:
    ground_truth_raw = record["text"]["ground_truth"]
    ground_truth = normalize_for_length(ground_truth_raw)
    if not ground_truth:
        raise _error("INVALID_TEXT", "source_manifest", "normalized text is empty")
    per_asr: dict[str, dict[str, Any]] = {}
    shortfall_sources: list[str] = []
    prefix_sources: list[str] = []
    suffix_sources: list[str] = []
    digit_mismatch_sources: list[str] = []
    truth_has_digit = any(character.isdigit() for character in ground_truth_raw)
    for name, asr_record in sorted(record["asr"].items()):
        transcript_raw = asr_record["transcript"]
        transcript = normalize_for_length(transcript_raw)
        ground_count = len(ground_truth)
        transcript_count = len(transcript)
        delta = ground_count - transcript_count
        passes_shortfall = (
            delta >= SHORTFALL_MIN_CHARS
            and delta * 10_000 >= ground_count * SHORTFALL_MIN_BASIS_POINTS
        )
        alignment = alignment_evidence(ground_truth, transcript)
        prefix_omission = alignment["aligned_prefix_omission_char_count"]
        suffix_omission = alignment["aligned_suffix_omission_char_count"]
        digit_mismatch = truth_has_digit != any(
            character.isdigit() for character in transcript_raw
        )
        if passes_shortfall:
            shortfall_sources.append(name)
        if prefix_omission >= BOUNDARY_MIN_MISSING_CHARS:
            prefix_sources.append(name)
        if suffix_omission >= BOUNDARY_MIN_MISSING_CHARS:
            suffix_sources.append(name)
        if digit_mismatch:
            digit_mismatch_sources.append(name)
        per_asr[name] = {
            "family": _asr_family(name),
            "normalized_char_count": transcript_count,
            "char_count_delta": delta,
            "shortfall_basis_points": _signed_ratio_basis_points(
                delta, ground_count
            ),
            "passes_shortfall_gate": passes_shortfall,
            "digit_presence_mismatch": digit_mismatch,
            "alignment": alignment,
        }

    def has_cross_family(names: Iterable[str]) -> bool:
        return len({_asr_family(name) for name in names}) >= 2

    return {
        "normalization": "NFKC_casefold_keep_alnum_v1",
        "ground_truth_normalized_char_count": len(ground_truth),
        "asr": per_asr,
        "consensus": {
            "shortfall_source_count": len(shortfall_sources),
            "shortfall_sources": shortfall_sources,
            "cross_family_shortfall": has_cross_family(shortfall_sources),
            "prefix_omission_source_count": len(prefix_sources),
            "prefix_omission_sources": prefix_sources,
            "cross_family_prefix_omission": has_cross_family(prefix_sources),
            "suffix_omission_source_count": len(suffix_sources),
            "suffix_omission_sources": suffix_sources,
            "cross_family_suffix_omission": has_cross_family(suffix_sources),
            "digit_presence_mismatch_source_count": len(digit_mismatch_sources),
            "digit_presence_mismatch_sources": digit_mismatch_sources,
        },
    }


def _canonical_tar_name(member_name: str, member_index: int) -> str:
    if "\\" in member_name:
        raise _error("UNSAFE_TAR_MEMBER", "audio_archive", f"member={member_index}")
    path = PurePosixPath(member_name)
    if path.is_absolute() or ".." in path.parts:
        raise _error("UNSAFE_TAR_MEMBER", "audio_archive", f"member={member_index}")
    parts = tuple(part for part in path.parts if part != ".")
    if len(parts) != 1 or not _FILE_NAME_RE.fullmatch(parts[0]):
        raise _error("UNSAFE_TAR_MEMBER", "audio_archive", f"member={member_index}")
    if member_name not in {parts[0], f"./{parts[0]}"}:
        raise _error("UNSAFE_TAR_MEMBER", "audio_archive", f"member={member_index}")
    return parts[0]


def _dbfs_milli(amplitude: float) -> int | None:
    if amplitude <= 0.0:
        return None
    return round(20_000.0 * math.log10(amplitude / 32_768.0))


def _is_silent_window(samples: Sequence[int]) -> bool:
    if not samples:
        return True
    mean_square_floor = sum(sample * sample for sample in samples) // len(samples)
    rms_floor = math.isqrt(mean_square_floor)
    return rms_floor <= 327


def _audio_metrics(
    payload: bytes, *, file_name: str, expected: Mapping[str, Any]
) -> dict[str, Any]:
    if len(payload) != expected["byte_size"] or _sha256_bytes(payload) != expected["sha256"]:
        raise _error("SOURCE_FINGERPRINT", "audio_archive", f"file_name={file_name}")
    if (
        len(payload) < 12
        or payload[:4] != b"RIFF"
        or payload[8:12] != b"WAVE"
        or int.from_bytes(payload[4:8], "little") + 8 != len(payload)
    ):
        raise _error("INVALID_WAV", "audio_archive", f"file_name={file_name}")
    try:
        with wave.open(io.BytesIO(payload), "rb") as wav_file:
            if wav_file.getcomptype() != "NONE":
                raise _error("INVALID_WAV", "audio_archive", f"file_name={file_name}")
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            frame_count = wav_file.getnframes()
            frames = wav_file.readframes(frame_count + 1)
    except QaError:
        raise
    except (EOFError, wave.Error, ValueError, RuntimeError, OverflowError) as exc:
        raise _error("INVALID_WAV", "audio_archive", f"file_name={file_name}") from exc
    if (
        channels != 2
        or sample_width != 2
        or sample_rate != 44_100
        or frame_count != expected["frame_count"]
        or len(frames) != frame_count * channels * sample_width
    ):
        raise _error("INVALID_WAV_FORMAT", "audio_archive", f"file_name={file_name}")
    samples = array("h")
    samples.frombytes(frames)
    if sys.byteorder != "little":
        samples.byteswap()
    left = samples[0::2]
    right = samples[1::2]
    if left != right:
        raise _error("INVALID_WAV_CHANNELS", "audio_archive", f"file_name={file_name}")

    window_samples = sample_rate * SILENCE_FRAME_MS // 1_000
    silent_windows = [
        _is_silent_window(left[start : start + window_samples])
        for start in range(0, len(left), window_samples)
    ]
    leading_count = 0
    for silent in silent_windows:
        if not silent:
            break
        leading_count += 1
    trailing_count = 0
    for silent in reversed(silent_windows):
        if not silent:
            break
        trailing_count += 1

    sum_squares = sum(sample * sample for sample in left)
    rms = math.sqrt(sum_squares / len(left)) if left else 0.0
    peak = max((abs(sample) for sample in left), default=0)
    exact_clip_count = sum(1 for sample in left if abs(sample) >= 32_767)
    near_clip_count = 0
    near_clip_max_run = 0
    current_run = 0
    for sample in left:
        if abs(sample) >= NEAR_CLIP_ABS:
            near_clip_count += 1
            current_run += 1
            near_clip_max_run = max(near_clip_max_run, current_run)
        else:
            current_run = 0
    near_clip_ratio_ppm = (
        (near_clip_count * 1_000_000 + len(left) // 2) // len(left) if left else 0
    )
    return {
        "sample_rate_hz": sample_rate,
        "frame_count": frame_count,
        "duration_ms": (frame_count * 1_000 + sample_rate // 2) // sample_rate,
        "energy_boundary": {
            "frame_ms": SILENCE_FRAME_MS,
            "threshold_millidbfs": SILENCE_THRESHOLD_MILLIDBFS,
            "leading_silence_ms": leading_count * SILENCE_FRAME_MS,
            "trailing_silence_ms": trailing_count * SILENCE_FRAME_MS,
        },
        "level": {
            "metric": "unweighted_pcm_rms_proxy",
            "rms_millidbfs": _dbfs_milli(rms),
            "peak_millidbfs": _dbfs_milli(float(peak)),
        },
        "clipping": {
            "exact_full_scale_sample_count": exact_clip_count,
            "near_full_scale_abs_threshold": NEAR_CLIP_ABS,
            "near_full_scale_sample_count": near_clip_count,
            "near_full_scale_ratio_ppm": near_clip_ratio_ppm,
            "near_full_scale_max_run_samples": near_clip_max_run,
        },
    }


def _duration_model(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    xs = [record["text_metrics"]["ground_truth_normalized_char_count"] for record in records]
    ys = [record["audio_metrics"]["duration_ms"] for record in records]
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(ys)
    denominator = sum((value - mean_x) ** 2 for value in xs)
    slope = (
        sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denominator
        if denominator
        else 0.0
    )
    intercept = mean_y - slope * mean_x
    residuals = [y - (intercept + slope * x) for x, y in zip(xs, ys)]
    median_residual = statistics.median(residuals)
    mad = statistics.median(abs(value - median_residual) for value in residuals)
    scaled_mad = mad * 1.4826
    for record, residual in zip(records, residuals):
        z_milli = round((residual - median_residual) * 1_000 / scaled_mad) if scaled_mad else 0
        record["duration_model"] = {
            "residual_ms": round(residual),
            "robust_z_milli": z_milli,
        }
    return {
        "method": "ols_duration_ms_by_normalized_char_count_with_scaled_mad_v1",
        "intercept_ms": round(intercept, 6),
        "slope_ms_per_char": round(slope, 6),
        "median_residual_ms": round(median_residual, 6),
        "scaled_mad_ms": round(scaled_mad, 6),
    }


def _review_decision(record: Mapping[str, Any]) -> tuple[list[str], int | None]:
    text = record["text_metrics"]
    consensus = text["consensus"]
    audio = record["audio_metrics"]
    reasons: list[str] = []
    if consensus["cross_family_shortfall"]:
        reasons.append("cross_family_text_shortfall")
    elif consensus["shortfall_source_count"] >= 2:
        reasons.append("multi_asr_text_shortfall")
    if consensus["cross_family_prefix_omission"]:
        reasons.append("cross_family_prefix_omission")
    elif consensus["prefix_omission_source_count"] >= 2:
        reasons.append("multi_asr_prefix_omission")
    if consensus["cross_family_suffix_omission"]:
        reasons.append("cross_family_suffix_omission")
    elif consensus["suffix_omission_source_count"] >= 2:
        reasons.append("multi_asr_suffix_omission")
    if consensus["digit_presence_mismatch_source_count"]:
        reasons.append("digit_presence_mismatch")
    boundary = audio["energy_boundary"]
    if boundary["leading_silence_ms"] > LONG_SILENCE_MS:
        reasons.append("long_leading_silence")
    if boundary["trailing_silence_ms"] > LONG_SILENCE_MS:
        reasons.append("long_trailing_silence")
    level = audio["level"]
    if level["rms_millidbfs"] is None:
        reasons.append("no_signal")
    elif level["rms_millidbfs"] <= QUIET_RMS_MILLIDBFS:
        reasons.append("quiet_rms_proxy")
    clipping = audio["clipping"]
    if (
        clipping["near_full_scale_ratio_ppm"] >= NEAR_CLIP_RATIO_PPM
        or clipping["near_full_scale_max_run_samples"] >= NEAR_CLIP_RUN
    ):
        reasons.append("near_full_scale_plateau")
    if abs(record["duration_model"]["robust_z_milli"]) > DURATION_OUTLIER_Z_MILLI:
        reasons.append("duration_outlier")

    cross_family_boundary = (
        consensus["cross_family_prefix_omission"]
        or consensus["cross_family_suffix_omission"]
    )
    strong_same_family_boundary = (
        not cross_family_boundary
        and max(
            consensus["prefix_omission_source_count"],
            consensus["suffix_omission_source_count"],
        )
        >= 3
    )
    if consensus["cross_family_shortfall"] and cross_family_boundary:
        priority = 1
    elif any(
        reason
        in {
            "cross_family_text_shortfall",
            "multi_asr_text_shortfall",
            "cross_family_prefix_omission",
            "cross_family_suffix_omission",
            "no_signal",
            "near_full_scale_plateau",
        }
        for reason in reasons
    ) or strong_same_family_boundary:
        priority = 2
    elif reasons:
        priority = 3
    else:
        audit_bucket = int(record["utterance_id"][:8], 16) % 100
        if audit_bucket == 0:
            reasons.append("deterministic_clean_audit_sample")
            priority = 4
        else:
            priority = None
    return sorted(reasons), priority


def _classify(record: dict[str, Any]) -> tuple[list[str], int | None]:
    reasons, priority = _review_decision(record)
    record["review"] = {
        "priority_class": priority,
        "reasons": reasons,
        "auto_drop_eligible": False,
    }
    return reasons, priority


def _review_rank_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    evidence = record["evidence"]
    consensus_counts = (
        evidence["shortfall_source_count"],
        evidence["prefix_omission_source_count"],
        evidence["suffix_omission_source_count"],
    )
    cross_family_signal_count = sum(
        bool(evidence[field])
        for field in (
            "cross_family_shortfall",
            "cross_family_prefix_omission",
            "cross_family_suffix_omission",
        )
    )
    return (
        record["priority_class"],
        -max(consensus_counts),
        -sum(consensus_counts),
        -cross_family_signal_count,
        -evidence["shortfall_source_count"],
        -max(
            evidence["leading_silence_ms"],
            evidence["trailing_silence_ms"],
        ),
        -abs(evidence["duration_robust_z_milli"]),
        record["utterance_id"],
    )


def _queue_record(record: Mapping[str, Any]) -> dict[str, Any]:
    consensus = record["text_metrics"]["consensus"]
    boundary = record["audio_metrics"]["energy_boundary"]
    return {
        "schema_version": QUEUE_SCHEMA_VERSION,
        "dataset_id": record["dataset_id"],
        "file_name": record["file_name"],
        "utterance_id": record["utterance_id"],
        "priority_class": record["review"]["priority_class"],
        "reasons": record["review"]["reasons"],
        "evidence": {
            "shortfall_source_count": consensus["shortfall_source_count"],
            "cross_family_shortfall": consensus["cross_family_shortfall"],
            "prefix_omission_source_count": consensus[
                "prefix_omission_source_count"
            ],
            "cross_family_prefix_omission": consensus[
                "cross_family_prefix_omission"
            ],
            "suffix_omission_source_count": consensus[
                "suffix_omission_source_count"
            ],
            "cross_family_suffix_omission": consensus[
                "cross_family_suffix_omission"
            ],
            "digit_presence_mismatch_source_count": consensus[
                "digit_presence_mismatch_source_count"
            ],
            "leading_silence_ms": boundary["leading_silence_ms"],
            "trailing_silence_ms": boundary["trailing_silence_ms"],
            "duration_robust_z_milli": record["duration_model"]["robust_z_milli"],
            "rms_millidbfs": record["audio_metrics"]["level"]["rms_millidbfs"],
            "near_full_scale_ratio_ppm": record["audio_metrics"]["clipping"][
                "near_full_scale_ratio_ppm"
            ],
        },
        "auto_drop_eligible": False,
    }


def _policy() -> dict[str, Any]:
    return {
        "normalization": "NFKC_casefold_keep_alnum_v1",
        "shortfall_min_chars": SHORTFALL_MIN_CHARS,
        "shortfall_min_basis_points": SHORTFALL_MIN_BASIS_POINTS,
        "boundary_min_missing_chars": BOUNDARY_MIN_MISSING_CHARS,
        "energy_silence_frame_ms": SILENCE_FRAME_MS,
        "energy_silence_threshold_millidbfs": SILENCE_THRESHOLD_MILLIDBFS,
        "long_silence_strictly_greater_than_ms": LONG_SILENCE_MS,
        "duration_outlier_abs_z_milli_strictly_greater_than": DURATION_OUTLIER_Z_MILLI,
        "strong_same_family_boundary_source_count": 3,
        "priority_policy": "evidence_strength_v2",
        "queue_ranking": (
            "priority_then_max_consensus_then_total_consensus_then_family_diversity_v1"
        ),
        "auto_drop": False,
    }


def _capabilities() -> dict[str, bool]:
    return {
        "energy_boundary": True,
        "rms_level_proxy": True,
        "vad": False,
        "forced_alignment": False,
    }


def _expected_consensus(record: Mapping[str, Any]) -> dict[str, Any]:
    per_asr = record["text_metrics"]["asr"]
    if set(per_asr) != REQUIRED_ASR_SOURCES:
        raise _error(
            "INVALID_QA_SEMANTICS", "qa_outputs", "ASR keyset mismatch"
        )
    expected_families = {
        "aws_transcribe": "aws",
        "whisper_base": "whisper",
        "whisper_medium": "whisper",
        "whisper_large": "whisper",
    }
    if any(
        per_asr[name].get("family") != expected_family
        for name, expected_family in expected_families.items()
    ):
        raise _error(
            "INVALID_QA_SEMANTICS", "qa_outputs", "ASR family mismatch"
        )

    def selected(predicate: Any) -> list[str]:
        return [
            name for name, metrics in sorted(per_asr.items()) if predicate(metrics)
        ]

    shortfall = selected(lambda metrics: metrics["passes_shortfall_gate"])
    prefix = selected(
        lambda metrics: metrics["alignment"][
            "aligned_prefix_omission_char_count"
        ]
        >= BOUNDARY_MIN_MISSING_CHARS
    )
    suffix = selected(
        lambda metrics: metrics["alignment"][
            "aligned_suffix_omission_char_count"
        ]
        >= BOUNDARY_MIN_MISSING_CHARS
    )
    digit = selected(lambda metrics: metrics["digit_presence_mismatch"])

    def cross_family(names: Sequence[str]) -> bool:
        return len({per_asr[name]["family"] for name in names}) >= 2

    return {
        "shortfall_source_count": len(shortfall),
        "shortfall_sources": shortfall,
        "cross_family_shortfall": cross_family(shortfall),
        "prefix_omission_source_count": len(prefix),
        "prefix_omission_sources": prefix,
        "cross_family_prefix_omission": cross_family(prefix),
        "suffix_omission_source_count": len(suffix),
        "suffix_omission_sources": suffix,
        "cross_family_suffix_omission": cross_family(suffix),
        "digit_presence_mismatch_source_count": len(digit),
        "digit_presence_mismatch_sources": digit,
    }


def validate_qa_semantics(
    metrics_records: Sequence[Mapping[str, Any]],
    queue_records: Sequence[Mapping[str, Any]],
    *,
    summary: Mapping[str, Any] | None = None,
    metrics_payload: bytes | None = None,
    queue_payload: bytes | None = None,
) -> None:
    """Validate cross-field and cross-artifact contracts without raw text."""

    try:
        file_names = [record["file_name"] for record in metrics_records]
        if not metrics_records or file_names != sorted(set(file_names)):
            raise _error(
                "INVALID_QA_SEMANTICS", "qa_outputs", "metrics keyset invalid"
            )
        utterance_ids = [record["utterance_id"] for record in metrics_records]
        if len(set(utterance_ids)) != len(utterance_ids) or any(
            file_name != f"{utterance_id}.wav"
            for file_name, utterance_id in zip(file_names, utterance_ids, strict=True)
        ):
            raise _error(
                "INVALID_QA_SEMANTICS", "qa_outputs", "metrics identity mismatch"
            )
        dataset_ids = {record["dataset_id"] for record in metrics_records}
        if len(dataset_ids) != 1:
            raise _error(
                "INVALID_QA_SEMANTICS", "qa_outputs", "dataset mismatch"
            )
        reason_counts: dict[str, int] = {}
        priority_counts: dict[str, int] = {}
        expected_queue: list[dict[str, Any]] = []
        for record in metrics_records:
            if record["text_metrics"]["consensus"] != _expected_consensus(record):
                raise _error(
                    "INVALID_QA_SEMANTICS",
                    "qa_outputs",
                    "consensus mismatch",
                )
            reasons, priority = _review_decision(record)
            expected_review = {
                "priority_class": priority,
                "reasons": reasons,
                "auto_drop_eligible": False,
            }
            if record["review"] != expected_review:
                raise _error(
                    "INVALID_QA_SEMANTICS", "qa_outputs", "review mismatch"
                )
            for reason in reasons:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
            if priority is not None:
                priority_key = str(priority)
                priority_counts[priority_key] = (
                    priority_counts.get(priority_key, 0) + 1
                )
                expected_queue.append(_queue_record(record))
        expected_queue.sort(key=_review_rank_key)
        if list(queue_records) != expected_queue:
            raise _error(
                "INVALID_QA_SEMANTICS", "qa_outputs", "review queue mismatch"
            )
        if summary is not None:
            if (
                summary.get("dataset_id") != next(iter(dataset_ids))
                or summary.get("record_count") != len(metrics_records)
                or summary.get("queue_record_count") != len(queue_records)
                or summary.get("capabilities") != _capabilities()
                or summary.get("policy") != _policy()
                or summary.get("policy_sha256")
                != _sha256_bytes(_json_line(_policy()))
                or summary.get("reason_counts")
                != dict(sorted(reason_counts.items()))
                or summary.get("priority_counts")
                != dict(sorted(priority_counts.items()))
            ):
                raise _error(
                    "INVALID_QA_SEMANTICS", "qa_outputs", "summary mismatch"
                )
            if metrics_payload is not None and summary.get("metrics") != {
                "byte_size": len(metrics_payload),
                "sha256": _sha256_bytes(metrics_payload),
            }:
                raise _error(
                    "INVALID_QA_SEMANTICS",
                    "qa_outputs",
                    "metrics fingerprint mismatch",
                )
            if queue_payload is not None and summary.get("review_queue") != {
                "byte_size": len(queue_payload),
                "sha256": _sha256_bytes(queue_payload),
            }:
                raise _error(
                    "INVALID_QA_SEMANTICS",
                    "qa_outputs",
                    "queue fingerprint mismatch",
                )
    except QaError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise _error(
            "INVALID_QA_SEMANTICS", "qa_outputs", "malformed semantic input"
        ) from exc


def _json_line(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _pretty_json(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _stage_file(path: Path, payload: bytes) -> str:
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(path.parent, 0o700)
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        try:
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "wb") as handle:
                descriptor = -1
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            return temporary
        except BaseException:
            if descriptor >= 0:
                os.close(descriptor)
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise
    except OSError as exc:
        raise _error("OUTPUT_WRITE", "qa_outputs", "cannot stage output") from exc


def _publish_outputs(outputs: Sequence[tuple[Path, bytes]]) -> None:
    """Publish payloads in order; the final entry is the commit marker."""

    staged: list[tuple[Path, str, bytes]] = []
    try:
        for path, payload in outputs:
            staged.append((path, _stage_file(path, payload), payload))
        for path, temporary, payload in staged:
            os.replace(temporary, path)
            if (
                _file_size(path, "qa_outputs") != len(payload)
                or _sha256_file(path, "qa_outputs") != _sha256_bytes(payload)
            ):
                raise _error(
                    "OUTPUT_WRITE", "qa_outputs", "published output mismatch"
                )
    except QaError:
        raise
    except OSError as exc:
        raise _error("OUTPUT_WRITE", "qa_outputs", "cannot publish output") from exc
    finally:
        for _, temporary, _ in staged:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def _is_private_output(path: Path) -> bool:
    parts = path.resolve(strict=False).parts
    return any(
        parts[index : index + 2] == ("manifests", "private")
        for index in range(len(parts) - 1)
    )


def _validate_outputs(
    outputs: Sequence[Path], inputs: Sequence[Path], *, allow_outside_private: bool
) -> None:
    resolved = [path.resolve(strict=False) for path in outputs]
    if len(resolved) != len(set(resolved)):
        raise _error("OUTPUT_PATH", "qa_outputs", "output paths collide")
    input_resolved = {path.resolve(strict=False) for path in inputs}
    if any(path in input_resolved for path in resolved):
        raise _error("OUTPUT_PATH", "qa_outputs", "output collides with input")
    if not allow_outside_private and any(not _is_private_output(path) for path in outputs):
        raise _error("OUTPUT_PATH", "qa_outputs", "private output directory required")
    for path in outputs:
        try:
            if path.is_symlink() or (path.exists() and not path.is_file()):
                raise _error("OUTPUT_PATH", "qa_outputs", "regular output required")
        except OSError as exc:
            raise _error("OUTPUT_PATH", "qa_outputs", "cannot inspect output") from exc


def build_qa(
    *,
    archive_path: Path,
    source_manifest_path: Path,
    source_summary_path: Path,
    metrics_output_path: Path,
    queue_output_path: Path,
    summary_output_path: Path | None = None,
    allow_output_outside_private: bool = False,
) -> dict[str, Any]:
    """Build QA outputs and publish the summary last as the commit marker."""

    resolved_summary_output = summary_output_path or metrics_output_path.with_name(
        f"{metrics_output_path.name}.meta.json"
    )
    inputs = [archive_path, source_manifest_path, source_summary_path]
    outputs = [metrics_output_path, queue_output_path, resolved_summary_output]
    for path, source in zip(inputs, ("audio_archive", "source_manifest", "source_summary")):
        _validate_source_file(path, source)
    _validate_outputs(outputs, inputs, allow_outside_private=allow_output_outside_private)

    source_summary_size = _file_size(source_summary_path, "source_summary")
    source_summary_sha = _sha256_file(source_summary_path, "source_summary")
    source_summary = _load_summary(source_summary_path)
    if source_summary.get("schema_version") != SOURCE_SCHEMA_VERSION:
        raise _error("INVALID_SUMMARY", "source_summary", "schema mismatch")
    source_records, source_payload, source_manifest_sha = _load_source_manifest(
        source_manifest_path, source_summary
    )
    source_by_name = {record["file_name"]: record for record in source_records}
    fingerprints = source_summary.get("source_fingerprints")
    archive_fingerprint = fingerprints.get("audio_archive") if isinstance(fingerprints, dict) else None
    if not isinstance(archive_fingerprint, dict):
        raise _error("INVALID_SUMMARY", "source_summary", "archive fingerprint missing")
    expected_archive_size = _require_int(
        archive_fingerprint.get("byte_size"), "source_summary", "archive.byte_size", minimum=1
    )
    expected_archive_sha = _require_string(
        archive_fingerprint.get("sha256"), "source_summary", "archive.sha256"
    )
    if not _SHA256_RE.fullmatch(expected_archive_sha):
        raise _error("INVALID_SUMMARY", "source_summary", "archive fingerprint invalid")
    if (
        _file_size(archive_path, "audio_archive") != expected_archive_size
        or _sha256_file(archive_path, "audio_archive") != expected_archive_sha
    ):
        raise _error("SOURCE_FINGERPRINT", "audio_archive", "summary mismatch")

    work_records: list[dict[str, Any]] = []
    seen: set[str] = set()
    try:
        with tarfile.open(archive_path, mode="r:*") as archive:
            for member_index, member in enumerate(archive, start=1):
                if not member.isfile() or member.size <= 0 or member.size > 32 * 1024 * 1024:
                    raise _error(
                        "UNSAFE_TAR_MEMBER", "audio_archive", f"member={member_index}"
                    )
                file_name = _canonical_tar_name(member.name, member_index)
                if file_name in seen:
                    raise _error("DUPLICATE_ID", "audio_archive", f"member={member_index}")
                source_record = source_by_name.get(file_name)
                if source_record is None:
                    raise _error("KEYSET_MISMATCH", "audio_archive", "unexpected member")
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise _error("INVALID_WAV", "audio_archive", f"file_name={file_name}")
                with extracted:
                    payload = extracted.read()
                work_records.append(
                    {
                        "schema_version": METRICS_SCHEMA_VERSION,
                        "dataset_id": source_record["dataset_id"],
                        "file_name": file_name,
                        "utterance_id": source_record["utterance_id"],
                        "text_metrics": _text_metrics(source_record),
                        "audio_metrics": _audio_metrics(
                            payload, file_name=file_name, expected=source_record["audio"]
                        ),
                    }
                )
                seen.add(file_name)
    except QaError:
        raise
    except (OSError, tarfile.TarError, EOFError, ValueError, RuntimeError) as exc:
        raise _error("SOURCE_UNREADABLE", "audio_archive", "cannot read archive") from exc
    if seen != set(source_by_name):
        raise _error("KEYSET_MISMATCH", "audio_archive", "missing members")
    _verify_source_stable(
        archive_path,
        source="audio_archive",
        byte_size=expected_archive_size,
        sha256=expected_archive_sha,
    )
    _verify_source_stable(
        source_manifest_path,
        source="source_manifest",
        byte_size=len(source_payload),
        sha256=source_manifest_sha,
    )
    _verify_source_stable(
        source_summary_path,
        source="source_summary",
        byte_size=source_summary_size,
        sha256=source_summary_sha,
    )

    work_records.sort(key=lambda record: record["file_name"])
    duration_model = _duration_model(work_records)
    queue_records: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = {}
    priority_counts: dict[str, int] = {}
    for record in work_records:
        reasons, priority = _classify(record)
        for reason in reasons:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        if priority is not None:
            key = str(priority)
            priority_counts[key] = priority_counts.get(key, 0) + 1
            queue_records.append(_queue_record(record))
    queue_records.sort(key=_review_rank_key)

    metrics_payload = b"".join(_json_line(record) for record in work_records)
    queue_payload = b"".join(_json_line(record) for record in queue_records)
    policy = _policy()
    summary = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "dataset_id": source_records[0]["dataset_id"],
        "record_count": len(work_records),
        "queue_record_count": len(queue_records),
        "source": {
            "manifest_byte_size": len(source_payload),
            "manifest_sha256": source_manifest_sha,
            "archive_byte_size": expected_archive_size,
            "archive_sha256": expected_archive_sha,
        },
        "capabilities": _capabilities(),
        "policy": policy,
        "policy_sha256": _sha256_bytes(_json_line(policy)),
        "duration_model": duration_model,
        "reason_counts": dict(sorted(reason_counts.items())),
        "priority_counts": dict(sorted(priority_counts.items())),
        "metrics": {
            "byte_size": len(metrics_payload),
            "sha256": _sha256_bytes(metrics_payload),
        },
        "review_queue": {
            "byte_size": len(queue_payload),
            "sha256": _sha256_bytes(queue_payload),
        },
    }
    summary_payload = _pretty_json(summary)
    validate_qa_semantics(
        work_records,
        queue_records,
        summary=summary,
        metrics_payload=metrics_payload,
        queue_payload=queue_payload,
    )
    _verify_source_stable(
        archive_path,
        source="audio_archive",
        byte_size=expected_archive_size,
        sha256=expected_archive_sha,
    )
    _verify_source_stable(
        source_manifest_path,
        source="source_manifest",
        byte_size=len(source_payload),
        sha256=source_manifest_sha,
    )
    _verify_source_stable(
        source_summary_path,
        source="source_summary",
        byte_size=source_summary_size,
        sha256=source_summary_sha,
    )
    _publish_outputs(
        (
            (metrics_output_path, metrics_payload),
            (queue_output_path, queue_payload),
            (resolved_summary_output, summary_payload),
        )
    )
    return summary


def _build_parser() -> SafeArgumentParser:
    parser = SafeArgumentParser(description="Build private T03 QA metrics and review queue")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE_MANIFEST)
    parser.add_argument("--source-summary", type=Path)
    parser.add_argument("--metrics-output", type=Path, default=DEFAULT_METRICS_OUTPUT)
    parser.add_argument("--queue-output", type=Path, default=DEFAULT_QUEUE_OUTPUT)
    parser.add_argument("--summary-output", type=Path)
    parser.add_argument("--allow-output-outside-private", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _build_parser().parse_args(argv)
        source_summary = args.source_summary or args.source_manifest.with_name(
            f"{args.source_manifest.name}.meta.json"
        )
        summary = build_qa(
            archive_path=args.archive,
            source_manifest_path=args.source_manifest,
            source_summary_path=source_summary,
            metrics_output_path=args.metrics_output,
            queue_output_path=args.queue_output,
            summary_output_path=args.summary_output,
            allow_output_outside_private=args.allow_output_outside_private,
        )
    except QaError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(
        f"T03 QA complete: records={summary['record_count']} queue={summary['queue_record_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
