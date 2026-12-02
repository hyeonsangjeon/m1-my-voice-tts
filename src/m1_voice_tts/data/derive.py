"""Create immutable, deterministic mono PCM derivatives from the T01 archive."""

from __future__ import annotations

import argparse
from array import array
import errno
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from typing import Any, Mapping, Sequence
import wave


SCHEMA_VERSION = "t02-audio-derivatives.v1"
SUMMARY_SCHEMA_VERSION = "t02-audio-derivatives-summary.v1"
SOURCE_SCHEMA_VERSION = "t01-source-manifest.v1"
BUILDER_CONTRACT_VERSION = "t02-audio-builder.v2"
PROFILE_INVENTORY_SERIALIZATION = (
    "relative_path_nul_sha256_nul_byte_size_nul_frame_count_lf.v1"
)
FILESYSTEM_STATE_SERIALIZATION = (
    "relative_path_nul_kind_nul_mode_octal_nul_inode_nul_size_nul_mtime_ns_lf.v1"
)
DEFAULT_SOURCE_MANIFEST = Path("manifests/private/t01-source-manifest.jsonl")
DEFAULT_OUTPUT_ROOT = Path("data/private/t02-audio")

DERIVATIVE_PROFILES: dict[str, dict[str, Any]] = {
    "pcm16_mono_16000": {
        "sample_rate_hz": 16_000,
        "consumers": ["voxcpm2_audio_encoder"],
    },
    "pcm16_mono_24000": {
        "sample_rate_hz": 24_000,
        "consumers": ["cosyvoice3", "qwen3_tts_12hz"],
    },
    "pcm16_mono_44100": {
        "sample_rate_hz": 44_100,
        "consumers": ["canonical_mono_archive"],
    },
}

_FILE_NAME_RE = re.compile(r"^[0-9a-f]{32}\.wav$")
_DATASET_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_SUMMARY_KEYS = {
    "schema_version",
    "derivation_id",
    "dataset_id",
    "record_count",
    "source",
    "recipe",
    "recipe_sha256",
    "profile_totals",
    "manifest",
}
_SOURCE_KEYS = {
    "archive_byte_size",
    "archive_sha256",
    "manifest_byte_size",
    "manifest_sha256",
}
_FINGERPRINT_KEYS = {"byte_size", "sha256"}
_TOTAL_KEYS = {"record_count", "frame_count", "byte_size", "inventory_sha256"}
_RECORD_KEYS = {
    "schema_version",
    "dataset_id",
    "file_name",
    "utterance_id",
    "source_audio_sha256",
    "derivatives",
}
_DERIVATIVE_KEYS = {
    "relative_path",
    "sha256",
    "byte_size",
    "sample_rate_hz",
    "channels",
    "sample_width_bits",
    "frame_count",
}


class DeriveError(ValueError):
    """A safe derivative-build error without private paths or text."""


class SafeArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        del message
        raise _error("INVALID_ARGUMENT", "cli", "argument parsing failed")


def _error(code: str, source: str, detail: str) -> DeriveError:
    return DeriveError(f"code={code} source={source} {detail}")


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


def _validate_source(path: Path, source: str) -> None:
    try:
        valid = path.is_file() and not path.is_symlink()
    except OSError as exc:
        raise _error("SOURCE_UNREADABLE", source, "cannot inspect source") from exc
    if not valid:
        raise _error("SOURCE_UNREADABLE", source, "source is not a regular file")


def _load_json_object(path: Path, source: str) -> dict[str, Any]:
    _validate_source(path, source)
    try:
        value = json.loads(path.read_text("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise _error("INVALID_JSON", source, "source is invalid") from exc
    if not isinstance(value, dict):
        raise _error("INVALID_JSON", source, "source must be an object")
    return value


def _require_int(value: Any, source: str, field: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise _error("INVALID_MANIFEST", source, f"field={field}")
    return value


def _require_string(value: Any, source: str, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise _error("INVALID_MANIFEST", source, f"field={field}")
    return value


def _require_exact_keys(
    value: Any, expected: set[str], *, source: str, field: str
) -> Mapping[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise _error("EXISTING_RUN_CONFLICT", source, f"field={field}")
    return value


def _load_source_records(
    manifest_path: Path, summary: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], bytes, str]:
    _validate_source(manifest_path, "source_manifest")
    try:
        payload = manifest_path.read_bytes()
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
    try:
        text = payload.decode("utf-8")
        if not text.endswith("\n"):
            raise _error("INVALID_MANIFEST", "source_manifest", "final newline missing")
        records = [json.loads(line) for line in text.splitlines()]
    except DeriveError:
        raise
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise _error("INVALID_MANIFEST", "source_manifest", "manifest is invalid") from exc
    seen: set[str] = set()
    dataset_ids: set[str] = set()
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict) or record.get("schema_version") != SOURCE_SCHEMA_VERSION:
            raise _error("INVALID_MANIFEST", "source_manifest", f"line={index}")
        dataset_id = _require_string(
            record.get("dataset_id"), "source_manifest", "dataset_id"
        )
        if not _DATASET_ID_RE.fullmatch(dataset_id):
            raise _error("INVALID_MANIFEST", "source_manifest", f"line={index}")
        file_name = record.get("file_name")
        audio = record.get("audio")
        if (
            not isinstance(file_name, str)
            or not _FILE_NAME_RE.fullmatch(file_name)
            or record.get("utterance_id") != file_name[:-4]
            or not isinstance(audio, dict)
        ):
            raise _error("INVALID_MANIFEST", "source_manifest", f"line={index}")
        if file_name in seen:
            raise _error("DUPLICATE_ID", "source_manifest", f"line={index}")
        if (
            audio.get("sample_rate_hz") != 44_100
            or audio.get("channels") != 2
            or audio.get("sample_width_bits") != 16
            or audio.get("dual_mono") is not True
        ):
            raise _error("INVALID_MANIFEST", "source_manifest", f"line={index}")
        _require_int(audio.get("byte_size"), "source_manifest", "audio.byte_size", minimum=1)
        _require_int(audio.get("frame_count"), "source_manifest", "audio.frame_count", minimum=1)
        audio_sha = _require_string(audio.get("sha256"), "source_manifest", "audio.sha256")
        if not _SHA256_RE.fullmatch(audio_sha):
            raise _error("INVALID_MANIFEST", "source_manifest", f"line={index}")
        seen.add(file_name)
        dataset_ids.add(dataset_id)
    if [record["file_name"] for record in records] != sorted(seen):
        raise _error("INVALID_MANIFEST", "source_manifest", "records are not sorted")
    expected_count = _require_int(
        summary.get("record_count"), "source_summary", "record_count", minimum=1
    )
    if len(records) != expected_count or not records:
        raise _error("EXPECTED_COUNT", "source_manifest", "record count mismatch")
    summary_dataset_id = _require_string(
        summary.get("dataset_id"), "source_summary", "dataset_id"
    )
    if dataset_ids != {summary_dataset_id}:
        raise _error("INVALID_MANIFEST", "source_manifest", "dataset ID mismatch")
    return records, payload, actual_sha


def _ffmpeg_toolchain(executable: str) -> tuple[dict[str, str], str]:
    resolved_executable = shutil.which(executable)
    if resolved_executable is None:
        raise _error("TOOLCHAIN_UNAVAILABLE", "ffmpeg", "cannot resolve toolchain")
    try:
        executable_path = Path(resolved_executable).resolve(strict=True)
        if not executable_path.is_file():
            raise OSError
    except OSError as exc:
        raise _error(
            "TOOLCHAIN_UNAVAILABLE", "ffmpeg", "cannot inspect toolchain"
        ) from exc
    try:
        result = subprocess.run(
            [os.fspath(executable_path), "-version"],
            check=False,
            capture_output=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise _error("TOOLCHAIN_UNAVAILABLE", "ffmpeg", "cannot execute toolchain") from exc
    if result.returncode != 0 or not result.stdout:
        raise _error("TOOLCHAIN_UNAVAILABLE", "ffmpeg", "version check failed")
    try:
        text = result.stdout.decode("utf-8", errors="strict")
    except UnicodeError as exc:
        raise _error("TOOLCHAIN_UNAVAILABLE", "ffmpeg", "version output invalid") from exc
    first_line = text.splitlines()[0].strip()
    if not first_line.startswith("ffmpeg version ") or len(first_line) > 300:
        raise _error("TOOLCHAIN_UNAVAILABLE", "ffmpeg", "version output invalid")
    return (
        {
            "name": "ffmpeg",
            "version_line": first_line,
            "binary_sha256": _sha256_file(executable_path, "ffmpeg"),
            "version_output_sha256": _sha256_bytes(result.stdout),
        },
        os.fspath(executable_path),
    )


def _builder_identity() -> dict[str, Any]:
    probe_pcm = b"\x00\x00\xff\x7f\x00\x80\x01\x00"
    return {
        "builder_contract_version": BUILDER_CONTRACT_VERSION,
        "profile_inventory_serialization": PROFILE_INVENTORY_SERIALIZATION,
        "python_implementation": platform.python_implementation(),
        "python_version": platform.python_version(),
        "stdlib_wav_writer": {
            "module": "wave",
            "contract": "seekable_riff_pcm16_mono.v1",
            "probe_pcm_sha256": _sha256_bytes(probe_pcm),
            "probe_wav_sha256": _sha256_bytes(_wav_from_pcm(probe_pcm, 44_100)),
        },
    }


def _recipe(toolchain: Mapping[str, str]) -> dict[str, Any]:
    return {
        "builder": _builder_identity(),
        "channel_transform": "select_left_from_verified_dual_mono",
        "codec": "pcm_s16le",
        "container_writers": {
            "canonical": "wav_riff_python_stdlib",
            "resampled": "ffmpeg_wav_bitexact",
        },
        "source_sample_rate_hz": 44_100,
        "profiles": DERIVATIVE_PROFILES,
        "resampler": {
            "engine": "ffmpeg_swr",
            "filter_size": 32,
            "phase_shift": 10,
            "linear_interp": False,
            "dither_method": "none",
            "output_sample_format": "s16le",
            "process_strategy": (
                "one_ffmpeg_process_per_source_member_for_all_resampled_profiles"
            ),
        },
        "toolchain": dict(toolchain),
    }


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def profile_inventory_sha256(
    records: Sequence[Mapping[str, Any]], profile_name: str
) -> str:
    """Hash one profile using the documented NUL/LF field serialization."""

    if profile_name not in DERIVATIVE_PROFILES:
        raise _error("INVALID_ARGUMENT", "profile_inventory", "unknown profile")
    digest = hashlib.sha256()
    for record in sorted(records, key=lambda value: value["file_name"]):
        derivative = record["derivatives"][profile_name]
        fields = (
            derivative["relative_path"],
            derivative["sha256"],
            str(derivative["byte_size"]),
            str(derivative["frame_count"]),
        )
        digest.update("\0".join(fields).encode("utf-8") + b"\n")
    return digest.hexdigest()


def filesystem_state_sha256(run_root: Path) -> str:
    """Hash filesystem metadata to prove an idempotent rerun made no writes."""

    entries = [run_root, *run_root.rglob("*")]
    digest = hashlib.sha256()
    try:
        for path in sorted(
            entries,
            key=lambda value: (
                "." if value == run_root else value.relative_to(run_root).as_posix()
            ),
        ):
            metadata = path.lstat()
            relative = "." if path == run_root else path.relative_to(run_root).as_posix()
            if stat.S_ISDIR(metadata.st_mode):
                kind = "directory"
            elif stat.S_ISREG(metadata.st_mode):
                kind = "file"
            elif stat.S_ISLNK(metadata.st_mode):
                kind = "symlink"
            else:
                kind = "other"
            fields = (
                relative,
                kind,
                f"{stat.S_IMODE(metadata.st_mode):04o}",
                str(metadata.st_ino),
                str(metadata.st_size),
                str(metadata.st_mtime_ns),
            )
            digest.update("\0".join(fields).encode("utf-8") + b"\n")
    except OSError as exc:
        raise _error(
            "EXISTING_RUN_CONFLICT", "derivative_root", "cannot inspect state"
        ) from exc
    return digest.hexdigest()


def _derivation_id(
    *, source_manifest_sha: str, archive_sha: str, recipe: Mapping[str, Any]
) -> str:
    identity = {
        "source_manifest_sha256": source_manifest_sha,
        "source_archive_sha256": archive_sha,
        "recipe": recipe,
    }
    return f"drv_{_sha256_bytes(_canonical_bytes(identity))[:32]}"


def _canonical_tar_name(member_name: str, member_index: int) -> str:
    if "\\" in member_name:
        raise _error("UNSAFE_TAR_MEMBER", "audio_archive", f"member={member_index}")
    path = PurePosixPath(member_name)
    if path.is_absolute() or ".." in path.parts:
        raise _error("UNSAFE_TAR_MEMBER", "audio_archive", f"member={member_index}")
    parts = tuple(part for part in path.parts if part != ".")
    if (
        len(parts) != 1
        or not _FILE_NAME_RE.fullmatch(parts[0])
        or member_name not in {parts[0], f"./{parts[0]}"}
    ):
        raise _error("UNSAFE_TAR_MEMBER", "audio_archive", f"member={member_index}")
    return parts[0]


def _left_pcm(payload: bytes, *, file_name: str, expected: Mapping[str, Any]) -> bytes:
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
            width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            frame_count = wav_file.getnframes()
            frames = wav_file.readframes(frame_count + 1)
    except DeriveError:
        raise
    except (EOFError, wave.Error, ValueError, RuntimeError, OverflowError) as exc:
        raise _error("INVALID_WAV", "audio_archive", f"file_name={file_name}") from exc
    if (
        channels != 2
        or width != 2
        or sample_rate != 44_100
        or frame_count != expected["frame_count"]
        or len(frames) != frame_count * 4
    ):
        raise _error("INVALID_WAV_FORMAT", "audio_archive", f"file_name={file_name}")
    samples = array("h")
    samples.frombytes(frames)
    if sys.byteorder != "little":
        samples.byteswap()
    left = samples[0::2]
    if left != samples[1::2]:
        raise _error("INVALID_WAV_CHANNELS", "audio_archive", f"file_name={file_name}")
    if sys.byteorder != "little":
        left.byteswap()
    return left.tobytes()


def _resample_wavs(
    source_pcm: bytes,
    *,
    outputs: Mapping[int, Path],
    private_root: Path,
    ffmpeg_executable: str,
    file_name: str,
) -> None:
    if not outputs:
        return
    command = [
        ffmpeg_executable,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "s16le",
        "-ar",
        "44100",
        "-ac",
        "1",
        "-i",
        "pipe:0",
    ]
    for target_rate, output_path in sorted(outputs.items()):
        _write_private(output_path, b"", private_root=private_root)
        filter_value = (
            f"aresample={target_rate}:resampler=swr:filter_size=32:phase_shift=10:"
            "linear_interp=0:dither_method=none"
        )
        command.extend(
            [
                "-map",
                "0:a:0",
                "-map_metadata",
                "-1",
                "-fflags",
                "+bitexact",
                "-flags:a",
                "+bitexact",
                "-af",
                filter_value,
                "-ar",
                str(target_rate),
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                "-f",
                "wav",
                os.fspath(output_path),
            ]
        )
    try:
        result = subprocess.run(
            command,
            input=source_pcm,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise _error("RESAMPLE_FAILED", "ffmpeg", f"file_name={file_name}") from exc
    if result.returncode != 0:
        raise _error("RESAMPLE_FAILED", "ffmpeg", f"file_name={file_name}")
    for output_path in outputs.values():
        try:
            if output_path.stat().st_size <= 44:
                raise OSError
            os.chmod(output_path, 0o600)
        except OSError as exc:
            raise _error(
                "RESAMPLE_FAILED", "ffmpeg", f"file_name={file_name}"
            ) from exc


def _wav_from_pcm(pcm: bytes, sample_rate: int) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm)
    return output.getvalue()


def _validate_derivative_wav(
    payload: bytes, *, sample_rate: int, expected_source_frames: int
) -> int:
    if (
        len(payload) < 12
        or payload[:4] != b"RIFF"
        or payload[8:12] != b"WAVE"
        or int.from_bytes(payload[4:8], "little") + 8 != len(payload)
    ):
        raise _error("INVALID_DERIVATIVE", "derived_audio", "invalid RIFF")
    try:
        with wave.open(io.BytesIO(payload), "rb") as wav_file:
            frame_count = wav_file.getnframes()
            valid = (
                wav_file.getcomptype() == "NONE"
                and wav_file.getnchannels() == 1
                and wav_file.getsampwidth() == 2
                and wav_file.getframerate() == sample_rate
            )
            frames = wav_file.readframes(frame_count + 1)
    except (EOFError, wave.Error, ValueError, RuntimeError, OverflowError) as exc:
        raise _error("INVALID_DERIVATIVE", "derived_audio", "cannot parse output") from exc
    if not valid or frame_count <= 0 or len(frames) != frame_count * 2:
        raise _error("INVALID_DERIVATIVE", "derived_audio", "format mismatch")
    if abs(frame_count * 44_100 - expected_source_frames * sample_rate) > 44_100:
        raise _error("INVALID_DERIVATIVE", "derived_audio", "duration mismatch")
    return frame_count


def _ensure_private_directory(path: Path, *, private_root: Path) -> None:
    try:
        relative = path.relative_to(private_root)
    except ValueError as exc:
        raise _error("OUTPUT_PATH", "derived_audio", "output escaped staging") from exc
    current = private_root
    try:
        if current.is_symlink() or not current.is_dir():
            raise OSError
        os.chmod(current, 0o700)
        for part in relative.parts:
            current = current / part
            current.mkdir(mode=0o700, exist_ok=True)
            if current.is_symlink() or not current.is_dir():
                raise OSError
            os.chmod(current, 0o700)
    except OSError as exc:
        raise _error("OUTPUT_WRITE", "derived_audio", "cannot create output parent") from exc


def _write_private(path: Path, payload: bytes, *, private_root: Path) -> None:
    descriptor = -1
    try:
        _ensure_private_directory(path.parent, private_root=private_root)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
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
        raise _error("OUTPUT_WRITE", "derived_audio", "cannot write output") from exc


def _json_line(record: Mapping[str, Any]) -> bytes:
    return _canonical_bytes(record) + b"\n"


def _pretty_json(record: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _is_private_root(path: Path) -> bool:
    parts = path.resolve(strict=False).parts
    return any(
        parts[index : index + 2] == ("data", "private")
        for index in range(len(parts) - 1)
    )


def _validate_output_root(path: Path, *, allow_outside_private: bool) -> None:
    try:
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise _error("OUTPUT_PATH", "derivative_root", "directory required")
    except OSError as exc:
        raise _error("OUTPUT_PATH", "derivative_root", "cannot inspect output") from exc
    if not allow_outside_private and not _is_private_root(path):
        raise _error("OUTPUT_PATH", "derivative_root", "private data directory required")


def _prepare_output_root(path: Path) -> None:
    try:
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        resolved = path.resolve(strict=True)
        parts = resolved.parts
        private_anchor_length = next(
            (
                index + 2
                for index in range(len(parts) - 1)
                if parts[index : index + 2] == ("data", "private")
            ),
            len(parts),
        )
        for length in range(private_anchor_length, len(parts) + 1):
            parent = Path(*parts[:length])
            if parent.is_symlink() or not parent.is_dir():
                raise OSError
            os.chmod(parent, 0o700)
    except OSError as exc:
        raise _error("OUTPUT_WRITE", "derivative_root", "cannot prepare output root") from exc


def _validate_private_file(path: Path, source: str) -> None:
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise _error("EXISTING_RUN_CONFLICT", source, "file missing") from exc
    if (
        not stat.S_ISREG(metadata.st_mode)
        or stat.S_IMODE(metadata.st_mode) != 0o600
    ):
        raise _error("EXISTING_RUN_CONFLICT", source, "private file mode invalid")


def _validate_private_directory(path: Path, source: str) -> None:
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise _error("EXISTING_RUN_CONFLICT", source, "directory missing") from exc
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or stat.S_IMODE(metadata.st_mode) != 0o700
    ):
        raise _error("EXISTING_RUN_CONFLICT", source, "private directory mode invalid")


def _validate_filesystem_inventory(
    run_root: Path,
    *,
    expected_files: set[PurePosixPath],
    expected_directories: set[PurePosixPath],
) -> None:
    seen_files: set[PurePosixPath] = set()
    seen_directories: set[PurePosixPath] = {PurePosixPath(".")}
    pending = [PurePosixPath(".")]
    while pending:
        relative_directory = pending.pop()
        directory = (
            run_root
            if relative_directory == PurePosixPath(".")
            else run_root.joinpath(*relative_directory.parts)
        )
        _validate_private_directory(directory, "existing_inventory")
        try:
            entries = list(os.scandir(directory))
        except OSError as exc:
            raise _error(
                "EXISTING_RUN_CONFLICT",
                "existing_inventory",
                "cannot enumerate directory",
            ) from exc
        for entry in entries:
            relative = (
                PurePosixPath(entry.name)
                if relative_directory == PurePosixPath(".")
                else relative_directory / entry.name
            )
            try:
                metadata = entry.stat(follow_symlinks=False)
            except OSError as exc:
                raise _error(
                    "EXISTING_RUN_CONFLICT",
                    "existing_inventory",
                    "cannot inspect entry",
                ) from exc
            if stat.S_ISDIR(metadata.st_mode):
                seen_directories.add(relative)
                pending.append(relative)
            elif stat.S_ISREG(metadata.st_mode):
                if stat.S_IMODE(metadata.st_mode) != 0o600:
                    raise _error(
                        "EXISTING_RUN_CONFLICT",
                        "existing_inventory",
                        "private file mode invalid",
                    )
                seen_files.add(relative)
            else:
                raise _error(
                    "EXISTING_RUN_CONFLICT",
                    "existing_inventory",
                    "unsupported filesystem entry",
                )
    if seen_files != expected_files or seen_directories != expected_directories:
        raise _error(
            "EXISTING_RUN_CONFLICT",
            "existing_inventory",
            "filesystem inventory mismatch",
        )


def _validate_existing(
    run_root: Path,
    derivation_id: str,
    *,
    source_by_name: Mapping[str, Mapping[str, Any]],
    expected_source: Mapping[str, Any],
    expected_recipe: Mapping[str, Any],
    recipe_sha256: str,
) -> dict[str, Any]:
    _validate_private_directory(run_root, "derivative_root")
    _validate_private_file(run_root / "manifest.meta.json", "existing_summary")
    summary = _load_json_object(run_root / "manifest.meta.json", "existing_summary")
    _require_exact_keys(
        summary, _SUMMARY_KEYS, source="existing_summary", field="summary"
    )
    if (
        summary.get("schema_version") != SUMMARY_SCHEMA_VERSION
        or summary.get("derivation_id") != derivation_id
        or summary.get("dataset_id")
        != next(iter(source_by_name.values()))["dataset_id"]
        or summary.get("record_count") != len(source_by_name)
        or summary.get("source") != expected_source
        or summary.get("recipe_sha256") != recipe_sha256
    ):
        raise _error("EXISTING_RUN_CONFLICT", "derivative_root", "identity mismatch")
    existing_recipe = summary.get("recipe")
    if (
        not isinstance(existing_recipe, dict)
        or existing_recipe != expected_recipe
        or _sha256_bytes(_canonical_bytes(existing_recipe)) != recipe_sha256
    ):
        raise _error("EXISTING_RUN_CONFLICT", "derivative_root", "recipe mismatch")
    source = _require_exact_keys(
        summary.get("source"),
        _SOURCE_KEYS,
        source="existing_summary",
        field="source",
    )
    if source != expected_source:
        raise _error("EXISTING_RUN_CONFLICT", "existing_summary", "source mismatch")
    manifest_meta = _require_exact_keys(
        summary.get("manifest"),
        _FINGERPRINT_KEYS,
        source="existing_summary",
        field="manifest",
    )
    profile_totals = _require_exact_keys(
        summary.get("profile_totals"),
        set(DERIVATIVE_PROFILES),
        source="existing_summary",
        field="profile_totals",
    )
    for profile_name in DERIVATIVE_PROFILES:
        total = _require_exact_keys(
            profile_totals[profile_name],
            _TOTAL_KEYS,
            source="existing_summary",
            field=f"profile_totals.{profile_name}",
        )
        if (
            any(
                isinstance(total[field], bool)
                or not isinstance(total[field], int)
                or total[field] <= 0
                for field in ("record_count", "frame_count", "byte_size")
            )
            or not isinstance(total["inventory_sha256"], str)
            or not _SHA256_RE.fullmatch(total["inventory_sha256"])
        ):
            raise _error(
                "EXISTING_RUN_CONFLICT",
                "existing_summary",
                "profile totals invalid",
            )
    manifest_path = run_root / "manifest.jsonl"
    _validate_private_file(manifest_path, "existing_manifest")
    if (
        _file_size(manifest_path, "existing_manifest") != manifest_meta.get("byte_size")
        or _sha256_file(manifest_path, "existing_manifest") != manifest_meta.get("sha256")
    ):
        raise _error("EXISTING_RUN_CONFLICT", "derivative_root", "manifest mismatch")
    try:
        manifest_text = manifest_path.read_text("utf-8")
        if not manifest_text.endswith("\n"):
            raise ValueError
        records = [json.loads(line) for line in manifest_text.splitlines()]
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
        raise _error("EXISTING_RUN_CONFLICT", "derivative_root", "manifest invalid") from exc
    if (
        len(records) != len(source_by_name)
        or [record.get("file_name") for record in records] != sorted(source_by_name)
    ):
        raise _error("EXISTING_RUN_CONFLICT", "derivative_root", "keyset mismatch")
    totals = {
        name: {"record_count": 0, "frame_count": 0, "byte_size": 0}
        for name in DERIVATIVE_PROFILES
    }
    expected_files = {
        PurePosixPath("manifest.jsonl"),
        PurePosixPath("manifest.meta.json"),
    }
    expected_directories = {PurePosixPath("."), PurePosixPath("audio")}
    expected_directories.update(
        PurePosixPath("audio", profile_name)
        for profile_name in DERIVATIVE_PROFILES
    )
    for record in records:
        file_name = record.get("file_name") if isinstance(record, dict) else None
        source_record = source_by_name.get(file_name) if isinstance(file_name, str) else None
        derivatives = record.get("derivatives") if isinstance(record, dict) else None
        if (
            source_record is None
            or set(record) != _RECORD_KEYS
            or record.get("schema_version") != SCHEMA_VERSION
            or record.get("dataset_id") != source_record["dataset_id"]
            or record.get("utterance_id") != source_record["utterance_id"]
            or record.get("source_audio_sha256") != source_record["audio"]["sha256"]
            or not isinstance(derivatives, dict)
            or set(derivatives) != set(DERIVATIVE_PROFILES)
        ):
            raise _error("EXISTING_RUN_CONFLICT", "derivative_root", "record invalid")
        for profile_name, value in derivatives.items():
            if not isinstance(value, dict) or set(value) != _DERIVATIVE_KEYS:
                raise _error("EXISTING_RUN_CONFLICT", "derivative_root", "record invalid")
            relative = value.get("relative_path")
            if not isinstance(relative, str):
                raise _error("EXISTING_RUN_CONFLICT", "derivative_root", "path invalid")
            relative_path = PurePosixPath(relative)
            expected_relative = PurePosixPath(
                "audio",
                profile_name,
                source_record["utterance_id"][:2],
                source_record["file_name"],
            )
            profile = DERIVATIVE_PROFILES[profile_name]
            if (
                relative_path != expected_relative
                or relative_path.is_absolute()
                or ".." in relative_path.parts
                or value.get("sample_rate_hz") != profile["sample_rate_hz"]
                or value.get("channels") != 1
                or value.get("sample_width_bits") != 16
                or isinstance(value.get("frame_count"), bool)
                or not isinstance(value.get("frame_count"), int)
                or value["frame_count"] <= 0
                or isinstance(value.get("byte_size"), bool)
                or not isinstance(value.get("byte_size"), int)
                or value["byte_size"] <= 44
                or not isinstance(value.get("sha256"), str)
                or not _SHA256_RE.fullmatch(value["sha256"])
            ):
                raise _error("EXISTING_RUN_CONFLICT", "derivative_root", "path invalid")
            audio_path = run_root.joinpath(*relative_path.parts)
            expected_files.add(relative_path)
            expected_directories.update(relative_path.parents)
            _validate_private_file(audio_path, "existing_audio")
            parent = audio_path.parent
            while parent != run_root:
                try:
                    if (
                        parent.is_symlink()
                        or not parent.is_dir()
                        or stat.S_IMODE(parent.stat().st_mode) != 0o700
                    ):
                        raise OSError
                except OSError as exc:
                    raise _error(
                        "EXISTING_RUN_CONFLICT",
                        "existing_audio",
                        "private directory mode invalid",
                    ) from exc
                parent = parent.parent
            if (
                _file_size(audio_path, "existing_audio") != value.get("byte_size")
                or _sha256_file(audio_path, "existing_audio") != value.get("sha256")
            ):
                raise _error("EXISTING_RUN_CONFLICT", "derivative_root", "audio mismatch")
            try:
                audio_payload = audio_path.read_bytes()
            except OSError as exc:
                raise _error(
                    "EXISTING_RUN_CONFLICT", "existing_audio", "audio unreadable"
                ) from exc
            frame_count = _validate_derivative_wav(
                audio_payload,
                sample_rate=profile["sample_rate_hz"],
                expected_source_frames=source_record["audio"]["frame_count"],
            )
            if frame_count != value["frame_count"]:
                raise _error(
                    "EXISTING_RUN_CONFLICT", "existing_audio", "frame count mismatch"
                )
            totals[profile_name]["record_count"] += 1
            totals[profile_name]["frame_count"] += frame_count
            totals[profile_name]["byte_size"] += value["byte_size"]
    for profile_name in DERIVATIVE_PROFILES:
        totals[profile_name]["inventory_sha256"] = profile_inventory_sha256(
            records, profile_name
        )
    if summary.get("profile_totals") != totals:
        raise _error("EXISTING_RUN_CONFLICT", "derivative_root", "totals mismatch")
    _validate_filesystem_inventory(
        run_root,
        expected_files=expected_files,
        expected_directories=expected_directories,
    )
    return summary


def build_derivatives(
    *,
    archive_path: Path,
    source_manifest_path: Path,
    source_summary_path: Path,
    output_root: Path,
    ffmpeg_executable: str = "ffmpeg",
    allow_output_outside_private: bool = False,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Build or validate one immutable T02 derivative run."""

    for path, source in (
        (archive_path, "audio_archive"),
        (source_manifest_path, "source_manifest"),
        (source_summary_path, "source_summary"),
    ):
        _validate_source(path, source)
    _validate_output_root(output_root, allow_outside_private=allow_output_outside_private)
    source_summary_size = _file_size(source_summary_path, "source_summary")
    source_summary_sha = _sha256_file(source_summary_path, "source_summary")
    summary = _load_json_object(source_summary_path, "source_summary")
    if summary.get("schema_version") != SOURCE_SCHEMA_VERSION:
        raise _error("INVALID_SUMMARY", "source_summary", "schema mismatch")
    source_records, source_payload, source_manifest_sha = _load_source_records(
        source_manifest_path, summary
    )
    source_by_name = {record["file_name"]: record for record in source_records}
    fingerprints = summary.get("source_fingerprints")
    archive_meta = fingerprints.get("audio_archive") if isinstance(fingerprints, dict) else None
    if not isinstance(archive_meta, dict):
        raise _error("INVALID_SUMMARY", "source_summary", "archive fingerprint missing")
    archive_size = _require_int(
        archive_meta.get("byte_size"), "source_summary", "archive.byte_size", minimum=1
    )
    archive_sha = _require_string(
        archive_meta.get("sha256"), "source_summary", "archive.sha256"
    )
    if not _SHA256_RE.fullmatch(archive_sha):
        raise _error("INVALID_SUMMARY", "source_summary", "archive fingerprint invalid")
    if (
        _file_size(archive_path, "audio_archive") != archive_size
        or _sha256_file(archive_path, "audio_archive") != archive_sha
    ):
        raise _error("SOURCE_FINGERPRINT", "audio_archive", "summary mismatch")

    toolchain, resolved_ffmpeg_executable = _ffmpeg_toolchain(ffmpeg_executable)
    recipe = _recipe(toolchain)
    derivation_id = _derivation_id(
        source_manifest_sha=source_manifest_sha, archive_sha=archive_sha, recipe=recipe
    )
    recipe_sha256 = _sha256_bytes(_canonical_bytes(recipe))
    expected_source = {
        "archive_byte_size": archive_size,
        "archive_sha256": archive_sha,
        "manifest_byte_size": len(source_payload),
        "manifest_sha256": source_manifest_sha,
    }
    run_root = output_root / derivation_id
    if run_root.exists():
        return _validate_existing(
            run_root,
            derivation_id,
            source_by_name=source_by_name,
            expected_source=expected_source,
            expected_recipe=recipe,
            recipe_sha256=recipe_sha256,
        )
    if verify_only:
        raise _error(
            "EXISTING_RUN_MISSING", "derivative_root", "derivation run is missing"
        )
    _prepare_output_root(output_root)

    try:
        staging = Path(
            tempfile.mkdtemp(prefix=f".{derivation_id}.", suffix=".tmp", dir=output_root)
        )
        os.chmod(staging, 0o700)
    except OSError as exc:
        raise _error("OUTPUT_WRITE", "derivative_root", "cannot create staging") from exc

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    totals = {
        name: {"record_count": 0, "frame_count": 0, "byte_size": 0}
        for name in DERIVATIVE_PROFILES
    }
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
                left_pcm = _left_pcm(
                    payload, file_name=file_name, expected=source_record["audio"]
                )
                derivatives: dict[str, dict[str, Any]] = {}
                output_paths: dict[str, Path] = {}
                for profile_name, profile in sorted(DERIVATIVE_PROFILES.items()):
                    relative = PurePosixPath(
                        "audio",
                        profile_name,
                        source_record["utterance_id"][:2],
                        file_name,
                    )
                    output_paths[profile_name] = staging.joinpath(*relative.parts)
                canonical_path = output_paths["pcm16_mono_44100"]
                _write_private(
                    canonical_path,
                    _wav_from_pcm(left_pcm, 44_100),
                    private_root=staging,
                )
                _resample_wavs(
                    left_pcm,
                    outputs={
                        profile["sample_rate_hz"]: output_paths[profile_name]
                        for profile_name, profile in DERIVATIVE_PROFILES.items()
                        if profile["sample_rate_hz"] != 44_100
                    },
                    private_root=staging,
                    ffmpeg_executable=resolved_ffmpeg_executable,
                    file_name=file_name,
                )
                for profile_name, profile in sorted(DERIVATIVE_PROFILES.items()):
                    sample_rate = profile["sample_rate_hz"]
                    output_path = output_paths[profile_name]
                    try:
                        wav_payload = output_path.read_bytes()
                    except OSError as exc:
                        raise _error(
                            "OUTPUT_WRITE", "derived_audio", "cannot read staged output"
                        ) from exc
                    frame_count = _validate_derivative_wav(
                        wav_payload,
                        sample_rate=sample_rate,
                        expected_source_frames=source_record["audio"]["frame_count"],
                    )
                    relative = PurePosixPath(
                        "audio",
                        profile_name,
                        source_record["utterance_id"][:2],
                        file_name,
                    )
                    derivative = {
                        "relative_path": relative.as_posix(),
                        "sha256": _sha256_bytes(wav_payload),
                        "byte_size": len(wav_payload),
                        "sample_rate_hz": sample_rate,
                        "channels": 1,
                        "sample_width_bits": 16,
                        "frame_count": frame_count,
                    }
                    derivatives[profile_name] = derivative
                    totals[profile_name]["record_count"] += 1
                    totals[profile_name]["frame_count"] += frame_count
                    totals[profile_name]["byte_size"] += len(wav_payload)
                records.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "dataset_id": source_record["dataset_id"],
                        "file_name": file_name,
                        "utterance_id": source_record["utterance_id"],
                        "source_audio_sha256": source_record["audio"]["sha256"],
                        "derivatives": derivatives,
                    }
                )
                seen.add(file_name)
        if seen != set(source_by_name):
            raise _error("KEYSET_MISMATCH", "audio_archive", "missing members")
        if (
            _file_size(archive_path, "audio_archive") != archive_size
            or _sha256_file(archive_path, "audio_archive") != archive_sha
        ):
            raise _error("SOURCE_CHANGED", "audio_archive", "source changed while read")
        try:
            current_manifest_sha = _sha256_bytes(source_manifest_path.read_bytes())
        except OSError as exc:
            raise _error("SOURCE_CHANGED", "source_manifest", "cannot re-read source") from exc
        if current_manifest_sha != source_manifest_sha:
            raise _error("SOURCE_CHANGED", "source_manifest", "source changed while read")
        if (
            _file_size(source_summary_path, "source_summary") != source_summary_size
            or _sha256_file(source_summary_path, "source_summary") != source_summary_sha
        ):
            raise _error("SOURCE_CHANGED", "source_summary", "source changed while read")

        records.sort(key=lambda record: record["file_name"])
        for profile_name in DERIVATIVE_PROFILES:
            totals[profile_name]["inventory_sha256"] = profile_inventory_sha256(
                records, profile_name
            )
        manifest_payload = b"".join(_json_line(record) for record in records)
        manifest_summary = {
            "schema_version": SUMMARY_SCHEMA_VERSION,
            "derivation_id": derivation_id,
            "dataset_id": source_records[0]["dataset_id"],
            "record_count": len(records),
            "source": expected_source,
            "recipe": recipe,
            "recipe_sha256": recipe_sha256,
            "profile_totals": totals,
            "manifest": {
                "byte_size": len(manifest_payload),
                "sha256": _sha256_bytes(manifest_payload),
            },
        }
        _write_private(
            staging / "manifest.jsonl", manifest_payload, private_root=staging
        )
        _write_private(
            staging / "manifest.meta.json",
            _pretty_json(manifest_summary),
            private_root=staging,
        )
        _validate_existing(
            staging,
            derivation_id,
            source_by_name=source_by_name,
            expected_source=expected_source,
            expected_recipe=recipe,
            recipe_sha256=recipe_sha256,
        )
        if (
            _file_size(archive_path, "audio_archive") != archive_size
            or _sha256_file(archive_path, "audio_archive") != archive_sha
        ):
            raise _error("SOURCE_CHANGED", "audio_archive", "source changed while read")
        if (
            _file_size(source_manifest_path, "source_manifest") != len(source_payload)
            or _sha256_file(source_manifest_path, "source_manifest")
            != source_manifest_sha
        ):
            raise _error("SOURCE_CHANGED", "source_manifest", "source changed while read")
        if (
            _file_size(source_summary_path, "source_summary") != source_summary_size
            or _sha256_file(source_summary_path, "source_summary")
            != source_summary_sha
        ):
            raise _error("SOURCE_CHANGED", "source_summary", "source changed while read")
        try:
            os.rename(staging, run_root)
        except OSError as exc:
            if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY, errno.EISDIR}:
                raise
            shutil.rmtree(staging, ignore_errors=True)
            return _validate_existing(
                run_root,
                derivation_id,
                source_by_name=source_by_name,
                expected_source=expected_source,
                expected_recipe=recipe,
                recipe_sha256=recipe_sha256,
            )
        return _validate_existing(
            run_root,
            derivation_id,
            source_by_name=source_by_name,
            expected_source=expected_source,
            expected_recipe=recipe,
            recipe_sha256=recipe_sha256,
        )
    except DeriveError:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    except (OSError, tarfile.TarError, EOFError, ValueError, RuntimeError) as exc:
        shutil.rmtree(staging, ignore_errors=True)
        raise _error("BUILD_FAILED", "derivatives", "cannot complete build") from exc


def _build_parser() -> SafeArgumentParser:
    parser = SafeArgumentParser(description="Build immutable T02 mono PCM derivatives")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE_MANIFEST)
    parser.add_argument("--source-summary", type=Path)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate the current identity without creating a missing run.",
    )
    parser.add_argument("--allow-output-outside-private", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _build_parser().parse_args(argv)
        source_summary = args.source_summary or args.source_manifest.with_name(
            f"{args.source_manifest.name}.meta.json"
        )
        summary = build_derivatives(
            archive_path=args.archive,
            source_manifest_path=args.source_manifest,
            source_summary_path=source_summary,
            output_root=args.output_root,
            ffmpeg_executable=args.ffmpeg,
            allow_output_outside_private=args.allow_output_outside_private,
            verify_only=args.verify_only,
        )
    except DeriveError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    action = "verified" if args.verify_only else "complete"
    print(
        f"T02 derivation {action}: "
        f"id={summary['derivation_id']} records={summary['record_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
