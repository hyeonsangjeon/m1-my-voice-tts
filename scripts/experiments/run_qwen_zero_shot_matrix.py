#!/usr/bin/env python3
"""Run an immutable, resumable private Qwen zero-shot synthesis matrix.

The tracked runner contains no voice-specific paths, identifiers, transcripts, or
hashes. Those values belong in a mode-0600 private JSON configuration file. MLX
is imported lazily so the orchestration can be tested with an injected backend.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import ctypes
from dataclasses import dataclass
import errno
import fcntl
import hashlib
import io
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import stat
import struct
import sys
import time
from typing import Any, Mapping, Protocol, Sequence


CONFIG_SCHEMA_VERSION = "qwen-zero-shot-matrix-config.private.v1"
STATE_SCHEMA_VERSION = "qwen-zero-shot-matrix-state.private.v1"
ITEM_SCHEMA_VERSION = "qwen-zero-shot-matrix-item.private.v1"
METADATA_SCHEMA_VERSION = "qwen-zero-shot-matrix-metadata.private.v1"
CATALOG_SCHEMA_VERSION = "qwen-zero-shot-matrix-catalog.private.v1"
SUMMARY_SCHEMA_VERSION = "qwen-zero-shot-matrix-summary.private.v1"
RUNNER_CONTRACT_VERSION = "qwen-zero-shot-matrix-runner.v1"

MAX_CONFIG_BYTES = 2 * 1024 * 1024
MAX_RUN_DOCUMENT_BYTES = 256 * 1024 * 1024
MAX_MATRIX_ITEMS = 10_000
MAX_WAV_BYTES = 256 * 1024 * 1024
MAX_WAV_DURATION_SECONDS = 600
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REVISION_RE = re.compile(r"^[0-9a-f]{40,64}$")
SAFE_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,47}$")
RUN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
MODEL_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
PACKAGE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
PATH_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
TEXT_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
REQUIRED_MLX_RUNTIME_PACKAGES = frozenset(
    {"miniaudio", "mlx", "mlx-audio", "numpy", "tokenizers", "transformers"}
)
SUPPORTED_MLX_AUDIO_VERSIONS = frozenset({"0.5.1"})
ICL_REPETITION_PENALTY_FLOOR_MILLI = 1_500
SAFE_LANG_CODE_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
LANGUAGE_TO_QWEN_LANG_CODE = {
    "de": "german",
    "en": "english",
    "es": "spanish",
    "fr": "french",
    "it": "italian",
    "ja": "japanese",
    "ko": "korean",
    "pt": "portuguese",
    "ru": "russian",
    "zh": "chinese",
}
MLX_GENERATE_KEYWORD_PARAMETERS = frozenset(
    {
        "text",
        "ref_audio",
        "ref_text",
        "lang_code",
        "temperature",
        "top_k",
        "top_p",
        "repetition_penalty",
        "max_tokens",
        "stream",
        "verbose",
    }
)


class RunnerError(RuntimeError):
    """A fail-closed runner validation error with a stable code."""

    def __init__(self, code: str):
        super().__init__(f"qwen zero-shot matrix runner failed: {code}")
        self.code = code


def fail(code: str) -> RunnerError:
    return RunnerError(code)


@dataclass(frozen=True)
class RuntimeFingerprint:
    python_implementation: str
    python_version: str
    platform: str
    packages: Mapping[str, str]


@dataclass(frozen=True)
class PrivateFileIdentity:
    device: int
    inode: int
    mode: int
    byte_size: int
    sha256: str


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    revision: str
    snapshot_tree_sha256: str
    output_sample_rate_hz: int


@dataclass(frozen=True)
class ReferenceSpec:
    reference_id: str
    relative_path: str
    audio_sha256: str
    sample_rate_hz: int
    channels: int
    sample_width_bits: int
    transcript: str


@dataclass(frozen=True)
class TargetSpec:
    target_id: str
    language: str
    lang_code: str
    text: str


@dataclass(frozen=True)
class GenerationSpec:
    top_k: int
    top_p_milli: int
    repetition_penalty_requested_milli: int
    max_tokens: int
    stream: bool

    @property
    def repetition_penalty_effective_icl_minimum_milli(self) -> int:
        return max(
            self.repetition_penalty_requested_milli,
            ICL_REPETITION_PENALTY_FLOOR_MILLI,
        )


@dataclass(frozen=True)
class MatrixSpec:
    temperatures_milli: tuple[int, ...]
    seeds: tuple[int, ...]
    expected_item_count: int


@dataclass(frozen=True)
class Config:
    run_id: str
    model: ModelSpec
    runtime: RuntimeFingerprint
    references: tuple[ReferenceSpec, ...]
    targets: tuple[TargetSpec, ...]
    matrix: MatrixSpec
    generation: GenerationSpec


@dataclass(frozen=True)
class PlanItem:
    ordinal: int
    sample_id: str
    plan_item_sha256: str
    reference_id: str
    reference_audio_sha256: str
    reference_transcript_sha256: str
    target_id: str
    target_text_sha256: str
    language: str
    lang_code: str
    temperature_milli: int
    seed: int


@dataclass(frozen=True)
class GenerationRequest:
    sample_id: str
    reference_path: Path
    reference_text: str
    target_text: str
    lang_code: str
    temperature: float
    top_k: int
    top_p: float
    repetition_penalty: float
    max_tokens: int
    stream: bool
    seed: int


class SynthesisBackend(Protocol):
    def load(self, model_snapshot: Path) -> Mapping[str, Any]: ...

    def synthesize(
        self,
        request: GenerationRequest,
        output_path: Path,
    ) -> Mapping[str, Any]: ...


def canonical_json_bytes(value: Any, *, pretty: bool = False) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            indent=2 if pretty else None,
            separators=None if pretty else (",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha256(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def _exact_keys(value: Mapping[str, Any], expected: set[str], code: str) -> None:
    if set(value) != expected:
        raise fail(code)


def _mapping(value: Any, code: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise fail(code)
    return value


def _string(
    value: Any,
    code: str,
    *,
    minimum: int = 1,
    maximum: int = 4_000,
) -> str:
    if (
        not isinstance(value, str)
        or not minimum <= len(value) <= maximum
        or CONTROL_RE.search(value)
    ):
        raise fail(code)
    return value


def _single_line_text(value: Any, code: str, *, maximum: int) -> str:
    text = _string(value, code, maximum=maximum)
    if (
        text != text.strip()
        or len(text.splitlines()) != 1
        or TEXT_CONTROL_RE.search(text)
    ):
        raise fail(code)
    return text


def _integer(value: Any, code: str, minimum: int, maximum: int) -> int:
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        value = int(value)
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise fail(code)
    return value


def _owned_by_current_euid(metadata: os.stat_result) -> bool:
    try:
        effective_user_id = os.geteuid()
    except AttributeError as exc:  # pragma: no cover - macOS/Linux runner only
        raise fail("ownership_check_unsupported") from exc
    return metadata.st_uid == effective_user_id


def _strict_json_equal(actual: Any, expected: Any) -> bool:
    """Compare JSON values without Python's bool/int equality coercion."""

    if isinstance(expected, Mapping):
        return (
            isinstance(actual, Mapping)
            and set(actual) == set(expected)
            and all(
                _strict_json_equal(actual[key], expected_value)
                for key, expected_value in expected.items()
            )
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(
                _strict_json_equal(actual_value, expected_value)
                for actual_value, expected_value in zip(actual, expected, strict=True)
            )
        )
    return type(actual) is type(expected) and actual == expected


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise fail("duplicate_json_key")
        result[key] = value
    return result


def _reject_json_constant(_value: str) -> None:
    raise fail("non_finite_json_number")


def _validate_private_regular_file(path: Path, code: str) -> Path:
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise fail(code) from exc
    if (
        not stat.S_ISREG(metadata.st_mode)
        or stat.S_ISLNK(metadata.st_mode)
        or stat.S_IMODE(metadata.st_mode) != 0o600
        or not _owned_by_current_euid(metadata)
    ):
        raise fail(code)
    return path.resolve(strict=True)


def _read_private_regular_file(
    path: Path,
    *,
    code: str,
    maximum_bytes: int,
    too_large_code: str = "private_config_too_large",
    fsync_snapshot: bool = False,
) -> tuple[bytes, PrivateFileIdentity]:
    try:
        before = path.lstat()
    except OSError as exc:
        raise fail(code) from exc
    if (
        not stat.S_ISREG(before.st_mode)
        or stat.S_ISLNK(before.st_mode)
        or stat.S_IMODE(before.st_mode) != 0o600
        or not _owned_by_current_euid(before)
    ):
        raise fail(code)
    if before.st_size > maximum_bytes:
        raise fail(too_large_code)

    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise fail(code) from exc
    try:
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISREG(opened.st_mode)
            or stat.S_IMODE(opened.st_mode) != 0o600
            or not _owned_by_current_euid(opened)
            or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino)
            or opened.st_size > maximum_bytes
        ):
            raise fail(code)
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = -1
            payload = handle.read(maximum_bytes + 1)
            after = os.fstat(handle.fileno())
            if fsync_snapshot:
                os.fsync(handle.fileno())
                after_fsync = os.fstat(handle.fileno())
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    if (
        len(payload) > maximum_bytes
        or len(payload) != opened.st_size
        or (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mode,
            after.st_mtime_ns,
            after.st_ctime_ns,
        )
        != (
            opened.st_dev,
            opened.st_ino,
            opened.st_size,
            opened.st_mode,
            opened.st_mtime_ns,
            opened.st_ctime_ns,
        )
        or not _owned_by_current_euid(after)
        or (
            fsync_snapshot
            and (
                after_fsync.st_dev,
                after_fsync.st_ino,
                after_fsync.st_size,
                after_fsync.st_mode,
                after_fsync.st_mtime_ns,
                after_fsync.st_ctime_ns,
            )
            != (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mode,
                after.st_mtime_ns,
                after.st_ctime_ns,
            )
        )
    ):
        raise fail(code)
    identity = PrivateFileIdentity(
        device=opened.st_dev,
        inode=opened.st_ino,
        mode=stat.S_IMODE(opened.st_mode),
        byte_size=opened.st_size,
        sha256=sha256_bytes(payload),
    )
    return payload, identity


def revalidate_private_file_identity(
    path: Path,
    expected: PrivateFileIdentity,
) -> None:
    _, actual = _read_private_regular_file(
        path,
        code="unsafe_private_config",
        maximum_bytes=MAX_CONFIG_BYTES,
    )
    if actual != expected:
        raise fail("private_config_identity_changed")


def load_config(path: Path) -> tuple[Config, str, PrivateFileIdentity]:
    payload, identity = _read_private_regular_file(
        path,
        code="unsafe_private_config",
        maximum_bytes=MAX_CONFIG_BYTES,
    )
    try:
        raw = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise fail("invalid_private_config_json") from exc
    document = _mapping(raw, "invalid_private_config")
    _exact_keys(
        document,
        {
            "schema_version",
            "run_id",
            "model",
            "runtime",
            "references",
            "targets",
            "matrix",
            "generation",
        },
        "invalid_private_config_keys",
    )
    if document["schema_version"] != CONFIG_SCHEMA_VERSION:
        raise fail("unsupported_private_config_schema")

    run_id = _string(document["run_id"], "invalid_run_id", maximum=64)
    if not RUN_ID_RE.fullmatch(run_id):
        raise fail("invalid_run_id")

    model_raw = _mapping(document["model"], "invalid_model_config")
    _exact_keys(
        model_raw,
        {"repo_id", "revision", "snapshot_tree_sha256", "output_sample_rate_hz"},
        "invalid_model_config_keys",
    )
    repo_id = _string(model_raw["repo_id"], "invalid_model_repo", maximum=200)
    if not MODEL_REPO_RE.fullmatch(repo_id):
        raise fail("invalid_model_repo")
    revision = _string(model_raw["revision"], "invalid_model_revision", maximum=64)
    if not REVISION_RE.fullmatch(revision):
        raise fail("invalid_model_revision")
    snapshot_hash = _string(
        model_raw["snapshot_tree_sha256"],
        "invalid_model_tree_hash",
        maximum=64,
    )
    if not SHA256_RE.fullmatch(snapshot_hash):
        raise fail("invalid_model_tree_hash")
    output_sample_rate_hz = _integer(
        model_raw["output_sample_rate_hz"],
        "invalid_output_sample_rate",
        8_000,
        192_000,
    )
    if output_sample_rate_hz != 24_000:
        raise fail("unsupported_qwen_output_sample_rate")
    model = ModelSpec(
        repo_id=repo_id,
        revision=revision,
        snapshot_tree_sha256=snapshot_hash,
        output_sample_rate_hz=output_sample_rate_hz,
    )

    runtime_raw = _mapping(document["runtime"], "invalid_runtime_config")
    _exact_keys(
        runtime_raw,
        {"python_implementation", "python_version", "platform", "packages"},
        "invalid_runtime_config_keys",
    )
    packages_raw = _mapping(runtime_raw["packages"], "invalid_runtime_packages")
    if not 1 <= len(packages_raw) <= 100:
        raise fail("invalid_runtime_packages")
    packages: dict[str, str] = {}
    for package, version in packages_raw.items():
        if not isinstance(package, str) or not PACKAGE_NAME_RE.fullmatch(package):
            raise fail("invalid_runtime_package_name")
        packages[package] = _string(
            version,
            "invalid_runtime_package_version",
            maximum=128,
        )
    if not REQUIRED_MLX_RUNTIME_PACKAGES.issubset(packages):
        raise fail("incomplete_mlx_runtime_packages")
    if packages["mlx-audio"] not in SUPPORTED_MLX_AUDIO_VERSIONS:
        raise fail("unsupported_mlx_audio_version")
    runtime = RuntimeFingerprint(
        python_implementation=_string(
            runtime_raw["python_implementation"],
            "invalid_python_implementation",
            maximum=64,
        ),
        python_version=_string(
            runtime_raw["python_version"], "invalid_python_version", maximum=64
        ),
        platform=_string(runtime_raw["platform"], "invalid_platform", maximum=512),
        packages=dict(sorted(packages.items())),
    )

    references_raw = document["references"]
    if not isinstance(references_raw, list) or not 1 <= len(references_raw) <= 32:
        raise fail("invalid_references")
    references: list[ReferenceSpec] = []
    for raw_reference in references_raw:
        value = _mapping(raw_reference, "invalid_reference")
        _exact_keys(
            value,
            {
                "reference_id",
                "relative_path",
                "audio_sha256",
                "sample_rate_hz",
                "channels",
                "sample_width_bits",
                "transcript",
            },
            "invalid_reference_keys",
        )
        reference_id = _string(
            value["reference_id"], "invalid_reference_id", maximum=48
        )
        if not SAFE_NAME_RE.fullmatch(reference_id):
            raise fail("invalid_reference_id")
        audio_hash = _string(
            value["audio_sha256"], "invalid_reference_hash", maximum=64
        )
        if not SHA256_RE.fullmatch(audio_hash):
            raise fail("invalid_reference_hash")
        relative_path = _string(
            value["relative_path"],
            "invalid_reference_path",
            maximum=1_024,
        )
        _safe_relative_path(relative_path, "invalid_reference_path")
        references.append(
            ReferenceSpec(
                reference_id=reference_id,
                relative_path=relative_path,
                audio_sha256=audio_hash,
                sample_rate_hz=_integer(
                    value["sample_rate_hz"],
                    "invalid_reference_sample_rate",
                    8_000,
                    192_000,
                ),
                channels=_integer(
                    value["channels"], "invalid_reference_channels", 1, 8
                ),
                sample_width_bits=_integer(
                    value["sample_width_bits"],
                    "invalid_reference_sample_width",
                    8,
                    32,
                ),
                transcript=_single_line_text(
                    value["transcript"],
                    "invalid_reference_transcript",
                    maximum=8_000,
                ),
            )
        )
    if len({value.reference_id for value in references}) != len(references):
        raise fail("duplicate_reference_id")
    if any(
        value.sample_rate_hz != model.output_sample_rate_hz
        or value.channels != 1
        or value.sample_width_bits != 16
        for value in references
    ):
        raise fail("unsupported_reference_wav_profile")

    targets_raw = document["targets"]
    if not isinstance(targets_raw, list) or not 1 <= len(targets_raw) <= 200:
        raise fail("invalid_targets")
    targets: list[TargetSpec] = []
    for raw_target in targets_raw:
        value = _mapping(raw_target, "invalid_target")
        _exact_keys(
            value,
            {"target_id", "language", "lang_code", "text"},
            "invalid_target_keys",
        )
        target_id = _string(value["target_id"], "invalid_target_id", maximum=48)
        if not SAFE_NAME_RE.fullmatch(target_id):
            raise fail("invalid_target_id")
        language = _string(value["language"], "invalid_target_language", maximum=16)
        if language not in LANGUAGE_TO_QWEN_LANG_CODE:
            raise fail("invalid_target_language")
        lang_code = _string(value["lang_code"], "invalid_target_lang_code", maximum=64)
        if lang_code != LANGUAGE_TO_QWEN_LANG_CODE[language]:
            raise fail("invalid_target_language_mapping")
        targets.append(
            TargetSpec(
                target_id=target_id,
                language=language,
                lang_code=lang_code,
                text=_single_line_text(
                    value["text"], "invalid_target_text", maximum=8_000
                ),
            )
        )
    if len({value.target_id for value in targets}) != len(targets):
        raise fail("duplicate_target_id")

    matrix_raw = _mapping(document["matrix"], "invalid_matrix")
    _exact_keys(
        matrix_raw,
        {"temperatures_milli", "seeds", "expected_item_count"},
        "invalid_matrix_keys",
    )
    temperatures_raw = matrix_raw["temperatures_milli"]
    seeds_raw = matrix_raw["seeds"]
    if (
        not isinstance(temperatures_raw, list)
        or not 1 <= len(temperatures_raw) <= 32
        or not isinstance(seeds_raw, list)
        or not 1 <= len(seeds_raw) <= 128
    ):
        raise fail("invalid_matrix_dimensions")
    temperatures = tuple(
        _integer(value, "invalid_temperature", 1, 2_000) for value in temperatures_raw
    )
    seeds = tuple(_integer(value, "invalid_seed", 0, 2**32 - 1) for value in seeds_raw)
    if len(set(temperatures)) != len(temperatures) or len(set(seeds)) != len(seeds):
        raise fail("duplicate_matrix_dimension")
    expected_item_count = _integer(
        matrix_raw["expected_item_count"],
        "invalid_expected_item_count",
        1,
        MAX_MATRIX_ITEMS,
    )
    actual_count = len(references) * len(targets) * len(temperatures) * len(seeds)
    if actual_count != expected_item_count:
        raise fail("matrix_item_count_mismatch")
    matrix = MatrixSpec(temperatures, seeds, expected_item_count)

    generation_raw = _mapping(document["generation"], "invalid_generation")
    _exact_keys(
        generation_raw,
        {
            "top_k",
            "top_p_milli",
            "repetition_penalty_requested_milli",
            "max_tokens",
            "stream",
        },
        "invalid_generation_keys",
    )
    if generation_raw["stream"] is not False:
        raise fail("streaming_is_not_supported")
    generation = GenerationSpec(
        top_k=_integer(generation_raw["top_k"], "invalid_top_k", 1, 10_000),
        top_p_milli=_integer(generation_raw["top_p_milli"], "invalid_top_p", 1, 1_000),
        repetition_penalty_requested_milli=_integer(
            generation_raw["repetition_penalty_requested_milli"],
            "invalid_repetition_penalty",
            1,
            10_000,
        ),
        max_tokens=_integer(
            generation_raw["max_tokens"], "invalid_max_tokens", 1, 100_000
        ),
        stream=False,
    )

    return (
        Config(
            run_id=run_id,
            model=model,
            runtime=runtime,
            references=tuple(references),
            targets=tuple(targets),
            matrix=matrix,
            generation=generation,
        ),
        identity.sha256,
        identity,
    )


def enforce_offline_environment() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def probe_runtime(package_names: Sequence[str]) -> RuntimeFingerprint:
    packages: dict[str, str] = {}
    for name in package_names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise fail("required_runtime_package_missing") from exc
    return RuntimeFingerprint(
        python_implementation=platform.python_implementation(),
        python_version=platform.python_version(),
        platform=platform.platform(),
        packages=dict(sorted(packages.items())),
    )


def validate_runtime(
    expected: RuntimeFingerprint,
    actual: RuntimeFingerprint,
) -> None:
    if (
        expected.python_implementation != actual.python_implementation
        or expected.python_version != actual.python_version
        or expected.platform != actual.platform
        or dict(expected.packages) != dict(actual.packages)
    ):
        raise fail("runtime_fingerprint_mismatch")


def _validate_directory(path: Path, *, private: bool, code: str) -> Path:
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise fail(code) from exc
    if not stat.S_ISDIR(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode):
        raise fail(code)
    if private and (
        stat.S_IMODE(metadata.st_mode) != 0o700 or not _owned_by_current_euid(metadata)
    ):
        raise fail(code)
    return path.resolve(strict=True)


def _reject_broad_root(path: Path, code: str) -> None:
    filesystem_root = Path(path.anchor).resolve()
    user_root = Path.home().resolve()
    if path in {filesystem_root, user_root}:
        raise fail(code)


def _safe_relative_path(value: str, code: str) -> PurePosixPath:
    if "\\" in value or PATH_CONTROL_RE.search(value):
        raise fail(code)
    relative = PurePosixPath(value)
    if (
        value != relative.as_posix()
        or relative.is_absolute()
        or not relative.parts
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise fail(code)
    return relative


def resolve_private_input(root: Path, relative_value: str) -> Path:
    relative = _safe_relative_path(relative_value, "unsafe_reference_path")
    current = root
    for index, part in enumerate(relative.parts):
        current = current / part
        try:
            metadata = current.lstat()
        except OSError as exc:
            raise fail("reference_file_missing") from exc
        if stat.S_ISLNK(metadata.st_mode):
            raise fail("reference_symlink_rejected")
        if index < len(relative.parts) - 1 and (
            not stat.S_ISDIR(metadata.st_mode)
            or stat.S_IMODE(metadata.st_mode) != 0o700
            or not _owned_by_current_euid(metadata)
        ):
            raise fail("unsafe_reference_directory")
    resolved = current.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise fail("reference_path_escape")
    return _validate_private_regular_file(resolved, "unsafe_reference_file")


def _read_private_relative_regular_file(
    root: Path,
    relative_value: str,
    *,
    maximum_bytes: int,
    code: str,
    too_large_code: str,
) -> tuple[bytes, PrivateFileIdentity]:
    """Open a private relative file component-by-component without symlink races."""

    resolved_root = _validate_directory(root, private=True, code=code)
    relative = _safe_relative_path(relative_value, code)
    directory_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        directory_descriptor = os.open(resolved_root, directory_flags)
    except OSError as exc:
        raise fail(code) from exc
    try:
        root_metadata = os.fstat(directory_descriptor)
        if (
            not stat.S_ISDIR(root_metadata.st_mode)
            or stat.S_IMODE(root_metadata.st_mode) != 0o700
            or not _owned_by_current_euid(root_metadata)
        ):
            raise fail(code)
        for part in relative.parts[:-1]:
            try:
                child_descriptor = os.open(
                    part,
                    directory_flags,
                    dir_fd=directory_descriptor,
                )
            except OSError as exc:
                raise fail("unsafe_reference_directory") from exc
            child_metadata = os.fstat(child_descriptor)
            if (
                not stat.S_ISDIR(child_metadata.st_mode)
                or stat.S_IMODE(child_metadata.st_mode) != 0o700
                or not _owned_by_current_euid(child_metadata)
            ):
                os.close(child_descriptor)
                raise fail("unsafe_reference_directory")
            os.close(directory_descriptor)
            directory_descriptor = child_descriptor

        final_name = relative.parts[-1]
        try:
            before = os.stat(
                final_name,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
        except OSError as exc:
            raise fail(code) from exc
        if stat.S_ISLNK(before.st_mode):
            raise fail("reference_symlink_rejected")
        file_flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        try:
            file_descriptor = os.open(
                final_name,
                file_flags,
                dir_fd=directory_descriptor,
            )
        except OSError as exc:
            raise fail(code) from exc
        try:
            opened = os.fstat(file_descriptor)
            if (
                not stat.S_ISREG(opened.st_mode)
                or stat.S_IMODE(opened.st_mode) != 0o600
                or not _owned_by_current_euid(opened)
                or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino)
            ):
                raise fail(code)
            if opened.st_size > maximum_bytes:
                raise fail(too_large_code)
            with os.fdopen(file_descriptor, "rb") as handle:
                file_descriptor = -1
                payload = handle.read(maximum_bytes + 1)
                after = os.fstat(handle.fileno())
        finally:
            if file_descriptor >= 0:
                os.close(file_descriptor)
        if (
            len(payload) > maximum_bytes
            or len(payload) != opened.st_size
            or (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mode,
                after.st_mtime_ns,
                after.st_ctime_ns,
            )
            != (
                opened.st_dev,
                opened.st_ino,
                opened.st_size,
                opened.st_mode,
                opened.st_mtime_ns,
                opened.st_ctime_ns,
            )
            or not _owned_by_current_euid(after)
        ):
            raise fail(code)
        return payload, PrivateFileIdentity(
            device=opened.st_dev,
            inode=opened.st_ino,
            mode=stat.S_IMODE(opened.st_mode),
            byte_size=opened.st_size,
            sha256=sha256_bytes(payload),
        )
    finally:
        os.close(directory_descriptor)


def _canonical_wav_artifact(
    payload: bytes,
    identity: PrivateFileIdentity,
    *,
    expected_sha256: str | None,
    sample_rate_hz: int,
    channels: int,
    sample_width_bits: int,
) -> dict[str, Any]:
    if len(payload) < 44 or payload[:4] != b"RIFF" or payload[8:12] != b"WAVE":
        raise fail("invalid_wav")
    riff_size = struct.unpack_from("<I", payload, 4)[0]
    if riff_size != len(payload) - 8:
        raise fail("noncanonical_wav")
    if payload[12:16] != b"fmt " or struct.unpack_from("<I", payload, 16)[0] != 16:
        raise fail("noncanonical_wav")
    if payload[36:40] != b"data":
        raise fail("noncanonical_wav")
    data_size = struct.unpack_from("<I", payload, 40)[0]
    if len(payload) != 44 + data_size:
        raise fail("noncanonical_wav")
    (
        audio_format,
        actual_channels,
        actual_rate,
        byte_rate,
        block_align,
        bits_per_sample,
    ) = struct.unpack_from("<HHIIHH", payload, 20)
    expected_block_align = actual_channels * (bits_per_sample // 8)
    if (
        audio_format != 1
        or actual_channels != channels
        or actual_rate != sample_rate_hz
        or bits_per_sample != sample_width_bits
        or bits_per_sample % 8 != 0
        or block_align != expected_block_align
        or byte_rate != actual_rate * block_align
        or data_size <= 0
        or block_align <= 0
        or data_size % block_align != 0
    ):
        raise fail("wav_format_mismatch")
    frame_count = data_size // block_align
    if frame_count > actual_rate * MAX_WAV_DURATION_SECONDS:
        raise fail("wav_safety_limit_exceeded")
    actual_hash = identity.sha256
    if expected_sha256 is not None and actual_hash != expected_sha256:
        raise fail("wav_hash_mismatch")
    return {
        "sha256": actual_hash,
        "byte_size": identity.byte_size,
        "sample_rate_hz": actual_rate,
        "channels": actual_channels,
        "sample_width_bits": bits_per_sample,
        "frame_count": frame_count,
        "duration_seconds": round(frame_count / actual_rate, 6),
    }


def _inspect_wav_snapshot(
    path: Path,
    *,
    expected_sha256: str | None,
    sample_rate_hz: int,
    channels: int,
    sample_width_bits: int,
    fsync_snapshot: bool = False,
) -> tuple[dict[str, Any], bytes]:
    payload, identity = _read_private_regular_file(
        path,
        code="unsafe_wav_file",
        maximum_bytes=MAX_WAV_BYTES,
        too_large_code="wav_safety_limit_exceeded",
        fsync_snapshot=fsync_snapshot,
    )
    return (
        _canonical_wav_artifact(
            payload,
            identity,
            expected_sha256=expected_sha256,
            sample_rate_hz=sample_rate_hz,
            channels=channels,
            sample_width_bits=sample_width_bits,
        ),
        payload,
    )


def _inspect_relative_wav_snapshot(
    root: Path,
    relative_value: str,
    *,
    expected_sha256: str | None,
    sample_rate_hz: int,
    channels: int,
    sample_width_bits: int,
) -> tuple[dict[str, Any], bytes]:
    payload, identity = _read_private_relative_regular_file(
        root,
        relative_value,
        maximum_bytes=MAX_WAV_BYTES,
        code="unsafe_reference_file",
        too_large_code="wav_safety_limit_exceeded",
    )
    return (
        _canonical_wav_artifact(
            payload,
            identity,
            expected_sha256=expected_sha256,
            sample_rate_hz=sample_rate_hz,
            channels=channels,
            sample_width_bits=sample_width_bits,
        ),
        payload,
    )


def inspect_wav(
    path: Path,
    *,
    expected_sha256: str | None,
    sample_rate_hz: int,
    channels: int,
    sample_width_bits: int,
) -> dict[str, Any]:
    artifact, _ = _inspect_wav_snapshot(
        path,
        expected_sha256=expected_sha256,
        sample_rate_hz=sample_rate_hz,
        channels=channels,
        sample_width_bits=sample_width_bits,
    )
    return artifact


def model_snapshot_tree_sha256(snapshot: Path, cache_root: Path) -> str:
    cache = _validate_directory(
        cache_root, private=True, code="unsafe_model_cache_root"
    )
    _reject_broad_root(cache, "model_cache_root_too_broad")
    try:
        snapshot_metadata = snapshot.lstat()
    except OSError as exc:
        raise fail("model_snapshot_missing") from exc
    if not stat.S_ISDIR(snapshot_metadata.st_mode) or stat.S_ISLNK(
        snapshot_metadata.st_mode
    ):
        raise fail("unsafe_model_snapshot")
    resolved_snapshot = snapshot.resolve(strict=True)
    if not resolved_snapshot.is_relative_to(cache):
        raise fail("model_snapshot_path_escape")

    digest = hashlib.sha256()
    file_count = 0
    pending: list[tuple[Path, PurePosixPath]] = [
        (resolved_snapshot, PurePosixPath("."))
    ]
    while pending:
        directory, relative_directory = pending.pop()
        entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        for entry in entries:
            relative = (
                PurePosixPath(entry.name)
                if relative_directory == PurePosixPath(".")
                else relative_directory / entry.name
            )
            metadata = entry.stat(follow_symlinks=False)
            path = Path(entry.path)
            if stat.S_ISDIR(metadata.st_mode):
                digest.update(
                    canonical_json_bytes(
                        {"kind": "directory", "path": relative.as_posix()}
                    )
                )
                pending.append((path, relative))
                continue
            if stat.S_ISLNK(metadata.st_mode):
                try:
                    target = path.resolve(strict=True)
                    target_metadata = target.stat()
                except OSError as exc:
                    raise fail("dangling_model_snapshot_symlink") from exc
                if not target.is_relative_to(cache) or not stat.S_ISREG(
                    target_metadata.st_mode
                ):
                    raise fail("model_snapshot_symlink_escape")
                source = target
                size = target_metadata.st_size
            elif stat.S_ISREG(metadata.st_mode):
                source = path
                size = metadata.st_size
            else:
                raise fail("unsupported_model_snapshot_entry")
            content_hash = sha256_file(source)
            digest.update(
                canonical_json_bytes(
                    {
                        "kind": "file",
                        "path": relative.as_posix(),
                        "size": size,
                        "sha256": content_hash,
                    }
                )
            )
            file_count += 1
    if file_count == 0:
        raise fail("empty_model_snapshot")
    return digest.hexdigest()


def validate_model_snapshot(
    spec: ModelSpec,
    snapshot: Path,
    cache_root: Path,
) -> tuple[Path, str]:
    if snapshot.name != spec.revision:
        raise fail("model_snapshot_revision_mismatch")
    actual_hash = model_snapshot_tree_sha256(snapshot, cache_root)
    if actual_hash != spec.snapshot_tree_sha256:
        raise fail("model_snapshot_hash_mismatch")
    return snapshot.resolve(strict=True), actual_hash


def generation_settings(spec: GenerationSpec) -> dict[str, Any]:
    return {
        "top_k": spec.top_k,
        "top_p_milli": spec.top_p_milli,
        "repetition_penalty_requested_milli": (spec.repetition_penalty_requested_milli),
        "repetition_penalty_effective_icl_minimum_milli": (
            spec.repetition_penalty_effective_icl_minimum_milli
        ),
        "max_tokens": spec.max_tokens,
        "stream": spec.stream,
    }


def build_plan(config: Config) -> tuple[tuple[PlanItem, ...], str]:
    settings = generation_settings(config.generation)
    identity_provenance = {
        "runner_contract_version": RUNNER_CONTRACT_VERSION,
        "runtime": _runtime_document(config.runtime),
    }
    items: list[PlanItem] = []
    issued: set[str] = set()
    ordinal = 0
    for reference in config.references:
        for target in config.targets:
            for temperature_milli in config.matrix.temperatures_milli:
                for seed in config.matrix.seeds:
                    ordinal += 1
                    identity = {
                        **identity_provenance,
                        "model_repo": config.model.repo_id,
                        "model_revision": config.model.revision,
                        "model_tree_sha256": config.model.snapshot_tree_sha256,
                        "reference_audio_sha256": reference.audio_sha256,
                        "reference_transcript_sha256": text_sha256(
                            reference.transcript
                        ),
                        "target_text_sha256": text_sha256(target.text),
                        "language": target.language,
                        "lang_code": target.lang_code,
                        "temperature_milli": temperature_milli,
                        "seed": seed,
                        "generation": settings,
                    }
                    identity_hash = sha256_bytes(canonical_json_bytes(identity))
                    sample_id = f"qzs_{identity_hash[:32]}"
                    if sample_id in issued:
                        raise fail("duplicate_stable_sample_id")
                    issued.add(sample_id)
                    item_document = {
                        **identity_provenance,
                        "ordinal": ordinal,
                        "sample_id": sample_id,
                        "reference_id": reference.reference_id,
                        "reference_audio_sha256": reference.audio_sha256,
                        "reference_transcript_sha256": text_sha256(
                            reference.transcript
                        ),
                        "target_id": target.target_id,
                        "target_text_sha256": text_sha256(target.text),
                        "language": target.language,
                        "lang_code": target.lang_code,
                        "temperature_milli": temperature_milli,
                        "seed": seed,
                        "generation": settings,
                    }
                    plan_item_hash = sha256_bytes(canonical_json_bytes(item_document))
                    items.append(
                        PlanItem(
                            ordinal=ordinal,
                            sample_id=sample_id,
                            plan_item_sha256=plan_item_hash,
                            reference_id=reference.reference_id,
                            reference_audio_sha256=reference.audio_sha256,
                            reference_transcript_sha256=text_sha256(
                                reference.transcript
                            ),
                            target_id=target.target_id,
                            target_text_sha256=text_sha256(target.text),
                            language=target.language,
                            lang_code=target.lang_code,
                            temperature_milli=temperature_milli,
                            seed=seed,
                        )
                    )
    if len(items) != config.matrix.expected_item_count:
        raise fail("planned_matrix_count_mismatch")
    digest_document = {
        **identity_provenance,
        "items": [plan_item_public_document(item, config.generation) for item in items],
    }
    return tuple(items), sha256_bytes(canonical_json_bytes(digest_document))


def plan_item_public_document(
    item: PlanItem,
    generation: GenerationSpec,
) -> dict[str, Any]:
    return {
        "ordinal": item.ordinal,
        "sample_id": item.sample_id,
        "plan_item_sha256": item.plan_item_sha256,
        "reference_id": item.reference_id,
        "reference_audio_sha256": item.reference_audio_sha256,
        "reference_transcript_sha256": item.reference_transcript_sha256,
        "target_id": item.target_id,
        "target_text_sha256": item.target_text_sha256,
        "language": item.language,
        "lang_code": item.lang_code,
        "temperature_milli": item.temperature_milli,
        "seed": item.seed,
        "generation": generation_settings(generation),
    }


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_rename_noreplace(
    source: Path,
    destination: Path,
    *,
    collision_code: str,
) -> None:
    """Atomically rename within one private directory without replacement."""

    try:
        source_parent = source.parent.resolve(strict=True)
        destination_parent = destination.parent.resolve(strict=True)
    except OSError as exc:
        raise fail("atomic_noreplace_parent_missing") from exc
    if source_parent != destination_parent:
        raise fail("atomic_noreplace_cross_directory")
    _validate_directory(
        source_parent,
        private=True,
        code="unsafe_atomic_noreplace_parent",
    )
    directory_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        directory_descriptor = os.open(source_parent, directory_flags)
    except OSError as exc:
        raise fail("atomic_noreplace_parent_open_failed") from exc
    result = -1
    try:
        parent_metadata = os.fstat(directory_descriptor)
        if (
            not stat.S_ISDIR(parent_metadata.st_mode)
            or stat.S_IMODE(parent_metadata.st_mode) != 0o700
            or not _owned_by_current_euid(parent_metadata)
        ):
            raise fail("unsafe_atomic_noreplace_parent")
        try:
            libc = ctypes.CDLL(None, use_errno=True)
        except OSError as exc:  # pragma: no cover - platform loader failure
            raise fail("atomic_noreplace_unsupported") from exc
        source_name = os.fsencode(source.name)
        destination_name = os.fsencode(destination.name)
        ctypes.set_errno(0)
        if sys.platform == "darwin":
            rename_function = getattr(libc, "renamex_np", None)
            if rename_function is None:
                raise fail("atomic_noreplace_unsupported")
            rename_function.argtypes = (
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_uint,
            )
            rename_function.restype = ctypes.c_int
            result = rename_function(
                os.fsencode(source_parent / os.fsdecode(source_name)),
                os.fsencode(destination_parent / os.fsdecode(destination_name)),
                0x00000004,  # RENAME_EXCL
            )
        elif sys.platform.startswith("linux"):
            rename_function = getattr(libc, "renameat2", None)
            if rename_function is None:
                raise fail("atomic_noreplace_unsupported")
            rename_function.argtypes = (
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint,
            )
            rename_function.restype = ctypes.c_int
            result = rename_function(
                directory_descriptor,
                source_name,
                directory_descriptor,
                destination_name,
                0x00000001,  # RENAME_NOREPLACE
            )
        else:  # pragma: no cover - runner supports macOS and Linux only
            raise fail("atomic_noreplace_unsupported")
        if result != 0:
            error_number = ctypes.get_errno()
            if error_number in {errno.EEXIST, errno.ENOTEMPTY}:
                raise fail(collision_code)
            unsupported_errors = {
                errno.EINVAL,
                errno.ENOSYS,
                getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
                errno.EOPNOTSUPP,
            }
            if error_number in unsupported_errors:
                raise fail("atomic_noreplace_unsupported")
            raise fail("atomic_noreplace_failed")
        os.fsync(directory_descriptor)
    finally:
        os.close(directory_descriptor)


def _fsync_private_regular_file(path: Path, code: str) -> None:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise fail(code) from exc
    try:
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or stat.S_IMODE(metadata.st_mode) != 0o600
            or not _owned_by_current_euid(metadata)
        ):
            raise fail(code)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _directory_is_empty(path: Path) -> bool:
    with os.scandir(path) as entries:
        return next(entries, None) is None


def _remove_known_temporary(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return
    metadata = path.lstat()
    if (
        not stat.S_ISREG(metadata.st_mode)
        or stat.S_ISLNK(metadata.st_mode)
        or stat.S_IMODE(metadata.st_mode) != 0o600
        or not _owned_by_current_euid(metadata)
    ):
        raise fail("unsafe_temporary_output")
    path.unlink()


def atomic_write(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    _remove_known_temporary(temporary)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(temporary, flags, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    os.replace(temporary, path)
    os.chmod(path, 0o600)
    _fsync_directory(path.parent)


def _atomic_write_new(path: Path, payload: bytes, *, collision_code: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    _remove_known_temporary(temporary)
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    descriptor = os.open(temporary, flags, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    _atomic_rename_noreplace(
        temporary,
        path,
        collision_code=collision_code,
    )


def _create_private_empty_file(path: Path, code: str) -> None:
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        descriptor = os.open(path, flags, 0o600)
    except OSError as exc:
        raise fail(code) from exc
    try:
        os.fchmod(descriptor, 0o600)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    _fsync_directory(path.parent)


def load_json_file(path: Path, code: str) -> dict[str, Any]:
    payload, _ = _read_private_regular_file(
        path,
        code=code,
        maximum_bytes=MAX_RUN_DOCUMENT_BYTES,
        too_large_code="private_run_document_too_large",
    )
    try:
        result = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise fail(code) from exc
    return _mapping(result, code)


def _state_document(
    config: Config,
    config_sha256: str,
    plan_sha256: str,
    model_tree_sha256: str,
    runner_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": STATE_SCHEMA_VERSION,
        "runner_contract_version": RUNNER_CONTRACT_VERSION,
        "runner_sha256": runner_sha256,
        "run_id": config.run_id,
        "config_sha256": config_sha256,
        "plan_sha256": plan_sha256,
        "model_tree_sha256": model_tree_sha256,
        "expected_item_count": config.matrix.expected_item_count,
    }


def prepare_staging(
    output_root: Path,
    expected_state: Mapping[str, Any],
) -> Path:
    staging = output_root / f".{expected_state['run_id']}.staging"
    initializing = output_root / f".{expected_state['run_id']}.staging.init"
    if staging.exists() or staging.is_symlink():
        if initializing.exists() or initializing.is_symlink():
            raise fail("conflicting_staging_initialization")
        _validate_directory(staging, private=True, code="unsafe_resume_staging")
        state = load_json_file(
            staging / "run-state.private.json", "invalid_resume_state"
        )
        if not _strict_json_equal(state, expected_state):
            raise fail("resume_state_mismatch")
    else:
        if initializing.exists() or initializing.is_symlink():
            _validate_directory(
                initializing,
                private=True,
                code="unsafe_staging_initialization",
            )
        else:
            initializing.mkdir(mode=0o700)
            os.chmod(initializing, 0o700)
            _fsync_directory(output_root)

        temporary_state_name = ".run-state.private.json.tmp"
        allowed_entries = {"audio", "items", "run-state.private.json"}
        observed_entries: set[str] = set()
        with os.scandir(initializing) as entries:
            for entry in entries:
                observed_entries.add(entry.name)
                if entry.name not in {*allowed_entries, temporary_state_name}:
                    raise fail("unexpected_staging_initialization_entry")
                metadata = entry.stat(follow_symlinks=False)
                if entry.name in {"audio", "items"}:
                    if (
                        not stat.S_ISDIR(metadata.st_mode)
                        or stat.S_ISLNK(metadata.st_mode)
                        or stat.S_IMODE(metadata.st_mode) != 0o700
                        or not _owned_by_current_euid(metadata)
                        or not _directory_is_empty(Path(entry.path))
                    ):
                        raise fail("unsafe_staging_initialization")
                elif entry.name == temporary_state_name:
                    if (
                        not stat.S_ISREG(metadata.st_mode)
                        or stat.S_ISLNK(metadata.st_mode)
                        or stat.S_IMODE(metadata.st_mode) != 0o600
                        or not _owned_by_current_euid(metadata)
                    ):
                        raise fail("unsafe_staging_initialization")
                elif (
                    not stat.S_ISREG(metadata.st_mode)
                    or stat.S_ISLNK(metadata.st_mode)
                    or stat.S_IMODE(metadata.st_mode) != 0o600
                    or not _owned_by_current_euid(metadata)
                    or not _strict_json_equal(
                        load_json_file(Path(entry.path), "invalid_initial_state"),
                        expected_state,
                    )
                ):
                    raise fail("invalid_initial_state")

        reachable_prefixes = (
            set(),
            {"audio"},
            {"audio", "items"},
            {"audio", "items", temporary_state_name},
            allowed_entries,
        )
        if observed_entries not in reachable_prefixes:
            raise fail("invalid_staging_initialization_prefix")
        if temporary_state_name in observed_entries:
            _remove_known_temporary(initializing / temporary_state_name)
            _fsync_directory(initializing)

        for name in ("audio", "items"):
            child = initializing / name
            if not child.exists():
                child.mkdir(mode=0o700)
                os.chmod(child, 0o700)
                _fsync_directory(child)
                _fsync_directory(initializing)
        state_path = initializing / "run-state.private.json"
        if not state_path.exists():
            atomic_write(
                state_path,
                canonical_json_bytes(expected_state, pretty=True),
            )
        _fsync_directory(initializing)
        _atomic_rename_noreplace(
            initializing,
            staging,
            collision_code="staging_destination_collision",
        )
    _validate_directory(staging / "audio", private=True, code="unsafe_audio_staging")
    _validate_directory(staging / "items", private=True, code="unsafe_item_staging")
    return staging


@contextmanager
def exclusive_run_lock(output_root: Path, run_id: str):
    """Serialize publishers without relying on a stale PID-file protocol."""

    lock_path = output_root / f".{run_id}.lock"
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(lock_path, flags, 0o600)
    except OSError as exc:
        raise fail("run_lock_open_failed") from exc
    try:
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or stat.S_IMODE(metadata.st_mode) != 0o600
            or not _owned_by_current_euid(metadata)
        ):
            raise fail("unsafe_run_lock")
        os.fchmod(descriptor, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise fail("concurrent_run_in_progress") from exc
        yield
    finally:
        os.close(descriptor)


@contextmanager
def _suppress_backend_output():
    """Discard Python- and native-level stdout/stderr from third-party code."""

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (AttributeError, OSError):
            pass
    saved_stdout = os.dup(1)
    saved_stderr = os.dup(2)
    sink = os.open(os.devnull, os.O_WRONLY | getattr(os, "O_CLOEXEC", 0))
    try:
        os.dup2(sink, 1)
        os.dup2(sink, 2)
        text_stdout = io.TextIOWrapper(
            io.FileIO(os.dup(sink), "w"),
            encoding="utf-8",
            write_through=True,
        )
        text_stderr = io.TextIOWrapper(
            io.FileIO(os.dup(sink), "w"),
            encoding="utf-8",
            write_through=True,
        )
        with (
            text_stdout,
            text_stderr,
            redirect_stdout(text_stdout),
            redirect_stderr(text_stderr),
        ):
            yield
    finally:
        try:
            libc = ctypes.CDLL(None)
            flush = libc.fflush
            flush.argtypes = (ctypes.c_void_p,)
            flush.restype = ctypes.c_int
            flush(None)
        except (AttributeError, OSError):
            pass
        os.dup2(saved_stdout, 1)
        os.dup2(saved_stderr, 2)
        os.close(sink)
        os.close(saved_stdout)
        os.close(saved_stderr)


def _validate_backend_metrics(value: Mapping[str, Any]) -> dict[str, Any]:
    allowed = {
        "wall_latency_seconds",
        "processing_time_seconds",
        "token_count",
        "peak_memory_gb",
    }
    if (
        not isinstance(value, Mapping)
        or "wall_latency_seconds" not in value
        or not set(value).issubset(allowed)
    ):
        raise fail("invalid_backend_metrics")
    result: dict[str, Any] = {}
    for key, child in value.items():
        if key == "token_count":
            result[key] = _integer(child, "invalid_backend_metrics", 0, 10_000_000)
        else:
            if (
                isinstance(child, bool)
                or not isinstance(child, (int, float))
                or not math.isfinite(child)
                or child < 0
            ):
                raise fail("invalid_backend_metrics")
            result[key] = round(float(child), 6)
    return dict(sorted(result.items()))


def item_receipt(
    item: PlanItem,
    generation: GenerationSpec,
    artifact: Mapping[str, Any],
    runtime_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": ITEM_SCHEMA_VERSION,
        **plan_item_public_document(item, generation),
        "artifact": dict(artifact),
        "runtime": _validate_backend_metrics(runtime_metrics),
    }


def _expected_receipt_prefix(
    item: PlanItem, generation: GenerationSpec
) -> dict[str, Any]:
    return {
        "schema_version": ITEM_SCHEMA_VERSION,
        **plan_item_public_document(item, generation),
    }


def validate_receipt(
    receipt: Mapping[str, Any],
    item: PlanItem,
    generation: GenerationSpec,
    wav_path: Path,
    output_sample_rate_hz: int,
) -> dict[str, Any]:
    expected_prefix = _expected_receipt_prefix(item, generation)
    if set(receipt) != {*expected_prefix, "artifact", "runtime"} or any(
        not _strict_json_equal(receipt.get(key), value)
        for key, value in expected_prefix.items()
    ):
        raise fail("resume_receipt_mismatch")
    artifact = _mapping(receipt.get("artifact"), "invalid_item_artifact")
    _exact_keys(
        artifact,
        {
            "relative_path",
            "sha256",
            "byte_size",
            "sample_rate_hz",
            "channels",
            "sample_width_bits",
            "frame_count",
            "duration_seconds",
        },
        "invalid_item_artifact_keys",
    )
    expected_relative = f"audio/{item.sample_id}.wav"
    if artifact.get("relative_path") != expected_relative:
        raise fail("resume_artifact_path_mismatch")
    verified = inspect_wav(
        wav_path,
        expected_sha256=artifact.get("sha256"),
        sample_rate_hz=output_sample_rate_hz,
        channels=1,
        sample_width_bits=16,
    )
    if not _strict_json_equal(
        artifact,
        {"relative_path": expected_relative, **verified},
    ):
        raise fail("resume_artifact_mismatch")
    runtime_metrics = _mapping(receipt.get("runtime"), "invalid_item_runtime")
    normalized_metrics = _validate_backend_metrics(runtime_metrics)
    if not _strict_json_equal(runtime_metrics, normalized_metrics):
        raise fail("noncanonical_item_runtime")
    return dict(receipt)


def _reference_inventory(config: Config, input_root: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for reference in config.references:
        artifact, _ = _inspect_relative_wav_snapshot(
            input_root,
            reference.relative_path,
            expected_sha256=reference.audio_sha256,
            sample_rate_hz=reference.sample_rate_hz,
            channels=reference.channels,
            sample_width_bits=reference.sample_width_bits,
        )
        result[reference.reference_id] = {
            "artifact": artifact,
            "transcript_sha256": text_sha256(reference.transcript),
        }
    return result


def _reference_cache_path(staging: Path) -> Path:
    return staging / ".references.private"


def _scan_reference_cache(
    cache: Path,
    expected_names: set[str],
) -> set[str]:
    _validate_directory(cache, private=True, code="unsafe_reference_cache")
    observed: set[str] = set()
    with os.scandir(cache) as entries:
        for entry in entries:
            if entry.name not in expected_names:
                raise fail("unexpected_reference_cache_entry")
            metadata = entry.stat(follow_symlinks=False)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or stat.S_ISLNK(metadata.st_mode)
                or stat.S_IMODE(metadata.st_mode) != 0o600
                or not _owned_by_current_euid(metadata)
            ):
                raise fail("unsafe_reference_cache_entry")
            observed.add(entry.name)
    return observed


def _prepare_pinned_references(
    staging: Path,
    config: Config,
    input_root: Path,
) -> dict[str, dict[str, Any]]:
    cache = _reference_cache_path(staging)
    if cache.exists() or cache.is_symlink():
        _validate_directory(cache, private=True, code="unsafe_reference_cache")
    else:
        cache.mkdir(mode=0o700)
        os.chmod(cache, 0o700)
        _fsync_directory(staging)
    expected_names = {
        f"{reference.reference_id}.wav" for reference in config.references
    }
    for name in expected_names:
        _remove_known_temporary(cache / f".{name}.tmp")
    observed = _scan_reference_cache(cache, expected_names)
    result: dict[str, dict[str, Any]] = {}
    for reference in config.references:
        name = f"{reference.reference_id}.wav"
        cache_path = cache / name
        if name in observed:
            artifact = inspect_wav(
                cache_path,
                expected_sha256=reference.audio_sha256,
                sample_rate_hz=reference.sample_rate_hz,
                channels=reference.channels,
                sample_width_bits=reference.sample_width_bits,
            )
        else:
            source_artifact, payload = _inspect_relative_wav_snapshot(
                input_root,
                reference.relative_path,
                expected_sha256=reference.audio_sha256,
                sample_rate_hz=reference.sample_rate_hz,
                channels=reference.channels,
                sample_width_bits=reference.sample_width_bits,
            )
            _atomic_write_new(
                cache_path,
                payload,
                collision_code="reference_cache_collision",
            )
            artifact = inspect_wav(
                cache_path,
                expected_sha256=reference.audio_sha256,
                sample_rate_hz=reference.sample_rate_hz,
                channels=reference.channels,
                sample_width_bits=reference.sample_width_bits,
            )
            if not _strict_json_equal(artifact, source_artifact):
                raise fail("reference_cache_snapshot_mismatch")
        result[reference.reference_id] = {
            "path": cache_path,
            "artifact": artifact,
            "transcript_sha256": text_sha256(reference.transcript),
        }
    if _scan_reference_cache(cache, expected_names) != expected_names:
        raise fail("incomplete_reference_cache")
    return result


def _remove_pinned_reference_cache(staging: Path, config: Config) -> None:
    cache = _reference_cache_path(staging)
    expected_names = {
        f"{reference.reference_id}.wav" for reference in config.references
    }
    if _scan_reference_cache(cache, expected_names) != expected_names:
        raise fail("incomplete_reference_cache")
    references_by_name = {
        f"{reference.reference_id}.wav": reference for reference in config.references
    }
    for name in sorted(expected_names):
        reference = references_by_name[name]
        path = cache / name
        inspect_wav(
            path,
            expected_sha256=reference.audio_sha256,
            sample_rate_hz=reference.sample_rate_hz,
            channels=reference.channels,
            sample_width_bits=reference.sample_width_bits,
        )
        path.unlink()
    _fsync_directory(cache)
    cache.rmdir()
    _fsync_directory(staging)


def _item_paths(staging: Path, item: PlanItem) -> tuple[Path, Path, Path]:
    wav_path = staging / "audio" / f"{item.sample_id}.wav"
    receipt_path = staging / "items" / f"{item.sample_id}.json"
    temporary_path = staging / "audio" / f".{item.sample_id}.pending.wav"
    return wav_path, receipt_path, temporary_path


def _collect_completed(
    staging: Path,
    plan: Sequence[PlanItem],
    config: Config,
) -> tuple[dict[str, dict[str, Any]], list[PlanItem], int]:
    receipts: dict[str, dict[str, Any]] = {}
    pending: list[PlanItem] = []
    recovered_orphans = 0
    for item in plan:
        wav_path, receipt_path, temporary_path = _item_paths(staging, item)
        _remove_known_temporary(temporary_path)
        receipt_exists = receipt_path.exists() or receipt_path.is_symlink()
        wav_exists = wav_path.exists() or wav_path.is_symlink()
        if receipt_exists:
            receipt = load_json_file(receipt_path, "invalid_item_receipt")
            if not wav_exists:
                raise fail("completed_item_wav_missing")
            receipts[item.sample_id] = validate_receipt(
                receipt,
                item,
                config.generation,
                wav_path,
                config.model.output_sample_rate_hz,
            )
        elif wav_exists:
            # A crash can occur after the WAV rename and before its signed receipt.
            # Such a WAV is not considered complete because there is no expected
            # hash to reverify. Validate its type, remove only this known staging
            # artifact, and regenerate it under the locked plan.
            inspect_wav(
                wav_path,
                expected_sha256=None,
                sample_rate_hz=config.model.output_sample_rate_hz,
                channels=1,
                sample_width_bits=16,
            )
            wav_path.unlink()
            _fsync_directory(wav_path.parent)
            pending.append(item)
            recovered_orphans += 1
        else:
            pending.append(item)
    return receipts, pending, recovered_orphans


def _generation_request(
    item: PlanItem,
    config: Config,
    references: Mapping[str, Mapping[str, Any]],
) -> GenerationRequest:
    reference = next(
        value for value in config.references if value.reference_id == item.reference_id
    )
    target = next(
        value for value in config.targets if value.target_id == item.target_id
    )
    return GenerationRequest(
        sample_id=item.sample_id,
        reference_path=references[item.reference_id]["path"],
        reference_text=reference.transcript,
        target_text=target.text,
        lang_code=target.lang_code,
        temperature=item.temperature_milli / 1_000,
        top_k=config.generation.top_k,
        top_p=config.generation.top_p_milli / 1_000,
        repetition_penalty=(
            config.generation.repetition_penalty_effective_icl_minimum_milli / 1_000
        ),
        max_tokens=config.generation.max_tokens,
        stream=False,
        seed=item.seed,
    )


def _generate_pending(
    staging: Path,
    pending: Sequence[PlanItem],
    receipts: dict[str, dict[str, Any]],
    config: Config,
    references: Mapping[str, Mapping[str, Any]],
    backend: SynthesisBackend,
) -> int:
    if not pending:
        return 0
    generated = 0
    for item in pending:
        wav_path, receipt_path, temporary_path = _item_paths(staging, item)
        if wav_path.exists() or receipt_path.exists() or temporary_path.exists():
            raise fail("pending_item_collision")
        _create_private_empty_file(temporary_path, "pending_wav_create_failed")
        started = time.perf_counter()
        with _suppress_backend_output():
            backend_metrics = backend.synthesize(
                _generation_request(item, config, references),
                temporary_path,
            )
        metadata = temporary_path.lstat()
        if (
            not stat.S_ISREG(metadata.st_mode)
            or stat.S_ISLNK(metadata.st_mode)
            or stat.S_IMODE(metadata.st_mode) != 0o600
            or not _owned_by_current_euid(metadata)
        ):
            raise fail("backend_output_is_not_regular")
        artifact, _ = _inspect_wav_snapshot(
            temporary_path,
            expected_sha256=None,
            sample_rate_hz=config.model.output_sample_rate_hz,
            channels=1,
            sample_width_bits=16,
            fsync_snapshot=True,
        )
        _atomic_rename_noreplace(
            temporary_path,
            wav_path,
            collision_code="pending_wav_destination_collision",
        )
        metrics = dict(backend_metrics)
        metrics.setdefault(
            "wall_latency_seconds", round(time.perf_counter() - started, 6)
        )
        receipt = item_receipt(
            item,
            config.generation,
            {"relative_path": f"audio/{item.sample_id}.wav", **artifact},
            metrics,
        )
        atomic_write(receipt_path, canonical_json_bytes(receipt, pretty=True))
        receipts[item.sample_id] = receipt
        generated += 1
    return generated


def _runtime_document(runtime: RuntimeFingerprint) -> dict[str, Any]:
    return {
        "python_implementation": runtime.python_implementation,
        "python_version": runtime.python_version,
        "platform": runtime.platform,
        "packages": dict(sorted(runtime.packages.items())),
    }


def _write_final_documents(
    staging: Path,
    config: Config,
    plan: Sequence[PlanItem],
    receipts: Mapping[str, Mapping[str, Any]],
    *,
    config_sha256: str,
    plan_sha256: str,
    model_tree_sha256: str,
    runner_sha256: str,
    runtime: RuntimeFingerprint,
    generated_this_invocation: int,
    resumed_receipts: int,
    recovered_orphans: int,
) -> None:
    ordered = [dict(receipts[item.sample_id]) for item in plan]
    manifest_payload = b"".join(canonical_json_bytes(value) for value in ordered)
    atomic_write(staging / "manifest.private.jsonl", manifest_payload)

    metadata = {
        "schema_version": METADATA_SCHEMA_VERSION,
        "runner": {
            "contract_version": RUNNER_CONTRACT_VERSION,
            "script_sha256": runner_sha256,
        },
        "run_id": config.run_id,
        "config_sha256": config_sha256,
        "plan_sha256": plan_sha256,
        "model": {
            "repo_id": config.model.repo_id,
            "revision": config.model.revision,
            "snapshot_tree_sha256": model_tree_sha256,
            "output_sample_rate_hz": config.model.output_sample_rate_hz,
        },
        "runtime": _runtime_document(runtime),
        "matrix": {
            "reference_count": len(config.references),
            "target_count": len(config.targets),
            "temperatures_milli": list(config.matrix.temperatures_milli),
            "seeds": list(config.matrix.seeds),
            "expected_item_count": config.matrix.expected_item_count,
            "generation": generation_settings(config.generation),
        },
        "references": [
            {
                "reference_id": value.reference_id,
                "audio_sha256": value.audio_sha256,
                "transcript_sha256": text_sha256(value.transcript),
                "sample_rate_hz": value.sample_rate_hz,
                "channels": value.channels,
                "sample_width_bits": value.sample_width_bits,
            }
            for value in config.references
        ],
        "targets": [
            {
                "target_id": value.target_id,
                "language": value.language,
                "lang_code": value.lang_code,
                "text_sha256": text_sha256(value.text),
            }
            for value in config.targets
        ],
        "privacy": {
            "raw_text_recorded": False,
            "absolute_paths_recorded": False,
            "offline_environment_forced": True,
        },
    }
    metadata_payload = canonical_json_bytes(metadata, pretty=True)
    atomic_write(staging / "metadata.private.json", metadata_payload)

    catalog = {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "run_id": config.run_id,
        "plan_sha256": plan_sha256,
        "items": [
            {
                "ordinal": item.ordinal,
                "sample_id": item.sample_id,
                "reference_id": item.reference_id,
                "target_id": item.target_id,
                "language": item.language,
                "temperature_milli": item.temperature_milli,
                "seed": item.seed,
                "relative_path": receipts[item.sample_id]["artifact"]["relative_path"],
                "sha256": receipts[item.sample_id]["artifact"]["sha256"],
            }
            for item in plan
        ],
    }
    catalog_payload = canonical_json_bytes(catalog, pretty=True)
    atomic_write(staging / "catalog.private.json", catalog_payload)

    summary = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "run_id": config.run_id,
        "counts": {
            "logical": len(plan),
            "completed": len(ordered),
            "failed": 0,
            "generated_this_invocation": generated_this_invocation,
            "resumed_receipts": resumed_receipts,
            "recovered_orphans": recovered_orphans,
        },
        "config_sha256": config_sha256,
        "plan_sha256": plan_sha256,
        "model_tree_sha256": model_tree_sha256,
        "manifest": {
            "byte_size": len(manifest_payload),
            "sha256": sha256_bytes(manifest_payload),
        },
        "metadata": {
            "byte_size": len(metadata_payload),
            "sha256": sha256_bytes(metadata_payload),
        },
        "catalog": {
            "byte_size": len(catalog_payload),
            "sha256": sha256_bytes(catalog_payload),
        },
        "validation": {
            "exact_matrix": True,
            "all_item_receipts_reverified": True,
            "model_snapshot_reverified": True,
            "private_modes": True,
            "atomic_publish": True,
        },
    }
    atomic_write(
        staging / "summary.private.json",
        canonical_json_bytes(summary, pretty=True),
    )


def _validate_exact_inventory(root: Path, plan: Sequence[PlanItem]) -> None:
    expected_files = {
        PurePosixPath("run-state.private.json"),
        PurePosixPath("manifest.private.jsonl"),
        PurePosixPath("metadata.private.json"),
        PurePosixPath("catalog.private.json"),
        PurePosixPath("summary.private.json"),
        *(PurePosixPath("audio", f"{item.sample_id}.wav") for item in plan),
        *(PurePosixPath("items", f"{item.sample_id}.json") for item in plan),
    }
    expected_directories = {
        PurePosixPath("."),
        PurePosixPath("audio"),
        PurePosixPath("items"),
    }
    files: set[PurePosixPath] = set()
    directories: set[PurePosixPath] = {PurePosixPath(".")}
    pending = [(root, PurePosixPath("."))]
    while pending:
        directory, relative_directory = pending.pop()
        metadata = directory.lstat()
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or stat.S_ISLNK(metadata.st_mode)
            or stat.S_IMODE(metadata.st_mode) != 0o700
            or not _owned_by_current_euid(metadata)
        ):
            raise fail("private_directory_mode_mismatch")
        for entry in os.scandir(directory):
            relative = (
                PurePosixPath(entry.name)
                if relative_directory == PurePosixPath(".")
                else relative_directory / entry.name
            )
            child_metadata = entry.stat(follow_symlinks=False)
            child = Path(entry.path)
            if stat.S_ISDIR(child_metadata.st_mode):
                directories.add(relative)
                pending.append((child, relative))
            elif stat.S_ISREG(child_metadata.st_mode):
                if stat.S_IMODE(
                    child_metadata.st_mode
                ) != 0o600 or not _owned_by_current_euid(child_metadata):
                    raise fail("private_file_mode_mismatch")
                files.add(relative)
            else:
                raise fail("unsupported_run_inventory_entry")
    if files != expected_files or directories != expected_directories:
        raise fail("exact_run_inventory_mismatch")


def _exact_mapping_list(value: Any, keys: set[str], code: str) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise fail(code)
    result: list[dict[str, Any]] = []
    for child in value:
        mapping = _mapping(child, code)
        _exact_keys(mapping, keys, code)
        result.append(mapping)
    return result


def _validate_final_document_keys(
    metadata: Mapping[str, Any],
    catalog: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> None:
    _exact_keys(
        metadata,
        {
            "schema_version",
            "runner",
            "run_id",
            "config_sha256",
            "plan_sha256",
            "model",
            "runtime",
            "matrix",
            "references",
            "targets",
            "privacy",
        },
        "invalid_final_metadata_keys",
    )
    for key, expected in (
        ("runner", {"contract_version", "script_sha256"}),
        (
            "model",
            {
                "repo_id",
                "revision",
                "snapshot_tree_sha256",
                "output_sample_rate_hz",
            },
        ),
        (
            "runtime",
            {"python_implementation", "python_version", "platform", "packages"},
        ),
        (
            "matrix",
            {
                "reference_count",
                "target_count",
                "temperatures_milli",
                "seeds",
                "expected_item_count",
                "generation",
            },
        ),
        (
            "privacy",
            {
                "raw_text_recorded",
                "absolute_paths_recorded",
                "offline_environment_forced",
            },
        ),
    ):
        _exact_keys(
            _mapping(metadata.get(key), "invalid_final_metadata"),
            expected,
            "invalid_final_metadata_keys",
        )
    _mapping(
        metadata["runtime"].get("packages"),
        "invalid_final_metadata",
    )
    _exact_keys(
        _mapping(metadata["matrix"].get("generation"), "invalid_final_metadata"),
        {
            "top_k",
            "top_p_milli",
            "repetition_penalty_requested_milli",
            "repetition_penalty_effective_icl_minimum_milli",
            "max_tokens",
            "stream",
        },
        "invalid_final_metadata_keys",
    )
    _exact_mapping_list(
        metadata.get("references"),
        {
            "reference_id",
            "audio_sha256",
            "transcript_sha256",
            "sample_rate_hz",
            "channels",
            "sample_width_bits",
        },
        "invalid_final_metadata_keys",
    )
    _exact_mapping_list(
        metadata.get("targets"),
        {"target_id", "language", "lang_code", "text_sha256"},
        "invalid_final_metadata_keys",
    )

    _exact_keys(
        catalog,
        {"schema_version", "run_id", "plan_sha256", "items"},
        "invalid_final_catalog_keys",
    )
    _exact_mapping_list(
        catalog.get("items"),
        {
            "ordinal",
            "sample_id",
            "reference_id",
            "target_id",
            "language",
            "temperature_milli",
            "seed",
            "relative_path",
            "sha256",
        },
        "invalid_final_catalog_keys",
    )

    _exact_keys(
        summary,
        {
            "schema_version",
            "run_id",
            "counts",
            "config_sha256",
            "plan_sha256",
            "model_tree_sha256",
            "manifest",
            "metadata",
            "catalog",
            "validation",
        },
        "invalid_final_summary_keys",
    )
    _exact_keys(
        _mapping(summary.get("counts"), "invalid_final_summary"),
        {
            "logical",
            "completed",
            "failed",
            "generated_this_invocation",
            "resumed_receipts",
            "recovered_orphans",
        },
        "invalid_final_summary_keys",
    )
    for key in ("manifest", "metadata", "catalog"):
        _exact_keys(
            _mapping(summary.get(key), "invalid_final_summary"),
            {"byte_size", "sha256"},
            "invalid_final_summary_keys",
        )
    _exact_keys(
        _mapping(summary.get("validation"), "invalid_final_summary"),
        {
            "exact_matrix",
            "all_item_receipts_reverified",
            "model_snapshot_reverified",
            "private_modes",
            "atomic_publish",
        },
        "invalid_final_summary_keys",
    )


def validate_run_documents(
    root: Path,
    config: Config,
    plan: Sequence[PlanItem],
    *,
    config_sha256: str,
    plan_sha256: str,
    model_tree_sha256: str,
) -> None:
    state_path = root / "run-state.private.json"
    manifest_path = root / "manifest.private.jsonl"
    metadata_path = root / "metadata.private.json"
    catalog_path = root / "catalog.private.json"
    summary_path = root / "summary.private.json"
    for path in (state_path, manifest_path, metadata_path, catalog_path, summary_path):
        _validate_private_regular_file(path, "missing_final_run_document")
    try:
        manifest_payload, _ = _read_private_regular_file(
            manifest_path,
            code="invalid_final_manifest",
            maximum_bytes=MAX_RUN_DOCUMENT_BYTES,
            too_large_code="private_run_document_too_large",
        )
        manifest = [
            _mapping(
                json.loads(
                    line,
                    object_pairs_hook=_strict_object,
                    parse_constant=_reject_json_constant,
                ),
                "invalid_final_manifest",
            )
            for line in manifest_payload.decode("utf-8").splitlines()
        ]
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise fail("invalid_final_manifest") from exc
    state = load_json_file(state_path, "invalid_final_state")
    metadata = load_json_file(metadata_path, "invalid_final_metadata")
    catalog = load_json_file(catalog_path, "invalid_final_catalog")
    summary = load_json_file(summary_path, "invalid_final_summary")
    _validate_final_document_keys(metadata, catalog, summary)
    runner_sha256 = sha256_file(Path(__file__).resolve())
    expected_state = _state_document(
        config,
        config_sha256,
        plan_sha256,
        model_tree_sha256,
        runner_sha256,
    )
    expected_references = [
        {
            "reference_id": value.reference_id,
            "audio_sha256": value.audio_sha256,
            "transcript_sha256": text_sha256(value.transcript),
            "sample_rate_hz": value.sample_rate_hz,
            "channels": value.channels,
            "sample_width_bits": value.sample_width_bits,
        }
        for value in config.references
    ]
    expected_targets = [
        {
            "target_id": value.target_id,
            "language": value.language,
            "lang_code": value.lang_code,
            "text_sha256": text_sha256(value.text),
        }
        for value in config.targets
    ]
    expected_matrix = {
        "reference_count": len(config.references),
        "target_count": len(config.targets),
        "temperatures_milli": list(config.matrix.temperatures_milli),
        "seeds": list(config.matrix.seeds),
        "expected_item_count": config.matrix.expected_item_count,
        "generation": generation_settings(config.generation),
    }
    counts = summary.get("counts")
    catalog_items = catalog.get("items")
    if (
        not _strict_json_equal(state, expected_state)
        or len(manifest) != len(plan)
        or summary.get("schema_version") != SUMMARY_SCHEMA_VERSION
        or summary.get("run_id") != config.run_id
        or summary.get("config_sha256") != config_sha256
        or summary.get("plan_sha256") != plan_sha256
        or summary.get("model_tree_sha256") != model_tree_sha256
        or not isinstance(counts, dict)
        or set(counts)
        != {
            "logical",
            "completed",
            "failed",
            "generated_this_invocation",
            "resumed_receipts",
            "recovered_orphans",
        }
        or any(
            isinstance(counts.get(key), bool)
            or not isinstance(counts.get(key), int)
            or counts[key] < 0
            for key in (
                "logical",
                "completed",
                "failed",
                "generated_this_invocation",
                "resumed_receipts",
                "recovered_orphans",
            )
        )
        or not _strict_json_equal(counts.get("logical"), len(plan))
        or not _strict_json_equal(counts.get("completed"), len(plan))
        or not _strict_json_equal(counts.get("failed"), 0)
        or counts["generated_this_invocation"] + counts["resumed_receipts"] != len(plan)
        or counts["recovered_orphans"] > counts["generated_this_invocation"]
        or metadata.get("schema_version") != METADATA_SCHEMA_VERSION
        or metadata.get("run_id") != config.run_id
        or metadata.get("config_sha256") != config_sha256
        or metadata.get("plan_sha256") != plan_sha256
        or not _strict_json_equal(
            metadata.get("runner"),
            {
                "contract_version": RUNNER_CONTRACT_VERSION,
                "script_sha256": runner_sha256,
            },
        )
        or not _strict_json_equal(
            metadata.get("model"),
            {
                "repo_id": config.model.repo_id,
                "revision": config.model.revision,
                "snapshot_tree_sha256": model_tree_sha256,
                "output_sample_rate_hz": config.model.output_sample_rate_hz,
            },
        )
        or not _strict_json_equal(
            metadata.get("runtime"), _runtime_document(config.runtime)
        )
        or not _strict_json_equal(metadata.get("matrix"), expected_matrix)
        or not _strict_json_equal(metadata.get("references"), expected_references)
        or not _strict_json_equal(metadata.get("targets"), expected_targets)
        or not _strict_json_equal(
            metadata.get("privacy"),
            {
                "raw_text_recorded": False,
                "absolute_paths_recorded": False,
                "offline_environment_forced": True,
            },
        )
        or catalog.get("schema_version") != CATALOG_SCHEMA_VERSION
        or catalog.get("run_id") != config.run_id
        or catalog.get("plan_sha256") != plan_sha256
        or not isinstance(catalog_items, list)
        or len(catalog_items) != len(plan)
        or not _strict_json_equal(
            summary.get("validation"),
            {
                "exact_matrix": True,
                "all_item_receipts_reverified": True,
                "model_snapshot_reverified": True,
                "private_modes": True,
                "atomic_publish": True,
            },
        )
    ):
        raise fail("final_run_contract_mismatch")
    for label, path in (
        ("manifest", manifest_path),
        ("metadata", metadata_path),
        ("catalog", catalog_path),
    ):
        expected = summary.get(label)
        if not _strict_json_equal(
            expected,
            {
                "byte_size": path.stat().st_size,
                "sha256": sha256_file(path),
            },
        ):
            raise fail("final_document_hash_mismatch")
    for item, manifest_record, catalog_record in zip(
        plan, manifest, catalog_items, strict=True
    ):
        receipt = load_json_file(
            root / "items" / f"{item.sample_id}.json",
            "invalid_final_item_receipt",
        )
        verified = validate_receipt(
            receipt,
            item,
            config.generation,
            root / "audio" / f"{item.sample_id}.wav",
            config.model.output_sample_rate_hz,
        )
        expected_catalog_record = {
            "ordinal": item.ordinal,
            "sample_id": item.sample_id,
            "reference_id": item.reference_id,
            "target_id": item.target_id,
            "language": item.language,
            "temperature_milli": item.temperature_milli,
            "seed": item.seed,
            "relative_path": verified["artifact"]["relative_path"],
            "sha256": verified["artifact"]["sha256"],
        }
        if not _strict_json_equal(manifest_record, verified) or not _strict_json_equal(
            catalog_record, expected_catalog_record
        ):
            raise fail("final_item_index_mismatch")
    _validate_exact_inventory(root, plan)


def _require_keyword_parameters(
    function: Any,
    expected: set[str] | frozenset[str],
    code: str,
) -> None:
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError) as exc:
        raise fail(code) from exc
    keyword_kinds = {
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    }
    if any(
        name not in parameters or parameters[name].kind not in keyword_kinds
        for name in expected
    ):
        raise fail(code)


def validate_backend_model_contract(
    value: Mapping[str, Any],
    config: Config,
) -> None:
    _exact_keys(
        value,
        {
            "architecture",
            "tts_model_type",
            "reference_encoder",
            "sample_rate_hz",
            "supported_languages",
        },
        "invalid_backend_model_contract_keys",
    )
    languages = value.get("supported_languages")
    if (
        value.get("architecture") != "qwen3_tts"
        or value.get("tts_model_type") != "base"
        or value.get("reference_encoder") is not True
        or value.get("sample_rate_hz") != config.model.output_sample_rate_hz
        or not isinstance(languages, (list, tuple))
        or not languages
        or any(
            not isinstance(language, str) or not SAFE_LANG_CODE_RE.fullmatch(language)
            for language in languages
        )
        or len(set(languages)) != len(languages)
    ):
        raise fail("backend_model_contract_mismatch")
    requested_languages = {target.lang_code for target in config.targets}
    if not requested_languages.issubset(set(languages)):
        raise fail("unsupported_target_language_code")


class MlxAudioBackend:
    """Lazy real backend. Importing this module never requires MLX."""

    def __init__(self) -> None:
        self._model: Any = None
        self._mx: Any = None
        self._np: Any = None
        self._write_audio: Any = None

    def load(self, model_snapshot: Path) -> Mapping[str, Any]:
        try:
            mlx_audio_version = importlib.metadata.version("mlx-audio")
        except importlib.metadata.PackageNotFoundError as exc:
            raise fail("mlx_backend_import_failed") from exc
        if mlx_audio_version not in SUPPORTED_MLX_AUDIO_VERSIONS:
            raise fail("unsupported_mlx_audio_version")
        try:
            import mlx.core as mx
            import numpy as np
            from mlx_audio.audio_io import write as write_audio
            from mlx_audio.tts.utils import load_model
        except ImportError as exc:
            raise fail("mlx_backend_import_failed") from exc
        _require_keyword_parameters(
            load_model,
            {"model_path", "lazy", "strict"},
            "mlx_load_model_api_mismatch",
        )
        _require_keyword_parameters(
            write_audio,
            {"file", "data", "samplerate", "format"},
            "mlx_audio_write_api_mismatch",
        )
        model = load_model(model_snapshot, lazy=False, strict=True)
        _require_keyword_parameters(
            getattr(model, "generate", None),
            MLX_GENERATE_KEYWORD_PARAMETERS,
            "mlx_generate_api_mismatch",
        )
        capabilities = (
            getattr(mx, "clear_cache", None),
            getattr(mx, "reset_peak_memory", None),
            getattr(mx, "get_peak_memory", None),
            getattr(getattr(mx, "random", None), "seed", None),
            getattr(np, "asarray", None),
        )
        if not all(callable(capability) for capability in capabilities):
            raise fail("mlx_runtime_capability_mismatch")
        get_supported_languages = getattr(model, "get_supported_languages", None)
        if not callable(get_supported_languages):
            raise fail("mlx_language_capability_missing")
        supported_languages = get_supported_languages()
        if not isinstance(supported_languages, (list, tuple)):
            raise fail("mlx_language_capability_mismatch")
        self._model = model
        self._mx = mx
        self._np = np
        self._write_audio = write_audio
        return {
            "architecture": getattr(model.config, "model_type", None),
            "tts_model_type": getattr(model.config, "tts_model_type", None),
            "reference_encoder": bool(model.speech_tokenizer.has_encoder),
            "sample_rate_hz": getattr(model, "sample_rate", None),
            "supported_languages": tuple(supported_languages),
        }

    def synthesize(
        self,
        request: GenerationRequest,
        output_path: Path,
    ) -> Mapping[str, Any]:
        if self._model is None:
            raise fail("mlx_backend_not_loaded")
        self._mx.clear_cache()
        self._mx.reset_peak_memory()
        self._mx.random.seed(request.seed)
        started = time.perf_counter()
        results = list(
            self._model.generate(
                text=request.target_text,
                ref_audio=os.fspath(request.reference_path),
                ref_text=request.reference_text,
                lang_code=request.lang_code,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                repetition_penalty=request.repetition_penalty,
                max_tokens=request.max_tokens,
                stream=request.stream,
                verbose=False,
            )
        )
        elapsed = time.perf_counter() - started
        if len(results) != 1:
            raise fail("mlx_backend_result_count_mismatch")
        result = results[0]
        self._write_audio(
            output_path,
            self._np.asarray(result.audio),
            result.sample_rate,
            format="wav",
        )
        return {
            "wall_latency_seconds": elapsed,
            "processing_time_seconds": float(result.processing_time_seconds),
            "token_count": int(result.token_count),
            "peak_memory_gb": max(
                float(result.peak_memory_usage),
                float(self._mx.get_peak_memory() / 1e9),
            ),
        }


def execute(
    *,
    config_path: Path,
    input_root: Path,
    output_root: Path,
    model_snapshot: Path,
    model_cache_root: Path,
    plan_only: bool,
    backend: SynthesisBackend | None = None,
    runtime_fingerprint: RuntimeFingerprint | None = None,
) -> dict[str, Any]:
    enforce_offline_environment()
    config, config_sha256, config_identity = load_config(config_path)
    input_root = _validate_directory(input_root, private=True, code="unsafe_input_root")
    output_root = _validate_directory(
        output_root, private=True, code="unsafe_output_root"
    )
    _reject_broad_root(input_root, "input_root_too_broad")
    _reject_broad_root(output_root, "output_root_too_broad")
    destination = output_root / config.run_id
    if destination.exists() or destination.is_symlink():
        raise fail("immutable_run_already_exists")
    actual_runtime = runtime_fingerprint or probe_runtime(
        tuple(config.runtime.packages)
    )
    validate_runtime(config.runtime, actual_runtime)
    snapshot, model_tree_hash = validate_model_snapshot(
        config.model, model_snapshot, model_cache_root
    )
    references = _reference_inventory(config, input_root)
    plan, plan_sha256 = build_plan(config)
    runner_sha256 = sha256_file(Path(__file__).resolve())

    if plan_only:
        return {
            "status": "planned",
            "logical_count": len(plan),
            "reference_count": len(config.references),
            "target_count": len(config.targets),
            "temperature_count": len(config.matrix.temperatures_milli),
            "seed_count": len(config.matrix.seeds),
        }

    expected_state = _state_document(
        config,
        config_sha256,
        plan_sha256,
        model_tree_hash,
        runner_sha256,
    )
    with exclusive_run_lock(output_root, config.run_id):
        if destination.exists() or destination.is_symlink():
            raise fail("immutable_run_already_exists")
        real_backend = backend if backend is not None else MlxAudioBackend()
        with _suppress_backend_output():
            model_contract = _mapping(
                real_backend.load(snapshot), "invalid_backend_model_contract"
            )
        validate_backend_model_contract(model_contract, config)
        staging = prepare_staging(output_root, expected_state)
        pinned_references = _prepare_pinned_references(staging, config, input_root)
        receipts, pending, recovered_orphans = _collect_completed(staging, plan, config)
        resumed_receipts = len(receipts)
        generated = _generate_pending(
            staging,
            pending,
            receipts,
            config,
            pinned_references,
            real_backend,
        )
        if len(receipts) != len(plan):
            raise fail("incomplete_matrix_after_generation")
        _remove_pinned_reference_cache(staging, config)
        _write_final_documents(
            staging,
            config,
            plan,
            receipts,
            config_sha256=config_sha256,
            plan_sha256=plan_sha256,
            model_tree_sha256=model_tree_hash,
            runner_sha256=runner_sha256,
            runtime=actual_runtime,
            generated_this_invocation=generated,
            resumed_receipts=resumed_receipts,
            recovered_orphans=recovered_orphans,
        )
        validate_run_documents(
            staging,
            config,
            plan,
            config_sha256=config_sha256,
            plan_sha256=plan_sha256,
            model_tree_sha256=model_tree_hash,
        )
        if sha256_file(Path(__file__).resolve()) != runner_sha256:
            raise fail("runner_changed_during_generation")
        _, reverified_model_hash = validate_model_snapshot(
            config.model, snapshot, model_cache_root
        )
        if reverified_model_hash != model_tree_hash:
            raise fail("model_snapshot_changed_during_generation")
        current_references = _reference_inventory(config, input_root)
        if not _strict_json_equal(
            {key: value["artifact"] for key, value in current_references.items()},
            {key: value["artifact"] for key, value in references.items()},
        ):
            raise fail("reference_changed_during_generation")
        revalidate_private_file_identity(config_path, config_identity)
        validate_run_documents(
            staging,
            config,
            plan,
            config_sha256=config_sha256,
            plan_sha256=plan_sha256,
            model_tree_sha256=model_tree_hash,
        )
        if sha256_file(Path(__file__).resolve()) != runner_sha256:
            raise fail("runner_changed_during_generation")
        revalidate_private_file_identity(config_path, config_identity)
        _atomic_rename_noreplace(
            staging,
            destination,
            collision_code="immutable_run_already_exists",
        )
        validate_run_documents(
            destination,
            config,
            plan,
            config_sha256=config_sha256,
            plan_sha256=plan_sha256,
            model_tree_sha256=model_tree_hash,
        )
    return {
        "status": "completed",
        "logical_count": len(plan),
        "generated_this_invocation": generated,
        "resumed_receipts": resumed_receipts,
        "recovered_orphans": recovered_orphans,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a private, immutable Qwen zero-shot matrix"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-snapshot", type=Path, required=True)
    parser.add_argument("--model-cache-root", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = execute(
            config_path=args.config,
            input_root=args.input_root,
            output_root=args.output_root,
            model_snapshot=args.model_snapshot,
            model_cache_root=args.model_cache_root,
            plan_only=args.plan_only,
        )
    except RunnerError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception:
        # Third-party model code can embed local paths in exception messages.
        # Keep CLI output non-sensitive while preserving the resumable staging run.
        print(
            "qwen zero-shot matrix runner failed: unexpected_backend_failure",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
