"""Apple Silicon MLX-Audio preset loader, offline mock, and lazy live adapter.

Pure Python standard library at import time. Third-party MLX packages
(`mlx`, `mlx-audio`, `numpy`) are imported lazily only inside
`MlxAudioLiveBackend.load()` when live inference is explicitly requested.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import platform
import re
import struct
import sys
import time
from types import MappingProxyType
from typing import Any, Mapping, MutableMapping, Protocol, Sequence
import wave


PRESET_SCHEMA_VERSION = "mlx-audio-preset.v1"
PLAN_SCHEMA_VERSION = "mlx-audio-preset-plan.v1"
RECEIPT_SCHEMA_VERSION = "mlx-audio-preset-receipt.v1"

SUPPORTED_MLX_AUDIO_VERSIONS = frozenset({"0.5.1"})
REQUIRED_MLX_RUNTIME_PACKAGES = frozenset(
    {"miniaudio", "mlx", "mlx-audio", "numpy", "tokenizers", "transformers"}
)
ICL_REPETITION_PENALTY_FLOOR = 1.5

LANGUAGE_TO_QWEN_LANG_CODE: Mapping[str, str] = MappingProxyType(
    {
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
)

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

PRESET_OFFLINE_ENV_REQUIRED: Mapping[str, str] = MappingProxyType(
    {
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
)

OFFLINE_ENV_DEFAULTS: Mapping[str, str] = MappingProxyType(
    {
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
)

DEFAULT_OFFLINE_MOCK_TEXT = "Offline synthetic verification tone."
MAX_PRESET_BYTES = 1 * 1024 * 1024
MAX_WAV_BYTES = 256 * 1024 * 1024

PRESET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
MODEL_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
PACKAGE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SAFE_LANG_CODE_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
TEXT_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


class PresetError(ValueError):
    """Fail-closed validation or execution error with a stable code."""

    def __init__(self, code: str, message: str | None = None) -> None:
        self.code = code
        self.detail = message or code
        super().__init__(f"mlx-audio preset error ({code}): {self.detail}")


@dataclass(frozen=True)
class HardwareTarget:
    architecture: str
    platform: str
    recommended_unified_memory_gb: int
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "platform": self.platform,
            "recommended_unified_memory_gb": self.recommended_unified_memory_gb,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ModelContract:
    repo_id: str
    family: str
    variant: str
    output_sample_rate_hz: int
    weights_bundled: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_id": self.repo_id,
            "family": self.family,
            "variant": self.variant,
            "output_sample_rate_hz": self.output_sample_rate_hz,
            "weights_bundled": self.weights_bundled,
        }


@dataclass(frozen=True)
class RuntimeContract:
    mlx_audio_version: str
    required_packages: tuple[str, ...]
    offline_env: Mapping[str, str]
    network_policy: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mlx_audio_version": self.mlx_audio_version,
            "required_packages": list(self.required_packages),
            "offline_env": dict(self.offline_env),
            "network_policy": self.network_policy,
        }


@dataclass(frozen=True)
class ReferenceAudioContract:
    sample_rate_hz: int
    channels: int
    sample_width_bits: int
    min_duration_ms: int
    max_duration_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_rate_hz": self.sample_rate_hz,
            "channels": self.channels,
            "sample_width_bits": self.sample_width_bits,
            "min_duration_ms": self.min_duration_ms,
            "max_duration_ms": self.max_duration_ms,
        }


@dataclass(frozen=True)
class GenerationDefaults:
    supported_languages: tuple[str, ...]
    temperature: float
    top_k: int
    top_p: float
    repetition_penalty: float
    max_tokens: int
    stream: bool
    default_seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "supported_languages": list(self.supported_languages),
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "repetition_penalty": self.repetition_penalty,
            "max_tokens": self.max_tokens,
            "stream": self.stream,
            "default_seed": self.default_seed,
        }


@dataclass(frozen=True)
class VerificationContract:
    offline_verification_supported: bool
    live_weights_executed: bool
    metrics_status: str
    reported_metrics: Mapping[str, None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "offline_verification_supported": self.offline_verification_supported,
            "live_weights_executed": self.live_weights_executed,
            "metrics_status": self.metrics_status,
            "reported_metrics": dict(self.reported_metrics),
        }


@dataclass(frozen=True)
class MlxAudioPreset:
    schema_version: str
    preset_id: str
    display_name: str
    description: str
    hardware_target: HardwareTarget
    model: ModelContract
    runtime: RuntimeContract
    reference_audio_contract: ReferenceAudioContract
    generation_defaults: GenerationDefaults
    verification: VerificationContract
    source_name: str | None = None
    sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "preset_id": self.preset_id,
            "display_name": self.display_name,
            "description": self.description,
            "hardware_target": self.hardware_target.to_dict(),
            "model": self.model.to_dict(),
            "runtime": self.runtime.to_dict(),
            "reference_audio_contract": self.reference_audio_contract.to_dict(),
            "generation_defaults": self.generation_defaults.to_dict(),
            "verification": self.verification.to_dict(),
        }


@dataclass(frozen=True)
class ReferenceAudioSummary:
    sample_rate_hz: int
    channels: int
    sample_width_bits: int
    frame_count: int
    duration_ms: int
    byte_size: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_rate_hz": self.sample_rate_hz,
            "channels": self.channels,
            "sample_width_bits": self.sample_width_bits,
            "frame_count": self.frame_count,
            "duration_ms": self.duration_ms,
            "byte_size": self.byte_size,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class GenerationRequest:
    preset_id: str
    reference_path: Path | None
    reference_text: str | None
    target_text: str
    language: str
    lang_code: str
    temperature: float
    top_k: int
    top_p: float
    repetition_penalty: float
    max_tokens: int
    stream: bool
    seed: int


class SynthesisBackend(Protocol):
    def load(self, model_snapshot: Path | None) -> Mapping[str, Any]: ...

    def synthesize(
        self,
        request: GenerationRequest,
        output_path: Path,
    ) -> Mapping[str, Any]: ...


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise PresetError("duplicate_json_key", "preset JSON contains duplicate keys")
        result[key] = value
    return result


def _reject_json_constant(_value: str) -> None:
    raise PresetError("non_finite_json_number", "preset JSON contains NaN or Infinity")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _text_sha256(value: str) -> str:
    return _sha256_bytes(value.encode("utf-8"))


def _require_mapping(value: Any, code: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PresetError(code)
    return value


def _require_exact_keys(value: Mapping[str, Any], expected: set[str], code: str) -> None:
    if set(value) != expected:
        raise PresetError(code)


def _require_text(
    value: Any,
    code: str,
    *,
    min_length: int = 1,
    max_length: int = 500,
) -> str:
    if (
        not isinstance(value, str)
        or not min_length <= len(value) <= max_length
        or CONTROL_RE.search(value)
    ):
        raise PresetError(code)
    return value


def _require_single_line_text(value: Any, code: str, *, max_length: int = 8000) -> str:
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= max_length
        or value != value.strip()
        or len(value.splitlines()) != 1
        or TEXT_CONTROL_RE.search(value)
    ):
        raise PresetError(code)
    return value


def _require_int(value: Any, code: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PresetError(code)
    if not minimum <= value <= maximum:
        raise PresetError(code)
    return value


def _require_number(
    value: Any,
    code: str,
    *,
    minimum: float | None = None,
    exclusive_minimum: float | None = None,
    maximum: float,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PresetError(code)
    numeric = float(value)
    if not math.isfinite(numeric):
        raise PresetError(code)
    if minimum is not None and numeric < minimum:
        raise PresetError(code)
    if exclusive_minimum is not None and numeric <= exclusive_minimum:
        raise PresetError(code)
    if numeric > maximum:
        raise PresetError(code)
    return numeric


def _require_keyword_parameters(
    function: Any,
    expected: set[str] | frozenset[str],
    code: str,
) -> None:
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError) as exc:
        raise PresetError(code) from exc
    keyword_kinds = {
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    }
    if any(
        name not in parameters or parameters[name].kind not in keyword_kinds
        for name in expected
    ):
        raise PresetError(code)


def default_presets_dir() -> Path:
    """Locate the checked-in `presets/mlx_audio` directory."""

    repo_candidate = Path(__file__).resolve().parents[3] / "presets" / "mlx_audio"
    if repo_candidate.is_dir():
        return repo_candidate
    cwd_candidate = Path.cwd() / "presets" / "mlx_audio"
    if cwd_candidate.is_dir():
        return cwd_candidate
    return repo_candidate


def validate_preset_document(
    document: Any,
    *,
    source_name: str | None = None,
    sha256: str | None = None,
) -> MlxAudioPreset:
    """Validate a parsed preset mapping against the v1 schema contract."""

    root = _require_mapping(document, "invalid_preset_root")
    _require_exact_keys(
        root,
        {
            "schema_version",
            "preset_id",
            "display_name",
            "description",
            "hardware_target",
            "model",
            "runtime",
            "reference_audio_contract",
            "generation_defaults",
            "verification",
        },
        "invalid_preset_keys",
    )

    if root["schema_version"] != PRESET_SCHEMA_VERSION:
        raise PresetError("unsupported_preset_schema_version")

    preset_id = _require_text(root["preset_id"], "invalid_preset_id", max_length=64)
    if not PRESET_ID_RE.fullmatch(preset_id):
        raise PresetError("invalid_preset_id")

    display_name = _require_text(
        root["display_name"], "invalid_display_name", max_length=120
    )
    description = _require_text(
        root["description"], "invalid_description", max_length=500
    )

    hw_raw = _require_mapping(root["hardware_target"], "invalid_hardware_target")
    _require_exact_keys(
        hw_raw,
        {"architecture", "platform", "recommended_unified_memory_gb", "notes"},
        "invalid_hardware_target_keys",
    )
    if hw_raw["architecture"] != "arm64":
        raise PresetError("unsupported_hardware_architecture")
    if hw_raw["platform"] != "darwin":
        raise PresetError("unsupported_hardware_platform")
    hardware_target = HardwareTarget(
        architecture="arm64",
        platform="darwin",
        recommended_unified_memory_gb=_require_int(
            hw_raw["recommended_unified_memory_gb"],
            "invalid_recommended_unified_memory_gb",
            minimum=8,
            maximum=512,
        ),
        notes=_require_text(hw_raw["notes"], "invalid_hardware_notes", max_length=500),
    )

    model_raw = _require_mapping(root["model"], "invalid_model_section")
    _require_exact_keys(
        model_raw,
        {"repo_id", "family", "variant", "output_sample_rate_hz", "weights_bundled"},
        "invalid_model_keys",
    )
    repo_id = _require_text(model_raw["repo_id"], "invalid_model_repo_id", max_length=200)
    if not MODEL_REPO_RE.fullmatch(repo_id):
        raise PresetError("invalid_model_repo_id")
    if model_raw["family"] != "qwen3_tts":
        raise PresetError("unsupported_model_family")
    if model_raw["variant"] != "base":
        raise PresetError("unsupported_model_variant")
    if (
        isinstance(model_raw["output_sample_rate_hz"], bool)
        or model_raw["output_sample_rate_hz"] != 24_000
    ):
        raise PresetError("unsupported_output_sample_rate")
    if model_raw["weights_bundled"] is not False:
        raise PresetError("bundled_weights_forbidden")
    model = ModelContract(
        repo_id=repo_id,
        family="qwen3_tts",
        variant="base",
        output_sample_rate_hz=24_000,
        weights_bundled=False,
    )

    runtime_raw = _require_mapping(root["runtime"], "invalid_runtime_section")
    _require_exact_keys(
        runtime_raw,
        {"mlx_audio_version", "required_packages", "offline_env", "network_policy"},
        "invalid_runtime_keys",
    )
    mlx_audio_version = _require_text(
        runtime_raw["mlx_audio_version"], "invalid_mlx_audio_version", max_length=32
    )
    if mlx_audio_version not in SUPPORTED_MLX_AUDIO_VERSIONS:
        raise PresetError("unsupported_mlx_audio_version")
    packages_raw = runtime_raw["required_packages"]
    if (
        not isinstance(packages_raw, list)
        or not 6 <= len(packages_raw) <= 32
    ):
        raise PresetError("invalid_required_packages")
    packages: list[str] = []
    for item in packages_raw:
        if not isinstance(item, str) or not PACKAGE_NAME_RE.fullmatch(item):
            raise PresetError("invalid_required_package_name")
        packages.append(item)
    if len(set(packages)) != len(packages):
        raise PresetError("duplicate_required_package")
    if not REQUIRED_MLX_RUNTIME_PACKAGES.issubset(packages):
        raise PresetError("missing_required_mlx_packages")

    offline_env_raw = _require_mapping(
        runtime_raw["offline_env"], "invalid_offline_env"
    )
    _require_exact_keys(
        offline_env_raw,
        set(PRESET_OFFLINE_ENV_REQUIRED),
        "invalid_offline_env_keys",
    )
    for key, expected_value in PRESET_OFFLINE_ENV_REQUIRED.items():
        if offline_env_raw[key] != expected_value:
            raise PresetError("invalid_offline_env_value")
    if runtime_raw["network_policy"] != "loopback_offline_only":
        raise PresetError("unsupported_network_policy")
    runtime = RuntimeContract(
        mlx_audio_version=mlx_audio_version,
        required_packages=tuple(packages),
        offline_env=MappingProxyType(dict(offline_env_raw)),
        network_policy="loopback_offline_only",
    )

    ref_raw = _require_mapping(
        root["reference_audio_contract"], "invalid_reference_audio_contract"
    )
    _require_exact_keys(
        ref_raw,
        {
            "sample_rate_hz",
            "channels",
            "sample_width_bits",
            "min_duration_ms",
            "max_duration_ms",
        },
        "invalid_reference_audio_contract_keys",
    )
    if (
        isinstance(ref_raw["sample_rate_hz"], bool)
        or ref_raw["sample_rate_hz"] != 24_000
    ):
        raise PresetError("unsupported_reference_sample_rate")
    if isinstance(ref_raw["channels"], bool) or ref_raw["channels"] != 1:
        raise PresetError("unsupported_reference_channels")
    if (
        isinstance(ref_raw["sample_width_bits"], bool)
        or ref_raw["sample_width_bits"] != 16
    ):
        raise PresetError("unsupported_reference_sample_width")
    min_duration_ms = _require_int(
        ref_raw["min_duration_ms"],
        "invalid_min_duration_ms",
        minimum=1_000,
        maximum=60_000,
    )
    max_duration_ms = _require_int(
        ref_raw["max_duration_ms"],
        "invalid_max_duration_ms",
        minimum=1_000,
        maximum=120_000,
    )
    if min_duration_ms > max_duration_ms:
        raise PresetError("invalid_reference_duration_bounds")
    reference_audio_contract = ReferenceAudioContract(
        sample_rate_hz=24_000,
        channels=1,
        sample_width_bits=16,
        min_duration_ms=min_duration_ms,
        max_duration_ms=max_duration_ms,
    )

    gen_raw = _require_mapping(
        root["generation_defaults"], "invalid_generation_defaults"
    )
    _require_exact_keys(
        gen_raw,
        {
            "supported_languages",
            "temperature",
            "top_k",
            "top_p",
            "repetition_penalty",
            "max_tokens",
            "stream",
            "default_seed",
        },
        "invalid_generation_defaults_keys",
    )
    langs_raw = gen_raw["supported_languages"]
    if not isinstance(langs_raw, list) or not 1 <= len(langs_raw) <= 10:
        raise PresetError("invalid_supported_languages")
    supported_languages: list[str] = []
    for lang in langs_raw:
        if not isinstance(lang, str) or lang not in LANGUAGE_TO_QWEN_LANG_CODE:
            raise PresetError("unsupported_language")
        supported_languages.append(lang)
    if len(set(supported_languages)) != len(supported_languages):
        raise PresetError("duplicate_supported_language")
    if gen_raw["stream"] is not False:
        raise PresetError("streaming_is_not_supported")
    generation_defaults = GenerationDefaults(
        supported_languages=tuple(supported_languages),
        temperature=_require_number(
            gen_raw["temperature"],
            "invalid_temperature",
            exclusive_minimum=0.0,
            maximum=2.0,
        ),
        top_k=_require_int(gen_raw["top_k"], "invalid_top_k", minimum=1, maximum=10_000),
        top_p=_require_number(
            gen_raw["top_p"],
            "invalid_top_p",
            exclusive_minimum=0.0,
            maximum=1.0,
        ),
        repetition_penalty=_require_number(
            gen_raw["repetition_penalty"],
            "repetition_penalty_below_icl_floor",
            minimum=ICL_REPETITION_PENALTY_FLOOR,
            maximum=10.0,
        ),
        max_tokens=_require_int(
            gen_raw["max_tokens"], "invalid_max_tokens", minimum=1, maximum=100_000
        ),
        stream=False,
        default_seed=_require_int(
            gen_raw["default_seed"],
            "invalid_default_seed",
            minimum=0,
            maximum=2**32 - 1,
        ),
    )

    ver_raw = _require_mapping(root["verification"], "invalid_verification_section")
    _require_exact_keys(
        ver_raw,
        {
            "offline_verification_supported",
            "live_weights_executed",
            "metrics_status",
            "reported_metrics",
        },
        "invalid_verification_keys",
    )
    if ver_raw["offline_verification_supported"] is not True:
        raise PresetError("invalid_offline_verification_flag")
    if ver_raw["live_weights_executed"] is not False:
        raise PresetError("live_weights_executed_must_be_false")
    if ver_raw["metrics_status"] != "unmeasured_offline":
        raise PresetError("invalid_metrics_status")
    metrics_raw = _require_mapping(
        ver_raw["reported_metrics"], "invalid_reported_metrics"
    )
    _require_exact_keys(
        metrics_raw,
        {"mos", "rtf", "cer", "wer"},
        "invalid_reported_metrics_keys",
    )
    for metric_name in ("mos", "rtf", "cer", "wer"):
        if metrics_raw[metric_name] is not None:
            raise PresetError(
                "fabricated_metrics_forbidden",
                f"unexecuted preset metric '{metric_name}' must be null",
            )
    verification = VerificationContract(
        offline_verification_supported=True,
        live_weights_executed=False,
        metrics_status="unmeasured_offline",
        reported_metrics=MappingProxyType(
            {"mos": None, "rtf": None, "cer": None, "wer": None}
        ),
    )

    return MlxAudioPreset(
        schema_version=PRESET_SCHEMA_VERSION,
        preset_id=preset_id,
        display_name=display_name,
        description=description,
        hardware_target=hardware_target,
        model=model,
        runtime=runtime,
        reference_audio_contract=reference_audio_contract,
        generation_defaults=generation_defaults,
        verification=verification,
        source_name=source_name,
        sha256=sha256,
    )


def _load_preset_file(path: Path) -> MlxAudioPreset:
    if not path.exists():
        raise PresetError("preset_not_found")
    if not path.is_file():
        raise PresetError("preset_not_regular_file")
    if path.stat().st_size > MAX_PRESET_BYTES:
        raise PresetError("preset_too_large")
    payload = path.read_bytes()
    try:
        document = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise PresetError("invalid_preset_json") from exc
    return validate_preset_document(
        document,
        source_name=path.name,
        sha256=_sha256_bytes(payload),
    )


def discover_presets(presets_dir: Path | None = None) -> tuple[MlxAudioPreset, ...]:
    """Load and validate all JSON presets in `presets_dir`."""

    root = presets_dir if presets_dir is not None else default_presets_dir()
    if not root.is_dir():
        raise PresetError("presets_directory_missing")
    presets: list[MlxAudioPreset] = []
    seen_ids: set[str] = set()
    for path in sorted(root.glob("*.json")):
        preset = _load_preset_file(path)
        if preset.preset_id in seen_ids:
            raise PresetError("duplicate_preset_id")
        seen_ids.add(preset.preset_id)
        presets.append(preset)
    return tuple(sorted(presets, key=lambda item: item.preset_id))


def load_preset(
    preset_ref: str | Path,
    *,
    presets_dir: Path | None = None,
) -> MlxAudioPreset:
    """Load a preset by `preset_id` or direct JSON file path."""

    if isinstance(preset_ref, Path):
        return _load_preset_file(preset_ref)

    candidate = Path(preset_ref)
    if (
        preset_ref.endswith(".json")
        or os.sep in preset_ref
        or (os.altsep is not None and os.altsep in preset_ref)
        or candidate.is_file()
    ):
        return _load_preset_file(candidate)

    if not PRESET_ID_RE.fullmatch(preset_ref):
        raise PresetError("invalid_preset_id")
    root = presets_dir if presets_dir is not None else default_presets_dir()
    preset_path = root / f"{preset_ref}.json"
    if not preset_path.is_file():
        raise PresetError("preset_not_found")
    preset = _load_preset_file(preset_path)
    if preset.preset_id != preset_ref:
        raise PresetError("preset_id_filename_mismatch")
    return preset


def enforce_local_offline_env(
    env: MutableMapping[str, str] | None = None,
    *,
    preset: MlxAudioPreset | None = None,
) -> dict[str, str]:
    """Force offline/no-telemetry environment flags for Hugging Face & tokenizers."""

    target: MutableMapping[str, str] = os.environ if env is None else env
    applied = dict(OFFLINE_ENV_DEFAULTS)
    if preset is not None:
        applied.update(preset.runtime.offline_env)
    for key, value in applied.items():
        target[key] = value
    return dict(sorted(applied.items()))


def validate_reference_wav(
    path: Path,
    contract: ReferenceAudioContract,
) -> ReferenceAudioSummary:
    """Verify a WAV file satisfies the 24 kHz mono PCM16 and duration contract."""

    if not path.exists():
        raise PresetError("reference_wav_missing", "reference WAV file does not exist")
    if not path.is_file():
        raise PresetError(
            "reference_wav_not_regular_file",
            "reference WAV path must point to a regular file",
        )
    byte_size = path.stat().st_size
    if byte_size > MAX_WAV_BYTES:
        raise PresetError(
            "reference_wav_too_large",
            "reference WAV exceeds safety size limit",
        )
    try:
        with wave.open(os.fspath(path), "rb") as wav_file:
            comptype = wav_file.getcomptype()
            channels = wav_file.getnchannels()
            sample_width_bytes = wav_file.getsampwidth()
            sample_rate_hz = wav_file.getframerate()
            frame_count = wav_file.getnframes()
    except (wave.Error, EOFError, OSError) as exc:
        raise PresetError(
            "invalid_reference_wav",
            "reference audio is not a readable PCM WAV file",
        ) from exc

    if comptype != "NONE":
        raise PresetError(
            "reference_wav_compressed_unsupported",
            "reference WAV must be uncompressed PCM",
        )
    if channels != contract.channels:
        raise PresetError(
            "reference_wav_channels_mismatch",
            f"expected {contract.channels} channel(s), got {channels}",
        )
    sample_width_bits = sample_width_bytes * 8
    if sample_width_bits != contract.sample_width_bits:
        raise PresetError(
            "reference_wav_sample_width_mismatch",
            f"expected {contract.sample_width_bits}-bit PCM, got {sample_width_bits}-bit",
        )
    if sample_rate_hz != contract.sample_rate_hz:
        raise PresetError(
            "reference_wav_sample_rate_mismatch",
            f"expected {contract.sample_rate_hz} Hz, got {sample_rate_hz} Hz",
        )
    if frame_count <= 0:
        raise PresetError("reference_wav_empty", "reference WAV contains zero frames")

    expected_min_bytes = 44 + frame_count * channels * sample_width_bytes
    if byte_size < expected_min_bytes:
        raise PresetError("reference_wav_truncated", "reference WAV data is truncated")

    duration_ms = (frame_count * 1_000 + sample_rate_hz // 2) // sample_rate_hz
    if not contract.min_duration_ms <= duration_ms <= contract.max_duration_ms:
        raise PresetError(
            "reference_wav_duration_out_of_range",
            (
                f"reference WAV duration {duration_ms} ms is outside "
                f"[{contract.min_duration_ms}, {contract.max_duration_ms}] ms"
            ),
        )

    return ReferenceAudioSummary(
        sample_rate_hz=sample_rate_hz,
        channels=channels,
        sample_width_bits=sample_width_bits,
        frame_count=frame_count,
        duration_ms=duration_ms,
        byte_size=byte_size,
        sha256=_sha256_file(path),
    )


def _inspect_output_wav(
    path: Path,
    *,
    expected_sample_rate_hz: int,
) -> ReferenceAudioSummary:
    if not path.is_file():
        raise PresetError("output_wav_missing")
    byte_size = path.stat().st_size
    if byte_size > MAX_WAV_BYTES:
        raise PresetError("output_wav_too_large")
    try:
        with wave.open(os.fspath(path), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width_bits = wav_file.getsampwidth() * 8
            sample_rate_hz = wav_file.getframerate()
            frame_count = wav_file.getnframes()
    except (wave.Error, EOFError, OSError) as exc:
        raise PresetError("invalid_output_wav") from exc
    if sample_rate_hz != expected_sample_rate_hz or frame_count <= 0:
        raise PresetError("output_wav_contract_mismatch")
    duration_ms = (frame_count * 1_000 + sample_rate_hz // 2) // sample_rate_hz
    return ReferenceAudioSummary(
        sample_rate_hz=sample_rate_hz,
        channels=channels,
        sample_width_bits=sample_width_bits,
        frame_count=frame_count,
        duration_ms=duration_ms,
        byte_size=byte_size,
        sha256=_sha256_file(path),
    )


def probe_local_runtime(
    required_packages: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Probe platform and installed MLX runtime packages without importing MLX."""

    package_names = sorted(
        set(required_packages)
        if required_packages is not None
        else REQUIRED_MLX_RUNTIME_PACKAGES
    )
    packages: dict[str, dict[str, Any]] = {}
    for name in package_names:
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = {"installed": False, "version": None}
        else:
            packages[name] = {"installed": True, "version": version}

    machine = platform.machine()
    system = sys.platform
    is_apple_silicon = system == "darwin" and machine.lower() == "arm64"
    mlx_audio_version = packages.get("mlx-audio", {}).get("version")
    mlx_audio_supported = mlx_audio_version in SUPPORTED_MLX_AUDIO_VERSIONS
    all_installed = all(entry["installed"] for entry in packages.values())
    missing_packages = [
        name for name, entry in packages.items() if not entry["installed"]
    ]

    return {
        "platform": system,
        "system": platform.system(),
        "machine": machine,
        "is_apple_silicon": is_apple_silicon,
        "python_implementation": platform.python_implementation(),
        "python_version": platform.python_version(),
        "packages": packages,
        "missing_packages": missing_packages,
        "mlx_audio_version_supported": mlx_audio_supported,
        "live_runtime_ready": bool(
            is_apple_silicon and all_installed and mlx_audio_supported
        ),
    }


def receipt_path_for(output_path: Path) -> Path:
    """Return the sibling receipt path `<output>.receipt.json`."""

    return Path(f"{output_path}.receipt.json")


def _write_json_file(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = (
        json.dumps(
            document,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    path.write_text(rendered, encoding="utf-8")


def _resolve_generation_request(
    preset: MlxAudioPreset,
    *,
    lang: str | None,
    ref_audio: Path | None,
    ref_text: str | None,
    text: str,
    temperature: float | None,
    top_k: int | None,
    top_p: float | None,
    repetition_penalty: float | None,
    max_tokens: int | None,
    seed: int | None,
) -> GenerationRequest:
    defaults = preset.generation_defaults
    resolved_lang = defaults.supported_languages[0] if lang is None else lang
    if resolved_lang not in defaults.supported_languages:
        raise PresetError(
            "unsupported_preset_language",
            f"language '{resolved_lang}' is not enabled by preset '{preset.preset_id}'",
        )
    lang_code = LANGUAGE_TO_QWEN_LANG_CODE[resolved_lang]

    resolved_text = _require_single_line_text(text, "invalid_target_text")
    resolved_ref_text = (
        _require_single_line_text(ref_text, "invalid_reference_text")
        if ref_text is not None
        else None
    )

    resolved_temperature = (
        defaults.temperature
        if temperature is None
        else _require_number(
            temperature,
            "invalid_temperature",
            exclusive_minimum=0.0,
            maximum=2.0,
        )
    )
    resolved_top_k = (
        defaults.top_k
        if top_k is None
        else _require_int(top_k, "invalid_top_k", minimum=1, maximum=10_000)
    )
    resolved_top_p = (
        defaults.top_p
        if top_p is None
        else _require_number(
            top_p,
            "invalid_top_p",
            exclusive_minimum=0.0,
            maximum=1.0,
        )
    )
    resolved_repetition_penalty = (
        defaults.repetition_penalty
        if repetition_penalty is None
        else _require_number(
            repetition_penalty,
            "repetition_penalty_below_icl_floor",
            minimum=ICL_REPETITION_PENALTY_FLOOR,
            maximum=10.0,
        )
    )
    resolved_max_tokens = (
        defaults.max_tokens
        if max_tokens is None
        else _require_int(max_tokens, "invalid_max_tokens", minimum=1, maximum=100_000)
    )
    resolved_seed = (
        defaults.default_seed
        if seed is None
        else _require_int(seed, "invalid_seed", minimum=0, maximum=2**32 - 1)
    )

    return GenerationRequest(
        preset_id=preset.preset_id,
        reference_path=ref_audio,
        reference_text=resolved_ref_text,
        target_text=resolved_text,
        language=resolved_lang,
        lang_code=lang_code,
        temperature=resolved_temperature,
        top_k=resolved_top_k,
        top_p=resolved_top_p,
        repetition_penalty=resolved_repetition_penalty,
        max_tokens=resolved_max_tokens,
        stream=False,
        seed=resolved_seed,
    )


def _validate_output_wav_path(output_path: Path) -> None:
    if output_path.exists() and output_path.is_dir():
        raise PresetError("output_path_is_directory")
    if output_path.suffix.lower() != ".wav":
        raise PresetError(
            "invalid_output_extension",
            "output audio path must end with '.wav'",
        )


def _validate_model_snapshot_dir(model_snapshot: Path | None) -> Path:
    if model_snapshot is None:
        raise PresetError(
            "model_snapshot_missing",
            "--model-snapshot must point to a local model snapshot directory",
        )
    if not model_snapshot.exists():
        raise PresetError(
            "model_snapshot_missing",
            "local model snapshot directory does not exist (weights are never auto-downloaded)",
        )
    if not model_snapshot.is_dir():
        raise PresetError(
            "model_snapshot_not_directory",
            "local model snapshot path must be a directory",
        )
    try:
        next(model_snapshot.iterdir())
    except StopIteration as exc:
        raise PresetError(
            "model_snapshot_empty",
            "local model snapshot directory is empty",
        ) from exc
    return model_snapshot


def _validate_live_model_contract(
    contract: Mapping[str, Any],
    preset: MlxAudioPreset,
    request: GenerationRequest,
) -> None:
    expected_keys = {
        "architecture",
        "tts_model_type",
        "reference_encoder",
        "sample_rate_hz",
        "supported_languages",
    }
    if not isinstance(contract, Mapping) or set(contract) != expected_keys:
        raise PresetError("invalid_backend_model_contract")
    languages = contract.get("supported_languages")
    if (
        contract.get("architecture") != preset.model.family
        or contract.get("tts_model_type") != preset.model.variant
        or contract.get("reference_encoder") is not True
        or contract.get("sample_rate_hz") != preset.model.output_sample_rate_hz
        or not isinstance(languages, (list, tuple))
        or not languages
        or any(
            not isinstance(item, str) or not SAFE_LANG_CODE_RE.fullmatch(item)
            for item in languages
        )
    ):
        raise PresetError("backend_model_contract_mismatch")
    if request.lang_code not in set(languages):
        raise PresetError("unsupported_target_language_code")


class OfflineMockBackend:
    """Deterministic pure-stdlib synthetic tone backend (no live weights)."""

    SAMPLE_RATE_HZ = 24_000
    CHANNELS = 1
    SAMPLE_WIDTH_BYTES = 2

    def load(self, model_snapshot: Path | None) -> Mapping[str, Any]:
        del model_snapshot
        return {
            "architecture": "qwen3_tts",
            "tts_model_type": "base",
            "reference_encoder": False,
            "sample_rate_hz": self.SAMPLE_RATE_HZ,
            "supported_languages": tuple(sorted(LANGUAGE_TO_QWEN_LANG_CODE.values())),
            "execution_mode": "offline_mock_no_live_weights",
            "live_weights_executed": False,
        }

    def synthesize(
        self,
        request: GenerationRequest,
        output_path: Path,
    ) -> Mapping[str, Any]:
        if request.repetition_penalty < ICL_REPETITION_PENALTY_FLOOR:
            raise PresetError("repetition_penalty_below_icl_floor")
        _validate_output_wav_path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        seed_material = json.dumps(
            {
                "preset_id": request.preset_id,
                "lang_code": request.lang_code,
                "target_text": request.target_text,
                "seed": request.seed,
                "temperature": round(request.temperature, 6),
                "repetition_penalty": round(request.repetition_penalty, 6),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha256(seed_material).digest()

        frequency_hz = 260.0 + float(digest[0])
        text_bytes = len(request.target_text.encode("utf-8"))
        frame_count = max(
            self.SAMPLE_RATE_HZ,
            min(self.SAMPLE_RATE_HZ * 3, self.SAMPLE_RATE_HZ + text_bytes * 240),
        )
        fade_frames = min(480, frame_count // 10)
        peak_amplitude = 4915.0  # ~ -16.5 dBFS pure sine tone

        samples = bytearray(frame_count * self.SAMPLE_WIDTH_BYTES)
        angular_step = (2.0 * math.pi * frequency_hz) / self.SAMPLE_RATE_HZ
        for index in range(frame_count):
            envelope = 1.0
            if fade_frames > 0:
                if index < fade_frames:
                    envelope = index / fade_frames
                elif index >= frame_count - fade_frames:
                    envelope = (frame_count - 1 - index) / fade_frames
            value = int(round(math.sin(angular_step * index) * peak_amplitude * envelope))
            struct.pack_into("<h", samples, index * 2, value)

        with wave.open(os.fspath(output_path), "wb") as wav_file:
            wav_file.setnchannels(self.CHANNELS)
            wav_file.setsampwidth(self.SAMPLE_WIDTH_BYTES)
            wav_file.setframerate(self.SAMPLE_RATE_HZ)
            wav_file.writeframes(bytes(samples))

        return {
            "execution_mode": "offline_mock_no_live_weights",
            "live_weights_executed": False,
            "metrics_status": "unmeasured_offline",
            "metrics": {
                "mos": None,
                "rtf": None,
                "cer": None,
                "wer": None,
            },
            "synthetic_tone": {
                "waveform": "sine",
                "frequency_hz": frequency_hz,
                "frame_count": frame_count,
                "sample_rate_hz": self.SAMPLE_RATE_HZ,
            },
        }


class MlxAudioLiveBackend:
    """Lazy Apple Silicon `mlx-audio` 0.5.1 backend aligned with Qwen zero-shot runner."""

    def __init__(self) -> None:
        self._model: Any = None
        self._mx: Any = None
        self._np: Any = None
        self._write_audio: Any = None

    def load(self, model_snapshot: Path | None) -> Mapping[str, Any]:
        snapshot = _validate_model_snapshot_dir(model_snapshot)
        enforce_local_offline_env()

        try:
            mlx_audio_version = importlib.metadata.version("mlx-audio")
        except importlib.metadata.PackageNotFoundError as exc:
            raise PresetError(
                "mlx_audio_not_installed",
                "mlx-audio 0.5.1 is not installed; install Apple Silicon runtime dependencies (see docs/MLX_AUDIO_PRESET.md)",
            ) from exc
        if mlx_audio_version not in SUPPORTED_MLX_AUDIO_VERSIONS:
            raise PresetError(
                "unsupported_mlx_audio_version",
                f"expected mlx-audio 0.5.1, found {mlx_audio_version}",
            )

        try:
            import mlx.core as mx
            import numpy as np
            from mlx_audio.audio_io import write as write_audio
            from mlx_audio.tts.utils import load_model
        except ImportError as exc:
            raise PresetError(
                "mlx_backend_import_failed",
                "failed to import mlx / mlx_audio / numpy runtime; see docs/MLX_AUDIO_PRESET.md",
            ) from exc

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

        model = load_model(snapshot, lazy=False, strict=True)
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
            raise PresetError("mlx_runtime_capability_mismatch")

        get_supported_languages = getattr(model, "get_supported_languages", None)
        if not callable(get_supported_languages):
            raise PresetError("mlx_language_capability_missing")
        supported_languages = get_supported_languages()
        if not isinstance(supported_languages, (list, tuple)):
            raise PresetError("mlx_language_capability_mismatch")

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
            raise PresetError("mlx_backend_not_loaded")
        if request.reference_path is None or request.reference_text is None:
            raise PresetError("missing_live_reference")
        if request.repetition_penalty < ICL_REPETITION_PENALTY_FLOOR:
            raise PresetError("repetition_penalty_below_icl_floor")
        _validate_output_wav_path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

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
            raise PresetError("mlx_backend_result_count_mismatch")
        result = results[0]
        self._write_audio(
            output_path,
            self._np.asarray(result.audio),
            result.sample_rate,
            format="wav",
        )
        return {
            "wall_latency_seconds": round(elapsed, 6),
            "processing_time_seconds": float(result.processing_time_seconds),
            "token_count": int(result.token_count),
            "peak_memory_gb": max(
                float(result.peak_memory_usage),
                float(self._mx.get_peak_memory() / 1e9),
            ),
        }


def build_plan(
    preset: MlxAudioPreset,
    *,
    lang: str | None = None,
    ref_audio: Path | None = None,
    ref_text: str | None = None,
    text: str | None = None,
    temperature: float | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
    model_snapshot: Path | None = None,
    runtime_probe: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate preset, optional reference WAV, and overrides without loading weights."""

    request = _resolve_generation_request(
        preset,
        lang=lang,
        ref_audio=ref_audio,
        ref_text=ref_text,
        text=DEFAULT_OFFLINE_MOCK_TEXT if text is None else text,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        max_tokens=max_tokens,
        seed=seed,
    )
    reference_summary = (
        validate_reference_wav(ref_audio, preset.reference_audio_contract)
        if ref_audio is not None
        else None
    )
    probe = (
        dict(runtime_probe)
        if runtime_probe is not None
        else probe_local_runtime(preset.runtime.required_packages)
    )
    snapshot_exists = model_snapshot.is_dir() if model_snapshot is not None else None

    return {
        "schema_version": PLAN_SCHEMA_VERSION,
        "execution_mode": "plan_only",
        "live_weights_executed": False,
        "preset_id": preset.preset_id,
        "preset_sha256": preset.sha256,
        "hardware_target": preset.hardware_target.to_dict(),
        "model": preset.model.to_dict(),
        "runtime_contract": preset.runtime.to_dict(),
        "runtime_probe": probe,
        "reference_audio_contract": preset.reference_audio_contract.to_dict(),
        "reference_audio": (
            reference_summary.to_dict() if reference_summary is not None else None
        ),
        "model_snapshot_provided": model_snapshot is not None,
        "model_snapshot_exists": snapshot_exists,
        "resolved_generation": {
            "language": request.language,
            "lang_code": request.lang_code,
            "temperature": request.temperature,
            "top_k": request.top_k,
            "top_p": request.top_p,
            "repetition_penalty": request.repetition_penalty,
            "max_tokens": request.max_tokens,
            "stream": request.stream,
            "seed": request.seed,
            "target_text_sha256": _text_sha256(request.target_text),
            "reference_text_provided": request.reference_text is not None,
        },
        "verification": preset.verification.to_dict(),
    }


def run_offline_mock(
    preset: MlxAudioPreset,
    *,
    output_path: Path,
    lang: str | None = None,
    ref_audio: Path | None = None,
    ref_text: str | None = None,
    text: str | None = None,
    temperature: float | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
    backend: SynthesisBackend | None = None,
    env: MutableMapping[str, str] | None = None,
) -> dict[str, Any]:
    """Execute deterministic offline synthetic WAV generation and write sibling receipt."""

    _validate_output_wav_path(output_path)
    enforced_env = enforce_local_offline_env(env, preset=preset)
    request = _resolve_generation_request(
        preset,
        lang=lang,
        ref_audio=ref_audio,
        ref_text=ref_text,
        text=DEFAULT_OFFLINE_MOCK_TEXT if text is None else text,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        max_tokens=max_tokens,
        seed=seed,
    )
    reference_summary = (
        validate_reference_wav(ref_audio, preset.reference_audio_contract)
        if ref_audio is not None
        else None
    )

    active_backend = backend if backend is not None else OfflineMockBackend()
    active_backend.load(None)
    backend_result = dict(active_backend.synthesize(request, output_path))
    output_audio = _inspect_output_wav(
        output_path,
        expected_sample_rate_hz=preset.model.output_sample_rate_hz,
    )

    receipt_file = receipt_path_for(output_path)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "preset_id": preset.preset_id,
        "preset_sha256": preset.sha256,
        "execution_mode": "offline_mock_no_live_weights",
        "live_weights_executed": False,
        "metrics_status": "unmeasured_offline",
        "metrics": {
            "mos": None,
            "rtf": None,
            "cer": None,
            "wer": None,
        },
        "offline_env_enforced": enforced_env,
        "output_file": output_path.name,
        "receipt_file": receipt_file.name,
        "output_audio": output_audio.to_dict(),
        "reference_audio": (
            reference_summary.to_dict() if reference_summary is not None else None
        ),
        "generation": {
            "language": request.language,
            "lang_code": request.lang_code,
            "temperature": request.temperature,
            "top_k": request.top_k,
            "top_p": request.top_p,
            "repetition_penalty": request.repetition_penalty,
            "max_tokens": request.max_tokens,
            "stream": request.stream,
            "seed": request.seed,
            "target_text_sha256": _text_sha256(request.target_text),
            "reference_text_sha256": (
                _text_sha256(request.reference_text)
                if request.reference_text is not None
                else None
            ),
        },
        "synthetic_tone": backend_result.get("synthetic_tone"),
    }
    _write_json_file(receipt_file, receipt)
    return receipt


def run_live(
    preset: MlxAudioPreset,
    *,
    model_snapshot: Path,
    ref_audio: Path,
    ref_text: str,
    text: str,
    lang: str,
    output_path: Path,
    temperature: float | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
    backend: SynthesisBackend | None = None,
    env: MutableMapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run live local MLX-Audio inference against an existing local model snapshot."""

    _validate_output_wav_path(output_path)
    snapshot = _validate_model_snapshot_dir(model_snapshot)
    enforced_env = enforce_local_offline_env(env, preset=preset)
    reference_summary = validate_reference_wav(
        ref_audio, preset.reference_audio_contract
    )
    request = _resolve_generation_request(
        preset,
        lang=lang,
        ref_audio=ref_audio,
        ref_text=ref_text,
        text=text,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        max_tokens=max_tokens,
        seed=seed,
    )

    active_backend = backend if backend is not None else MlxAudioLiveBackend()
    model_contract = active_backend.load(snapshot)
    _validate_live_model_contract(model_contract, preset, request)
    runtime_metadata = dict(active_backend.synthesize(request, output_path))
    output_audio = _inspect_output_wav(
        output_path,
        expected_sample_rate_hz=preset.model.output_sample_rate_hz,
    )

    processing_seconds = runtime_metadata.get("processing_time_seconds")
    measured_rtf: float | None = None
    if (
        isinstance(processing_seconds, (int, float))
        and not isinstance(processing_seconds, bool)
        and math.isfinite(processing_seconds)
        and processing_seconds >= 0
        and output_audio.duration_ms > 0
    ):
        measured_rtf = round(
            float(processing_seconds) / (output_audio.duration_ms / 1_000.0), 6
        )

    receipt_file = receipt_path_for(output_path)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "preset_id": preset.preset_id,
        "preset_sha256": preset.sha256,
        "execution_mode": "live_mlx_audio",
        "live_weights_executed": True,
        "metrics_status": "runtime_only_unscored",
        "metrics": {
            "mos": None,
            "rtf": measured_rtf,
            "cer": None,
            "wer": None,
        },
        "runtime_metadata": {
            "wall_latency_seconds": runtime_metadata.get("wall_latency_seconds"),
            "processing_time_seconds": runtime_metadata.get("processing_time_seconds"),
            "token_count": runtime_metadata.get("token_count"),
            "peak_memory_gb": runtime_metadata.get("peak_memory_gb"),
        },
        "offline_env_enforced": enforced_env,
        "output_file": output_path.name,
        "receipt_file": receipt_file.name,
        "output_audio": output_audio.to_dict(),
        "reference_audio": reference_summary.to_dict(),
        "generation": {
            "language": request.language,
            "lang_code": request.lang_code,
            "temperature": request.temperature,
            "top_k": request.top_k,
            "top_p": request.top_p,
            "repetition_penalty": request.repetition_penalty,
            "max_tokens": request.max_tokens,
            "stream": request.stream,
            "seed": request.seed,
            "target_text_sha256": _text_sha256(request.target_text),
            "reference_text_sha256": (
                _text_sha256(request.reference_text)
                if request.reference_text is not None
                else None
            ),
        },
    }
    _write_json_file(receipt_file, receipt)
    return receipt


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="m1-voice-mlx-preset",
        description=(
            "Validate and execute Apple Silicon MLX-Audio presets for Qwen3-TTS Base "
            "in strict offline mode."
        ),
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="List checked-in Apple Silicon MLX-Audio presets and exit.",
    )
    parser.add_argument(
        "--preset",
        type=str,
        help="Preset ID (e.g. qwen3-tts-0.6b-m1-local) or path to a preset JSON file.",
    )
    parser.add_argument(
        "--presets-dir",
        type=Path,
        default=None,
        help="Optional directory containing MLX-Audio preset JSON files.",
    )

    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--plan-only",
        action="store_true",
        help="Validate preset, optional reference WAV, and local runtime without loading weights (default).",
    )
    mode_group.add_argument(
        "--offline-mock",
        action="store_true",
        help="Generate a deterministic synthetic 24 kHz mono WAV and sibling receipt without live weights.",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Run local mlx-audio 0.5.1 inference using a locally downloaded --model-snapshot directory.",
    )

    parser.add_argument(
        "--model-snapshot",
        type=Path,
        default=None,
        help="Path to a local Hugging Face / MLX model snapshot directory (required for --live).",
    )
    parser.add_argument(
        "--ref-audio",
        type=Path,
        default=None,
        help="Path to a 24 kHz mono PCM16 reference WAV file (required for --live).",
    )
    parser.add_argument(
        "--ref-text",
        type=str,
        default=None,
        help="Exact single-line transcript of --ref-audio (required for --live).",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Target text to synthesize (required for --live).",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default=None,
        help="Target ISO language label (e.g. ko or en; required for --live).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination WAV path (required for --offline-mock and --live).",
    )

    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=None,
        help="Explicit ICL repetition penalty (>= 1.5).",
    )
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit clean JSON output to stdout.",
    )
    return parser


def _format_preset_list(presets: Sequence[MlxAudioPreset]) -> str:
    lines: list[str] = []
    for preset in presets:
        lines.append(
            f"{preset.preset_id}\t"
            f"{preset.model.repo_id}\t"
            f"{preset.hardware_target.recommended_unified_memory_gb}GB+\t"
            f"mlx-audio=={preset.runtime.mlx_audio_version}\t"
            f"metrics={preset.verification.metrics_status}\t"
            f"{preset.display_name}"
        )
    return "\n".join(lines)


def main(
    argv: Sequence[str] | None = None,
    *,
    backend: SynthesisBackend | None = None,
    presets_dir: Path | None = None,
    env: MutableMapping[str, str] | None = None,
) -> int:
    """CLI entry point for MLX-Audio preset validation and execution."""

    parser = _build_parser()
    args = parser.parse_args(argv)
    resolved_presets_dir = (
        args.presets_dir if args.presets_dir is not None else presets_dir
    )

    try:
        if args.list_presets:
            presets = discover_presets(resolved_presets_dir)
            if args.emit_json:
                payload = {
                    "schema_version": PRESET_SCHEMA_VERSION,
                    "presets": [preset.to_dict() for preset in presets],
                }
                print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
            else:
                print(_format_preset_list(presets))
            return 0

        if not args.preset:
            raise PresetError(
                "missing_preset_argument",
                "specify --preset <preset_id_or_path> or --list-presets",
            )

        preset = load_preset(args.preset, presets_dir=resolved_presets_dir)

        if args.offline_mock:
            if args.output is None:
                raise PresetError(
                    "missing_output_path",
                    "--offline-mock requires --output <wav_path>",
                )
            result = run_offline_mock(
                preset,
                output_path=args.output,
                lang=args.lang,
                ref_audio=args.ref_audio,
                ref_text=args.ref_text,
                text=args.text,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                max_tokens=args.max_tokens,
                seed=args.seed,
                backend=backend,
                env=env,
            )
        elif args.live:
            missing_live = [
                flag
                for flag, value in (
                    ("--model-snapshot", args.model_snapshot),
                    ("--ref-audio", args.ref_audio),
                    ("--ref-text", args.ref_text),
                    ("--text", args.text),
                    ("--lang", args.lang),
                    ("--output", args.output),
                )
                if value is None
            ]
            if missing_live:
                raise PresetError(
                    "missing_live_arguments",
                    f"--live requires: {', '.join(missing_live)}",
                )
            result = run_live(
                preset,
                model_snapshot=args.model_snapshot,
                ref_audio=args.ref_audio,
                ref_text=args.ref_text,
                text=args.text,
                lang=args.lang,
                output_path=args.output,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                max_tokens=args.max_tokens,
                seed=args.seed,
                backend=backend,
                env=env,
            )
        else:
            result = build_plan(
                preset,
                lang=args.lang,
                ref_audio=args.ref_audio,
                ref_text=args.ref_text,
                text=args.text,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                max_tokens=args.max_tokens,
                seed=args.seed,
                model_snapshot=args.model_snapshot,
            )
    except PresetError as exc:
        if args.emit_json:
            print(
                json.dumps(
                    {"error": {"code": exc.code, "message": exc.detail}},
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                file=sys.stderr,
            )
        else:
            print(str(exc), file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
