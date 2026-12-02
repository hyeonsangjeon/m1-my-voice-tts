from __future__ import annotations

import contextlib
import copy
import importlib.metadata
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest import mock
import wave

try:
    from jsonschema import Draft202012Validator
except ImportError:  # pragma: no cover - bare stdlib runs without contracts extra
    Draft202012Validator = None

from m1_voice_tts.inference.mlx_audio import (
    GenerationRequest,
    MlxAudioLiveBackend,
    OfflineMockBackend,
    PRESET_SCHEMA_VERSION,
    PresetError,
    RECEIPT_SCHEMA_VERSION,
    REQUIRED_MLX_RUNTIME_PACKAGES,
    build_plan,
    discover_presets,
    enforce_local_offline_env,
    load_preset,
    main,
    probe_local_runtime,
    receipt_path_for,
    run_live,
    run_offline_mock,
    validate_preset_document,
    validate_reference_wav,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPOSITORY_ROOT / "schemas" / "mlx-audio-preset-v1.schema.json"
PRESETS_DIR = REPOSITORY_ROOT / "presets" / "mlx_audio"


def write_pcm_wav(
    path: Path,
    *,
    sample_rate_hz: int = 24_000,
    channels: int = 1,
    sample_width_bytes: int = 2,
    duration_ms: int = 4_000,
    sample_value: int = 1_000,
) -> Path:
    frame_count = (sample_rate_hz * duration_ms) // 1_000
    if sample_width_bytes == 1:
        frame = bytes([128]) * channels
    else:
        frame = (
            int(sample_value).to_bytes(sample_width_bytes, "little", signed=True)
            * channels
        )
    with wave.open(os.fspath(path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width_bytes)
        wav_file.setframerate(sample_rate_hz)
        wav_file.writeframes(frame * frame_count)
    return path


def assert_schema_structure(
    test_case: unittest.TestCase,
    root_schema: dict[str, object],
    schema: dict[str, object],
    instance: object,
    *,
    path: str = "$",
) -> None:
    """Pure-stdlib JSON Schema Draft 2020-12 verifier for bare-Python test runs."""

    resolved = dict(schema)
    if "$ref" in resolved:
        ref = str(resolved.pop("$ref"))
        test_case.assertTrue(ref.startswith("#/$defs/"), f"unsupported $ref: {ref}")
        def_name = ref.split("/", 2)[2]
        defs = root_schema.get("$defs", {})
        test_case.assertIsInstance(defs, dict)
        merged = dict(defs[def_name])  # type: ignore[index]
        merged.update(resolved)
        resolved = merged

    expected_type = resolved.get("type")
    if expected_type == "object":
        test_case.assertIsInstance(instance, dict, path)
        assert isinstance(instance, dict)
        required = resolved.get("required", [])
        test_case.assertTrue(set(required).issubset(instance), path)  # type: ignore[arg-type]
        properties = resolved.get("properties", {})
        assert isinstance(properties, dict)
        for key, value in instance.items():
            if key in properties:
                assert_schema_structure(
                    test_case,
                    root_schema,
                    properties[key],
                    value,
                    path=f"{path}.{key}",
                )
            elif resolved.get("additionalProperties") is False:
                test_case.fail(f"{path}.{key} is not allowed by schema")
    elif expected_type == "array":
        test_case.assertIsInstance(instance, list, path)
        assert isinstance(instance, list)
        if "minItems" in resolved:
            test_case.assertGreaterEqual(len(instance), resolved["minItems"], path)  # type: ignore[arg-type]
        if "maxItems" in resolved:
            test_case.assertLessEqual(len(instance), resolved["maxItems"], path)  # type: ignore[arg-type]
        if resolved.get("uniqueItems") is True:
            test_case.assertEqual(len(set(instance)), len(instance), path)
        item_schema = resolved.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(instance):
                assert_schema_structure(
                    test_case,
                    root_schema,
                    item_schema,
                    item,
                    path=f"{path}[{idx}]",
                )
        for clause in resolved.get("allOf", []):  # type: ignore[union-attr]
            if isinstance(clause, dict) and "contains" in clause:
                const_val = clause["contains"]["const"]
                test_case.assertIn(const_val, instance, path)
    elif expected_type == "string":
        test_case.assertIsInstance(instance, str, path)
        assert isinstance(instance, str)
        if "minLength" in resolved:
            test_case.assertGreaterEqual(len(instance), resolved["minLength"], path)  # type: ignore[arg-type]
        if "maxLength" in resolved:
            test_case.assertLessEqual(len(instance), resolved["maxLength"], path)  # type: ignore[arg-type]
        if "pattern" in resolved:
            test_case.assertIsNotNone(re.search(str(resolved["pattern"]), instance), path)
    elif expected_type == "integer":
        test_case.assertIsInstance(instance, int, path)
        test_case.assertNotIsInstance(instance, bool, path)
        assert isinstance(instance, int)
        if "minimum" in resolved:
            test_case.assertGreaterEqual(instance, resolved["minimum"], path)  # type: ignore[arg-type]
        if "maximum" in resolved:
            test_case.assertLessEqual(instance, resolved["maximum"], path)  # type: ignore[arg-type]
    elif expected_type == "number":
        test_case.assertIsInstance(instance, (int, float), path)
        test_case.assertNotIsInstance(instance, bool, path)
        assert isinstance(instance, (int, float))
        if "minimum" in resolved:
            test_case.assertGreaterEqual(instance, resolved["minimum"], path)  # type: ignore[arg-type]
        if "exclusiveMinimum" in resolved:
            test_case.assertGreater(instance, resolved["exclusiveMinimum"], path)  # type: ignore[arg-type]
        if "maximum" in resolved:
            test_case.assertLessEqual(instance, resolved["maximum"], path)  # type: ignore[arg-type]
    elif expected_type == "boolean":
        test_case.assertIsInstance(instance, bool, path)
    elif expected_type == "null":
        test_case.assertIsNone(instance, path)

    if "const" in resolved:
        test_case.assertEqual(type(instance), type(resolved["const"]), path)
        test_case.assertEqual(instance, resolved["const"], path)
    if "enum" in resolved:
        test_case.assertIn(instance, resolved["enum"], path)  # type: ignore[arg-type]


class FakeLiveBackend:
    """Injected live backend recording env state and GenerationRequest."""

    def __init__(
        self,
        *,
        env_to_observe: dict[str, str] | None = None,
        contract_override: dict[str, object] | None = None,
    ) -> None:
        self.env_to_observe = env_to_observe
        self.contract_override = contract_override
        self.loaded_snapshots: list[Path | None] = []
        self.observed_env_at_load: dict[str, str | None] = {}
        self.requests: list[GenerationRequest] = []

    def load(self, model_snapshot: Path | None) -> dict[str, object]:
        self.loaded_snapshots.append(model_snapshot)
        source_env = self.env_to_observe if self.env_to_observe is not None else os.environ
        self.observed_env_at_load = {
            key: source_env.get(key)
            for key in (
                "HF_HUB_OFFLINE",
                "HF_HUB_DISABLE_TELEMETRY",
                "TRANSFORMERS_OFFLINE",
                "TOKENIZERS_PARALLELISM",
            )
        }
        contract: dict[str, object] = {
            "architecture": "qwen3_tts",
            "tts_model_type": "base",
            "reference_encoder": True,
            "sample_rate_hz": 24_000,
            "supported_languages": ("english", "korean"),
        }
        if self.contract_override:
            contract.update(self.contract_override)
        return contract

    def synthesize(
        self,
        request: GenerationRequest,
        output_path: Path,
    ) -> dict[str, object]:
        self.requests.append(request)
        write_pcm_wav(output_path, duration_ms=2_000, sample_value=420)
        return {
            "wall_latency_seconds": 0.42,
            "processing_time_seconds": 0.4,
            "token_count": 32,
            "peak_memory_gb": 1.25,
        }


class MlxAudioPresetSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = json.loads(SCHEMA_PATH.read_text("utf-8"))
        cls.validator = None
        if Draft202012Validator is not None:
            Draft202012Validator.check_schema(cls.schema)
            cls.validator = Draft202012Validator(cls.schema)

    def test_schema_enforces_strict_draft_2020_12_and_no_additional_properties(self) -> None:
        self.assertEqual(
            self.schema["$schema"],
            "https://json-schema.org/draft/2020-12/schema",
        )
        self.assertEqual(
            self.schema["properties"]["schema_version"]["const"],
            PRESET_SCHEMA_VERSION,
        )

        def assert_all_objects_strict(node: object, location: str) -> None:
            if isinstance(node, dict):
                if node.get("type") == "object":
                    self.assertIs(
                        node.get("additionalProperties"),
                        False,
                        f"additionalProperties must be false at {location}",
                    )
                for key, child in node.items():
                    assert_all_objects_strict(child, f"{location}.{key}")
            elif isinstance(node, list):
                for idx, child in enumerate(node):
                    assert_all_objects_strict(child, f"{location}[{idx}]")

        assert_all_objects_strict(self.schema, "$")

    def test_checked_in_presets_are_valid_and_honest(self) -> None:
        preset_files = sorted(PRESETS_DIR.glob("*.json"))
        self.assertEqual(
            [path.stem for path in preset_files],
            ["qwen3-tts-0.6b-m1-local", "qwen3-tts-1.7b-m1-local"],
        )

        for path in preset_files:
            raw = json.loads(path.read_text("utf-8"))
            assert_schema_structure(self, self.schema, self.schema, raw)
            if self.validator is not None:
                self.validator.validate(raw)

            preset = validate_preset_document(raw)
            self.assertEqual(preset.preset_id, path.stem)
            self.assertIs(preset.model.weights_bundled, False)
            self.assertEqual(preset.model.output_sample_rate_hz, 24_000)
            self.assertEqual(preset.runtime.mlx_audio_version, "0.5.1")
            self.assertEqual(preset.runtime.network_policy, "loopback_offline_only")
            self.assertTrue(
                REQUIRED_MLX_RUNTIME_PACKAGES.issubset(preset.runtime.required_packages)
            )
            self.assertGreaterEqual(preset.generation_defaults.repetition_penalty, 1.5)
            self.assertIs(preset.generation_defaults.stream, False)
            self.assertIs(preset.verification.offline_verification_supported, True)
            self.assertIs(preset.verification.live_weights_executed, False)
            self.assertEqual(preset.verification.metrics_status, "unmeasured_offline")
            self.assertEqual(
                dict(preset.verification.reported_metrics),
                {"mos": None, "rtf": None, "cer": None, "wer": None},
            )

    def test_fabricated_metrics_and_unsafe_mutations_are_rejected(self) -> None:
        base = json.loads((PRESETS_DIR / "qwen3-tts-0.6b-m1-local.json").read_text("utf-8"))

        fabricated = copy.deepcopy(base)
        fabricated["verification"]["reported_metrics"]["mos"] = 4.35
        with self.assertRaises(PresetError) as ctx:
            validate_preset_document(fabricated)
        self.assertEqual(ctx.exception.code, "fabricated_metrics_forbidden")
        if self.validator is not None:
            self.assertTrue(list(self.validator.iter_errors(fabricated)))

        executed_claim = copy.deepcopy(base)
        executed_claim["verification"]["live_weights_executed"] = True
        with self.assertRaises(PresetError) as ctx:
            validate_preset_document(executed_claim)
        self.assertEqual(ctx.exception.code, "live_weights_executed_must_be_false")
        if self.validator is not None:
            self.assertTrue(list(self.validator.iter_errors(executed_claim)))

        extra_field = copy.deepcopy(base)
        extra_field["unexpected"] = "nope"
        with self.assertRaises(PresetError) as ctx:
            validate_preset_document(extra_field)
        self.assertEqual(ctx.exception.code, "invalid_preset_keys")
        if self.validator is not None:
            self.assertTrue(list(self.validator.iter_errors(extra_field)))

        low_penalty = copy.deepcopy(base)
        low_penalty["generation_defaults"]["repetition_penalty"] = 1.2
        with self.assertRaises(PresetError) as ctx:
            validate_preset_document(low_penalty)
        self.assertEqual(ctx.exception.code, "repetition_penalty_below_icl_floor")
        if self.validator is not None:
            self.assertTrue(list(self.validator.iter_errors(low_penalty)))

        missing_pkg = copy.deepcopy(base)
        missing_pkg["runtime"]["required_packages"].remove("mlx-audio")
        with self.assertRaises(PresetError) as ctx:
            validate_preset_document(missing_pkg)
        self.assertIn(
            ctx.exception.code,
            {"invalid_required_packages", "missing_required_mlx_packages"},
        )
        if self.validator is not None:
            self.assertTrue(list(self.validator.iter_errors(missing_pkg)))


class MlxAudioPresetRuntimeAndCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="mlx-preset-test-")
        self.root = Path(self.temporary.name)
        self.preset = load_preset("qwen3-tts-0.6b-m1-local", presets_dir=PRESETS_DIR)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _run_cli(
        self,
        argv: list[str],
        *,
        backend: object | None = None,
        env: dict[str, str] | None = None,
    ) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(
                argv,
                backend=backend,  # type: ignore[arg-type]
                presets_dir=PRESETS_DIR,
                env=env,
            )
        return code, stdout.getvalue(), stderr.getvalue()

    def test_discover_presets_and_list_presets_cli(self) -> None:
        presets = discover_presets(PRESETS_DIR)
        self.assertEqual(
            [item.preset_id for item in presets],
            ["qwen3-tts-0.6b-m1-local", "qwen3-tts-1.7b-m1-local"],
        )

        code, out, err = self._run_cli(["--list-presets"])
        self.assertEqual(code, 0, err)
        self.assertIn("qwen3-tts-0.6b-m1-local", out)
        self.assertIn("qwen3-tts-1.7b-m1-local", out)
        self.assertIn("unmeasured_offline", out)

        code_json, out_json, err_json = self._run_cli(["--list-presets", "--json"])
        self.assertEqual(code_json, 0, err_json)
        parsed = json.loads(out_json)
        self.assertEqual(parsed["schema_version"], PRESET_SCHEMA_VERSION)
        self.assertEqual(len(parsed["presets"]), 2)

    def test_reference_wav_validation_accepts_valid_and_rejects_mismatches(self) -> None:
        contract = self.preset.reference_audio_contract
        valid_wav = write_pcm_wav(self.root / "valid.wav", duration_ms=4_000)
        summary = validate_reference_wav(valid_wav, contract)
        self.assertEqual(summary.sample_rate_hz, 24_000)
        self.assertEqual(summary.channels, 1)
        self.assertEqual(summary.sample_width_bits, 16)
        self.assertEqual(summary.duration_ms, 4_000)
        self.assertRegex(summary.sha256, r"^[0-9a-f]{64}$")

        wrong_rate = write_pcm_wav(
            self.root / "rate16k.wav", sample_rate_hz=16_000, duration_ms=4_000
        )
        with self.assertRaises(PresetError) as ctx:
            validate_reference_wav(wrong_rate, contract)
        self.assertEqual(ctx.exception.code, "reference_wav_sample_rate_mismatch")
        self.assertNotIn(str(self.root), str(ctx.exception))

        stereo = write_pcm_wav(self.root / "stereo.wav", channels=2, duration_ms=4_000)
        with self.assertRaises(PresetError) as ctx:
            validate_reference_wav(stereo, contract)
        self.assertEqual(ctx.exception.code, "reference_wav_channels_mismatch")

        width_8bit = write_pcm_wav(
            self.root / "width8.wav", sample_width_bytes=1, duration_ms=4_000
        )
        with self.assertRaises(PresetError) as ctx:
            validate_reference_wav(width_8bit, contract)
        self.assertEqual(ctx.exception.code, "reference_wav_sample_width_mismatch")

        too_short = write_pcm_wav(self.root / "short.wav", duration_ms=1_000)
        with self.assertRaises(PresetError) as ctx:
            validate_reference_wav(too_short, contract)
        self.assertEqual(ctx.exception.code, "reference_wav_duration_out_of_range")

        corrupt = self.root / "corrupt.wav"
        corrupt.write_bytes(b"not-a-wav-file")
        with self.assertRaises(PresetError) as ctx:
            validate_reference_wav(corrupt, contract)
        self.assertEqual(ctx.exception.code, "invalid_reference_wav")

    def test_probe_local_runtime_handles_missing_packages_without_crashing(self) -> None:
        def fake_version(name: str) -> str:
            if name == "numpy":
                return "2.1.0"
            raise importlib.metadata.PackageNotFoundError(name)

        with mock.patch("importlib.metadata.version", side_effect=fake_version):
            probe = probe_local_runtime(self.preset.runtime.required_packages)

        self.assertFalse(probe["live_runtime_ready"])
        self.assertFalse(probe["mlx_audio_version_supported"])
        self.assertTrue(probe["packages"]["numpy"]["installed"])
        self.assertEqual(probe["packages"]["numpy"]["version"], "2.1.0")
        self.assertFalse(probe["packages"]["mlx-audio"]["installed"])
        self.assertIn("mlx-audio", probe["missing_packages"])

    def test_plan_only_cli_with_and_without_reference_and_rejects_bad_overrides(self) -> None:
        code, out, err = self._run_cli(
            ["--preset", "qwen3-tts-0.6b-m1-local", "--plan-only", "--json"]
        )
        self.assertEqual(code, 0, err)
        plan = json.loads(out)
        self.assertEqual(plan["execution_mode"], "plan_only")
        self.assertIs(plan["live_weights_executed"], False)
        self.assertIsNone(plan["reference_audio"])
        self.assertEqual(plan["verification"]["metrics_status"], "unmeasured_offline")
        self.assertEqual(
            plan["verification"]["reported_metrics"],
            {"mos": None, "rtf": None, "cer": None, "wer": None},
        )
        self.assertEqual(plan["resolved_generation"]["language"], "ko")
        self.assertEqual(plan["resolved_generation"]["lang_code"], "korean")

        ref_wav = write_pcm_wav(self.root / "plan-ref.wav", duration_ms=5_000)
        preset_path = PRESETS_DIR / "qwen3-tts-1.7b-m1-local.json"
        code2, out2, err2 = self._run_cli(
            [
                "--preset",
                str(preset_path),
                "--plan-only",
                "--ref-audio",
                str(ref_wav),
                "--lang",
                "en",
                "--repetition-penalty",
                "1.6",
            ]
        )
        self.assertEqual(code2, 0, err2)
        plan2 = json.loads(out2)
        self.assertEqual(plan2["preset_id"], "qwen3-tts-1.7b-m1-local")
        self.assertEqual(plan2["reference_audio"]["duration_ms"], 5_000)
        self.assertEqual(plan2["resolved_generation"]["lang_code"], "english")
        self.assertEqual(plan2["resolved_generation"]["repetition_penalty"], 1.6)

        bad_code, _, bad_err = self._run_cli(
            [
                "--preset",
                "qwen3-tts-0.6b-m1-local",
                "--plan-only",
                "--repetition-penalty",
                "1.2",
                "--json",
            ]
        )
        self.assertEqual(bad_code, 1)
        self.assertEqual(
            json.loads(bad_err)["error"]["code"],
            "repetition_penalty_below_icl_floor",
        )

        bad_lang_code, _, bad_lang_err = self._run_cli(
            [
                "--preset",
                "qwen3-tts-0.6b-m1-local",
                "--plan-only",
                "--lang",
                "fr",
                "--json",
            ]
        )
        self.assertEqual(bad_lang_code, 1)
        self.assertEqual(
            json.loads(bad_lang_err)["error"]["code"],
            "unsupported_preset_language",
        )

    def test_offline_mock_cli_produces_deterministic_wav_and_honest_receipt(self) -> None:
        ref_wav = write_pcm_wav(self.root / "ref.wav", duration_ms=4_000)
        out_a = self.root / "mock-a.wav"
        out_b = self.root / "mock-b.wav"
        env_a: dict[str, str] = {}
        env_b: dict[str, str] = {}

        code_a, stdout_a, stderr_a = self._run_cli(
            [
                "--preset",
                "qwen3-tts-0.6b-m1-local",
                "--offline-mock",
                "--ref-audio",
                str(ref_wav),
                "--lang",
                "ko",
                "--text",
                "오프라인 검증 문장입니다.",
                "--seed",
                "77",
                "--output",
                str(out_a),
            ],
            env=env_a,
        )
        self.assertEqual(code_a, 0, stderr_a)

        code_b, stdout_b, stderr_b = self._run_cli(
            [
                "--preset",
                "qwen3-tts-0.6b-m1-local",
                "--offline-mock",
                "--ref-audio",
                str(ref_wav),
                "--lang",
                "ko",
                "--text",
                "오프라인 검증 문장입니다.",
                "--seed",
                "77",
                "--output",
                str(out_b),
            ],
            env=env_b,
        )
        self.assertEqual(code_b, 0, stderr_b)

        self.assertTrue(out_a.is_file())
        self.assertTrue(out_b.is_file())
        self.assertEqual(out_a.read_bytes(), out_b.read_bytes())

        with wave.open(os.fspath(out_a), "rb") as wav_file:
            self.assertEqual(wav_file.getframerate(), 24_000)
            self.assertEqual(wav_file.getnchannels(), 1)
            self.assertEqual(wav_file.getsampwidth(), 2)
            self.assertGreater(wav_file.getnframes(), 0)

        receipt_path = receipt_path_for(out_a)
        self.assertEqual(receipt_path.name, "mock-a.wav.receipt.json")
        self.assertTrue(receipt_path.is_file())
        receipt = json.loads(receipt_path.read_text("utf-8"))
        stdout_receipt = json.loads(stdout_a)
        self.assertEqual(receipt, stdout_receipt)
        self.assertEqual(receipt["schema_version"], RECEIPT_SCHEMA_VERSION)
        self.assertEqual(receipt["execution_mode"], "offline_mock_no_live_weights")
        self.assertIs(receipt["live_weights_executed"], False)
        self.assertEqual(receipt["metrics_status"], "unmeasured_offline")
        self.assertEqual(
            receipt["metrics"],
            {"mos": None, "rtf": None, "cer": None, "wer": None},
        )
        self.assertEqual(
            env_a,
            {
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "HF_HUB_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "TRANSFORMERS_OFFLINE": "1",
            },
        )
        self.assertEqual(receipt["output_audio"]["sha256"], json.loads(stdout_b)["output_audio"]["sha256"])

    def test_live_mode_fails_closed_when_snapshot_or_mlx_audio_missing(self) -> None:
        ref_wav = write_pcm_wav(self.root / "live-ref.wav", duration_ms=4_000)
        output_wav = self.root / "live-out.wav"
        missing_snapshot = self.root / "does-not-exist"

        code, _, err = self._run_cli(
            [
                "--preset",
                "qwen3-tts-0.6b-m1-local",
                "--live",
                "--model-snapshot",
                str(missing_snapshot),
                "--ref-audio",
                str(ref_wav),
                "--ref-text",
                "Reference transcript.",
                "--text",
                "Target sentence.",
                "--lang",
                "en",
                "--output",
                str(output_wav),
                "--json",
            ]
        )
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(err)["error"]["code"], "model_snapshot_missing")

        empty_snapshot = self.root / "empty-snapshot"
        empty_snapshot.mkdir()
        code_empty, _, err_empty = self._run_cli(
            [
                "--preset",
                "qwen3-tts-0.6b-m1-local",
                "--live",
                "--model-snapshot",
                str(empty_snapshot),
                "--ref-audio",
                str(ref_wav),
                "--ref-text",
                "Reference transcript.",
                "--text",
                "Target sentence.",
                "--lang",
                "en",
                "--output",
                str(output_wav),
                "--json",
            ]
        )
        self.assertEqual(code_empty, 1)
        self.assertEqual(json.loads(err_empty)["error"]["code"], "model_snapshot_empty")

        snapshot = self.root / "snapshot-ok"
        snapshot.mkdir()
        (snapshot / "config.json").write_text('{"model_type":"qwen3_tts"}\n', encoding="utf-8")

        with mock.patch(
            "importlib.metadata.version",
            side_effect=importlib.metadata.PackageNotFoundError("mlx-audio"),
        ):
            code_missing_pkg, _, err_missing_pkg = self._run_cli(
                [
                    "--preset",
                    "qwen3-tts-0.6b-m1-local",
                    "--live",
                    "--model-snapshot",
                    str(snapshot),
                    "--ref-audio",
                    str(ref_wav),
                    "--ref-text",
                    "Reference transcript.",
                    "--text",
                    "Target sentence.",
                    "--lang",
                    "en",
                    "--output",
                    str(output_wav),
                    "--json",
                ]
            )
        self.assertEqual(code_missing_pkg, 1)
        self.assertEqual(
            json.loads(err_missing_pkg)["error"]["code"],
            "mlx_audio_not_installed",
        )

        with mock.patch("importlib.metadata.version", return_value="0.4.0"):
            with self.assertRaises(PresetError) as ctx:
                MlxAudioLiveBackend().load(snapshot)
        self.assertEqual(ctx.exception.code, "unsupported_mlx_audio_version")

    def test_live_mode_succeeds_with_injected_backend_and_enforces_offline_env(self) -> None:
        snapshot = self.root / "local-qwen-snapshot"
        snapshot.mkdir()
        (snapshot / "config.json").write_text('{"model_type":"qwen3_tts"}\n', encoding="utf-8")
        ref_wav = write_pcm_wav(self.root / "live-ref.wav", duration_ms=5_000)
        output_wav = self.root / "live-out.wav"
        isolated_env: dict[str, str] = {"HF_HUB_OFFLINE": "0"}
        fake_backend = FakeLiveBackend(env_to_observe=isolated_env)

        code, out, err = self._run_cli(
            [
                "--preset",
                "qwen3-tts-1.7b-m1-local",
                "--live",
                "--model-snapshot",
                str(snapshot),
                "--ref-audio",
                str(ref_wav),
                "--ref-text",
                "깨끗한 기준 음성 문장입니다.",
                "--text",
                "Synthesize this sentence offline.",
                "--lang",
                "en",
                "--temperature",
                "0.65",
                "--top-k",
                "40",
                "--top-p",
                "0.9",
                "--repetition-penalty",
                "1.55",
                "--max-tokens",
                "512",
                "--seed",
                "123",
                "--output",
                str(output_wav),
                "--json",
            ],
            backend=fake_backend,
            env=isolated_env,
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(
            fake_backend.observed_env_at_load,
            {
                "HF_HUB_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
            },
        )
        self.assertEqual(fake_backend.loaded_snapshots, [snapshot])
        self.assertEqual(len(fake_backend.requests), 1)
        req = fake_backend.requests[0]
        self.assertEqual(req.preset_id, "qwen3-tts-1.7b-m1-local")
        self.assertEqual(req.reference_path, ref_wav)
        self.assertEqual(req.reference_text, "깨끗한 기준 음성 문장입니다.")
        self.assertEqual(req.target_text, "Synthesize this sentence offline.")
        self.assertEqual(req.language, "en")
        self.assertEqual(req.lang_code, "english")
        self.assertEqual(req.temperature, 0.65)
        self.assertEqual(req.top_k, 40)
        self.assertEqual(req.top_p, 0.9)
        self.assertEqual(req.repetition_penalty, 1.55)
        self.assertEqual(req.max_tokens, 512)
        self.assertIs(req.stream, False)
        self.assertEqual(req.seed, 123)

        receipt = json.loads(out)
        self.assertEqual(receipt["execution_mode"], "live_mlx_audio")
        self.assertIs(receipt["live_weights_executed"], True)
        self.assertEqual(receipt["metrics_status"], "runtime_only_unscored")
        self.assertIsNone(receipt["metrics"]["mos"])
        self.assertIsNone(receipt["metrics"]["cer"])
        self.assertIsNone(receipt["metrics"]["wer"])
        self.assertEqual(receipt["metrics"]["rtf"], 0.2)
        self.assertEqual(receipt["runtime_metadata"]["token_count"], 32)
        self.assertEqual(receipt["runtime_metadata"]["peak_memory_gb"], 1.25)
        self.assertTrue(receipt_path_for(output_wav).is_file())

    def test_live_mode_rejects_mismatched_backend_model_contract(self) -> None:
        snapshot = self.root / "local-bad-snapshot"
        snapshot.mkdir()
        (snapshot / "config.json").write_text("{}\n", encoding="utf-8")
        ref_wav = write_pcm_wav(self.root / "ref.wav", duration_ms=4_000)
        output_wav = self.root / "out.wav"

        bad_variant = FakeLiveBackend(contract_override={"tts_model_type": "custom_voice"})
        with self.assertRaises(PresetError) as ctx:
            run_live(
                self.preset,
                model_snapshot=snapshot,
                ref_audio=ref_wav,
                ref_text="Reference text.",
                text="Target text.",
                lang="en",
                output_path=output_wav,
                backend=bad_variant,
                env={},
            )
        self.assertEqual(ctx.exception.code, "backend_model_contract_mismatch")

    def test_mlx_audio_live_backend_lazy_import_contract(self) -> None:
        snapshot = self.root / "mlx-stub-snapshot"
        snapshot.mkdir()
        (snapshot / "config.json").write_text('{"model_type":"qwen3_tts"}\n', encoding="utf-8")
        ref_wav = write_pcm_wav(self.root / "ref.wav", duration_ms=4_000)
        output_wav = self.root / "stub-out.wav"

        captured: dict[str, object] = {}

        class StubModel:
            sample_rate = 24_000
            config = types.SimpleNamespace(model_type="qwen3_tts", tts_model_type="base")
            speech_tokenizer = types.SimpleNamespace(has_encoder=True)

            def get_supported_languages(self) -> list[str]:
                return ["english", "korean"]

            def generate(
                self,
                *,
                text: str,
                ref_audio: str,
                ref_text: str,
                lang_code: str,
                temperature: float,
                top_k: int,
                top_p: float,
                repetition_penalty: float,
                max_tokens: int,
                stream: bool,
                verbose: bool,
            ):
                captured["generate_kwargs"] = {
                    "text": text,
                    "ref_audio": ref_audio,
                    "ref_text": ref_text,
                    "lang_code": lang_code,
                    "temperature": temperature,
                    "top_k": top_k,
                    "top_p": top_p,
                    "repetition_penalty": repetition_penalty,
                    "max_tokens": max_tokens,
                    "stream": stream,
                    "verbose": verbose,
                }
                yield types.SimpleNamespace(
                    audio=[0, 1, 2],
                    sample_rate=24_000,
                    processing_time_seconds=0.25,
                    token_count=16,
                    peak_memory_usage=0.9,
                )

        def stub_load_model(model_path: Path, lazy: bool = False, strict: bool = True):
            captured["load_model"] = (model_path, lazy, strict)
            return StubModel()

        def stub_write_audio(file: Path, data: object, samplerate: int, format: str = "wav"):
            captured["write_audio"] = (file, data, samplerate, format)
            write_pcm_wav(Path(file), sample_rate_hz=samplerate, duration_ms=1_000)

        fake_mx = types.ModuleType("mlx.core")
        fake_mx.clear_cache = lambda: captured.setdefault("cleared", True)  # type: ignore[attr-defined]
        fake_mx.reset_peak_memory = lambda: captured.setdefault("reset_mem", True)  # type: ignore[attr-defined]
        fake_mx.get_peak_memory = lambda: 500_000_000  # type: ignore[attr-defined]
        fake_mx.random = types.SimpleNamespace(  # type: ignore[attr-defined]
            seed=lambda value: captured.setdefault("seed", value)
        )
        fake_mlx = types.ModuleType("mlx")
        fake_mlx.core = fake_mx  # type: ignore[attr-defined]
        fake_np = types.ModuleType("numpy")
        fake_np.asarray = lambda data: list(data)  # type: ignore[attr-defined]
        fake_audio_io = types.ModuleType("mlx_audio.audio_io")
        fake_audio_io.write = stub_write_audio  # type: ignore[attr-defined]
        fake_tts_utils = types.ModuleType("mlx_audio.tts.utils")
        fake_tts_utils.load_model = stub_load_model  # type: ignore[attr-defined]
        fake_tts = types.ModuleType("mlx_audio.tts")
        fake_tts.utils = fake_tts_utils  # type: ignore[attr-defined]
        fake_mlx_audio = types.ModuleType("mlx_audio")
        fake_mlx_audio.audio_io = fake_audio_io  # type: ignore[attr-defined]
        fake_mlx_audio.tts = fake_tts  # type: ignore[attr-defined]

        patched_modules = {
            "mlx": fake_mlx,
            "mlx.core": fake_mx,
            "numpy": fake_np,
            "mlx_audio": fake_mlx_audio,
            "mlx_audio.audio_io": fake_audio_io,
            "mlx_audio.tts": fake_tts,
            "mlx_audio.tts.utils": fake_tts_utils,
        }
        with (
            mock.patch.dict(sys.modules, patched_modules),
            mock.patch("importlib.metadata.version", return_value="0.5.1"),
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            backend = MlxAudioLiveBackend()
            receipt = run_live(
                self.preset,
                model_snapshot=snapshot,
                ref_audio=ref_wav,
                ref_text="Reference text.",
                text="Hello offline MLX.",
                lang="en",
                repetition_penalty=1.5,
                seed=99,
                output_path=output_wav,
                backend=backend,
            )

        self.assertEqual(captured["load_model"], (snapshot, False, True))
        self.assertEqual(captured["seed"], 99)
        self.assertEqual(
            captured["generate_kwargs"],
            {
                "text": "Hello offline MLX.",
                "ref_audio": os.fspath(ref_wav),
                "ref_text": "Reference text.",
                "lang_code": "english",
                "temperature": 0.7,
                "top_k": 50,
                "top_p": 0.95,
                "repetition_penalty": 1.5,
                "max_tokens": 1024,
                "stream": False,
                "verbose": False,
            },
        )
        self.assertEqual(receipt["execution_mode"], "live_mlx_audio")
        self.assertIs(receipt["live_weights_executed"], True)
        self.assertIsNone(receipt["metrics"]["mos"])
        self.assertIsNone(receipt["metrics"]["cer"])
        self.assertIsNone(receipt["metrics"]["wer"])
        self.assertEqual(receipt["metrics"]["rtf"], 0.25)

    def test_enforce_local_offline_env_sets_all_required_vars(self) -> None:
        env: dict[str, str] = {}
        applied = enforce_local_offline_env(env, preset=self.preset)
        self.assertEqual(
            env,
            {
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "HF_HUB_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "TRANSFORMERS_OFFLINE": "1",
            },
        )
        self.assertEqual(applied, env)


if __name__ == "__main__":
    unittest.main()
