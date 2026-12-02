from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock
import wave

from jsonschema import Draft202012Validator


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = (
    REPOSITORY_ROOT / "scripts" / "experiments" / "run_qwen_zero_shot_matrix.py"
)
SPEC = importlib.util.spec_from_file_location("qwen_matrix_runner", RUNNER_PATH)
if SPEC is None or SPEC.loader is None:  # pragma: no cover - import bootstrap
    raise RuntimeError("runner import spec is unavailable")
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


REVISION = "a" * 40
SAFE_RUNTIME = runner.RuntimeFingerprint(
    python_implementation="CPython",
    python_version="3.11.0-test",
    platform="test-platform",
    packages={
        "miniaudio": "1.0.0-test",
        "mlx": "1.0.0-test",
        "mlx-audio": "0.5.1",
        "numpy": "1.0.0-test",
        "tokenizers": "1.0.0-test",
        "transformers": "1.0.0-test",
    },
)


def write_wav(path: Path, value: int, *, frames: int = 240) -> None:
    with wave.open(os.fspath(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(24_000)
        wav_file.writeframes(int(value).to_bytes(2, "little", signed=True) * frames)
    os.chmod(path, 0o600)


class FakeBackend:
    def __init__(self, *, fail_after: int | None = None) -> None:
        self.fail_after = fail_after
        self.load_count = 0
        self.calls: list[str] = []
        self.requests: list[runner.GenerationRequest] = []

    def load(self, _model_snapshot: Path) -> dict[str, object]:
        self.load_count += 1
        return {
            "architecture": "qwen3_tts",
            "tts_model_type": "base",
            "reference_encoder": True,
            "sample_rate_hz": 24_000,
            "supported_languages": ("auto", "english", "korean"),
        }

    def synthesize(
        self,
        request: runner.GenerationRequest,
        output_path: Path,
    ) -> dict[str, object]:
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise RuntimeError("synthetic crash")
        self.calls.append(request.sample_id)
        self.requests.append(request)
        value = (
            request.seed
            + round(request.temperature * 1_000)
            + len(request.target_text)
            + len(request.reference_text)
        ) % 2_000
        write_wav(output_path, value or 1)
        return {
            "processing_time_seconds": 0.01,
            "token_count": len(request.target_text),
            "peak_memory_gb": 0.0,
        }


class QwenZeroShotMatrixRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(
            prefix="qwen-matrix-public-fixture-"
        )
        self.root = Path(self.temporary.name)
        self.input_root = self.root / "input"
        self.output_root = self.root / "output"
        self.cache_root = self.root / "model-cache"
        self.snapshot = self.cache_root / "snapshots" / REVISION
        for path in (
            self.input_root,
            self.output_root,
            self.cache_root,
            self.cache_root / "snapshots",
            self.snapshot,
        ):
            path.mkdir(exist_ok=True)
            os.chmod(path, 0o700)

        (self.snapshot / "config.json").write_text(
            '{"model_type":"fixture"}\n', encoding="utf-8"
        )
        (self.snapshot / "weights.bin").write_bytes(b"public synthetic weights")

        self.reference_paths = []
        for index in range(2):
            path = self.input_root / f"reference-{index}.wav"
            write_wav(path, 100 + index)
            self.reference_paths.append(path)
        self.config_path = self.root / "matrix.private.json"
        self.config = self.make_config()
        self.write_config()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def make_config(
        self,
        *,
        reference_count: int = 2,
        target_count: int = 5,
        temperatures: list[int] | None = None,
        seeds: list[int] | None = None,
    ) -> dict[str, object]:
        temperatures = temperatures or [650, 900]
        seeds = seeds or [1001, 1002]
        references = [
            {
                "reference_id": f"fixture-ref-{index}",
                "relative_path": path.relative_to(self.input_root).as_posix(),
                "audio_sha256": runner.sha256_file(path),
                "sample_rate_hz": 24_000,
                "channels": 1,
                "sample_width_bits": 16,
                "transcript": f"Synthetic reference transcript {index}.",
            }
            for index, path in enumerate(self.reference_paths[:reference_count])
        ]
        targets = [
            {
                "target_id": f"fixture-target-{index}",
                "language": "en" if index < 4 else "ko",
                "lang_code": "english" if index < 4 else "korean",
                "text": f"Synthetic target sentence {index}.",
            }
            for index in range(target_count)
        ]
        return {
            "schema_version": runner.CONFIG_SCHEMA_VERSION,
            "run_id": "fixture-matrix-v1",
            "model": {
                "repo_id": "example/public-fixture-model",
                "revision": REVISION,
                "snapshot_tree_sha256": runner.model_snapshot_tree_sha256(
                    self.snapshot, self.cache_root
                ),
                "output_sample_rate_hz": 24_000,
            },
            "runtime": {
                "python_implementation": SAFE_RUNTIME.python_implementation,
                "python_version": SAFE_RUNTIME.python_version,
                "platform": SAFE_RUNTIME.platform,
                "packages": dict(SAFE_RUNTIME.packages),
            },
            "references": references,
            "targets": targets,
            "matrix": {
                "temperatures_milli": temperatures,
                "seeds": seeds,
                "expected_item_count": (
                    reference_count * target_count * len(temperatures) * len(seeds)
                ),
            },
            "generation": {
                "top_k": 50,
                "top_p_milli": 1000,
                "repetition_penalty_requested_milli": 1050,
                "max_tokens": 512,
                "stream": False,
            },
        }

    def write_config(self) -> None:
        self.config_path.write_text(
            json.dumps(self.config, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.chmod(self.config_path, 0o600)

    def execute(
        self,
        *,
        backend: FakeBackend | None,
        plan_only: bool = False,
        runtime_fingerprint: runner.RuntimeFingerprint = SAFE_RUNTIME,
    ) -> dict[str, object]:
        return runner.execute(
            config_path=self.config_path,
            input_root=self.input_root,
            output_root=self.output_root,
            model_snapshot=self.snapshot,
            model_cache_root=self.cache_root,
            plan_only=plan_only,
            backend=backend,
            runtime_fingerprint=runtime_fingerprint,
        )

    def use_small_config(self) -> None:
        self.config = self.make_config(
            reference_count=1,
            target_count=1,
            temperatures=[650, 900],
            seeds=[1001, 1002],
        )
        self.write_config()

    def test_public_schema_accepts_the_safe_fixture(self) -> None:
        schema = json.loads(
            (
                REPOSITORY_ROOT
                / "schemas"
                / "qwen-zero-shot-matrix-config-v1.schema.json"
            ).read_text("utf-8")
        )
        errors = list(Draft202012Validator(schema).iter_errors(self.config))
        self.assertEqual(errors, [])

    def test_runtime_contract_requires_complete_mlx_provenance(self) -> None:
        del self.config["runtime"]["packages"]["transformers"]
        self.write_config()

        with self.assertRaises(runner.RunnerError) as raised:
            runner.load_config(self.config_path)
        self.assertEqual(raised.exception.code, "incomplete_mlx_runtime_packages")

        schema = json.loads(
            (
                REPOSITORY_ROOT
                / "schemas"
                / "qwen-zero-shot-matrix-config-v1.schema.json"
            ).read_text("utf-8")
        )
        self.assertTrue(list(Draft202012Validator(schema).iter_errors(self.config)))

    def test_all_required_runtime_packages_are_fail_closed(self) -> None:
        schema = json.loads(
            (
                REPOSITORY_ROOT
                / "schemas"
                / "qwen-zero-shot-matrix-config-v1.schema.json"
            ).read_text("utf-8")
        )
        for package in sorted(runner.REQUIRED_MLX_RUNTIME_PACKAGES):
            with self.subTest(package=package):
                self.config = self.make_config()
                del self.config["runtime"]["packages"][package]
                self.write_config()
                with self.assertRaises(runner.RunnerError) as raised:
                    runner.load_config(self.config_path)
                self.assertEqual(
                    raised.exception.code,
                    "incomplete_mlx_runtime_packages",
                )
                self.assertTrue(
                    list(Draft202012Validator(schema).iter_errors(self.config))
                )

    def test_mlx_audio_version_is_pinned_to_the_supported_release(self) -> None:
        self.config["runtime"]["packages"]["mlx-audio"] = "0.5.2"
        self.write_config()

        with self.assertRaises(runner.RunnerError) as raised:
            runner.load_config(self.config_path)
        self.assertEqual(raised.exception.code, "unsupported_mlx_audio_version")

        schema = json.loads(
            (
                REPOSITORY_ROOT
                / "schemas"
                / "qwen-zero-shot-matrix-config-v1.schema.json"
            ).read_text("utf-8")
        )
        self.assertTrue(list(Draft202012Validator(schema).iter_errors(self.config)))

    def test_backend_rechecks_the_pinned_mlx_audio_release(self) -> None:
        with (
            mock.patch.object(
                runner.importlib.metadata,
                "version",
                return_value="0.5.2",
            ),
            self.assertRaises(runner.RunnerError) as raised,
        ):
            runner.MlxAudioBackend().load(self.snapshot)
        self.assertEqual(raised.exception.code, "unsupported_mlx_audio_version")

    def test_effective_icl_penalty_is_derived_at_the_floor_boundary(self) -> None:
        for requested, expected in ((1499, 1500), (1500, 1500), (1501, 1501)):
            with self.subTest(requested=requested):
                self.config = self.make_config()
                self.config["generation"]["repetition_penalty_requested_milli"] = (
                    requested
                )
                self.write_config()
                config, _, _ = runner.load_config(self.config_path)
                settings = runner.generation_settings(config.generation)
                self.assertEqual(
                    settings["repetition_penalty_effective_icl_minimum_milli"],
                    expected,
                )

        self.config = self.make_config()
        self.config["generation"]["repetition_penalty_effective_icl_minimum_milli"] = (
            9_999
        )
        self.write_config()
        with self.assertRaises(runner.RunnerError) as raised:
            runner.load_config(self.config_path)
        self.assertEqual(raised.exception.code, "invalid_generation_keys")

    def test_parser_and_schema_reject_noncanonical_paths_and_controls(self) -> None:
        schema = json.loads(
            (
                REPOSITORY_ROOT
                / "schemas"
                / "qwen-zero-shot-matrix-config-v1.schema.json"
            ).read_text("utf-8")
        )
        cases = (
            ("references", "relative_path", "nested//reference.wav"),
            ("references", "relative_path", "reference.wav/"),
            ("references", "relative_path", "./reference.wav"),
            ("references", "relative_path", "nested/reference\t.wav"),
            ("references", "relative_path", "nested/.\n"),
            ("references", "relative_path", "nested/..\n"),
            ("targets", "text", "synthetic\u0001text"),
        )
        for section, field, value in cases:
            with self.subTest(section=section, field=field, value=repr(value)):
                self.config = self.make_config()
                self.config[section][0][field] = value
                self.write_config()
                with self.assertRaises(runner.RunnerError):
                    runner.load_config(self.config_path)
                self.assertTrue(
                    list(Draft202012Validator(schema).iter_errors(self.config))
                )

    def test_private_text_is_trimmed_single_line_and_control_free(self) -> None:
        schema = json.loads(
            (
                REPOSITORY_ROOT
                / "schemas"
                / "qwen-zero-shot-matrix-config-v1.schema.json"
            ).read_text("utf-8")
        )
        cases = (
            "",
            " leading",
            "trailing ",
            "line\nbreak",
            "tab\ttext",
            "c1\x80",
            "line\u2028break",
        )
        for section, field in (("references", "transcript"), ("targets", "text")):
            for value in cases:
                with self.subTest(section=section, value=repr(value)):
                    self.config = self.make_config()
                    self.config[section][0][field] = value
                    self.write_config()
                    with self.assertRaises(runner.RunnerError):
                        runner.load_config(self.config_path)
                    self.assertTrue(
                        list(Draft202012Validator(schema).iter_errors(self.config))
                    )

    def test_iso_language_to_qwen_code_mapping_matches_schema(self) -> None:
        schema = json.loads(
            (
                REPOSITORY_ROOT
                / "schemas"
                / "qwen-zero-shot-matrix-config-v1.schema.json"
            ).read_text("utf-8")
        )
        for language, lang_code in runner.LANGUAGE_TO_QWEN_LANG_CODE.items():
            with self.subTest(language=language):
                self.config = self.make_config(target_count=1)
                self.config["targets"][0]["language"] = language
                self.config["targets"][0]["lang_code"] = lang_code
                self.write_config()
                config, _, _ = runner.load_config(self.config_path)
                self.assertEqual(config.targets[0].lang_code, lang_code)
                self.assertEqual(
                    list(Draft202012Validator(schema).iter_errors(self.config)),
                    [],
                )

        self.config = self.make_config(target_count=1)
        self.config["targets"][0]["language"] = "en"
        self.config["targets"][0]["lang_code"] = "korean"
        self.write_config()
        with self.assertRaises(runner.RunnerError) as raised:
            runner.load_config(self.config_path)
        self.assertEqual(raised.exception.code, "invalid_target_language_mapping")
        self.assertTrue(list(Draft202012Validator(schema).iter_errors(self.config)))

    def test_integral_json_numbers_are_normalized_like_json_schema(self) -> None:
        schema = json.loads(
            (
                REPOSITORY_ROOT
                / "schemas"
                / "qwen-zero-shot-matrix-config-v1.schema.json"
            ).read_text("utf-8")
        )
        self.config["matrix"]["temperatures_milli"] = [650.0, 900.0]
        self.config["matrix"]["seeds"] = [1001.0, 1002.0]
        self.config["matrix"]["expected_item_count"] = 40.0
        self.write_config()
        config, _, _ = runner.load_config(self.config_path)
        self.assertEqual(config.matrix.temperatures_milli, (650, 900))
        self.assertEqual(config.matrix.seeds, (1001, 1002))
        self.assertEqual(config.matrix.expected_item_count, 40)
        self.assertEqual(
            list(Draft202012Validator(schema).iter_errors(self.config)),
            [],
        )

    def test_parser_and_schema_reject_trailing_newlines_in_identifiers(self) -> None:
        schema = json.loads(
            (
                REPOSITORY_ROOT
                / "schemas"
                / "qwen-zero-shot-matrix-config-v1.schema.json"
            ).read_text("utf-8")
        )
        mutations = (
            ("run_id", lambda value: value.__setitem__("run_id", "fixture-run\n")),
            (
                "repo_id",
                lambda value: value["model"].__setitem__("repo_id", "owner/model\n"),
            ),
            (
                "revision",
                lambda value: value["model"].__setitem__("revision", REVISION + "\n"),
            ),
            (
                "snapshot_hash",
                lambda value: value["model"].__setitem__(
                    "snapshot_tree_sha256", "a" * 64 + "\n"
                ),
            ),
            (
                "reference_id",
                lambda value: value["references"][0].__setitem__(
                    "reference_id", "fixture-ref\n"
                ),
            ),
            (
                "audio_hash",
                lambda value: value["references"][0].__setitem__(
                    "audio_sha256", "a" * 64 + "\n"
                ),
            ),
            (
                "target_id",
                lambda value: value["targets"][0].__setitem__(
                    "target_id", "fixture-target\n"
                ),
            ),
            (
                "language",
                lambda value: value["targets"][0].__setitem__("language", "en\n"),
            ),
            (
                "lang_code",
                lambda value: value["targets"][0].__setitem__("lang_code", "english\n"),
            ),
            (
                "package_name",
                lambda value: value["runtime"]["packages"].__setitem__(
                    "synthetic\n", "1.0"
                ),
            ),
        )
        for label, mutate in mutations:
            with self.subTest(label=label):
                self.config = self.make_config()
                mutate(self.config)
                self.write_config()
                with self.assertRaises(runner.RunnerError):
                    runner.load_config(self.config_path)
                self.assertTrue(
                    list(Draft202012Validator(schema).iter_errors(self.config))
                )

    def test_model_repo_validation_matches_the_public_schema(self) -> None:
        self.config["model"]["repo_id"] = "owner with space/model"
        self.write_config()

        with self.assertRaises(runner.RunnerError) as raised:
            runner.load_config(self.config_path)
        self.assertEqual(raised.exception.code, "invalid_model_repo")

    def test_plan_only_is_exact_deterministic_and_has_no_output_side_effects(
        self,
    ) -> None:
        first_config, _, _ = runner.load_config(self.config_path)
        first_plan, first_hash = runner.build_plan(first_config)
        second_config, _, _ = runner.load_config(self.config_path)
        second_plan, second_hash = runner.build_plan(second_config)
        self.assertEqual(first_plan, second_plan)
        self.assertEqual(first_hash, second_hash)
        self.assertEqual(len(first_plan), 40)
        self.assertEqual(len({item.sample_id for item in first_plan}), 40)
        self.assertTrue(all(item.sample_id.startswith("qzs_") for item in first_plan))

        backend = FakeBackend()
        result = self.execute(backend=backend, plan_only=True)
        self.assertEqual(
            result,
            {
                "status": "planned",
                "logical_count": 40,
                "reference_count": 2,
                "target_count": 5,
                "temperature_count": 2,
                "seed_count": 2,
            },
        )
        self.assertEqual(backend.load_count, 0)
        self.assertEqual(list(self.output_root.iterdir()), [])
        self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
        self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")

    def test_fake_backend_covers_full_40_item_orchestration(self) -> None:
        backend = FakeBackend()
        result = self.execute(backend=backend)
        self.assertEqual(result["logical_count"], 40)
        self.assertEqual(result["generated_this_invocation"], 40)
        self.assertEqual(backend.load_count, 1)
        self.assertEqual(len(backend.calls), 40)
        self.assertTrue(
            all(request.repetition_penalty == 1.5 for request in backend.requests)
        )
        self.assertTrue(
            all(
                request.reference_path.parent.name == ".references.private"
                for request in backend.requests
            )
        )

        destination = self.output_root / "fixture-matrix-v1"
        self.assertTrue(destination.is_dir())
        self.assertEqual(len(list((destination / "audio").glob("*.wav"))), 40)
        self.assertEqual(len(list((destination / "items").glob("*.json"))), 40)
        self.assertFalse((destination / ".references.private").exists())
        config, config_hash, _ = runner.load_config(self.config_path)
        plan, plan_hash = runner.build_plan(config)
        runner.validate_run_documents(
            destination,
            config,
            plan,
            config_sha256=config_hash,
            plan_sha256=plan_hash,
            model_tree_sha256=config.model.snapshot_tree_sha256,
        )

        private_documents = b"".join(
            path.read_bytes() for path in destination.rglob("*.json*") if path.is_file()
        )
        self.assertNotIn(b"Synthetic reference transcript", private_documents)
        self.assertNotIn(b"Synthetic target sentence", private_documents)
        self.assertNotIn(os.fspath(self.root).encode(), private_documents)
        for path in destination.rglob("*"):
            mode = stat.S_IMODE(path.lstat().st_mode)
            self.assertEqual(mode, 0o700 if path.is_dir() else 0o600)

    def test_loaded_model_rejects_an_unsupported_language_code(self) -> None:
        self.use_small_config()
        self.config["targets"][0]["language"] = "de"
        self.config["targets"][0]["lang_code"] = "german"
        self.write_config()
        backend = FakeBackend()

        with self.assertRaises(runner.RunnerError) as raised:
            self.execute(backend=backend)

        self.assertEqual(raised.exception.code, "unsupported_target_language_code")
        self.assertEqual(backend.load_count, 1)
        self.assertEqual(backend.calls, [])
        self.assertFalse((self.output_root / ".fixture-matrix-v1.staging").exists())

    def test_final_documents_reject_extra_raw_fields_recursively(self) -> None:
        self.use_small_config()
        self.execute(backend=FakeBackend())
        destination = self.output_root / "fixture-matrix-v1"
        config, config_hash, _ = runner.load_config(self.config_path)
        plan, plan_hash = runner.build_plan(config)
        metadata_path = destination / "metadata.private.json"
        catalog_path = destination / "catalog.private.json"
        summary_path = destination / "summary.private.json"
        originals = {
            path: path.read_bytes()
            for path in (metadata_path, catalog_path, summary_path)
        }

        def assert_rejected_after_indexed_mutation(
            document_path: Path,
            summary_key: str,
            mutation: object,
        ) -> None:
            document = json.loads(originals[document_path])
            mutation(document)
            payload = runner.canonical_json_bytes(document, pretty=True)
            runner.atomic_write(document_path, payload)
            summary = json.loads(originals[summary_path])
            summary[summary_key] = {
                "byte_size": len(payload),
                "sha256": runner.sha256_bytes(payload),
            }
            runner.atomic_write(
                summary_path,
                runner.canonical_json_bytes(summary, pretty=True),
            )
            with self.assertRaises(runner.RunnerError):
                runner.validate_run_documents(
                    destination,
                    config,
                    plan,
                    config_sha256=config_hash,
                    plan_sha256=plan_hash,
                    model_tree_sha256=config.model.snapshot_tree_sha256,
                )
            runner.atomic_write(document_path, originals[document_path])
            runner.atomic_write(summary_path, originals[summary_path])

        assert_rejected_after_indexed_mutation(
            metadata_path,
            "metadata",
            lambda document: document["model"].update(
                {"unexpected_raw_field": "synthetic"}
            ),
        )
        assert_rejected_after_indexed_mutation(
            catalog_path,
            "catalog",
            lambda document: document["items"][0].update(
                {"unexpected_raw_field": "synthetic"}
            ),
        )
        assert_rejected_after_indexed_mutation(
            metadata_path,
            "metadata",
            lambda document: document["references"][0].update({"channels": True}),
        )
        assert_rejected_after_indexed_mutation(
            catalog_path,
            "catalog",
            lambda document: document["items"][0].update({"ordinal": True}),
        )

        summary = json.loads(originals[summary_path])
        summary["counts"]["logical"] = False
        runner.atomic_write(
            summary_path,
            runner.canonical_json_bytes(summary, pretty=True),
        )
        with self.assertRaises(runner.RunnerError):
            runner.validate_run_documents(
                destination,
                config,
                plan,
                config_sha256=config_hash,
                plan_sha256=plan_hash,
                model_tree_sha256=config.model.snapshot_tree_sha256,
            )

        summary = json.loads(originals[summary_path])
        summary["counts"]["recovered_orphans"] = (
            summary["counts"]["generated_this_invocation"] + 1
        )
        runner.atomic_write(
            summary_path,
            runner.canonical_json_bytes(summary, pretty=True),
        )
        with self.assertRaises(runner.RunnerError):
            runner.validate_run_documents(
                destination,
                config,
                plan,
                config_sha256=config_hash,
                plan_sha256=plan_hash,
                model_tree_sha256=config.model.snapshot_tree_sha256,
            )

        summary = json.loads(originals[summary_path])
        summary["unexpected_raw_field"] = "synthetic"
        runner.atomic_write(
            summary_path,
            runner.canonical_json_bytes(summary, pretty=True),
        )
        with self.assertRaises(runner.RunnerError):
            runner.validate_run_documents(
                destination,
                config,
                plan,
                config_sha256=config_hash,
                plan_sha256=plan_hash,
                model_tree_sha256=config.model.snapshot_tree_sha256,
            )

    def test_pending_wav_is_fsynced_before_its_atomic_rename(self) -> None:
        self.use_small_config()
        events: list[tuple[str, str]] = []
        original_read = runner._read_private_regular_file
        original_rename = runner._atomic_rename_noreplace

        def traced_read(path: Path, **kwargs: object) -> object:
            result = original_read(path, **kwargs)
            if path.name.endswith(".pending.wav") and kwargs.get("fsync_snapshot"):
                events.append(("fsync", path.name))
            return result

        def traced_rename(
            source: Path,
            destination: Path,
            *,
            collision_code: str,
        ) -> None:
            source_path = Path(source)
            if source_path.name.endswith(".pending.wav"):
                events.append(("rename", source_path.name))
            original_rename(
                source_path,
                Path(destination),
                collision_code=collision_code,
            )

        with (
            mock.patch.object(
                runner,
                "_read_private_regular_file",
                side_effect=traced_read,
            ),
            mock.patch.object(
                runner,
                "_atomic_rename_noreplace",
                side_effect=traced_rename,
            ),
        ):
            self.execute(backend=FakeBackend())

        self.assertEqual(len(events), 8)
        for index in range(0, len(events), 2):
            self.assertEqual(events[index][0], "fsync")
            self.assertEqual(events[index + 1], ("rename", events[index][1]))

    def test_resume_reuses_only_reverified_completed_receipts(self) -> None:
        self.use_small_config()
        crashing = FakeBackend(fail_after=2)
        with self.assertRaisesRegex(RuntimeError, "synthetic crash"):
            self.execute(backend=crashing)
        staging = self.output_root / ".fixture-matrix-v1.staging"
        self.assertTrue(staging.is_dir())
        completed = sorted(
            path
            for path in (staging / "audio").glob("*.wav")
            if not path.name.startswith(".")
        )
        self.assertEqual(len(completed), 2)
        reference_cache = staging / ".references.private"
        self.assertTrue(reference_cache.is_dir())
        self.assertEqual(len(list(reference_cache.glob("*.wav"))), 1)
        hashes_before = {path.name: runner.sha256_file(path) for path in completed}

        resumed = FakeBackend()
        result = self.execute(backend=resumed)
        self.assertEqual(result["generated_this_invocation"], 2)
        self.assertEqual(result["resumed_receipts"], 2)
        self.assertEqual(len(resumed.calls), 2)
        self.assertTrue(
            all(
                request.reference_path.parent.name == ".references.private"
                for request in resumed.requests
            )
        )
        destination = self.output_root / "fixture-matrix-v1"
        for name, expected_hash in hashes_before.items():
            self.assertEqual(
                runner.sha256_file(destination / "audio" / name), expected_hash
            )

    def test_resume_rejects_noncanonical_runtime_metric_precision(self) -> None:
        self.use_small_config()
        with self.assertRaises(RuntimeError):
            self.execute(backend=FakeBackend(fail_after=1))
        staging = self.output_root / ".fixture-matrix-v1.staging"
        receipt_path = next((staging / "items").glob("*.json"))
        receipt = runner.load_json_file(receipt_path, "invalid_test_receipt")
        receipt["runtime"]["processing_time_seconds"] = 0.0100001
        runner.atomic_write(
            receipt_path,
            runner.canonical_json_bytes(receipt, pretty=True),
        )

        with self.assertRaises(runner.RunnerError) as raised:
            self.execute(backend=FakeBackend())
        self.assertEqual(raised.exception.code, "noncanonical_item_runtime")

    def test_resume_rejects_receipt_without_wall_latency(self) -> None:
        self.use_small_config()
        with self.assertRaises(RuntimeError):
            self.execute(backend=FakeBackend(fail_after=1))
        staging = self.output_root / ".fixture-matrix-v1.staging"
        receipt_path = next((staging / "items").glob("*.json"))
        receipt = runner.load_json_file(receipt_path, "invalid_test_receipt")
        receipt["runtime"] = {}
        runner.atomic_write(
            receipt_path,
            runner.canonical_json_bytes(receipt, pretty=True),
        )

        with self.assertRaises(runner.RunnerError) as raised:
            self.execute(backend=FakeBackend())
        self.assertEqual(raised.exception.code, "invalid_backend_metrics")

    def test_final_documents_reject_receipt_without_wall_latency(self) -> None:
        self.use_small_config()
        self.execute(backend=FakeBackend())
        destination = self.output_root / "fixture-matrix-v1"
        receipt_path = next((destination / "items").glob("*.json"))
        receipt = runner.load_json_file(receipt_path, "invalid_test_receipt")
        receipt["runtime"] = {}
        runner.atomic_write(
            receipt_path,
            runner.canonical_json_bytes(receipt, pretty=True),
        )
        config, config_hash, _ = runner.load_config(self.config_path)
        plan, plan_hash = runner.build_plan(config)

        with self.assertRaises(runner.RunnerError) as raised:
            runner.validate_run_documents(
                destination,
                config,
                plan,
                config_sha256=config_hash,
                plan_sha256=plan_hash,
                model_tree_sha256=config.model.snapshot_tree_sha256,
            )
        self.assertEqual(raised.exception.code, "invalid_backend_metrics")

    def test_partial_staging_initialization_is_recovered_atomically(self) -> None:
        self.use_small_config()
        config, config_hash, _ = runner.load_config(self.config_path)
        plan, plan_hash = runner.build_plan(config)
        state = runner._state_document(
            config,
            config_hash,
            plan_hash,
            config.model.snapshot_tree_sha256,
            runner.sha256_file(RUNNER_PATH),
        )
        initializing = self.output_root / ".fixture-matrix-v1.staging.init"
        initializing.mkdir(mode=0o700)
        os.chmod(initializing, 0o700)
        (initializing / "audio").mkdir(mode=0o700)
        os.chmod(initializing / "audio", 0o700)
        (initializing / "items").mkdir(mode=0o700)
        os.chmod(initializing / "items", 0o700)
        interrupted_write = initializing / ".run-state.private.json.tmp"
        interrupted_write.write_bytes(b"partial")
        os.chmod(interrupted_write, 0o600)

        staging = runner.prepare_staging(self.output_root, state)

        self.assertEqual(
            staging,
            self.output_root / ".fixture-matrix-v1.staging",
        )
        self.assertFalse(initializing.exists())
        self.assertTrue((staging / "audio").is_dir())
        self.assertTrue((staging / "items").is_dir())
        self.assertEqual(
            runner.load_json_file(
                staging / "run-state.private.json", "invalid_test_state"
            ),
            state,
        )

    def test_impossible_partial_staging_initialization_is_rejected(self) -> None:
        self.use_small_config()
        config, config_hash, _ = runner.load_config(self.config_path)
        plan, plan_hash = runner.build_plan(config)
        base_state = runner._state_document(
            config,
            config_hash,
            plan_hash,
            config.model.snapshot_tree_sha256,
            runner.sha256_file(RUNNER_PATH),
        )
        for suffix, entry_name in (("items-only", "items"), ("state-only", "state")):
            with self.subTest(prefix=suffix):
                state = {**base_state, "run_id": f"fixture-{suffix}"}
                initializing = self.output_root / f".fixture-{suffix}.staging.init"
                initializing.mkdir(mode=0o700)
                os.chmod(initializing, 0o700)
                if entry_name == "items":
                    (initializing / "items").mkdir(mode=0o700)
                    os.chmod(initializing / "items", 0o700)
                else:
                    runner.atomic_write(
                        initializing / "run-state.private.json",
                        runner.canonical_json_bytes(state, pretty=True),
                    )

                with self.assertRaises(runner.RunnerError) as raised:
                    runner.prepare_staging(self.output_root, state)
                self.assertEqual(
                    raised.exception.code,
                    "invalid_staging_initialization_prefix",
                )

    def test_config_inode_is_reverified_immediately_before_publish(self) -> None:
        self.use_small_config()
        config_path = self.config_path

        class ReplacingBackend(FakeBackend):
            def synthesize(
                backend_self,
                request: runner.GenerationRequest,
                output_path: Path,
            ) -> dict[str, object]:
                if not backend_self.calls:
                    replacement = config_path.with_name("replacement.private.json")
                    replacement.write_bytes(config_path.read_bytes())
                    os.chmod(replacement, 0o600)
                    os.replace(replacement, config_path)
                return super().synthesize(request, output_path)

        backend = ReplacingBackend()
        with self.assertRaises(runner.RunnerError) as raised:
            self.execute(backend=backend)

        self.assertEqual(raised.exception.code, "private_config_identity_changed")
        self.assertEqual(len(backend.calls), 4)
        self.assertFalse((self.output_root / "fixture-matrix-v1").exists())
        self.assertTrue((self.output_root / ".fixture-matrix-v1.staging").is_dir())

    def test_config_hash_is_reverified_immediately_before_publish(self) -> None:
        self.use_small_config()
        config_path = self.config_path
        original_inode = config_path.stat().st_ino
        original_size = config_path.stat().st_size

        class MutatingBackend(FakeBackend):
            def synthesize(
                backend_self,
                request: runner.GenerationRequest,
                output_path: Path,
            ) -> dict[str, object]:
                if not backend_self.calls:
                    with config_path.open("r+b") as handle:
                        handle.seek(-1, os.SEEK_END)
                        handle.write(b" ")
                        handle.flush()
                        os.fsync(handle.fileno())
                return super().synthesize(request, output_path)

        with self.assertRaises(runner.RunnerError) as raised:
            self.execute(backend=MutatingBackend())

        self.assertEqual(raised.exception.code, "private_config_identity_changed")
        self.assertEqual(config_path.stat().st_ino, original_inode)
        self.assertEqual(config_path.stat().st_size, original_size)
        self.assertFalse((self.output_root / "fixture-matrix-v1").exists())

    def test_config_mode_is_reverified_immediately_before_publish(self) -> None:
        self.use_small_config()
        config_path = self.config_path

        class RepermissioningBackend(FakeBackend):
            def synthesize(
                backend_self,
                request: runner.GenerationRequest,
                output_path: Path,
            ) -> dict[str, object]:
                if not backend_self.calls:
                    os.chmod(config_path, 0o644)
                return super().synthesize(request, output_path)

        with self.assertRaises(runner.RunnerError) as raised:
            self.execute(backend=RepermissioningBackend())

        self.assertEqual(raised.exception.code, "unsafe_private_config")
        self.assertFalse((self.output_root / "fixture-matrix-v1").exists())

    def test_endpoint_rechecks_follow_final_validation_before_publish(self) -> None:
        self.use_small_config()
        events: list[str] = []
        original_validate = runner.validate_run_documents
        original_model = runner.validate_model_snapshot
        original_references = runner._reference_inventory
        original_config = runner.revalidate_private_file_identity
        original_rename = runner._atomic_rename_noreplace

        def traced_validate(root: Path, *args: object, **kwargs: object) -> None:
            events.append(f"validate:{root.name}")
            original_validate(root, *args, **kwargs)

        def traced_model(*args: object, **kwargs: object) -> object:
            events.append("model")
            return original_model(*args, **kwargs)

        def traced_references(*args: object, **kwargs: object) -> object:
            events.append("references")
            return original_references(*args, **kwargs)

        def traced_config(*args: object, **kwargs: object) -> None:
            events.append("config")
            original_config(*args, **kwargs)

        def traced_rename(
            source: Path,
            destination: Path,
            *,
            collision_code: str,
        ) -> None:
            if destination.name == "fixture-matrix-v1":
                events.append("publish")
            original_rename(source, destination, collision_code=collision_code)

        with (
            mock.patch.object(runner, "validate_run_documents", traced_validate),
            mock.patch.object(runner, "validate_model_snapshot", traced_model),
            mock.patch.object(runner, "_reference_inventory", traced_references),
            mock.patch.object(
                runner,
                "revalidate_private_file_identity",
                traced_config,
            ),
            mock.patch.object(runner, "_atomic_rename_noreplace", traced_rename),
        ):
            self.execute(backend=FakeBackend())

        publish_index = events.index("publish")
        self.assertEqual(events[:publish_index].count("model"), 2)
        self.assertEqual(events[:publish_index].count("references"), 2)
        self.assertEqual(events[:publish_index].count("config"), 2)
        self.assertEqual(
            events[:publish_index].count("validate:.fixture-matrix-v1.staging"),
            2,
        )
        self.assertEqual(
            events[publish_index - 5 : publish_index],
            [
                "model",
                "references",
                "config",
                "validate:.fixture-matrix-v1.staging",
                "config",
            ],
        )

    def test_staging_mutation_during_endpoint_rechecks_never_publishes(self) -> None:
        self.use_small_config()
        original_references = runner._reference_inventory
        inventory_calls = 0

        def mutate_after_reference_recheck(
            config: runner.Config,
            input_root: Path,
        ) -> object:
            nonlocal inventory_calls
            inventory_calls += 1
            result = original_references(config, input_root)
            if inventory_calls == 2:
                staging_audio = next(
                    path
                    for path in (
                        self.output_root / ".fixture-matrix-v1.staging" / "audio"
                    ).glob("*.wav")
                    if not path.name.startswith(".")
                )
                with staging_audio.open("r+b") as handle:
                    handle.seek(-1, os.SEEK_END)
                    original = handle.read(1)
                    handle.seek(-1, os.SEEK_END)
                    handle.write(bytes([original[0] ^ 0xFF]))
            return result

        with (
            mock.patch.object(
                runner,
                "_reference_inventory",
                side_effect=mutate_after_reference_recheck,
            ),
            self.assertRaises(runner.RunnerError) as raised,
        ):
            self.execute(backend=FakeBackend())

        self.assertEqual(raised.exception.code, "wav_hash_mismatch")
        self.assertFalse((self.output_root / "fixture-matrix-v1").exists())
        self.assertTrue((self.output_root / ".fixture-matrix-v1.staging").exists())

    def test_config_replacement_after_second_validation_never_publishes(self) -> None:
        self.use_small_config()
        original_validate = runner.validate_run_documents
        staging_validations = 0

        def replace_config_after_validation(
            root: Path,
            *args: object,
            **kwargs: object,
        ) -> None:
            nonlocal staging_validations
            original_validate(root, *args, **kwargs)
            if root.name == ".fixture-matrix-v1.staging":
                staging_validations += 1
                if staging_validations == 2:
                    replacement = self.config_path.with_name(
                        "post-validation-replacement.private.json"
                    )
                    replacement.write_bytes(self.config_path.read_bytes())
                    os.chmod(replacement, 0o600)
                    os.replace(replacement, self.config_path)

        with (
            mock.patch.object(
                runner,
                "validate_run_documents",
                side_effect=replace_config_after_validation,
            ),
            self.assertRaises(runner.RunnerError) as raised,
        ):
            self.execute(backend=FakeBackend())

        self.assertEqual(raised.exception.code, "private_config_identity_changed")
        self.assertFalse((self.output_root / "fixture-matrix-v1").exists())

    def test_resume_fails_closed_if_a_completed_wav_was_modified(self) -> None:
        self.use_small_config()
        with self.assertRaises(RuntimeError):
            self.execute(backend=FakeBackend(fail_after=2))
        staging = self.output_root / ".fixture-matrix-v1.staging"
        completed = next(
            path
            for path in (staging / "audio").glob("*.wav")
            if not path.name.startswith(".")
        )
        with completed.open("r+b") as handle:
            handle.seek(-1, os.SEEK_END)
            last_byte = handle.read(1)
            handle.seek(-1, os.SEEK_END)
            handle.write(bytes([last_byte[0] ^ 0xFF]))
        os.chmod(completed, 0o600)

        backend = FakeBackend()
        with self.assertRaises(runner.RunnerError) as raised:
            self.execute(backend=backend)
        self.assertEqual(raised.exception.code, "wav_hash_mismatch")
        self.assertEqual(backend.load_count, 1)

    def test_reference_cache_corruption_is_not_replaced_from_source(self) -> None:
        self.use_small_config()
        with self.assertRaises(RuntimeError):
            self.execute(backend=FakeBackend(fail_after=1))
        cache_file = next(
            (
                self.output_root / ".fixture-matrix-v1.staging" / ".references.private"
            ).glob("*.wav")
        )
        with cache_file.open("r+b") as handle:
            handle.seek(-1, os.SEEK_END)
            original = handle.read(1)
            handle.seek(-1, os.SEEK_END)
            handle.write(bytes([original[0] ^ 0xFF]))

        backend = FakeBackend()
        with self.assertRaises(runner.RunnerError) as raised:
            self.execute(backend=backend)
        self.assertEqual(raised.exception.code, "wav_hash_mismatch")
        self.assertEqual(backend.calls, [])

    def test_reference_cache_cleanup_crash_is_resumable(self) -> None:
        self.use_small_config()
        original_remove = runner._remove_pinned_reference_cache
        crashed = False

        def crash_during_cleanup(staging: Path, config: runner.Config) -> None:
            nonlocal crashed
            if not crashed:
                crashed = True
                cache = staging / ".references.private"
                next(cache.glob("*.wav")).unlink()
                raise RuntimeError("synthetic cache cleanup crash")
            original_remove(staging, config)

        with (
            mock.patch.object(
                runner,
                "_remove_pinned_reference_cache",
                side_effect=crash_during_cleanup,
            ),
            self.assertRaisesRegex(RuntimeError, "synthetic cache cleanup crash"),
        ):
            self.execute(backend=FakeBackend())

        resumed = FakeBackend()
        result = self.execute(backend=resumed)
        self.assertEqual(result["generated_this_invocation"], 0)
        self.assertEqual(result["resumed_receipts"], 4)
        self.assertEqual(resumed.calls, [])
        self.assertFalse(
            (self.output_root / "fixture-matrix-v1" / ".references.private").exists()
        )

    def test_resume_regenerates_an_orphan_wav_without_a_receipt(self) -> None:
        self.use_small_config()
        config, config_hash, _ = runner.load_config(self.config_path)
        plan, plan_hash = runner.build_plan(config)
        runner_hash = runner.sha256_file(RUNNER_PATH)
        state = runner._state_document(
            config,
            config_hash,
            plan_hash,
            config.model.snapshot_tree_sha256,
            runner_hash,
        )
        staging = runner.prepare_staging(self.output_root, state)
        orphan = staging / "audio" / f"{plan[0].sample_id}.wav"
        write_wav(orphan, 777)
        orphan_hash = runner.sha256_file(orphan)

        backend = FakeBackend()
        result = self.execute(backend=backend)

        self.assertEqual(result["generated_this_invocation"], 4)
        self.assertEqual(result["resumed_receipts"], 0)
        self.assertEqual(result["recovered_orphans"], 1)
        self.assertEqual(len(backend.calls), 4)
        published = self.output_root / config.run_id / "audio" / orphan.name
        self.assertNotEqual(runner.sha256_file(published), orphan_hash)

    def test_runtime_and_model_hash_mismatches_fail_before_generation(self) -> None:
        wrong_runtime = runner.RuntimeFingerprint(
            python_implementation=SAFE_RUNTIME.python_implementation,
            python_version="different",
            platform=SAFE_RUNTIME.platform,
            packages=SAFE_RUNTIME.packages,
        )
        with self.assertRaises(runner.RunnerError) as runtime_error:
            self.execute(
                backend=FakeBackend(),
                plan_only=True,
                runtime_fingerprint=wrong_runtime,
            )
        self.assertEqual(runtime_error.exception.code, "runtime_fingerprint_mismatch")

        self.config["model"]["snapshot_tree_sha256"] = "0" * 64
        self.write_config()
        with self.assertRaises(runner.RunnerError) as model_error:
            self.execute(backend=FakeBackend(), plan_only=True)
        self.assertEqual(model_error.exception.code, "model_snapshot_hash_mismatch")

    def test_reference_symlink_and_parent_escape_are_rejected(self) -> None:
        link = self.input_root / "linked.wav"
        link.symlink_to(self.reference_paths[0])
        self.config["references"][0]["relative_path"] = "linked.wav"
        self.write_config()
        with self.assertRaises(runner.RunnerError) as symlink_error:
            self.execute(backend=FakeBackend(), plan_only=True)
        self.assertEqual(symlink_error.exception.code, "reference_symlink_rejected")

        self.config = self.make_config()
        self.config["references"][0]["relative_path"] = "../outside.wav"
        self.write_config()
        with self.assertRaises(runner.RunnerError) as escape_error:
            self.execute(backend=FakeBackend(), plan_only=True)
        self.assertEqual(escape_error.exception.code, "invalid_reference_path")

        nested = self.input_root / "visible-directory"
        nested.mkdir(mode=0o755)
        os.chmod(nested, 0o755)
        nested_wav = nested / "reference.wav"
        write_wav(nested_wav, 222)
        self.config = self.make_config()
        self.config["references"][0]["relative_path"] = nested_wav.relative_to(
            self.input_root
        ).as_posix()
        self.config["references"][0]["audio_sha256"] = runner.sha256_file(nested_wav)
        self.write_config()
        with self.assertRaises(runner.RunnerError) as directory_error:
            self.execute(backend=FakeBackend(), plan_only=True)
        self.assertEqual(directory_error.exception.code, "unsafe_reference_directory")

    def test_input_root_must_be_private_mode_0700(self) -> None:
        os.chmod(self.input_root, 0o755)
        with self.assertRaises(runner.RunnerError) as raised:
            self.execute(backend=FakeBackend(), plan_only=True)
        self.assertEqual(raised.exception.code, "unsafe_input_root")

    def test_wav_duration_safety_limit_is_fail_closed(self) -> None:
        with (
            mock.patch.object(runner, "MAX_WAV_DURATION_SECONDS", 0.001),
            self.assertRaises(runner.RunnerError) as raised,
        ):
            runner.inspect_wav(
                self.reference_paths[0],
                expected_sha256=None,
                sample_rate_hz=24_000,
                channels=1,
                sample_width_bits=16,
            )
        self.assertEqual(raised.exception.code, "wav_safety_limit_exceeded")

    def test_wav_parser_rejects_noncanonical_chunks_and_headers(self) -> None:
        original = self.reference_paths[0].read_bytes()
        malformed: dict[str, bytes] = {}
        malformed["trailing"] = original + b"x"

        junk = original[:36] + b"JUNK" + struct.pack("<I", 0) + original[36:]
        junk = junk[:4] + struct.pack("<I", len(junk) - 8) + junk[8:]
        malformed["junk"] = junk

        extended_fmt = (
            original[:16]
            + struct.pack("<I", 18)
            + original[20:36]
            + b"\x00\x00"
            + original[36:]
        )
        extended_fmt = (
            extended_fmt[:4]
            + struct.pack("<I", len(extended_fmt) - 8)
            + extended_fmt[8:]
        )
        malformed["fmt18"] = extended_fmt

        data_first = original[:12] + original[36:] + original[12:36]
        data_first = (
            data_first[:4] + struct.pack("<I", len(data_first) - 8) + data_first[8:]
        )
        malformed["data-first"] = data_first

        wrong_riff_size = bytearray(original)
        struct.pack_into("<I", wrong_riff_size, 4, 0)
        malformed["riff-size"] = bytes(wrong_riff_size)

        wrong_byte_rate = bytearray(original)
        struct.pack_into("<I", wrong_byte_rate, 28, 1)
        malformed["byte-rate"] = bytes(wrong_byte_rate)

        for label, payload in malformed.items():
            with self.subTest(label=label):
                path = self.root / f"malformed-{label}.wav"
                path.write_bytes(payload)
                os.chmod(path, 0o600)
                with self.assertRaises(runner.RunnerError):
                    runner.inspect_wav(
                        path,
                        expected_sha256=None,
                        sample_rate_hz=24_000,
                        channels=1,
                        sample_width_bits=16,
                    )

    def test_wav_inspection_opens_the_path_once(self) -> None:
        target = self.reference_paths[0]
        original_open = runner.os.open
        target_open_count = 0

        def traced_open(path: object, *args: object, **kwargs: object) -> int:
            nonlocal target_open_count
            if Path(path) == target:
                target_open_count += 1
            return original_open(path, *args, **kwargs)

        with mock.patch.object(runner.os, "open", side_effect=traced_open):
            runner.inspect_wav(
                target,
                expected_sha256=runner.sha256_file(target),
                sample_rate_hz=24_000,
                channels=1,
                sample_width_bits=16,
            )
        self.assertEqual(target_open_count, 1)

    def test_model_snapshot_symlink_may_not_escape_its_cache(self) -> None:
        outside = self.root / "outside-model-file"
        outside.write_bytes(b"outside")
        (self.snapshot / "weights.bin").unlink()
        (self.snapshot / "weights.bin").symlink_to(outside)
        self.config["model"]["snapshot_tree_sha256"] = "0" * 64
        self.write_config()
        with self.assertRaises(runner.RunnerError) as raised:
            self.execute(backend=FakeBackend(), plan_only=True)
        self.assertEqual(raised.exception.code, "model_snapshot_symlink_escape")

    def test_model_cache_root_must_be_private_and_owned(self) -> None:
        os.chmod(self.cache_root, 0o755)
        with self.assertRaises(runner.RunnerError) as raised:
            self.execute(backend=FakeBackend(), plan_only=True)
        self.assertEqual(raised.exception.code, "unsafe_model_cache_root")

        os.chmod(self.cache_root, 0o700)
        with (
            mock.patch.object(runner.os, "geteuid", return_value=os.geteuid() + 1),
            self.assertRaises(runner.RunnerError) as ownership_error,
        ):
            runner.model_snapshot_tree_sha256(self.snapshot, self.cache_root)
        self.assertEqual(ownership_error.exception.code, "unsafe_model_cache_root")

    def test_all_private_file_directory_and_lock_checks_require_owner(self) -> None:
        wrong_owner = os.geteuid() + 1
        with mock.patch.object(runner.os, "geteuid", return_value=wrong_owner):
            with self.assertRaises(runner.RunnerError):
                runner.load_config(self.config_path)
            with self.assertRaises(runner.RunnerError):
                runner._validate_directory(
                    self.input_root,
                    private=True,
                    code="unsafe_test_directory",
                )
            with self.assertRaises(runner.RunnerError):
                runner._validate_private_regular_file(
                    self.reference_paths[0],
                    "unsafe_test_file",
                )
            with self.assertRaises(runner.RunnerError):
                with runner.exclusive_run_lock(self.output_root, "owner-test"):
                    self.fail("lock must not be acquired with a mismatched euid")

    def test_existing_run_lock_must_already_be_mode_0600(self) -> None:
        lock = self.output_root / ".fixture-lock.lock"
        lock.write_bytes(b"")
        os.chmod(lock, 0o644)
        with self.assertRaises(runner.RunnerError) as raised:
            with runner.exclusive_run_lock(self.output_root, "fixture-lock"):
                self.fail("unsafe lock must not be acquired")
        self.assertEqual(raised.exception.code, "unsafe_run_lock")

    def test_backend_contract_requires_qwen3_tts_base_architecture(self) -> None:
        config, _, _ = runner.load_config(self.config_path)
        valid = FakeBackend().load(self.snapshot)
        runner.validate_backend_model_contract(valid, config)
        for field, value in (("architecture", "other"), ("tts_model_type", "custom")):
            with self.subTest(field=field):
                invalid = {**valid, field: value}
                with self.assertRaises(runner.RunnerError) as raised:
                    runner.validate_backend_model_contract(invalid, config)
                self.assertEqual(
                    raised.exception.code,
                    "backend_model_contract_mismatch",
                )

    def test_model_snapshot_hash_serialization_is_unambiguous(self) -> None:
        cache_a = self.root / "ambiguous-cache-a"
        cache_b = self.root / "ambiguous-cache-b"
        snapshot_a = cache_a / "snapshot"
        snapshot_b = cache_b / "snapshot"
        for path in (cache_a, cache_b, snapshot_a, snapshot_b):
            path.mkdir()
            os.chmod(path, 0o700)
        (snapshot_a / "a\nD\tb").mkdir()
        (snapshot_b / "a").mkdir()
        (snapshot_b / "b").mkdir()
        for snapshot in (snapshot_a, snapshot_b):
            (snapshot / "z.bin").write_bytes(b"same public synthetic weight")

        def legacy_root_digest(snapshot: Path) -> str:
            digest = runner.hashlib.sha256()
            for entry in sorted(os.scandir(snapshot), key=lambda value: value.name):
                if entry.is_dir(follow_symlinks=False):
                    digest.update(f"D\t{entry.name}\n".encode())
                else:
                    path = Path(entry.path)
                    digest.update(
                        (
                            f"F\t{entry.name}\t{path.stat().st_size}\t"
                            f"{runner.sha256_file(path)}\n"
                        ).encode()
                    )
            return digest.hexdigest()

        self.assertEqual(
            legacy_root_digest(snapshot_a),
            legacy_root_digest(snapshot_b),
        )
        self.assertNotEqual(
            runner.model_snapshot_tree_sha256(snapshot_a, cache_a),
            runner.model_snapshot_tree_sha256(snapshot_b, cache_b),
        )

    def test_mlx_audio_051_backend_api_and_capability_contract(self) -> None:
        calls: dict[str, object] = {}

        class FakeModel:
            config = types.SimpleNamespace(
                model_type="qwen3_tts",
                tts_model_type="base",
            )
            speech_tokenizer = types.SimpleNamespace(has_encoder=True)
            sample_rate = 24_000

            def get_supported_languages(self) -> list[str]:
                return ["auto", "english", "korean"]

            def generate(
                self,
                text: str,
                voice: object = None,
                instruct: object = None,
                temperature: float = 0.9,
                speed: float = 1.0,
                lang_code: str = "auto",
                ref_audio: object = None,
                ref_text: object = None,
                split_pattern: str = "\n",
                max_tokens: int = 4096,
                verbose: bool = False,
                stream: bool = False,
                streaming_interval: float = 2.0,
                top_k: int = 50,
                top_p: float = 1.0,
                repetition_penalty: float = 1.05,
            ) -> object:
                del voice, instruct, speed, split_pattern, streaming_interval
                calls["generate"] = {
                    "text": text,
                    "temperature": temperature,
                    "lang_code": lang_code,
                    "ref_audio": ref_audio,
                    "ref_text": ref_text,
                    "max_tokens": max_tokens,
                    "verbose": verbose,
                    "stream": stream,
                    "top_k": top_k,
                    "top_p": top_p,
                    "repetition_penalty": repetition_penalty,
                }
                yield types.SimpleNamespace(
                    audio=[0.0, 0.0],
                    sample_rate=24_000,
                    processing_time_seconds=0.01,
                    token_count=2,
                    peak_memory_usage=0.0,
                )

        model = FakeModel()

        def fake_load_model(
            model_path: Path,
            lazy: bool = False,
            strict: bool = True,
            **_kwargs: object,
        ) -> FakeModel:
            calls["load"] = (model_path, lazy, strict)
            return model

        def fake_write_audio(
            file: Path,
            data: object,
            samplerate: int,
            format: str | None = None,
        ) -> None:
            calls["write"] = (file, data, samplerate, format)
            write_wav(Path(file), 321)

        seeded: list[int] = []
        mlx_package = types.ModuleType("mlx")
        mlx_package.__path__ = []
        mlx_core = types.ModuleType("mlx.core")
        mlx_core.clear_cache = lambda: None
        mlx_core.reset_peak_memory = lambda: None
        mlx_core.get_peak_memory = lambda: 0
        mlx_core.random = types.SimpleNamespace(seed=seeded.append)
        mlx_package.core = mlx_core
        numpy_module = types.ModuleType("numpy")
        numpy_module.asarray = lambda value: value
        mlx_audio_package = types.ModuleType("mlx_audio")
        mlx_audio_package.__path__ = []
        audio_io_module = types.ModuleType("mlx_audio.audio_io")
        audio_io_module.write = fake_write_audio
        tts_package = types.ModuleType("mlx_audio.tts")
        tts_package.__path__ = []
        tts_utils_module = types.ModuleType("mlx_audio.tts.utils")
        tts_utils_module.load_model = fake_load_model
        modules = {
            "mlx": mlx_package,
            "mlx.core": mlx_core,
            "numpy": numpy_module,
            "mlx_audio": mlx_audio_package,
            "mlx_audio.audio_io": audio_io_module,
            "mlx_audio.tts": tts_package,
            "mlx_audio.tts.utils": tts_utils_module,
        }

        backend = runner.MlxAudioBackend()
        with (
            mock.patch.dict(sys.modules, modules),
            mock.patch.object(
                runner.importlib.metadata,
                "version",
                return_value="0.5.1",
            ),
        ):
            contract = backend.load(self.snapshot)
            config, _, _ = runner.load_config(self.config_path)
            runner.validate_backend_model_contract(contract, config)
            output_path = self.root / "mlx-api-contract.wav"
            metrics = backend.synthesize(
                runner.GenerationRequest(
                    sample_id="qzs_public_fixture",
                    reference_path=self.reference_paths[0],
                    reference_text="Synthetic reference.",
                    target_text="Synthetic target.",
                    lang_code="english",
                    temperature=0.9,
                    top_k=50,
                    top_p=1.0,
                    repetition_penalty=1.5,
                    max_tokens=512,
                    stream=False,
                    seed=77,
                ),
                output_path,
            )

        self.assertEqual(calls["load"], (self.snapshot, False, True))
        self.assertEqual(seeded, [77])
        self.assertEqual(calls["generate"]["lang_code"], "english")
        self.assertEqual(calls["generate"]["repetition_penalty"], 1.5)
        self.assertEqual(calls["write"][2:], (24_000, "wav"))
        self.assertEqual(metrics["token_count"], 2)
        self.assertTrue(output_path.is_file())

        with self.assertRaises(runner.RunnerError) as raised:
            runner._require_keyword_parameters(
                lambda text: text,
                runner.MLX_GENERATE_KEYWORD_PARAMETERS,
                "mlx_generate_api_mismatch",
            )
        self.assertEqual(raised.exception.code, "mlx_generate_api_mismatch")

    def test_completed_run_is_immutable(self) -> None:
        self.use_small_config()
        self.execute(backend=FakeBackend())
        with self.assertRaises(runner.RunnerError) as raised:
            self.execute(backend=FakeBackend())
        self.assertEqual(raised.exception.code, "immutable_run_already_exists")

    def test_plan_only_cli_output_does_not_echo_private_config_values(self) -> None:
        backend = FakeBackend()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = self.execute(backend=backend, plan_only=True)
            print(json.dumps(result, sort_keys=True))
        rendered = output.getvalue()
        self.assertNotIn("Synthetic reference transcript", rendered)
        self.assertNotIn("Synthetic target sentence", rendered)
        self.assertNotIn(os.fspath(self.root), rendered)
        self.assertNotIn(self.config["model"]["snapshot_tree_sha256"], rendered)

    def test_cli_redacts_unexpected_backend_error_details(self) -> None:
        stderr = io.StringIO()
        private_detail = os.fspath(self.root / "private" / "voice.wav")
        arguments = [
            "--config",
            "unused-config",
            "--input-root",
            "unused-input",
            "--output-root",
            "unused-output",
            "--model-snapshot",
            "unused-snapshot",
            "--model-cache-root",
            "unused-cache",
        ]
        with (
            mock.patch.object(
                runner,
                "execute",
                side_effect=RuntimeError(private_detail),
            ),
            contextlib.redirect_stderr(stderr),
        ):
            result = runner.main(arguments)

        self.assertEqual(result, 1)
        self.assertIn("unexpected_backend_failure", stderr.getvalue())
        self.assertNotIn(private_detail, stderr.getvalue())

    def test_backend_python_and_native_output_is_suppressed(self) -> None:
        self.use_small_config()
        sentinel = "PRIVATE_BACKEND_SENTINEL"

        class SpewingBackend(FakeBackend):
            def load(self, model_snapshot: Path) -> dict[str, object]:
                print(sentinel)
                print(sentinel, file=sys.stderr)
                os.write(1, sentinel.encode())
                os.write(2, sentinel.encode())
                return super().load(model_snapshot)

            def synthesize(
                backend_self,
                request: runner.GenerationRequest,
                output_path: Path,
            ) -> dict[str, object]:
                print(sentinel)
                print(sentinel, file=sys.stderr)
                os.write(1, sentinel.encode())
                os.write(2, sentinel.encode())
                return super().synthesize(request, output_path)

        with tempfile.TemporaryFile() as capture:
            saved_stdout = os.dup(1)
            saved_stderr = os.dup(2)
            try:
                os.dup2(capture.fileno(), 1)
                os.dup2(capture.fileno(), 2)
                self.execute(backend=SpewingBackend())
            finally:
                os.dup2(saved_stdout, 1)
                os.dup2(saved_stderr, 2)
                os.close(saved_stdout)
                os.close(saved_stderr)
            capture.seek(0)
            captured = capture.read()
        self.assertNotIn(sentinel.encode(), captured)

    def test_filesystem_and_home_roots_are_rejected_as_too_broad(self) -> None:
        for path in {Path("/").resolve(), Path.home().resolve()}:
            with self.assertRaises(runner.RunnerError) as raised:
                runner._reject_broad_root(path, "root_too_broad")
            self.assertEqual(raised.exception.code, "root_too_broad")


if __name__ == "__main__":
    unittest.main()
