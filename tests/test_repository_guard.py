from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Iterator
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
GUARD_SCRIPT = REPOSITORY_ROOT / "scripts" / "ci" / "guard-repository.sh"


class RepositoryGuardTests(unittest.TestCase):
    @contextmanager
    def temporary_repository(self) -> Iterator[Path]:
        with tempfile.TemporaryDirectory() as directory:
            repository = Path(directory)
            subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
            script_path = repository / "scripts" / "ci" / "guard-repository.sh"
            script_path.parent.mkdir(parents=True)
            shutil.copy2(GUARD_SCRIPT, script_path)
            (repository / "README.md").write_text("safe\n", encoding="utf-8")
            subprocess.run(
                ["git", "add", "README.md", "scripts/ci/guard-repository.sh"],
                cwd=repository,
                check=True,
            )
            yield repository

    def force_add(self, repository: Path, relative_path: str, content: str) -> None:
        target = repository / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        subprocess.run(
            ["git", "add", "-f", "--", relative_path],
            cwd=repository,
            check=True,
        )

    def run_guard(self, repository: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", "scripts/ci/guard-repository.sh"],
            cwd=repository,
            check=False,
            capture_output=True,
            text=True,
        )

    def test_forced_private_manifest_is_rejected(self) -> None:
        with self.temporary_repository() as repository:
            passing = self.run_guard(repository)
            self.assertEqual(passing.returncode, 0, passing.stderr)

            self.force_add(
                repository,
                "manifests/private/canary.jsonl",
                "private transcript\n",
            )

            failing = self.run_guard(repository)
            self.assertNotEqual(failing.returncode, 0)
            self.assertIn("manifests/private directory", failing.stderr)

    def test_env_example_is_allowed_but_private_env_files_are_rejected(self) -> None:
        with self.temporary_repository() as repository:
            self.force_add(repository, ".env.example", "SAFE_PLACEHOLDER=value\n")
            passing = self.run_guard(repository)
            self.assertEqual(passing.returncode, 0, passing.stderr)

            self.force_add(repository, ".env.local", "PRIVATE_CANARY=value\n")
            failing = self.run_guard(repository)
            self.assertNotEqual(failing.returncode, 0)
            self.assertIn("private environment file", failing.stderr)
            self.assertNotIn("PRIVATE_CANARY=value", failing.stderr)

        with self.temporary_repository() as repository:
            self.force_add(
                repository,
                ".dev.vars.example",
                "SAFE_PLACEHOLDER=value\n",
            )
            passing = self.run_guard(repository)
            self.assertEqual(passing.returncode, 0, passing.stderr)

            self.force_add(repository, ".dev.vars", "WORKER_SECRET_CANARY=value\n")
            failing = self.run_guard(repository)
            self.assertNotEqual(failing.returncode, 0)
            self.assertIn("private Worker variables file", failing.stderr)
            self.assertNotIn("WORKER_SECRET_CANARY=value", failing.stderr)

    def test_nested_private_and_artifact_directories_are_rejected(self) -> None:
        nested_paths = {
            "nested/data/canary.bin": "data directory",
            "nested/datasets/canary.bin": "datasets directory",
            "nested/audio/canary.bin": "audio directory",
            "nested/manifests/private/canary.txt": "manifests/private directory",
            "nested/checkpoints/canary.bin": "checkpoints directory",
            "nested/artifacts/canary.bin": "artifacts directory",
            "nested/outputs/canary.bin": "outputs directory",
            "nested/runs/canary.bin": "runs directory",
            "nested/wandb/canary.bin": "wandb directory",
        }
        for relative_path, expected_reason in nested_paths.items():
            with self.subTest(relative_path=relative_path):
                with self.temporary_repository() as repository:
                    self.force_add(repository, relative_path, "private canary\n")
                    failing = self.run_guard(repository)
                    self.assertNotEqual(failing.returncode, 0)
                    self.assertIn(expected_reason, failing.stderr)

    def test_t01_manifest_record_is_rejected_regardless_of_extension(self) -> None:
        for relative_path, content in (
            (
                "exports/renamed-records.jsonl",
                '{"schema_version": "another-schema.v1"}\n'
                '{"text": {"ground_truth": "PRIVATE_TEXT_CANARY"}, '
                '"schema_version" : "t01-source-manifest.v1"}\n',
            ),
            (
                "exports/renamed-records.json",
                '{"schema_version":"t01-source-manifest.v1",'
                '"text":{"ground_truth":"PRIVATE_TEXT_CANARY"}}\n',
            ),
            (
                "exports/renamed-records.txt",
                '{"schema_version":"t01-source-manifest.v1",'
                '"text":{"ground_truth":"PRIVATE_TEXT_CANARY"}}\n',
            ),
        ):
            with self.subTest(relative_path=relative_path):
                with self.temporary_repository() as repository:
                    self.force_add(
                        repository,
                        "notes/safe.jsonl",
                        '{"schema_version": "another-schema.v1"}\n',
                    )
                    passing = self.run_guard(repository)
                    self.assertEqual(passing.returncode, 0, passing.stderr)

                    self.force_add(repository, relative_path, content)
                    failing = self.run_guard(repository)
                    self.assertNotEqual(failing.returncode, 0)
                    self.assertIn("T01 private manifest record", failing.stderr)
                    self.assertNotIn("PRIVATE_TEXT_CANARY", failing.stderr)

    def test_t02_and_t03_private_records_are_rejected_when_renamed(self) -> None:
        for schema_version in (
            "t02-audio-derivatives.v1",
            "t02-audio-derivatives-summary.v1",
            "t03-qa-metrics.v1",
            "t03-qa-summary.v1",
            "t03-review-queue.v1",
        ):
            with self.subTest(schema_version=schema_version):
                with self.temporary_repository() as repository:
                    self.force_add(
                        repository,
                        "exports/renamed-private.jsonl",
                        '{"schema_version":"'
                        + schema_version
                        + '","private_canary":"PRIVATE_QA_CANARY"}\n',
                    )

                    failing = self.run_guard(repository)
                    self.assertNotEqual(failing.returncode, 0)
                    self.assertIn("T02/T03 private", failing.stderr)
                    self.assertNotIn("PRIVATE_QA_CANARY", failing.stderr)

    def test_schema_like_objects_do_not_bypass_nested_private_records(self) -> None:
        with self.temporary_repository() as repository:
            self.force_add(
                repository,
                "exports/nested-private.json",
                '{"schema_version":{"const":"public-schema"},'
                '"nested":{"schema_version":"t02-audio-derivatives.v1",'
                '"private_canary":"PRIVATE_NESTED_CANARY"}}\n',
            )
            failing = self.run_guard(repository)
            self.assertNotEqual(failing.returncode, 0)
            self.assertIn("T02/T03 private", failing.stderr)
            self.assertNotIn("PRIVATE_NESTED_CANARY", failing.stderr)

    def test_t07_record_is_allowed_only_for_the_reviewed_public_fixture(self) -> None:
        with self.temporary_repository() as repository:
            self.force_add(
                repository,
                "exports/synthesis-results.json",
                '{"schema_version":"t07-synthesis-artifact.v1",'
                '"text":{"content":"PRIVATE_T07_CANARY"}}\n',
            )
            failing = self.run_guard(repository)
            self.assertNotEqual(failing.returncode, 0)
            self.assertIn("T07 synthesis artifact", failing.stderr)
            self.assertNotIn("PRIVATE_T07_CANARY", failing.stderr)

        with self.temporary_repository() as repository:
            public_fixture = (
                REPOSITORY_ROOT
                / "fixtures"
                / "public"
                / "t07-player-catalog.public.json"
            ).read_text("utf-8")
            self.force_add(
                repository,
                "fixtures/public/t07-player-catalog.public.json",
                public_fixture,
            )
            passing = self.run_guard(repository)
            self.assertEqual(passing.returncode, 0, passing.stderr)

            public_fixture_path = (
                repository / "fixtures" / "public" / "t07-player-catalog.public.json"
            )
            public_fixture_path.write_text(
                public_fixture.replace(
                    "Technology can carry our voice further.",
                    "PRIVATE_TRANSCRIPT_CANARY",
                ),
                encoding="utf-8",
            )
            subprocess.run(
                [
                    "git",
                    "add",
                    "-f",
                    "--",
                    "fixtures/public/t07-player-catalog.public.json",
                ],
                cwd=repository,
                check=True,
            )
            failing = self.run_guard(repository)
            self.assertNotEqual(failing.returncode, 0)
            self.assertIn("unapproved public T07 fixture content", failing.stderr)
            self.assertNotIn("PRIVATE_TRANSCRIPT_CANARY", failing.stderr)

    def test_t07_evaluation_notes_are_rejected_regardless_of_extension(self) -> None:
        documents = (
            (
                "exports/review-state.txt",
                '{"schema_version":"t07-evaluation-notes.v1",'
                '"catalog_id":"cat_00000000000000000000000000000001",'
                '"notes":{"eval_00000000000000000000000000000001":'
                '"PRIVATE_EVALUATION_CANARY"}}\n',
            ),
            (
                "exports/review-state.data",
                '{"wrapper":{"schema_version":"t07-evaluation-notes.v2",'
                '"catalog_id":"cat_00000000000000000000000000000001",'
                '"evaluations":{"eval_00000000000000000000000000000001":'
                '{"decision":"good","ratings":{"overall":5,'
                '"speaker_similarity":5,"pronunciation_fluency":5,'
                '"tone_stability":5},"issue_tags":[],'
                '"note":"PRIVATE_EVALUATION_CANARY"}}}}\n',
            ),
        )
        for relative_path, content in documents:
            with self.subTest(relative_path=relative_path):
                with self.temporary_repository() as repository:
                    self.force_add(repository, relative_path, content)
                    failing = self.run_guard(repository)
                    self.assertNotEqual(failing.returncode, 0)
                    self.assertIn("T07 private evaluation notes", failing.stderr)
                    self.assertNotIn("PRIVATE_EVALUATION_CANARY", failing.stderr)

    def test_t07_evaluation_notes_are_rejected_when_nested_after_invalid_schema(
        self,
    ) -> None:
        with self.temporary_repository() as repository:
            self.force_add(
                repository,
                "exports/nested-review-state.txt",
                '{"schema_version":{},"nested":{'
                '"schema_version":"t07-evaluation-notes.v2",'
                '"catalog_id":"cat_00000000000000000000000000000001",'
                '"evaluations":{}}}\n',
            )
            failing = self.run_guard(repository)
            self.assertNotEqual(failing.returncode, 0)
            self.assertIn("T07 private evaluation notes", failing.stderr)

    def test_t07_evaluation_notes_are_rejected_when_schema_is_json_escaped(
        self,
    ) -> None:
        with self.temporary_repository() as repository:
            self.force_add(
                repository,
                "exports/escaped-review-state.txt",
                '{"schema_version":"t07-evaluation-notes.v\\u0032",'
                '"catalog_id":"cat_00000000000000000000000000000001",'
                '"evaluations":{}}\n',
            )
            failing = self.run_guard(repository)
            self.assertNotEqual(failing.returncode, 0)
            self.assertIn("T07 private evaluation notes", failing.stderr)

    def test_t07_evaluation_notes_are_rejected_when_utf16_encoded(self) -> None:
        with self.temporary_repository() as repository:
            relative_path = "exports/utf16-review-state.data"
            destination = repository / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(
                (
                    '{"schema_version":"t07-evaluation-notes.v1",'
                    '"catalog_id":"cat_00000000000000000000000000000001",'
                    '"notes":{}}\n'
                ).encode("utf-16")
            )
            subprocess.run(
                ["git", "add", "-f", "--", relative_path],
                cwd=repository,
                check=True,
                capture_output=True,
                text=True,
            )
            failing = self.run_guard(repository)
            self.assertNotEqual(failing.returncode, 0)
            self.assertIn("T07 private evaluation notes", failing.stderr)
            self.assertNotIn("Unable to safely inspect", failing.stderr)

    def test_non_json_binary_file_does_not_trip_evaluation_notes_scanner(self) -> None:
        with self.temporary_repository() as repository:
            relative_path = "docs/public-image.png"
            destination = repository / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"\x89PNG\r\n\x1a\n\xff\x00public-safe")
            subprocess.run(
                ["git", "add", "-f", "--", relative_path],
                cwd=repository,
                check=True,
                capture_output=True,
                text=True,
            )
            passing = self.run_guard(repository)
            self.assertEqual(passing.returncode, 0, passing.stderr)

    def test_qwen_zero_shot_private_documents_are_rejected(self) -> None:
        schema_versions = (
            "qwen-zero-shot-matrix-config.private.v1",
            "qwen-zero-shot-matrix-state.private.v1",
            "qwen-zero-shot-matrix-item.private.v1",
            "qwen-zero-shot-matrix-metadata.private.v1",
            "qwen-zero-shot-matrix-catalog.private.v1",
            "qwen-zero-shot-matrix-summary.private.v1",
        )
        for schema_version in schema_versions:
            with self.subTest(schema_version=schema_version):
                with self.temporary_repository() as repository:
                    self.force_add(
                        repository,
                        "exports/renamed-qwen-run.txt",
                        '{"schema_version":"'
                        + schema_version
                        + '","reference_transcript":"PRIVATE_QWEN_CANARY"}\n',
                    )
                    failing = self.run_guard(repository)
                    self.assertNotEqual(failing.returncode, 0)
                    self.assertIn("Qwen zero-shot private", failing.stderr)
                    self.assertNotIn("PRIVATE_QWEN_CANARY", failing.stderr)

    def test_qwen_zero_shot_private_documents_are_rejected_when_nested_or_escaped(
        self,
    ) -> None:
        with self.temporary_repository() as repository:
            self.force_add(
                repository,
                "exports/nested-qwen-run.data",
                '{"schema_version":{},"nested":{'
                '"schema_version":"qwen-zero-shot-matrix-item.private.v\\u0031",'
                '"reference_transcript":"PRIVATE_QWEN_NESTED_CANARY"}}\n',
            )
            failing = self.run_guard(repository)
            self.assertNotEqual(failing.returncode, 0)
            self.assertIn("Qwen zero-shot private", failing.stderr)
            self.assertNotIn("PRIVATE_QWEN_NESTED_CANARY", failing.stderr)

    def test_qwen_zero_shot_private_documents_reject_duplicate_keys_and_truncation(
        self,
    ) -> None:
        documents = (
            (
                "exports/duplicate-qwen-run.data",
                '{"schema_version":"qwen-zero-shot-matrix-config.private.v1",'
                '"schema_version":"public.v1",'
                '"reference_transcript":"PRIVATE_QWEN_DUPLICATE_CANARY"}\n',
                "PRIVATE_QWEN_DUPLICATE_CANARY",
            ),
            (
                "exports/truncated-qwen-run.data",
                '{"schema_version":"qwen-zero-shot-matrix-config.private.v1",'
                '"reference_transcript":"PRIVATE_QWEN_TRUNCATED_CANARY"',
                "PRIVATE_QWEN_TRUNCATED_CANARY",
            ),
        )
        for relative_path, content, canary in documents:
            with self.subTest(relative_path=relative_path):
                with self.temporary_repository() as repository:
                    self.force_add(repository, relative_path, content)
                    failing = self.run_guard(repository)
                    self.assertNotEqual(failing.returncode, 0)
                    self.assertIn("Qwen zero-shot private", failing.stderr)
                    self.assertNotIn(canary, failing.stderr)

    def test_qwen_zero_shot_private_documents_are_rejected_when_utf16_encoded(
        self,
    ) -> None:
        with self.temporary_repository() as repository:
            relative_path = "exports/utf16-qwen-run.data"
            destination = repository / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(
                (
                    '{"schema_version":'
                    '"qwen-zero-shot-matrix-metadata.private.v1",'
                    '"reference_transcript":"PRIVATE_QWEN_UTF16_CANARY"}\n'
                ).encode("utf-16")
            )
            subprocess.run(
                ["git", "add", "-f", "--", relative_path],
                cwd=repository,
                check=True,
                capture_output=True,
                text=True,
            )
            failing = self.run_guard(repository)
            self.assertNotEqual(failing.returncode, 0)
            self.assertIn("Qwen zero-shot private", failing.stderr)
            self.assertNotIn("PRIVATE_QWEN_UTF16_CANARY", failing.stderr)
            self.assertNotIn("Unable to safely inspect", failing.stderr)

    def test_qwen_zero_shot_public_schema_definition_is_allowed(self) -> None:
        with self.temporary_repository() as repository:
            public_schema = (
                REPOSITORY_ROOT
                / "schemas"
                / "qwen-zero-shot-matrix-config-v1.schema.json"
            ).read_text(encoding="utf-8")
            self.force_add(
                repository,
                "schemas/qwen-zero-shot-matrix-config-v1.schema.json",
                public_schema,
            )
            passing = self.run_guard(repository)
            self.assertEqual(passing.returncode, 0, passing.stderr)

    def test_scanner_runtime_failure_is_not_treated_as_a_clean_scan(self) -> None:
        with self.temporary_repository() as repository:
            deeply_nested = (
                "[" * 2000 + '"t01-source-manifest.v1 PRIVATE_DEEP_CANARY"' + "]" * 2000
            )
            self.force_add(repository, "exports/deeply-nested.json", deeply_nested)
            failing = self.run_guard(repository)
            self.assertNotEqual(failing.returncode, 0)
            self.assertIn("Unable to safely inspect", failing.stderr)
            self.assertNotIn("PRIVATE_DEEP_CANARY", failing.stderr)

    def test_compressed_audio_extensions_are_rejected(self) -> None:
        for relative_path in (
            "fixtures/demo.opus",
            "fixtures/VOICE.WAV",
            "models/MODEL.PT",
        ):
            with self.subTest(relative_path=relative_path):
                with self.temporary_repository() as repository:
                    self.force_add(
                        repository, relative_path, "not really an artifact\n"
                    )
                    failing = self.run_guard(repository)
                    self.assertNotEqual(failing.returncode, 0)
                    self.assertIn("forbidden artifact extension", failing.stderr)

    def test_video_extensions_are_rejected_and_ignored(self) -> None:
        for relative_path in (
            "fixtures/demo.mp4",
            "fixtures/CLIP.MP4",
            "recordings/sample.mov",
            "recordings/CAPTURE.MOV",
        ):
            with self.subTest(relative_path=relative_path):
                with self.temporary_repository() as repository:
                    self.force_add(
                        repository, relative_path, "not really a video artifact\n"
                    )
                    failing = self.run_guard(repository)
                    self.assertNotEqual(failing.returncode, 0)
                    self.assertIn("forbidden artifact extension", failing.stderr)

                ignored = subprocess.run(
                    ["git", "check-ignore", "-q", "--", relative_path],
                    cwd=REPOSITORY_ROOT,
                    check=False,
                )
                self.assertEqual(ignored.returncode, 0)

    def test_build_and_nested_private_paths_are_ignored(self) -> None:
        ignored_paths = [
            "build/lib/module.py",
            "dist/package.whl",
            "src/package.egg-info/PKG-INFO",
            "nested/data/canary.bin",
            "nested/datasets/canary.bin",
            "nested/audio/canary.bin",
            "nested/manifests/private/canary.jsonl",
            "nested/checkpoints/canary.bin",
            "nested/artifacts/canary.bin",
            "nested/outputs/canary.bin",
            "nested/runs/canary.bin",
            "nested/wandb/canary.bin",
            "node_modules/package/index.js",
            "apps/player/.wrangler/state.json",
            "apps/player/dist/index.html",
            "fixtures/VOICE.WAV",
            "models/MODEL.PT",
        ]
        for relative_path in ignored_paths:
            with self.subTest(relative_path=relative_path):
                result = subprocess.run(
                    ["git", "check-ignore", "-q", "--", relative_path],
                    cwd=REPOSITORY_ROOT,
                    check=False,
                )
                self.assertEqual(result.returncode, 0)

        env_example = subprocess.run(
            ["git", "check-ignore", "-q", "--", ".env.example"],
            cwd=REPOSITORY_ROOT,
            check=False,
        )
        self.assertEqual(env_example.returncode, 1)


if __name__ == "__main__":
    unittest.main()
