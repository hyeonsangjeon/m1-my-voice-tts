from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import unittest

from m1_voice_tts.data.derive import DERIVATIVE_PROFILES
from m1_voice_tts.data.qa import REQUIRED_ASR_SOURCES
from m1_voice_tts.demo import (
    CORPUS_SCHEMA_VERSION,
    DEFAULT_CORPUS_RELATIVE_PATH,
    DEMO_SUMMARY_SCHEMA_VERSION,
    VOICE_LAB_PLAYER_COMMAND,
    VOICE_LAB_PLAYER_URL,
    DemoError,
    load_corpus_spec,
    main,
    run_demo,
    validate_stage_schemas,
    verify_dual_mono_wav,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = REPOSITORY_ROOT / DEFAULT_CORPUS_RELATIVE_PATH
JSONSCHEMA_INSTALLED = importlib.util.find_spec("jsonschema") is not None


def _node_supports_ts_stripping() -> bool:
    node = shutil.which("node")
    if node is None or shutil.which("ffprobe") is None:
        return False
    result = subprocess.run(
        [node, "--version"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode != 0:
        return False
    match = re.match(r"^v(\d+)\.", result.stdout.strip())
    return match is not None and int(match.group(1)) >= 22


class SyntheticCorpusFixtureTests(unittest.TestCase):
    def test_public_corpus_fixture_integrity_and_safety(self) -> None:
        raw_text = CORPUS_PATH.read_text(encoding="utf-8")
        corpus = load_corpus_spec(CORPUS_PATH)

        self.assertEqual(corpus["schema_version"], CORPUS_SCHEMA_VERSION)
        self.assertEqual(corpus["license"], "CC0-1.0")
        self.assertIs(corpus["synthetic_only"], True)
        self.assertEqual(corpus["dataset_id"], "synthetic_cc0_demo")
        self.assertEqual(set(corpus["asr_sources"]), set(REQUIRED_ASR_SOURCES))

        utterances = corpus["utterances"]
        self.assertEqual(len(utterances), 8)
        expected_file_names = [f"{index:032x}.wav" for index in range(1, 9)]
        self.assertEqual([item["file_name"] for item in utterances], expected_file_names)

        languages = {item["language"] for item in utterances}
        self.assertEqual(languages, {"ko", "en"})

        for item in utterances:
            self.assertRegex(item["file_name"], r"^[0-9a-f]{32}\.wav$")
            self.assertEqual(item["utterance_id"], item["file_name"][:-4])
            self.assertEqual(set(item["asr"]), set(REQUIRED_ASR_SOURCES))

        # Must never contain private dataset identifiers, personal names, or private schema versions.
        forbidden_tokens = (
            "nlp_voice_3922",
            "t01-source-manifest.v1",
            "t02-audio-derivatives.v1",
            "t02-audio-derivatives-summary.v1",
            "t03-qa-metrics.v1",
            "t03-qa-summary.v1",
            "t03-review-queue.v1",
            "t07-synthesis-artifact.v1",
            "hyeonsang",
            "현상",
        )
        lowered = raw_text.lower()
        for token in forbidden_tokens:
            self.assertNotIn(token.lower(), lowered)


class SyntheticDemoCliContractTests(unittest.TestCase):
    def test_required_ci_never_skips_ffmpeg_demo_tests(self) -> None:
        if os.environ.get("M1_REQUIRE_FFMPEG_TESTS") != "1":
            self.skipTest("ffmpeg execution is required only when M1_REQUIRE_FFMPEG_TESTS=1")
        self.assertIsNotNone(shutil.which("ffmpeg"))

    def test_cli_help_exits_zero_and_lists_flags(self) -> None:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            with self.assertRaises(SystemExit) as raised:
                main(["--help"])
        self.assertEqual(raised.exception.code, 0)
        help_text = stdout.getvalue()
        for flag in (
            "--output-dir",
            "--corpus",
            "--force-clean",
            "--with-player-bundle",
            "--validate-schemas",
            "--json",
        ):
            self.assertIn(flag, help_text)

    def test_non_empty_output_dir_rejected_without_force_clean(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "existing"
            output_dir.mkdir(mode=0o700)
            (output_dir / "sentinel.txt").write_text("occupied\n", encoding="utf-8")
            with self.assertRaises(DemoError) as raised:
                run_demo(output_dir=output_dir, corpus_path=CORPUS_PATH)
            self.assertIn("OUTPUT_NOT_EMPTY", str(raised.exception))


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is required for synthetic demo tests")
class SyntheticDemoEndToEndTests(unittest.TestCase):
    def test_full_end_to_end_pipeline_t01_t02_t03_and_schemas(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "demo-run"
            summary = run_demo(output_dir=output_dir, corpus_path=CORPUS_PATH)

            self.assertEqual(summary["schema_version"], DEMO_SUMMARY_SCHEMA_VERSION)
            self.assertEqual(summary["corpus"]["license"], "CC0-1.0")
            self.assertIs(summary["corpus"]["synthetic_only"], True)
            self.assertEqual(summary["corpus"]["utterance_count"], 8)

            # Verify directory and file privacy permissions (0700 / 0600).
            self.assertEqual(stat.S_IMODE(output_dir.stat().st_mode), 0o700)
            source_dir = output_dir / "source"
            self.assertEqual(stat.S_IMODE(source_dir.stat().st_mode), 0o700)
            archive_path = source_dir / "synthetic-cc0.tar"
            self.assertEqual(stat.S_IMODE(archive_path.stat().st_mode), 0o600)
            self.assertEqual(
                stat.S_IMODE((source_dir / "metadata.csv").stat().st_mode), 0o600
            )
            for asr_name in REQUIRED_ASR_SOURCES:
                self.assertEqual(
                    stat.S_IMODE((source_dir / f"{asr_name}.csv").stat().st_mode), 0o600
                )

            # Verify every WAV inside synthetic-cc0.tar is strictly dual-mono 44.1 kHz stereo PCM16.
            with tarfile.open(archive_path, mode="r:*") as archive:
                members = archive.getmembers()
                self.assertEqual(len(members), 8)
                for member in members:
                    extracted = archive.extractfile(member)
                    self.assertIsNotNone(extracted)
                    assert extracted is not None
                    frame_count = verify_dual_mono_wav(
                        extracted.read(), file_name=member.name
                    )
                    self.assertGreater(frame_count, 0)

            # Stage 2: T01 ingest checks.
            t01 = summary["stages"]["stage2_t01_ingest"]
            self.assertEqual(t01["record_count"], 8)
            self.assertEqual(set(t01["asr_sources"]), set(REQUIRED_ASR_SOURCES))
            t01_manifest_path = output_dir / t01["manifest_relative_path"]
            self.assertTrue(t01_manifest_path.is_file())
            self.assertEqual(stat.S_IMODE(t01_manifest_path.stat().st_mode), 0o600)

            # Stage 3: T02 derive + verify-only idempotency checks.
            t02 = summary["stages"]["stage3_t02_derive"]
            self.assertEqual(t02["record_count"], 8)
            self.assertEqual(set(t02["profiles"]), set(DERIVATIVE_PROFILES))
            self.assertIs(t02["idempotency_verified"], True)
            self.assertIs(t02["filesystem_state_unchanged"], True)
            for profile_name in ("pcm16_mono_44100", "pcm16_mono_24000", "pcm16_mono_16000"):
                self.assertEqual(t02["profile_totals"][profile_name]["record_count"], 8)

            # Stage 4: T03 multi-ASR consensus QA checks.
            t03 = summary["stages"]["stage4_t03_qa"]
            self.assertEqual(t03["record_count"], 8)
            self.assertIs(t03["auto_drop_eligible_all_false"], True)
            self.assertGreater(t03["duration_model"]["slope_ms_per_char"], 0.0)
            self.assertGreater(t03["duration_model"]["scaled_mad_ms"], 0.0)

            priority_counts = t03["priority_counts"]
            self.assertEqual(priority_counts["p1"], 1)
            self.assertEqual(priority_counts["p2"], 1)
            self.assertEqual(priority_counts["p3"], 1)
            self.assertEqual(priority_counts["p4"], 5)

            metrics_path = output_dir / t03["metrics_relative_path"]
            queue_path = output_dir / t03["review_queue_relative_path"]
            summary_path = output_dir / t03["summary_relative_path"]
            metrics_records = [
                json.loads(line)
                for line in metrics_path.read_text(encoding="utf-8").splitlines()
            ]
            queue_records = [
                json.loads(line)
                for line in queue_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(metrics_records), 8)
            for rec in metrics_records:
                self.assertIs(rec["review"]["auto_drop_eligible"], False)
            for rec in queue_records:
                self.assertIs(rec["auto_drop_eligible"], False)

            by_uid = {rec["utterance_id"]: rec for rec in queue_records}
            self.assertEqual(by_uid[f"{5:032x}"]["priority_class"], 1)
            self.assertEqual(
                by_uid[f"{5:032x}"]["reasons"],
                ["cross_family_prefix_omission", "cross_family_text_shortfall"],
            )
            self.assertEqual(by_uid[f"{6:032x}"]["priority_class"], 2)
            self.assertEqual(
                by_uid[f"{6:032x}"]["reasons"],
                ["multi_asr_prefix_omission"],
            )
            self.assertEqual(by_uid[f"{7:032x}"]["priority_class"], 3)
            self.assertEqual(
                by_uid[f"{7:032x}"]["reasons"],
                [
                    "digit_presence_mismatch",
                    "long_leading_silence",
                    "long_trailing_silence",
                ],
            )
            # Queue ordering puts P1 first, then P2, then P3, then P4.
            self.assertEqual([item["priority_class"] for item in queue_records[:3]], [1, 2, 3])

            # Voice Lab player info is always present.
            self.assertEqual(summary["voice_lab_player"]["command"], VOICE_LAB_PLAYER_COMMAND)
            self.assertEqual(summary["voice_lab_player"]["url"], VOICE_LAB_PLAYER_URL)

            # Schema validation contract.
            schema_status = summary["stages"]["schema_validation"]["status"]
            if JSONSCHEMA_INSTALLED:
                self.assertEqual(schema_status, "passed")
                explicit_validation = validate_stage_schemas(
                    repo_root=REPOSITORY_ROOT,
                    t01_manifest_path=t01_manifest_path,
                    t02_run_root=output_dir / "t02-audio" / t02["derivation_id"],
                    t03_metrics_path=metrics_path,
                    t03_queue_path=queue_path,
                    t03_summary_path=summary_path,
                )
                self.assertEqual(explicit_validation["status"], "passed")
                self.assertEqual(explicit_validation["validated_counts"]["t01_source_manifest"], 8)
                self.assertEqual(explicit_validation["validated_counts"]["t02_audio_derivatives"], 8)
                self.assertEqual(explicit_validation["validated_counts"]["t03_qa_metrics"], 8)
            else:
                self.assertEqual(schema_status, "skipped_missing_jsonschema")

    def test_cli_json_mode_is_path_safe_and_supports_force_clean(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "cli-demo"
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main(["--output-dir", str(output_dir), "--json"])
            self.assertEqual(code, 0, stderr.getvalue())
            raw_output = stdout.getvalue()
            payload = json.loads(raw_output)
            self.assertEqual(payload["schema_version"], DEMO_SUMMARY_SCHEMA_VERSION)
            self.assertEqual(payload["stages"]["stage2_t01_ingest"]["record_count"], 8)
            self.assertGreaterEqual(payload["timings_seconds"]["total"], 0.0)
            # Ensure no sensitive host paths leak into --json output.
            self.assertNotIn(str(output_dir), raw_output)
            self.assertNotIn(str(Path.home()), raw_output)

            # Second run without --force-clean must fail cleanly with code 2.
            stderr_retry = io.StringIO()
            with contextlib.redirect_stderr(stderr_retry):
                retry_code = main(["--output-dir", str(output_dir), "--json"])
            self.assertEqual(retry_code, 2)
            self.assertIn("OUTPUT_NOT_EMPTY", stderr_retry.getvalue())

            # With --force-clean it must succeed cleanly.
            stdout_clean = io.StringIO()
            stderr_clean = io.StringIO()
            with contextlib.redirect_stdout(stdout_clean), contextlib.redirect_stderr(stderr_clean):
                clean_code = main(
                    ["--output-dir", str(output_dir), "--force-clean", "--json"]
                )
            self.assertEqual(clean_code, 0, stderr_clean.getvalue())
            self.assertEqual(
                json.loads(stdout_clean.getvalue())["stages"]["stage2_t01_ingest"]["record_count"],
                8,
            )

    @unittest.skipUnless(
        _node_supports_ts_stripping(),
        "Node >= 22 and ffprobe are required for optional T07 player bundle test",
    )
    def test_with_player_bundle_builds_and_validates_t07_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "player-demo"
            summary = run_demo(
                output_dir=output_dir,
                corpus_path=CORPUS_PATH,
                with_player_bundle=True,
            )
            stage5 = summary["stages"]["stage5_t07_player_bundle"]
            self.assertIs(stage5["enabled"], True)
            self.assertIs(stage5["bundle_validated"], True)
            self.assertGreater(stage5["artifact_count"], 0)
            catalog_path = output_dir / stage5["catalog_relative_path"]
            self.assertTrue(catalog_path.is_file())


if __name__ == "__main__":
    unittest.main()
