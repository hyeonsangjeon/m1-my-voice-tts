from __future__ import annotations

import copy
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tarfile
import tempfile
import unittest
from unittest import mock
import wave

from jsonschema import Draft202012Validator

import m1_voice_tts.data.qa as qa_module
from m1_voice_tts.data.qa import (
    METRICS_SCHEMA_VERSION,
    QUEUE_SCHEMA_VERSION,
    SUMMARY_SCHEMA_VERSION,
    QaError,
    _classify,
    _review_rank_key,
    _text_metrics,
    alignment_evidence,
    build_qa,
    normalize_for_length,
    validate_qa_semantics,
)


ID_A = "0" * 32
ID_B = "1" * 32
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def make_wav(samples: list[int]) -> bytes:
    payload = io.BytesIO()
    with wave.open(payload, "wb") as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(44_100)
        frames = bytearray()
        for sample in samples:
            encoded = int(sample).to_bytes(2, "little", signed=True)
            frames.extend(encoded)
            frames.extend(encoded)
        wav_file.writeframes(bytes(frames))
    return payload.getvalue()


def source_record(file_name: str, wav_payload: bytes, truth: str, transcript: str) -> dict:
    with wave.open(io.BytesIO(wav_payload), "rb") as wav_file:
        frame_count = wav_file.getnframes()
    return {
        "schema_version": "t01-source-manifest.v1",
        "dataset_id": "fixture",
        "file_name": file_name,
        "utterance_id": file_name[:-4],
        "audio": {
            "byte_size": len(wav_payload),
            "sha256": hashlib.sha256(wav_payload).hexdigest(),
            "sample_rate_hz": 44_100,
            "channels": 2,
            "sample_width_bits": 16,
            "frame_count": frame_count,
            "dual_mono": True,
        },
        "text": {"ground_truth": truth, "raw_char_count": len(truth)},
        "asr": {
            name: {"transcript": transcript, "legacy_cer": 0.0}
            for name in (
                "aws_transcribe",
                "whisper_base",
                "whisper_medium",
                "whisper_large",
            )
        },
    }


class QaMetricUnitTests(unittest.TestCase):
    def test_normalization_is_nfkc_casefold_and_keeps_alnum(self) -> None:
        self.assertEqual(normalize_for_length(" Ａb-한 글! ２ "), "ab한글2")

    def test_shortfall_gate_uses_integer_boundary(self) -> None:
        record = {
            "text": {"ground_truth": "가" * 20},
            "asr": {
                "aws_transcribe": {"transcript": "가" * 18},
                "whisper_large": {"transcript": "가" * 19},
            },
        }
        metrics = _text_metrics(record)
        self.assertTrue(metrics["asr"]["aws_transcribe"]["passes_shortfall_gate"])
        self.assertEqual(metrics["asr"]["aws_transcribe"]["shortfall_basis_points"], 1000)
        self.assertFalse(metrics["asr"]["whisper_large"]["passes_shortfall_gate"])

    def test_alignment_reports_prefix_and_suffix_omission(self) -> None:
        prefix = alignment_evidence("이제오늘날씨", "오늘날씨")
        suffix = alignment_evidence("오늘날씨입니다", "오늘날씨")
        self.assertEqual(prefix["aligned_prefix_omission_char_count"], 2)
        self.assertEqual(suffix["aligned_suffix_omission_char_count"], 3)

    def test_three_whisper_boundary_consensus_is_priority_two(self) -> None:
        truth = "이제" + ("가" * 28)
        source = {
            "text": {"ground_truth": truth},
            "asr": {
                "aws_transcribe": {"transcript": truth},
                "whisper_base": {"transcript": "가" * 28},
                "whisper_medium": {"transcript": "가" * 28},
                "whisper_large": {"transcript": "가" * 28},
            },
        }
        record = {
            "utterance_id": ID_A,
            "text_metrics": _text_metrics(source),
            "audio_metrics": {
                "energy_boundary": {
                    "leading_silence_ms": 0,
                    "trailing_silence_ms": 0,
                },
                "level": {"rms_millidbfs": -10_000},
                "clipping": {
                    "near_full_scale_ratio_ppm": 0,
                    "near_full_scale_max_run_samples": 0,
                },
            },
            "duration_model": {"robust_z_milli": 0},
        }
        reasons, priority = _classify(record)
        self.assertEqual(priority, 2)
        self.assertIn("multi_asr_prefix_omission", reasons)
        self.assertNotIn("multi_asr_text_shortfall", reasons)

    def test_rank_prefers_consensus_strength_before_family_diversity(self) -> None:
        def candidate(
            utterance_id: str,
            *,
            shortfall_count: int,
            cross_family_shortfall: bool,
        ) -> dict:
            return {
                "priority_class": 2,
                "utterance_id": utterance_id,
                "evidence": {
                    "shortfall_source_count": shortfall_count,
                    "cross_family_shortfall": cross_family_shortfall,
                    "prefix_omission_source_count": 0,
                    "cross_family_prefix_omission": False,
                    "suffix_omission_source_count": 0,
                    "cross_family_suffix_omission": False,
                    "leading_silence_ms": 0,
                    "trailing_silence_ms": 0,
                    "duration_robust_z_milli": 0,
                },
            }

        weak_cross_family = candidate(
            ID_A,
            shortfall_count=2,
            cross_family_shortfall=True,
        )
        strong_same_family = candidate(
            ID_B,
            shortfall_count=3,
            cross_family_shortfall=False,
        )
        ranked = sorted(
            [weak_cross_family, strong_same_family], key=_review_rank_key
        )
        self.assertEqual(ranked[0]["utterance_id"], ID_B)


class QaBuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.archive = self.root / "source.tar"
        self.manifest = self.root / "source.jsonl"
        self.source_summary = self.root / "source.jsonl.meta.json"
        output_dir = self.root / "manifests" / "private"
        self.metrics = output_dir / "metrics.jsonl"
        self.queue = output_dir / "queue.jsonl"
        self.summary = output_dir / "metrics.jsonl.meta.json"

        speech = [2_000] * (44_100 // 5)
        wav_a = make_wav(([0] * (441 * 30)) + speech + ([0] * 441))
        wav_b = make_wav(speech)
        self.payloads = {
            f"{ID_A}.wav": wav_a,
            f"{ID_B}.wav": wav_b,
        }
        self.records = [
            source_record(f"{ID_A}.wav", wav_a, "정상 문장입니다", "정상 문장입니다"),
            source_record(f"{ID_B}.wav", wav_b, "이제오늘날씨좋아요", "오늘날씨좋아요"),
        ]
        self.write_sources()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write_sources(self) -> None:
        with tarfile.open(self.archive, "w") as archive:
            for file_name, payload in sorted(self.payloads.items()):
                info = tarfile.TarInfo(name=f"./{file_name}")
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
        manifest_payload = b"".join(
            (
                json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                + "\n"
            ).encode("utf-8")
            for record in self.records
        )
        self.manifest.write_bytes(manifest_payload)
        summary = {
            "schema_version": "t01-source-manifest.v1",
            "dataset_id": "fixture",
            "record_count": len(self.records),
            "manifest": {
                "byte_size": len(manifest_payload),
                "sha256": hashlib.sha256(manifest_payload).hexdigest(),
            },
            "source_fingerprints": {
                "audio_archive": {
                    "byte_size": self.archive.stat().st_size,
                    "sha256": hashlib.sha256(self.archive.read_bytes()).hexdigest(),
                }
            },
        }
        self.source_summary.write_text(
            json.dumps(summary, sort_keys=True) + "\n", encoding="utf-8"
        )

    def build(self) -> dict:
        return build_qa(
            archive_path=self.archive,
            source_manifest_path=self.manifest,
            source_summary_path=self.source_summary,
            metrics_output_path=self.metrics,
            queue_output_path=self.queue,
            summary_output_path=self.summary,
        )

    def test_builds_private_metrics_and_sorted_review_queue(self) -> None:
        summary = self.build()
        self.assertEqual(summary["record_count"], 2)
        self.assertFalse(summary["capabilities"]["vad"])
        self.assertFalse(summary["capabilities"]["forced_alignment"])

        metrics = [json.loads(line) for line in self.metrics.read_text("utf-8").splitlines()]
        queue = [json.loads(line) for line in self.queue.read_text("utf-8").splitlines()]
        metrics_validator = Draft202012Validator(
            json.loads(
                (
                    REPOSITORY_ROOT
                    / "schemas"
                    / "t03-qa-metrics-v1.schema.json"
                ).read_text("utf-8")
            )
        )
        queue_validator = Draft202012Validator(
            json.loads(
                (
                    REPOSITORY_ROOT
                    / "schemas"
                    / "t03-review-queue-v1.schema.json"
                ).read_text("utf-8")
            )
        )
        summary_validator = Draft202012Validator(
            json.loads(
                (
                    REPOSITORY_ROOT
                    / "schemas"
                    / "t03-qa-summary-v1.schema.json"
                ).read_text("utf-8")
            )
        )
        for record in metrics:
            metrics_validator.validate(record)
        for record in queue:
            queue_validator.validate(record)
        summary_validator.validate(
            json.loads(self.summary.read_text("utf-8"))
        )
        self.assertEqual([record["schema_version"] for record in metrics], [METRICS_SCHEMA_VERSION] * 2)
        self.assertTrue(all(not record["review"]["auto_drop_eligible"] for record in metrics))
        self.assertTrue(all(record["schema_version"] == QUEUE_SCHEMA_VERSION for record in queue))
        self.assertEqual(queue[0]["file_name"], f"{ID_B}.wav")
        self.assertIn("cross_family_text_shortfall", queue[0]["reasons"])
        padded = next(record for record in metrics if record["file_name"] == f"{ID_A}.wav")
        self.assertEqual(
            padded["audio_metrics"]["energy_boundary"]["leading_silence_ms"],
            300,
        )
        self.assertIn("long_leading_silence", padded["review"]["reasons"])
        for path in (self.metrics, self.queue, self.summary):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(
            hashlib.sha256(self.metrics.read_bytes()).hexdigest(),
            json.loads(self.summary.read_text("utf-8"))["metrics"]["sha256"],
        )

    def load_outputs(self) -> tuple[list[dict], list[dict], dict]:
        return (
            [
                json.loads(line)
                for line in self.metrics.read_text("utf-8").splitlines()
            ],
            [
                json.loads(line)
                for line in self.queue.read_text("utf-8").splitlines()
            ],
            json.loads(self.summary.read_text("utf-8")),
        )

    def test_source_manifest_requires_dataset_and_exact_four_asr_sources(self) -> None:
        original_records = copy.deepcopy(self.records)
        original_summary = json.loads(self.source_summary.read_text("utf-8"))

        def remove_dataset(records: list[dict]) -> None:
            del records[0]["dataset_id"]

        def mix_dataset(records: list[dict]) -> None:
            records[0]["dataset_id"] = "other"

        def empty_asr(records: list[dict]) -> None:
            records[0]["asr"] = {}

        def arbitrary_asr(records: list[dict]) -> None:
            template = next(iter(records[0]["asr"].values()))
            records[0]["asr"] = {
                f"arbitrary_{index}": copy.deepcopy(template)
                for index in range(4)
            }

        def missing_asr(records: list[dict]) -> None:
            del records[0]["asr"]["whisper_large"]

        def extra_asr(records: list[dict]) -> None:
            records[0]["asr"]["extra"] = copy.deepcopy(
                records[0]["asr"]["whisper_large"]
            )

        for name, mutate in (
            ("missing_dataset", remove_dataset),
            ("mixed_dataset", mix_dataset),
            ("empty_asr", empty_asr),
            ("arbitrary_asr", arbitrary_asr),
            ("missing_asr", missing_asr),
            ("extra_asr", extra_asr),
        ):
            with self.subTest(name=name):
                self.records = copy.deepcopy(original_records)
                mutate(self.records)
                self.write_sources()
                with self.assertRaisesRegex(QaError, "code=INVALID_MANIFEST"):
                    self.build()

        self.records = copy.deepcopy(original_records)
        self.write_sources()
        mismatched_summary = copy.deepcopy(original_summary)
        mismatched_summary["dataset_id"] = "other"
        self.source_summary.write_text(
            json.dumps(mismatched_summary, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(QaError, "code=INVALID_MANIFEST"):
            self.build()

    def test_manifest_and_summary_changes_before_publish_are_path_safe(self) -> None:
        original_records = copy.deepcopy(self.records)
        for source_name in ("source_manifest", "source_summary"):
            with self.subTest(source_name=source_name):
                self.records = copy.deepcopy(original_records)
                self.write_sources()
                self.metrics.parent.mkdir(parents=True, exist_ok=True)
                self.metrics.write_bytes(b"previous\n")
                real_duration_model = qa_module._duration_model
                source_path = (
                    self.manifest
                    if source_name == "source_manifest"
                    else self.source_summary
                )

                def calculate_and_mutate(records: list[dict]) -> dict:
                    result = real_duration_model(records)
                    with source_path.open("ab") as handle:
                        handle.write(b"changed")
                    return result

                with mock.patch.object(
                    qa_module,
                    "_duration_model",
                    side_effect=calculate_and_mutate,
                ):
                    with self.assertRaisesRegex(
                        QaError, "code=SOURCE_CHANGED"
                    ) as raised:
                        self.build()
                self.assertNotIn(str(self.root), str(raised.exception))
                self.assertEqual(self.metrics.read_bytes(), b"previous\n")

    def test_summary_is_last_commit_marker(self) -> None:
        self.metrics.parent.mkdir(parents=True, exist_ok=True)
        self.metrics.write_bytes(b"old metrics\n")
        self.queue.write_bytes(b"old queue\n")
        self.summary.write_bytes(b"old summary\n")
        original_summary = self.summary.read_bytes()
        real_replace = os.replace
        replace_count = 0

        def fail_summary_replace(source: str, destination: Path) -> None:
            nonlocal replace_count
            replace_count += 1
            if replace_count == 3:
                raise OSError("injected summary commit failure")
            real_replace(source, destination)

        with mock.patch.object(
            qa_module.os, "replace", side_effect=fail_summary_replace
        ):
            with self.assertRaisesRegex(QaError, "code=OUTPUT_WRITE"):
                self.build()
        self.assertNotEqual(self.metrics.read_bytes(), b"old metrics\n")
        self.assertNotEqual(self.queue.read_bytes(), b"old queue\n")
        self.assertEqual(self.summary.read_bytes(), original_summary)

    def test_semantic_validator_rejects_impossible_review_states(self) -> None:
        self.build()
        metrics, queue, summary = self.load_outputs()
        validate_qa_semantics(metrics, queue, summary=summary)

        cases: list[tuple[str, list[dict], list[dict]]] = []

        p1_long_only = copy.deepcopy(metrics)
        p1_long_only[0]["review"] = {
            "priority_class": 1,
            "reasons": ["long_leading_silence"],
            "auto_drop_eligible": False,
        }
        cases.append(("p1_long_only", p1_long_only, queue))

        null_with_reason = copy.deepcopy(metrics)
        null_with_reason[0]["review"] = {
            "priority_class": None,
            "reasons": ["long_leading_silence"],
            "auto_drop_eligible": False,
        }
        cases.append(("null_with_reason", null_with_reason, queue))

        impossible_count = copy.deepcopy(metrics)
        impossible_count[0]["text_metrics"]["consensus"][
            "shortfall_source_count"
        ] = 999
        cases.append(("impossible_count", impossible_count, queue))

        wrong_family = copy.deepcopy(metrics)
        wrong_family[0]["text_metrics"]["asr"]["aws_transcribe"][
            "family"
        ] = "whisper"
        cases.append(("wrong_family", wrong_family, queue))

        mismatched_identity = copy.deepcopy(metrics)
        mismatched_identity[0]["utterance_id"] = "f" * 32
        cases.append(("mismatched_identity", mismatched_identity, queue))

        duplicate_identity = copy.deepcopy(metrics)
        duplicate_identity[1]["utterance_id"] = duplicate_identity[0][
            "utterance_id"
        ]
        cases.append(("duplicate_identity", duplicate_identity, queue))

        p4_cross_family = copy.deepcopy(queue)
        p4_cross_family[0]["priority_class"] = 4
        p4_cross_family[0]["reasons"] = ["cross_family_text_shortfall"]
        p4_cross_family[0]["evidence"]["shortfall_source_count"] = 0
        p4_cross_family[0]["evidence"]["cross_family_shortfall"] = False
        cases.append(("p4_cross_family", metrics, p4_cross_family))

        for name, candidate_metrics, candidate_queue in cases:
            with self.subTest(name=name):
                with self.assertRaisesRegex(
                    QaError, "code=INVALID_QA_SEMANTICS"
                ):
                    validate_qa_semantics(candidate_metrics, candidate_queue)

    def test_tampered_source_summary_does_not_replace_existing_output(self) -> None:
        self.metrics.parent.mkdir(parents=True)
        self.metrics.write_bytes(b"previous\n")
        summary = json.loads(self.source_summary.read_text("utf-8"))
        summary["manifest"]["sha256"] = "0" * 64
        self.source_summary.write_text(json.dumps(summary), encoding="utf-8")
        with self.assertRaisesRegex(QaError, "code=SOURCE_FINGERPRINT"):
            self.build()
        self.assertEqual(self.metrics.read_bytes(), b"previous\n")

    def test_output_outside_private_is_rejected_without_override(self) -> None:
        with self.assertRaisesRegex(QaError, "code=OUTPUT_PATH"):
            build_qa(
                archive_path=self.archive,
                source_manifest_path=self.manifest,
                source_summary_path=self.source_summary,
                metrics_output_path=self.root / "metrics.jsonl",
                queue_output_path=self.root / "queue.jsonl",
            )


if __name__ == "__main__":
    unittest.main()
