from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any
import unittest

from jsonschema import Draft202012Validator

from m1_voice_tts.data.qa import (
    METRICS_SCHEMA_VERSION,
    QUEUE_SCHEMA_VERSION,
    SUMMARY_SCHEMA_VERSION,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class T03SchemaContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.metrics_schema: dict[str, Any] = json.loads(
            (
                REPOSITORY_ROOT / "schemas" / "t03-qa-metrics-v1.schema.json"
            ).read_text("utf-8")
        )
        cls.queue_schema: dict[str, Any] = json.loads(
            (
                REPOSITORY_ROOT / "schemas" / "t03-review-queue-v1.schema.json"
            ).read_text("utf-8")
        )
        cls.summary_schema: dict[str, Any] = json.loads(
            (
                REPOSITORY_ROOT / "schemas" / "t03-qa-summary-v1.schema.json"
            ).read_text("utf-8")
        )
        Draft202012Validator.check_schema(cls.metrics_schema)
        Draft202012Validator.check_schema(cls.queue_schema)
        Draft202012Validator.check_schema(cls.summary_schema)

    def test_schema_versions_and_private_safety_contract_are_pinned(self) -> None:
        contracts = (
            (self.metrics_schema, METRICS_SCHEMA_VERSION),
            (self.queue_schema, QUEUE_SCHEMA_VERSION),
            (self.summary_schema, SUMMARY_SCHEMA_VERSION),
        )
        for schema, version in contracts:
            with self.subTest(version=version):
                self.assertEqual(
                    schema["$schema"],
                    "https://json-schema.org/draft/2020-12/schema",
                )
                self.assertFalse(schema["additionalProperties"])
                self.assertEqual(schema["properties"]["schema_version"]["const"], version)
                self.assertNotIn("ground_truth", schema["properties"])
                self.assertNotIn("transcript", schema["properties"])
                serialized = json.dumps(schema, sort_keys=True)
                if version == SUMMARY_SCHEMA_VERSION:
                    self.assertIn('"auto_drop"', serialized)
                else:
                    self.assertIn("auto_drop_eligible", serialized)

    def test_nested_metric_objects_are_closed_and_priority_is_bounded(self) -> None:
        text_metrics = self.metrics_schema["properties"]["text_metrics"]
        asr_value = text_metrics["properties"]["asr"]["additionalProperties"]
        consensus = text_metrics["properties"]["consensus"]
        self.assertFalse(asr_value["additionalProperties"])
        self.assertFalse(
            asr_value["properties"]["alignment"]["additionalProperties"]
        )
        self.assertFalse(consensus["additionalProperties"])
        priority = self.metrics_schema["properties"]["review"]["properties"][
            "priority_class"
        ]
        self.assertEqual(priority["minimum"], 1)
        self.assertEqual(priority["maximum"], 4)

    def test_metrics_schema_accepts_runtime_shape_and_rejects_nested_junk(self) -> None:
        metric = {
            "schema_version": METRICS_SCHEMA_VERSION,
            "dataset_id": "fixture",
            "file_name": f"{'0' * 32}.wav",
            "utterance_id": "0" * 32,
            "text_metrics": {
                "normalization": "NFKC_casefold_keep_alnum_v1",
                "ground_truth_normalized_char_count": 4,
                "asr": {
                    "whisper_large": {
                        "family": "whisper",
                        "normalized_char_count": 4,
                        "char_count_delta": 0,
                        "shortfall_basis_points": 0,
                        "passes_shortfall_gate": False,
                        "digit_presence_mismatch": False,
                        "alignment": {
                            "matched_char_count": 4,
                            "match_coverage_basis_points": 10000,
                            "strict_prefix_match_char_count": 4,
                            "strict_suffix_match_char_count": 4,
                            "aligned_prefix_omission_char_count": 0,
                            "aligned_suffix_omission_char_count": 0,
                        },
                    }
                },
                "consensus": {
                    "shortfall_source_count": 0,
                    "shortfall_sources": [],
                    "cross_family_shortfall": False,
                    "prefix_omission_source_count": 0,
                    "prefix_omission_sources": [],
                    "cross_family_prefix_omission": False,
                    "suffix_omission_source_count": 0,
                    "suffix_omission_sources": [],
                    "cross_family_suffix_omission": False,
                    "digit_presence_mismatch_source_count": 0,
                    "digit_presence_mismatch_sources": [],
                },
            },
            "audio_metrics": {
                "sample_rate_hz": 44100,
                "frame_count": 44100,
                "duration_ms": 1000,
                "energy_boundary": {
                    "frame_ms": 10,
                    "threshold_millidbfs": -40000,
                    "leading_silence_ms": 0,
                    "trailing_silence_ms": 0,
                },
                "level": {
                    "metric": "unweighted_pcm_rms_proxy",
                    "rms_millidbfs": -12000,
                    "peak_millidbfs": -3000,
                },
                "clipping": {
                    "exact_full_scale_sample_count": 0,
                    "near_full_scale_abs_threshold": 32736,
                    "near_full_scale_sample_count": 0,
                    "near_full_scale_ratio_ppm": 0,
                    "near_full_scale_max_run_samples": 0,
                },
            },
            "duration_model": {"residual_ms": 0, "robust_z_milli": 0},
            "review": {
                "priority_class": None,
                "reasons": [],
                "auto_drop_eligible": False,
            },
        }
        template = metric["text_metrics"]["asr"]["whisper_large"]
        metric["text_metrics"]["asr"] = {
            "aws_transcribe": {
                **copy.deepcopy(template),
                "family": "aws",
            },
            "whisper_base": copy.deepcopy(template),
            "whisper_medium": copy.deepcopy(template),
            "whisper_large": copy.deepcopy(template),
        }
        validator = Draft202012Validator(self.metrics_schema)
        self.assertFalse(list(validator.iter_errors(metric)))

        junk_alignment = copy.deepcopy(metric)
        junk_alignment["text_metrics"]["asr"]["whisper_large"]["alignment"][
            "unexpected"
        ] = 1
        self.assertTrue(list(validator.iter_errors(junk_alignment)))

        junk_consensus = copy.deepcopy(metric)
        junk_consensus["text_metrics"]["consensus"]["unexpected"] = False
        self.assertTrue(list(validator.iter_errors(junk_consensus)))

        bad_priority = copy.deepcopy(metric)
        bad_priority["review"]["priority_class"] = 5
        self.assertTrue(list(validator.iter_errors(bad_priority)))

        p1_long_only = copy.deepcopy(metric)
        p1_long_only["review"] = {
            "priority_class": 1,
            "reasons": ["long_leading_silence"],
            "auto_drop_eligible": False,
        }
        self.assertTrue(list(validator.iter_errors(p1_long_only)))

        null_with_reason = copy.deepcopy(metric)
        null_with_reason["review"]["reasons"] = ["long_leading_silence"]
        self.assertTrue(list(validator.iter_errors(null_with_reason)))

        impossible_count = copy.deepcopy(metric)
        impossible_count["text_metrics"]["consensus"][
            "shortfall_source_count"
        ] = 999
        self.assertTrue(list(validator.iter_errors(impossible_count)))

        wrong_family = copy.deepcopy(metric)
        wrong_family["text_metrics"]["asr"]["aws_transcribe"][
            "family"
        ] = "whisper"
        self.assertTrue(list(validator.iter_errors(wrong_family)))

    def test_queue_schema_requires_strength_evidence(self) -> None:
        required = set(
            self.queue_schema["properties"]["evidence"]["required"]
        )
        self.assertTrue(
            {
                "cross_family_prefix_omission",
                "cross_family_suffix_omission",
                "digit_presence_mismatch_source_count",
            }.issubset(required)
        )

    def test_queue_schema_rejects_impossible_priority_evidence(self) -> None:
        queue_record = {
            "schema_version": QUEUE_SCHEMA_VERSION,
            "dataset_id": "fixture",
            "file_name": f"{'0' * 32}.wav",
            "utterance_id": "0" * 32,
            "priority_class": 3,
            "reasons": ["long_leading_silence"],
            "evidence": {
                "shortfall_source_count": 0,
                "cross_family_shortfall": False,
                "prefix_omission_source_count": 0,
                "cross_family_prefix_omission": False,
                "suffix_omission_source_count": 0,
                "cross_family_suffix_omission": False,
                "digit_presence_mismatch_source_count": 0,
                "leading_silence_ms": 260,
                "trailing_silence_ms": 0,
                "duration_robust_z_milli": 0,
                "rms_millidbfs": -12000,
                "near_full_scale_ratio_ppm": 0,
            },
            "auto_drop_eligible": False,
        }
        validator = Draft202012Validator(self.queue_schema)
        self.assertFalse(list(validator.iter_errors(queue_record)))

        p4_cross_family = copy.deepcopy(queue_record)
        p4_cross_family["priority_class"] = 4
        p4_cross_family["reasons"] = ["cross_family_text_shortfall"]
        p4_cross_family["evidence"]["leading_silence_ms"] = 0
        self.assertTrue(list(validator.iter_errors(p4_cross_family)))

        p1_long_only = copy.deepcopy(queue_record)
        p1_long_only["priority_class"] = 1
        self.assertTrue(list(validator.iter_errors(p1_long_only)))

        impossible_count = copy.deepcopy(queue_record)
        impossible_count["evidence"]["shortfall_source_count"] = 999
        self.assertTrue(list(validator.iter_errors(impossible_count)))

    def test_summary_schema_pins_policy_and_capabilities(self) -> None:
        summary = {
            "schema_version": SUMMARY_SCHEMA_VERSION,
            "dataset_id": "fixture",
            "record_count": 2,
            "queue_record_count": 1,
            "source": {
                "manifest_byte_size": 10,
                "manifest_sha256": "1" * 64,
                "archive_byte_size": 20,
                "archive_sha256": "2" * 64,
            },
            "capabilities": {
                "energy_boundary": True,
                "rms_level_proxy": True,
                "vad": False,
                "forced_alignment": False,
            },
            "policy": {
                "normalization": "NFKC_casefold_keep_alnum_v1",
                "shortfall_min_chars": 2,
                "shortfall_min_basis_points": 1000,
                "boundary_min_missing_chars": 2,
                "energy_silence_frame_ms": 10,
                "energy_silence_threshold_millidbfs": -40000,
                "long_silence_strictly_greater_than_ms": 250,
                "duration_outlier_abs_z_milli_strictly_greater_than": 3500,
                "strong_same_family_boundary_source_count": 3,
                "priority_policy": "evidence_strength_v2",
                "queue_ranking": (
                    "priority_then_max_consensus_then_total_consensus_then_"
                    "family_diversity_v1"
                ),
                "auto_drop": False,
            },
            "policy_sha256": "3" * 64,
            "duration_model": {
                "method": (
                    "ols_duration_ms_by_normalized_char_count_with_scaled_mad_v1"
                ),
                "intercept_ms": 0.0,
                "slope_ms_per_char": 1.0,
                "median_residual_ms": 0.0,
                "scaled_mad_ms": 1.0,
            },
            "reason_counts": {"long_leading_silence": 1},
            "priority_counts": {"3": 1},
            "metrics": {"byte_size": 10, "sha256": "4" * 64},
            "review_queue": {"byte_size": 10, "sha256": "5" * 64},
        }
        validator = Draft202012Validator(self.summary_schema)
        self.assertFalse(list(validator.iter_errors(summary)))

        vad_enabled = copy.deepcopy(summary)
        vad_enabled["capabilities"]["vad"] = True
        self.assertTrue(list(validator.iter_errors(vad_enabled)))

        auto_drop = copy.deepcopy(summary)
        auto_drop["policy"]["auto_drop"] = True
        self.assertTrue(list(validator.iter_errors(auto_drop)))

        bad_priority = copy.deepcopy(summary)
        bad_priority["priority_counts"] = {"5": 1}
        self.assertTrue(list(validator.iter_errors(bad_priority)))


if __name__ == "__main__":
    unittest.main()
