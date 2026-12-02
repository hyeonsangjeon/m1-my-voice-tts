from __future__ import annotations

import copy
import json
from pathlib import Path
import re
from typing import Any
import unittest

from jsonschema import Draft202012Validator
from referencing import Registry, Resource


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPOSITORY_ROOT / "schemas" / "t07-synthesis-artifact-v1.schema.json"
CATALOG_SCHEMA_PATH = REPOSITORY_ROOT / "schemas" / "t07-player-catalog-v1.schema.json"
FIXTURE_PATH = (
    REPOSITORY_ROOT / "fixtures" / "public" / "t07-player-catalog.public.json"
)


class SynthesisArtifactSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema: dict[str, Any] = json.loads(SCHEMA_PATH.read_text("utf-8"))
        cls.catalog_schema: dict[str, Any] = json.loads(
            CATALOG_SCHEMA_PATH.read_text("utf-8")
        )
        cls.catalog: dict[str, Any] = json.loads(FIXTURE_PATH.read_text("utf-8"))
        Draft202012Validator.check_schema(cls.schema)
        Draft202012Validator.check_schema(cls.catalog_schema)
        cls.validator = Draft202012Validator(cls.schema)
        registry = Registry().with_resource(
            cls.schema["$id"], Resource.from_contents(cls.schema)
        )
        cls.catalog_validator = Draft202012Validator(
            cls.catalog_schema,
            registry=registry,
        )

    def test_public_fixture_has_three_comparable_items(self) -> None:
        self.assertEqual(self.catalog["schema_version"], "t07-player-catalog.v1")
        self.catalog_validator.validate(self.catalog)
        artifacts = self.catalog["artifacts"]
        self.assertEqual(len(artifacts), 6)

        grouped: dict[str, set[str]] = {}
        for artifact in artifacts:
            self.validator.validate(artifact)
            grouped.setdefault(artifact["evaluation_item_id"], set()).add(
                artifact["variant"]
            )

        self.assertEqual(len(grouped), 3)
        self.assertTrue(
            all(variants == {"zero_shot", "fine_tuned"} for variants in grouped.values())
        )

    def test_fixture_ids_and_audio_links_are_safe(self) -> None:
        artifact_ids: set[str] = set()
        generated_object_ids: set[str] = set()

        for artifact in self.catalog["artifacts"]:
            artifact_ids.add(artifact["artifact_id"])
            generated_id = artifact["generated_audio"]["object_id"]
            generated_object_ids.add(generated_id)
            self.assertNotEqual(
                generated_id,
                artifact["reference"]["audio"]["object_id"],
            )
            generated_playback = dict(artifact["playback_audio"])
            generated_playback.pop("source_audio_sha256")
            self.assertEqual(generated_playback, artifact["generated_audio"])
            reference_playback = dict(artifact["reference"]["playback_audio"])
            reference_playback.pop("source_audio_sha256")
            self.assertEqual(reference_playback, artifact["reference"]["audio"])
            self.assertEqual(
                artifact["playback_audio"]["source_audio_sha256"],
                artifact["generated_audio"]["sha256"],
            )
            self.assertEqual(
                artifact["reference"]["playback_audio"]["source_audio_sha256"],
                artifact["reference"]["audio"]["sha256"],
            )
            self.assertRegex(
                artifact["metrics"]["metric_profile_sha256"],
                r"^[0-9a-f]{64}$",
            )

        self.assertEqual(len(artifact_ids), len(self.catalog["artifacts"]))
        self.assertEqual(len(generated_object_ids), len(self.catalog["artifacts"]))

    def test_fixture_uses_only_the_approved_synthetic_evaluation_corpus(self) -> None:
        approved = {
            "ko-0128": "기술은 사람의 목소리를 더 멀리 전할 수 있어요.",
            "ko-1042": "따뜻한 목소리는 마음을 움직입니다.",
            "en-0001": "Technology can carry our voice further.",
        }
        observed = {
            artifact["sample_id"]: artifact["text"]["content"]
            for artifact in self.catalog["artifacts"]
        }
        self.assertEqual(observed, approved)

    def test_duration_is_consistent_with_decoded_frames(self) -> None:
        for artifact in self.catalog["artifacts"]:
            for audio in (
                artifact["reference"]["audio"],
                artifact["reference"]["playback_audio"],
                artifact["generated_audio"],
                artifact["playback_audio"],
            ):
                expected_ms = (
                    audio["frame_count"] * 1000 + audio["sample_rate_hz"] // 2
                ) // audio["sample_rate_hz"]
                self.assertEqual(audio["duration_ms"], expected_ms)

    def test_fixture_contains_no_storage_location_or_credentials(self) -> None:
        forbidden_key = re.compile(
            r"(^|_)(url|uri|path|bucket|container|account|hostname|sas|token|secret|key)($|_)",
            re.IGNORECASE,
        )
        forbidden_value = re.compile(
            r"(?:https?://|[A-Za-z]:\\|/(?:Users|home|mnt|data)/|[?&](?:sig|token)=)",
            re.IGNORECASE,
        )

        def visit(value: Any) -> None:
            if isinstance(value, dict):
                for key, child in value.items():
                    self.assertIsNone(forbidden_key.search(key), key)
                    visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)
            elif isinstance(value, str):
                self.assertIsNone(forbidden_value.search(value), value)

        visit(self.catalog)

    def test_language_specific_metric_contract_is_fail_closed(self) -> None:
        korean = copy.deepcopy(self.catalog["artifacts"][0])
        korean["metrics"]["wer"] = 0.1
        errors = list(self.validator.iter_errors(korean))
        self.assertTrue(errors)

        english = copy.deepcopy(self.catalog["artifacts"][-1])
        english["metrics"]["cer"] = 0.1
        errors = list(self.validator.iter_errors(english))
        self.assertTrue(errors)

    def test_unknown_location_field_is_rejected(self) -> None:
        broken = copy.deepcopy(self.catalog["artifacts"][0])
        broken["generated_audio"]["storage_url"] = "https://example.invalid/private"
        errors = list(self.validator.iter_errors(broken))
        self.assertTrue(errors)

    def test_codec_and_container_must_match(self) -> None:
        broken = copy.deepcopy(self.catalog["artifacts"][0])
        broken["generated_audio"]["codec"] = "pcm_s16le"
        broken["generated_audio"]["sample_width_bits"] = 16
        errors = list(self.validator.iter_errors(broken))
        self.assertTrue(errors)

    def test_sample_id_prefix_must_match_language(self) -> None:
        cases = (
            (0, "en-0128"),
            (-1, "ko-0001"),
        )
        for artifact_index, wrong_sample_id in cases:
            with self.subTest(sample_id=wrong_sample_id):
                broken = copy.deepcopy(self.catalog["artifacts"][artifact_index])
                broken["sample_id"] = wrong_sample_id
                self.assertTrue(list(self.validator.iter_errors(broken)))

    def test_variant_must_match_checkpoint_kind(self) -> None:
        cases = (
            (0, "lora"),
            (1, "base"),
        )
        for artifact_index, wrong_kind in cases:
            with self.subTest(checkpoint_kind=wrong_kind):
                broken = copy.deepcopy(self.catalog["artifacts"][artifact_index])
                broken["checkpoint"]["kind"] = wrong_kind
                self.assertTrue(list(self.validator.iter_errors(broken)))

    def test_display_names_reject_urls_and_paths(self) -> None:
        cases = (
            (("model", "display_name"), "https://example.invalid/model"),
            (("model", "display_name"), "HTTPS://example.invalid/model"),
            (("checkpoint", "display_name"), "private/checkpoint"),
        )
        for path, unsafe_name in cases:
            with self.subTest(path=path, display_name=unsafe_name):
                broken = copy.deepcopy(self.catalog["artifacts"][0])
                broken[path[0]][path[1]] = unsafe_name
                self.assertTrue(list(self.validator.iter_errors(broken)))

    def test_playback_audio_is_required_and_browser_safe(self) -> None:
        missing_top_level = copy.deepcopy(self.catalog["artifacts"][0])
        del missing_top_level["playback_audio"]
        self.assertTrue(list(self.validator.iter_errors(missing_top_level)))

        missing_reference = copy.deepcopy(self.catalog["artifacts"][0])
        del missing_reference["reference"]["playback_audio"]
        self.assertTrue(list(self.validator.iter_errors(missing_reference)))

        missing_source = copy.deepcopy(self.catalog["artifacts"][0])
        del missing_source["playback_audio"]["source_audio_sha256"]
        self.assertTrue(list(self.validator.iter_errors(missing_source)))

        cases = (
            (("playback_audio",), "sample_rate_hz", 24000),
            (("playback_audio",), "channels", 2),
            (("reference", "playback_audio"), "media_type", "audio/wav"),
            (("reference", "playback_audio"), "sample_width_bits", 16),
        )
        for path, field, invalid_value in cases:
            with self.subTest(path=path, field=field, value=invalid_value):
                broken = copy.deepcopy(self.catalog["artifacts"][0])
                playback = broken[path[0]]
                if len(path) == 2:
                    playback = playback[path[1]]
                playback[field] = invalid_value
                self.assertTrue(list(self.validator.iter_errors(broken)))

    def test_metric_profile_digest_is_required_and_sha256(self) -> None:
        missing = copy.deepcopy(self.catalog["artifacts"][0])
        del missing["metrics"]["metric_profile_sha256"]
        self.assertTrue(list(self.validator.iter_errors(missing)))

        malformed = copy.deepcopy(self.catalog["artifacts"][0])
        malformed["metrics"]["metric_profile_sha256"] = "c" * 63
        self.assertTrue(list(self.validator.iter_errors(malformed)))


if __name__ == "__main__":
    unittest.main()
