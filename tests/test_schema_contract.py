from __future__ import annotations

import copy
import json
from pathlib import Path
import re
from typing import Any
import unittest

from m1_voice_tts.data.ingest import SCHEMA_VERSION


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPOSITORY_ROOT / "schemas" / "t01-source-manifest-v1.schema.json"


class SourceManifestSchemaTests(unittest.TestCase):
    def load_schema(self) -> dict[str, Any]:
        with SCHEMA_PATH.open("r", encoding="utf-8") as handle:
            schema = json.load(handle)
        self.assertIsInstance(schema, dict)
        return schema

    def assert_required_structure(
        self,
        schema: dict[str, Any],
        instance: Any,
        *,
        path: str = "$",
    ) -> None:
        """Check the schema's required object shape without a JSON Schema dependency."""

        expected_type = schema.get("type")
        if expected_type == "object":
            self.assertIsInstance(instance, dict, path)
            required = schema.get("required", [])
            self.assertTrue(set(required).issubset(instance), path)

            properties = schema.get("properties", {})
            pattern_properties = schema.get("patternProperties", {})
            for key, value in instance.items():
                child_schema = properties.get(key)
                if child_schema is None:
                    for pattern, candidate in pattern_properties.items():
                        if re.search(pattern, key):
                            child_schema = candidate
                            break
                if child_schema is not None:
                    self.assert_required_structure(
                        child_schema,
                        value,
                        path=f"{path}.{key}",
                    )
                elif schema.get("additionalProperties") is False:
                    self.fail(f"{path}.{key} is not allowed by the schema")
        elif expected_type == "string":
            self.assertIsInstance(instance, str, path)
        elif expected_type == "integer":
            self.assertIsInstance(instance, int, path)
            self.assertNotIsInstance(instance, bool, path)
        elif expected_type == "number":
            self.assertIsInstance(instance, (int, float), path)
            self.assertNotIsInstance(instance, bool, path)
        elif expected_type == "boolean":
            self.assertIsInstance(instance, bool, path)

        if "const" in schema:
            self.assertEqual(instance, schema["const"], path)

    def example_record(self) -> dict[str, Any]:
        utterance_id = "0" * 32
        return {
            "schema_version": SCHEMA_VERSION,
            "dataset_id": "custom",
            "file_name": f"{utterance_id}.wav",
            "utterance_id": utterance_id,
            "audio": {
                "byte_size": 108,
                "sha256": "1" * 64,
                "sample_rate_hz": 44_100,
                "channels": 2,
                "sample_width_bits": 16,
                "frame_count": 16,
                "dual_mono": True,
            },
            "text": {
                "ground_truth": "스키마 확인 문장입니다.",
                "raw_char_count": 12,
            },
            "asr": {
                "whisper_large": {
                    "transcript": "스키마 확인 문장입니다.",
                    "legacy_cer": 0.0,
                }
            },
        }

    def test_schema_is_parseable_and_matches_runtime_version(self) -> None:
        schema = self.load_schema()

        self.assertEqual(
            schema["$schema"],
            "https://json-schema.org/draft/2020-12/schema",
        )
        self.assertEqual(
            schema["properties"]["schema_version"]["const"],
            SCHEMA_VERSION,
        )
        fixed_asr_contract = schema["allOf"][0]["then"]["properties"]["asr"]
        self.assertEqual(
            set(fixed_asr_contract["required"]),
            {
                "aws_transcribe",
                "whisper_base",
                "whisper_medium",
                "whisper_large",
            },
        )
        self.assertEqual(fixed_asr_contract["minProperties"], 4)
        self.assertEqual(fixed_asr_contract["maxProperties"], 4)
        fixed_audio_contract = schema["allOf"][0]["then"]["properties"]["audio"][
            "properties"
        ]
        self.assertEqual(fixed_audio_contract["sample_rate_hz"]["const"], 44_100)
        self.assertEqual(fixed_audio_contract["channels"]["const"], 2)
        self.assertEqual(fixed_audio_contract["sample_width_bits"]["const"], 16)
        self.assertIs(fixed_audio_contract["dual_mono"]["const"], True)

    def test_example_record_has_every_required_nested_field(self) -> None:
        self.assert_required_structure(self.load_schema(), self.example_record())

    def test_missing_required_nested_field_is_detected(self) -> None:
        broken_record = copy.deepcopy(self.example_record())
        del broken_record["audio"]["frame_count"]

        with self.assertRaises(AssertionError):
            self.assert_required_structure(self.load_schema(), broken_record)


if __name__ == "__main__":
    unittest.main()
