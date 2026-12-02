from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import unittest

from jsonschema import Draft202012Validator

from m1_voice_tts.data.derive import SCHEMA_VERSION, SUMMARY_SCHEMA_VERSION


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class T02SchemaContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.record_schema: dict[str, Any] = json.loads(
            (
                REPOSITORY_ROOT
                / "schemas"
                / "t02-audio-derivatives-v1.schema.json"
            ).read_text("utf-8")
        )
        cls.summary_schema: dict[str, Any] = json.loads(
            (
                REPOSITORY_ROOT
                / "schemas"
                / "t02-audio-derivatives-summary-v1.schema.json"
            ).read_text("utf-8")
        )
        Draft202012Validator.check_schema(cls.record_schema)
        Draft202012Validator.check_schema(cls.summary_schema)

    def test_schema_versions_and_private_shape_are_pinned(self) -> None:
        self.assertEqual(
            self.record_schema["properties"]["schema_version"]["const"],
            SCHEMA_VERSION,
        )
        self.assertEqual(
            self.summary_schema["properties"]["schema_version"]["const"],
            SUMMARY_SCHEMA_VERSION,
        )
        self.assertFalse(self.record_schema["additionalProperties"])
        self.assertFalse(self.summary_schema["additionalProperties"])
        serialized = json.dumps(
            [self.record_schema, self.summary_schema], sort_keys=True
        )
        self.assertNotIn("ground_truth", serialized)
        self.assertNotIn("transcript", serialized)
        self.assertNotIn("absolute_path", serialized)
        toolchain = self.summary_schema["$defs"]["recipe"]["properties"]["toolchain"]
        self.assertIn("binary_sha256", toolchain["required"])
        self.assertIn("version_output_sha256", toolchain["required"])
        recipe = self.summary_schema["$defs"]["recipe"]
        self.assertIn("builder", recipe["required"])
        builder = self.summary_schema["$defs"]["builder"]
        self.assertEqual(
            builder["properties"]["builder_contract_version"]["const"],
            "t02-audio-builder.v2",
        )
        profile_total = self.summary_schema["$defs"]["profile_total"]
        self.assertIn("inventory_sha256", profile_total["required"])


if __name__ == "__main__":
    unittest.main()
