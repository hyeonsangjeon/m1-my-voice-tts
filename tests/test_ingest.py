from __future__ import annotations

import contextlib
import csv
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

import m1_voice_tts.data.ingest as ingest_module
from m1_voice_tts.data.ingest import (
    AsrInput,
    IngestError,
    NLP_VOICE_3922_PROFILE,
    SCHEMA_VERSION,
    SourceProfile,
    build_manifest,
    main,
)


ID_A = f"{'0' * 32}.wav"
ID_B = f"{'1' * 32}.wav"


def make_wav(
    *,
    frames: int = 16,
    sample_rate_hz: int = 44_100,
    channels: int = 2,
    sample_width_bytes: int = 2,
    dual_mono: bool = True,
) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width_bytes)
        wav_file.setframerate(sample_rate_hz)
        sample = b"\x01\x00" if sample_width_bytes == 2 else b"\x01"
        other_sample = b"\x02\x00" if sample_width_bytes == 2 else b"\x02"
        if channels == 2:
            frame = sample + (sample if dual_mono else other_sample)
        else:
            frame = sample * channels
        wav_file.writeframes(frame * frames)
    return output.getvalue()


class ManifestBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory(
            prefix="CANARY_USER_SECRET_"
        )
        self.root = Path(self.temporary_directory.name)
        self.metadata = self.root / "metadata.csv"
        self.asr = self.root / "asr.csv"
        self.archive = self.root / "audio.tar"
        self.output = self.root / "private" / "manifest.jsonl"
        self.summary = self.root / "private" / "manifest.meta.json"
        self.rows = [
            (ID_A, '  합성용, "예시" 문장입니다.  '),
            (ID_B, "두 번째 문장입니다."),
        ]

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def write_metadata(
        self,
        rows: list[tuple[str, str]] | None = None,
        *,
        lengths: dict[str, str] | None = None,
        extra_column: bool = False,
    ) -> None:
        selected_rows = rows if rows is not None else self.rows
        fieldnames = ["", "file_name", "ground_truth", "word_lenth"]
        if extra_column:
            fieldnames.append("unexpected")
        with self.metadata.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for index, (file_name, text) in enumerate(selected_rows):
                row = {
                    "": index,
                    "file_name": file_name,
                    "ground_truth": text,
                    "word_lenth": (lengths or {}).get(file_name, str(len(text))),
                }
                if extra_column:
                    row["unexpected"] = "not allowed"
                writer.writerow(row)

    def write_asr(
        self,
        rows: list[tuple[str, str]] | None = None,
        *,
        transcripts: dict[str, str] | None = None,
        labels: dict[str, str] | None = None,
        cer: str = "0.0",
    ) -> None:
        selected_rows = rows if rows is not None else self.rows
        fieldnames = [
            "",
            "Unnamed: 0",
            "file_name",
            "ground_truth",
            "word_lenth",
            "transcribe_sentence",
            "cer",
        ]
        with self.asr.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for index, (file_name, text) in enumerate(selected_rows):
                label = (labels or {}).get(file_name, text)
                writer.writerow(
                    {
                        "": index,
                        "Unnamed: 0": index,
                        "file_name": file_name,
                        "ground_truth": label,
                        "word_lenth": len(text),
                        "transcribe_sentence": (transcripts or {}).get(
                            file_name, f"ASR {file_name[:-4]}"
                        ),
                        "cer": cer,
                    }
                )

    def write_archive(
        self,
        entries: list[tuple[str, bytes]] | None = None,
        *,
        symlink_name: str | None = None,
    ) -> None:
        selected_entries = entries or [
            (f"./{ID_A}", make_wav()),
            (f"./{ID_B}", make_wav(frames=24)),
        ]
        with tarfile.open(self.archive, "w") as archive:
            for name, payload in selected_entries:
                member = tarfile.TarInfo(name)
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
            if symlink_name is not None:
                member = tarfile.TarInfo(symlink_name)
                member.type = tarfile.SYMTYPE
                member.linkname = ID_A
                archive.addfile(member)

    def build(self, **overrides: object) -> dict[str, object]:
        arguments: dict[str, object] = {
            "archive_path": self.archive,
            "metadata_path": self.metadata,
            "asr_inputs": [AsrInput("aws_transcribe", self.asr)],
            "output_path": self.output,
            "summary_path": self.summary,
            "expected_count": len(self.rows),
        }
        arguments.update(overrides)
        return build_manifest(**arguments)  # type: ignore[arg-type]

    def prepare_valid_sources(self) -> None:
        self.write_metadata()
        self.write_asr()
        self.write_archive()

    def test_builds_deterministic_path_free_private_manifest(self) -> None:
        self.write_metadata(list(reversed(self.rows)))
        self.write_asr(self.rows)
        self.write_archive(
            [(f"./{ID_B}", make_wav(frames=24)), (f"./{ID_A}", make_wav())]
        )

        result = self.build()
        first_manifest = self.output.read_bytes()
        first_summary = self.summary.read_bytes()
        records = [json.loads(line) for line in first_manifest.splitlines()]

        self.assertEqual([record["file_name"] for record in records], [ID_A, ID_B])
        self.assertEqual(records[0]["schema_version"], SCHEMA_VERSION)
        self.assertEqual(records[0]["dataset_id"], "custom")
        self.assertEqual(records[0]["utterance_id"], ID_A[:-4])
        self.assertEqual(records[0]["text"]["ground_truth"], self.rows[0][1])
        self.assertEqual(records[0]["text"]["raw_char_count"], len(self.rows[0][1]))
        self.assertEqual(records[0]["audio"]["sample_rate_hz"], 44_100)
        self.assertEqual(records[0]["audio"]["channels"], 2)
        self.assertEqual(records[0]["audio"]["sample_width_bits"], 16)
        self.assertEqual(records[0]["audio"]["frame_count"], 16)
        self.assertTrue(records[0]["audio"]["dual_mono"])
        self.assertEqual(len(records[0]["audio"]["sha256"]), 64)
        self.assertEqual(records[0]["asr"]["aws_transcribe"]["legacy_cer"], 0.0)
        self.assertEqual(result["record_count"], 2)
        self.assertEqual(result["total_frame_count"], 40)
        self.assertEqual(
            result["manifest"]["sha256"], hashlib.sha256(first_manifest).hexdigest()
        )

        canary = str(self.root).encode()
        self.assertNotIn(canary, first_manifest)
        self.assertNotIn(canary, first_summary)
        self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.summary.stat().st_mode), 0o600)

        second_output = self.root / "second" / "manifest.jsonl"
        second_summary = self.root / "second" / "manifest.meta.json"
        self.build(output_path=second_output, summary_path=second_summary)
        self.assertEqual(first_manifest, second_output.read_bytes())
        self.assertEqual(first_summary, second_summary.read_bytes())

    def test_manifest_is_independent_of_csv_and_tar_order(self) -> None:
        self.write_metadata(self.rows)
        self.write_asr(self.rows)
        self.write_archive()
        self.build()
        expected = self.output.read_bytes()

        self.write_metadata(list(reversed(self.rows)))
        self.write_asr(list(reversed(self.rows)))
        self.write_archive([(ID_B, make_wav(frames=24)), (ID_A, make_wav())])
        alternate_output = self.root / "alternate" / "manifest.jsonl"
        self.build(
            output_path=alternate_output,
            summary_path=self.root / "alternate" / "manifest.meta.json",
        )
        self.assertEqual(expected, alternate_output.read_bytes())

    def test_missing_audio_fails_without_overwriting_existing_output(self) -> None:
        self.write_metadata()
        self.write_asr()
        self.write_archive([(f"./{ID_A}", make_wav())])
        self.output.parent.mkdir(parents=True)
        self.output.write_bytes(b"previous valid manifest\n")

        with self.assertRaisesRegex(IngestError, "code=KEYSET_MISMATCH"):
            self.build()

        self.assertEqual(self.output.read_bytes(), b"previous valid manifest\n")
        self.assertFalse(self.summary.exists())

    def test_duplicate_metadata_id_is_rejected(self) -> None:
        duplicate_rows = [self.rows[0], self.rows[0]]
        self.write_metadata(duplicate_rows)
        self.write_asr()
        self.write_archive()

        with self.assertRaisesRegex(IngestError, "code=DUPLICATE_ID"):
            self.build()

    def test_duplicate_asr_id_is_rejected(self) -> None:
        self.write_metadata()
        self.write_asr([self.rows[0], self.rows[0]])
        self.write_archive()

        with self.assertRaisesRegex(IngestError, "code=DUPLICATE_ID"):
            self.build()

    def test_raw_text_length_conflict_is_rejected(self) -> None:
        self.write_metadata(lengths={ID_A: "1"})
        self.write_asr()
        self.write_archive()

        with self.assertRaisesRegex(IngestError, "code=LENGTH_CONFLICT"):
            self.build()

    def test_asr_missing_id_is_rejected(self) -> None:
        self.write_metadata()
        self.write_asr([self.rows[0]])
        self.write_archive()

        with self.assertRaisesRegex(IngestError, "code=KEYSET_MISMATCH"):
            self.build()

    def test_extra_audio_is_rejected(self) -> None:
        self.write_metadata([self.rows[0]])
        self.write_asr([self.rows[0]])
        self.write_archive()

        with self.assertRaisesRegex(IngestError, "code=KEYSET_MISMATCH"):
            self.build(expected_count=1)

    def test_expected_count_detects_coordinated_omission(self) -> None:
        self.write_metadata([self.rows[0]])
        self.write_asr([self.rows[0]])
        self.write_archive([(ID_A, make_wav())])

        with self.assertRaisesRegex(IngestError, "code=EXPECTED_COUNT"):
            self.build(expected_count=2)

    def test_asr_label_conflict_is_rejected(self) -> None:
        self.write_metadata()
        self.write_asr(labels={ID_A: "다른 정답"})
        self.write_archive()

        with self.assertRaisesRegex(IngestError, "code=LABEL_CONFLICT"):
            self.build()

    def test_invalid_asr_values_are_rejected(self) -> None:
        for cer in ("nan", "inf", "-0.1", "1.1"):
            with self.subTest(cer=cer):
                self.write_metadata()
                self.write_asr(cer=cer)
                self.write_archive()
                with self.assertRaisesRegex(IngestError, "code=INVALID_CER"):
                    self.build()

        self.write_asr(transcripts={ID_A: "ER01"})
        with self.assertRaisesRegex(IngestError, "code=EMPTY_TRANSCRIPT"):
            self.build()

    def test_unknown_substantive_column_is_rejected(self) -> None:
        self.write_metadata(extra_column=True)
        self.write_asr()
        self.write_archive()

        with self.assertRaisesRegex(IngestError, "code=INVALID_COLUMNS"):
            self.build()

    def test_unsafe_tar_members_and_alias_duplicates_are_rejected(self) -> None:
        self.write_metadata([self.rows[0]])
        self.write_asr([self.rows[0]])

        cases = [
            [(f"../{ID_A}", make_wav())],
            [(f"nested/{ID_A}", make_wav())],
            [(f"./{ID_A}", make_wav()), (ID_A, make_wav())],
        ]
        for entries in cases:
            with self.subTest(entries=[name for name, _ in entries]):
                self.write_archive(entries)
                expected_code = (
                    "DUPLICATE_ID" if len(entries) == 2 else "UNSAFE_TAR_MEMBER"
                )
                with self.assertRaisesRegex(IngestError, f"code={expected_code}"):
                    self.build(expected_count=1)

        self.write_archive([], symlink_name=ID_A)
        with self.assertRaisesRegex(IngestError, "code=UNSAFE_TAR_MEMBER"):
            self.build(expected_count=1)

    def test_corrupt_wav_and_wrong_format_are_rejected(self) -> None:
        self.write_metadata([self.rows[0]])
        self.write_asr([self.rows[0]])

        self.write_archive([(ID_A, b"not a wav")])
        with self.assertRaisesRegex(IngestError, "code=INVALID_WAV"):
            self.build(expected_count=1)

        self.write_archive([(ID_A, make_wav(sample_rate_hz=16_000))])
        with self.assertRaisesRegex(IngestError, "code=INVALID_WAV_FORMAT"):
            self.build(expected_count=1)

        malformed_chunk = bytearray(make_wav())
        malformed_chunk[16:20] = (14).to_bytes(4, "little")
        self.write_archive([(ID_A, bytes(malformed_chunk))])
        with self.assertRaisesRegex(IngestError, "code=INVALID_WAV"):
            self.build(expected_count=1)

        self.write_archive([(ID_A, make_wav() + b"trailing garbage")])
        with self.assertRaisesRegex(IngestError, "code=INVALID_WAV"):
            self.build(expected_count=1)

    def test_dual_mono_member_size_and_total_frames_are_enforced(self) -> None:
        self.write_metadata([self.rows[0]])
        self.write_asr([self.rows[0]])

        self.write_archive([(ID_A, make_wav(dual_mono=False))])
        with self.assertRaisesRegex(IngestError, "code=INVALID_WAV_CHANNELS"):
            self.build(expected_count=1, expected_dual_mono=True)

        valid_wav = make_wav()
        self.write_archive([(ID_A, valid_wav)])
        with self.assertRaisesRegex(IngestError, "code=AUDIO_MEMBER_SIZE"):
            self.build(expected_count=1, max_audio_member_bytes=len(valid_wav) - 1)
        with self.assertRaisesRegex(IngestError, "code=EXPECTED_FRAMES"):
            self.build(expected_count=1, expected_total_frame_count=17)

    def test_known_profile_requires_exact_asr_source_set(self) -> None:
        self.prepare_valid_sources()
        with self.assertRaisesRegex(IngestError, "code=MISSING_SOURCE"):
            self.build(profile=NLP_VOICE_3922_PROFILE, expected_count=None)

    def test_known_profile_rejects_partial_fingerprint_override(self) -> None:
        self.prepare_valid_sources()
        inputs = [
            AsrInput("aws_transcribe", self.asr),
            AsrInput("whisper_base", self.asr),
            AsrInput("whisper_medium", self.asr),
            AsrInput("whisper_large", self.asr),
        ]
        with self.assertRaisesRegex(IngestError, "code=PROFILE_CONFLICT"):
            self.build(
                profile=NLP_VOICE_3922_PROFILE,
                expected_count=None,
                asr_inputs=inputs,
                expected_asr_sha256={"aws_transcribe": "0" * 64},
            )

    def test_known_dataset_id_cannot_bypass_pinned_profile(self) -> None:
        self.prepare_valid_sources()
        with self.assertRaisesRegex(IngestError, "code=PROFILE_REQUIRED"):
            self.build(dataset_id=NLP_VOICE_3922_PROFILE.dataset_id)

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            exit_code = main(
                [
                    "--profile",
                    "custom",
                    "--dataset-id",
                    NLP_VOICE_3922_PROFILE.dataset_id,
                    "--archive",
                    str(self.archive),
                    "--metadata",
                    str(self.metadata),
                    "--asr",
                    f"aws_transcribe={self.asr}",
                ]
            )
        self.assertEqual(exit_code, 2)
        self.assertIn("code=PROFILE_REQUIRED", stderr.getvalue())

    def test_forged_known_profile_cannot_bypass_canonical_invariants(self) -> None:
        self.prepare_valid_sources()
        forged_profile = SourceProfile(
            dataset_id=NLP_VOICE_3922_PROFILE.dataset_id,
            expected_count=2,
            archive_sha256=hashlib.sha256(self.archive.read_bytes()).hexdigest(),
            metadata_sha256=hashlib.sha256(self.metadata.read_bytes()).hexdigest(),
            asr_sha256={
                "aws_transcribe": hashlib.sha256(self.asr.read_bytes()).hexdigest()
            },
            sample_rate_hz=44_100,
            channels=2,
            sample_width_bits=16,
            total_frame_count=40,
            dual_mono=True,
        )
        with self.assertRaisesRegex(IngestError, "code=INVALID_PROFILE"):
            self.build(profile=forged_profile, expected_count=None)

    def test_output_paths_cannot_alias_or_overwrite_inputs(self) -> None:
        self.prepare_valid_sources()
        original_archive = self.archive.read_bytes()
        original_metadata = self.metadata.read_bytes()

        collision_cases = [
            {"output_path": self.archive},
            {"summary_path": self.metadata},
            {"output_path": self.root / "missing" / ".." / self.archive.name},
        ]
        for overrides in collision_cases:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(IngestError, "code=OUTPUT_PATH"):
                    self.build(**overrides)

        hardlink = self.root / "hardlink-output.jsonl"
        os.link(self.archive, hardlink)
        with self.assertRaisesRegex(IngestError, "code=OUTPUT_PATH"):
            self.build(output_path=hardlink)

        symlink = self.root / "symlink-output.jsonl"
        symlink.symlink_to(self.archive)
        with self.assertRaisesRegex(IngestError, "code=OUTPUT_PATH"):
            self.build(output_path=symlink)

        self.assertEqual(self.archive.read_bytes(), original_archive)
        self.assertEqual(self.metadata.read_bytes(), original_metadata)

    def test_summary_is_published_last_as_commit_marker(self) -> None:
        self.prepare_valid_sources()
        self.output.parent.mkdir(parents=True)
        self.output.write_bytes(b"old manifest\n")
        self.summary.write_bytes(b'{"manifest":{"sha256":"old"}}\n')
        original_summary = self.summary.read_bytes()
        real_replace = os.replace
        replace_calls = 0

        def fail_second_replace(source: str, destination: Path) -> None:
            nonlocal replace_calls
            replace_calls += 1
            if replace_calls == 2:
                raise OSError("injected summary commit failure")
            real_replace(source, destination)

        with mock.patch.object(ingest_module.os, "replace", fail_second_replace):
            with self.assertRaisesRegex(IngestError, "code=OUTPUT_WRITE"):
                self.build()

        self.assertNotEqual(self.output.read_bytes(), b"old manifest\n")
        self.assertEqual(self.summary.read_bytes(), original_summary)

    def test_post_parse_fingerprint_detects_changed_source(self) -> None:
        self.prepare_valid_sources()
        real_load_audio = ingest_module._load_audio

        def load_and_mutate(*args: object, **kwargs: object) -> object:
            records = real_load_audio(*args, **kwargs)  # type: ignore[arg-type]
            with self.metadata.open("a", encoding="utf-8") as handle:
                handle.write("changed after parse\n")
            return records

        with mock.patch.object(ingest_module, "_load_audio", load_and_mutate):
            with self.assertRaisesRegex(IngestError, "code=SOURCE_CHANGED"):
                self.build()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.summary.exists())

    def test_source_checksum_mismatch_is_safe_and_preserves_output(self) -> None:
        self.prepare_valid_sources()
        self.output.parent.mkdir(parents=True)
        self.output.write_bytes(b"previous\n")

        with self.assertRaisesRegex(IngestError, "code=SOURCE_FINGERPRINT") as raised:
            self.build(expected_archive_sha256="0" * 64)

        self.assertNotIn(str(self.root), str(raised.exception))
        self.assertEqual(self.output.read_bytes(), b"previous\n")
        self.assertFalse(self.summary.exists())

    def test_cli_error_does_not_echo_private_paths(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            exit_code = main(
                [
                    "--archive",
                    str(self.root / "CANARY_PRIVATE_ARCHIVE.tar"),
                    "--metadata",
                    str(self.root / "CANARY_PRIVATE_METADATA.csv"),
                    "--asr",
                    f"aws_transcribe={self.root / 'CANARY_PRIVATE_ASR.csv'}",
                ]
            )
        self.assertEqual(exit_code, 2)
        self.assertNotIn(str(self.root), stderr.getvalue())
        self.assertNotIn("CANARY_PRIVATE", stderr.getvalue())

    def test_cli_requires_explicit_opt_in_for_external_output(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            exit_code = main(
                [
                    "--archive",
                    "missing.tar",
                    "--metadata",
                    "missing.csv",
                    "--asr",
                    "aws_transcribe=missing-asr.csv",
                    "--output",
                    str(self.root / "outside.jsonl"),
                ]
            )
        self.assertEqual(exit_code, 2)
        self.assertIn("code=OUTPUT_PATH", stderr.getvalue())
        self.assertNotIn(str(self.root), stderr.getvalue())

    def test_cli_parse_errors_do_not_echo_supplied_values(self) -> None:
        for arguments in (
            ["--expected-count", "CANARY_PRIVATE_TEXT_AND_PATH"],
            ["--profile", "CANARY_PRIVATE_TEXT_AND_PATH"],
            ["--archive", "CANARY_PRIVATE_TEXT_AND_PATH"],
        ):
            with self.subTest(arguments=arguments):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    exit_code = main(arguments)
                self.assertEqual(exit_code, 2)
                self.assertIn("code=INVALID_ARGUMENT source=cli", stderr.getvalue())
                self.assertNotIn("CANARY_PRIVATE_TEXT_AND_PATH", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
