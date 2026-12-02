from __future__ import annotations

import contextlib
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import tarfile
import tempfile
import unittest
from unittest import mock
import wave

from jsonschema import Draft202012Validator

import m1_voice_tts.data.derive as derive_module
from m1_voice_tts.data.derive import (
    BUILDER_CONTRACT_VERSION,
    DERIVATIVE_PROFILES,
    DeriveError,
    _derivation_id,
    _recipe,
    build_derivatives,
    filesystem_state_sha256,
    main,
    profile_inventory_sha256,
)


ID_A = "0" * 32
ID_B = "1" * 32
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def make_wav(samples: list[int], *, dual_mono: bool = True) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(44_100)
        frames = bytearray()
        for sample in samples:
            frames.extend(int(sample).to_bytes(2, "little", signed=True))
            right = sample if dual_mono else sample + 1
            frames.extend(int(right).to_bytes(2, "little", signed=True))
        wav_file.writeframes(bytes(frames))
    return output.getvalue()


def source_record(file_name: str, payload: bytes) -> dict[str, object]:
    with wave.open(io.BytesIO(payload), "rb") as wav_file:
        frame_count = wav_file.getnframes()
    return {
        "schema_version": "t01-source-manifest.v1",
        "dataset_id": "fixture",
        "file_name": file_name,
        "utterance_id": file_name[:-4],
        "audio": {
            "byte_size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "sample_rate_hz": 44_100,
            "channels": 2,
            "sample_width_bits": 16,
            "frame_count": frame_count,
            "dual_mono": True,
        },
    }


class FfmpegAvailabilityContractTests(unittest.TestCase):
    def test_required_ci_never_skips_ffmpeg_feature_tests(self) -> None:
        if os.environ.get("M1_REQUIRE_FFMPEG_TESTS") != "1":
            self.skipTest("ffmpeg execution is required only in CI")
        self.assertIsNotNone(shutil.which("ffmpeg"))


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is required for T02 tests")
class DerivativeBuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="CANARY_PRIVATE_T02_")
        self.root = Path(self.temporary.name)
        self.archive = self.root / "source.tar"
        self.manifest = self.root / "source.jsonl"
        self.source_summary = self.root / "source.jsonl.meta.json"
        self.output_root = self.root / "data" / "private" / "t02-audio"
        samples_a = [0, 300, -300, 1_200, -1_200] * 200
        samples_b = [2_000, -2_000, 1_000, -1_000] * 300
        self.payloads = {
            f"{ID_A}.wav": make_wav(samples_a),
            f"{ID_B}.wav": make_wav(samples_b),
        }
        self.records = [
            source_record(file_name, payload)
            for file_name, payload in sorted(self.payloads.items())
        ]
        self.write_sources()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write_sources(self) -> None:
        with tarfile.open(self.archive, "w") as archive:
            for file_name, payload in sorted(self.payloads.items()):
                member = tarfile.TarInfo(f"./{file_name}")
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
        manifest_payload = b"".join(
            (
                json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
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

    def build(self, *, verify_only: bool = False) -> dict[str, object]:
        return build_derivatives(
            archive_path=self.archive,
            source_manifest_path=self.manifest,
            source_summary_path=self.source_summary,
            output_root=self.output_root,
            verify_only=verify_only,
        )

    def rewrite_existing_manifest(
        self,
        run_root: Path,
        records: list[dict[str, object]],
        summary: dict[str, object],
    ) -> None:
        payload = b"".join(
            (
                json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            ).encode("utf-8")
            for record in records
        )
        manifest_path = run_root / "manifest.jsonl"
        manifest_path.write_bytes(payload)
        os.chmod(manifest_path, 0o600)
        summary["manifest"] = {
            "byte_size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        summary_path = run_root / "manifest.meta.json"
        summary_path.write_text(
            json.dumps(summary, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.chmod(summary_path, 0o600)

    def test_builds_all_profiles_once_per_member_and_is_idempotent(self) -> None:
        with mock.patch.object(
            derive_module,
            "_resample_wavs",
            wraps=derive_module._resample_wavs,
        ) as resample:
            summary = self.build()
        self.assertEqual(resample.call_count, len(self.records))
        self.assertEqual(summary["record_count"], len(self.records))
        self.assertRegex(summary["derivation_id"], r"^drv_[0-9a-f]{32}$")
        toolchain = summary["recipe"]["toolchain"]
        builder = summary["recipe"]["builder"]
        self.assertEqual(
            builder["builder_contract_version"], BUILDER_CONTRACT_VERSION
        )
        self.assertTrue(builder["python_implementation"])
        self.assertRegex(builder["python_version"], r"^\d+\.\d+\.\d+")
        self.assertRegex(
            builder["stdlib_wav_writer"]["probe_wav_sha256"],
            r"^[0-9a-f]{64}$",
        )
        self.assertRegex(toolchain["binary_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(toolchain["version_output_sha256"], r"^[0-9a-f]{64}$")

        run_root = self.output_root / summary["derivation_id"]
        manifest_path = run_root / "manifest.jsonl"
        manifest_before = manifest_path.read_bytes()
        records = [json.loads(line) for line in manifest_before.splitlines()]
        record_validator = Draft202012Validator(
            json.loads(
                (
                    REPOSITORY_ROOT
                    / "schemas"
                    / "t02-audio-derivatives-v1.schema.json"
                ).read_text("utf-8")
            )
        )
        summary_validator = Draft202012Validator(
            json.loads(
                (
                    REPOSITORY_ROOT
                    / "schemas"
                    / "t02-audio-derivatives-summary-v1.schema.json"
                ).read_text("utf-8")
            )
        )
        summary_validator.validate(summary)
        for record in records:
            record_validator.validate(record)
        self.assertEqual(
            [record["file_name"] for record in records],
            [f"{ID_A}.wav", f"{ID_B}.wav"],
        )
        for record in records:
            self.assertEqual(set(record["derivatives"]), set(DERIVATIVE_PROFILES))
            for profile_name, profile in DERIVATIVE_PROFILES.items():
                derivative = record["derivatives"][profile_name]
                audio_path = run_root.joinpath(
                    *derivative["relative_path"].split("/")
                )
                with wave.open(os.fspath(audio_path), "rb") as wav_file:
                    self.assertEqual(wav_file.getnchannels(), 1)
                    self.assertEqual(wav_file.getsampwidth(), 2)
                    self.assertEqual(
                        wav_file.getframerate(), profile["sample_rate_hz"]
                    )
                    self.assertGreater(wav_file.getnframes(), 0)
                self.assertEqual(
                    hashlib.sha256(audio_path.read_bytes()).hexdigest(),
                    derivative["sha256"],
                )
                self.assertEqual(stat.S_IMODE(audio_path.stat().st_mode), 0o600)
                parent = audio_path.parent
                while parent != self.output_root.parent:
                    self.assertEqual(stat.S_IMODE(parent.stat().st_mode), 0o700)
                    parent = parent.parent
        for private_file in (manifest_path, run_root / "manifest.meta.json"):
            self.assertEqual(stat.S_IMODE(private_file.stat().st_mode), 0o600)

        first_state = filesystem_state_sha256(run_root)
        mtimes = {
            path: path.stat().st_mtime_ns
            for path in run_root.rglob("*")
            if path.is_file()
        }
        with mock.patch.object(derive_module, "_resample_wavs") as resample:
            second = self.build()
        self.assertEqual(second, summary)
        resample.assert_not_called()
        self.assertEqual(filesystem_state_sha256(run_root), first_state)
        self.assertEqual(manifest_path.read_bytes(), manifest_before)
        self.assertEqual(
            mtimes,
            {
                path: path.stat().st_mtime_ns
                for path in run_root.rglob("*")
                if path.is_file()
            },
        )

    def test_profile_inventory_serialization_is_pinned(self) -> None:
        summary = self.build()
        run_root = self.output_root / summary["derivation_id"]
        records = [
            json.loads(line)
            for line in (run_root / "manifest.jsonl").read_bytes().splitlines()
        ]
        for profile_name in DERIVATIVE_PROFILES:
            literal = b"".join(
                (
                    f"{record['derivatives'][profile_name]['relative_path']}\0"
                    f"{record['derivatives'][profile_name]['sha256']}\0"
                    f"{record['derivatives'][profile_name]['byte_size']}\0"
                    f"{record['derivatives'][profile_name]['frame_count']}\n"
                ).encode("utf-8")
                for record in records
            )
            self.assertEqual(
                profile_inventory_sha256(records, profile_name),
                hashlib.sha256(literal).hexdigest(),
            )
            self.assertEqual(
                summary["profile_totals"][profile_name]["inventory_sha256"],
                hashlib.sha256(literal).hexdigest(),
            )

    def test_filesystem_state_serialization_is_pinned(self) -> None:
        state_root = self.root / "state-fixture"
        state_root.mkdir(mode=0o700)
        child_directory = state_root / "child"
        child_directory.mkdir(mode=0o700)
        child_file = child_directory / "payload"
        child_file.write_bytes(b"fixture")
        os.chmod(child_file, 0o600)
        entries = [state_root, child_directory, child_file]
        payload = bytearray()
        for path in sorted(
            entries,
            key=lambda value: (
                "."
                if value == state_root
                else value.relative_to(state_root).as_posix()
            ),
        ):
            metadata = path.lstat()
            relative = (
                "." if path == state_root else path.relative_to(state_root).as_posix()
            )
            kind = "directory" if stat.S_ISDIR(metadata.st_mode) else "file"
            payload.extend(
                "\0".join(
                    (
                        relative,
                        kind,
                        f"{stat.S_IMODE(metadata.st_mode):04o}",
                        str(metadata.st_ino),
                        str(metadata.st_size),
                        str(metadata.st_mtime_ns),
                    )
                ).encode("utf-8")
                + b"\n"
            )
        self.assertEqual(
            filesystem_state_sha256(state_root),
            hashlib.sha256(payload).hexdigest(),
        )

    def test_verify_only_validates_existing_and_never_builds_missing_run(self) -> None:
        summary = self.build()
        with mock.patch.object(derive_module, "_resample_wavs") as resample:
            self.assertEqual(self.build(verify_only=True), summary)
        resample.assert_not_called()

        shutil.rmtree(self.output_root)
        with self.assertRaisesRegex(DeriveError, "code=EXISTING_RUN_MISSING"):
            self.build(verify_only=True)
        self.assertFalse(self.output_root.exists())
        self.assertFalse(self.output_root.joinpath(summary["derivation_id"]).exists())

    def test_builder_identity_changes_derivation_id(self) -> None:
        toolchain = {
            "name": "ffmpeg",
            "version_line": "ffmpeg version fixture",
            "binary_sha256": "1" * 64,
            "version_output_sha256": "2" * 64,
        }
        recipe = _recipe(toolchain)
        first = _derivation_id(
            source_manifest_sha="3" * 64,
            archive_sha="4" * 64,
            recipe=recipe,
        )
        changed = json.loads(json.dumps(recipe))
        changed["builder"]["python_version"] = "99.0.0"
        second = _derivation_id(
            source_manifest_sha="3" * 64,
            archive_sha="4" * 64,
            recipe=changed,
        )
        self.assertNotEqual(first, second)

    def test_existing_run_rejects_unknown_summary_record_and_derivative_keys(
        self,
    ) -> None:
        for target in ("summary", "record", "derivative"):
            with self.subTest(target=target):
                summary = self.build()
                run_root = self.output_root / summary["derivation_id"]
                stored_summary = json.loads(
                    (run_root / "manifest.meta.json").read_text("utf-8")
                )
                records = [
                    json.loads(line)
                    for line in (run_root / "manifest.jsonl")
                    .read_text("utf-8")
                    .splitlines()
                ]
                if target == "summary":
                    stored_summary["unexpected"] = "private"
                    summary_path = run_root / "manifest.meta.json"
                    summary_path.write_text(
                        json.dumps(stored_summary, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
                    os.chmod(summary_path, 0o600)
                else:
                    if target == "record":
                        records[0]["transcript"] = "PRIVATE_TRANSCRIPT_CANARY"
                    else:
                        records[0]["derivatives"]["pcm16_mono_16000"][
                            "unexpected"
                        ] = "private"
                    self.rewrite_existing_manifest(
                        run_root, records, stored_summary
                    )
                with self.assertRaisesRegex(
                    DeriveError, "code=EXISTING_RUN_CONFLICT"
                ) as raised:
                    self.build()
                self.assertNotIn("PRIVATE_", str(raised.exception))
                shutil.rmtree(self.output_root)

    def test_existing_run_rejects_stray_and_nonregular_inventory(self) -> None:
        for entry_kind in ("file", "directory", "symlink"):
            with self.subTest(entry_kind=entry_kind):
                summary = self.build()
                run_root = self.output_root / summary["derivation_id"]
                stray = run_root / "stray"
                if entry_kind == "file":
                    stray.write_bytes(b"private")
                    os.chmod(stray, 0o600)
                elif entry_kind == "directory":
                    stray.mkdir(mode=0o700)
                else:
                    stray.symlink_to("manifest.jsonl")
                with self.assertRaisesRegex(
                    DeriveError, "code=EXISTING_RUN_CONFLICT"
                ):
                    self.build()
                shutil.rmtree(self.output_root)

    def test_existing_run_rejects_tampered_manifest_with_updated_summary_hash(
        self,
    ) -> None:
        summary = self.build()
        run_root = self.output_root / summary["derivation_id"]
        stored_summary = json.loads(
            (run_root / "manifest.meta.json").read_text("utf-8")
        )
        records = [
            json.loads(line)
            for line in (run_root / "manifest.jsonl").read_text("utf-8").splitlines()
        ]
        records[0]["derivatives"]["pcm16_mono_16000"]["sha256"] = "f" * 64
        self.rewrite_existing_manifest(run_root, records, stored_summary)
        with self.assertRaisesRegex(DeriveError, "code=EXISTING_RUN_CONFLICT"):
            self.build()

    def test_rejects_non_dual_mono_and_keyset_mismatch(self) -> None:
        bad_payload = make_wav([100, 200, 300], dual_mono=False)
        self.payloads = {f"{ID_A}.wav": bad_payload}
        self.records = [source_record(f"{ID_A}.wav", bad_payload)]
        self.write_sources()
        with self.assertRaisesRegex(DeriveError, "code=INVALID_WAV_CHANNELS"):
            self.build()

        self.payloads = {f"{ID_A}.wav": make_wav([100, 200, 300] * 100)}
        self.records = [
            source_record(f"{ID_A}.wav", self.payloads[f"{ID_A}.wav"]),
            source_record(f"{ID_B}.wav", make_wav([400, 500, 600] * 100)),
        ]
        self.write_sources()
        with self.assertRaisesRegex(DeriveError, "code=KEYSET_MISMATCH"):
            self.build()

    def test_missing_dataset_id_is_a_path_free_manifest_error(self) -> None:
        del self.records[0]["dataset_id"]
        self.write_sources()
        with self.assertRaisesRegex(DeriveError, "code=INVALID_MANIFEST") as raised:
            self.build()
        self.assertNotIn(str(self.root), str(raised.exception))

    def test_publish_race_rejects_tampered_winner(self) -> None:
        real_rename = os.rename

        def publish_tampered_winner(staging: Path, run_root: Path) -> None:
            real_rename(staging, run_root)
            stray = run_root / "race-winner-private-canary"
            stray.write_bytes(b"private")
            os.chmod(stray, 0o600)
            raise OSError(errno.ENOTEMPTY, "concurrent publish")

        with mock.patch.object(
            derive_module.os, "rename", side_effect=publish_tampered_winner
        ):
            with self.assertRaisesRegex(
                DeriveError, "code=EXISTING_RUN_CONFLICT"
            ):
                self.build()

    def test_cli_error_does_not_echo_private_path(self) -> None:
        stderr = io.StringIO()
        canary = self.root / "CANARY_PRIVATE_AUDIO.tar"
        with contextlib.redirect_stderr(stderr):
            exit_code = main(["--archive", os.fspath(canary)])
        self.assertEqual(exit_code, 2)
        self.assertNotIn(str(self.root), stderr.getvalue())
        self.assertNotIn("CANARY_PRIVATE_AUDIO", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
