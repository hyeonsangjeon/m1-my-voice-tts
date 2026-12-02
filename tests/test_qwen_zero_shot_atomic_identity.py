from __future__ import annotations

from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import unittest
from unittest import mock


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = (
    REPOSITORY_ROOT / "scripts" / "experiments" / "run_qwen_zero_shot_matrix.py"
)
SPEC = importlib.util.spec_from_file_location(
    "qwen_matrix_runner_atomic_identity",
    RUNNER_PATH,
)
if SPEC is None or SPEC.loader is None:  # pragma: no cover - import bootstrap
    raise RuntimeError("runner import spec is unavailable")
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


class AtomicNoReplaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(
            prefix="qwen-matrix-atomic-public-fixture-"
        )
        self.root = Path(self.temporary.name)
        os.chmod(self.root, 0o700)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write_private_file(self, name: str, payload: bytes) -> Path:
        path = self.root / name
        path.write_bytes(payload)
        os.chmod(path, 0o600)
        return path

    def test_atomic_noreplace_moves_a_new_source(self) -> None:
        source = self.write_private_file("source.private", b"source payload")
        destination = self.root / "destination.private"

        runner._atomic_rename_noreplace(
            source,
            destination,
            collision_code="fixture_destination_collision",
        )

        self.assertFalse(source.exists())
        self.assertEqual(destination.read_bytes(), b"source payload")
        self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o600)

    def test_atomic_noreplace_refuses_an_existing_destination_without_clobber(
        self,
    ) -> None:
        source = self.write_private_file("source.private", b"source payload")
        destination = self.write_private_file(
            "destination.private",
            b"destination payload",
        )

        with self.assertRaises(runner.RunnerError) as raised:
            runner._atomic_rename_noreplace(
                source,
                destination,
                collision_code="fixture_destination_collision",
            )

        self.assertEqual(raised.exception.code, "fixture_destination_collision")
        self.assertEqual(source.read_bytes(), b"source payload")
        self.assertEqual(destination.read_bytes(), b"destination payload")

    def test_two_concurrent_contenders_have_exactly_one_winner(self) -> None:
        sources = {
            "first": self.write_private_file("first.private", b"first payload"),
            "second": self.write_private_file("second.private", b"second payload"),
        }
        destination = self.root / "destination.private"
        start = threading.Barrier(len(sources) + 1)
        outcomes: dict[str, str] = {}

        def contend(name: str, source: Path) -> None:
            start.wait()
            try:
                runner._atomic_rename_noreplace(
                    source,
                    destination,
                    collision_code="fixture_destination_collision",
                )
            except runner.RunnerError as exc:
                outcomes[name] = exc.code
            except BaseException as exc:  # pragma: no cover - diagnostic branch
                outcomes[name] = f"unexpected:{type(exc).__name__}"
            else:
                outcomes[name] = "won"

        threads = [
            threading.Thread(target=contend, args=(name, source), daemon=True)
            for name, source in sources.items()
        ]
        for thread in threads:
            thread.start()
        start.wait()
        for thread in threads:
            thread.join(timeout=5)

        self.assertTrue(all(not thread.is_alive() for thread in threads))
        winners = [name for name, outcome in outcomes.items() if outcome == "won"]
        losers = [
            name
            for name, outcome in outcomes.items()
            if outcome == "fixture_destination_collision"
        ]
        self.assertEqual(len(winners), 1, outcomes)
        self.assertEqual(len(losers), 1, outcomes)
        winner = winners[0]
        loser = losers[0]
        self.assertFalse(sources[winner].exists())
        self.assertEqual(
            destination.read_bytes(),
            f"{winner} payload".encode(),
        )
        self.assertEqual(
            sources[loser].read_bytes(),
            f"{loser} payload".encode(),
        )

    def test_init_to_staging_collision_keeps_both_directory_trees(self) -> None:
        initializing = self.root / ".fixture.staging.init"
        staging = self.root / ".fixture.staging"
        for path in (initializing, staging):
            path.mkdir(mode=0o700)
            os.chmod(path, 0o700)
        init_marker = initializing / "init-marker"
        destination_marker = staging / "destination-marker"
        init_marker.write_bytes(b"initializing")
        destination_marker.write_bytes(b"destination")

        with self.assertRaises(runner.RunnerError) as raised:
            runner._atomic_rename_noreplace(
                initializing,
                staging,
                collision_code="staging_destination_collision",
            )

        self.assertEqual(raised.exception.code, "staging_destination_collision")
        self.assertEqual(init_marker.read_bytes(), b"initializing")
        self.assertEqual(destination_marker.read_bytes(), b"destination")


class PlanIdentityTests(unittest.TestCase):
    def make_config(
        self,
        *,
        runtime_package_version: str = "1.0.0-fixture",
        reference_transcript: str = "A calm reference sentence.",
        target_text: str = "A clear English target sentence.",
    ) -> runner.Config:
        runtime = runner.RuntimeFingerprint(
            python_implementation="CPython",
            python_version="3.11.15-fixture",
            platform="macOS-15.6.1-arm64-fixture",
            packages={
                "transformers": "5.0.0-fixture",
                "tokenizers": "0.22.0-fixture",
                "numpy": runtime_package_version,
                "mlx-audio": "0.5.1",
                "mlx": "0.30.0-fixture",
                "miniaudio": "1.61-fixture",
            },
        )
        return runner.Config(
            run_id="identity-public-fixture-v1",
            model=runner.ModelSpec(
                repo_id="example/qwen-public-fixture",
                revision="a" * 40,
                snapshot_tree_sha256="b" * 64,
                output_sample_rate_hz=24_000,
            ),
            runtime=runtime,
            references=(
                runner.ReferenceSpec(
                    reference_id="fixture-reference",
                    relative_path="reference.wav",
                    audio_sha256="c" * 64,
                    sample_rate_hz=24_000,
                    channels=1,
                    sample_width_bits=16,
                    transcript=reference_transcript,
                ),
            ),
            targets=(
                runner.TargetSpec(
                    target_id="fixture-target",
                    language="en",
                    lang_code="english",
                    text=target_text,
                ),
            ),
            matrix=runner.MatrixSpec(
                temperatures_milli=(650,),
                seeds=(20_260_903,),
                expected_item_count=1,
            ),
            generation=runner.GenerationSpec(
                top_k=50,
                top_p_milli=1_000,
                repetition_penalty_requested_milli=1_050,
                max_tokens=512,
                stream=False,
            ),
        )

    def test_plan_and_sample_identity_match_the_golden_contract(self) -> None:
        config = self.make_config()

        plan, plan_sha256 = runner.build_plan(config)

        self.assertEqual(len(plan), 1)
        self.assertEqual(
            plan[0].sample_id,
            "qzs_bcd8d270d05697a8e4b6529609025df8",
        )
        self.assertEqual(
            plan[0].plan_item_sha256,
            "31076659444b4d7c97e0e1b181ff3fdef4708e7e561241138560c3329652cd48",
        )
        self.assertEqual(
            plan_sha256,
            "5eb7cadab48bbfb1e1efaa015e75e7a08b6831e07d28351e5fa25c889f32a6ff",
        )

        reordered_runtime = runner.RuntimeFingerprint(
            python_implementation=config.runtime.python_implementation,
            python_version=config.runtime.python_version,
            platform=config.runtime.platform,
            packages=dict(reversed(tuple(config.runtime.packages.items()))),
        )
        reordered_config = runner.Config(
            run_id=config.run_id,
            model=config.model,
            runtime=reordered_runtime,
            references=config.references,
            targets=config.targets,
            matrix=config.matrix,
            generation=config.generation,
        )
        self.assertEqual(runner.build_plan(reordered_config), (plan, plan_sha256))

    def test_identity_changes_with_runtime_contract_and_text_inputs(self) -> None:
        baseline_plan, baseline_hash = runner.build_plan(self.make_config())
        baseline_item = baseline_plan[0]

        variants = {
            "reference_transcript": self.make_config(
                reference_transcript="A different calm reference sentence."
            ),
            "target_text": self.make_config(
                target_text="A different clear English target sentence."
            ),
        }
        for name, config in variants.items():
            with self.subTest(input=name):
                changed_plan, changed_hash = runner.build_plan(config)
                self.assertNotEqual(changed_plan[0].sample_id, baseline_item.sample_id)
                self.assertNotEqual(
                    changed_plan[0].plan_item_sha256,
                    baseline_item.plan_item_sha256,
                )
                self.assertNotEqual(changed_hash, baseline_hash)

        with mock.patch.object(
            runner,
            "RUNNER_CONTRACT_VERSION",
            "qwen-zero-shot-matrix-runner.v2-fixture",
        ):
            changed_plan, changed_hash = runner.build_plan(self.make_config())
        self.assertNotEqual(changed_plan[0].sample_id, baseline_item.sample_id)
        self.assertNotEqual(
            changed_plan[0].plan_item_sha256,
            baseline_item.plan_item_sha256,
        )
        self.assertNotEqual(changed_hash, baseline_hash)

    def test_identity_changes_with_every_runtime_fingerprint_field(self) -> None:
        baseline_config = self.make_config()
        baseline_plan, baseline_hash = runner.build_plan(baseline_config)
        baseline_item = baseline_plan[0]

        def assert_changed(config: runner.Config) -> None:
            changed_plan, changed_hash = runner.build_plan(config)
            self.assertNotEqual(changed_plan[0].sample_id, baseline_item.sample_id)
            self.assertNotEqual(
                changed_plan[0].plan_item_sha256,
                baseline_item.plan_item_sha256,
            )
            self.assertNotEqual(changed_hash, baseline_hash)

        scalar_variants = {
            "python_implementation": "PyPy-fixture",
            "python_version": "3.11.16-fixture",
            "platform": "Linux-x86_64-fixture",
        }
        for field, value in scalar_variants.items():
            with self.subTest(runtime_field=field):
                changed_runtime = replace(baseline_config.runtime, **{field: value})
                assert_changed(replace(baseline_config, runtime=changed_runtime))

        self.assertEqual(
            set(baseline_config.runtime.packages),
            set(runner.REQUIRED_MLX_RUNTIME_PACKAGES),
        )
        for package in sorted(runner.REQUIRED_MLX_RUNTIME_PACKAGES):
            with self.subTest(runtime_package=package):
                changed_packages = dict(baseline_config.runtime.packages)
                changed_packages[package] = f"{changed_packages[package]}-changed"
                changed_runtime = replace(
                    baseline_config.runtime,
                    packages=changed_packages,
                )
                assert_changed(replace(baseline_config, runtime=changed_runtime))


if __name__ == "__main__":
    unittest.main()
