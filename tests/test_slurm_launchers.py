from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


class SlurmLauncherTests(unittest.TestCase):
    def _fake_repo(self, root: Path) -> Path:
        run_stage = root / "scripts" / "run_stage.sh"
        run_stage.parent.mkdir(parents=True)
        run_stage.write_text(
            "#!/usr/bin/env bash\n"
            "set -eu\n"
            "printf '%s\\n' \"$LLMC_CLUSTER\" \"$@\"\n",
            encoding="utf-8",
        )
        run_stage.chmod(0o755)
        return root

    def _spool_copy(self, cluster: str, directory: Path) -> Path:
        source = REPO_ROOT / "scripts" / "slurm" / f"run_{cluster}.sbatch"
        target = directory / "localscratch" / "spool" / "slurm_script"
        target.parent.mkdir(parents=True)
        shutil.copy2(source, target)
        return target

    def test_spool_copy_uses_exported_repository_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake_repo = self._fake_repo(root / "repo")
            elsewhere = root / "elsewhere"
            elsewhere.mkdir()
            environment = os.environ.copy()
            environment["LLMC_REPO_ROOT"] = str(fake_repo)

            for cluster in ("narval", "fir"):
                wrapper = self._spool_copy(cluster, root / cluster)
                result = subprocess.run(
                    ["bash", str(wrapper), "stage3", "config.yaml"],
                    cwd=elsewhere,
                    env=environment,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(
                    result.stdout.splitlines(),
                    [cluster, "stage3", "config.yaml"],
                )

    def test_direct_submission_falls_back_to_working_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake_repo = self._fake_repo(root / "repo")
            wrapper = self._spool_copy("narval", root)
            environment = os.environ.copy()
            environment.pop("LLMC_REPO_ROOT", None)

            result = subprocess.run(
                ["bash", str(wrapper), "prepare-data", "configs/main.yaml"],
                cwd=fake_repo,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )

        self.assertEqual(
            result.stdout.splitlines(),
            ["narval", "prepare-data", "configs/main.yaml"],
        )

    def test_evaluation_only_shards_harness_tasks(self) -> None:
        result = subprocess.run(
            [
                "bash",
                "scripts/submit_pipeline.sh",
                "--cluster",
                "narval",
                "--config",
                "configs/main.yaml",
                "--evaluation-only",
                "--dry-run",
            ],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )

        commands = [line for line in result.stdout.splitlines() if line.startswith("+")]
        self.assertEqual(len(commands), 44)
        for prefix in ("teacher", "stage2", "eval"):
            for task in (
                "boolq",
                "piqa",
                "hellaswag",
                "winogrande",
                "arc_easy",
                "arc_challenge",
                "openbookqa",
            ):
                command = next(
                    line
                    for line in commands
                    if f"--job-name=llmc-{prefix}-{task} " in line
                )
                self.assertIn(
                    f"evaluation.zero_shot_tasks=\\[{task}\\]",
                    command,
                )
            for group in (
                "mmlu_stem",
                "mmlu_other",
                "mmlu_social_sciences",
                "mmlu_humanities",
            ):
                command = next(
                    line
                    for line in commands
                    if f"--job-name=llmc-{prefix}-{group} " in line
                )
                self.assertIn("evaluation.component=harness_mmlu", command)
                self.assertIn(
                    f"evaluation.five_shot_tasks=\\[{group}\\]",
                    command,
                )

    def test_ten_layer_report_preset_is_safe_and_uses_extra_chunks(self) -> None:
        for cluster in ("narval", "fir"):
            result = subprocess.run(
                [
                    "bash",
                    "scripts/submit_10_layer_pipeline.sh",
                    "--cluster",
                    cluster,
                    "--run-name",
                    f"ten-layer-{cluster}-r1",
                ],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            commands = [line for line in result.stdout.splitlines() if line.startswith("+")]
            self.assertEqual(len(commands), 86)
            self.assertIn("Dry run only", result.stderr)
            for index in range(1, 19):
                self.assertEqual(
                    sum(f"--job-name=llmc-stage2-{index} " in line for line in commands),
                    1,
                )
            self.assertFalse(
                any("--job-name=llmc-stage2-19 " in line for line in commands)
            )
            for index in range(1, 17):
                self.assertEqual(
                    sum(f"--job-name=llmc-stage3-{index} " in line for line in commands),
                    1,
                )
            self.assertFalse(
                any("--job-name=llmc-stage3-17 " in line for line in commands)
            )
            for command in commands:
                self.assertIn(f"run_{cluster}.sbatch", command)
                self.assertIn("--time=01:00:00", command)
                self.assertIn("stage1.target_removed_layers=10", command)
                self.assertIn("stage1.probe_steps=300", command)
                self.assertIn("stage1.learning_rate=1.0e-4", command)
                self.assertIn(f"run_name=ten-layer-{cluster}-r1", command)

        local = subprocess.run(
            [
                "bash",
                "scripts/submit_10_layer_pipeline.sh",
                "--cluster",
                "local",
                "--run-name",
                "ten-layer-local-r1",
            ],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        local_commands = [
            line for line in local.stdout.splitlines() if line.startswith("+")
        ]
        self.assertEqual(len(local_commands), 86)
        self.assertTrue(all("scripts/local/run_local.sh" in line for line in local_commands))
        self.assertFalse(any("sbatch" in line for line in local_commands))

    def test_ablation_stage1_cell_reuses_cache_and_teacher_results(self) -> None:
        output_root = Path("/tmp/llmc-ablation-launcher-test")
        teacher_results = (
            output_root
            / "qwen3_0_6b_probe_merge"
            / "evaluation"
            / "teacher"
            / "lm_eval"
        )
        result = subprocess.run(
            [
                "bash",
                "scripts/submit_ablation_sweep.sh",
                "--cluster",
                "narval",
                "--output-root",
                str(output_root),
                "--prefix",
                "ablation-test",
                "--variant",
                "mixed-p50",
            ],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )

        commands = [line for line in result.stdout.splitlines() if line.startswith("+")]
        self.assertEqual(len(commands), 69)
        self.assertFalse(any("--job-name=llmc-prepare " in line for line in commands))
        self.assertFalse(any("--job-name=llmc-evaldata " in line for line in commands))
        self.assertFalse(any("--job-name=llmc-teacher " in line for line in commands))
        self.assertEqual(
            sum("--job-name=llmc-stage1-" in line for line in commands),
            5,
        )
        self.assertEqual(
            sum("--job-name=llmc-stage2-" in line for line in commands),
            33,
        )
        self.assertEqual(
            sum("--job-name=llmc-stage3-" in line for line in commands),
            16,
        )
        for command in commands:
            self.assertIn("--time=01:00:00", command)
            self.assertIn("model.name_or_path=Qwen/Qwen3-0.6B", command)
            self.assertIn("stage1.target_removed_layers=6", command)
            self.assertIn("stage1.probe_steps=300", command)
            self.assertIn("stage1.learning_rate=1.0e-4", command)
            self.assertIn("stage1.probe_steps=50", command)
            self.assertIn("run_name=ablation-test-mixed-p50", command)
        evaluation_commands = [
            line for line in commands if " evaluate " in line
        ]
        self.assertEqual(len(evaluation_commands), 30)
        for command in evaluation_commands:
            self.assertIn(
                f"evaluation.teacher_harness_results={teacher_results}",
                command,
            )

    def test_ablation_stage2_cell_reuses_exact_main_layout(self) -> None:
        output_root = Path("/tmp/llmc-ablation-launcher-test")
        layout = output_root / "qwen3_0_6b_probe_merge" / "stage1" / "layout.json"
        result = subprocess.run(
            [
                "bash",
                "scripts/submit_ablation_sweep.sh",
                "--cluster",
                "fir",
                "--output-root",
                str(output_root),
                "--prefix",
                "ablation-test",
                "--variant",
                "stage2-teacher-p300",
            ],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )

        commands = [line for line in result.stdout.splitlines() if line.startswith("+")]
        self.assertEqual(len(commands), 64)
        self.assertFalse(any("--job-name=llmc-stage1-" in line for line in commands))
        for command in commands:
            self.assertIn("run_fir.sbatch", command)
            self.assertIn(f"runtime.layout_path={layout}", command)
            self.assertIn("stage1.probe_steps=300", command)
            self.assertIn("stage1.learning_rate=1.0e-4", command)
            self.assertIn("stage2.lambda_schedule=fixed", command)
            self.assertIn("stage2.lambda_start=1.0", command)
            self.assertIn("stage2.lambda_end=1.0", command)
            self.assertIn("run_name=ablation-test-stage2-teacher-p300", command)

    def test_ablation_rejects_unknown_variant(self) -> None:
        result = subprocess.run(
            [
                "bash",
                "scripts/submit_ablation_sweep.sh",
                "--cluster",
                "narval",
                "--variant",
                "not-a-cell",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 2)
        self.assertIn("Unknown variant: not-a-cell", result.stderr)

    def test_minimum_report_ablation_pair_has_expected_graph(self) -> None:
        result = subprocess.run(
            [
                "bash",
                "scripts/submit_ablation_sweep.sh",
                "--cluster",
                "narval",
                "--output-root",
                "/tmp/llmc-ablation-launcher-test",
                "--variant",
                "untrained-p0",
                "--variant",
                "stage2-teacher-p300",
            ],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )

        commands = [line for line in result.stdout.splitlines() if line.startswith("+")]
        self.assertEqual(len(commands), 133)
        self.assertIn("### untrained-p0", result.stdout)
        self.assertIn("### stage2-teacher-p300", result.stdout)
        self.assertNotIn("### mixed-p50", result.stdout)

    def test_full_baseline_suite_shards_mmlu_for_every_evaluation(self) -> None:
        result = subprocess.run(
            [
                "bash",
                "scripts/submit_baseline_pipeline.sh",
                "--cluster",
                "narval",
                "--config",
                "configs/baselines.yaml",
                "--after",
                "123",
                "--recovery",
                "all",
                "--evaluate",
                "all",
                "--dry-run",
            ],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )

        commands = [line for line in result.stdout.splitlines() if line.startswith("+")]
        self.assertEqual(len(commands), 338)
        mmlu_commands = [
            line for line in commands if "evaluation.component=harness_mmlu" in line
        ]
        commonsense_commands = [
            line for line in commands if "evaluation.component=harness_commonsense" in line
        ]
        self.assertEqual(len(commonsense_commands), 77)
        self.assertEqual(len(mmlu_commands), 44)
        for group in (
            "mmlu_stem",
            "mmlu_other",
            "mmlu_social_sciences",
            "mmlu_humanities",
        ):
            self.assertEqual(
                sum(
                    f"evaluation.five_shot_tasks=\\[{group}\\]" in line
                    for line in mmlu_commands
                ),
                11,
            )

    def test_matched_report_baselines_reuse_teacher_and_skip_adaptation_branches(self) -> None:
        for cluster in ("narval", "fir"):
            with self.subTest(cluster=cluster):
                result = subprocess.run(
                    [
                        "bash",
                        "scripts/submit_baseline_pipeline.sh",
                        "--cluster",
                        cluster,
                        "--config",
                        "configs/baselines.yaml",
                        "--after",
                        "123",
                        "--matched-report",
                        "--dry-run",
                    ],
                    cwd=REPO_ROOT,
                    check=True,
                    capture_output=True,
                    text=True,
                )

                commands = [
                    line for line in result.stdout.splitlines() if line.startswith("+")
                ]
                self.assertEqual(len(commands), 172)
                self.assertTrue(
                    all(
                        "--time=01:00:00" in line and "--signal=B:USR1@300" in line
                        for line in commands
                    )
                )
                self.assertTrue(
                    all(f"run_{cluster}.sbatch" in line for line in commands)
                )
                self.assertFalse(
                    any("--job-name=llmc-base-original " in line for line in commands)
                )
                self.assertFalse(any("xmerge-teacher-local" in line for line in commands))
                self.assertFalse(any("swm-lora" in line for line in commands))

                for method in ("naive_drop", "swm", "xmerge", "drop_control"):
                    self.assertEqual(
                        sum(
                            f"--job-name=llmc-base-{method} " in line
                            for line in commands
                        ),
                        1,
                    )
                naive_run = "qwen3_0_6b_baselines-raw-naive_drop"
                self.assertEqual(
                    sum(f"--job-name=llmc-ev-{naive_run}-" in line for line in commands),
                    15,
                )
                self.assertFalse(any("same-recovery-naive_drop" in line for line in commands))

                for method in ("swm", "xmerge", "drop_control"):
                    run_name = f"qwen3_0_6b_baselines-same-recovery-{method}"
                    self.assertEqual(
                        sum(f"--job-name=llmc-s2-{run_name}-" in line for line in commands),
                        20,
                    )
                    self.assertEqual(
                        sum(f"--job-name=llmc-s3-{run_name}-" in line for line in commands),
                        16,
                    )
                    self.assertEqual(
                        sum(f"--job-name=llmc-ev-{run_name}-" in line for line in commands),
                        15,
                    )

                evaluation_commands = [
                    line for line in commands if " evaluate " in line
                ]
                self.assertEqual(len(evaluation_commands), 60)
                self.assertTrue(
                    all(
                        "qwen3_0_6b_probe_merge/evaluation/teacher/lm_eval" in line
                        for line in evaluation_commands
                    )
                )


if __name__ == "__main__":
    unittest.main()
