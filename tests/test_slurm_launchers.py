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
        self.assertEqual(len(commands), 322)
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


if __name__ == "__main__":
    unittest.main()
