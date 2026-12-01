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


if __name__ == "__main__":
    unittest.main()
