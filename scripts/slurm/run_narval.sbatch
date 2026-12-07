#!/usr/bin/env bash
#SBATCH --job-name=llmc
#SBATCH --account=def-krallen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gpus-per-node=a100:1
#SBATCH --time=01:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err

set -euo pipefail
repo_root="${LLMC_REPO_ROOT:-${PWD}}"
run_stage="${repo_root}/scripts/run_stage.sh"
[[ -x "${run_stage}" ]] || {
  echo "run_stage.sh not found or not executable: ${run_stage}" >&2
  echo "Submit from the repository root or set LLMC_REPO_ROOT." >&2
  exit 1
}
export LLMC_CLUSTER=narval
exec "${run_stage}" "$@"
