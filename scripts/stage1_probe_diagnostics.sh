#!/usr/bin/env bash
# Stage 1 probe diagnostics (RESULTS/03): score every adjacent pair once under several
# probe settings, with threshold 0 so nothing is accepted and every pair sees the original
# model's inputs. Stage 1 only; reuses the pilot tier's teacher-boundary cache.
# Compare the runs with scripts/stage1_pairs_report.py.
#
# Usage: scripts/stage1_probe_diagnostics.sh   (local GPU, ~20 minutes)
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

run() {  # NAME PROBE_STEPS LEARNING_RATE
  echo "=== $1 start $(date)"
  scripts/local/run_local.sh stage1 configs/main.yaml \
    --set "run_name=qwen3_0_6b_pilot_s1diag_$1" --set data.cache_tag=pilot \
    --set stage1.target_removed_layers=null --set stage1.threshold=0.0 \
    --set "stage1.probe_steps=$2" --set "stage1.learning_rate=$3"
  echo "=== $1 done $(date)"
}

run untrained 0 1.0e-5
run lr1e-4_s50 50 1.0e-4
run lr1e-5_s300 300 1.0e-5
run lr1e-4_s300 300 1.0e-4
# The default setting (lr 1e-5, 50 steps) is the pilot's threshold-0.05 scan, which
# accepted nothing: .local/outputs/qwen3_0_6b_pilot/stage1/threshold_search/threshold-0.05
