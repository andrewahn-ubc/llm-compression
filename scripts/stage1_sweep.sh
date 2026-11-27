#!/usr/bin/env bash
# Stage 1 threshold sweep (RESULTS/04): run the real Stage 1 selection (target 6 removed
# layers, stop at the first exact match) with stronger probes (lr 1e-4, 50 steps) under the
# two acceptance criteria:
#   mixed    combined teacher-/student-input error (configs/main.yaml default); the
#            student-input half accumulates upstream merge drift
#   teacher  teacher-input error only (stage1.input_mode=teacher; probes also train on
#            teacher inputs only)
# The first two layers stay protected, as in the proposal. Stage 1 only; reuses the pilot
# tier's teacher-boundary cache. Run names are pilot-style, so the chosen criterion's
# Stage 1 result can be reused by the 6-layer pilot rerun.
#
# Usage: scripts/stage1_sweep.sh [mixed|teacher ...]   (default: both; local GPU)
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

grid="[0.15,0.175,0.2,0.225,0.25,0.275,0.3,0.325,0.35,0.375,0.4,0.45,0.5]"
criteria=("$@")
((${#criteria[@]})) || criteria=(mixed teacher)

for criterion in "${criteria[@]}"; do
  echo "=== ${criterion} start $(date)"
  scripts/local/run_local.sh stage1 configs/main.yaml \
    --set "run_name=qwen3_0_6b_pilot6_${criterion}" --set data.cache_tag=pilot \
    --set stage1.learning_rate=1.0e-4 --set stage1.probe_steps=50 \
    --set "stage1.input_mode=${criterion}" \
    --set "stage1.threshold_grid=${grid}" --set stage1.threshold=0.15
  echo "=== ${criterion} done $(date)"
done
