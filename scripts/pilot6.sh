#!/usr/bin/env bash
# 6-layer pilot (RESULTS/05): the pilot tier (02) rerun on the Stage 1 layouts found by the
# sweep (04), for each acceptance criterion, each followed by its equal-depth baselines.
#   mixed    proposal default, 5 layers at T = 0.25 (closest to the 6-layer target)
#   teacher  stage1.input_mode=teacher, exactly 6 layers at T = 0.2
# The Stage 1 overrides match scripts/stage1_sweep.sh exactly, so Stage 1 reuses the sweep's
# stage1/layout.json instead of re-searching. Recovery, evaluation and baselines use the
# pilot tier's settings unchanged.
#
# Usage: scripts/pilot6.sh [--dry-run] [mixed|teacher ...]   (default: mixed then teacher)
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

dry=()
if [[ "${1:-}" == "--dry-run" ]]; then
  dry=(--dry-run)
  shift
fi
criteria=("$@")
((${#criteria[@]})) || criteria=(mixed teacher)
grid="[0.15,0.175,0.2,0.225,0.25,0.275,0.3,0.325,0.35,0.375,0.4,0.45,0.5]"

for criterion in "${criteria[@]}"; do
  run_name="qwen3_0_6b_pilot6_${criterion}"
  [[ -f ".local/outputs/${run_name}/stage1/layout.json" ]] || {
    echo "Missing sweep layout for ${run_name}; run scripts/stage1_sweep.sh ${criterion}" >&2
    exit 1
  }
  echo "=== ${criterion} main start $(date)"
  scripts/scale_ladder.sh run pilot --cluster local "${dry[@]+"${dry[@]}"}" \
    --set "run_name=${run_name}" \
    --set stage1.learning_rate=1.0e-4 --set stage1.probe_steps=50 \
    --set "stage1.input_mode=${criterion}" \
    --set "stage1.threshold_grid=${grid}" --set stage1.threshold=0.15
  echo "=== ${criterion} baselines start $(date)"
  scripts/scale_ladder.sh baselines pilot --cluster local "${dry[@]+"${dry[@]}"}" \
    --main-run "${run_name}" --suite-name "${run_name}_baselines"
  echo "=== ${criterion} done $(date)"
done
echo "=== all done $(date)"
