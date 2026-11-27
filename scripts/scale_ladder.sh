#!/usr/bin/env bash
# Scale ladder: verify the setup cheaply, then spend compute in increasing steps.
#
#   teacher  Step 0. Evaluate the original model through the students' evaluation
#            path and compare it with published numbers (configs/reference/*.yaml).
#            Fails loudly if the evaluation setup does not reproduce them.
#   smoke    Step 1. Whole pipeline (data -> Stage 1/2/3 -> evaluation) with tiny data,
#            a single threshold and a few steps. Catches crashes, shape/resume bugs and
#            path problems. Numbers are meaningless.
#   pilot    Step 2. Whole pipeline at ~20% of the training budget with full-scale
#            Stage 1 and full evaluation, plus equal-depth baselines (`baselines pilot`).
#            The first result worth reading: does the method beat naive drop / SWM?
#   full     Step 3. configs/main.yaml unchanged. Then ablations and Qwen3-1.7B.
#
# Each tier has its own run_name and data.cache_tag, so tiers never share run
# directories or FineWeb/teacher caches (WikiText shards are shared).
#
# The tier overrides live only in this file and are appended before any --set you
# pass, so a later --set wins. `show TIER` prints them; every launcher accepts
# --dry-run.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  scripts/scale_ladder.sh show TIER
  scripts/scale_ladder.sh prefetch TIER [prefetch.sh options]
  scripts/scale_ladder.sh run TIER --cluster narval|fir|local [submit_pipeline.sh options]
  scripts/scale_ladder.sh baselines TIER --cluster narval|fir|local [submit_baseline_pipeline.sh options]

TIER is one of: teacher, smoke, pilot, full.

`prefetch` needs network access (login node or workstation). `run` builds the tier's
pipeline (teacher: evaluation + reference check only). `baselines` runs the equal-depth
baselines against the tier's Stage 1 layout; it defaults to --recovery same
--evaluate all, so every baseline gets the tier's Stage 2+3 budget.
USAGE
}

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"

[[ $# -ge 2 ]] || { usage >&2; exit 2; }
action="$1"
tier="$2"
shift 2

model_prefix="qwen3_0_6b"
tier_overrides=()
stage_chunks=()
baseline_chunks=()
case "${tier}" in
  teacher)
    run_name="${model_prefix}_teacher_check"
    tier_overrides=("run_name=${run_name}")
    ;;
  smoke)
    run_name="${model_prefix}_smoke"
    tier_overrides=(
      "run_name=${run_name}"
      "data.cache_tag=smoke"
      "data.probe_train_sequences=32"
      "data.probe_validation_sequences=16"
      "data.local_train_sequences=256"
      "data.local_validation_sequences=32"
      "data.global_train_sequences=256"
      "data.global_validation_sequences=32"
      # 10-step probes reach relative errors of ~0.3-1.0 on Qwen3-0.6B, so the default
      # 0.15 threshold accepts nothing and Stage 2 would never merge. 0.45 forces
      # several late-layer merges so the merge/reconstruction path is exercised.
      "stage1.threshold_grid=[0.45]"
      "stage1.threshold=0.45"
      "stage1.probe_steps=10"
      "stage2.steps_per_group=20"
      "stage2.eval_every=10"
      "stage2.validation_batches=2"
      "stage3.steps=30"
      "stage3.warmup_steps=5"
      "stage3.eval_every=10"
      "stage3.validation_batches=4"
      "lora.total_steps=20"
      "lora.warmup_steps=2"
      "evaluation.limit=50"
      "evaluation.speed_repetitions=3"
    )
    stage_chunks=(--stage1-chunks 1 --stage3-chunks 1)
    baseline_chunks=(--stage3-chunks 1 --lora-chunks 1)
    ;;
  pilot)
    # Stage 1 is already cheap (96 probe sequences, 50-step probes), so it runs at full
    # scale and picks the same layout the full run would. Recovery data and steps are
    # ~20% of the full budget; evaluation is complete so the numbers are comparable.
    run_name="${model_prefix}_pilot"
    tier_overrides=(
      "run_name=${run_name}"
      "data.cache_tag=pilot"
      "data.local_train_sequences=4096"
      "data.local_validation_sequences=256"
      "data.global_train_sequences=8192"
      "data.global_validation_sequences=256"
      "stage2.steps_per_group=100"
      "stage3.steps=600"
      "lora.total_steps=200"
    )
    stage_chunks=(--stage3-chunks 3)
    baseline_chunks=(--stage3-chunks 3 --lora-chunks 1)
    ;;
  full)
    run_name="${model_prefix}_probe_merge"
    tier_overrides=()
    ;;
  *)
    echo "Unknown tier: ${tier} (expected teacher, smoke, pilot or full)" >&2
    exit 2
    ;;
esac

set_args=()
for override in "${tier_overrides[@]+"${tier_overrides[@]}"}"; do
  set_args+=(--set "${override}")
done

case "${action}" in
  show)
    echo "tier=${tier} run_name=${run_name}"
    for override in "${tier_overrides[@]+"${tier_overrides[@]}"}"; do
      echo "  --set ${override}"
    done
    if ((${#stage_chunks[@]})); then
      echo "  pipeline chunks: ${stage_chunks[*]}"
    fi
    ;;
  prefetch)
    extra=()
    if [[ "${tier}" == "teacher" ]]; then
      extra=(--skip-data)
    fi
    exec "${repo_root}/scripts/prefetch.sh" --config "${repo_root}/configs/main.yaml" \
      "${set_args[@]+"${set_args[@]}"}" "${extra[@]+"${extra[@]}"}" "$@"
    ;;
  run)
    extra=()
    if [[ "${tier}" == "teacher" ]]; then
      extra=(--teacher-only)
    fi
    exec "${repo_root}/scripts/submit_pipeline.sh" --config "${repo_root}/configs/main.yaml" \
      "${stage_chunks[@]+"${stage_chunks[@]}"}" "${extra[@]+"${extra[@]}"}" \
      "${set_args[@]+"${set_args[@]}"}" "$@"
    ;;
  baselines)
    if [[ "${tier}" == "teacher" ]]; then
      echo "The teacher tier has no Stage 1 layout; run baselines for smoke, pilot or full" >&2
      exit 2
    fi
    # Baselines use their own run directories, so the tier's run_name is replaced by
    # --main-run / --suite-name; every other tier override is forwarded.
    baseline_sets=()
    for override in "${tier_overrides[@]+"${tier_overrides[@]}"}"; do
      [[ "${override}" == run_name=* ]] && continue
      baseline_sets+=(--set "${override}")
    done
    has_recovery=0
    has_evaluate=0
    for argument in "$@"; do
      [[ "${argument}" == --recovery ]] && has_recovery=1
      [[ "${argument}" == --evaluate ]] && has_evaluate=1
    done
    defaults=()
    ((has_recovery)) || defaults+=(--recovery same)
    ((has_evaluate)) || defaults+=(--evaluate all)
    exec "${repo_root}/scripts/submit_baseline_pipeline.sh" \
      --main-run "${run_name}" \
      --suite-name "${model_prefix}_${tier}_baselines" \
      "${baseline_chunks[@]+"${baseline_chunks[@]}"}" "${defaults[@]+"${defaults[@]}"}" \
      "${baseline_sets[@]+"${baseline_sets[@]}"}" "$@"
    ;;
  *)
    echo "Unknown action: ${action}" >&2
    usage >&2
    exit 2
    ;;
esac
