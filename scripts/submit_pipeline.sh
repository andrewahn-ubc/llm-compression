#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/submit_pipeline.sh --cluster narval|fir|local [options]

--cluster local runs the same job graph in order on this machine's GPU instead
of submitting it to Slurm (see scripts/lib/local_backend.sh). --account is then
ignored, a failed job stops the run, and re-running the command skips jobs that
already succeeded.

Options:
  --config PATH          Standalone experiment YAML (default: configs/main.yaml)
  --account NAME         Slurm account (default: def-krallen; ignored locally)
  --stage1-chunks N      At most one threshold scan per job (default: 5)
  --stage2-chunks N      One merge group per job (default: 14)
  --stage3-chunks N      At most 250 global steps per job (default: 12; 0 skips)
  --evaluation-only      Submit only teacher, Stage 2, and Stage 3 evaluations
  --set KEY=VALUE        Apply an override to every stage; repeatable
  --teacher-only         Only evaluate the original model and compare it against
                         evaluation.reference_file (scale ladder step 0)
  --dry-run              Print the job commands without submitting or running them
  -h, --help             Show this help
USAGE
}

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
cluster=""
config_path="${repo_root}/configs/main.yaml"
account="def-krallen"
stage1_chunks=5
stage2_chunks=14
stage3_chunks=12
dry_run=0
teacher_only=0
evaluation_only=0
global_overrides=()
global_override_count=0

positive_integer() {
  [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

nonnegative_integer() {
  [[ "$1" =~ ^[0-9]+$ ]]
}

while (($#)); do
  case "$1" in
    --cluster)
      [[ $# -ge 2 ]] || { echo "--cluster requires narval, fir, or local" >&2; exit 2; }
      cluster="$2"
      shift 2
      ;;
    --config)
      [[ $# -ge 2 ]] || { echo "--config requires a path" >&2; exit 2; }
      config_path="$2"
      shift 2
      ;;
    --account)
      [[ $# -ge 2 ]] || { echo "--account requires a name" >&2; exit 2; }
      account="$2"
      shift 2
      ;;
    --stage2-chunks)
      [[ $# -ge 2 ]] || { echo "--stage2-chunks requires an integer" >&2; exit 2; }
      stage2_chunks="$2"
      shift 2
      ;;
    --stage1-chunks)
      [[ $# -ge 2 ]] || { echo "--stage1-chunks requires an integer" >&2; exit 2; }
      stage1_chunks="$2"
      shift 2
      ;;
    --stage3-chunks)
      [[ $# -ge 2 ]] || { echo "--stage3-chunks requires an integer" >&2; exit 2; }
      stage3_chunks="$2"
      shift 2
      ;;
    --set)
      [[ $# -ge 2 ]] || { echo "--set requires KEY=VALUE" >&2; exit 2; }
      global_overrides+=("$2")
      global_override_count=$((global_override_count + 1))
      shift 2
      ;;
    --set=*)
      global_overrides+=("${1#--set=}")
      global_override_count=$((global_override_count + 1))
      shift
      ;;
    --dry-run)
      dry_run=1
      shift
      ;;
    --teacher-only)
      teacher_only=1
      shift
      ;;
    --evaluation-only)
      evaluation_only=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${cluster}" in
  narval|fir|local) ;;
  *) echo "--cluster must be narval, fir, or local" >&2; exit 2 ;;
esac
positive_integer "${stage2_chunks}" || { echo "--stage2-chunks must be positive" >&2; exit 2; }
nonnegative_integer "${stage3_chunks}" || { echo "--stage3-chunks must be non-negative" >&2; exit 2; }
positive_integer "${stage1_chunks}" || { echo "--stage1-chunks must be positive" >&2; exit 2; }
[[ -n "${account}" ]] || { echo "--account cannot be empty" >&2; exit 2; }

if [[ "${config_path}" != /* ]]; then
  config_path="${repo_root}/${config_path}"
fi
[[ -f "${config_path}" ]] || { echo "Config not found: ${config_path}" >&2; exit 1; }
if [[ "${cluster}" == "local" ]]; then
  # shellcheck source=lib/local_backend.sh
  source "${repo_root}/scripts/lib/local_backend.sh"
  wrapper="${repo_root}/scripts/local/run_local.sh"
  local_output_root="$(llmc_local_output_root "${repo_root}")"
else
  wrapper="${repo_root}/scripts/slurm/run_${cluster}.sbatch"
  mkdir -p "${repo_root}/logs/slurm"
fi

last_job_id=""
dry_counter=0
submit_job() {
  local label="$1"
  local command_name="$2"
  local dependency="$3"
  shift 3
  if [[ "${cluster}" == "local" ]]; then
    local local_command=("${wrapper}" "${command_name}" "${config_path}" --set runtime.resume=auto)
    local local_override
    if ((global_override_count)); then
      for local_override in "${global_overrides[@]}"; do
        local_command+=(--set "${local_override}")
      done
    fi
    for local_override in "$@"; do
      local_command+=(--set "${local_override}")
    done
    llmc_run_local_job "${repo_root}" "${local_output_root}" "${dry_run}" "${label}" \
      "${config_path}" "${local_command[@]}"
    dry_counter=$((dry_counter + 1))
    last_job_id="local${dry_counter}"
    return
  fi
  local sbatch_command=(
    sbatch --parsable
    "--account=${account}"
    "--job-name=llmc-${label}"
    "--chdir=${repo_root}"
    --time=01:00:00
    --signal=B:USR1@300
    "--export=ALL,LLMC_REPO_ROOT=${repo_root}"
  )
  if [[ -n "${dependency}" ]]; then
    sbatch_command+=("--dependency=afterok:${dependency}")
  fi
  sbatch_command+=("${wrapper}" "${command_name}" "${config_path}" --set runtime.resume=auto)
  local override
  if ((global_override_count)); then
    for override in "${global_overrides[@]}"; do
      sbatch_command+=(--set "${override}")
    done
  fi
  # Per-job routing comes last so a broad global override cannot redirect a
  # teacher evaluation, collapse component sharding, or defeat chunk limits.
  for override in "$@"; do
    sbatch_command+=(--set "${override}")
  done

  if ((dry_run)); then
    printf '+'
    printf ' %q' "${sbatch_command[@]}"
    printf '\n'
    dry_counter=$((dry_counter + 1))
    last_job_id="dry${dry_counter}"
  else
    local result
    result="$("${sbatch_command[@]}")"
    last_job_id="${result%%;*}"
    echo "submitted ${label}: ${last_job_id}" >&2
  fi
}

finish() {
  if [[ "${cluster}" == "local" ]]; then
    if ((dry_run)); then
      echo "local pipeline: ${dry_counter} jobs (dry run)"
    else
      echo "local pipeline complete: ${dry_counter} jobs"
    fi
  else
    echo "pipeline tail: ${last_job_id}"
  fi
}

previous=""
if ((teacher_only)); then
  # Step 0: the unmodified teacher through the students' evaluation path, plus an
  # independent WikiText perplexity at published protocols, then the comparison.
  # Needs no FineWeb data, so it can run before (or in parallel with) prefetching it.
  submit_job evaldata prepare-eval-data "${previous}"
  previous="${last_job_id}"
  for component in perplexity reference_perplexity harness_commonsense harness_mmlu; do
    submit_job "teacher-${component}" evaluate "${previous}" \
      "runtime.model_path=__teacher__" \
      "evaluation.output_subdir=teacher" \
      "evaluation.component=${component}"
    previous="${last_job_id}"
  done
  submit_job teacher-reference-check check-reference "${previous}"
  finish
  exit 0
fi
if ((!evaluation_only)); then
  submit_job prepare prepare-data "${previous}"
  previous="${last_job_id}"
  submit_job evaldata prepare-eval-data "${previous}"
  previous="${last_job_id}"
  submit_job teacher cache-teacher "${previous}"
  previous="${last_job_id}"
  for ((chunk = 0; chunk < stage1_chunks; chunk++)); do
    submit_job "stage1-$((chunk + 1))" stage1 "${previous}" \
      "runtime.chunk_index=${chunk}" \
      "runtime.num_chunks=${stage1_chunks}" \
      "runtime.max_thresholds_this_job=1"
    previous="${last_job_id}"
  done

  for ((chunk = 0; chunk < stage2_chunks; chunk++)); do
    submit_job "stage2-$((chunk + 1))" stage2 "${previous}" \
      "runtime.chunk_index=${chunk}" \
      "runtime.num_chunks=${stage2_chunks}" \
      "runtime.max_groups_this_job=1"
    previous="${last_job_id}"
  done

  for ((chunk = 0; chunk < stage3_chunks; chunk++)); do
    submit_job "stage3-$((chunk + 1))" stage3 "${previous}" \
      "runtime.chunk_index=${chunk}" \
      "runtime.num_chunks=${stage3_chunks}" \
      "runtime.max_steps_this_job=250"
    previous="${last_job_id}"
  done
fi

commonsense_tasks=(
  boolq
  piqa
  hellaswag
  winogrande
  arc_easy
  arc_challenge
  openbookqa
)
mmlu_groups=(
  mmlu_stem
  mmlu_other
  mmlu_social_sciences
  mmlu_humanities
)

submit_evaluation_suite() {
  local label_prefix="$1"
  local model_path="$2"
  local output_subdir="$3"
  local include_summary="$4"
  local routing=("evaluation.output_subdir=${output_subdir}")
  if [[ -n "${model_path}" ]]; then
    routing+=("runtime.model_path=${model_path}")
  fi

  submit_job "${label_prefix}-perplexity" evaluate "${previous}" \
    "${routing[@]}" \
    "evaluation.component=perplexity"
  previous="${last_job_id}"

  local task
  for task in "${commonsense_tasks[@]}"; do
    submit_job "${label_prefix}-${task}" evaluate "${previous}" \
      "${routing[@]}" \
      "evaluation.component=harness_commonsense" \
      "evaluation.zero_shot_tasks=[${task}]"
    previous="${last_job_id}"
  done

  local group
  for group in "${mmlu_groups[@]}"; do
    submit_job "${label_prefix}-${group}" evaluate "${previous}" \
      "${routing[@]}" \
      "evaluation.component=harness_mmlu" \
      "evaluation.five_shot_tasks=[${group}]"
    previous="${last_job_id}"
  done

  local component
  for component in generation speed; do
    submit_job "${label_prefix}-${component}" evaluate "${previous}" \
      "${routing[@]}" \
      "evaluation.component=${component}"
    previous="${last_job_id}"
  done

  if ((include_summary)); then
    submit_job "${label_prefix}-summarize" evaluate "${previous}" \
      "${routing[@]}" \
      "evaluation.component=summarize"
    previous="${last_job_id}"
  fi
}

submit_evaluation_suite teacher __teacher__ teacher 0
submit_evaluation_suite stage2 __stage2__ after_stage2 1
if ((stage3_chunks)); then
  submit_evaluation_suite eval "" student 1
fi
finish
