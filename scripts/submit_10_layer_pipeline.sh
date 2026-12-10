#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/submit_10_layer_pipeline.sh --cluster narval|fir|local [options]

Previews the report's Qwen3-0.6B 10-layer-removal experiment by default. Pass
--submit only after inspecting the generated commands. The preset uses the
main experiment config, 18 Stage 2 chunks, 16 Stage 3 chunks, and one-hour jobs.

Options:
  --run-name NAME       Isolated artifact directory name
                        (default: qwen3_0_6b_remove_10_r1)
  --account NAME        Slurm account (default: def-krallen; ignored locally)
  --set KEY=VALUE       Apply an additional non-routing override; repeatable
  --submit              Submit the job chain (default is a dry run)
  -h, --help            Show this help

Useful overrides include an immutable model revision, for example:
  --set model.revision=0123456789abcdef
USAGE
}

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
pipeline="${repo_root}/scripts/submit_pipeline.sh"
config_path="${repo_root}/configs/main.yaml"
cluster=""
account="def-krallen"
run_name="qwen3_0_6b_remove_10_r1"
submit=0
extra_overrides=()
extra_override_count=0

safe_name() {
  [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]
}

while (($#)); do
  case "$1" in
    --cluster)
      [[ $# -ge 2 ]] || { echo "--cluster requires narval, fir, or local" >&2; exit 2; }
      cluster="$2"
      shift 2
      ;;
    --run-name)
      [[ $# -ge 2 ]] || { echo "--run-name requires a name" >&2; exit 2; }
      run_name="$2"
      shift 2
      ;;
    --account)
      [[ $# -ge 2 ]] || { echo "--account requires a name" >&2; exit 2; }
      account="$2"
      shift 2
      ;;
    --set)
      [[ $# -ge 2 ]] || { echo "--set requires KEY=VALUE" >&2; exit 2; }
      extra_overrides+=("$2")
      extra_override_count=$((extra_override_count + 1))
      shift 2
      ;;
    --set=*)
      extra_overrides+=("${1#--set=}")
      extra_override_count=$((extra_override_count + 1))
      shift
      ;;
    --submit)
      submit=1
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
safe_name "${run_name}" || { echo "--run-name contains unsafe path characters" >&2; exit 2; }
[[ -n "${account}" ]] || { echo "--account cannot be empty" >&2; exit 2; }
[[ -f "${config_path}" ]] || { echo "Config not found: ${config_path}" >&2; exit 1; }
[[ -f "${pipeline}" ]] || { echo "Pipeline launcher not found: ${pipeline}" >&2; exit 1; }

command=(
  bash "${pipeline}"
  --cluster "${cluster}"
  --account "${account}"
  --config "${config_path}"
  --stage1-chunks 5
  --stage2-chunks 18
  --stage3-chunks 16
)
if ((extra_override_count)); then
  for override in "${extra_overrides[@]}"; do
    command+=(--set "${override}")
  done
fi

# Defining experiment settings come last. This prevents a broad --set from
# accidentally redirecting artifacts or changing the report's depth target.
command+=(
  --set model.name_or_path=Qwen/Qwen3-0.6B
  --set stage1.target_removed_layers=10
  --set stage1.probe_steps=300
  --set stage1.long_probe_steps=300
  --set stage1.learning_rate=1.0e-4
  --set "run_name=${run_name}"
)

if ((!submit)); then
  command+=(--dry-run)
  echo "Dry run only; pass --submit after inspecting all generated commands." >&2
else
  echo "Submitting Qwen3-0.6B 10-layer-removal run: ${run_name}" >&2
fi

"${command[@]}"
