#!/usr/bin/env python3
"""Collect one scale-ladder tier's results into a single comparison table.

Reads the main run (teacher, after Stage 2, after Stage 3) and every baseline run of the
tier's suite from the output root, and prints a Markdown table (or JSON with --json):
WikiText-2 perplexity, seven-task macro accuracy, relative accuracy, 5-shot MMLU, and
parameter count. Missing results show as "-", so it can be run while jobs are pending.

Usage: scripts/ladder_report.py TIER [--output-root PATH] [--json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PREFIX = "qwen3_0_6b"
RUN_NAMES = {
    "smoke": f"{MODEL_PREFIX}_smoke",
    "pilot": f"{MODEL_PREFIX}_pilot",
    # 6-layer pilot (scripts/pilot6.sh, RESULTS/05): one run per Stage 1 acceptance criterion.
    "pilot6_mixed": f"{MODEL_PREFIX}_pilot6_mixed",
    "pilot6_teacher": f"{MODEL_PREFIX}_pilot6_teacher",
    "full": f"{MODEL_PREFIX}_probe_merge",
}
BASELINE_ORDER = ("naive_drop", "swm", "xmerge", "drop_control")


def default_output_root() -> Path:
    if os.environ.get("LLMC_OUTPUT_ROOT"):
        return Path(os.environ["LLMC_OUTPUT_ROOT"])
    scratch = os.environ.get("SCRATCH")
    work = Path(os.environ.get("LLMC_WORK_ROOT", Path(scratch) / "llm-compression"
                               if scratch else REPO_ROOT / ".local"))
    return work / "outputs"


def _load(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _harness_stderrs(evaluation_dir: Path) -> dict[str, dict[str, float]]:
    """Per-task ``{metric: stderr}`` from every lm-eval results JSON in the directory."""

    stderrs: dict[str, dict[str, float]] = {}
    root = evaluation_dir / "lm_eval"
    if not root.exists():
        return stderrs
    for path in sorted(root.rglob("*.json")):
        if path.name.startswith("invocation-"):
            continue
        payload = _load(path) or {}
        for task, metrics in (payload.get("results") or {}).items():
            for key, value in metrics.items():
                if "_stderr," in key and isinstance(value, (int, float)):
                    metric = key.replace("_stderr,", ",")
                    stderrs.setdefault(task, {})[metric] = float(value)
    return stderrs


def _macro_stderr(task_metrics: dict[str, str], stderrs: dict[str, dict[str, float]]
                  ) -> float | None:
    """Standard error of the unweighted task mean, treating tasks as independent."""

    if not task_metrics:
        return None
    variances = []
    for task, metric in task_metrics.items():
        value = stderrs.get(task, {}).get(metric)
        if value is None:
            return None
        variances.append(value**2)
    return math.sqrt(sum(variances)) / len(variances)


def _mmlu_items(evaluation_dir: Path) -> int | None:
    for path in sorted((evaluation_dir / "lm_eval").rglob("mmlu_*.json")):
        sample_len = ((_load(path) or {}).get("results") or {}).get("mmlu", {}).get("sample_len")
        if isinstance(sample_len, int):
            return sample_len
    return None


def collect(evaluation_dir: Path, label: str) -> dict[str, Any]:
    row: dict[str, Any] = {"label": label, "path": str(evaluation_dir)}
    perplexity = _load(evaluation_dir / "perplexity.json")
    row["ppl"] = perplexity.get("perplexity") if perplexity else None
    parameters = _load(evaluation_dir / "parameters.json")
    row["params_m"] = parameters["total"] / 1e6 if parameters else None
    summary = _load(evaluation_dir / "accuracy_summary.json") or {}
    commonsense = summary.get("commonsense_zero_shot", {})
    mmlu = summary.get("mmlu_five_shot", {})
    row["acc7"] = commonsense.get("average_accuracy")
    row["rel_acc7"] = commonsense.get("relative_accuracy_pct")
    row["mmlu"] = mmlu.get("average_accuracy")
    row["rel_mmlu"] = mmlu.get("relative_accuracy_pct")
    stderrs = _harness_stderrs(evaluation_dir)
    row["acc7_se"] = _macro_stderr(commonsense.get("task_metrics", {}), stderrs)
    row["mmlu_se"] = stderrs.get("mmlu", {}).get("acc,none")
    if row["acc7"] is None:
        # The teacher has no summary of its own; fall back to the student's record of it.
        row["acc7"] = commonsense.get("teacher_average_accuracy")
    return row


def tier_rows(tier: str, output_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    run_dir = output_root / RUN_NAMES[tier]
    rows = []
    teacher = collect(run_dir / "evaluation" / "teacher", "teacher (original)")
    student = collect(run_dir / "evaluation" / "student", "ours: Stage 1+2+3")
    if teacher["acc7"] is None:
        summary = _load(run_dir / "evaluation" / "student" / "accuracy_summary.json") or {}
        commonsense = summary.get("commonsense_zero_shot", {})
        teacher["acc7"] = commonsense.get("teacher_average_accuracy")
        teacher["mmlu"] = summary.get("mmlu_five_shot", {}).get("teacher_average_accuracy")
        teacher["acc7_se"] = _macro_stderr(
            commonsense.get("teacher_task_metrics", {}),
            _harness_stderrs(run_dir / "evaluation" / "teacher"),
        )
    if teacher["mmlu_se"] is None and teacher["mmlu"] is not None:
        # The teacher's MMLU may come from a shared cache without its lm-eval JSON; use the
        # binomial standard error over the student's item count instead.
        items = _mmlu_items(run_dir / "evaluation" / "student")
        if items:
            teacher["mmlu_se"] = math.sqrt(teacher["mmlu"] * (1 - teacher["mmlu"]) / items)
    rows.append(teacher)
    rows.append(collect(run_dir / "evaluation" / "after_stage2", "ours: Stage 1+2"))
    rows.append(student)
    suite = f"{MODEL_PREFIX}_{tier}_baselines"
    for method in BASELINE_ORDER:
        raw = output_root / f"{suite}-raw-{method}" / "evaluation" / "result"
        recovered = output_root / f"{suite}-same-recovery-{method}" / "evaluation" / "result"
        if method != "drop_control":
            rows.append(collect(raw, f"{method}: raw"))
        rows.append(collect(recovered, f"{method}: + our Stage 2+3"))
    layout = _load(run_dir / "stage1" / "layout.json") or {}
    selection = layout.get("threshold_selection", {})
    meta = {
        "tier": tier,
        "run_dir": str(run_dir),
        "removed_layers": layout.get("removed_layers"),
        "target_removed_layers": selection.get("target_removed_layers"),
        "selected_threshold": selection.get("selected_threshold"),
        "exact_budget_match": selection.get("exact_budget_match"),
        "merged_spans": [
            [span["start"], span["end"]]
            for span in layout.get("spans", [])
            if span["end"] - span["start"] > 1
        ],
        "threshold_candidates": [
            {"threshold": item["threshold"], "removed_layers": item["removed_layers"]}
            for item in selection.get("candidates", [])
        ],
    }
    return rows, meta


def _fmt(value: Any, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def markdown(rows: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    lines = [
        f"Tier `{meta['tier']}`: removed {meta['removed_layers']} layers "
        f"(target {meta['target_removed_layers']}, threshold {meta['selected_threshold']}, "
        f"exact match {meta['exact_budget_match']}); merged spans {meta['merged_spans']}",
        f"Threshold search: {meta['threshold_candidates']}",
        "",
        "| Model | Params (M) | WikiText-2 PPL | 7-task acc ±95% | Rel. acc (%) "
        "| MMLU 5-shot ±95% | Rel. MMLU (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['label']} | {_fmt(row['params_m'], '.1f')} | {_fmt(row['ppl'], '.2f')} "
            f"| {_with_ci(row['acc7'], row.get('acc7_se'))} | {_fmt(row['rel_acc7'], '.1f')} "
            f"| {_with_ci(row['mmlu'], row.get('mmlu_se'))} | {_fmt(row['rel_mmlu'], '.1f')} |"
        )
    lines += [
        "",
        "±95% is 1.96 standard errors from lm-eval's per-task stderr (7-task: the mean of",
        "independent tasks). Two models differ beyond noise only if their gap exceeds about",
        "√2 × the half-width; that is conservative, since both models see the same items.",
    ]
    return "\n".join(lines)


def _with_ci(value: float | None, stderr: float | None) -> str:
    if value is None:
        return "-"
    if stderr is None:
        return format(value, ".4f")
    return f"{value:.4f} ±{1.96 * stderr:.4f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tier", choices=sorted(RUN_NAMES))
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    output_root = (args.output_root or default_output_root()).resolve()
    rows, meta = tier_rows(args.tier, output_root)
    if args.json:
        print(json.dumps({"meta": meta, "rows": rows}, indent=2))
    else:
        print(markdown(rows, meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
