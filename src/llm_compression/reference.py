"""Teacher reference check: does our evaluation reproduce published numbers?

This is step 0 of the scale ladder (see ``scripts/scale_ladder.sh``). The original,
uncompressed model is evaluated with exactly the pipeline the students use, then each
metric is compared against a published value recorded in ``configs/reference/*.yaml``.

Each comparison gets a status:

* ``pass``  -- within the tolerance,
* ``warn``  -- outside the tolerance but within twice the tolerance,
* ``fail``  -- further out, or the result is missing,
* ``info``  -- no published value to compare against; reported only.

Published numbers come from papers that rarely state every protocol detail
(harness version, acc vs acc_norm, dtype), so a small gap is expected; the tolerance
in the reference file encodes how much.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

STATUS_ORDER = {"pass": 0, "info": 0, "warn": 1, "fail": 2}


def load_reference(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Reference file {path} must contain a mapping")
    loaded.setdefault("accuracy", [])
    loaded.setdefault("perplexity", [])
    loaded.setdefault("tolerance", {})
    loaded["_path"] = str(path)
    return loaded


def load_harness_results(harness_dir: str | Path) -> tuple[dict[str, dict[str, Any]], list[Any]]:
    """Merge ``results`` from every lm-eval output JSON below ``harness_dir``.

    Returns the per-task metric mapping and the distinct ``limit`` values the runs used,
    so a subsampled (``evaluation.limit``) teacher run can be flagged.
    """

    root = Path(harness_dir)
    merged: dict[str, dict[str, Any]] = {}
    limits: list[Any] = []
    if not root.exists():
        return merged, limits
    paths = sorted(
        (path for path in root.rglob("*.json") if not path.name.startswith("invocation-")),
        key=lambda path: path.stat().st_mtime,
    )
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        results = payload.get("results") if isinstance(payload, Mapping) else None
        if not isinstance(results, Mapping):
            continue
        for task, metrics in results.items():
            if isinstance(metrics, Mapping):
                merged[str(task)] = dict(metrics)
        config = payload.get("config", {})
        if isinstance(config, Mapping) and config.get("limit") not in limits:
            limits.append(config.get("limit"))
    return merged, limits


def _band(delta: float, tolerance: float) -> str:
    magnitude = abs(delta)
    if magnitude <= tolerance:
        return "pass"
    if magnitude <= 2 * tolerance:
        return "warn"
    return "fail"


def _harness_value(
    results: Mapping[str, Mapping[str, Any]], task: str, metric: str
) -> float | None:
    metrics = results.get(task)
    if metrics is None:
        return None
    for key in (f"{metric},none", metric):
        value = metrics.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def _source(reference: Mapping[str, Any], key: Any) -> str | None:
    if key is None:
        return None
    sources = reference.get("sources", {})
    if isinstance(sources, Mapping) and key in sources:
        entry = sources[key]
        if isinstance(entry, Mapping):
            return str(entry.get("citation", key))
        return str(entry)
    return str(key)


def check_teacher_reference(
    teacher_dir: str | Path,
    reference: Mapping[str, Any],
    *,
    model_name_or_path: str | None = None,
) -> dict[str, Any]:
    """Build the comparison report for one teacher evaluation directory."""

    teacher = Path(teacher_dir)
    tolerance = dict(reference.get("tolerance", {}))
    accuracy_tolerance = float(tolerance.get("accuracy_points", 2.0))
    perplexity_tolerance = float(tolerance.get("perplexity_relative", 0.05))
    internal_tolerance = float(tolerance.get("internal_perplexity_relative", 0.10))
    notes: list[str] = []

    expected_model = reference.get("model")
    if expected_model and model_name_or_path and expected_model != model_name_or_path:
        notes.append(
            f"reference values are for {expected_model!r}, but the run evaluates "
            f"{model_name_or_path!r}"
        )

    harness, limits = load_harness_results(teacher / "lm_eval")
    if any(limit is not None for limit in limits):
        notes.append(
            f"lm-eval ran with limit={limits}: accuracies are subsampled and not comparable "
            "to published numbers"
        )

    rows: list[dict[str, Any]] = []
    for entry in reference.get("accuracy", []):
        task = str(entry["task"])
        metric = str(entry.get("metric", "acc"))
        published = entry.get("value")
        measured_fraction = _harness_value(harness, task, metric)
        measured = None if measured_fraction is None else 100.0 * measured_fraction
        row: dict[str, Any] = {
            "kind": "accuracy",
            "name": task,
            "metric": metric,
            "shots": entry.get("shots", 0),
            "measured": measured,
            "published": published,
            "source": _source(reference, entry.get("source")),
            "note": entry.get("note"),
            "tolerance": accuracy_tolerance,
            "unit": "points",
        }
        if measured is None:
            row["status"] = "fail" if published is not None else "info"
            row["delta"] = None
            row["note"] = (row["note"] + "; " if row["note"] else "") + "result missing"
        elif published is None:
            row["status"] = "info"
            row["delta"] = None
        else:
            row["delta"] = measured - float(published)
            row["status"] = _band(row["delta"], accuracy_tolerance)
        rows.append(row)

    reference_ppl_path = teacher / "reference_perplexity.json"
    reference_ppl: list[Mapping[str, Any]] = []
    ppl_dtype = None
    if reference_ppl_path.exists():
        payload = json.loads(reference_ppl_path.read_text(encoding="utf-8"))
        reference_ppl = list(payload.get("results", []))
        ppl_dtype = payload.get("dtype")

    def measured_window(max_length: int, stride: int) -> float | None:
        for item in reference_ppl:
            if int(item["max_length"]) == max_length and int(item["stride"]) == stride:
                return float(item["perplexity"])
        return None

    for entry in reference.get("perplexity", []):
        max_length = int(entry["max_length"])
        stride = int(entry["stride"])
        published = entry.get("value")
        measured = measured_window(max_length, stride)
        note = entry.get("note")
        if ppl_dtype and entry.get("dtype") and entry["dtype"] != ppl_dtype:
            dtype_note = f"published in {entry['dtype']}, measured in {ppl_dtype}"
            note = f"{note}; {dtype_note}" if note else dtype_note
        row = {
            "kind": "perplexity",
            "name": f"wikitext2 ctx={max_length} stride={stride}",
            "metric": "perplexity",
            "shots": None,
            "measured": measured,
            "published": published,
            "source": _source(reference, entry.get("source")),
            "note": note,
            "tolerance": perplexity_tolerance,
            "unit": "relative",
        }
        if measured is None:
            row["status"] = "fail" if published is not None else "info"
            row["delta"] = None
            row["note"] = (row["note"] + "; " if row["note"] else "") + "result missing"
        elif published is None:
            row["status"] = "info"
            row["delta"] = None
        else:
            row["delta"] = measured / float(published) - 1.0
            row["status"] = _band(row["delta"], perplexity_tolerance)
        rows.append(row)

    # Internal consistency: our shard-based 512-token perplexity (EOS between lines)
    # against the independent HF-recipe implementation at the same window. The
    # tokenization differs by design, so this can only warn, never fail.
    pipeline_ppl_path = teacher / "perplexity.json"
    independent = measured_window(512, 512)
    if pipeline_ppl_path.exists() and independent is not None:
        pipeline = float(
            json.loads(pipeline_ppl_path.read_text(encoding="utf-8"))["perplexity"]
        )
        delta = pipeline / independent - 1.0
        status = _band(delta, internal_tolerance)
        rows.append(
            {
                "kind": "consistency",
                "name": "pipeline ppl vs independent ctx=512",
                "metric": "perplexity",
                "shots": None,
                "measured": pipeline,
                "published": independent,
                "delta": delta,
                "status": "warn" if status == "fail" else status,
                "source": "independent HF-recipe implementation (this repo)",
                "note": "pipeline joins lines with EOS; the HF recipe joins with blank lines",
                "tolerance": internal_tolerance,
                "unit": "relative",
            }
        )

    overall = "pass"
    for row in rows:
        if STATUS_ORDER[row["status"]] > STATUS_ORDER[overall]:
            overall = row["status"]
    return {
        "status": overall,
        "reference_file": reference.get("_path"),
        "teacher_dir": str(teacher.resolve()),
        "model": model_name_or_path,
        "notes": notes,
        "rows": rows,
    }


def _format_value(value: float | None, unit: str) -> str:
    if value is None:
        return "-"
    return f"{value:.2f}"


def _format_delta(row: Mapping[str, Any]) -> str:
    delta = row.get("delta")
    if delta is None:
        return "-"
    if row["unit"] == "relative":
        return f"{100 * delta:+.1f}%"
    return f"{delta:+.2f}"


def format_reference_report(report: Mapping[str, Any]) -> str:
    header = f"{'check':<38} {'metric':<10} {'ours':>8} {'published':>10} {'delta':>8}  status"
    lines = [header, "-" * len(header)]
    for row in report["rows"]:
        lines.append(
            f"{row['name']:<38} {row['metric']:<10} "
            f"{_format_value(row['measured'], row['unit']):>8} "
            f"{_format_value(row['published'], row['unit']):>10} "
            f"{_format_delta(row):>8}  {row['status']}"
        )
    for note in report.get("notes", []):
        lines.append(f"note: {note}")
    lines.append(f"overall: {report['status']}")
    return "\n".join(lines)


__all__ = [
    "check_teacher_reference",
    "format_reference_report",
    "load_harness_results",
    "load_reference",
]
