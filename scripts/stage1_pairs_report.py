#!/usr/bin/env python3
"""Compare Stage 1 per-pair probe errors across runs (probe-setting diagnostics).

Each input is a Stage 1 ``layout.json`` (or a run directory containing
``stage1/layout.json``), ideally from a threshold-0 scan so that no merge is accepted and
every adjacent pair is scored against the original model. Prints one row per pair, the
minimum error per run, Spearman rank correlations between runs (do the settings agree on
*which* pairs are mergeable?), and, for each threshold, an estimate of the layers a greedy
front-to-back scan would remove: the number of non-overlapping pairs under the threshold.
The estimate ignores growth to groups of 3-4 and, more importantly, the effect of earlier
merges on later inputs: with ``input_mode: mixed`` the combined error includes the
student-input path, which carries every upstream merge's drift, so after the first accepted
merge later pairs score higher (pilot: 24-26 went 0.196 -> 0.320). It is an upper bound on
what a real scan at that threshold removes.

Usage: scripts/stage1_pairs_report.py LABEL=PATH [LABEL=PATH ...] [--thresholds 0.2,0.3]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_pairs(path: Path) -> dict[tuple[int, int], float]:
    if path.is_dir():
        path = path / "stage1" / "layout.json"
    layout = json.loads(path.read_text(encoding="utf-8"))
    pairs = {}
    for decision in layout["decisions"]:
        if decision["size"] == 2:
            pairs.setdefault((decision["start"], decision["end"]),
                             float(decision["errors"]["combined"]))
    return pairs


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    position = 0
    while position < len(order):
        tied = position
        while tied + 1 < len(order) and values[order[tied + 1]] == values[order[position]]:
            tied += 1
        for index in order[position:tied + 1]:
            result[index] = (position + tied) / 2
        position = tied + 1
    return result


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = ranks(a), ranks(b)
    mean_a, mean_b = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(ra, rb, strict=True))
    var_a = sum((x - mean_a) ** 2 for x in ra)
    var_b = sum((y - mean_b) ** 2 for y in rb)
    return cov / (var_a * var_b) ** 0.5


def greedy_pairs(errors: dict[tuple[int, int], float], threshold: float) -> int:
    removed, next_free = 0, -1
    for (start, end), error in sorted(errors.items()):
        if start >= next_free and error <= threshold:
            removed += 1
            next_free = end
    return removed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", help="LABEL=PATH")
    parser.add_argument("--thresholds", default="0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5")
    args = parser.parse_args()
    runs = {}
    for item in args.runs:
        label, _, path = item.partition("=")
        runs[label] = load_pairs(Path(path))
    labels = list(runs)
    common = sorted(set.intersection(*(set(pairs) for pairs in runs.values())))

    print("| Pair | " + " | ".join(labels) + " |")
    print("| --- | " + " | ".join("---:" for _ in labels) + " |")
    for pair in common:
        cells = []
        for label in labels:
            value = runs[label][pair]
            best = min(runs[label][key] for key in common)
            cells.append(f"**{value:.3f}**" if value == best else f"{value:.3f}")
        print(f"| {pair[0]}–{pair[1]} | " + " | ".join(cells) + " |")
    print("| min | " + " | ".join(f"{min(runs[k][p] for p in common):.3f}" for k in labels)
          + " |")
    print("| median | " + " | ".join(
        f"{sorted(runs[k][p] for p in common)[len(common) // 2]:.3f}" for k in labels) + " |")

    print("\nSpearman rank correlation of pair errors:\n")
    print("| | " + " | ".join(labels) + " |")
    print("| --- | " + " | ".join("---:" for _ in labels) + " |")
    for a in labels:
        row = [f"{spearman([runs[a][p] for p in common], [runs[b][p] for p in common]):.2f}"
               for b in labels]
        print(f"| {a} | " + " | ".join(row) + " |")

    thresholds = [float(value) for value in args.thresholds.split(",")]
    print("\nEstimated layers removed (non-overlapping pairs under threshold):\n")
    print("| Threshold | " + " | ".join(labels) + " |")
    print("| ---: | " + " | ".join("---:" for _ in labels) + " |")
    for threshold in thresholds:
        print(f"| {threshold:g} | "
              + " | ".join(str(greedy_pairs(runs[k], threshold)) for k in labels) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
