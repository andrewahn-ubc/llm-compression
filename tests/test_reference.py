from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from llm_compression.config import ConfigError, ExperimentConfig
from llm_compression.evaluation import sliding_window_perplexity
from llm_compression.reference import check_teacher_reference, format_reference_report

REPO_ROOT = Path(__file__).resolve().parents[1]


class _BigramLM(nn.Module):
    """Context-free next-token model: logits depend only on the current token."""

    def __init__(self, vocabulary: int = 7) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.table = nn.Parameter(torch.randn(vocabulary, vocabulary, generator=generator))

    def forward(self, input_ids: torch.Tensor, **_: object) -> SimpleNamespace:
        return SimpleNamespace(logits=self.table[input_ids])


def _stream_nll(model: _BigramLM, ids: torch.Tensor) -> torch.Tensor:
    logits = model.table[ids[:-1]]
    return F.cross_entropy(logits, ids[1:], reduction="none")


class SlidingWindowPerplexityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = _BigramLM()
        self.ids = torch.randint(0, 7, (103,), generator=torch.Generator().manual_seed(1))

    def test_overlapping_windows_score_every_token_once(self) -> None:
        result = sliding_window_perplexity(self.model, self.ids, max_length=16, stride=4)
        self.assertEqual(result["scored_tokens"], len(self.ids) - 1)
        expected = _stream_nll(self.model, self.ids).mean().item()
        self.assertAlmostEqual(result["mean_nll"], expected, places=5)

    def test_non_overlapping_windows_skip_each_window_start(self) -> None:
        result = sliding_window_perplexity(self.model, self.ids, max_length=10, stride=10)
        windows = math.ceil(len(self.ids) / 10)
        self.assertEqual(result["windows"], windows)
        self.assertEqual(result["scored_tokens"], len(self.ids) - windows)
        per_token = _stream_nll(self.model, self.ids)
        # Target positions 10, 20, ... begin a new window and are never predicted.
        keep = torch.tensor([(index + 1) % 10 != 0 for index in range(len(per_token))])
        self.assertAlmostEqual(result["mean_nll"], per_token[keep].mean().item(), places=5)
        self.assertAlmostEqual(result["perplexity"], math.exp(result["mean_nll"]), places=5)

    def test_rejects_bad_windows(self) -> None:
        with self.assertRaises(ValueError):
            sliding_window_perplexity(self.model, self.ids, max_length=8, stride=9)
        with self.assertRaises(ValueError):
            sliding_window_perplexity(self.model, self.ids.view(1, -1).repeat(2, 1),
                                      max_length=8, stride=8)


def _write_teacher(root: Path, accuracies: dict[str, dict[str, float]], *, limit=None,
                   windows: list[tuple[int, int, float]] = (), pipeline_ppl: float | None = None
                   ) -> Path:
    teacher = root / "evaluation" / "teacher"
    results_dir = teacher / "lm_eval" / "commonsense.json" / "model"
    results_dir.mkdir(parents=True)
    (teacher / "lm_eval" / "invocation-0.json").write_text("{}", encoding="utf-8")
    payload = {
        "results": {
            task: {f"{metric},none": value for metric, value in metrics.items()}
            for task, metrics in accuracies.items()
        },
        "config": {"limit": limit},
    }
    (results_dir / "results_2026.json").write_text(json.dumps(payload), encoding="utf-8")
    if windows:
        (teacher / "reference_perplexity.json").write_text(
            json.dumps(
                {
                    "dtype": "bfloat16",
                    "results": [
                        {"max_length": m, "stride": s, "perplexity": p} for m, s, p in windows
                    ],
                }
            ),
            encoding="utf-8",
        )
    if pipeline_ppl is not None:
        (teacher / "perplexity.json").write_text(
            json.dumps({"perplexity": pipeline_ppl}), encoding="utf-8"
        )
    return teacher


REFERENCE = {
    "model": "Qwen/Qwen3-0.6B",
    "tolerance": {"accuracy_points": 2.0, "perplexity_relative": 0.05},
    "sources": {"paper": {"citation": "Some paper, Table 2"}},
    "accuracy": [
        {"task": "boolq", "metric": "acc", "value": 64.0, "source": "paper"},
        {"task": "piqa", "metric": "acc", "value": 67.0, "source": "paper"},
        {"task": "hellaswag", "metric": "acc", "value": 37.0, "source": "paper"},
        {"task": "openbookqa", "metric": "acc_norm", "value": None},
    ],
    "perplexity": [
        {"max_length": 2048, "stride": 2048, "value": 20.0, "source": "paper"},
        {"max_length": 2048, "stride": 512, "value": 18.0, "dtype": "float16"},
    ],
}


class ReferenceCheckTests(unittest.TestCase):
    def test_statuses_and_overall(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            teacher = _write_teacher(
                Path(temporary),
                {
                    "boolq": {"acc": 0.645},       # +0.5 -> pass
                    "piqa": {"acc": 0.640},        # -3.0 -> warn
                    "hellaswag": {"acc": 0.372},   # +0.2 -> pass
                    "openbookqa": {"acc_norm": 0.33},
                },
                windows=[(512, 512, 30.0), (2048, 2048, 20.5), (2048, 512, 18.2)],
                pipeline_ppl=31.0,
            )
            report = check_teacher_reference(
                teacher, REFERENCE, model_name_or_path="Qwen/Qwen3-0.6B"
            )
        statuses = {(row["name"], row["metric"]): row["status"] for row in report["rows"]}
        self.assertEqual(statuses[("boolq", "acc")], "pass")
        self.assertEqual(statuses[("piqa", "acc")], "warn")
        self.assertEqual(statuses[("openbookqa", "acc_norm")], "info")
        self.assertEqual(statuses[("wikitext2 ctx=2048 stride=2048", "perplexity")], "pass")
        self.assertEqual(report["status"], "warn")
        dtype_row = next(row for row in report["rows"] if "stride=512" in row["name"])
        self.assertIn("float16", dtype_row["note"])
        consistency = next(row for row in report["rows"] if row["kind"] == "consistency")
        self.assertEqual(consistency["status"], "pass")
        self.assertIn("overall: warn", format_reference_report(report))

    def test_missing_result_and_large_gap_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            teacher = _write_teacher(
                Path(temporary),
                {"boolq": {"acc": 0.50}, "piqa": {"acc": 0.67}},  # boolq -14 points
                windows=[(2048, 2048, 20.0)],
            )
            report = check_teacher_reference(teacher, REFERENCE)
        statuses = {
            row["name"]: row["status"] for row in report["rows"] if row["metric"] != "acc_norm"
        }
        self.assertEqual(statuses["boolq"], "fail")
        self.assertEqual(statuses["hellaswag"], "fail")  # missing
        self.assertEqual(statuses["wikitext2 ctx=2048 stride=512"], "fail")  # missing
        self.assertEqual(report["status"], "fail")

    def test_subsampled_and_wrong_model_are_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            teacher = _write_teacher(Path(temporary), {"boolq": {"acc": 0.64}}, limit=50)
            report = check_teacher_reference(
                teacher, REFERENCE, model_name_or_path="Qwen/Qwen3-0.6B-Base"
            )
        joined = " ".join(report["notes"])
        self.assertIn("limit", joined)
        self.assertIn("Qwen3-0.6B-Base", joined)

    def test_shipped_reference_file_loads_and_matches_main_config(self) -> None:
        from llm_compression.config import load_config
        from llm_compression.reference import load_reference

        cfg = load_config(REPO_ROOT / "configs" / "main.yaml")
        reference_file = cfg.evaluation["reference_file"]
        reference = load_reference(REPO_ROOT / reference_file)
        self.assertEqual(reference["model"], cfg.model.name_or_path)
        for entry in reference["accuracy"] + reference["perplexity"]:
            source = entry.get("source")
            if source is not None:
                self.assertIn(source, reference["sources"])


class CacheTagTests(unittest.TestCase):
    @staticmethod
    def _config(output: Path, data: dict[str, object]) -> ExperimentConfig:
        return ExperimentConfig.from_dict(
            {
                "run_name": "cache-tag-test",
                "model": {"name_or_path": "Qwen/Qwen3-0.6B"},
                "data": data,
                "paths": {"output_dir": str(output), "cache_dir": str(output / "cache"),
                          "data_cache_dir": str(output / "data")},
            }
        )

    def test_tag_namespaces_training_caches_but_not_wikitext(self) -> None:
        try:
            from llm_compression import cli
        except ImportError as exc:  # pragma: no cover - minimal environment
            self.skipTest(str(exc))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plain = self._config(root, {})
            tagged = self._config(root, {"cache_tag": "smoke"})
            self.assertNotEqual(cli._token_data_root(plain), cli._token_data_root(tagged))
            self.assertNotEqual(cli._teacher_cache_root(plain), cli._teacher_cache_root(tagged))
            self.assertTrue(cli._token_data_root(tagged).name.endswith("--smoke"))
            self.assertEqual(cli._eval_data_root(plain), cli._eval_data_root(tagged))
            # Untagged keys are unchanged, so existing full-scale caches stay valid.
            self.assertEqual(cli._token_data_root(plain), cli._eval_data_root(plain))
            with self.assertRaises(ConfigError):
                cli._token_data_root(self._config(root, {"cache_tag": "../escape"}))


if __name__ == "__main__":
    unittest.main()
