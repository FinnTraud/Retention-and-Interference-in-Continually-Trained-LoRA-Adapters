"""Aggregate the runs of one experiment across seeds.

Reads every ``runs/<experiment>/*/metrics.jsonl`` and reports mean and
standard deviation per stage. Writes ``runs/<experiment>/summary.csv``.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

METRICS = ("accuracy", "retention", "mean_answer_logprob", "storage_bytes")


def load_rows(experiment_dir: str | Path) -> list[dict]:
    rows = []
    for path in sorted(Path(experiment_dir).glob("*/metrics.jsonl")):
        with open(path, encoding="utf-8") as fh:
            rows.extend(json.loads(line) for line in fh if line.strip())
    return rows


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, math.sqrt(var)


def aggregate(rows: list[dict]) -> list[dict]:
    by_stage: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_stage[row["stage"]].append(row)
    table = []
    for stage in sorted(by_stage):
        group = by_stage[stage]
        entry = {
            "stage": stage,
            "cumulative_interference": group[0]["cumulative_interference"],
            "seeds": len(group),
        }
        for metric in METRICS:
            mean, std = _mean_std([r.get(metric) for r in group])
            entry[f"{metric}_mean"] = mean
            entry[f"{metric}_std"] = std
        table.append(entry)
    return table


def write_summary(experiment_dir: str | Path) -> Path:
    table = aggregate(load_rows(experiment_dir))
    if not table:
        raise FileNotFoundError(f"No metrics.jsonl found under {experiment_dir}")
    out = Path(experiment_dir) / "summary.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    return out


def format_table(table: list[dict]) -> str:
    def f(v, digits=3):
        return "-" if v is None else f"{v:.{digits}f}"

    lines = ["stage  interference  seeds  accuracy        retention       answer_logprob"]
    for e in table:
        lines.append(
            f"{e['stage']:>5}  {str(e['cumulative_interference']):>12}  {e['seeds']:>5}  "
            f"{f(e['accuracy_mean'])}±{f(e['accuracy_std'])}  "
            f"{f(e['retention_mean'])}±{f(e['retention_std'])}  "
            f"{f(e['mean_answer_logprob_mean'])}±{f(e['mean_answer_logprob_std'])}"
        )
    return "\n".join(lines)
