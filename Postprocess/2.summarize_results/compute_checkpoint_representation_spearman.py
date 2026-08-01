#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute cross-GNN Spearman correlations for representation rankings.

The input is the LaTeX table produced by format_checkpoint_val_best_latex.py.
For each task and metric, this script ranks the representation rows within
GGNN, Structure2Vec, GIN, and SGFormer, then computes pairwise Spearman
correlations.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path


DEFAULT_TABLE = Path(
    "Postprocess/2.summarize_results/checkpoint_summary_analysis/"
    "checkpoint_pool10000_val_best_table.tex"
)

MODEL_LABELS = {
    "Structure2Vec": "S2V",
    "GGNN": "GGNN",
    "GIN": "GIN",
    "SGFormer": "SGFormer",
}
MODEL_ORDER = ["GGNN", "Structure2Vec", "GIN", "SGFormer"]
TABLE_MODEL_ORDER = ["Structure2Vec", "GGNN", "GIN", "SGFormer"]
MODEL_KEY_FROM_TABLE_NAME = {
    "Structure2Vec": "Structure2Vec",
    "GGNN": "GGNN",
    "GIN": "GIN",
    "SGFormer": "SGFormer",
}
MODEL_PAIRS = [
    ("GGNN", "Structure2Vec"),
    ("GGNN", "GIN"),
    ("GGNN", "SGFormer"),
    ("Structure2Vec", "GIN"),
    ("Structure2Vec", "SGFormer"),
    ("GIN", "SGFormer"),
]
GRAPH_LABELS = ["A-CFG", "M-CFG", "P-CFG", "P-DFG", "P-DDSG", "M-LSFG", "P-PDG", "A-BDG", "P-SOG"]
TASKS = ["XA", "XC", "XO", "XA+XO", "XC+XO", "XA+XC+XO"]
METRICS = [("mrr", "MRR"), ("recall@1", "Recall@1")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Parse checkpoint_pool10000_val_best_table.tex and compute pairwise "
            "Spearman correlations of the representation rankings across "
            "GGNN, S2V, GIN, and SGFormer for each task."
        ),
    )
    parser.add_argument(
        "table",
        nargs="?",
        type=Path,
        default=DEFAULT_TABLE,
        help=f"Input LaTeX table. Default: {DEFAULT_TABLE}",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output CSV path. Default: stdout",
    )
    parser.add_argument(
        "--format",
        choices=("csv", "markdown"),
        default="csv",
        help="Output format. Default: csv",
    )
    parser.add_argument(
        "--digits",
        type=int,
        default=6,
        help="Decimal digits for Spearman values. Default: 6",
    )
    return parser.parse_args()


def strip_latex_value(cell: str) -> str:
    cell = cell.strip()
    cell = re.sub(r"\\(?:best|second)\{([^{}]+)\}", r"\1", cell)
    return cell


def extract_number(cell: str) -> float | None:
    cell = strip_latex_value(cell)
    if cell == "--":
        return None
    match = re.search(r"(?<![A-Za-z0-9])([0-9]+\.[0-9]+)", cell)
    if not match:
        return None
    return float(match.group(1))


def extract_graph(cell: str) -> str | None:
    for label in GRAPH_LABELS:
        if label in cell:
            return label
    return None


def clean_feat(cell: str) -> str:
    cell = cell.strip()
    cell = re.sub(r"\\[A-Za-z]+\{[^{}]*\}", "", cell)
    return cell.strip()


def detect_model(line: str) -> str | None:
    for model in TABLE_MODEL_ORDER:
        if model in line:
            return model
    return None


def parse_latex_table(path: Path) -> dict[str, list[dict[str, object]]]:
    data: dict[str, list[dict[str, object]]] = {model: [] for model in MODEL_ORDER}
    current_model: str | None = None
    current_graph: str | None = None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        detected = detect_model(line)
        if detected is not None:
            current_model = MODEL_KEY_FROM_TABLE_NAME[detected]
            current_graph = None

        if current_model not in data:
            continue
        if "&" not in line or not line.endswith(r"\\"):
            continue
        if any(token in line for token in (r"\textbf{GNN}", r"\toprule", r"\midrule", r"\cmidrule")):
            continue
        cells = [cell.strip() for cell in line[:-2].split("&")]
        if len(cells) < 15:
            continue

        graph = extract_graph(cells[1])
        if graph is not None:
            current_graph = graph
        elif current_graph is None:
            continue

        feat = clean_feat(cells[2])
        if not feat:
            continue

        metric_cells = [cell for cell in cells[3:] if cell.strip()]
        values = [extract_number(cell) for cell in metric_cells]
        if len(values) != 12:
            raise ValueError(f"expected 12 metric values, got {len(values)} in line: {raw_line}")

        data[current_model].append(
            {
                "representation": f"{current_graph} {feat}",
                "mrr": values[:6],
                "recall@1": values[6:],
            }
        )

    return data


def average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda idx: values[idx])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        avg_rank = (start + 1 + end) / 2.0
        for pos in range(start, end):
            ranks[order[pos]] = avg_rank
        start = end
    return ranks


def pearson(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("vectors must have the same length")
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    left_centered = [value - left_mean for value in left]
    right_centered = [value - right_mean for value in right]
    numerator = sum(a * b for a, b in zip(left_centered, right_centered))
    denominator = math.sqrt(
        sum(value * value for value in left_centered)
        * sum(value * value for value in right_centered)
    )
    if denominator == 0:
        return math.nan
    return numerator / denominator


def spearman(left: list[float], right: list[float]) -> float:
    return pearson(average_ranks(left), average_ranks(right))


def validate_data(data: dict[str, list[dict[str, object]]]) -> list[str]:
    expected_reps: list[str] | None = None
    for model in MODEL_ORDER:
        rows = data[model]
        if len(rows) != 13:
            raise ValueError(f"{model} has {len(rows)} representation rows; expected 13")
        reps = [str(row["representation"]) for row in rows]
        if expected_reps is None:
            expected_reps = reps
        elif reps != expected_reps:
            raise ValueError(f"{model} representation order differs from the first model block")
    return expected_reps or []


def compute_rows(data: dict[str, list[dict[str, object]]], digits: int) -> list[dict[str, str]]:
    rows = []
    for metric_key, metric_label in METRICS:
        for task_idx, task in enumerate(TASKS):
            for left_model, right_model in MODEL_PAIRS:
                left_values: list[float] = []
                right_values: list[float] = []
                for left_row, right_row in zip(data[left_model], data[right_model], strict=True):
                    left_value = left_row[metric_key][task_idx]
                    right_value = right_row[metric_key][task_idx]
                    if left_value is None or right_value is None:
                        continue
                    left_values.append(float(left_value))
                    right_values.append(float(right_value))
                rho = spearman(left_values, right_values)
                rows.append(
                    {
                        "metric": metric_label,
                        "task": task,
                        "model_a": MODEL_LABELS[left_model],
                        "model_b": MODEL_LABELS[right_model],
                        "spearman": f"{rho:.{digits}f}",
                        "n_representations": "13",
                    }
                )
    return rows


def write_csv(rows: list[dict[str, str]], output: Path | None) -> None:
    fields = ["metric", "task", "model_a", "model_b", "spearman", "n_representations"]
    stream = output.open("w", newline="", encoding="utf-8") if output else sys.stdout
    try:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if output:
            stream.close()


def write_markdown(rows: list[dict[str, str]], output: Path | None) -> None:
    lines = ["| Metric | Task | Model A | Model B | Spearman | N |", "|---|---|---|---|---:|---:|"]
    for row in rows:
        lines.append(
            "| {metric} | {task} | {model_a} | {model_b} | {spearman} | {n_representations} |".format(
                **row
            )
        )
    text = "\n".join(lines) + "\n"
    if output:
        output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


def main() -> None:
    args = parse_args()
    data = parse_latex_table(args.table)
    validate_data(data)
    rows = compute_rows(data, args.digits)
    if args.format == "markdown":
        write_markdown(rows, args.output)
    else:
        write_csv(rows, args.output)


if __name__ == "__main__":
    main()
