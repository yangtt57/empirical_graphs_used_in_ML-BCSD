#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute Kendall's W for cross-backbone representation rankings.

The input is the LaTeX table produced by format_checkpoint_val_best_latex.py.
For each task and metric, this script ranks the 13 graph/feature
representations within each backbone, then measures concordance among the four
backbones with Kendall's W. The p-value uses the standard chi-square
approximation with df = n_representations - 1.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
from pathlib import Path

from scipy.stats import chi2


DEFAULT_TABLE = Path(
    "Postprocess/2.summarize_results/checkpoint_summary_analysis_full/"
    "checkpoint_pool10000_val_best_table.tex"
)
DEFAULT_OUTPUT_DIR = Path(
    "Postprocess/2.summarize_results/checkpoint_summary_analysis_full"
)
DEFAULT_CSV = DEFAULT_OUTPUT_DIR / "checkpoint_pool10000_representation_kendall_w.csv"
DEFAULT_TEX = DEFAULT_OUTPUT_DIR / "checkpoint_pool10000_representation_kendall_w_table.tex"

TASKS = ["XA", "XC", "XO", "XA+XO", "XC+XO", "XA+XC+XO"]
METRICS = [("mrr", "MRR"), ("recall@1", "Recall@1")]


def load_spearman_module():
    script_path = Path(__file__).with_name("compute_checkpoint_representation_spearman.py")
    spec = importlib.util.spec_from_file_location("checkpoint_representation_spearman", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Parse checkpoint_pool10000_val_best_table.tex and compute Kendall's W "
            "for representation rankings across Structure2Vec, GGNN, GIN, and SGFormer."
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
        default=DEFAULT_CSV,
        help=f"Output CSV path. Default: {DEFAULT_CSV}",
    )
    parser.add_argument(
        "--tex-output",
        type=Path,
        default=DEFAULT_TEX,
        help=f"Output LaTeX table path for MRR. Default: {DEFAULT_TEX}",
    )
    parser.add_argument(
        "--digits",
        type=int,
        default=3,
        help="Decimal digits for Kendall's W in the LaTeX table. Default: 3",
    )
    return parser.parse_args()


def tie_correction(ranks: list[float]) -> float:
    counts: dict[float, int] = {}
    for rank in ranks:
        counts[rank] = counts.get(rank, 0) + 1
    return sum(count * count * count - count for count in counts.values() if count > 1)


def kendall_w(rankings: list[list[float]]) -> tuple[float, float, float]:
    if not rankings:
        raise ValueError("rankings must not be empty")
    n = len(rankings[0])
    m = len(rankings)
    if n < 2 or m < 2:
        raise ValueError("Kendall's W needs at least two objects and two raters")
    if any(len(ranking) != n for ranking in rankings):
        raise ValueError("all rankings must have the same length")

    rank_sums = [sum(ranking[idx] for ranking in rankings) for idx in range(n)]
    mean_rank_sum = m * (n + 1) / 2.0
    s_value = sum((rank_sum - mean_rank_sum) ** 2 for rank_sum in rank_sums)
    tie_sum = sum(tie_correction(ranking) for ranking in rankings)
    denominator = m * m * (n * n * n - n) - m * tie_sum
    if denominator <= 0:
        return math.nan, math.nan, math.nan

    w_value = 12.0 * s_value / denominator
    chi_square = m * (n - 1) * w_value
    p_value = chi2.sf(chi_square, n - 1)
    return w_value, chi_square, p_value


def compute_rows(data: dict[str, list[dict[str, object]]], spearman_module) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    model_order = ["Structure2Vec", "GGNN", "GIN", "SGFormer"]
    for metric_key, metric_label in METRICS:
        for task_idx, task in enumerate(TASKS):
            rankings: list[list[float]] = []
            for model in model_order:
                values = [float(row[metric_key][task_idx]) for row in data[model]]
                rankings.append(spearman_module.average_ranks(values))
            w_value, chi_square, p_value = kendall_w(rankings)
            rows.append(
                {
                    "metric": metric_label,
                    "task": task,
                    "kendall_w": f"{w_value:.6f}",
                    "chi_square": f"{chi_square:.6f}",
                    "df": "12",
                    "p_value": f"{p_value:.6g}",
                    "n_backbones": "4",
                    "n_representations": "13",
                }
            )
    return rows


def write_csv(rows: list[dict[str, str]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "metric",
        "task",
        "kendall_w",
        "chi_square",
        "df",
        "p_value",
        "n_backbones",
        "n_representations",
    ]
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def format_p_value(value: float) -> str:
    if value < 0.001:
        return r"$<$0.001"
    return f"{value:.3f}"


def write_tex(rows: list[dict[str, str]], output: Path, digits: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    rows_by_metric = {
        metric_label: {row["task"]: row for row in rows if row["metric"] == metric_label}
        for _, metric_label in METRICS
    }
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Cross-backbone ranking concordance measured by Kendall's $W$ over the rankings of 13 graph/feature configurations under 4 backbones (Structure2Vec, GGNN, GIN, SGFormer). $W=1$ indicates perfect agreement.}",
        r"\label{tab:kendall-w}",
        r"\footnotesize",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Metric & Statistic & XA & XC & XO & XA+XO & XC+XO & XA+XC+XO \\",
        r"\midrule",
    ]
    for metric_idx, (_, metric_label) in enumerate(METRICS):
        by_task = rows_by_metric[metric_label]
        w_values = [f"{float(by_task[task]['kendall_w']):.{digits}f}" for task in TASKS]
        p_values = [format_p_value(float(by_task[task]["p_value"])) for task in TASKS]
        if metric_idx:
            lines.append(r"\addlinespace")
        lines.extend(
            [
                metric_label + " & Kendall's $W$ & " + " & ".join(w_values) + r" \\",
                r" & $p$-value ($\chi^2$) & " + " & ".join(p_values) + r" \\",
            ]
        )
    lines.extend(
        [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        ]
    )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    spearman_module = load_spearman_module()
    data = spearman_module.parse_latex_table(args.table)
    spearman_module.validate_data(data)
    rows = compute_rows(data, spearman_module)
    write_csv(rows, args.output)
    write_tex(rows, args.tex_output, args.digits)


if __name__ == "__main__":
    main()
