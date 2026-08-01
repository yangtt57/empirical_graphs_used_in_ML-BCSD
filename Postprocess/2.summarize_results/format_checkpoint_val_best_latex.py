#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Format checkpoint summary presentation CSVs as a paper-style LaTeX table."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import NamedTuple

import pandas as pd


GNN_ORDER = [
    ("s2v", "Structure2Vec"),
    ("ggnn", "GGNN"),
    ("gin", "GIN"),
    ("sgformer", "SGFormer"),
]

TASK_ORDER = ["xa", "xc", "xo", "xa+xo", "xc+xo", "xa+xc+xo"]
METRICS = [("MRR@P10000", "MRR"), ("Recall_1@P10000", "Recall@1")]
MAX_RUNS = 10

ROW_DEFS = [
    ("A-CFG", "Manual", ["acfg-numerical"]),
    ("A-CFG", "BoW-opc", ["acfg-opc200", "acfg-opcxxx"]),
    ("A-CFG", "W2V+Attn", ["acfg-i2v", "acfg-i2v-attn"]),
    ("A-CFG", "W2V+RNN", ["acfg-i2v-rnn"]),
    ("A-CFG", "HBMP", ["acfg-hbmp"]),
    ("M-CFG", "BoW-opc", ["acfg-opcxxx-microcode"]),
    ("P-CFG", "BoW-opc", ["acfg-opcxxx-pcode"]),
    ("P-DFG", "ToK-opc", ["dfg-opcxxx"]),
    ("P-DDSG", "BoW-opc", ["ddsg-opcxxx"]),
    ("M-LSFG", "BoW-opc", ["lsfg-opcxxx"]),
    ("P-PDG", "ToK-opc", ["pdg-opcxxx"]),
    ("A-BDG", "BoW-opc", ["bdg-opcxxx"]),
    ("P-SOG", "ToK-opc", ["sog-opcxxx"]),
]


class CellStats(NamedTuple):
    mean: float
    std: float | None
    n: int | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a paper-style LaTeX table from val_best checkpoint means.",
    )
    parser.add_argument(
        "summary_dir",
        nargs="?",
        type=Path,
        default=Path("Postprocess/2.summarize_results/checkpoint_summary_analysis"),
        help="Directory produced by analyze_checkpoint_summary_results.py.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output .tex path. Default: <summary_dir>/checkpoint_pool10000_val_best_table.tex",
    )
    parser.add_argument(
        "--digits",
        type=int,
        default=3,
        help="Decimal digits for table values. Default: 3",
    )
    parser.add_argument(
        "--input-suffix",
        default="",
        help=(
            "Optional suffix appended to checkpoint raw directories and presentation CSV stems, "
            "for example '_valbest' reads raw_pool10000_gin_valbest/"
            "checkpoint_pool10000_gin_valbest_presentation.csv."
        ),
    )
    return parser.parse_args()


def canonical_experiment(experiment: str, family: str) -> str:
    suffix = f"-{family}"
    if experiment.endswith(suffix):
        experiment = experiment[: -len(suffix)]
    if experiment == "acfg-i2v-attn":
        return "acfg-i2v"
    if experiment == "acfg-opcxxx":
        return "acfg-opc200"
    return experiment


def load_tables(summary_dir: Path, input_suffix: str = "") -> pd.DataFrame:
    frames = []
    for family, _label in GNN_ORDER:
        path = (
            summary_dir
            / f"raw_pool10000_{family}{input_suffix}"
            / f"checkpoint_pool10000_{family}{input_suffix}_presentation.csv"
        )
        if not path.is_file():
            continue
        df = pd.read_csv(path)
        df["gnn_family"] = family
        df["canonical_experiment"] = df["experiment"].map(lambda value: canonical_experiment(str(value), family))
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no presentation CSVs found under {summary_dir} with suffix {input_suffix!r}")
    return pd.concat(frames, ignore_index=True)


def load_raw_stats(summary_dir: Path, input_suffix: str = "") -> pd.DataFrame:
    frames = []
    for family, _label in GNN_ORDER:
        path = (
            summary_dir
            / f"raw_pool10000_{family}{input_suffix}"
            / f"checkpoint_pool10000_{family}{input_suffix}_raw_long.csv"
        )
        if not path.is_file():
            continue
        df = pd.read_csv(path)
        df = df[df["checkpoint"] == "val_best"].copy()
        if df.empty:
            continue
        df["gnn_family"] = family
        df["canonical_experiment"] = df["experiment"].map(lambda value: canonical_experiment(str(value), family))
        df = df.sort_values(
            ["task_key", "canonical_experiment", "metric", "model_name", "repeat_index"],
            kind="mergesort",
        )
        df = df.groupby(
            ["gnn_family", "canonical_experiment", "metric", "task_key"],
            as_index=False,
            group_keys=False,
        ).head(MAX_RUNS)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no raw-long CSVs found under {summary_dir} with suffix {input_suffix!r}")

    raw = pd.concat(frames, ignore_index=True)
    out = (
        raw.groupby(["gnn_family", "canonical_experiment", "metric", "task_key"], dropna=False)["value"]
        .agg(mean="mean", std="std", n="count")
        .reset_index()
    )
    out.loc[out["n"] <= 1, "std"] = 0.0
    return out


def build_lookup(df: pd.DataFrame) -> dict[tuple[str, str, str, str], CellStats]:
    lookup = {}
    if {"mean", "std", "n"}.issubset(df.columns):
        for row in df.itertuples(index=False):
            key = (row.gnn_family, row.canonical_experiment, row.metric, row.task_key)
            lookup[key] = CellStats(float(row.mean), float(row.std), int(row.n))
    else:
        for row in df.itertuples(index=False):
            key = (row.gnn_family, row.canonical_experiment, row.metric, row.task_key)
            lookup[key] = CellStats(float(row.val_best_mean), None, int(row.val_best_n))
    return lookup


def row_value(
    lookup: dict[tuple[str, str, str, str], CellStats],
    family: str,
    aliases: list[str],
    metric: str,
    task: str,
) -> float | None:
    stats = row_stats(lookup, family, aliases, metric, task)
    return stats.mean if stats is not None else None


def row_stats(
    lookup: dict[tuple[str, str, str, str], CellStats],
    family: str,
    aliases: list[str],
    metric: str,
    task: str,
) -> CellStats | None:
    for alias in aliases:
        stats = lookup.get((family, alias, metric, task))
        if stats is not None:
            return stats
    return None


def best_second_sets(
    lookup: dict[tuple[str, str, str, str], CellStats],
    family: str,
    present_rows: list[tuple[str, str, list[str]]],
) -> dict[tuple[str, str], tuple[float | None, float | None]]:
    out = {}
    for metric, _metric_label in METRICS:
        for task in TASK_ORDER:
            values = [
                value
                for _graph, _feat, aliases in present_rows
                if (value := row_value(lookup, family, aliases, metric, task)) is not None
            ]
            unique = sorted(set(values), reverse=True)
            out[(metric, task)] = (
                unique[0] if len(unique) >= 1 else None,
                unique[1] if len(unique) >= 2 else None,
            )
    return out


def format_stats_cell(stats: CellStats | None, best: float | None, second: float | None, digits: int) -> str:
    if stats is None or pd.isna(stats.mean):
        return "--"
    text = f"{stats.mean:.{digits}f}"
    if stats.std is not None and not pd.isna(stats.std):
        text = rf"{text}{{\scriptsize$\pm${stats.std:.{digits}f}}}"
    if best is not None and stats.mean == best:
        return rf"\best{{{text}}}"
    if second is not None and stats.mean == second:
        return rf"\second{{{text}}}"
    return text


def latex_row(
    graph: str,
    feat: str,
    aliases: list[str],
    family: str,
    lookup: dict[tuple[str, str, str, str], CellStats],
    ranks: dict[tuple[str, str], tuple[float | None, float | None]],
    digits: int,
    graph_prefix: str,
) -> str:
    cells = []
    for metric, _metric_label in METRICS:
        for task in TASK_ORDER:
            stats = row_stats(lookup, family, aliases, metric, task)
            best, second = ranks[(metric, task)]
            cells.append(format_stats_cell(stats, best, second, digits))
    return f"{graph_prefix} & {feat} & " + " & ".join(cells[:6]) + " && " + " & ".join(cells[6:]) + r" \\"


def present_rows_for_family(lookup: dict[tuple[str, str, str, str], CellStats], family: str) -> list[tuple[str, str, list[str]]]:
    if any(key[0] == family for key in lookup):
        return ROW_DEFS
    return []


def render_table(df: pd.DataFrame, digits: int) -> str:
    lookup = build_lookup(df)
    lines = [
        r"% Requires: \usepackage{pdflscape,longtable,booktabs,makecell,multirow,graphicx}",
        r"\begin{landscape}",
        r"\scriptsize",
        r"\centering",
        r"    \renewcommand{\arraystretch}{0.95}",
        r"    \setlength{\tabcolsep}{1.6pt}",
        r"    \begin{longtable}{@{}c l l *{6}{c} c *{6}{c}@{}}",
        r"        \caption{Historical server-side val-best candidate results on Dataset-1 for XA, XO, XC, XA+XO, XC+XO and XA+XC+XO subtasks ($poolsize=10,000$). Values are mean{\scriptsize$\pm$std} over available retained observations, capped at 10 per cell; repeated indices across split jobs may not denote independent runs. \textbf{Bold} indicates the best mean performance, and \underline{underlined} indicates the second-best mean within each GNN block.}",
        r"        \label{tab:checkpoint_val_best_results_10k}\\",
        r"        \toprule",
        r"        & & & \multicolumn{6}{c}{\textbf{MRR}} & \phantom{a} & \multicolumn{6}{c}{\textbf{Recall@1}} \\",
        r"        \cmidrule(lr){4-9} \cmidrule(lr){11-16}",
        r"        \textbf{GNN} & \textbf{Graph} & \textbf{Feat.} &",
        r"        \textbf{XA} & \textbf{XC} & \textbf{XO} & \textbf{XA+XO} & \textbf{XC+XO} & \makecell{\textbf{XA+}\\ \textbf{XC+XO}} &&",
        r"        \textbf{XA} & \textbf{XC} & \textbf{XO} & \textbf{XA+XO} & \textbf{XC+XO} & \makecell{\textbf{XA+}\\ \textbf{XC+XO}} \\",
        r"        \midrule \midrule",
        r"        \endfirsthead",
        r"        \toprule",
        r"        & & & \multicolumn{6}{c}{\textbf{MRR}} & \phantom{a} & \multicolumn{6}{c}{\textbf{Recall@1}} \\",
        r"        \cmidrule(lr){4-9} \cmidrule(lr){11-16}",
        r"        \textbf{GNN} & \textbf{Graph} & \textbf{Feat.} &",
        r"        \textbf{XA} & \textbf{XC} & \textbf{XO} & \textbf{XA+XO} & \textbf{XC+XO} & \makecell{\textbf{XA+}\\ \textbf{XC+XO}} &&",
        r"        \textbf{XA} & \textbf{XC} & \textbf{XO} & \textbf{XA+XO} & \textbf{XC+XO} & \makecell{\textbf{XA+}\\ \textbf{XC+XO}} \\",
        r"        \midrule \midrule",
        r"        \endhead",
        r"        \midrule",
        r"        \multicolumn{16}{r}{\emph{Continued on next page}} \\",
        r"        \endfoot",
        r"        \bottomrule",
        r"        \endlastfoot",
    ]

    first_family = True
    for family, label in GNN_ORDER:
        present_rows = present_rows_for_family(lookup, family)
        if not present_rows:
            continue
        if not first_family:
            lines.extend([r"        \midrule", r"        \midrule"])
        first_family = False

        ranks = best_second_sets(lookup, family, present_rows)
        acfg_count = sum(1 for graph, _feat, _aliases in present_rows if graph == "A-CFG")
        wrote_acfg_rule = False
        for idx, (graph, feat, aliases) in enumerate(present_rows):
            if idx == 0:
                gnn_prefix = rf"        \multirow{{{len(present_rows)}}}{{*}}{{\rotatebox{{90}}{{\textbf{{{label}}}}}}}"
            else:
                gnn_prefix = "       "

            if graph == "A-CFG":
                if idx == 0:
                    graph_prefix = rf"{gnn_prefix} & \multirow{{{acfg_count}}}{{*}}{{A-CFG}}"
                else:
                    graph_prefix = f"{gnn_prefix} &"
            else:
                if not wrote_acfg_rule:
                    lines.append(r"        \cmidrule{2-16}")
                    wrote_acfg_rule = True
                graph_prefix = f"{gnn_prefix} & {graph}"

            lines.append("        " + latex_row(graph, feat, aliases, family, lookup, ranks, digits, graph_prefix).lstrip())

    lines.extend(
        [
            r"    \end{longtable}",
            r"\footnotesize",
            r"\emph{Notes.} {CFG}: Control Flow Graph. {DFG}: Data Flow Graph. {DDSG}: Data Dependency Slicing Graph. "
            r"{LSFG}: Labeled Semantics Flow Graph. {PDG}: Program Dependence Graph. {BDG}: Binary Disassembly Graph. "
            r"{SOG}: Semantic-Oriented Graph. Standard deviations are computed from the available val-best runs after capping each cell at 10 runs.",
            r"\end{landscape}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    summary_dir = args.summary_dir.resolve()

    output = args.output
    if output is None:
        output = summary_dir / "checkpoint_pool10000_val_best_table.tex"
    else:
        output = output.resolve()

    try:
        df = load_raw_stats(summary_dir, args.input_suffix)
    except FileNotFoundError:
        df = load_tables(summary_dir, args.input_suffix)
    table = render_table(df, args.digits)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(table, encoding="utf-8")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
