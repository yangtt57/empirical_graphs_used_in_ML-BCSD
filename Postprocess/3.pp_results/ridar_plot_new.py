#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Radar plots: Dataset-1 vs Dataset-2 for GGNN + Structure2Vec.

Axes exclude any subtask that includes XC (only XA, XO, XA+XO).
Each subplot is one fixed graph/representation row (see RADAR_ROW_INDICES).

Default data source: val-best LaTeX tables (same numbers as the paper tables), e.g.:
  Postprocess/2.summarize_results/checkpoint_summary_analysis_full/checkpoint_pool10000_val_best_table.tex
  Postprocess/2.summarize_results/checkpoint_summary_analysis_dataset2/checkpoint_pool10000_val_best_table.tex
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Graph rows (same convention as checkpoint LaTeX tables)
# ---------------------------------------------------------------------------
ROW_DEFS: list[tuple[str, str, list[str]]] = [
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

# One subplot per index (default: A-CFG HBMP + 8 graph types)
RADAR_ROW_INDICES = [4, 5, 6, 7, 8, 9, 10, 11, 12]

# Subtasks without XC for radar axes (order: XA, XO, XA+XO)
TASK_KEYS = ["xa", "xo", "xa+xo"]

BACKBONES = [("ggnn", "GGNN"), ("s2v", "Structure2Vec")]

# Unique graph column labels in table order (for substring match)
GRAPH_LABELS = list(dict.fromkeys(g[0] for g in ROW_DEFS))

_REPO_ROOT = Path(
    os.environ.get("MLBCSD_CODE_ROOT", Path(__file__).resolve().parents[2])
).expanduser()
_RESULTS_ROOT = Path(
    os.environ.get("MLBCSD_RESULTS_ROOT", _REPO_ROOT / "Outputs")
).expanduser()
_DEFAULT_TEX_DS1 = (
    _REPO_ROOT
    / "Postprocess/2.summarize_results/checkpoint_summary_analysis_full/checkpoint_pool10000_val_best_table.tex"
)
_DEFAULT_TEX_DS2 = (
    _REPO_ROOT
    / "Postprocess/2.summarize_results/checkpoint_summary_analysis_dataset2/checkpoint_pool10000_val_best_table.tex"
)

_TS = re.compile(r"--\d{4}_\d{6}$")


def detect_backbone(model_name: str) -> str | None:
    n = model_name.lower()
    if "s2v_net" in n or re.search(r"[-_]s2v(?:_net)?(?:--|$)", n):
        return "s2v"
    if "ggnn" in n:
        return "ggnn"
    return None


def detect_backbone_dataset2(model_name: str) -> str:
    """Dataset-2 summaries: names without an ``-s2v``/s2v_net suffix count as GGNN."""
    n = model_name.lower()
    if "s2v_net" in n or re.search(r"[-_]s2v(?:_net)?(?:--|$)", n):
        return "s2v"
    return "ggnn"


def match_row(model_name: str) -> tuple[str, str, list[str]] | None:
    mn = model_name.lower()
    best: tuple[str, str, list[str]] | None = None
    best_len = -1
    for graph, feat, aliases in ROW_DEFS:
        for al in aliases:
            a = al.lower()
            if a in mn and len(al) > best_len:
                best = (graph, feat, aliases)
                best_len = len(al)
    return best


def normalize_model_name(raw: str) -> str:
    return _TS.sub("", raw.strip())


# ---------------------------------------------------------------------------
# Parse val-best LaTeX tables (Dataset-1 wide layout vs Dataset-2 compact layout)
# ---------------------------------------------------------------------------


def strip_latex_value(cell: str) -> str:
    cell = cell.strip()
    cell = re.sub(r"\\(?:best|second)\{([^{}]+)\}", r"\1", cell)
    return cell


def extract_number(cell: str) -> float | None:
    cell = strip_latex_value(cell)
    if cell == "--" or cell == "—":
        return None
    match = re.search(r"(?<![A-Za-z0-9])([0-9]+\.[0-9]+)", cell)
    if not match:
        return None
    return float(match.group(1))


def clean_feat(cell: str) -> str:
    cell = cell.strip()
    cell = re.sub(r"\\[A-Za-z]+\{[^{}]*\}", "", cell)
    return cell.strip()


def parse_graph_cell(cell: str) -> str | None:
    for label in GRAPH_LABELS:
        if label in cell:
            return label
    return None


def split_tex_tabular_row(line: str) -> list[str]:
    line = line.strip()
    if line.endswith(r"\\"):
        line = line[:-2].strip()
    return [c.strip() for c in line.split("&")]


def lookup_from_ds2_tex(
    path: Path,
    metric: str,
) -> dict[tuple[str, tuple[str, str], str], float]:
    """Dataset-2 table: 3 MRR + 3 Recall per row (no XC tasks). metric: MRR@P10000 or Recall_1@P10000."""
    use_recall = metric.startswith("Recall")
    text = path.read_text(encoding="utf-8")
    current_bb: str | None = None
    current_graph: str | None = None
    lookup: dict[tuple[str, tuple[str, str], str], float] = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if "textbf{Structure2Vec}" in line and "rotatebox" in line:
            current_bb = "s2v"
        elif "textbf{GGNN}" in line and "rotatebox" in line:
            current_bb = "ggnn"
        elif "textbf{GIN}" in line or "textbf{SGFormer}" in line:
            break

        if current_bb is None or "&" not in line or not line.endswith(r"\\"):
            continue
        if "toprule" in line or "midrule" in line or "cmidrule" in line or "textbf{GNN}" in line:
            continue

        cells = split_tex_tabular_row(line)
        if len(cells) < 10:
            continue

        gcell = cells[1]
        graph = parse_graph_cell(gcell)
        if graph is not None:
            current_graph = graph
        elif current_graph is None:
            continue

        feat = clean_feat(cells[2])
        if not feat:
            continue

        # [3:6] MRR, [7:10] Recall (index 6 empty from &&)
        mrr_triple = [extract_number(cells[i]) for i in range(3, 6)]
        rec_triple = [extract_number(cells[i]) for i in range(7, 10)]
        triple = rec_triple if use_recall else mrr_triple

        row_key = (current_graph, feat)
        for i, tk in enumerate(TASK_KEYS):
            v = triple[i]
            if v is not None:
                lookup[(current_bb, row_key, tk)] = v
    return lookup


def lookup_from_ds1_tex(
    path: Path,
    metric: str,
) -> dict[tuple[str, tuple[str, str], str], float]:
    """Dataset-1 table: 6 MRR + 6 Recall; keep XA(0), XO(2), XA+XO(3), skip XC*."""
    use_recall = metric.startswith("Recall")
    text = path.read_text(encoding="utf-8")
    current_bb: str | None = None
    current_graph: str | None = None
    lookup: dict[tuple[str, tuple[str, str], str], float] = {}
    # positions within 6-wide block: XA, XO, XA+XO
    keep_idx = [0, 2, 3]

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if "textbf{Structure2Vec}" in line and "rotatebox" in line:
            current_bb = "s2v"
        elif "textbf{GGNN}" in line and "rotatebox" in line:
            current_bb = "ggnn"
        elif "textbf{GIN}" in line and "rotatebox" in line:
            break

        if current_bb is None or "&" not in line or not line.endswith(r"\\"):
            continue
        if "toprule" in line or "textbf{GNN}" in line:
            continue

        cells = split_tex_tabular_row(line)
        if len(cells) < 16:
            continue

        gcell = cells[1]
        graph = parse_graph_cell(gcell)
        if graph is not None:
            current_graph = graph
        elif current_graph is None:
            continue

        feat = clean_feat(cells[2])
        if not feat:
            continue

        six_mrr = [extract_number(cells[i]) for i in range(3, 9)]
        six_rec = [extract_number(cells[i]) for i in range(10, 16)]
        block = six_rec if use_recall else six_mrr
        triple = [block[i] for i in keep_idx]
        row_key = (current_graph, feat)
        for i, tk in enumerate(TASK_KEYS):
            v = triple[i]
            if v is not None:
                lookup[(current_bb, row_key, tk)] = v
    return lookup


def load_long_for_summaries(
    exps_root: Path,
    task_to_filename: dict[str, str],
    metric_col: str,
    *,
    dataset: str = "ds1",
) -> pd.DataFrame:
    rows_out: list[dict] = []
    for task_key, fname in task_to_filename.items():
        path = exps_root / fname
        if not path.is_file():
            print(f"warn: missing {path}", file=sys.stderr)
            continue
        df = pd.read_csv(path)
        if "model_name" not in df.columns or metric_col not in df.columns:
            print(f"warn: bad columns in {path}", file=sys.stderr)
            continue
        for _i, row in df.iterrows():
            name = normalize_model_name(str(row["model_name"]))
            if dataset == "ds2":
                bb = detect_backbone_dataset2(name)
            else:
                bb = detect_backbone(name)
                if bb not in {"s2v", "ggnn"}:
                    continue
            mr = match_row(name)
            if mr is None:
                continue
            graph, feat, _aliases = mr
            rows_out.append(
                {
                    "task_key": task_key,
                    "backbone": bb,
                    "graph": graph,
                    "feat": feat,
                    "row_key": (graph, feat),
                    "value": float(row[metric_col]),
                }
            )
    if not rows_out:
        raise RuntimeError(f"no rows loaded from {exps_root} (check paths and model_name patterns).")
    return pd.DataFrame(rows_out)


def mean_lookup(df_long: pd.DataFrame) -> dict[tuple[str, tuple[str, str], str], float]:
    g = df_long.groupby(["backbone", "row_key", "task_key"], as_index=False)["value"].mean()
    out: dict[tuple[str, tuple[str, str], str], float] = {}
    for r in g.itertuples(index=False):
        out[(r.backbone, r.row_key, r.task_key)] = float(r.value)
    return out


def get_value(
    lookup: dict[tuple[str, tuple[str, str], str], float],
    backbone: str,
    row_key: tuple[str, str],
    task_key: str,
    fill: float,
    scale: float,
) -> float:
    v = lookup.get((backbone, row_key, task_key))
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return fill * scale
    return float(v) * scale


def build_vectors_for_row(
    lookup: dict[tuple[str, tuple[str, str], str], float],
    row_key: tuple[str, str],
    fill: float,
    scale: float,
) -> list[float]:
    """GGNN (3 tasks) + S2V (3 tasks), tasks = xa, xo, xa+xo."""
    vec: list[float] = []
    for bb, _ in BACKBONES:
        for tk in TASK_KEYS:
            vec.append(get_value(lookup, bb, row_key, tk, fill, scale))
    return vec


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Radar plots Dataset-1 vs Dataset-2 (no XC subtasks on axes).")
    p.add_argument(
        "--data-source",
        choices=["tex", "csv"],
        default="tex",
        help="Read checkpoint_pool10000_val_best_table.tex (tex) or collect_stats CSVs (csv). Default: tex",
    )
    p.add_argument(
        "--tex-ds1",
        type=Path,
        default=_DEFAULT_TEX_DS1,
        help="Dataset-1 val-best LaTeX table (full 6-task + XC columns).",
    )
    p.add_argument(
        "--tex-ds2",
        type=Path,
        default=_DEFAULT_TEX_DS2,
        help="Dataset-2 val-best LaTeX table (3-task, e.g. checkpoint_summary_analysis_dataset2).",
    )
    p.add_argument(
        "--exps-root-ds1",
        type=Path,
        default=_RESULTS_ROOT / "EXPs",
        help="[csv only] EXPs root with summary_*_Ds1_*_MRR_Recall_max.csv",
    )
    p.add_argument(
        "--exps-root-ds2",
        type=Path,
        default=None,
        help="[csv only] EXPs root for Dataset-2 summaries (default: same as --exps-root-ds1)",
    )
    p.add_argument(
        "--metric",
        choices=["Recall_1@P10000", "MRR@P10000"],
        default="Recall_1@P10000",
        help="Which block to plot: Recall@1 or MRR (tex: read from table columns; csv: CSV column name).",
    )
    p.add_argument(
        "--scale",
        type=float,
        default=100.0,
        help="Multiply raw metric by this (default 100 for 0–1 recall/mrr → percentage).",
    )
    p.add_argument(
        "--fill-missing",
        type=float,
        default=0.0,
        help="Value when a (backbone, graph, task) cell is missing after aggregation.",
    )
    p.add_argument("-o", "--output", type=Path, default=Path("ridar_plot_enhanced.pdf"))
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--show", action="store_true", help="Call plt.show() at the end.")
    return p.parse_args()


def fname_ds1(task: str) -> str:
    return f"summary_{task}-1000-10000_Ds1_MRR_Recall_max.csv"


def fname_ds2(task: str) -> str:
    return f"summary_Dataset-2_{task}-1000-10000_Ds2_MRR_Recall_max.csv"


# ---------------------------------------------------------------------------
# Plotting (legacy layout, adapted to N = 2 * len(TASK_KEYS) axes)
# ---------------------------------------------------------------------------

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans", "sans-serif"]
plt.rcParams["font.weight"] = "normal"


def draw_custom_radar(ax, data_list, feature_labels, group_labels, group_colors):
    categories = feature_labels
    n_cat = len(categories)

    angles = np.linspace(0, 2 * np.pi, n_cat, endpoint=False).tolist()
    angles += angles[:1]

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    label_r = 108
    bar_inner_r = 113
    bar_width = 8
    group_label_r = 128

    if n_cat % len(group_labels) != 0:
        raise ValueError("feature count must divide number of backbone groups evenly.")

    items_per_group = n_cat // len(group_labels)

    for i, group_name in enumerate(group_labels):
        width = 2 * np.pi / len(group_labels)
        bar_center = (i * np.pi) + (np.pi / 2)

        ax.bar(
            bar_center,
            bar_width,
            width=width,
            bottom=bar_inner_r,
            color=group_colors[i],
            alpha=0.85,
            edgecolor="white",
            linewidth=1.5,
        )

        deg = np.degrees(bar_center)
        rot_angle = -90 if i == 0 else 90

        ax.text(
            bar_center,
            group_label_r,
            group_name,
            color=group_colors[i],
            fontweight="bold",
            fontsize=17,
            ha="center",
            va="center",
            rotation=rot_angle,
        )

    styles = [
        {"c": "#8FBC8F", "ls": "-", "m": "o", "fill": "#8FBC8F"},
        {"c": "#4682B4", "ls": "--", "m": "^", "fill": "#4682B4"},
    ]

    for idx, values in enumerate(data_list):
        val_plot = values + values[:1]
        style = styles[idx % len(styles)]

        ax.plot(
            angles,
            val_plot,
            color=style["c"],
            linewidth=2.5,
            linestyle=style["ls"],
            marker=style["m"],
            markersize=6,
            markerfacecolor="white",
            markeredgewidth=2.0,
            markeredgecolor=style["c"],
        )
        ax.fill(angles, val_plot, color=style["fill"], alpha=0.15)

    ax.set_xticklabels([])

    ax.set_ylim(0, 130)

    for idx, angle in enumerate(angles[:-1]):
        label_text = feature_labels[idx]
        deg = np.degrees(angle)
        visual_deg = (90 - deg) % 360
        rotation = visual_deg + 90

        if 90 < visual_deg < 270:
            rotation = visual_deg + 90

        ax.text(angle, label_r, label_text, ha="center", va="center", fontsize=14, fontweight="bold", rotation=rotation)

    plt.yticks(
        [20, 40, 60, 80],
        ["20", "40", "60", "80"],
        color="#333333",
        size=12,
        fontweight="bold",
    )
    ax.tick_params(axis="y", pad=8, labelsize=12, colors="#333333")
    ax.set_rlabel_position(75)

    ax.yaxis.grid(True, color="#CCCCCC", linestyle="--", linewidth=1.0)
    ax.xaxis.grid(True, color="#CCCCCC", linestyle="-", linewidth=1.0)
    ax.spines["polar"].set_visible(False)


def main() -> int:
    args = parse_args()

    if args.data_source == "tex":
        p1 = args.tex_ds1.resolve()
        p2 = args.tex_ds2.resolve()
        if not p1.is_file():
            print(f"error: missing Dataset-1 tex: {p1}", file=sys.stderr)
            return 1
        if not p2.is_file():
            print(f"error: missing Dataset-2 tex: {p2}", file=sys.stderr)
            return 1
        lk1 = lookup_from_ds1_tex(p1, args.metric)
        lk2 = lookup_from_ds2_tex(p2, args.metric)
        print(f"tex lookup: Dataset-1 cells={len(lk1)} Dataset-2 cells={len(lk2)}", file=sys.stderr)
    else:
        ds1_root = args.exps_root_ds1.resolve()
        ds2_root = (args.exps_root_ds2 or args.exps_root_ds1).resolve()
        task_files_ds1 = {t: fname_ds1(t) for t in TASK_KEYS}
        task_files_ds2 = {t: fname_ds2(t) for t in TASK_KEYS}
        long1 = load_long_for_summaries(ds1_root, task_files_ds1, args.metric, dataset="ds1")
        long2 = load_long_for_summaries(ds2_root, task_files_ds2, args.metric, dataset="ds2")
        lk1 = mean_lookup(long1)
        lk2 = mean_lookup(long2)

    n_axes = len(TASK_KEYS) * len(BACKBONES)
    feature_labels = [f"A{i}" for i in range(1, len(TASK_KEYS) + 1)] * len(BACKBONES)
    legend_note = (
        "A1: XA\n"
        "A2: XO\n"
        "A3: XA+XO"
    )

    colors_groups = ["#FF7F50", "#4169E1"]
    group_names = [lab for _key, lab in BACKBONES]

    fig = plt.figure(figsize=(20, 7.5), dpi=args.dpi)

    subplot_titles: list[str] = []
    for ri in RADAR_ROW_INDICES:
        graph, feat, _a = ROW_DEFS[ri]
        subplot_titles.append(graph)

    for i, ri in enumerate(RADAR_ROW_INDICES):
        ax = fig.add_subplot(2, 5, i + 1, projection="polar")
        row_key = (ROW_DEFS[ri][0], ROW_DEFS[ri][1])
        d1 = build_vectors_for_row(lk1, row_key, args.fill_missing, args.scale)
        d2 = build_vectors_for_row(lk2, row_key, args.fill_missing, args.scale)
        draw_custom_radar(ax, [d1, d2], feature_labels, group_names, colors_groups)
        ax.set_title(subplot_titles[i], y=-0.15, fontsize=18, fontweight="bold")

    ax_legend = fig.add_subplot(2, 5, 10)
    ax_legend.axis("off")

    from matplotlib.lines import Line2D

    legend_elements = [
        Line2D(
            [0],
            [0],
            color="#8FBC8F",
            linewidth=3,
            linestyle="-",
            marker="o",
            markersize=8,
            markerfacecolor="white",
            markeredgewidth=2,
            label="Dataset-1",
        ),
        Line2D(
            [0],
            [0],
            color="#4682B4",
            linewidth=3,
            linestyle="--",
            marker="^",
            markersize=8,
            markerfacecolor="white",
            markeredgewidth=2,
            label="Dataset-2",
        ),
    ]

    legend1 = ax_legend.legend(
        handles=legend_elements,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.8),
        frameon=True,
        fontsize=18,
        framealpha=0.9,
        edgecolor="#CCCCCC",
        fancybox=True,
        shadow=True,
    )

    for text in legend1.get_texts():
        text.set_fontweight("bold")
        text.set_fontsize(18)

    ax_legend.text(
        0.5,
        0.4,
        legend_note,
        ha="center",
        va="top",
        fontsize=14,
        fontweight="bold",
        color="#222222",
        transform=ax_legend.transAxes,
        linespacing=1.45,
    )

    plt.subplots_adjust(wspace=0.02, hspace=0.25, left=0.02, right=0.98, top=0.96, bottom=0.04)

    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, bbox_inches="tight", dpi=args.dpi, format=out.suffix.lstrip(".") or "pdf")
    print(f"wrote {out} ({args.metric}, axes={TASK_KEYS}, N={n_axes})")
    if args.show:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
