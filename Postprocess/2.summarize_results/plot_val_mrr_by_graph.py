#!/usr/bin/env python3
"""Plot validation MRR curves from val_mrr_by_graph.csv."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from exps_model_filter import infer_model_from_experiment_dirname, normalize_model_filter


EPOCH_COL_RE = re.compile(r"^val_mrr_ep(\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot validation MRR by epoch and highlight epoch 19, best "
            "validation, and epoch 49 on every curve."
        ),
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("val_mrr_by_graph.csv"),
        help="Input CSV path. Default: val_mrr_by_graph.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("val_mrr_by_graph_curves.png"),
        help="Output figure path. Default: val_mrr_by_graph_curves.png",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path("val_mrr_by_graph_highlights.csv"),
        help="CSV path for highlighted values. Use '' to disable.",
    )
    parser.add_argument(
        "--label-column",
        default="graph_type",
        help="Column used as curve label. Default: graph_type",
    )
    parser.add_argument(
        "--annotate",
        choices=("none", "best", "all"),
        default="none",
        help="Add value labels near highlighted points. Default: none",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Figure DPI. Default: 300",
    )
    parser.add_argument(
        "--model",
        action="append",
        metavar="NAME",
        help="Keep only rows whose graph name implies this model (same rules as aggregate_val_mrr_from_training_logs). "
        "Repeat to allow several. Omit to plot all rows.",
    )
    return parser.parse_args()


def epoch_columns(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    found: list[tuple[int, str]] = []
    for col in df.columns:
        match = EPOCH_COL_RE.match(col)
        if match:
            found.append((int(match.group(1)), col))
    if not found:
        raise ValueError("No columns matching val_mrr_ep<N> were found.")
    found.sort()
    epochs = np.array([epoch for epoch, _col in found], dtype=int)
    cols = [col for _epoch, col in found]
    return epochs, cols


def row_label(row: pd.Series, label_column: str, index: int) -> str:
    if label_column in row and pd.notna(row[label_column]) and str(row[label_column]):
        return str(row[label_column])
    for fallback in ("graph_type", "output_name", "object_path"):
        if fallback in row and pd.notna(row[fallback]) and str(row[fallback]):
            value = str(row[fallback])
            return Path(value).name if fallback == "object_path" else value
    return f"series-{index}"


def value_at_epoch(epochs: np.ndarray, values: np.ndarray, target: int) -> float:
    matches = np.where(epochs == target)[0]
    if len(matches) == 0:
        return float("nan")
    return float(values[matches[0]])


def annotate_point(
    ax: plt.Axes,
    x: int,
    y: float,
    text: str,
    color: str,
    offset: tuple[int, int],
) -> None:
    ax.annotate(
        text,
        xy=(x, y),
        xytext=offset,
        textcoords="offset points",
        fontsize=7,
        color=color,
        bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": color, "alpha": 0.75},
        arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6, "alpha": 0.7},
    )


def _infer_model_for_csv_row(row: pd.Series) -> str:
    for col in ("graph_type", "output_name", "object_path"):
        if col in row and pd.notna(row[col]) and str(row[col]).strip():
            name = str(row[col]).strip()
            if col == "object_path":
                name = Path(name).name
            return infer_model_from_experiment_dirname(name)
    return "ggnn"


def main() -> int:
    args = parse_args()
    df = pd.read_csv(args.input)
    model_filter = normalize_model_filter(args.model)
    if model_filter is not None and len(df):
        mask = df.apply(lambda r: _infer_model_for_csv_row(r) in model_filter, axis=1)
        df = df.loc[mask].reset_index(drop=True)
        if df.empty:
            print("No rows left after --model filter.", file=sys.stderr)
            return 1
    epochs, cols = epoch_columns(df)

    fig, ax = plt.subplots(figsize=(14, 8))
    colors = plt.get_cmap("tab20", max(len(df), 1))
    summaries: list[dict[str, object]] = []
    curve_handles: list[Line2D] = []
    curve_labels: list[str] = []

    for i, row in df.iterrows():
        label = row_label(row, args.label_column, i)
        values = pd.to_numeric(row[cols], errors="coerce").to_numpy(dtype=float)
        valid = ~np.isnan(values)
        if not valid.any():
            continue

        color = colors(i)
        (line,) = ax.plot(
            epochs[valid],
            values[valid],
            label=label,
            color=color,
            linewidth=1.8,
            alpha=0.85,
        )
        curve_handles.append(line)
        curve_labels.append(label)

        best_pos = int(np.nanargmax(values))
        best_epoch = int(epochs[best_pos])
        best_value = float(values[best_pos])
        ep19_value = value_at_epoch(epochs, values, 19)
        ep49_value = value_at_epoch(epochs, values, 49)

        if not np.isnan(ep19_value):
            ax.scatter(
                [19],
                [ep19_value],
                marker="o",
                s=58,
                facecolors="white",
                edgecolors=[color],
                linewidths=2.0,
                zorder=4,
            )
        ax.scatter(
            [best_epoch],
            [best_value],
            marker="*",
            s=150,
            color=[color],
            edgecolors="black",
            linewidths=0.45,
            zorder=5,
        )
        if not np.isnan(ep49_value):
            ax.scatter(
                [49],
                [ep49_value],
                marker="s",
                s=58,
                facecolors="white",
                edgecolors=[color],
                linewidths=2.0,
                zorder=4,
            )

        if args.annotate in ("best", "all"):
            annotate_point(
                ax,
                best_epoch,
                best_value,
                f"best e{best_epoch}: {best_value:.3f}",
                color,
                (6, 8),
            )
        if args.annotate == "all":
            if not np.isnan(ep19_value):
                annotate_point(ax, 19, ep19_value, f"e19: {ep19_value:.3f}", color, (6, -14))
            if not np.isnan(ep49_value):
                annotate_point(ax, 49, ep49_value, f"e49: {ep49_value:.3f}", color, (-64, -14))

        summaries.append(
            {
                "label": label,
                "epoch_19_val_mrr": ep19_value,
                "best_epoch": best_epoch,
                "best_val_mrr": best_value,
                "epoch_49_val_mrr": ep49_value,
            },
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MRR")
    ax.set_title("Validation MRR by Epoch")
    ax.set_xlim(float(np.nanmin(epochs)), float(np.nanmax(epochs)))
    ax.grid(True, linestyle="--", linewidth=0.55, alpha=0.35)

    marker_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="black",
            linestyle="None",
            markerfacecolor="white",
            markersize=8,
            label="19-epoch",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="black",
            linestyle="None",
            markersize=12,
            label="best-validation",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="black",
            linestyle="None",
            markerfacecolor="white",
            markersize=8,
            label="49-epoch",
        ),
    ]
    ax.legend(
        handles=marker_handles,
        loc="lower right",
        frameon=True,
        title="Highlighted points",
        fontsize=13,
        title_fontsize=13,
    )
    fig.legend(
        curve_handles,
        curve_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.028),
        ncol=4,
        frameon=False,
        title="Graph type",
        fontsize=13,
        title_fontsize=13,
    )

    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")

    if str(args.summary_output):
        pd.DataFrame(summaries).to_csv(args.summary_output, index=False)
        print(f"Wrote highlighted values to {args.summary_output}")
    print(f"Wrote figure to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
