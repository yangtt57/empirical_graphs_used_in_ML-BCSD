#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Plot stacked edge-type distributions from edge-type CSV summaries."""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

CODE_ROOT = Path(
    os.environ.get("MLBCSD_CODE_ROOT", Path(__file__).resolve().parents[2])
).expanduser()


plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 8
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["grid.alpha"] = 0.3


GRAPH_LABELS = {
    "acfg_opc": "A-CFG",
    "acfg_opc_microcode": "M-CFG",
    "acfg_opc_pcode": "P-CFG",
    "bdg_opc": "A-BDG",
    "ddsg_opc": "P-DDSG",
    "dfg_opc": "P-DFG",
    "lsfg_opc": "M-LSFG",
    "pdg_opc": "P-PDG",
    "sog_opc": "P-SOG",
}

GRAPH_ORDER = [
    "A-CFG",
    "M-CFG",
    "P-CFG",
    "P-DFG",
    "P-DDSG",
    "M-LSFG",
    "P-PDG",
    "A-BDG",
    "P-SOG",
]

THRESHOLD_ORDER = ["100%", "75%", "50%", "25%"]
THRESHOLD_VALUES = [1.0, 0.75, 0.5, 0.25]

EDGE_ORDER = [
    "cfg",
    "ctrl",
    "data",
    "semantic",
    "effect",
    "str & func",
]

EDGE_COLORS = {
    "cfg": ("#9AA6B2", "#6F7B86"),
    "ctrl": ("#8B9DC3", "#5B6D93"),
    "data": ("#F4A460", "#C47430"),
    "semantic": ("#90C987", "#5FA05A"),
    "effect": ("#DDA0DD", "#AA70AA"),
    "str & func": ("#87CEEB", "#4682B4"),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot edge-type stacked bars from old per-graph CSVs or new backbone CSV.")
    parser.add_argument("input", nargs="?", default=None,
                        help="CSV file or directory. Defaults to edge_types directory.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--prefix", default="semantic_component_analysis")
    parser.add_argument("--backbones", nargs="+", default=None)
    parser.add_argument("--graphs", nargs="+", default=None,
                        help="Graph names such as bdg_opc or display labels such as A-BDG.")
    parser.add_argument("--thresholds", nargs="+", type=float,
                        default=THRESHOLD_VALUES)
    parser.add_argument("--combined", action="store_true",
                        help="Also write one figure containing all selected backbones.")
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"])
    return parser.parse_args()


def threshold_label(value: float) -> str:
    return f"{int(round(float(value) * 100))}%"


def graph_label(value: str) -> str:
    return GRAPH_LABELS.get(value, value)


def normalize_new_csv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Graph_Label"] = out["Graph_Name"].map(graph_label)
    out["Threshold_Label"] = out["Mask_Threshold"].astype(float).map(threshold_label)
    out["Percent"] = out["Ratio"].astype(float) * 100.0
    out["Backbone"] = out["Backbone"].astype(str)
    return out


def load_old_edge_type_dir(data_folder: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(data_folder.glob("*.csv")):
        if path.name == "simge_backbones_edge_types.csv":
            continue
        graph_key = path.stem.split("_")[0].lower()
        graph_name = path.stem
        if graph_key == "efg":
            graph_name = "efg_opc"
        df = pd.read_csv(path)
        if "Mask_Threshold" not in df.columns or "Edge_Name" not in df.columns:
            continue
        for _, row in df.iterrows():
            rows.append({
                "Backbone": "legacy",
                "Graph_Name": graph_name,
                "Graph_Label": graph_label(graph_name),
                "Threshold_Label": threshold_label(float(row["Mask_Threshold"])),
                "Edge_Name": row["Edge_Name"],
                "Percent": float(row["Ratio"]) * 100.0,
            })
    return pd.DataFrame(rows)


def load_input(input_path: Path) -> pd.DataFrame:
    if input_path.is_file():
        df = pd.read_csv(input_path)
        if {"Backbone", "Graph_Name", "Mask_Threshold", "Edge_Name", "Ratio"}.issubset(df.columns):
            return normalize_new_csv(df)
        raise ValueError(f"Unsupported CSV format: {input_path}")

    new_csv = input_path / "simge_backbones_edge_types.csv"
    if new_csv.exists():
        return normalize_new_csv(pd.read_csv(new_csv))
    return load_old_edge_type_dir(input_path)


def filter_data(df: pd.DataFrame, args) -> pd.DataFrame:
    out = df.copy()
    if args.backbones:
        selected = {x.lower() for x in args.backbones}
        out = out[out["Backbone"].str.lower().isin(selected)]
    if args.graphs:
        selected = {x for x in args.graphs}
        selected_labels = {graph_label(x) for x in args.graphs}
        out = out[
            out["Graph_Name"].isin(selected)
            | out["Graph_Label"].isin(selected)
            | out["Graph_Label"].isin(selected_labels)
        ]
    threshold_labels = {threshold_label(x) for x in args.thresholds}
    out = out[out["Threshold_Label"].isin(threshold_labels)]
    return out


def ordered_unique(values, preferred_order):
    seen = set(values)
    ordered = [x for x in preferred_order if x in seen]
    ordered.extend(sorted(seen - set(ordered)))
    return ordered


def pivot_percent(df: pd.DataFrame, graph_labels, edge_names, threshold_label_value):
    sub = df[df["Threshold_Label"] == threshold_label_value]
    grouped = sub.groupby(["Graph_Label", "Edge_Name"], as_index=False)["Percent"].sum()
    table = defaultdict(lambda: defaultdict(float))
    for _, row in grouped.iterrows():
        table[row["Graph_Label"]][row["Edge_Name"]] += float(row["Percent"])
    values = {
        edge: [table[graph].get(edge, 0.0) for graph in graph_labels]
        for edge in edge_names
    }
    return values


def draw_backbone_figure(df: pd.DataFrame, title: str, output_stem: Path,
                         formats, show_title: bool = True):
    graph_labels = ordered_unique(df["Graph_Label"].unique(), GRAPH_ORDER)
    threshold_labels = ordered_unique(df["Threshold_Label"].unique(), THRESHOLD_ORDER)
    edge_names = ordered_unique(df["Edge_Name"].unique(), EDGE_ORDER)
    if not graph_labels or not threshold_labels or not edge_names:
        print(f"[W] no drawable data for {title}")
        return

    fig_width = max(7.0, 1.0 + 1.05 * len(graph_labels))
    fig, axes = plt.subplots(
        1,
        len(threshold_labels),
        figsize=(fig_width, 2.7),
        dpi=300,
        sharey=True,
        squeeze=False,
    )
    axes = axes[0]
    x_pos = np.arange(len(graph_labels))
    bar_width = 0.72

    for idx, threshold in enumerate(threshold_labels):
        ax = axes[idx]
        bottom = np.zeros(len(graph_labels))
        values_by_edge = pivot_percent(df, graph_labels, edge_names, threshold)

        for edge_name in edge_names:
            values = values_by_edge[edge_name]
            face, edge = EDGE_COLORS.get(edge_name, ("#CCCCCC", "#888888"))
            bars = ax.bar(
                x_pos,
                values,
                bar_width,
                bottom=bottom,
                color=face,
                edgecolor=edge,
                linewidth=0.7,
            )
            for i, (bar, val) in enumerate(zip(bars, values)):
                if val >= 10:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bottom[i] + val / 2,
                        f"{val:.0f}",
                        ha="center",
                        va="center",
                        fontsize=5.8,
                        fontweight="bold",
                        color="white",
                    )
            bottom += np.asarray(values)

        ax.text(
            0.45,
            0.96,
            threshold,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7,
        )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(graph_labels, fontsize=6.5, rotation=45, ha="right")
        ax.set_ylim(0, 105)
        ax.yaxis.grid(True, linestyle="--", alpha=0.2, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.set_ylabel("Distribution (%)", fontsize=7)
            ax.tick_params(axis="y", length=3, labelsize=7)
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)
        ax.tick_params(axis="x", length=0)

    legend_elements = [
        mpatches.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=EDGE_COLORS.get(edge_name, ("#CCCCCC", "#888888"))[0],
            edgecolor=EDGE_COLORS.get(edge_name, ("#CCCCCC", "#888888"))[1],
            linewidth=0.8,
            label=edge_name.capitalize(),
        )
        for edge_name in edge_names
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.035),
        ncol=min(len(edge_names), 6),
        frameon=False,
        fontsize=8,
        columnspacing=1.2,
        handlelength=1.3,
    )
    if show_title:
        fig.suptitle(title, y=1.02, fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.25, wspace=0.05)

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        path = output_stem.with_suffix(f".{fmt}")
        fig.savefig(path, bbox_inches="tight", dpi=300)
        print(f"saved {path}")
    plt.close(fig)


def draw_combined_grid(df: pd.DataFrame, output_stem: Path, formats):
    backbones = sorted(df["Backbone"].unique())
    if not backbones:
        return
    fig, axes = plt.subplots(
        len(backbones),
        1,
        figsize=(8.5, max(2.5, 2.15 * len(backbones))),
        dpi=300,
        squeeze=False,
    )
    plt.close(fig)
    # Keep the combined mode simple and deterministic: write per-backbone figures.
    # A single dense all-backbone stacked chart is hard to read with 9 graph types.
    for backbone in backbones:
        draw_backbone_figure(
            df[df["Backbone"] == backbone],
            f"{backbone} SimGE edge-type distribution",
            output_stem.parent / f"{output_stem.name}_{backbone}",
            formats,
            show_title=True,
        )


def main():
    args = parse_args()
    default_input = CODE_ROOT / "Postprocess/2.summarize_results/edge_types"
    input_path = Path(args.input) if args.input else default_input
    output_dir = Path(args.output_dir) if args.output_dir else Path.cwd()

    df = load_input(input_path)
    df = filter_data(df, args)
    if df.empty:
        raise SystemExit("No data after filtering.")

    backbones = sorted(df["Backbone"].unique())
    if "Backbone" in df.columns and len(backbones) > 1:
        for backbone in backbones:
            draw_backbone_figure(
                df[df["Backbone"] == backbone],
                f"{backbone} SimGE edge-type distribution",
                output_dir / f"{args.prefix}_{backbone}",
                args.formats,
                show_title=True,
            )
        if args.combined:
            draw_combined_grid(df, output_dir / args.prefix, args.formats)
    else:
        title = f"{backbones[0]} edge-type distribution" if backbones else "Edge-type distribution"
        draw_backbone_figure(df, title, output_dir / args.prefix, args.formats)


if __name__ == "__main__":
    main()
