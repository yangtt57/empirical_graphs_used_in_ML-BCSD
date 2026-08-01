#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Plot SimGE vs baseline explanation retention from comparison CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MultipleLocator
import numpy as np
import pandas as pd


GRAPH_LABELS = {
    "acfg_opc": "A-CFG",
    "acfg_opc_microcode": "M-CFG",
    "acfg_opc_pcode": "P-CFG",
    "bdg_opc": "BDG",
    "ddsg_opc": "DDSG",
    "dfg_opc": "DFG",
    "lsfg_opc": "LSFG",
    "pdg_opc": "PDG",
    "sog_opc": "SOG",
}

METHOD_LABELS = {
    "SimGE": "SimGE",
    "random": "Random",
    "gradient": "Gradient",
    "gnnexplainer": "GNNExplainer",
}

METHOD_ORDER = ["SimGE", "gnnexplainer", "gradient", "random"]

METHOD_STYLES = {
    "SimGE": {"color": "#0072B2", "marker": "o", "ls": "-", "lw": 2.6},
    "gnnexplainer": {"color": "#D55E00", "marker": "s", "ls": "--", "lw": 2.2},
    "gradient": {"color": "#009E73", "marker": "^", "ls": "-.", "lw": 2.2},
    "random": {"color": "#6A6A6A", "marker": "x", "ls": ":", "lw": 2.2},
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot explanation retention comparison.")
    parser.add_argument("--input-csv", nargs="+", required=True,
                        help="One or more comparison CSVs. Passing TP/FP/FN CSVs draws a combined figure.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--thresholds", default="0.10,0.20,0.30,0.50,0.90",
                        help="Key thresholds for bar/table output.")
    parser.add_argument("--curve-min-threshold", type=float, default=0.05)
    parser.add_argument("--curve-max-threshold", type=float, default=0.95)
    parser.add_argument("--formats", default="pdf,png")
    parser.add_argument("--include-methods", default=None,
                        help="Comma-separated method list; default uses all available.")
    parser.add_argument("--dataset-labels", default=None,
                        help="Optional comma-separated row labels for multiple CSVs, e.g. TP,FP,FN.")
    parser.add_argument("--row-labels", default=None,
                        help=("Alias for --dataset-labels, intended for comparing "
                              "different pruning/result groups in one combined figure."))
    return parser.parse_args()


def setup_matplotlib():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 15,
        "mathtext.fontset": "stix",
        "axes.linewidth": 1.1,
        "axes.labelsize": 18,
        "axes.titlesize": 18,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 16,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    })


def method_sort_key(method):
    try:
        return METHOD_ORDER.index(method)
    except ValueError:
        return len(METHOD_ORDER)


def graph_type_title(graph_type: str) -> str:
    """Human-readable title: GRAPH_LABELS short name; *_fp / *_fn add (FP) / (FN)."""
    gt = str(graph_type)
    if gt.endswith("_fn"):
        base = gt.removesuffix("_fn")
        return f"{GRAPH_LABELS.get(base, base)} (FN)"
    if gt.endswith("_fp"):
        base = gt.removesuffix("_fp")
        return f"{GRAPH_LABELS.get(base, base)} (FP)"
    return GRAPH_LABELS.get(gt, gt)


def graph_base(graph_type: str) -> str:
    gt = str(graph_type)
    if gt.endswith("_fn"):
        return gt.removesuffix("_fn")
    if gt.endswith("_fp"):
        return gt.removesuffix("_fp")
    return gt


def infer_dataset_label(path: str | Path) -> str:
    stem = Path(path).stem.lower()
    if stem.endswith("_fp") or "_fp_" in stem:
        return "FP"
    if stem.endswith("_fn") or "_fn_" in stem:
        return "FN"
    return "TP"


def load_data(path, include_methods, dataset_label=None):
    df = pd.read_csv(path)
    df["threshold"] = df["threshold"].astype(float)
    df["dataset_label"] = dataset_label or infer_dataset_label(path)
    df["graph_base"] = df["graph_type"].map(graph_base)
    df["graph_label"] = df["graph_base"].map(lambda x: GRAPH_LABELS.get(x, x))
    df["method_label"] = df["method"].map(METHOD_LABELS).fillna(df["method"])
    if include_methods:
        keep = [m.strip() for m in include_methods.split(",") if m.strip()]
        df = df[df["method"].isin(keep)]
    return df


def load_all_data(paths, include_methods, dataset_labels=None):
    labels = None
    if dataset_labels:
        labels = [label.strip() for label in dataset_labels.split(",") if label.strip()]
        if len(labels) != len(paths):
            raise ValueError("--dataset-labels must match the number of --input-csv paths")
    frames = []
    for i, path in enumerate(paths):
        label = labels[i] if labels else None
        frames.append(load_data(path, include_methods, label))
    return pd.concat(frames, ignore_index=True)


def save_figure(fig, output_dir, stem, formats):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(output_dir / f"{stem}.{fmt}", bbox_inches="tight", dpi=600)


def plot_curve_grid(df, output_dir, formats, min_t, max_t):
    plot_df = df[(df["threshold"] >= min_t) & (df["threshold"] <= max_t)].copy()
    graph_order = [g for g in GRAPH_LABELS if g in set(plot_df["graph_base"])]
    graph_order += [g for g in sorted(plot_df["graph_base"].unique()) if g not in graph_order]
    methods = sorted(plot_df["method"].unique(), key=method_sort_key)

    ncols = 5
    nslots = len(graph_order) + 1
    nrows = int(np.ceil(nslots / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(18.5, 3.2 * nrows),
        sharex=True,
        sharey=True,
    )
    axes = np.asarray(axes).reshape(-1)
    plot_axes = axes[:len(graph_order)]
    legend_ax = axes[len(graph_order)] if len(graph_order) < len(axes) else None

    for ax, graph in zip(plot_axes, graph_order):
        gdf = plot_df[plot_df["graph_base"] == graph]
        for method in methods:
            mdf = gdf[gdf["method"] == method].sort_values("threshold")
            if mdf.empty:
                continue
            style = METHOD_STYLES.get(method, {})
            ax.plot(
                mdf["threshold"] * 100,
                mdf["avg_retention"],
                label=METHOD_LABELS.get(method, method),
                color=style.get("color"),
                marker=style.get("marker", "o"),
                linestyle=style.get("ls", "-"),
                linewidth=style.get("lw", 1.5),
                markersize=5,
                markevery=2,
                alpha=0.95,
            )
        ax.set_title(GRAPH_LABELS.get(graph, graph), fontsize=17, fontweight="bold", pad=7)
        ax.grid(True, color="#e0e0e0", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.xaxis.set_major_locator(MultipleLocator(20))
        ax.xaxis.set_major_formatter(PercentFormatter())
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.set_ylim(0.0, 1.15)

    for ax in axes[len(graph_order):]:
        ax.axis("off")

    handles, labels = plot_axes[0].get_legend_handles_labels()
    if legend_ax is not None and handles:
        legend = legend_ax.legend(
            handles,
            labels,
            title="Methods",
            loc="center",
            ncol=1,
            frameon=True,
            fancybox=True,
            framealpha=0.96,
            facecolor="white",
            edgecolor="#cfcfcf",
            fontsize=14,
            title_fontsize=15,
            handlelength=2.6,
            handletextpad=0.9,
            borderpad=0.9,
            labelspacing=0.8,
        )
        legend.get_frame().set_linewidth(0.9)

    fig.tight_layout(rect=(0.045, 0.095, 0.995, 0.965), w_pad=1.3, h_pad=1.4)
    fig.supxlabel("Edge Retention Ratio $k$", fontsize=18, y=0.045)
    fig.supylabel("Fidelity Score", fontsize=18, x=0.040)
    save_figure(fig, output_dir, "explain_retention_curves", formats)
    plt.close(fig)


def plot_combined_curve_grid(df, output_dir, formats, min_t, max_t):
    plot_df = df[(df["threshold"] >= min_t) & (df["threshold"] <= max_t)].copy()
    dataset_order = [label for label in ["TP", "FP", "FN"]
                     if label in set(plot_df["dataset_label"])]
    dataset_order += [
        label for label in plot_df["dataset_label"].drop_duplicates()
        if label not in dataset_order
    ]
    graph_order = [g for g in GRAPH_LABELS if g in set(plot_df["graph_base"])]
    graph_order += [g for g in sorted(plot_df["graph_base"].unique()) if g not in graph_order]
    methods = sorted(plot_df["method"].unique(), key=method_sort_key)

    ncols = 5
    rows_per_dataset = 2
    nrows = rows_per_dataset * len(dataset_order)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(26.0, 8.4 * len(dataset_order)),
        sharex=True,
        sharey=True,
    )
    axes = np.asarray(axes).reshape(nrows, ncols)

    legend_handles = None
    legend_labels = None
    for dataset_idx, dataset_label in enumerate(dataset_order):
        row0 = dataset_idx * rows_per_dataset
        ddf = plot_df[plot_df["dataset_label"] == dataset_label]
        for graph_idx, graph in enumerate(graph_order):
            row = row0 + graph_idx // ncols
            col = graph_idx % ncols
            ax = axes[row, col]
            gdf = ddf[ddf["graph_base"] == graph]
            for method in methods:
                mdf = gdf[gdf["method"] == method].sort_values("threshold")
                if mdf.empty:
                    continue
                style = METHOD_STYLES.get(method, {})
                ax.plot(
                    mdf["threshold"] * 100,
                    mdf["avg_retention"],
                    label=METHOD_LABELS.get(method, method),
                    color=style.get("color"),
                    marker=style.get("marker", "o"),
                    linestyle=style.get("ls", "-"),
                    linewidth=style.get("lw", 2.2) + 1.0,
                    markersize=9.5,
                    markeredgewidth=1.3,
                    markevery=3,
                    alpha=0.95,
                )
            ax.set_title(GRAPH_LABELS.get(graph, graph), fontsize=24, pad=8)
            ax.grid(True, axis="y", color="#eeeeee", linewidth=0.7)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.xaxis.set_major_locator(MultipleLocator(20))
            ax.xaxis.set_major_formatter(PercentFormatter())
            ax.yaxis.set_major_locator(MultipleLocator(0.2))
            ax.set_ylim(0.0, 1.15)
            ax.tick_params(axis="both", labelsize=20, width=1.2, length=5)
            for spine in ax.spines.values():
                spine.set_linewidth(1.3)
            if legend_handles is None:
                handles, labels = ax.get_legend_handles_labels()
                if handles:
                    legend_handles = handles
                    legend_labels = labels

        for empty_idx in range(len(graph_order), rows_per_dataset * ncols):
            ax = axes[row0 + empty_idx // ncols, empty_idx % ncols]
            ax.axis("off")

    left_margin = 0.070
    bottom_margin = 0.078
    top_margin = 0.935
    fig.tight_layout(
        rect=(left_margin, bottom_margin, 0.995, top_margin),
        w_pad=1.25,
        h_pad=3.05,
    )

    for dataset_idx, dataset_label in enumerate(dataset_order):
        label_fontsize = 36 if len(str(dataset_label)) <= 8 else 30
        row0 = dataset_idx * rows_per_dataset
        row_axes = axes[row0:row0 + rows_per_dataset, :].reshape(-1)
        visible_axes = [ax for ax in row_axes if ax.axison]
        if not visible_axes:
            continue
        left = min(ax.get_position().x0 for ax in visible_axes)
        right = max(ax.get_position().x1 for ax in visible_axes)
        top = max(ax.get_position().y1 for ax in visible_axes)
        fig.text(
            (left + right) / 2,
            min(top + 0.032, 0.990),
            dataset_label,
            va="bottom",
            ha="center",
            fontsize=label_fontsize,
            fontweight="bold",
        )

    fig.supylabel("Retention Score", fontsize=28, x=0.044)

    fig.supxlabel("Edge Retention Ratio $k$", fontsize=28, y=0.052)
    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="lower center",
            bbox_to_anchor=(0.56, 0.002),
            ncol=len(legend_handles),
            frameon=False,
            fontsize=26,
            handlelength=3.0,
            columnspacing=2.0,
        )
    save_figure(fig, output_dir, "explain_retention_curves_combined", formats)
    plt.close(fig)


def plot_key_threshold_bars(df, output_dir, formats, thresholds):
    key_df = df[df["threshold"].isin(thresholds)].copy()
    # Order bars like plot_curve_grid. Categories must match df graph_label from load_data.
    graph_order = [g for g in GRAPH_LABELS if g in set(key_df["graph_base"])]
    graph_order += [
        g for g in sorted(key_df["graph_base"].unique()) if g not in graph_order
    ]
    cat_labels = [GRAPH_LABELS.get(g, g) for g in graph_order]
    key_df["graph_label"] = pd.Categorical(
        key_df["graph_label"], categories=cat_labels, ordered=True)
    methods = sorted(key_df["method"].unique(), key=method_sort_key)

    for threshold in thresholds:
        sub = key_df[key_df["threshold"] == threshold].copy()
        if sub.empty:
            continue
        pivot = sub.pivot_table(
            index="graph_label", columns="method", values="avg_retention",
            aggfunc="first",
        )
        pivot = pivot[[m for m in methods if m in pivot.columns]]
        fig, ax = plt.subplots(figsize=(10, 4.2))
        x = np.arange(len(pivot.index))
        width = 0.8 / max(len(pivot.columns), 1)
        for i, method in enumerate(pivot.columns):
            style = METHOD_STYLES.get(method, {})
            ax.bar(
                x + (i - (len(pivot.columns) - 1) / 2) * width,
                pivot[method].values,
                width=width,
                label=METHOD_LABELS.get(method, method),
                color=style.get("color"),
                alpha=0.9,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(pivot.index.astype(str), rotation=30, ha="right")
        ax.set_ylabel("Similarity Retention")
        ax.set_xlabel("Graph Type")
        ax.set_ylim(0.0, 1.15)
        ax.set_title(f"Retention at top-{int(threshold * 100)}% edges")
        ax.grid(axis="y", color="#e0e0e0", linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            frameon=False,
            ncol=len(pivot.columns),
            loc="upper center",
            bbox_to_anchor=(0.5, 1.05),
            fontsize=13,
        )
        fig.tight_layout()
        save_figure(fig, output_dir, f"explain_retention_bar_k{int(threshold * 100):02d}", formats)
        plt.close(fig)


def write_tables(df, output_dir, thresholds):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    auc_rows = []
    for (graph, method), gdf in df.groupby(["graph_type", "method"]):
        gdf = gdf.sort_values("threshold")
        auc = float(np.trapz(gdf["avg_retention"], gdf["threshold"]))
        auc_rows.append({
            "graph_type": graph,
            "graph_label": graph_type_title(graph),
            "method": method,
            "method_label": METHOD_LABELS.get(method, method),
            "auc_retention": auc,
        })
    auc_df = pd.DataFrame(auc_rows)
    auc_df.to_csv(output_dir / "explain_retention_auc.csv", index=False)

    key_df = df[df["threshold"].isin(thresholds)].copy()
    key_df["metric"] = "Ret@" + (key_df["threshold"] * 100).round().astype(int).astype(str)
    table = key_df.pivot_table(
        index=["graph_type", "method"],
        columns="metric",
        values="avg_retention",
        aggfunc="first",
    ).reset_index()
    table.to_csv(output_dir / "explain_retention_key_thresholds.csv", index=False)

    avg = key_df.groupby(["method", "metric"], as_index=False)["avg_retention"].mean()
    avg_table = avg.pivot(index="method", columns="metric", values="avg_retention").reset_index()
    auc_avg = auc_df.groupby("method", as_index=False)["auc_retention"].mean()
    avg_table = avg_table.merge(auc_avg, on="method", how="left")
    avg_table.to_csv(output_dir / "explain_retention_method_average.csv", index=False)


def main():
    args = parse_args()
    setup_matplotlib()
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]
    row_labels = args.row_labels if args.row_labels is not None else args.dataset_labels
    df = load_all_data(args.input_csv, args.include_methods, row_labels)
    if len(args.input_csv) > 1:
        plot_combined_curve_grid(
            df,
            args.output_dir,
            formats,
            args.curve_min_threshold,
            args.curve_max_threshold,
        )
    else:
        plot_curve_grid(df, args.output_dir, formats, args.curve_min_threshold, args.curve_max_threshold)
        plot_key_threshold_bars(df, args.output_dir, formats, thresholds)
    write_tables(df, args.output_dir, thresholds)
    print(f"Plots and tables saved to {args.output_dir}")


if __name__ == "__main__":
    main()
