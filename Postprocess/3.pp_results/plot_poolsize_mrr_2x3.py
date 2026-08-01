import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CODE_ROOT = Path(
    os.environ.get("MLBCSD_CODE_ROOT", Path(__file__).resolve().parents[2])
).expanduser()
RESULTS_ROOT = Path(
    os.environ.get("MLBCSD_RESULTS_ROOT", CODE_ROOT / "Outputs")
).expanduser()
ROOT = RESULTS_ROOT / "EXPs"
OUT_DIR = ROOT / "plots"
OUT_BASENAME = "poolsize_100000_mrr_2x3"

TASKS = [
    ("XA", ROOT / "summary_xa-1000-100000_Ds1_MRR_Recall_max.csv"),
    ("XC", ROOT / "summary_xc-1000-100000_Ds1_MRR_Recall_max.csv"),
    ("XO", ROOT / "summary_xo-1000-100000_Ds1_MRR_Recall_max.csv"),
    ("XA+XO", ROOT / "summary_xa+xo-1000-100000_Ds1_MRR_Recall_max.csv"),
    ("XC+XO", ROOT / "summary_xc+xo-1000-100000_Ds1_MRR_Recall_max.csv"),
    ("XA+XC+XO", ROOT / "summary_xa+xc+xo-1000-100000_Ds1_MRR_Recall_max.csv"),
]

NAME_MAPPING = {
    "Output-acfg-opc200": "A-CFG",
    "Output-acfg-opcxxx-microcode": "M-CFG",
    "Output-acfg-opcxxx-pcode": "P-CFG",
    "Output-dfg-opcxxx-ggnn": "P-DFG",
    "Output-ddsg-opcxxx-ggnn": "P-DDSG",
    "Output-lsfg-opcxxx-ggnn": "M-LSFG",
    "Output-pdg-opcxxx-ggnn": "P-PDG",
    "Output-bdg-opcxxx-ggnn": "A-BDG",
    "Output-sog-opcxxx-ggnn": "P-SOG",
}

MODEL_ORDER = [
    "Output-acfg-opc200",
    "Output-acfg-opcxxx-microcode",
    "Output-acfg-opcxxx-pcode",
    "Output-dfg-opcxxx-ggnn",
    "Output-ddsg-opcxxx-ggnn",
    "Output-lsfg-opcxxx-ggnn",
    "Output-pdg-opcxxx-ggnn",
    "Output-bdg-opcxxx-ggnn",
    "Output-sog-opcxxx-ggnn",
]

STYLES = [
    {"color": "#1f77b4", "marker": "o", "ls": "-"},
    {"color": "#ff7f0e", "marker": "v", "ls": "--"},
    {"color": "#2ca02c", "marker": "^", "ls": "-."},
    {"color": "#8c564b", "marker": "x", "ls": "--"},
    {"color": "#9467bd", "marker": "D", "ls": "-"},
    {"color": "#7f7f7f", "marker": "*", "ls": ":"},
    {"color": "#bcbd22", "marker": "h", "ls": "-"},
    {"color": "#d62728", "marker": "s", "ls": ":"},
    {"color": "#17becf", "marker": ">", "ls": "--"},
]

POOL_SIZES = [
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    100000,
]
X_VALUES = [math.log2(p) for p in POOL_SIZES]


def load_averaged(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    mrr_cols = [c for c in df.columns if c.startswith("MRR@P")]
    return df.groupby("model_name", as_index=False)[mrr_cols].mean()


def mrr_values(row: pd.Series) -> list[float]:
    values = []
    for pool_size in POOL_SIZES:
        col = f"MRR@P{pool_size}"
        if col in row:
            values.append(float(row[col]))
            continue
        if pool_size == 100000 and "MRR@P100000" in row:
            values.append(float(row["MRR@P100000"]))
            continue
        values.append(np.nan)
    return values


def plot():
    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.linewidth": 1.2,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "xtick.major.size": 5,
            "ytick.major.size": 5,
            "font.family": "sans-serif",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.8), sharex=True, sharey=True)
    axes = axes.flatten()
    handles = []
    labels = []

    for ax, (title, csv_path) in zip(axes, TASKS):
        df = load_averaged(csv_path)
        ax.set_title(title, fontsize=15, fontweight="bold", pad=8)

        for idx, raw_name in enumerate(MODEL_ORDER):
            row = df[df["model_name"] == raw_name]
            if row.empty:
                print(f"[W] Missing {raw_name} in {csv_path}")
                continue
            style = STYLES[idx % len(STYLES)]
            label = NAME_MAPPING[raw_name]
            line, = ax.plot(
                X_VALUES,
                mrr_values(row.iloc[0]),
                label=label,
                color=style["color"],
                marker=style["marker"],
                linestyle=style["ls"],
                linewidth=1.6,
                markersize=4.8,
                markevery=2,
                alpha=0.95,
                fillstyle="none" if style["marker"] in {"o", "s", "D"} else "full",
            )
            if label not in labels:
                handles.append(line)
                labels.append(label)

        ax.set_xlim(min(X_VALUES), max(X_VALUES))
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, which="major", linestyle="-", linewidth=0.5, color="#d9d9d9", alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.9)
        ax.spines["bottom"].set_linewidth(0.9)

    for i, ax in enumerate(axes):
        if i % 3 == 0:
            ax.set_ylabel("MRR", fontsize=14, labelpad=7)
        if i >= 3:
            ax.set_xlabel(r"$\log_2(\mathrm{Poolsize})$", fontsize=14, labelpad=7)

    xticks = [math.log2(p) for p in [2, 8, 32, 128, 512, 2048, 8192, 32768, 100000]]
    xticklabels = ["1", "3", "5", "7", "9", "11", "13", "15", "16.6"]
    for ax in axes:
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels)

    plt.subplots_adjust(
        top=0.91,
        bottom=0.24,
        left=0.07,
        right=0.985,
        hspace=0.34,
        wspace=0.12,
    )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.045),
        ncol=5,
        frameon=False,
        fontsize=12,
        columnspacing=1.7,
        labelspacing=0.6,
        handlelength=2.6,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / f"{OUT_BASENAME}.pdf"
    png_path = OUT_DIR / f"{OUT_BASENAME}.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    print(f"[D] saved {pdf_path}")
    print(f"[D] saved {png_path}")


if __name__ == "__main__":
    plot()
