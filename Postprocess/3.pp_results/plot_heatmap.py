import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from vuln_plot_data import HEATMAP_LABELS, load_combination_matrix, load_overlap_matrix

# ================= 1. Prepare series =================
# Legacy hard-coded data (commented; use vuln_results*)
# labels = ['A-CFG', 'A-BDG', 'P-DDSG', 'P-DFG', 'M-LSFG', 'M-CFG', 'P-CFG', 'P-PDG', 'P-SOG']
# M = np.array([...])       # overlap coefficient
# M_comb = np.array([...])  # combination recall

labels = HEATMAP_LABELS
M = load_overlap_matrix()
M_comb = load_combination_matrix()

# ================= 2. Plotting function definition =================
def plot_overlap_heatmap(
    df: pd.DataFrame,
    title: str = None,
    vmin: float = 0.5,
    vmax: float = 1.0,
    show_triangle: str = "full",  # "lower" / "full"
    annot_fmt: str = ".2f",
    outpath: str | None = None,
    bar_name: str = None,
    cmap = "YlGnBu"
):
    # Paper style - larger fonts and figure
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "Arial",  # use Arial
        "axes.titleweight": "bold",
        "font.size": 14,  # 12 -> 14
        "axes.linewidth": 2.0,  # thicker axes border
    })

    n = df.shape[0]
    mask = None
    if show_triangle == "lower":
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)

    # Create figure - larger size
    fig, ax = plt.subplots(figsize=(11, 9))  # enlarged to (11, 9)

    # Draw base heatmap - thicker axes border
    sns.heatmap(
        df,
        mask=mask,
        cmap=cmap,
        vmin=vmin, vmax=vmax,
        square=True,
        linewidths=1.5,  # increased from 0.6 to 1.5
        linecolor="white",
        cbar_kws={
            "label": f"{bar_name}",
            "shrink": 0.85,  # slightly shrink colorbar
            "pad": 0.02,
            "aspect": 20  # colorbar aspect
        },
        ax=ax,
    )

    # Colorbar label size
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=14)  # 12 -> 14
    cbar.set_label(bar_name, fontsize=16, fontweight='bold')  # 15 -> 16

    # Axis labels and title
    ax.set_xlabel("")
    ax.set_ylabel("")
    if title:
        ax.set_title(title, pad=15, fontsize=18, fontweight='bold')  # 16 -> 18

    # Larger tick labels
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=16, fontweight='bold')  # 15 -> 16
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=16, fontweight='bold')  # 15 -> 16

    # Larger cell annotations
    threshold = (vmin + vmax) / 2.0
    for i in range(n):
        for j in range(n):
            if mask is not None and mask[i, j]:
                continue
            val = df.iloc[i, j]
            # White text on dark cells, black on light
            txt_color = "white" if val >= threshold else "black"
            ax.text(
                j + 0.5, i + 0.5,
                format(val, annot_fmt),
                ha="center", va="center",
                fontsize=16,  # 14 -> 16
                color=txt_color,
                fontweight='bold'  # bold numbers
            )

    # Remove extra spines
    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout()

    # If an output path is set, also save a copy
    if outpath:
        fig.savefig(outpath, bbox_inches="tight", dpi=300)
        print(f"✅ [inside function] saved to: {outpath}")

    return fig, ax

# ================= 3. Run and save =================

if __name__ == "__main__":
    # Heatmap 1: overlap coefficient
    df = pd.DataFrame(M, index=labels, columns=labels)

    fig, ax = plot_overlap_heatmap(
        df,
        vmin=0.5,
        vmax=1.0,
        show_triangle="full",
        outpath="overlap_heatmap_internal.pdf",
        bar_name='Overlap Coefficient',
        cmap='YlGnBu'  # YlGnBu colormap
    )

    fig.savefig("heatmap_overlap.pdf", dpi=300, bbox_inches='tight')
    fig.savefig("heatmap_overlap.png", dpi=300, bbox_inches='tight')

    print("✅ [outside function] saved heatmap_overlap.pdf and heatmap_overlap.png")

    # Heatmap 2: combination results
    df = pd.DataFrame(M_comb, index=labels, columns=labels)
    vmin_comb = M_comb.min()
    vmax_comb = M_comb.max()

    fig, ax = plot_overlap_heatmap(
        df,
        vmin=vmin_comb,
        vmax=vmax_comb,
        show_triangle="full",
        outpath="overlap_heatmap_comb_internal.pdf",
        bar_name='Combination Results',
        cmap='YlGnBu'
    )

    fig.savefig("heatmap_comb.pdf", dpi=300, bbox_inches='tight')
    # fig.savefig("heatmap_comb.png", dpi=300, bbox_inches='tight')

    print("✅ [outside function] saved heatmap_comb.pdf and heatmap_comb.png")

    # Show figure
    # plt.show()