# import os
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.lines import Line2D
# from matplotlib.ticker import PercentFormatter, MultipleLocator

# # ================= 1. Configuration =================

# # Data folder path (edit as needed)
# DATA_DIR = "../2.summarize_results/explain_results/"

# # Global plot style: Arial, larger fonts
# plt.rcParams.update({
#     "font.family": 'Arial',  # Arial to match other figures
#     "font.size": 15,  # larger base font
#     "axes.labelsize": 16,
#     "axes.titlesize": 18,
#     "xtick.labelsize": 14,
#     "ytick.labelsize": 14,
#     "legend.fontsize": 16,
#     "axes.linewidth": 2.0,  # thicker axes border
#     "xtick.major.width": 2.0,
#     "ytick.major.width": 2.0,
#     "xtick.major.size": 7,
#     "ytick.major.size": 7,
#     "xtick.direction": 'in',
#     "ytick.direction": 'in'
# })

# # Filename to subplot title map
# file_mapping = {
#     "acfg_opc.csv": "A-CFG",
#     "acfg_opc_microcode.csv": "M-CFG",
#     "acfg_opc_pcode.csv": "P-CFG",
#     "dfg_opc.csv": "P-DFG",
#     "ddsg_opc.csv": "P-DDSG",
#     "lsfg_opc.csv": "M-LSFG",
#     "pdg_opc.csv": "P-PDG",
#     "bdg_opc.csv": "A-BDG",
#     "sog_opc.csv": "P-SOG"
# }

# # Color palette - stronger colors
# # Fidelity line: dark blue
# COLOR_FIDELITY = '#2E86AB'
# # Random crop: orange-red
# COLOR_RANDOM = '#E63946'
# # Original similarity: dark gray
# COLOR_ORIG = '#6C757D'
# # Subgraph similarity: green
# COLOR_SUB = '#06A77D'

# # ================= 2. Plotting =================

# plt.rcParams.update({
#     "xtick.labelsize": 14,  # X tick label size (global)
#     "ytick.labelsize": 14,  # Y tick label size (global)
# })
# def plot_real_data_small_multiples():
#     # 2x5 subplot grid - larger figure
#     fig, axes = plt.subplots(nrows=2, ncols=5, figsize=(22, 9), sharex=True, sharey=True)
#     axes_flat = axes.flatten()

#     # Line/marker styles
#     style_orig = {"color": COLOR_ORIG, "linestyle": "--", "linewidth": 2.5, "alpha": 0.8}
#     style_sub = {"color": COLOR_SUB, "linestyle": "-.", "linewidth": 2.5, "alpha": 0.8}
#     # Random crop: orange dotted line, triangle marker
#     style_random = {
#         "color": COLOR_RANDOM,
#         "linestyle": ":",
#         "linewidth": 2.8,
#         "marker": "^",
#         "markersize": 5,
#         "markevery": 1,  # mark every 5 points
#         "alpha": 0.9
#     }

#     # Plot each model
#     for i, (filename, model_name) in enumerate(file_mapping.items()):
#         if i >= 10: break
#         ax = axes_flat[i]

#         file_path = os.path.join(DATA_DIR, filename)

#         if not os.path.exists(file_path):
#             print(f"File not found: {filename}, skipping...")
#             ax.set_title(model_name + " (N/A)", fontweight='bold')
#             continue

#         # Load data
#         df = pd.read_csv(file_path)

#         # 1. Numeric columns to process
#         potential_numeric_cols = [
#             'Threshold', 'Avg_Normalized_Fidelity', 'Avg_Original_Similarity', 'Avg_Subgraph_Similarity',
#             'Std_Dev_Fidelity', 'Sample_Count',
#             'Avg_Normalized_Fidelity_random', 'Avg_Subgraph_Similarity_random', 'Std_Dev_Fidelity_random'
#         ]

#         # Coerce to numeric
#         for col in potential_numeric_cols:
#             if col in df.columns:
#                 df[col] = pd.to_numeric(df[col], errors='coerce')

#         # Required columns
#         essential_cols = ['Threshold', 'Avg_Normalized_Fidelity', 'Sample_Count']
#         df = df.dropna(subset=essential_cols)

#         # Drop rows with Threshold <= 0
#         df = df[df['Threshold'] > 0.001].copy()

#         if df.empty:
#             ax.set_title(model_name + " (Empty)", fontweight='bold')
#             continue

#         # Prepare series
#         x = df['Threshold'] * 100

#         # Y series
#         y_fidelity = df['Avg_Normalized_Fidelity']
#         y_orig = df['Avg_Original_Similarity'] if 'Avg_Original_Similarity' in df.columns else np.zeros_like(x)
#         y_sub = df['Avg_Subgraph_Similarity'] if 'Avg_Subgraph_Similarity' in df.columns else np.zeros_like(x)

#         # Error band (ours)
#         if 'Std_Dev_Fidelity' in df.columns:
#             y_error = 1.96 * df['Std_Dev_Fidelity'] / np.sqrt(df['Sample_Count'] + 1e-9)
#         else:
#             y_error = np.zeros_like(y_fidelity)

#         # Random baseline series
#         if 'Avg_Normalized_Fidelity_random' in df.columns:
#             y_random = df['Avg_Normalized_Fidelity_random']

#             if 'Std_Dev_Fidelity_random' in df.columns:
#                 y_random_std = df['Std_Dev_Fidelity_random']
#                 y_random_error = 1.96 * y_random_std / np.sqrt(df['Sample_Count'] + 1e-9)
#             else:
#                 y_random_error = np.zeros_like(y_random)
#         else:
#             y_random = np.zeros_like(y_fidelity)
#             y_random_error = np.zeros_like(y_fidelity)

#         # ---------------------------------------------------------
#         # Draw order
#         # ---------------------------------------------------------

#         # 1. Baseline (original/subgraph) - bottom layer
#         if 'Avg_Original_Similarity' in df.columns:
#             ax.plot(x, y_orig, **style_orig, zorder=1, label='_nolegend_')
#         if 'Avg_Subgraph_Similarity' in df.columns:
#             ax.plot(x, y_sub, **style_sub, zorder=1, label='_nolegend_')

#         # 2. Random crop - middle layer
#         if np.any(y_random > 0):
#             ax.fill_between(x, y_random - y_random_error, y_random + y_random_error,
#                             color=COLOR_RANDOM, alpha=0.2, linewidth=0, zorder=2)
#         ax.plot(x, y_random, **style_random, zorder=2, label='_nolegend_')

#         # 3. Fidelity (ours) - top layer, dark blue
#         ax.fill_between(x, y_fidelity - y_error, y_fidelity + y_error,
#                         color=COLOR_FIDELITY, alpha=0.25, linewidth=0, zorder=3)
#         ax.plot(x, y_fidelity, color=COLOR_FIDELITY, linewidth=3.0,
#                 marker='o', markersize=6, markevery=2, zorder=3, label='_nolegend_')

#         # 4. Subplot styling
#         ax.set_title(model_name, fontsize=20, fontweight='bold', pad=12)
#         ax.grid(True, linestyle='--', alpha=0.3, linewidth=1.0)

#         if i % 5 == 0:
#             ax.set_ylabel("Fidelity / Sim.", fontsize=18, fontweight='bold', labelpad=10)
#         if i >= 5:
#             ax.set_xlabel("Ratio $k$ (%)", fontsize=18, fontweight='bold', labelpad=10)

#         ax.set_xlim(0.00001, 100)
#         ax.set_ylim(0, 1.05)
#         ax.xaxis.set_major_formatter(PercentFormatter())

#         # Emphasize ticks
#         ax.tick_params(axis='both', which='major', labelsize=16, pad=6)

#     # ================= 3. Shared legend =================

#     legend_elements = [
#         Line2D([0], [0], color=COLOR_FIDELITY, lw=3, marker='o', markersize=7,
#                markerfacecolor='white', markeredgewidth=2, label='Fidelity'),
#         Line2D([0], [0], color=COLOR_RANDOM, lw=2.8, linestyle=':',
#                marker='^', markersize=6, label='Random Crop'),
#         Line2D([0], [0], color=COLOR_ORIG, lw=2.5, linestyle='--',
#                label='Original Similarity'),
#         Line2D([0], [0], color=COLOR_SUB, lw=2.5, linestyle='-.',
#                label='Subgraph Similarity')
#     ]

#     # Tight layout
#     plt.subplots_adjust(bottom=0.13, wspace=0.15, hspace=0.30, top=0.94, left=0.05, right=0.98)

#     # Draw legend
#     fig.legend(handles=legend_elements,
#                loc='lower center',
#                bbox_to_anchor=(0.5, 0.000001),
#                ncol=4,
#                frameon=False,
#                fontsize=18,
#                columnspacing=2.0)

#     # Save
#     plt.savefig('fidelity_real_data_analysis.pdf', dpi=300, bbox_inches='tight')
#     plt.savefig('fidelity_real_data_analysis.png', dpi=300, bbox_inches='tight')
#     print("Figure saved: fidelity_real_data_analysis.pdf")
#     plt.show()

# if __name__ == "__main__":
#     plot_real_data_small_multiples()

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MultipleLocator

# ================= 1. Configuration =================

# Data folder path (edit as needed)
DATA_DIR = "../2.summarize_results/explain_results/"

# Global plot style: Arial, larger fonts
plt.rcParams.update({
    "font.family": 'Arial',  # Arial to match other figures
    "font.size": 15,  # larger base font
    "axes.labelsize": 16,
    "axes.titlesize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 16,
    "axes.linewidth": 2.0,  # thicker axes border
    "xtick.major.width": 2.0,
    "ytick.major.width": 2.0,
    "xtick.major.size": 7,
    "ytick.major.size": 7,
    "xtick.direction": 'in',
    "ytick.direction": 'in'
})

# Filename to subplot title map - P-EFG removed
file_mapping = {
    "acfg_opc.csv": "A-CFG",
    "acfg_opc_microcode.csv": "M-CFG",
    "acfg_opc_pcode.csv": "P-CFG",
    "dfg_opc.csv": "P-DFG",
    "ddsg_opc.csv": "P-DDSG",
    "lsfg_opc.csv": "M-LSFG",
    "pdg_opc.csv": "P-PDG",
    "bdg_opc.csv": "A-BDG",
    "sog_opc.csv": "P-SOG"
}

# Harmonious color palette
COLOR_FIDELITY = '#1E88E5'   # bright blue (primary)
COLOR_RANDOM = '#FF6B6B'     # soft red
COLOR_ORIG = '#757575'       # neutral gray
COLOR_SUB = '#26A69A'        # teal

# ================= 2. Plotting =================

def plot_real_data_small_multiples():
    # 2x5 subplot grid - larger figure
    fig, axes = plt.subplots(nrows=2, ncols=5, figsize=(22, 9), sharex=True, sharey=True)
    axes_flat = axes.flatten()

    # Line styles and weights
    style_orig = {"color": COLOR_ORIG, "linestyle": "--", "linewidth": 2.0, "alpha": 0.7}
    style_sub = {"color": COLOR_SUB, "linestyle": "-.", "linewidth": 2.0, "alpha": 0.7}
    # Random Crop style
    style_random = {
        "color": COLOR_RANDOM,
        "linestyle": ":",
        "linewidth": 2.5,
        "marker": "^",
        "markersize": 4,
        "markevery": 2,  # fewer markers
        "alpha": 0.85
    }

    # Plot each model
    for i, (filename, model_name) in enumerate(file_mapping.items()):
        if i >= 9: break  # plot 9 panels only
        ax = axes_flat[i]

        file_path = os.path.join(DATA_DIR, filename)

        if not os.path.exists(file_path):
            print(f"File not found: {filename}, skipping...")
            ax.set_title(model_name + " (N/A)", fontweight='bold')
            continue

        # Load data
        df = pd.read_csv(file_path)

        # 1. Numeric columns to process
        potential_numeric_cols = [
            'Threshold', 'Avg_Normalized_Fidelity', 'Avg_Original_Similarity', 'Avg_Subgraph_Similarity',
            'Std_Dev_Fidelity', 'Sample_Count',
            'Avg_Normalized_Fidelity_random', 'Avg_Subgraph_Similarity_random', 'Std_Dev_Fidelity_random'
        ]

        # Coerce to numeric
        for col in potential_numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        # Required columns
        essential_cols = ['Threshold', 'Avg_Normalized_Fidelity', 'Sample_Count']
        df = df.dropna(subset=essential_cols)

        # Drop rows with Threshold <= 0
        df = df[df['Threshold'] > 0.001].copy()

        if df.empty:
            ax.set_title(model_name + " (Empty)", fontweight='bold')
            continue

        # Prepare series
        x = df['Threshold'] * 100

        # Y series
        y_fidelity = df['Avg_Normalized_Fidelity']
        y_orig = df['Avg_Original_Similarity'] if 'Avg_Original_Similarity' in df.columns else np.zeros_like(x)
        y_sub = df['Avg_Subgraph_Similarity'] if 'Avg_Subgraph_Similarity' in df.columns else np.zeros_like(x)

        # Error band (ours)
        if 'Std_Dev_Fidelity' in df.columns:
            y_error = 1.96 * df['Std_Dev_Fidelity'] / np.sqrt(df['Sample_Count'] + 1e-9)
        else:
            y_error = np.zeros_like(y_fidelity)

        # Random baseline series
        if 'Avg_Normalized_Fidelity_random' in df.columns:
            y_random = df['Avg_Normalized_Fidelity_random']

            if 'Std_Dev_Fidelity_random' in df.columns:
                y_random_std = df['Std_Dev_Fidelity_random']
                y_random_error = 1.96 * y_random_std / np.sqrt(df['Sample_Count'] + 1e-9)
            else:
                y_random_error = np.zeros_like(y_random)
        else:
            y_random = np.zeros_like(y_fidelity)
            y_random_error = np.zeros_like(y_fidelity)

        # ---------------------------------------------------------
        # Draw order - z-order and alpha
        # ---------------------------------------------------------

        # 1. Baseline (original/subgraph) - bottom layer，lighter
        if 'Avg_Original_Similarity' in df.columns:
            ax.plot(x, y_orig, **style_orig, zorder=1, label='_nolegend_')
        if 'Avg_Subgraph_Similarity' in df.columns:
            ax.plot(x, y_sub, **style_sub, zorder=1, label='_nolegend_')

        # 2. Random Crop (red) -> middle layer
        if np.any(y_random > 0):
            ax.fill_between(x, y_random - y_random_error, y_random + y_random_error,
                            color=COLOR_RANDOM, alpha=0.15, linewidth=0, zorder=2)
        ax.plot(x, y_random, **style_random, zorder=2, label='_nolegend_')

        # 3. Fidelity (Ours) -> top layer - bright blue, emphasized
        ax.fill_between(x, y_fidelity - y_error, y_fidelity + y_error,
                        color=COLOR_FIDELITY, alpha=0.2, linewidth=0, zorder=3)
        ax.plot(x, y_fidelity, color=COLOR_FIDELITY, linewidth=3.5,
                marker='o', markersize=5, markevery=2,
                markerfacecolor='white', markeredgewidth=2,
                zorder=3, label='_nolegend_')

        # 4. Subplot styling
        ax.set_title(model_name, fontsize=20, fontweight='bold', pad=12)

        # Lighter, thinner grid lines
        ax.grid(True, linestyle='--', alpha=0.25, linewidth=0.8, color='#CCCCCC')
        ax.set_axisbelow(True)  # grid behind data

        if i % 5 == 0:
            ax.set_ylabel("Fidelity / Sim.", fontsize=18, fontweight='bold', labelpad=10)
        if i >= 5:
            ax.set_xlabel("Ratio $k$ (%)", fontsize=18, fontweight='bold', labelpad=10)

        ax.set_xlim(0.00001, 100)
        ax.set_ylim(0, 1.05)
        ax.xaxis.set_major_formatter(PercentFormatter())

        # Emphasize ticks
        ax.tick_params(axis='both', which='major', labelsize=16, pad=6)

        # Emphasize spines
        for spine in ax.spines.values():
            spine.set_linewidth(1.5)
            spine.set_color('#333333')

    # ================= 3. Legend in 10th panel =================

    ax_legend = axes_flat[9]
    ax_legend.axis('off')  # hide axes

    legend_elements = [
        Line2D([0], [0], color=COLOR_FIDELITY, lw=3.5, marker='o', markersize=6,
               markerfacecolor='white', markeredgewidth=2, label='Fidelity'),
        Line2D([0], [0], color=COLOR_RANDOM, lw=2.5, linestyle=':',
               marker='^', markersize=5, label='Random Crop'),
        Line2D([0], [0], color=COLOR_ORIG, lw=2.0, linestyle='--',
               label='Original Similarity'),
        Line2D([0], [0], color=COLOR_SUB, lw=2.0, linestyle='-.',
               label='Subgraph Similarity')
    ]

    # Place legend in 10th subplot
    legend1 = ax_legend.legend(handles=legend_elements,
                               loc='center',
                               frameon=True,
                               fontsize=18,
                               framealpha=0.9,
                               edgecolor='#CCCCCC',
                               fancybox=True,
                               shadow=True)

    for text in legend1.get_texts():
        text.set_fontweight('bold')

    # Tight layout - reduce spacing
    plt.subplots_adjust(wspace=0.12, hspace=0.30, top=0.96, bottom=0.04, left=0.05, right=0.98)

    # Save
    plt.savefig('fidelity_real_data_analysis.pdf', dpi=300)
    plt.savefig('fidelity_real_data_analysis.png', dpi=300)
    print("Figure saved: fidelity_real_data_analysis.pdf")
    # plt.show()

if __name__ == "__main__":
    plot_real_data_small_multiples()
