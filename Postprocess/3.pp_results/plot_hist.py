import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patheffects as path_effects
from matplotlib.patches import Patch

# ================= Configuration =================
# Global font/line settings for print clarity
plt.rcParams.update({
    'font.size': 16,              # larger base font
    'axes.linewidth': 2.0,        # thicker axes border
    'xtick.major.width': 2.0,     # thicker X ticks
    'ytick.major.width': 2.0,     # thicker Y ticks
    'xtick.major.size': 7,        # longer tick marks
    'ytick.major.size': 7,
    'font.family': 'Arial',       # Arial font (matches radar chart)
    'font.weight': 'normal'
})


# Color scheme - aligned with radar chart
COLOR1 = '#FF7F50'  # coral (GGNN)
COLOR2 = '#4169E1'  # royal blue (S2V)
COLOR_OVERLAP = '#9A7FB0'  # muted purple-gray blend

# Legacy hard-coded data (commented; use vuln_results histograms)
# EXPERIMENT_DATA = [
#     {'GGNN': ([75, 16, 45, 67, 59, 43, 40, 24, 21, 174], 0.564), 'S2V': ([96, 32, 50, 86, 55, 60, 37, 21, 21, 106], 0.469)},
#     ...
# ]

from vuln_plot_data import HIST_LABELS, load_histogram_data

_HIST_DATA = load_histogram_data()
EXPERIMENT_DATA = [
    {
        'GGNN': _HIST_DATA[i]['GGNN'],
        'S2V': _HIST_DATA[i]['S2V'],
    }
    for i in range(9)
]

TITLES = HIST_LABELS

def frequency_to_samples(frequencies):
    """Synthesize jittered samples from bin counts"""
    samples = []
    bin_edges = np.linspace(0, 1, 11)
    for i, count in enumerate(frequencies):
        bin_center = (bin_edges[i] + bin_edges[i+1]) / 2
        bin_width = bin_edges[i+1] - bin_edges[i]
        noise = np.random.uniform(-0.045, 0.045, count)
        samples.extend([bin_center + n for n in noise])
    return np.array(samples)

def plot_single_subplot(ax, idx):
    """Core logic for one histogram panel"""
    data = EXPERIMENT_DATA[idx]
    ggnn_frequencies, ggnn_mean = data['GGNN'][0], data['GGNN'][1]
    s2v_frequencies, s2v_mean = data['S2V'][0], data['S2V'][1]

    # Generate samples
    np.random.seed(42 + idx)
    ggnn_samples = frequency_to_samples(ggnn_frequencies)
    s2v_samples = frequency_to_samples(s2v_frequencies)

    # Histogram params
    bins = np.linspace(0, 1, 21)
    ggnn_counts, _ = np.histogram(ggnn_samples, bins=bins)
    s2v_counts, _ = np.histogram(s2v_samples, bins=bins)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_width = bins[1] - bins[0]

    # Draw histogram bars - thicker axes border
    for i in range(len(ggnn_counts)):
        g_h, s_h = ggnn_counts[i], s2v_counts[i]
        common_kwargs = {'width': bin_width, 'edgecolor': 'white', 'linewidth': 1.2}  # thicker axes border

        if g_h > 0 and s_h > 0:
            min_h, max_h = min(g_h, s_h), max(g_h, s_h)
            high_color = COLOR1 if g_h > s_h else COLOR2

            ax.bar(bin_centers[i], max_h, color=high_color, **common_kwargs)
            ax.bar(bin_centers[i], min_h, color=COLOR_OVERLAP, alpha=0.85, **common_kwargs)
        elif g_h > 0:
            ax.bar(bin_centers[i], g_h, color=COLOR1, **common_kwargs)
        elif s_h > 0:
            ax.bar(bin_centers[i], s_h, color=COLOR2, **common_kwargs)

    # Mean line (bold, radar-chart style)
    ax.axvline(ggnn_mean, color=COLOR1, linestyle='-', linewidth=3.0, alpha=0.9)
    ax.axvline(s2v_mean, color=COLOR2, linestyle='--', linewidth=3.0, alpha=0.9)

    # Annotations with larger font
    y_max = max(max(ggnn_frequencies), max(s2v_frequencies))
    y_pos_ggnn = y_max * 0.88
    y_pos_s2v = y_max * 0.72

    # Text outline for contrast
    text_path_effect = [path_effects.withStroke(linewidth=4, foreground="white")]

    font_params = {'fontsize': 20, 'fontweight': 'bold', 'path_effects': text_path_effect}  # 16 -> 20

    ax.text(ggnn_mean + 0.02, y_pos_ggnn, f'{ggnn_mean*100:.1f}%', color=COLOR1, **font_params)
    ax.text(s2v_mean - 0.02, y_pos_s2v, f'{s2v_mean*100:.1f}%', color=COLOR2, ha='right', **font_params)

    # Axis limits
    ax.set_xlim(-0.02, 1.02)  # slight margin on x
    ax.set_ylim(0, y_max * 1.35)  # headroom on y

    # Tick formatting
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels(['0', '.2', '.4', '.6', '.8', '1.0'], fontsize=14)

    ax.set_title(TITLES[idx], fontsize=20, fontweight='bold', pad=12)
    ax.tick_params(axis='y', labelsize=14)

    # Emphasize grid
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)
    ax.set_axisbelow(True)

# ================= Main plotting flow =================

# Larger figure (radar-chart proportions)
fig, axes = plt.subplots(2, 5, figsize=(22, 9), dpi=300)
flat_axes = axes.flatten()

for i in range(9):  # plot 9 panels only
    plot_single_subplot(flat_axes[i], i)

    # Panel labels
    if i % 5 == 0:
        flat_axes[i].set_ylabel('Count', fontsize=18, fontweight='bold', labelpad=12)
    if i >= 5:
        flat_axes[i].set_xlabel('Recall', fontsize=18, fontweight='bold', labelpad=12)

# Legend in 10th panel
ax_legend = flat_axes[9]
ax_legend.axis('off')

# Legend styling (radar-chart style)
from matplotlib.lines import Line2D

legend_elements = [
    Patch(facecolor=COLOR1, edgecolor='white', linewidth=1.5, label='GGNN'),
    Patch(facecolor=COLOR2, edgecolor='white', linewidth=1.5, label='Structure2Vec'),
    Patch(facecolor=COLOR_OVERLAP, edgecolor='white', linewidth=1.5, label='Overlap')
]

# Place legend in 10th subplot
legend1 = ax_legend.legend(handles=legend_elements,
                           loc='center',
                           fontsize=18,
                           frameon=True,
                           framealpha=0.9,
                           edgecolor='#CCCCCC',
                           fancybox=True,
                           shadow=True)

for text in legend1.get_texts():
    text.set_fontweight('bold')

# Tight layout
plt.subplots_adjust(wspace=0.28, hspace=0.35, left=0.05, right=0.98, top=0.96, bottom=0.08)

# Save
plt.savefig('hist_high_res.pdf', dpi=300)
plt.savefig('hist_high_res.png', dpi=300)

print("Done. Saved 'hist_high_res.pdf' (preferred for the paper) and 'hist_high_res.png'")
# plt.show()