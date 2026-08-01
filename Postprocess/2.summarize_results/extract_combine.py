import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def process_improvement_heatmap(folder_path):
    # ================= 1. Configuration =================
    # Filename regex: extract acfg and bdg from compare_compare_acfg_bdg_ggnn.txt
    filename_pattern = re.compile(r"^([a-z]+)_([a-z]+)_ggnn")

    # 1. Extract combined method average Recall (bilingual regex for frozen logs)
    comb_pattern = re.compile(
        r"(?:Combined method|组合方法)[^:]*:\s*\n\s*-\s*(?:Average|平均) Recall:\s*([\d\.]+)%"
    )

    # 2. Extract Tool 1 average Recall
    t1_pattern = re.compile(
        r"^(?:Tool|工具) 1:\s*\n\s*-\s*(?:Average|平均) Recall:\s*([\d\.]+)%",
        re.MULTILINE,
    )

    # 3. Extract Tool 2 average Recall
    t2_pattern = re.compile(
        r"^(?:Tool|工具) 2:\s*\n\s*-\s*(?:Average|平均) Recall:\s*([\d\.]+)%",
        re.MULTILINE,
    )

    data_map = {}
    all_methods = set()

    if not os.path.exists(folder_path):
        print(f"❌ Path does not exist: {folder_path}")
        return

    # ================= 2. Data extraction =================
    print(f"[*] Scanning logs: {folder_path}")
    files = [f for f in os.listdir(folder_path) if "_ggnn" in f]
    for file_name in files:
        # 1. Parse filename for labels (e.g. acfg, bdg)
        name_match = filename_pattern.search(file_name)
        if not name_match:
            continue

        m1, m2 = name_match.group(1), name_match.group(2)
        all_methods.add(m1)
        all_methods.add(m2)

        # 2. Parse file content for values
        file_path = os.path.join(folder_path, file_name)
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

                m_comb = comb_pattern.search(content)
                m_t1 = t1_pattern.search(content)
                m_t2 = t2_pattern.search(content)

                if m_comb and m_t1 and m_t2:
                    # Get percentage value (e.g. 56.87)
                    val_comb = float(m_comb.group(1))
                    val_t1 = float(m_t1.group(1))
                    val_t2 = float(m_t2.group(1))

                    # === Core formula ===
                    # improvement = combined - max(tool1, tool2)
                    # divide by 100 for decimal (0.05 = 5%)
                    improvement = (val_comb - max(val_t1, val_t2)) / 100.0

                    data_map[(m1, m2)] = round((val_comb - val_t1) / 100.0, 4)
                    data_map[(m2, m1)] = round((val_comb - val_t2) / 100.0, 4)

        except Exception as e:
            print(f"  [!] Failed to read {file_name}: {e}")

    # ================= 3. Build matrix =================
    sorted_labels = sorted(list(all_methods))
    n = len(sorted_labels)
    matrix = np.zeros((n, n))  # zero matrix (diagonal stays 0)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue  # keep diagonal at 0

            l1 = sorted_labels[i]
            l2 = sorted_labels[j]

            if (l1, l2) in data_map:
                matrix[i][j] = data_map[(l1, l2)]

    # ================= 4. Print code block =================
    print("\n" + "-"*40)
    print("✅ Extraction complete. Generated matrix code:")
    print("-"*40)
    print(f"labels = {sorted_labels}\n")
    print("M = np.array([")
    for row in matrix:
        # Format: leading + for positives, 4 decimal places
        row_str = ", ".join([f"{x:+.4f}" for x in row])
        print(f"    [{row_str}],")
    print("])")
    print("-"*40 + "\n")

    # ================= 5. Plot difference heatmap =================
    plot_difference_heatmap(matrix, sorted_labels)

def plot_difference_heatmap(matrix, labels):
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "axes.titleweight": "bold",
    })
    df = pd.DataFrame(matrix, index=labels, columns=labels)
    # Plot style
    sns.set_theme(style="white", context="paper")
    plt.figure(figsize=(7.2, 5.8), dpi=150)
    # === Key settings ===
    # center=0: map zero to middle colorbar color (white)
    # cmap="vlag": diverging palette, or "RdBu_r"
    # vmin/vmax: symmetric color range

    # Auto symmetric limits
    max_abs = max(abs(matrix.min()), abs(matrix.max()))
    limit = max_abs * 1.1  # small margin

    sns.heatmap(
        df,
        annot=True,
        fmt="+.2%",  # percentage format
        center=0,   # center at 0
        cmap="RdBu_r",  # blue = positive improvement, red = decline
                       # Alternatives: "RdBu" or "PiYG"
                       # Using "RdBu_r" here
        vmin=-limit,
        vmax=limit,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Recall Improvement"},
        annot_kws={"fontsize": 8}
    )

    # plt.title("Combination Improvement Heatmap", fontsize=14, weight='bold', pad=15)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    save_path = "improvement_heatmap.pdf"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig("improvement_heatmap.png", dpi=300, bbox_inches='tight')
    print(f"✅ Heatmap saved to: {save_path}")
    plt.show()
def generate_combined_performance_matrix(folder_path):
    # ================= Configuration =================

    # 1. Filename regex for "acfg_bdg_ggnn" files
    # Extract method names m1 and m2
    filename_pattern = re.compile(r"^([a-z]+)_([a-z]+)_ggnn")

    # 2. Content regex: extract only Combined method Average Recall
    # Match: "Combined method...Average Recall: 56.8778%" (multiline)
    comb_pattern = re.compile(
        r"(?:Combined method|组合方法).*?(?:Average|平均) Recall:\s*([\d\.]+)%",
        re.DOTALL,
    )

    data_map = {}
    all_methods = set()

    if not os.path.exists(folder_path):
        print(f"❌ Path does not exist: {folder_path}")
        return

    # ================= Data extraction =================
    # All files under the directory whose names contain _ggnn
    files = [f for f in os.listdir(folder_path) if "_ggnn" in f]

    print(f"[*] Found {len(files)} files; extracting combined performance...")

    for file_name in files:
        # Parse filename: acfg_bdg_ggnn -> m1=acfg, m2=bdg
        match = filename_pattern.search(file_name)
        if not match:
            continue

        m1, m2 = match.group(1), match.group(2)
        # Skip identical names (rare)
        if m1 == m2:
            continue

        all_methods.add(m1)
        all_methods.add(m2)

        file_path = os.path.join(folder_path, file_name)
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

                # Extract combined Recall
                m_comb = comb_pattern.search(content)

                if m_comb:
                    val_comb = float(m_comb.group(1))

                    # === Core logic ===
                    # Store absolute combined performance
                    # Convert percent to decimal
                    combined_performance = val_comb / 100.0

                    # Bidirectional map (A+B == B+A)
                    data_map[(m1, m2)] = combined_performance
                    data_map[(m2, m1)] = combined_performance

        except Exception as e:
            print(f"  [!] Error reading {file_name}: {e}")

    # ================= Build matrix =================
    # 1. Auto-generate sorted labels
    sorted_labels = sorted(list(all_methods))
    n = len(sorted_labels)

    # 2. Zero matrix (diagonal 0)
    matrix = np.zeros((n, n))

    # 3. Fill data
    for i in range(n):
        for j in range(n):
            if i == j:
                continue  # diagonal stays 0

            label_i = sorted_labels[i]
            label_j = sorted_labels[j]

            if (label_i, label_j) in data_map:
                matrix[i][j] = data_map[(label_i, label_j)]

    # ================= Output =================
    print("\n" + "="*50)
    print("✅ [Combined absolute performance] Extraction complete. Copy code below:")
    print("="*50)

    print(f"labels = {sorted_labels}\n")

    print("M_combined = np.array([")
    for row in matrix:
        # Format: 4 decimal places
        # Values are absolute Recall (e.g. 0.5688)
        row_str = ", ".join([f"{x:.4f}" for x in row])
        print(f"    [{row_str}],")
    print("])")

if __name__ == "__main__":
    # Set your log folder path
    LOG_FOLDER =  r"./vuln_results_combine"
    process_improvement_heatmap(LOG_FOLDER)
    generate_combined_performance_matrix(LOG_FOLDER)