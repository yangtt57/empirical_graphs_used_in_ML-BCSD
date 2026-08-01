import os
import re
import numpy as np

def generate_overlap_matrix_code(folder_path):
    # ================= Configuration =================
    # Filename regex: extract A and B from compare_compare_A_B_ggnn.txt
    filename_pattern = re.compile(r"compare_compare_([^_]+)_([^_]+)_ggnn\.txt")
    # Content regex: extract numeric value
    content_pattern = re.compile(
        r"(?:Overlap Coefficient|重叠系数 \(Overlap Coefficient\)):\s*([0-9\.]+)"
    )
    # ===========================================

    data_map = {}
    all_methods = set()

    if not os.path.exists(folder_path):
        print(f"Error: path does not exist -> {folder_path}")
        return

    # 1. Scan files and extract data
    files = [f for f in os.listdir(folder_path) if f.endswith(".txt")]

    for file_name in files:
        # Parse filename
        name_match = filename_pattern.match(file_name)
        if not name_match:
            continue

        m1, m2 = name_match.group(1), name_match.group(2)
        all_methods.add(m1)
        all_methods.add(m2)

        # Parse content
        file_path = os.path.join(folder_path, file_name)
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                val_match = content_pattern.search(content)
                if val_match:
                    score = float(val_match.group(1))
                    # Store bidirectional mapping
                    data_map[(m1, m2)] = score
                    data_map[(m2, m1)] = score
        except Exception as e:
            print(f"Error reading {file_name}: {e}")

    # 2. Build matrix
    # Sort labels for stable output order
    sorted_labels = sorted(list(all_methods))
    n = len(sorted_labels)

    # Identity on diagonal, 0 elsewhere
    matrix = np.eye(n)

    # Fill matrix
    for i in range(n):
        for j in range(n):
            if i == j:
                continue  # diagonal is already 1.0

            label_i = sorted_labels[i]
            label_j = sorted_labels[j]

            # Lookup value
            if (label_i, label_j) in data_map:
                matrix[i][j] = data_map[(label_i, label_j)]
            else:
                # Missing pair stays 0
                pass

    # 3. Format output
    print("-" * 30)
    print("✅ Extraction complete. Copy the code block below:")
    print("-" * 30)

    # Print labels
    print(f"labels = {sorted_labels}")
    print("")

    # Print matrix in numpy array format
    print("M = np.array([")
    for row in matrix:
        # Format row with 4 decimal places
        row_str = ", ".join([f"{x:.4f}" for x in row])
        print(f"    [{row_str}],")
    print("])")
    print("-" * 30)

if __name__ == "__main__":
    # ================= Configuration =================
    # Set your folder path (e.g. './logs')
    TARGET_FOLDER_PATH = r"./vuln_results_compare"
    # ===========================================

    generate_overlap_matrix_code(TARGET_FOLDER_PATH)