import pickle
import numpy as np
import pandas as pd
import os

def find_nearest_threshold(target_threshold, available_thresholds, search_range=0.06):
    """
    Find the threshold in available_thresholds closest to target_threshold

    Args:
        target_threshold: target threshold (float)
        available_thresholds: list of available thresholds (str)
        search_range: search radius (default ±0.06)

    Returns:
        Closest threshold (str), or None if not found
    """
    target_val = float(target_threshold)

    # Convert string thresholds to float and filter by search range
    candidates = []
    for th_str in available_thresholds:
        try:
            th_val = float(th_str)
            if abs(th_val - target_val) <= search_range:
                candidates.append((abs(th_val - target_val), th_str))
        except:
            continue

    # Sort by distance and return nearest
    if candidates:
        candidates.sort(key=lambda x: x[0])
        return candidates[0][1]

    return None

def calculate_detailed_fidelity(pkl_path, output_csv_path):
    print(f"Loading data from {pkl_path}...")

    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        print(f"Loaded {len(data)} samples.")
    except Exception as e:
        print(f"Error loading pickle file: {e}")
        return

    # 1. Target thresholds (0.00, 0.05 - 1.00, step 0.05)
    # 0.00 is true node-only forward; no neighbor fallback if old pkl lacks it.
    target_values = [0.0] + [round(float(x), 2)
                             for x in np.arange(0.05, 1.01, 0.05)]
    target_keys = [f"{x:.2f}" for x in target_values]

    results_list = []

    print("Processing statistics for each threshold...")

    # 2. Aggregate statistics per threshold
    for k_str in target_keys:
        # Per-threshold sample accumulators
        ratios = []
        sub_sims = []
        orig_sims = []

        ratios_random = []
        sub_sims_random = []
        actual_keys = []
        actual_keys_random = []

        missing_count = 0
        fallback_count = 0  # nearest-threshold fallback count

        for sample in data:
            # Handle tuple-wrapped samples
            if isinstance(sample, tuple):
                sample_data = sample[1]
            else:
                sample_data = sample

            try:
                # Original similarity
                original_sim = sample_data.get('original_similarity', 0)
                if original_sim <= 0.5:
                    continue

                # Stats at this threshold
                threshold_stats = sample_data.get('threshold_stats', {})
                threshold_stats_random = sample_data.get('random_threshold_stats', {})

                # Resolve target threshold key
                actual_key = k_str
                actual_key_random = k_str

                # If missing, find nearest threshold
                if k_str not in threshold_stats and k_str == "0.00":
                    missing_count += 1
                    continue
                if k_str not in threshold_stats:
                    nearest = find_nearest_threshold(k_str, list(threshold_stats.keys()))
                    if nearest:
                        actual_key = nearest
                        fallback_count += 1
                    else:
                        missing_count += 1
                        continue

                # Main (masked) stats
                if actual_key in threshold_stats:
                    sub_sim = threshold_stats[actual_key]['subgraph_similarity']
                    if sub_sim < 0:
                        continue

                    ratio = sub_sim / original_sim
                    ratios.append(ratio)
                    sub_sims.append(sub_sim)
                    orig_sims.append(original_sim)
                    actual_keys.append(actual_key)

                # Random baseline stats
                if k_str not in threshold_stats_random and k_str == "0.00":
                    continue
                if k_str not in threshold_stats_random:
                    nearest_random = find_nearest_threshold(k_str, list(threshold_stats_random.keys()))
                    if nearest_random:
                        actual_key_random = nearest_random
                    else:
                        continue

                if actual_key_random in threshold_stats_random:
                    sub_sim_random = threshold_stats_random[actual_key_random]['subgraph_similarity']
                    if sub_sim_random < 0:
                        continue

                    ratio_random = sub_sim_random / original_sim
                    ratios_random.append(ratio_random)
                    sub_sims_random.append(sub_sim_random)
                    actual_keys_random.append(actual_key_random)

            except Exception as e:
                continue

        # 3. Compute means
        if len(ratios) > 0:
            avg_ratio = np.mean(ratios)
            std_dev = np.std(ratios)
            avg_sub_sim = np.mean(sub_sims)
            avg_orig_sim = np.mean(orig_sims)
        else:
            avg_ratio = 0
            std_dev = 0
            avg_sub_sim = 0
            avg_orig_sim = 0

        if len(ratios_random) > 0:
            avg_ratio_r = np.mean(ratios_random)
            std_dev_r = np.std(ratios_random)
            avg_sub_sim_r = np.mean(sub_sims_random)
        else:
            avg_ratio_r = 0
            std_dev_r = 0
            avg_sub_sim_r = 0

        results_list.append({
            'Threshold': k_str,
            'Avg_Normalized_Fidelity': avg_ratio,
            'Avg_Subgraph_Similarity': avg_sub_sim,
            'Std_Dev_Fidelity': std_dev,
            'Avg_Normalized_Fidelity_random': avg_ratio_r,
            'Avg_Subgraph_Similarity_random': avg_sub_sim_r,
            'Std_Dev_Fidelity_random': std_dev_r,
            'Avg_Original_Similarity': avg_orig_sim,
            'Sample_Count': len(ratios),
            'Random_Sample_Count': len(ratios_random),
            'Actual_Thresholds': '|'.join(sorted(set(actual_keys))),
            'Actual_Thresholds_random': '|'.join(sorted(set(actual_keys_random))),
            'Fallback_Count': fallback_count,  # nearest-threshold fallback uses
            'Missing_Count': missing_count     # fully missing count
        })

        # Brief log
        if len(ratios) > 0:
            fallback_msg = f" (fallback:{fallback_count})" if fallback_count > 0 else ""
            print(f"  k={k_str}: Ratio={avg_ratio:.4f}, SubSim={avg_sub_sim:.4f}, "
                  f"SubSim_random={avg_sub_sim_r:.4f}, OrigSim={avg_orig_sim:.4f}{fallback_msg}")

    # 4. Save CSV
    df = pd.DataFrame(results_list)

    # Column order
    cols = ['Threshold', 'Avg_Normalized_Fidelity', 'Avg_Subgraph_Similarity',
            'Std_Dev_Fidelity', 'Avg_Normalized_Fidelity_random',
            'Avg_Subgraph_Similarity_random', 'Std_Dev_Fidelity_random',
            'Avg_Original_Similarity', 'Sample_Count', 'Random_Sample_Count',
            'Actual_Thresholds', 'Actual_Thresholds_random',
            'Fallback_Count', 'Missing_Count']
    df = df[cols]

    df.to_csv(output_csv_path, index=False)
    print(f"\nSuccessfully saved detailed results to {output_csv_path}")

    # Print summary statistics
    total_fallbacks = df['Fallback_Count'].sum()
    total_missing = df['Missing_Count'].sum()
    print(f"\nSummary:")
    print(f"  Total fallback usages: {total_fallbacks}")
    print(f"  Total missing data: {total_missing}")
    print("\nPreview:")
    print(df.head(10))

# --- Run ---
import sys
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python collect_explain.py <input_pkl> <output_csv>")
        sys.exit(1)

    INPUT_FILE = sys.argv[1]
    OUTPUT_FILE = sys.argv[2]

    if os.path.exists(INPUT_FILE):
        calculate_detailed_fidelity(INPUT_FILE, OUTPUT_FILE)
    else:
        print(f"Error: File {INPUT_FILE} not found.")
