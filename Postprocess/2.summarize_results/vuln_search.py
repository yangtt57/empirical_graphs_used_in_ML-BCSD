import json
import numpy as np
import faiss
import pickle
import torch
import sys
from tqdm import tqdm

def load_embeddings_tensor(embedding_path):
    """
    Load embedding tensor.
    Input: pkl file containing torch.Tensor
    Output: numpy array (float32)
    """
    print(f"[*] Loading embedding tensor: {embedding_path} ...")
    with open(embedding_path, 'rb') as f:
        tensor_data = pickle.load(f)

    # Ensure data is a Tensor
    if isinstance(tensor_data, torch.Tensor):
        # If on GPU, move to CPU and convert to numpy
        vectors = tensor_data.cpu().numpy()
    else:
        # If already numpy
        vectors = np.array(tensor_data)

    print(f"[*] Tensor loaded. Shape: {vectors.shape}")
    return vectors.astype('float32')

def normalize_vectors(vectors):
    """
    L2 normalization for cosine similarity
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    return vectors / norms

def build_index(vectors):
    """
    Build Faiss index
    """
    print("[*] Building FAISS index ...")

    # 1. Normalize
    vectors = normalize_vectors(vectors)

    # 2. Build index
    dimension = vectors.shape[1]
    # Use inner product (equivalent to cosine after normalization)
    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    print(f"[*] Index built. Total vectors: {index.ntotal}")
    return index, vectors
def print_recall_histogram(recall_list):
    """
    Compute and print Recall distribution histogram
    Bins: [0.0, 0.1), [0.1, 0.2), ..., [0.9, 1.0)
    """
    total_cves = len(recall_list)
    if total_cves == 0:
        print("No valid CVE data available for statistics.")
        return

    bins = [0] * 10

    for r in recall_list:

        if r == 1.0:
            bins[9] += 1
        else:
            # e.g. 0.85 * 10 = 8.5 -> int(8.5) = 8 -> bin 8
            idx = int(r * 10)
            bins[idx] += 1

    # --- Print table ---
    print("\n" + "="*60)
    print("📊 Recall distribution histogram")
    print("="*60)
    print(f"{'Recall Range':<20} | {'CVE Count':<12} | {'Percentage'}")
    print("-" * 60)

    for i in range(10):
        low = i / 10.0
        high = (i + 1) / 10.0

        count = bins[i]
        percent = (count / total_cves) * 100

        # Format range string, e.g. "[0.0, 0.1)"
        range_str = f"[{low:.1f}, {high:.1f})"

        print(f"{range_str:<20} | {count:<12} | {percent:6.2f}%")

    print("-" * 60)

class TeeOutput:
    """Mirror output to both file and console"""
    def __init__(self, file_path):
        self.terminal = sys.stdout
        self.log = open(file_path, 'w', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()

def collect_failed_queries(json_path, embedding_path, failure_mode="threshold:0.3"):
    """
    Collect failed queries

    failure_mode options:
    - "any": failure if any homologous function is missed (hits < target_k)
    - "all": failure only if no homologous function is found (hits == 0)
    - "majority": failure if fewer than half are found (hits < target_k / 2)
    - "threshold": custom threshold ratio

    Returns:
    - failed_queries: set of failed query_idx values
    - query_details: per-query details {query_idx: {"hits": x, "target": y, "recall": z}}
    """
    with open(json_path, 'r') as f:
        vuln_data = json.load(f)

    raw_vectors = load_embeddings_tensor(embedding_path)
    index, normalized_vectors = build_index(raw_vectors)

    total_vectors_count = raw_vectors.shape[0]
    failed_queries = set()
    query_details = {}  # per-query details

    print(f"[*] Collecting failed queries (mode: {failure_mode}) ...")

    for cve_id, functions in tqdm(vuln_data.items(), desc="Processing CVEs"):
        for func_name, archs in functions.items():

            ground_truth_indices = []

            for arch, opts in archs.items():
                for opt, items in opts.items():
                    if not items:
                        continue
                    for item in items:
                        idx = item['idx']
                        if 0 <= idx < total_vectors_count:
                            ground_truth_indices.append(idx)

            ground_truth_indices = list(set(ground_truth_indices))
            num_variants = len(ground_truth_indices)

            if num_variants < 2:
                continue

            ground_truth_set = set(ground_truth_indices)
            target_k_per_query = num_variants - 1

            for query_idx in ground_truth_indices:
                query_vec = normalized_vectors[query_idx].reshape(1, -1)
                search_k = num_variants + 20
                D, I = index.search(query_vec, k=search_k)

                hits = 0
                found_count = 0

                for retrieved_idx in I[0]:
                    if retrieved_idx == -1:
                        continue
                    if retrieved_idx == query_idx:
                        continue
                    if retrieved_idx in ground_truth_set:
                        hits += 1
                    found_count += 1
                    if found_count >= target_k_per_query:
                        break

                # record details
                recall = hits / target_k_per_query if target_k_per_query > 0 else 0
                query_details[query_idx] = {
                    "hits": hits,
                    "target": target_k_per_query,
                    "recall": recall,
                    "cve_id": cve_id,
                    "func_name": func_name
                }

                # determine failure by mode
                is_failed = False

                if failure_mode == "any":
                    # failure if not 100% hit rate
                    is_failed = hits < target_k_per_query
                elif failure_mode == "all":
                    # failure if none found
                    is_failed = hits == 0
                elif failure_mode == "majority":
                    # failure if fewer than half are found
                    is_failed = hits < target_k_per_query / 2
                elif failure_mode.startswith("threshold:"):
                    # custom threshold, e.g. threshold:0.3 means recall < 0.3
                    threshold = float(failure_mode.split(":")[1])
                    is_failed = recall < threshold

                if is_failed:
                    failed_queries.add(query_idx)

    return failed_queries, query_details
import os
def run_vulnerability_search(json_path, embedding_path, output_file=None):
    original_stdout = sys.stdout
    tee = None

    if output_file:
        os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)
        tee = TeeOutput(output_file)
        sys.stdout = tee

    try:
        # 1. Load data
        with open(json_path, 'r') as f:
            vuln_data = json.load(f)

        # 2. Load vectors and build index
        raw_vectors = load_embeddings_tensor(embedding_path)
        index, normalized_vectors = build_index(raw_vectors)

        total_vectors_count = raw_vectors.shape[0]

        cve_results = {}

        print("[*] Running vulnerability query experiment ...")

        # 3. Iterate over each CVE
        for cve_id, functions in tqdm(vuln_data.items(), desc="Processing CVEs"):

            cve_hits_m = 0
            cve_total_t = 0
            valid_groups = 0

            for func_name, archs in functions.items():

                # --- Step A: collect valid idx (ground truth) ---
                ground_truth_indices = []

                for arch, opts in archs.items():
                    for opt, items in opts.items():
                        if not items: continue # skip empty list

                        for item in items:
                            idx = item['idx']

                            # Bounds check: ensure idx is in range
                            if 0 <= idx < total_vectors_count:
                                ground_truth_indices.append(idx)
                            else:
                                print(f"[Warn] CVE {cve_id} idx {idx} out of range in embedding index, skipped.")

                # Deduplicate
                ground_truth_indices = list(set(ground_truth_indices))
                num_variants = len(ground_truth_indices)

                # Need at least 2 valid variants to query
                if num_variants < 2:
                    continue

                valid_groups += 1
                ground_truth_set = set(ground_truth_indices)

                # Dynamic target T (excluding self)
                target_k_per_query = num_variants - 1

                # --- Step B: rotate queries ---
                for query_idx in ground_truth_indices:

                    # 1. Get query vector (from normalized matrix)
                    # reshape(1, -1) because faiss expects 2D input
                    query_vec = normalized_vectors[query_idx].reshape(1, -1)

                    # 2. Search
                    # Use slightly larger K in case self is not first (rare)
                    search_k = num_variants + 20
                    D, I = index.search(query_vec, k=search_k)

                    hits = 0
                    found_count = 0

                    # 3. Check results
                    # I[0] contains returned indices (idx)
                    for retrieved_idx in I[0]:
                        if retrieved_idx == -1: continue

                        # Skip query itself
                        if retrieved_idx == query_idx:
                            continue

                        # Check ground-truth hit
                        if retrieved_idx in ground_truth_set:
                            hits += 1

                        found_count += 1

                        # Truncate: only first T valid results
                        if found_count >= target_k_per_query:
                            break

                    cve_hits_m += hits
                    cve_total_t += target_k_per_query

                    print(hits, target_k_per_query, query_idx)

            # 4. Record results
            recall = 0.0
            if cve_total_t > 0:
                recall = cve_hits_m / cve_total_t

            cve_results[cve_id] = {
                "recall": recall,
                "m": cve_hits_m,
                "t": cve_total_t,
                "valid_groups": valid_groups
            }

        # 5. Print statistics
        print("\n" + "="*60)
        print(f"{'CVE ID':<20} | {'Recall':<10} | {'Hit/Total':<15} | {'Groups'}")
        print("-" * 60)

        recalls = []
        total_m = 0
        total_t = 0

        for cve_id, res in cve_results.items():
            if res['t'] > 0: # only print/stat rows with valid data
                recalls.append(res['recall'])
                total_m += res['m']
                total_t += res['t']
                print(f"{cve_id:<20} | {res['recall']:.4f}     | {res['m']}/{res['t']:<13} | {res['valid_groups']}")

        print("="*60)
        if recalls:
            print(f"📈 Average Recall (Macro): {np.mean(recalls):.4%}")
            print_recall_histogram(recalls)
        else:
            print("No valid queries were executed.")
    finally:
        if tee:
            sys.stdout = original_stdout
            tee.close()
            print(f"✅ Results saved to: {output_file}")


def calculate_overlap(set_a, set_b):
    """
    Compute overlap coefficient: overlap(A, B) = |A ∩ B| / min(|A|, |B|)
    """
    if len(set_a) == 0 or len(set_b) == 0:
        return 0.0

    intersection = len(set_a & set_b)
    min_size = min(len(set_a), len(set_b))

    return intersection / min_size


def compare_two_methods(json_path, embedding_path_1, embedding_path_2,
                        failure_mode="any", output_file=None):
    """
    Compare failures between two methods and compute overlap

    failure_mode: "any", "all", "majority", "threshold:X"
    """
    original_stdout = sys.stdout
    tee = None

    if output_file:
        os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)
        tee = TeeOutput(output_file)
        sys.stdout = tee

    try:
        print("="*70)
        print(f"📋 Failure determination mode: {failure_mode}")
        print("="*70)

        print("\n" + "="*60)
        print("🔍 Collecting failed queries for method 1")
        print("="*60)
        failed_set_1, details_1 = collect_failed_queries(json_path, embedding_path_1, failure_mode)
        print(f"Method 1 failed query count: {len(failed_set_1)}")

        print("\n" + "="*60)
        print("🔍 Collecting failed queries for method 2")
        print("="*60)
        failed_set_2, details_2 = collect_failed_queries(json_path, embedding_path_2, failure_mode)
        print(f"Method 2 failed query count: {len(failed_set_2)}")

        # Compute overlap coefficient
        overlap_coef = calculate_overlap(failed_set_1, failed_set_2)

        # Compute intersection and exclusive failures
        intersection = failed_set_1 & failed_set_2
        only_in_1 = failed_set_1 - failed_set_2
        only_in_2 = failed_set_2 - failed_set_1

        print("\n" + "="*70)
        print("📊 Failed query comparison results")
        print("="*70)
        print(f"Method 1 failures (|A|): {len(failed_set_1)}")
        print(f"Method 2 failures (|B|): {len(failed_set_2)}")
        print(f"Shared failures (|A ∩ B|): {len(intersection)}")
        print(f"Method 1 only (|A - B|): {len(only_in_1)}")
        print(f"Method 2 only (|B - A|): {len(only_in_2)}")
        print("-" * 70)
        print(f"🎯 Overlap Coefficient: {overlap_coef:.4f}")
        print("="*70)

        # Detailed analysis of shared failures
        if intersection:
            print("\n" + "="*70)
            print("🔬 Detailed comparison of shared failed queries (first 20)")
            print("="*70)
            print(f"{'Query IDX':<12} | {'Method1 Recall':<15} | {'Method2 Recall':<15} | CVE ID")
            print("-" * 70)

            for i, q_idx in enumerate(list(intersection)[:20]):
                r1 = details_1.get(q_idx, {}).get('recall', 0)
                r2 = details_2.get(q_idx, {}).get('recall', 0)
                cve = details_1.get(q_idx, {}).get('cve_id', 'N/A')
                print(f"{q_idx:<12} | {r1:.4f}          | {r2:.4f}          | {cve}")

        # Failure severity distribution
        print("\n" + "="*70)
        print("📈 Recall distribution comparison for failed queries")
        print("="*70)

        for method_name, failed_set, details in [("Method 1", failed_set_1, details_1),
                                                   ("Method 2", failed_set_2, details_2)]:
            if not failed_set:
                continue
            recalls = [details[q]['recall'] for q in failed_set if q in details]
            if recalls:
                print(f"\n{method_name} failed query stats:")
                print(f"  - Complete failure (recall=0): {sum(1 for r in recalls if r == 0)} ({sum(1 for r in recalls if r == 0)/len(recalls)*100:.1f}%)")
                print(f"  - Partial failure (0<recall<0.5): {sum(1 for r in recalls if 0 < r < 0.5)} ({sum(1 for r in recalls if 0 < r < 0.5)/len(recalls)*100:.1f}%)")
                print(f"  - Nearly successful (recall>=0.5): {sum(1 for r in recalls if r >= 0.5)} ({sum(1 for r in recalls if r >= 0.5)/len(recalls)*100:.1f}%)")
                print(f"  - Average Recall: {np.mean(recalls):.4f}")

        return {
            "failed_set_1": failed_set_1,
            "failed_set_2": failed_set_2,
            "details_1": details_1,
            "details_2": details_2,
            "intersection": intersection,
            "only_in_1": only_in_1,
            "only_in_2": only_in_2,
            "overlap_coefficient": overlap_coef
        }

    finally:
        if tee:
            sys.stdout = original_stdout
            tee.close()
            print(f"✅ Results saved to: {output_file}")

if __name__ == "__main__":
    # Portable examples (the environment variables may point outside the checkout):
    # JSON_PATH = "${MLBCSD_CODE_ROOT}/Postprocess/1.generate_testing/matched_filtered_dfg.json"
    # EMBEDDING_PATH = "${MLBCSD_RESULTS_ROOT}/EXPs/dfg-opcxxx/<run>/0/last/testing_Dataset-3.pkl"
    # json_path = sys.argv[1] # JSON with idx info
    # embedding_path = sys.argv[2] # pkl file with tensor
    # type = sys.argv[3]
    # output_file = f"./vuln_results/{type}.txt"
    # run_vulnerability_search(json_path, embedding_path, output_file)

    if len(sys.argv) >= 5 and sys.argv[1] == "--compare":
        # Compare mode:
        # python vuln_search.py --compare <json_path> <emb1> <emb2> [failure_mode] [output_file]
        # failure_mode: any, all, majority, threshold:0.3
        json_path = sys.argv[2]
        embedding_path_1 = sys.argv[3]
        embedding_path_2 = sys.argv[4]
        failure_mode = sys.argv[5] if len(sys.argv) > 5 else "any"
        output_file = f"./vuln_results_compare/compare_{sys.argv[6]}.txt"if len(sys.argv) > 6 else f"./vuln_results/compare_{failure_mode}.txt"

        compare_two_methods(json_path, embedding_path_1, embedding_path_2,
                           failure_mode, output_file)
    else:
        # Default mode
        json_path = sys.argv[1]
        embedding_path = sys.argv[2]
        type_name = sys.argv[3]
        output_file = f"./vuln_results/{type_name}.txt"
        run_vulnerability_search(json_path, embedding_path, output_file)
