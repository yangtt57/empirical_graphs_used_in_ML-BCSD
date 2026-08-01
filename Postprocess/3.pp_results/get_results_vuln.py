from os.path import join
import sys
PROJ_ROOT = "../.."
EXPERIMENT_ROOT = join(PROJ_ROOT, "Outputs/EXPs")

import pandas as pd
from utils import get_groupped_dataframe, id_map

# Dataset 3 configuration
DATASET = 3
POOL_SIZES = [100, 1000, 10000]
ARCHITECTURES = ['arm', 'mips', 'x64']

def process_pool_size_arch(poolsize, arch, dataset):
    """Process one pool size and architecture."""
    result_fn = f'summary_xo-1000-{poolsize}-{arch}_Ds{dataset}_MRR_Recall_max.csv'

    print(f"\n{'='*80}")
    print(f"Loading results for Dataset {dataset}, Pool size: {poolsize}, Arch: {arch}")
    print(f"{'='*80}\n")

    # Load one summary file
    df_tuple = get_groupped_dataframe(result_fn, EXPERIMENT_ROOT)
    task_name = df_tuple[0]  # 'XO'
    df = df_tuple[1]

    # Clean data and index
    df['sort_id'] = [id_map.get(name, 0) for name in df.index]
    df.index = df.index.str.replace('Output-', '', regex=False)
    df.index = df.index.str.split('--').str[0]
    df.index = df.index.to_series().replace({
        '_ghidra': '-ggnn_ghidra',
        '-ghidra': '-ggnn_ghidra',
        '-pcode': '-ggnn_pcode',
        '_pcode': '-ggnn_pcode',
        '_microcode': '-ggnn_microcode',
        '-microcode': '-ggnn_microcode',
    }, regex=True)
    df.index = df.index.str.replace('i2v-ggnn','i2v-attn-ggnn', regex=False)

    # Filter and sort
    df = df.filter(like='ggnn', axis=0)
    df = df.sort_values(by="sort_id").drop(columns=['sort_id'])

    # Select columns
    columns_to_keep = [f'Recall_1@P{poolsize}']
    df_filtered = df[columns_to_keep]

    # Rename with architecture label
    df_filtered.columns = [f'{arch.upper()}_Recall@P{poolsize}']

    return df_filtered


def add_ranking_to_dataframe(df):
    """Add per-column ranks as 'value (rank)'."""
    df_with_rank = df.copy()

    for col in df.columns:
        # Rank descending
        ranks = df[col].rank(ascending=False, method='min').astype(int)
        # Format as "value (rank)"
        df_with_rank[col] = df[col].apply(lambda x: f'{x:.4f}') + ' (' + ranks.astype(str) + ')'

    return df_with_rank


# Main pipeline
print(f"\n{'#'*80}")
print(f"# Processing Dataset {DATASET} - XO Task")
print(f"{'#'*80}\n")

all_results = {}
combined_df_list = []

# Per pool size and architecture
for poolsize in POOL_SIZES:
    arch_dfs = []

    for arch in ARCHITECTURES:

        try:
            df_filtered = process_pool_size_arch(poolsize, arch, DATASET)
            arch_dfs.append(df_filtered)
        except FileNotFoundError:
            print(f"Warning: File not found for P{poolsize}-{arch}, skipping...")
            continue

    if arch_dfs:
        # Merge architectures per pool size
        poolsize_df = pd.concat(arch_dfs, axis=1)
        all_results[poolsize] = poolsize_df
        combined_df_list.append(poolsize_df)

# Merge all pool sizes
combined_df = pd.concat(combined_df_list, axis=1)

# Pretty-print
print(f"\n{'='*80}")
print(f"Combined Results Summary - Dataset {DATASET} (XO Task)")
print(f"Pool Sizes: {POOL_SIZES}, Architectures: {ARCHITECTURES}")
print(f"{'='*80}\n")

# Pandas display options
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)
pd.set_option('display.float_format', lambda x: f'{x:.4f}')

# Full table
print(combined_df.to_string())

# Per pool-size detail
for poolsize in POOL_SIZES:
    if poolsize not in all_results:
        continue

    print(f"\n{'='*80}")
    print(f"Detailed Results - Dataset {DATASET}, Pool Size: {poolsize}")
    print(f"{'='*80}\n")

    df_display = all_results[poolsize]
    print(df_display.to_string())

    # Best model per column
    print(f"\n{'='*80}")
    print(f"Top 3 Models per Architecture - Dataset {DATASET}, Pool Size {poolsize}")
    print(f"{'='*80}\n")

    for col in df_display.columns:
        print(f"\n{col}:")
        top3 = df_display[col].nlargest(3)
        for idx, (model, score) in enumerate(top3.items(), 1):
            print(f"  {idx}. {model:40s} {score:.4f}")

# Save CSV with ranks
combined_df_with_rank = add_ranking_to_dataframe(combined_df)
output_file_with_rank = f"combined_results_Ds{DATASET}_XO_P{'-'.join(map(str, POOL_SIZES))}_with_rank.csv"
combined_df_with_rank.to_csv(output_file_with_rank)
print(f"\n{'='*80}")
print(f"Results with ranking saved to: {output_file_with_rank}")
print(f"{'='*80}\n")

# Save CSV without ranks (4 decimals)
combined_df_rounded = combined_df.round(4)
output_file = f"combined_results_Ds{DATASET}_XO_P{'-'.join(map(str, POOL_SIZES))}.csv"
combined_df_rounded.to_csv(output_file)
print(f"Results without ranking saved to: {output_file}")
print(f"{'='*80}\n")

# Save per pool-size CSVs
for poolsize in POOL_SIZES:
    if poolsize not in all_results:
        continue

    # With ranks
    df_with_rank = add_ranking_to_dataframe(all_results[poolsize])
    output_file_individual_rank = f"results_Ds{DATASET}_XO_P{poolsize}_with_rank.csv"
    df_with_rank.to_csv(output_file_individual_rank)
    print(f"Individual results with ranking for Dataset {DATASET}, P{poolsize} saved to: {output_file_individual_rank}")

    # Without ranks
    output_file_individual = f"results_Ds{DATASET}_XO_P{poolsize}.csv"
    all_results[poolsize].round(4).to_csv(output_file_individual)
    print(f"Individual results without ranking for Dataset {DATASET}, P{poolsize} saved to: {output_file_individual}")

print(f"\n{'='*80}\n")

# Cross-architecture mean
print(f"\n{'='*80}")
print(f"Average Performance Across Architectures")
print(f"{'='*80}\n")

for poolsize in POOL_SIZES:
    if poolsize not in all_results:
        continue

    df = all_results[poolsize]
    # Row-wise mean
    df['Average'] = df.mean(axis=1)
    print(f"\nPool Size {poolsize}:")
    print(df.sort_values('Average', ascending=False)[['Average']].to_string())

    # Save with mean column
    output_with_avg = f"results_Ds{DATASET}_XO_P{poolsize}_with_average.csv"
    df.round(4).to_csv(output_with_avg)
    print(f"Results with average saved to: {output_with_avg}")