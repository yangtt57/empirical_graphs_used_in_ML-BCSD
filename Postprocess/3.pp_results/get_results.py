from os.path import join
import sys
PROJ_ROOT = "../.."
EXPERIMENT_ROOT = join(PROJ_ROOT, "Outputs/EXPs")

import pandas as pd
from utils import get_groupped_dataframe, id_map


# Pool sizes and dataset to process

DATASET = 2  # set to 1 or 2 for different datasets
match DATASET:
    case 1:
        POOL_SIZES = [10000]
    case 2:
        POOL_SIZES = [10000]
    case 3:
        POOL_SIZES = [100, 1000, 10000]
    case _:
        POOL_SIZES = [100, 1000, 10000]


def process_pool_size(poolsize, dataset):
    """Process results for one pool size and dataset."""
    if dataset == 1 or dataset == 2:
        result_fns = [
            f'summary_xa-1000-{poolsize}_Ds{dataset}_MRR_Recall_max.csv',
            # f'summary_xc-1000-{poolsize}_Ds{dataset}_MRR_Recall_max.csv',
            f'summary_xo-1000-{poolsize}_Ds{dataset}_MRR_Recall_max.csv',
            f'summary_xao-1000-{poolsize}_Ds{dataset}_MRR_Recall_max.csv',
            f'summary_xco-1000-{poolsize}_Ds{dataset}_MRR_Recall_max.csv',
            f'summary_xaco-1000-{poolsize}_Ds{dataset}_MRR_Recall_max.csv',
        ]


    dfs = [get_groupped_dataframe(fn, EXPERIMENT_ROOT) for fn in result_fns]
    df = pd.concat(map(lambda x: x[1], dfs),
                   axis="columns", keys=map(lambda x: x[0], dfs))
    print(df.index)
    # Clean data and fix index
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
    # df.index = df.index.str.replace('i2v-ggnn','i2v-attn-ggnn', regex=False)
    # df.index = df.index.str.replace('ggnn','', regex=False)

    # Filter and sort
    df = df.filter(like='ggnn', axis=0)
    df = df.sort_values(by="sort_id").drop(columns=['sort_id'])

    columns = []
    if DATASET == 1:
        for task in ['XA', 'XO', 'XC', 'XAO', 'XCO', 'XACO']:
            # columns.append((task, f'Recall_1@P{poolsize}'))
            columns.append((task, f'MRR@P{poolsize}'))
        for task in ['XA', 'XO', 'XC', 'XAO', 'XCO', 'XACO']:
            columns.append((task, f'Recall_1@P{poolsize}'))
            # columns.append((task, f'MRR@P{poolsize}'))
    elif DATASET == 2:
        for task in ['XA', 'XO', 'XAO',]:
            # columns.append((task, f'Recall_1@P{poolsize}'))
            columns.append((task, f'MRR@P{poolsize}'))
        for task in ['XA', 'XO', 'XAO',]:
            columns.append((task, f'Recall_1@P{poolsize}'))
            # columns.append((task, f'MRR@P{poolsize}'))
    # Group by suffix
    ggnn = df[df.index.str.endswith('-ggnn')]
    ggnn_ghidra = df[df.index.str.endswith('-ggnn_ghidra')]
    ggnn_microcode = df[df.index.str.endswith('-ggnn_microcode')]
    ggnn_pcode = df[df.index.str.endswith('pcode')]

    df_sorted = pd.concat([
        ggnn[columns],
        ggnn_ghidra[columns],
        ggnn_microcode[columns],
        ggnn_pcode[columns]
    ])
    # Merge duplicate indices (first non-NaN)
    if df_sorted.index.duplicated().any():
        print(f"\n⚠️  Warning: Found duplicate indices, merging...")
        duplicates = df_sorted.index[df_sorted.index.duplicated(keep=False)].unique()
        print(f"   Duplicate models: {duplicates.tolist()}")

        # First non-NaN per duplicate index
        df_sorted = df_sorted.groupby(df_sorted.index).first()
    return df_sorted, columns


def add_ranking_to_dataframe(df):
    """Add per-column ranks as 'value (rank)'."""
    df_with_rank = df.copy()

    for col in df.columns:
        # Rank descending (higher is better)
        ranks = df[col].rank(ascending=False, method='min').astype(int)
        # Format as "value (rank)"
        df_with_rank[col] = df[col].apply(lambda x: f'{x:.4f}') + ' (' + ranks.astype(str) + ')'

    return df_with_rank


all_results = {}
combined_df_list = []

for poolsize in POOL_SIZES:
    df_sorted, columns = process_pool_size(poolsize, DATASET)
    all_results[poolsize] = df_sorted

    # Rename columns with pool size
    renamed_columns = {}
    for task, metric in columns:
        if 'Recall' in metric:
            renamed_columns[(task, metric)] = f'{task}_Recall@P{poolsize}'
        else:  # MRR
            renamed_columns[(task, metric)] = f'{task}_MRR@P{poolsize}'

    df_renamed = df_sorted.copy()
    df_renamed.columns = [renamed_columns[col] for col in df_renamed.columns]
    combined_df_list.append(df_renamed)

# Merge all pool sizes
combined_df = pd.concat(combined_df_list, axis=1)

# Pretty-print
print(f"\n{'='*80}")
print(f"Combined Results Summary - Dataset {DATASET}, Pool Sizes: {POOL_SIZES}")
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
    print(f"\n{'='*80}")
    print(f"Detailed Results - Dataset {DATASET}, Pool Size: {poolsize}")
    print(f"{'='*80}\n")

    df_display = all_results[poolsize].copy()
    # Short column names for display
    display_columns = []
    for task, metric in df_display.columns:
        if 'Recall' in metric:
            display_columns.append(f'{task}_Recall')
        else:
            display_columns.append(f'{task}_MRR')
    df_display.columns = display_columns

    print(df_display.to_string())


# Save CSV rounded to 4 decimals (no ranks)
combined_df_rounded = combined_df.round(4)
output_file = f"combined_results_Ds{DATASET}_P{'-'.join(map(str, POOL_SIZES))}.csv"
combined_df_rounded.to_csv(output_file)
print(f"Results without ranking saved to: {output_file}")
print(f"{'='*80}\n")
