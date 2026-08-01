#!/usr/bin/env python3
# -*- coding: utf-8 -*-

##############################################################################
#                                                                            #
#  Code for the USENIX Security '24 paper:                                   #
#  Code is not Natural Language: Unlock the Power of Semantics-Oriented      #
#             Graph Representation for Binary Code Similarity Detection      #
#                                                                            #
#  MIT License                                                               #
#                                                                            #
#  Copyright (c) 2023 SJTU NSSL Lab                                     #
#                                                                            #
##############################################################################

# This script generate testing pairs under various restriction for evaluation.

import json
import csv
import pandas as pd
import sys
import os
import networkx as nx
import pickle
import random
import numpy as np
from os.path import join, basename
from tqdm import tqdm
from collections import defaultdict


DB_TYPE = 'XM'  # Options: XO, XC, XA, XB, XC+XO, XA+XO, XA+XC+XO, XM
SEED = 0
N_POS = 200
N_NEG_PER_POS = 100

SIZE_RANGE_FOR_QUERY_ONLY = False
SIZE_RANGE = None

RESTRICTION = {
    ## E.g.
    # "arch": ["x"],
    # "bit": [64],
    # "proj": ['nmap_ncat', 'z3_z3', 'nmap_nmap', 'nmap_nping'],
}
SAVE_SYMBOL = True

CONFIG_ITEMS = [
    'DB_TYPE', 'SEED', 'N_POS', 'N_NEG_PER_POS',
    'SIZE_RANGE_FOR_QUERY_ONLY', 'SIZE_RANGE',
    'RESTRICTION', 'SAVE_SYMBOL', 'PAIR_DATASET_TAG',
]

# Filename tag for outputs (pos-/neg-<desc>_<tag>.csv). Overridable via JSON or inferred below.
PAIR_DATASET_TAG = None


def infer_pair_dataset_tag(ds_info_csv):
    """Infer Ds1 / Ds2 / Ds3 suffix from CSV path (override via PAIR_DATASET_TAG in JSON)."""
    p = ds_info_csv.replace("\\", "/")
    if "Dataset-2" in p or "Dataset_2" in p:
        return "Ds2"
    if "Dataset-3" in p or "Dataset_3" in p:
        return "Ds3"
    return "Ds1"


# Filename of the output pair csv
def get_desc():
    s = f"{DB_TYPE.lower()}-{N_POS}-{N_NEG_PER_POS}"
    if SEED != 0:
        s += f"-{SEED}"
    if SIZE_RANGE is not None:
        q = "q_" if SIZE_RANGE_FOR_QUERY_ONLY else ""
        s += f"-{q}{SIZE_RANGE[0]}_{SIZE_RANGE[1]}"
    for k, v in RESTRICTION.items():
        s += f"-{k}_{'_'.join([str(t) for t in v])}"
    s = s.replace("9200", "10000")
    return s


def get_bin_name(idb_path):
    bin_name = basename(idb_path)
    assert bin_name.endswith(".i64")
    return bin_name[:-4]


def get_acfg_features_json(acfg_jsons_folder, bin_name):
    json_fp = join(acfg_jsons_folder, bin_name + "_acfg_disasm.json")
    with open(json_fp, "r") as f:
        obj = json.load(f)
    return obj


def read_config(fp):
    global PAIR_DATASET_TAG
    with open(fp, 'r') as f:
        c = json.load(f)
    ds_info_key = 'DATASET_INFO_CSV'
    if ds_info_key not in c:
        print("Error: Configure file should at least contain a path to a csv that describe the dataset. ")
        exit(0)
    thismodule = sys.modules[__name__]
    for item in CONFIG_ITEMS:
        if item in c:
            setattr(thismodule, item, c[item])
    if 'PAIR_DATASET_TAG' not in c:
        PAIR_DATASET_TAG = None
    return c[ds_info_key]


if __name__ == "__main__":
    out_dir = sys.argv[1]
    config_fp = sys.argv[2]
    ds_info_csv = read_config(config_fp)
    random.seed(SEED)
    os.makedirs(out_dir, exist_ok=True)

    ds_tag = (PAIR_DATASET_TAG or "").strip()
    if not ds_tag:
        ds_tag = infer_pair_dataset_tag(ds_info_csv)
    print(f"Pair CSV suffix: _{ds_tag}.csv")

    pos_df_path = join(out_dir, f"pos-{get_desc()}_{ds_tag}.csv")
    neg_df_path = join(out_dir, f"neg-{get_desc()}_{ds_tag}.csv")

    base_fields = [
        'idb_path_1', 'fva_1', 'idx_1',
        'idb_path_2', 'fva_2', 'idx_2',
        'db_type',
    ]
    if SAVE_SYMBOL:
        base_fields.extend(['func_name_1', 'func_name_2'])

    def pair_row(left, right):
        row = [
            left[0], left[1], left[3],
            right[0], right[1], right[3],
            DB_TYPE,
        ]
        if SAVE_SYMBOL:
            row.extend([left[2], right[2]])
        return row

    summary = defaultdict(lambda: defaultdict(dict))
    df = pd.read_csv(ds_info_csv)   # testing function list
    if 'sizes' not in df.columns:
        df['sizes'] = np.nan
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        idb_path = row['idb_path']
        fva = row['fva']
        arch, bit, opt = row['arch'], row['bit'], row['optimizations']
        comp, cver = row['compiler'], row['version']
        gsize = row['sizes']
        proj = f"{row['project']}_{row['library']}"
        fit = True
        for key, allowed in RESTRICTION.items():
            if (key == 'arch' and not arch in allowed) or \
                (key == 'bit' and not bit in allowed) or \
                    (key == 'proj' and not proj in allowed):
                fit = False
                break
        if not fit:
            continue
        f_id = (idb_path, fva)

        if not SIZE_RANGE_FOR_QUERY_ONLY and SIZE_RANGE is not None and (
                np.isnan(gsize) or gsize < SIZE_RANGE[0] or gsize >= SIZE_RANGE[1]):
            continue
        func_name = row['func_name']
        start_ea = row['start_ea']

        ## Output Type - Updated with new task definitions
        # XO: cross optimization (same compiler, version, arch)
        if DB_TYPE == 'XO':
            summary[(proj, func_name)][(arch, bit, comp, cver)][opt] = (
                idb_path, start_ea, func_name, idx, gsize)

        # XC: cross compiler (same arch and optimization)
        elif DB_TYPE == 'XC':
            summary[(proj, func_name)][(arch, bit, opt)][(comp, cver)] = (
                idb_path, start_ea, func_name, idx, gsize)

        # XA: cross architecture (same compiler, version, optimization)
        elif DB_TYPE == 'XA':
            summary[(proj, func_name)][(comp, cver, opt)][(arch, bit)] = (
                idb_path, start_ea, func_name, idx, gsize)

        # XB: cross bit (same arch, compiler, version, optimization)
        elif DB_TYPE == 'XB':
            summary[(proj, func_name)][(arch, comp, cver, opt)][(bit,)] = (
                idb_path, start_ea, func_name, idx, gsize)

        # XC+XO: cross compiler and optimization (same arch)
        elif DB_TYPE == 'XC+XO':
            summary[(proj, func_name)][(arch, bit)][(comp, cver, opt)] = (
                idb_path, start_ea, func_name, idx, gsize)

        # XA+XO: cross architecture and optimization (same compiler and version)
        elif DB_TYPE == 'XA+XO':
            summary[(proj, func_name)][(comp, cver)][(arch, bit, opt)] = (
                idb_path, start_ea, func_name, idx, gsize)

        # XA+XC+XO: cross architecture, compiler, and optimization (all combinations)
        elif DB_TYPE == 'XA+XC+XO':
            summary[(proj, func_name)][''][(arch, bit, comp, cver, opt)] = (
                idb_path, start_ea, func_name, idx, gsize)

        # XM: mix (same as XA+XC+XO for backward compatibility)
        elif DB_TYPE == 'XM':
            summary[(proj, func_name)][''][(arch, bit, comp, cver, opt)] = (
                idb_path, start_ea, func_name, idx, gsize)

    n_syms = len(summary)
    all_syms = list(summary.keys())
    print(f"Number Symbols: {n_syms}")
    print(f"DB_TYPE: {DB_TYPE}")
    count, skipped = 0, 0
    summary_list = list(summary.items())
    random.shuffle(summary_list)
    process = iter(tqdm(range(N_POS)))

    def filter_group(group: dict[tuple, tuple]):
        global SIZE_RANGE_FOR_QUERY_ONLY
        if SIZE_RANGE_FOR_QUERY_ONLY and SIZE_RANGE is not None:
            v_t = {}
            for k, v in group.items():
                gsize = v[4]
                if np.isnan(gsize) or gsize < SIZE_RANGE[0] or gsize >= SIZE_RANGE[1]:
                    continue
                v_t[k] = v
            group = v_t
        return group

    pos_row_id = 0
    neg_row_id = 0
    with open(pos_df_path, "w", newline="") as f_pos, open(neg_df_path, "w", newline="") as f_neg:
        pos_writer = csv.writer(f_pos)
        neg_writer = csv.writer(f_neg)
        pos_writer.writerow([""] + base_fields)
        neg_writer.writerow([""] + base_fields)

        for sym, sdata in summary_list:
            one_sym = [(k, filter_group(v)) for k, v in sdata.items()]
            one_sym = [(k, v) for k, v in one_sym if len(v) >= 2]
            if len(one_sym) == 0:
                continue
            # 1. Sample a Query Function
            ## chosen_k is the settings kept by all compared functions
            chosen_k, chosen_v = random.choice(one_sym)
            pos_pair = random.sample(list(chosen_v.values()), 2)

            # 2. Sample a Pool for the Query
            neg_cands = [s for s in all_syms if s != sym and chosen_k in summary[s]]

            if len(neg_cands) < N_NEG_PER_POS:
                # Fallback: resample from all distinct functions (different instances each time)
                neg_cands = [s for s in all_syms if s != sym and len(summary[s]) > 0]

                if len(neg_cands) == 0:
                    skipped += 1
                    continue

            pos_writer.writerow([pos_row_id] + pair_row(pos_pair[0], pos_pair[1]))
            pos_row_id += 1

            if len(neg_cands) < N_NEG_PER_POS:
                # Collect all available (function, config key) pairs
                all_neg_instances = []
                for f in neg_cands:
                    for k in summary[f].keys():
                        # All instances under each config are candidates
                        for opt_key, instance in summary[f][k].items():
                            all_neg_instances.append((f, k, opt_key, instance))

                if len(all_neg_instances) < N_NEG_PER_POS:
                    # If not enough instances, allow full duplication
                    neg_samples = random.choices(all_neg_instances, k=N_NEG_PER_POS)
                else:
                    # Prefer non-duplicated instances
                    neg_samples = random.sample(all_neg_instances, N_NEG_PER_POS)

                for f, k, opt_key, instance in neg_samples:
                    neg_writer.writerow([neg_row_id] + pair_row(pos_pair[0], instance))
                    neg_row_id += 1
            else:
                neg_funcs = random.sample(neg_cands, N_NEG_PER_POS)
                for f in neg_funcs:
                    sam = random.choice(list(summary[f][chosen_k].values()))
                    neg_writer.writerow([neg_row_id] + pair_row(pos_pair[0], sam))
                    neg_row_id += 1

            count += 1
            next(process)
            if count == N_POS:
                break
        next(process, None)

    print(f"Number Pos Pairs: {pos_row_id}")
    print(f"Number Neg Pairs: {neg_row_id}")
    print(f"Skipped: {skipped}")
    print(f"Saved {pos_df_path}")
    print(f"Saved {neg_df_path}")
