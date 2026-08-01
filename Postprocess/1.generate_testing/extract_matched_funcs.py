#!/usr/bin/env python3
# -*- coding: utf-8 -*-

##############################################################################
#  Extract CVE Homologous Functions to JSON Format                          #
#  Generates hierarchical structure: CVE -> Function -> Arch -> Opt          #
##############################################################################

import json
import pandas as pd
import sys
import os
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm

# ==================== Configuration ====================
ARCH_LIST = ['arm', 'mips', 'x64']
OPT_LIST = ['O0', 'O1', 'O2', 'O3']
SIZE_RANGE = None  # e.g., [10, 500] to filter by function size

def read_config(fp):
    """Read configuration from JSON file"""
    with open(fp, 'r') as f:
        c = json.load(f)

    required_keys = ['DATASET_INFO_CSV', 'CVE_INFO_CSV']
    for key in required_keys:
        if key not in c:
            print(f"Error: Config file must contain '{key}'")
            exit(1)

    return c['DATASET_INFO_CSV'], c['CVE_INFO_CSV']


def filter_by_size(gsize):
    """Check if function size is within range"""
    if SIZE_RANGE is None:
        return True
    if pd.isna(gsize):
        return False
    return SIZE_RANGE[0] <= gsize < SIZE_RANGE[1]


def load_vulnerable_functions(cve_csv):
    """
    Load CVE information
    Returns: {cve_name: {project_version: [func_names]}}
    """
    cve_df = pd.read_csv(cve_csv)
    cve_funcs = defaultdict(lambda: defaultdict(set))

    total_rows = len(cve_df)

    for _, row in cve_df.iterrows():
        cve_name = row.get('cve_name', row.get('CVE', ''))
        project_version = row['project']
        func_name = row['vul_func']
        if pd.isna(func_name) or func_name == '':
            continue
        cve_funcs[cve_name][project_version].add(func_name)

    # Statistics
    total_cves = len(cve_funcs)
    total_funcs = sum(len(funcs) for proj_funcs in cve_funcs.values()
                      for funcs in proj_funcs.values())

    print(f"  Total CVE entries: {total_rows}")
    print(f"  Unique CVEs: {total_cves}")
    print(f"  Unique (CVE, project, function) tuples: {total_funcs}")

    return cve_funcs


def build_cve_json(df, cve_funcs):
    """
    Build JSON structure: CVE -> Function -> Arch -> Opt -> [functions]

    Structure:
    {
      "CVE-2016-4971": {
        "wget_1.17::ftp_loop_internal": {
          "arm": {
            "O0": [{"idb_path": "...", "fva": "...", "idx": 123, "size": 100}],
            "O3": [...]
          },
          "x64": {...}
        }
      }
    }
    """
    result = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))

    print("\nBuilding CVE homologous function JSON...")
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing functions"):
        proj_ver = row['project'] + '_' + str(row.get('project_ver', '')).replace('.i64', '')
        func_name = row['func_name']
        arch = row['arch']
        opt = row['optimizations']
        gsize = row['sizes']

        # Filter by architecture and optimization
        if arch not in ARCH_LIST or opt not in OPT_LIST:
            continue

        # Filter by size
        if not filter_by_size(gsize):
            continue

        # Find which CVE this function belongs to
        for cve_name, proj_funcs in cve_funcs.items():
            if proj_ver in proj_funcs and func_name in proj_funcs[proj_ver]:
                # Create composite key: project::function
                composite_key = f"{proj_ver}::{func_name}"

                idb_path = row['idb_path']
                fva = row['fva']

                # Add to result
                result[cve_name][composite_key][arch][opt].append({
                    'idb_path': idb_path,
                    'fva': fva,
                    'idx': int(idx),
                    'size': int(gsize) if not pd.isna(gsize) else None
                })
                break

    # Convert defaultdict to regular dict for JSON serialization
    result_dict = {}
    for cve_name, func_dict in result.items():
        result_dict[cve_name] = {}
        for func_key, arch_dict in func_dict.items():
            result_dict[cve_name][func_key] = {}
            for arch, opt_dict in arch_dict.items():
                result_dict[cve_name][func_key][arch] = dict(opt_dict)

    return result_dict


def print_statistics(data):
    """Print statistics about the generated data"""
    total_cves = len(data)
    total_functions = sum(len(funcs) for funcs in data.values())
    total_variants = 0

    arch_counts = defaultdict(int)
    opt_counts = defaultdict(int)

    for cve_name, func_dict in data.items():
        for func_key, arch_dict in func_dict.items():
            for arch, opt_dict in arch_dict.items():
                for opt, funcs in opt_dict.items():
                    count = len(funcs)
                    total_variants += count
                    arch_counts[arch] += count
                    opt_counts[opt] += count

    print("\n=== Statistics ===")
    print(f"Total CVEs: {total_cves}")
    print(f"Total unique functions (CVE-project-function): {total_functions}")
    print(f"Total function variants: {total_variants}")

    print(f"\nArchitecture distribution:")
    for arch in sorted(arch_counts.keys()):
        print(f"  {arch}: {arch_counts[arch]}")

    print(f"\nOptimization distribution:")
    for opt in sorted(opt_counts.keys()):
        print(f"  {opt}: {opt_counts[opt]}")

    # Sample one CVE to show structure
    if data:
        sample_cve = list(data.keys())[0]
        sample_func = list(data[sample_cve].keys())[0]
        print(f"\nSample structure ({sample_cve} -> {sample_func}):")
        print(f"  Architectures: {list(data[sample_cve][sample_func].keys())}")
        for arch in data[sample_cve][sample_func]:
            opts = list(data[sample_cve][sample_func][arch].keys())
            print(f"    {arch}: {opts}")


def main():
    if len(sys.argv) < 3:
        print("Usage: python extract_cve_homologous_json.py <output_json_path> <config_json>")
        print("\nExample: python extract_cve_homologous_json.py ./cve_homologous.json ./config.json")
        print("\nOutput format:")
        print('{')
        print('  "CVE-2016-4971": {')
        print('    "wget_1.17::ftp_loop_internal": {')
        print('      "arm": {')
        print('        "O0": [{"idb_path": "...", "fva": "...", "idx": 123, "size": 100}],')
        print('        "O3": [...]')
        print('      },')
        print('      "x64": {...}')
        print('    }')
        print('  }')
        print('}')
        sys.exit(1)

    output_json = sys.argv[1]
    config_fp = sys.argv[2]

    # Read configuration
    ds_info_csv, cve_csv = read_config(config_fp)

    # Load data
    print(f"Loading dataset from {ds_info_csv}")
    df = pd.read_csv(ds_info_csv)
    print(f"Total rows in dataset: {len(df)}")

    print(f"\nLoading CVE info from {cve_csv}")
    cve_funcs = load_vulnerable_functions(cve_csv)

    # Build JSON structure
    result = build_cve_json(df, cve_funcs)

    # Print statistics
    print_statistics(result)

    # Save to JSON file
    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving to {output_path}...")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"\n=== Done ===")
    print(f"Output saved to: {output_path}")

    # Print file size
    file_size = output_path.stat().st_size
    if file_size < 1024:
        print(f"File size: {file_size} bytes")
    elif file_size < 1024 * 1024:
        print(f"File size: {file_size / 1024:.2f} KB")
    else:
        print(f"File size: {file_size / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    main()