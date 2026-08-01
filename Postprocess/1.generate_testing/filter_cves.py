#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Filter CVE records and testing functions for Dataset-3."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
_DS3 = _REPO / "DBs" / "Dataset-3"

DEFAULT_TESTING_CSV = _DS3 / "testing_Dataset-3_with_size.csv"
DEFAULT_CVE_INPUT_CSV = _DS3 / "cve_data_export_raw.csv"
DEFAULT_CVE_OUTPUT_CSV = _DS3 / "cve_data_export.csv"
DEFAULT_FILTERED_TESTING_CSV = _DS3 / "testing_Dataset-3_test.csv"
DEFAULT_MISSING_REPORT_CSV = _DS3 / "missing_vuln_functions_report.csv"


def parse_project_version(binary_name: str) -> tuple[str | None, str | None]:
    """Extract project name and version from a project_version string."""
    parts = binary_name.split("_")
    if len(parts) >= 2:
        project = parts[0]
        version = "_".join(parts[1:])
        return project, version
    return None, None


def should_keep_function(row, vuln_map: dict) -> bool:
    """Return whether this function row should be kept."""
    project = row["project"]
    version = str(row["project_ver"]).replace(".i64", "")
    function = row["func_name"]

    if project not in vuln_map:
        return True

    vulnerable_versions = vuln_map[project]
    if function in vulnerable_versions.get(version, set()):
        return True

    for vuln_version, vuln_funcs in vulnerable_versions.items():
        if vuln_version != version and function in vuln_funcs:
            return False

    return True


def main() -> None:
    p = argparse.ArgumentParser(
        description="Clean CVE export against Dataset-3 testing CSV and write filtered outputs."
    )
    p.add_argument(
        "--testing-csv",
        type=Path,
        default=DEFAULT_TESTING_CSV,
        help=f"Dataset-3 function list (default: {DEFAULT_TESTING_CSV})",
    )
    p.add_argument(
        "--cve-input-csv",
        type=Path,
        default=DEFAULT_CVE_INPUT_CSV,
        help=f"Raw CVE export CSV (default: {DEFAULT_CVE_INPUT_CSV})",
    )
    p.add_argument(
        "--cve-output-csv",
        type=Path,
        default=DEFAULT_CVE_OUTPUT_CSV,
        help=f"Cleaned CVE CSV for downstream scripts (default: {DEFAULT_CVE_OUTPUT_CSV})",
    )
    p.add_argument(
        "--filtered-testing-csv",
        type=Path,
        default=DEFAULT_FILTERED_TESTING_CSV,
        help=f"Filtered testing CSV (default: {DEFAULT_FILTERED_TESTING_CSV})",
    )
    p.add_argument(
        "--missing-report-csv",
        type=Path,
        default=DEFAULT_MISSING_REPORT_CSV,
        help=f"Report of CVE rows with missing functions (default: {DEFAULT_MISSING_REPORT_CSV})",
    )
    args = p.parse_args()

    testing_csv = args.testing_csv.resolve()
    cve_input_csv = args.cve_input_csv.resolve()
    cve_output_csv = args.cve_output_csv.resolve()
    filtered_testing_csv = args.filtered_testing_csv.resolve()
    missing_report_csv = args.missing_report_csv.resolve()

    if not testing_csv.is_file():
        raise FileNotFoundError(f"testing CSV not found: {testing_csv}")
    if not cve_input_csv.is_file():
        raise FileNotFoundError(
            f"raw CVE CSV not found: {cve_input_csv}\n"
            "Place the exported CVE table at this path first "
            "(columns: cve_name, project, vul_func)."
        )

    for out_path in (cve_output_csv, filtered_testing_csv, missing_report_csv):
        out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading testing CSV: {testing_csv}")
    binary_functions = pd.read_csv(testing_csv)
    print(f"Loading raw CVE CSV: {cve_input_csv}")
    cve_data = pd.read_csv(cve_input_csv)

    existing_funcs: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for _, row in binary_functions.iterrows():
        project = row["project"]
        version = str(row["project_ver"]).replace(".i64", "")
        existing_funcs[project][version].add(row["func_name"])

    vuln_map: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for _, row in cve_data.iterrows():
        project_version = row["project"]
        func = row["vul_func"]
        project, version = parse_project_version(project_version)
        if project:
            vuln_map[project][version].add(func)

    missing_vuln_funcs = []
    for _, row in cve_data.iterrows():
        project_version = row["project"]
        func = row["vul_func"]
        cve_name = row["cve_name"]
        project, version = parse_project_version(project_version)

        if project and version:
            if func not in existing_funcs.get(project, {}).get(version, set()):
                missing_vuln_funcs.append(
                    {
                        "cve_name": cve_name,
                        "project": project,
                        "version": version,
                        "function": func,
                        "project_version": project_version,
                    }
                )

    print("=" * 80)
    print("Missing vulnerable function statistics:")
    print("=" * 80)
    print(f"Total: {len(missing_vuln_funcs)} CVE rows reference missing functions\n")

    if missing_vuln_funcs:
        missing_by_project: dict[str, list] = defaultdict(list)
        for item in missing_vuln_funcs:
            missing_by_project[item["project"]].append(item)

        print("By project:")
        print("-" * 80)
        for project, items in sorted(missing_by_project.items()):
            print(f"\n{project}: {len(items)} missing functions")
            for item in items[:5]:
                print(
                    f"  - cve_name: {item['cve_name']}, "
                    f"version: {item['version']}, function: {item['function']}"
                )
            if len(items) > 5:
                print(f"  ... and {len(items) - 5} more")

        missing_df = pd.DataFrame(missing_vuln_funcs)
        missing_df.to_csv(missing_report_csv, index=False)
        print(f"\nDetailed report saved to: {missing_report_csv}")

        cve_data_cleaned = cve_data.copy()
        for item in missing_vuln_funcs:
            cve_data_cleaned = cve_data_cleaned[
                ~(
                    (cve_data_cleaned["cve_name"] == item["cve_name"])
                    & (cve_data_cleaned["project"] == item["project_version"])
                    & (cve_data_cleaned["vul_func"] == item["function"])
                )
            ]
    else:
        print("All vulnerable functions in CVE records exist in the dataset!")
        cve_data_cleaned = cve_data.copy()

    cve_data_cleaned.to_csv(cve_output_csv, index=False)
    print(f"\nCleaned CVE data saved to: {cve_output_csv}")
    print(f"Original CVE rows: {len(cve_data)}")
    print(f"Cleaned CVE rows: {len(cve_data_cleaned)}")
    print(f"Removed {len(cve_data) - len(cve_data_cleaned)} rows with missing vulnerable functions")
    print("\n" + "=" * 80)

    filtered_data = binary_functions[binary_functions.apply(should_keep_function, axis=1, vuln_map=vuln_map)]
    filtered_data.to_csv(filtered_testing_csv, index=False, header=True)

    print("\nTesting dataset filter statistics:")
    print("=" * 80)
    print(f"Original function count: {len(binary_functions)}")
    print(f"Filtered function count: {len(filtered_data)}")
    print(f"Removed function count: {len(binary_functions) - len(filtered_data)}")
    print(f"Filtered testing CSV: {filtered_testing_csv}")
    print("\nRemovals by project:")
    for project in vuln_map.keys():
        project_data = binary_functions[binary_functions["project"] == project]
        project_filtered = filtered_data[filtered_data["project"] == project]
        removed = len(project_data) - len(project_filtered)
        if removed > 0:
            print(f"  {project}: removed {removed} functions")


if __name__ == "__main__":
    main()
