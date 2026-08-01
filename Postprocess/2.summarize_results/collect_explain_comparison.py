#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Collect SimGE and baseline explanation fidelity into one CSV."""

from __future__ import annotations

import argparse
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(
        description="Collect explanation retention summaries.")
    parser.add_argument("--simge-root", default=None,
                        help="Root containing <graph>/explanations/explanation_summary.pkl")
    parser.add_argument("--baseline-root", default=None,
                        help="Root containing <graph>/baseline_<method>_summary.pkl")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--thresholds", default=None,
                        help="Comma-separated keep ratios. Default: 0.00,0.05..1.00.")
    parser.add_argument("--min-original-sim", type=float, default=0.5)
    parser.add_argument("--include-centrality", action="store_true",
                        help="Include legacy baseline_centrality_summary.pkl files.")
    return parser.parse_args()


def threshold_values(arg):
    if arg:
        return [float(x) for x in arg.split(",") if x.strip()]
    return [0.0] + [round(float(x), 2)
                    for x in np.arange(0.05, 1.01, 0.05)]


def find_nearest(target, keys, search_range=0.006):
    candidates = []
    for key in keys:
        try:
            val = float(key)
        except ValueError:
            continue
        if abs(val - target) <= search_range:
            candidates.append((abs(val - target), key))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def summarize_pkl(path: Path, graph_type: str, method: str, run_id: str, thresholds,
                  min_original_sim: float):
    with path.open("rb") as f:
        data = pickle.load(f)

    rows = []
    for threshold in thresholds:
        ratios = []
        sub_sims = []
        orig_sims = []
        fallback_count = 0
        missing_count = 0
        actual_keys = []
        for item in data:
            sample = item[1] if isinstance(item, tuple) else item
            original = float(sample.get("original_similarity", 0.0))
            if original <= min_original_sim:
                continue
            stats = sample.get("threshold_stats", {})
            key = f"{threshold:.2f}"
            actual_key = key
            if actual_key not in stats:
                actual_key = find_nearest(threshold, stats.keys())
                if actual_key is None:
                    missing_count += 1
                    continue
                fallback_count += 1
            sub_sim = float(stats[actual_key].get("subgraph_similarity", 0.0))
            if sub_sim < 0:
                continue
            ratios.append(sub_sim / original)
            sub_sims.append(sub_sim)
            orig_sims.append(original)
            actual_keys.append(actual_key)

        rows.append({
            "graph_type": graph_type,
            "method": method,
            "run_id": run_id,
            "threshold": f"{threshold:.2f}",
            "avg_retention": float(np.mean(ratios)) if ratios else 0.0,
            "std_retention": float(np.std(ratios)) if ratios else 0.0,
            "avg_subgraph_similarity": float(np.mean(sub_sims)) if sub_sims else 0.0,
            "avg_original_similarity": float(np.mean(orig_sims)) if orig_sims else 0.0,
            "sample_count": len(ratios),
            "fallback_count": fallback_count,
            "missing_count": missing_count,
            "actual_thresholds": "|".join(sorted(set(actual_keys))),
            "source_path": str(path),
        })
    return rows


def simge_run_id(path: Path) -> str:
    match = re.fullmatch(r"explanation_summary_(run\d+)\.pkl", path.name)
    return match.group(1) if match else "default"


def baseline_method_and_run(path: Path):
    match = re.fullmatch(r"baseline_(.+)_summary_(run\d+)\.pkl", path.name)
    if match:
        return match.group(1), match.group(2)
    match = re.fullmatch(r"baseline_(.+)_summary\.pkl", path.name)
    if match:
        return match.group(1), "default"
    return None, None


def iter_inputs(simge_root, baseline_root, include_centrality=False):
    if simge_root:
        root = Path(simge_root)
        for graph_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            explain_dir = graph_dir / "explanations"
            run_paths = sorted(explain_dir.glob("explanation_summary_run*.pkl"))
            paths = run_paths if run_paths else [
                explain_dir / "explanation_summary.pkl"
            ]
            for path in paths:
                if path.exists():
                    yield graph_dir.name, "SimGE", simge_run_id(path), path
    if baseline_root:
        root = Path(baseline_root)
        for graph_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            run_paths = sorted(graph_dir.glob("baseline_*_summary_run*.pkl"))
            paths = run_paths if run_paths else sorted(
                graph_dir.glob("baseline_*_summary.pkl"))
            for path in paths:
                method, run_id = baseline_method_and_run(path)
                if method is None:
                    continue
                if method == "centrality" and not include_centrality:
                    continue
                yield graph_dir.name, method, run_id, path


def merge_values(values):
    merged = set()
    for value in values:
        if pd.isna(value):
            continue
        merged.update(item for item in str(value).split("|") if item)
    return "|".join(sorted(merged))


def average_runs(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["graph_type", "method", "threshold"]
    metric_cols = [
        "avg_retention",
        "std_retention",
        "avg_subgraph_similarity",
        "avg_original_similarity",
        "sample_count",
        "fallback_count",
        "missing_count",
    ]

    rows = []
    for keys, group in df.groupby(group_cols, sort=True):
        row = dict(zip(group_cols, keys))
        for col in metric_cols:
            row[col] = float(group[col].mean())
        row["run_count"] = int(group["run_id"].nunique())
        row["pkl_count"] = int(len(group))
        row["run_ids"] = "|".join(sorted(group["run_id"].astype(str).unique()))
        row["actual_thresholds"] = merge_values(group["actual_thresholds"])
        row["source_paths"] = "|".join(sorted(group["source_path"].astype(str)))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    thresholds = threshold_values(args.thresholds)
    rows = []
    for graph_type, method, run_id, path in iter_inputs(
            args.simge_root, args.baseline_root, args.include_centrality):
        rows.extend(summarize_pkl(path, graph_type, method, run_id, thresholds,
                                  args.min_original_sim))
    if not rows:
        raise SystemExit("No explanation files found.")
    df = average_runs(pd.DataFrame(rows))
    df.to_csv(args.output_csv, index=False)
    print(f"Saved {len(df)} rows to {args.output_csv}")
    print(df.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
