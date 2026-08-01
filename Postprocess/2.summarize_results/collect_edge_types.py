#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Collect edge-type distributions from SimGE explanation masks."""

from __future__ import annotations

import argparse
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


GRAPH_TYPE_CONFIGS = {
    "acfg": {
        "name": "Attributed Control Flow Graph",
        "edge_type_extraction": lambda x: x,
        "edge_type_mapping": {1: "cfg"},
    },
    "bdg": {
        "name": "Binary Disassembly Graph",
        "edge_type_extraction": lambda x: x,
        "edge_type_mapping": {
            1: "ctrl",
            2: "str & func",
            3: "str & func",
            4: "str & func",
        },
    },
    "ddsg": {
        "name": "Data Dependency Semantic Graph",
        "edge_type_extraction": lambda x: x % 4,
        "edge_type_mapping": {
            0: "semantic",
            1: "data",
            2: "ctrl",
            3: "semantic",
        },
    },
    "dfg": {
        "name": "Data Flow Graph",
        "edge_type_extraction": lambda x: x % 4,
        "edge_type_mapping": {
            1: "data",
        },
    },
    "efg": {
        "name": "Execution Flow Graph",
        "edge_type_extraction": lambda x: x % 4,
        "edge_type_mapping": {
            0: "data",
            1: "ctrl",
        },
    },
    "lsfg": {
        "name": "Label Semantic Flow Graph",
        "edge_type_extraction": lambda x: x,
        "edge_type_mapping": {
            0: "ctrl",
            1: "data",
        },
    },
    "pdg": {
        "name": "Program Dependence Graph",
        "edge_type_extraction": lambda x: x % 4,
        "edge_type_mapping": {
            1: "ctrl",
            2: "data",
        },
    },
    "sog": {
        "name": "Semantic Oriented Graph",
        "edge_type_extraction": lambda x: x % 4,
        "edge_type_mapping": {
            0: "effect",
            1: "data",
            2: "ctrl",
            3: "effect",
        },
    },
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Analyze edge-type distributions selected by explanation masks.")
    parser.add_argument("--simge-roots", nargs="+",
                        help="Roots like Outputs/explain/exps/explain_ggnn_ste_topk.")
    parser.add_argument("--output-csv",
                        help="Output CSV for batch mode.")
    parser.add_argument("--thresholds", nargs="+", type=float,
                        default=[1.0, 0.75, 0.5, 0.25])
    parser.add_argument("--graphs", nargs="+", default=None,
                        help="Graph types to include, e.g. bdg dfg lsfg pdg sog.")
    parser.add_argument("--include-plain-with-runs", action="store_true",
                        help="Also include explanation_summary.pkl when run pkls exist.")

    parser.add_argument("legacy", nargs="*",
                        help="Legacy mode: <graph_type> <input_pkl> <output_csv> [thresholds...]")
    return parser.parse_args(argv)


def get_edge_type_name(edge_type, graph_type_config):
    mapping = graph_type_config["edge_type_mapping"]
    return mapping.get(int(edge_type), f"type_{int(edge_type)}")


def sample_dict(sample):
    return sample[1] if isinstance(sample, tuple) else sample


def to_numpy(mask):
    if hasattr(mask, "detach"):
        mask = mask.detach()
    if hasattr(mask, "cpu"):
        mask = mask.cpu()
    if hasattr(mask, "numpy"):
        return mask.numpy()
    return np.asarray(mask)


def graph_type_from_name(name: str) -> str:
    return name.split("_", 1)[0].lower()


def backbone_from_root(root: Path) -> str:
    match = re.fullmatch(r"explain_(.+)_ste_topk", root.name)
    return match.group(1) if match else root.name


def run_id_from_path(path: Path) -> str:
    match = re.fullmatch(r"explanation_summary_(run\d+)\.pkl", path.name)
    return match.group(1) if match else "default"


def iter_simge_pkls(root: Path, include_plain_with_runs: bool):
    backbone = backbone_from_root(root)
    for graph_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        explain_dir = graph_dir / "explanations"
        if not explain_dir.is_dir():
            continue
        run_paths = sorted(explain_dir.glob("explanation_summary_run*.pkl"))
        plain_path = explain_dir / "explanation_summary.pkl"
        paths = list(run_paths)
        if plain_path.exists() and (include_plain_with_runs or not run_paths):
            paths.append(plain_path)
        for path in paths:
            yield {
                "backbone": backbone,
                "graph_name": graph_dir.name,
                "graph_type": graph_type_from_name(graph_dir.name),
                "run_id": run_id_from_path(path),
                "path": path,
            }


def count_for_threshold(data, graph_type: str, threshold: float):
    config = GRAPH_TYPE_CONFIGS[graph_type]
    extract_func = config["edge_type_extraction"]
    edge_stats = Counter()
    total_edges = 0
    sample_count = 0
    skipped_samples = 0

    for sample in data:
        item = sample_dict(sample)
        masks = item.get("masks", {})
        mask_a = masks.get("mask_a")
        mask_b = masks.get("mask_b")
        if mask_a is None or mask_b is None:
            skipped_samples += 1
            continue

        mask_a = to_numpy(mask_a)
        mask_b = to_numpy(mask_b)
        graph_a = item["graph_a"]["graph"]
        graph_b = item["graph_b"]["graph"]
        edge_types_a = extract_func(np.asarray(graph_a[2]))
        edge_types_b = extract_func(np.asarray(graph_b[2]))

        num_keep_a = int(len(edge_types_a) * threshold)
        num_keep_b = int(len(edge_types_b) * threshold)
        valid_edges = []
        if num_keep_a > 0:
            valid_edges.append(edge_types_a[np.argsort(mask_a)[-num_keep_a:]])
        if num_keep_b > 0:
            valid_edges.append(edge_types_b[np.argsort(mask_b)[-num_keep_b:]])
        if not valid_edges:
            continue

        all_valid_edges = np.concatenate(valid_edges)
        edge_stats.update(int(x) for x in all_valid_edges)
        total_edges += int(len(all_valid_edges))
        sample_count += 1

    return edge_stats, total_edges, sample_count, skipped_samples


def analyze_pkl(pkl_path: Path, graph_type: str, thresholds,
                backbone="unknown", graph_name=None, run_id="default"):
    if graph_type not in GRAPH_TYPE_CONFIGS:
        raise ValueError(
            f"Unknown graph type '{graph_type}'. "
            f"Available: {', '.join(sorted(GRAPH_TYPE_CONFIGS))}")

    with pkl_path.open("rb") as f:
        data = pickle.load(f)

    rows = []
    config = GRAPH_TYPE_CONFIGS[graph_type]
    for threshold in thresholds:
        edge_stats, total_edges, sample_count, skipped_samples = count_for_threshold(
            data, graph_type, threshold)

        for edge_type in sorted(edge_stats):
            count = edge_stats[edge_type]
            ratio = count / total_edges if total_edges else 0.0
            rows.append({
                "Backbone": backbone,
                "Graph_Name": graph_name or graph_type,
                "Graph_Type": graph_type,
                "Graph_Display_Name": config["name"],
                "Run_ID": run_id,
                "Mask_Threshold": float(threshold),
                "Edge_Type": f"e_{edge_type}",
                "Edge_Name": get_edge_type_name(edge_type, config),
                "Count": int(count),
                "Total_Edges": int(total_edges),
                "Ratio": float(ratio),
                "Sample_Count": int(sample_count),
                "Skipped_Samples": int(skipped_samples),
                "Source_Path": str(pkl_path),
            })
    return rows


def write_rows(rows, output_csv_path: Path):
    df = pd.DataFrame(rows)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv_path, index=False)
    print(f"Saved {len(df)} rows to {output_csv_path}")
    if not df.empty:
        print(df.head(20).to_string(index=False))


def run_legacy(args):
    if len(args.legacy) < 3:
        return False
    graph_type = args.legacy[0].lower()
    input_pkl = Path(args.legacy[1])
    output_csv = Path(args.legacy[2])
    thresholds = [float(x) for x in args.legacy[3:]] if len(args.legacy) > 3 else args.thresholds
    rows = analyze_pkl(input_pkl, graph_type, thresholds, graph_name=graph_type)
    write_rows(rows, output_csv)
    return True


def run_batch(args):
    if not args.simge_roots or not args.output_csv:
        raise SystemExit(
            "Batch mode requires --simge-roots and --output-csv. "
            "Legacy mode: collect_edge_types.py <graph_type> <input_pkl> <output_csv> [thresholds...]")

    include_graphs = {g.lower() for g in args.graphs} if args.graphs else None
    rows = []
    skipped = []
    for root_arg in args.simge_roots:
        root = Path(root_arg)
        for info in iter_simge_pkls(root, args.include_plain_with_runs):
            graph_type = info["graph_type"]
            if include_graphs and graph_type not in include_graphs:
                continue
            if graph_type not in GRAPH_TYPE_CONFIGS:
                skipped.append((info["path"], f"unsupported graph type {graph_type}"))
                continue
            rows.extend(analyze_pkl(
                info["path"],
                graph_type,
                args.thresholds,
                backbone=info["backbone"],
                graph_name=info["graph_name"],
                run_id=info["run_id"],
            ))

    for path, reason in skipped:
        print(f"[W] skip {path}: {reason}")
    if not rows:
        raise SystemExit("No edge-type rows generated.")
    write_rows(rows, Path(args.output_csv))


def main(argv=None):
    args = parse_args(argv)
    if run_legacy(args):
        return
    run_batch(args)


if __name__ == "__main__":
    main(sys.argv[1:])
