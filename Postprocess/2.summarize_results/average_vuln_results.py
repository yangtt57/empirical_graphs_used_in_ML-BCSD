#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Average per-CVE recalls across multiple vuln_search result logs for the same graph."""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

CVE_LINE = re.compile(
    r"^(CVE-[0-9-]+)\s+\|\s+([0-9.]+)\s+\|\s+(\d+)/(\d+)\s+\|\s+(\d+)"
)
MACRO_LINE = re.compile(r"(?:Average Recall \(Macro\)|平均 Recall \(Macro\)):\s*([0-9.]+)%")
REPEAT_SUFFIX = re.compile(r"_r(\d+)$")


def graph_key_from_filename(path: Path) -> str:
    """e.g. acfg-opc200_acfg-opc200--0423_151815[_r1].txt -> acfg-opc200"""
    return path.stem.split("_", 1)[0]


def exp_key_from_filename(path: Path) -> str:
    """Strip training-repeat suffix; group all repeats of one Output-* run."""
    return REPEAT_SUFFIX.sub("", path.stem)


def repeat_index_from_filename(path: Path) -> int:
    """0 for repeat-0 logs; 1 for ..._r1.txt, etc."""
    m = REPEAT_SUFFIX.search(path.stem)
    return int(m.group(1)) if m else 0


def file_matches_repeat_filter(path: Path, repeat_filter: str) -> bool:
    if repeat_filter == "all":
        return True
    return repeat_index_from_filename(path) == int(repeat_filter)


def grouping_key(path: Path, group_by: str) -> str:
    if group_by == "graph":
        return graph_key_from_filename(path)
    if group_by == "exp":
        return exp_key_from_filename(path)
    raise ValueError(f"unknown group_by: {group_by}")


def parse_cve_table(text: str) -> dict[str, float]:
    recalls: dict[str, float] = {}
    for line in text.splitlines():
        m = CVE_LINE.match(line.strip())
        if m:
            recalls[m.group(1)] = float(m.group(2))
    return recalls


def parse_macro(text: str) -> float | None:
    m = MACRO_LINE.search(text)
    return float(m.group(1)) if m else None


def histogram(recalls: list[float]) -> list[tuple[str, int, float]]:
    bins = [0] * 10
    for r in recalls:
        if r >= 1.0:
            bins[9] += 1
        else:
            bins[int(r * 10)] += 1
    total = len(recalls) or 1
    rows = []
    for i in range(10):
        lo, hi = i / 10.0, (i + 1) / 10.0
        rows.append((f"[{lo:.1f}, {hi:.1f})", bins[i], bins[i] / total * 100))
    return rows


def average_group(files: list[Path]) -> dict:
    per_run_cve: list[dict[str, float]] = []
    per_run_macro: list[float] = []
    for fp in files:
        text = fp.read_text(encoding="utf-8", errors="replace")
        per_run_cve.append(parse_cve_table(text))
        macro = parse_macro(text)
        if macro is not None:
            per_run_macro.append(macro)

    all_cves = sorted(set().union(*per_run_cve))
    avg_recalls: dict[str, float] = {}
    for cve in all_cves:
        vals = [d[cve] for d in per_run_cve if cve in d]
        avg_recalls[cve] = float(np.mean(vals))

    macro_from_cve = float(np.mean(list(avg_recalls.values()))) if avg_recalls else 0.0
    macro_simple = float(np.mean(per_run_macro)) if per_run_macro else macro_from_cve

    return {
        "files": files,
        "n_runs": len(files),
        "n_cves": len(avg_recalls),
        "avg_recalls": avg_recalls,
        "macro_from_cve": macro_from_cve,
        "macro_simple": macro_simple,
        "per_run_macro": per_run_macro,
    }


def write_report(out_path: Path, graph: str, result: dict) -> None:
    recalls = result["avg_recalls"]
    macro = result["macro_from_cve"]
    lines = [
        f"Graph: {graph}",
        f"Runs averaged: {result['n_runs']}",
        "Source files:",
    ]
    for fp in result["files"]:
        lines.append(f"  - {fp.name}")
    if result["per_run_macro"]:
        lines.append(
            "Per-run Macro Recall (%): "
            + ", ".join(f"{x:.4f}" for x in result["per_run_macro"])
        )
        lines.append(f"Simple average of Macro lines: {result['macro_simple']:.4f}%")
    lines.extend(
        [
            "",
            "=" * 60,
            f"CVE ID               | Avg Recall",
            "-" * 60,
        ]
    )
    for cve, r in sorted(recalls.items()):
        lines.append(f"{cve:<20} | {r:.4f}")
    lines.extend(
        [
            "=" * 60,
            f"📈 Average Recall (Macro, from averaged CVE recalls): {macro * 100:.4f}%",
            "",
            "=" * 60,
            "📊 Recall distribution histogram (from averaged CVE recalls)",
            "=" * 60,
            f"{'Recall Range':<20} | {'CVE Count':<12} | Percentage",
            "-" * 60,
        ]
    )
    for rng, cnt, pct in histogram(list(recalls.values())):
        lines.append(f"{rng:<20} | {cnt:<12} | {pct:6.2f}%")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Average vuln_search logs that share the same graph type prefix."
    )
    p.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "vuln_results",
        help="Directory with vuln_results/*.txt",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "vuln_results_avg",
        help="Directory for averaged reports and summary CSV",
    )
    p.add_argument(
        "--repeat",
        default="all",
        help="Which training repeats to include: all (default), or one index like 0/1/2.",
    )
    p.add_argument(
        "--group-by",
        choices=["graph", "exp"],
        default="exp",
        help="Group logs by graph type (graph) or one Output-* run (exp, default).",
    )
    p.add_argument(
        "--expected-runs",
        type=int,
        default=None,
        help="Warn if a group has fewer than this many logs (e.g. 7 repeats).",
    )
    args = p.parse_args()

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    groups: dict[str, list[Path]] = defaultdict(list)
    for fp in sorted(input_dir.glob("*.txt")):
        if args.repeat != "all" and not file_matches_repeat_filter(fp, args.repeat):
            continue
        groups[grouping_key(fp, args.group_by)].append(fp)

    if not groups:
        raise SystemExit(
            f"No matching logs under {input_dir} "
            f"(repeat filter={args.repeat!r}, group_by={args.group_by!r})."
        )

    summary_rows = []
    print(
        f"Found {len(groups)} group(s) under {input_dir} "
        f"(repeat filter={args.repeat!r}, group_by={args.group_by!r})\n"
    )
    for group_key, files in sorted(groups.items()):
        if args.expected_runs is not None and len(files) < args.expected_runs:
            print(
                f"WARNING {group_key}: only {len(files)} run(s), "
                f"expected {args.expected_runs}"
            )
        result = average_group(files)
        safe_name = group_key.replace("/", "_")
        out_txt = output_dir / f"{safe_name}_avg.txt"
        write_report(out_txt, group_key, result)
        summary_rows.append(
            {
                "group": group_key,
                "graph": graph_key_from_filename(files[0]),
                "n_runs": result["n_runs"],
                "n_cves": result["n_cves"],
                "macro_avg_from_cve": result["macro_from_cve"],
                "macro_simple_avg": result["macro_simple"],
                "run_macros": ";".join(f"{x:.4f}" for x in result["per_run_macro"]),
                "output": str(out_txt),
            }
        )
        print(
            f"{group_key}: {result['n_runs']} run(s) -> "
            f"Macro {result['macro_from_cve'] * 100:.4f}% "
            f"(runs: {', '.join(f'{x:.2f}%' for x in result['per_run_macro'])})"
        )

    summary_csv = output_dir / "summary_macro_avg.csv"
    with summary_csv.open("w", encoding="utf-8") as f:
        f.write(
            "group,graph,n_runs,n_cves,macro_avg_from_cve,macro_simple_avg,run_macros,output\n"
        )
        for row in summary_rows:
            f.write(
                f"{row['group']},{row['graph']},{row['n_runs']},{row['n_cves']},"
                f"{row['macro_avg_from_cve'] * 100:.6f},{row['macro_simple_avg']:.6f},"
                f"\"{row['run_macros']}\",{row['output']}\n"
            )
    print(f"\nWrote averaged reports to {output_dir}")
    print(f"Summary CSV: {summary_csv}")


if __name__ == "__main__":
    main()
