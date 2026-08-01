#!/usr/bin/env python3
"""Build the numeric Fig. 6 AUC-Retention table for pruning protocols."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


GRAPH_ORDER = [
    "acfg_opc",
    "acfg_opc_microcode",
    "acfg_opc_pcode",
    "bdg_opc",
    "ddsg_opc",
    "dfg_opc",
    "lsfg_opc",
    "pdg_opc",
    "sog_opc",
]

GRAPH_LABELS = {
    "acfg_opc": "A-CFG",
    "acfg_opc_microcode": "M-CFG",
    "acfg_opc_pcode": "P-CFG",
    "bdg_opc": "A-BDG",
    "ddsg_opc": "P-DDSG",
    "dfg_opc": "P-DFG",
    "lsfg_opc": "M-LSFG",
    "pdg_opc": "P-PDG",
    "sog_opc": "P-SOG",
}

METHOD_ORDER = ["random", "gradient", "gnnexplainer", "SimGE"]
METHOD_LABELS = {
    "random": "Random",
    "gradient": "Gradient",
    "gnnexplainer": "GNNExplainer",
    "SimGE": "SimGE",
}

PROTOCOLS = ["Edge pruning", "Node+Edge pruning"]
PROTOCOL_LABELS = {
    "Edge pruning": "Edge",
    "Node+Edge pruning": "Node+Edge",
}


def latex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


def fmt(value: float) -> str:
    return f"{value:.3f}"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_lookup(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], float]:
    lookup = {}
    for row in rows:
        lookup[(row["pruning"], row["graph_type"], row["method"])] = float(row["auc_retention"])
    expected = len(PROTOCOLS) * len(GRAPH_ORDER) * len(METHOD_ORDER)
    if len(lookup) != expected:
        raise ValueError(f"expected {expected} pruning/graph/method values, found {len(lookup)}")
    for protocol in PROTOCOLS:
        for graph in GRAPH_ORDER:
            for method in METHOD_ORDER:
                key = (protocol, graph, method)
                if key not in lookup:
                    raise KeyError(f"missing {key}")
    return lookup


def write_wide_csv(lookup: dict[tuple[str, str, str], float], outpath: Path) -> None:
    fieldnames = ["graph_type", "graph_label"]
    for protocol in PROTOCOLS:
        for method in METHOD_ORDER:
            fieldnames.append(f"{PROTOCOL_LABELS[protocol]} {METHOD_LABELS[method]}")
    with outpath.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for graph in GRAPH_ORDER:
            row = {"graph_type": graph, "graph_label": GRAPH_LABELS[graph]}
            for protocol in PROTOCOLS:
                for method in METHOD_ORDER:
                    row[f"{PROTOCOL_LABELS[protocol]} {METHOD_LABELS[method]}"] = lookup[
                        (protocol, graph, method)
                    ]
            writer.writerow(row)


def write_long_csv(rows: list[dict[str, str]], outpath: Path) -> None:
    fieldnames = ["pruning", "graph_type", "graph_label", "method", "method_label", "auc_retention"]
    with outpath.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "pruning": row["pruning"],
                    "graph_type": row["graph_type"],
                    "graph_label": GRAPH_LABELS[row["graph_type"]],
                    "method": row["method"],
                    "method_label": METHOD_LABELS[row["method"]],
                    "auc_retention": row["auc_retention"],
                }
            )


def write_latex(lookup: dict[tuple[str, str, str], float], outpath: Path) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Per-graph AUC-Retention values for the four explainers under edge-only and node+edge pruning protocols. This table is the numeric counterpart of main-paper Fig.~6; entries are AUC-Retention values.}",
        r"\label{tab:explain-auc-retention-pruning}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{4}{c}{\textbf{Edge}} & \multicolumn{4}{c}{\textbf{Node+Edge}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"Graph Rep. & Random & Gradient & GNNExplainer & SimGE & Random & Gradient & GNNExplainer & SimGE \\",
        r"\midrule",
    ]
    for graph in GRAPH_ORDER:
        cells = [latex_escape(GRAPH_LABELS[graph])]
        for protocol in PROTOCOLS:
            for method in METHOD_ORDER:
                cells.append(fmt(lookup[(protocol, graph, method)]))
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    outpath.write_text("\n".join(lines), encoding="utf-8")


def write_summary(rows: list[dict[str, str]], outpath: Path) -> None:
    lookup = build_lookup(rows)
    lines = ["# AUC-Retention pruning table summary", ""]
    for protocol in PROTOCOLS:
        lines.append(f"## {protocol}")
        for method in METHOD_ORDER:
            values = [lookup[(protocol, graph, method)] for graph in GRAPH_ORDER]
            mean = sum(values) / len(values)
            lines.append(f"- {METHOD_LABELS[method]}: {mean:.4f}")
        lines.append("")
    outpath.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "Outputs/explain/node_drop_isolated/plots_edge_pruning_vs_drop_isolated_tp/"
            "explain_retention_auc_by_pruning.csv"
        ),
        help="Long CSV with pruning, graph_type, method, auc_retention.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("Postprocess/2.summarize_results/explain_auc_tables"),
        help="Output directory.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.input)
    lookup = build_lookup(rows)
    write_long_csv(rows, args.out_dir / "explain_auc_retention_pruning_long.csv")
    write_wide_csv(lookup, args.out_dir / "explain_auc_retention_pruning_wide.csv")
    write_latex(lookup, args.out_dir / "explain_auc_retention_pruning_table.tex")
    write_summary(rows, args.out_dir / "explain_auc_retention_pruning_summary.md")
    print(f"wrote {len(rows)} values from {args.input}")


if __name__ == "__main__":
    main()
