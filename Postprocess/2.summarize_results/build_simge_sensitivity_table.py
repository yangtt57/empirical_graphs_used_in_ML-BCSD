#!/usr/bin/env python3
"""Build the SimGE alpha/beta/gamma sensitivity-grid table."""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import statistics
from pathlib import Path


DEFAULT_ALPHA = 0.1
DEFAULT_BETA = 0.005
DEFAULT_GAMMA = 0.1
DEFAULT_THRESHOLDS = (0.30, 0.50, 0.70, 0.90)


def parse_thresholds(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def auc(xs: list[float], ys: list[float]) -> float:
    return sum((xs[i + 1] - xs[i]) * (ys[i] + ys[i + 1]) / 2.0 for i in range(len(xs) - 1))


def is_close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12)


def fmt_param(value: float) -> str:
    if is_close(value, round(value)):
        return str(int(round(value)))
    return f"{value:g}"


def fmt_float(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def latex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


def load_params(path: Path) -> dict[str, float]:
    with path.open(encoding="utf-8") as f:
        params = json.load(f)
    return {
        "alpha": float(params["embed_loss_weight"]),
        "beta": float(params["edge_size"]),
        "gamma": float(params["edge_ent"]),
    }


def per_pair_auc_values(summary_path: Path, thresholds: list[float]) -> list[float]:
    with summary_path.open("rb") as f:
        samples = pickle.load(f)
    if len(thresholds) < 2:
        raise ValueError("at least two thresholds are required for AUC")
    span = thresholds[-1] - thresholds[0]
    if span <= 0:
        raise ValueError("thresholds must be strictly increasing")

    values = []
    for sample in samples:
        original = float(sample["original_similarity"])
        if abs(original) <= 1e-12:
            continue
        stats = sample.get("threshold_stats", {})
        xs = []
        ys = []
        for threshold in thresholds:
            key = f"{threshold:.2f}"
            if key not in stats:
                raise KeyError(f"{summary_path}: missing threshold_stats[{key!r}]")
            xs.append(threshold)
            ys.append(float(stats[key]["subgraph_similarity"]) / original)
        values.append(auc(xs, ys) / span)
    if not values:
        raise ValueError(f"no valid pair-level AUC values in {summary_path}")
    return values


def collect_rows(root: Path, thresholds: list[float]) -> list[dict[str, object]]:
    rows = []
    for run_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        params_path = run_dir / "sweep_params.json"
        summary_path = run_dir / "explanations" / "explanation_summary.pkl"
        if not params_path.exists() or not summary_path.exists():
            continue
        params = load_params(params_path)
        values = per_pair_auc_values(summary_path, thresholds)
        rows.append(
            {
                **params,
                "n_pairs": len(values),
                "auc_retention_mean": statistics.fmean(values),
                "auc_retention_std": statistics.pstdev(values),
                "summary_path": str(summary_path),
            }
        )
    rows.sort(key=lambda row: (float(row["alpha"]), float(row["beta"]), float(row["gamma"])))
    return rows


def add_deltas_and_notes(rows: list[dict[str, object]]) -> None:
    default_rows = [
        row
        for row in rows
        if is_close(float(row["alpha"]), DEFAULT_ALPHA)
        and is_close(float(row["beta"]), DEFAULT_BETA)
        and is_close(float(row["gamma"]), DEFAULT_GAMMA)
    ]
    if len(default_rows) != 1:
        raise ValueError(f"expected exactly one default row, found {len(default_rows)}")
    default_mean = float(default_rows[0]["auc_retention_mean"])
    best = max(rows, key=lambda row: float(row["auc_retention_mean"]))
    worst = min(rows, key=lambda row: float(row["auc_retention_mean"]))

    for row in rows:
        row["delta_from_default"] = float(row["auc_retention_mean"]) - default_mean
        notes = []
        if row is default_rows[0]:
            notes.append("default")
        if row is best:
            notes.append("best")
        if row is worst:
            notes.append("largest drop")
        row["notes"] = "; ".join(notes)


def write_csv(rows: list[dict[str, object]], outpath: Path) -> None:
    fieldnames = [
        "alpha",
        "beta",
        "gamma",
        "n_pairs",
        "auc_retention_mean",
        "auc_retention_std",
        "delta_from_default",
        "notes",
        "summary_path",
    ]
    with outpath.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_latex(rows: list[dict[str, object]], outpath: Path) -> None:
    lines = [
        r"\begin{longtable}{rrrrrl}",
        r"\caption{Sensitivity of SimGE to the loss weights $(\alpha,\beta,\gamma)$ on A-CFG pairs. AUC-Retention is computed per pair over retention ratios $\{0.30,0.50,0.70,0.90\}$ using the trapezoidal rule and normalized by the interval length; values report mean $\pm$ standard deviation across pairs. The default setting is $\alpha=0.1$, $\beta=0.005$, $\gamma=0.1$. This longtable may span multiple pages.}\label{tab:simge-sensitivity-grid}\\",
        r"\toprule",
        r"$\alpha$ & $\beta$ & $\gamma$ & AUC-Retention & $\Delta$ from Default & Notes \\",
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{6}{c}{\tablename\ \thetable{} -- continued from previous page} \\",
        r"\toprule",
        r"$\alpha$ & $\beta$ & $\gamma$ & AUC-Retention & $\Delta$ from Default & Notes \\",
        r"\midrule",
        r"\endhead",
        r"\midrule",
        r"\multicolumn{6}{r}{Continued on next page} \\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    for row in rows:
        mean = float(row["auc_retention_mean"])
        std = float(row["auc_retention_std"])
        delta = float(row["delta_from_default"])
        lines.append(
            " & ".join(
                [
                    fmt_param(float(row["alpha"])),
                    fmt_param(float(row["beta"])),
                    fmt_param(float(row["gamma"])),
                    rf"${fmt_float(mean)}{{\pm}}{fmt_float(std)}$",
                    fmt_float(delta, 4),
                    latex_escape(str(row["notes"])),
                ]
            )
            + r" \\"
        )
    lines.extend([r"\end{longtable}", ""])
    outpath.write_text("\n".join(lines), encoding="utf-8")


def write_summary(rows: list[dict[str, object]], outpath: Path) -> None:
    deltas = [float(row["delta_from_default"]) for row in rows]
    default_row = [
        row
        for row in rows
        if is_close(float(row["alpha"]), DEFAULT_ALPHA)
        and is_close(float(row["beta"]), DEFAULT_BETA)
        and is_close(float(row["gamma"]), DEFAULT_GAMMA)
    ][0]
    lines = [
        "# SimGE sensitivity grid summary",
        "",
        f"- configurations: {len(rows)}",
        f"- default: alpha={DEFAULT_ALPHA:g}, beta={DEFAULT_BETA:g}, gamma={DEFAULT_GAMMA:g}",
        f"- default AUC-Retention: {float(default_row['auc_retention_mean']):.4f} +/- {float(default_row['auc_retention_std']):.4f}",
        f"- delta range: [{min(deltas):+.4f}, {max(deltas):+.4f}]",
        f"- delta std: {statistics.pstdev(deltas):.4f}",
        "",
    ]
    outpath.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("Outputs/explain/hparam_acfg_opc_all_models/ggnn"),
        help="GGNN SimGE hyper-parameter sweep root.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("Postprocess/2.summarize_results/simge_sensitivity_tables"),
        help="Output directory for CSV and LaTeX tables.",
    )
    parser.add_argument(
        "--thresholds",
        default=",".join(f"{value:.2f}" for value in DEFAULT_THRESHOLDS),
        help="Comma-separated retention ratios for normalized AUC.",
    )
    args = parser.parse_args()

    thresholds = parse_thresholds(args.thresholds)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = collect_rows(args.root, thresholds)
    if len(rows) != 48:
        raise ValueError(f"expected 48 configurations, found {len(rows)}")
    add_deltas_and_notes(rows)

    write_csv(rows, args.out_dir / "simge_sensitivity_grid.csv")
    write_latex(rows, args.out_dir / "simge_sensitivity_grid.tex")
    write_summary(rows, args.out_dir / "simge_sensitivity_grid_summary.md")

    deltas = [float(row["delta_from_default"]) for row in rows]
    print(f"wrote {len(rows)} configurations")
    print(f"delta range: [{min(deltas):+.4f}, {max(deltas):+.4f}]")
    print(f"delta std: {statistics.pstdev(deltas):.4f}")


if __name__ == "__main__":
    main()
