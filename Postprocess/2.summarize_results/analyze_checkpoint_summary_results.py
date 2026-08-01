#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyze testing summary CSVs produced for multiple checkpoints.

The script expects files such as:

  summary_xa-1000-10000_Ds1_MRR_Recall_max.csv
  summary_xa-1000-10000_Ds1_ep19_MRR_Recall_max.csv
  summary_xa-1000-10000_Ds1_ep49_MRR_Recall_max.csv

Use ``--val-best-only`` to read only the first pattern (skip *_ep19 / *_ep49 files).

Rows with the same model_name in one CSV are treated as repeat runs. By default
only poolsize 10000 metrics are analyzed, and checkpoint comparisons are paired
by (summary task, model_name, repeat_index).

Model family is inferred from the experiment suffix (last ``-`` segment:
gin, ggnn, s2v, sgformer). If model_name has no explicit model suffix,
e.g. Output-acfg-hbmp--0422_200702, it is treated as ggnn.
"""

from __future__ import annotations

import argparse
import itertools
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


SUMMARY_RE = re.compile(
    r"^summary_(?P<task>.+?)_Ds(?P<dataset>\d+)(?P<ckpt>_ep\d+)?_MRR_Recall_(?P<rank_method>[^.]+)\.csv$"
)
TRAILING_POOL_RE = re.compile(r"^(?P<task_key>.+)-(?P<pool_min>\d+)-(?P<pool_max>\d+)$")
OUTPUT_NAME_RE = re.compile(r"^Output-(?P<experiment>.+?)(?:--\d{4}_\d{6})?$")


CHECKPOINT_ORDER = {
    "epoch20": 20,
    "epoch50": 50,
    "val_best": 10_000,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Average repeated testing summary rows and run paired significance "
            "tests across val-best / epoch20 / epoch50 checkpoints."
        ),
    )
    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=None,
        help="Directory containing summary_*.csv files. Default: auto-detect Outputs/EXPs",
    )
    parser.add_argument(
        "-o",
        "--outdir",
        type=Path,
        default=Path("checkpoint_summary_analysis"),
        help="Output directory. Default: checkpoint_summary_analysis",
    )
    parser.add_argument(
        "--pattern",
        default="summary_*_MRR_Recall_*.csv",
        help="Summary CSV glob. Default: summary_*_MRR_Recall_*.csv",
    )
    parser.add_argument(
        "--file-suffix",
        default="",
        help=(
            "Only read summary files whose stem ends with this suffix. The suffix "
            "is stripped before filename parsing, e.g. --file-suffix _gin keeps "
            "summary_*_max_gin.csv and parses rank_method as max."
            "If no matching filenames exist, falls back to row-level model_family "
            "filtering; model names without an explicit family suffix count as ggnn."
        ),
    )
    parser.add_argument(
        "--poolsize",
        type=int,
        default=10000,
        help="Poolsize to analyze. Default: 10000",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=None,
        help=(
            "Metric columns to analyze. Default: Recall_1@P<poolsize> and "
            "MRR@P<poolsize> when present."
        ),
    )
    parser.add_argument(
        "--min-pairs",
        type=int,
        default=2,
        help="Minimum paired repeats required for a significance test. Default: 2",
    )
    parser.add_argument(
        "--checkpoint-order",
        nargs="+",
        default=["epoch20", "epoch50", "val_best"],
        help="Checkpoint display/order list. Default: epoch20 epoch50 val_best",
    )
    parser.add_argument(
        "--digits",
        type=int,
        default=4,
        help="Decimal digits in the Markdown report. Default: 4",
    )
    parser.add_argument(
        "--val-best-only",
        action="store_true",
        help=(
            "Only load val-best summaries (filenames without _epNN before "
            "_MRR_Recall_*). Checkpoint *_ep19 / *_ep49 summaries are skipped. "
            "Outputs are named with a ``_valbest`` suffix (e.g. gin_valbest)."
        ),
    )
    return parser.parse_args()


def default_root() -> Path:
    cwd_candidate = Path("Outputs/EXPs")
    if cwd_candidate.is_dir():
        return cwd_candidate
    script_candidate = Path(__file__).resolve().parents[2] / "Outputs" / "EXPs"
    return script_candidate


def checkpoint_from_suffix(suffix: str | None) -> tuple[str, int | None]:
    if not suffix:
        return "val_best", None
    raw_epoch = int(suffix.removeprefix("_ep"))
    # Existing filenames use checkpoint_19/checkpoint_49 for the 20/50 epoch
    # training points.
    return f"epoch{raw_epoch + 1}", raw_epoch


def parse_summary_name(path: Path, file_suffix: str = "") -> dict[str, object] | None:
    name = path.name
    if file_suffix:
        if not path.stem.endswith(file_suffix):
            return None
        name = path.stem[: -len(file_suffix)] + path.suffix

    match = SUMMARY_RE.match(name)
    if match is None:
        return None

    task = match.group("task")
    task_key = task
    pool_min = math.nan
    pool_max = math.nan
    pool_match = TRAILING_POOL_RE.match(task)
    if pool_match:
        task_key = pool_match.group("task_key")
        pool_min = int(pool_match.group("pool_min"))
        pool_max = int(pool_match.group("pool_max"))

    checkpoint, raw_epoch = checkpoint_from_suffix(match.group("ckpt"))
    return {
        "source_file": path.name,
        "source_path": str(path),
        "task": task,
        "task_key": task_key,
        "pool_min_from_file": pool_min,
        "pool_max_from_file": pool_max,
        "dataset": f"Ds{match.group('dataset')}",
        "checkpoint": checkpoint,
        "checkpoint_raw_epoch": raw_epoch,
        "rank_method": match.group("rank_method"),
    }


def experiment_name(model_name: str) -> str:
    match = OUTPUT_NAME_RE.match(model_name)
    if match:
        return match.group("experiment")
    return model_name


def infer_model_family(experiment: str) -> str:
    last = experiment.split("-")[-1]
    if last in {"gin", "ggnn", "s2v", "sgformer"}:
        return last
    return "ggnn"


def output_suffix_label(file_suffix: str) -> str:
    if not file_suffix:
        return "all"
    return file_suffix[1:] if file_suffix.startswith("_") else file_suffix


def discover_summary_files(root: Path, pattern: str, file_suffix: str = "") -> tuple[list[Path], bool]:
    paths = sorted(p for p in root.glob(pattern) if p.is_file())
    if not file_suffix:
        return paths, False
    suffixed = [p for p in paths if p.stem.endswith(file_suffix)]
    if suffixed:
        return suffixed, True
    label = output_suffix_label(file_suffix)
    print(
        f"[W] no summary files ending with {file_suffix!r}; "
        f"falling back to row-level model_family == {label!r}",
        file=sys.stderr,
    )
    return paths, False


def load_long_results(
    root: Path,
    pattern: str,
    metrics: list[str],
    file_suffix: str = "",
    *,
    val_best_only: bool = False,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    skipped: list[str] = []
    paths, strict_filename_suffix = discover_summary_files(root, pattern, file_suffix)
    for path in paths:
        meta = parse_summary_name(path, file_suffix if strict_filename_suffix else "")
        if meta is None:
            skipped.append(f"{path.name}: filename does not match expected summary pattern")
            continue
        if val_best_only and meta["checkpoint"] != "val_best":
            continue
        df = pd.read_csv(path)
        if "model_name" not in df.columns:
            skipped.append(f"{path.name}: missing model_name column")
            continue
        present_metrics = [m for m in metrics if m in df.columns]
        if not present_metrics:
            skipped.append(f"{path.name}: none of requested metrics found")
            continue

        keep = df[["model_name", *present_metrics]].copy()
        for key, value in meta.items():
            keep[key] = value
        keep["repeat_index"] = keep.groupby("model_name").cumcount() + 1
        keep["experiment"] = keep["model_name"].map(experiment_name)
        keep["model_family"] = keep["experiment"].map(infer_model_family)

        long = keep.melt(
            id_vars=[
                "source_file",
                "source_path",
                "dataset",
                "task",
                "task_key",
                "pool_min_from_file",
                "pool_max_from_file",
                "rank_method",
                "checkpoint",
                "checkpoint_raw_epoch",
                "model_name",
                "experiment",
                "model_family",
                "repeat_index",
            ],
            value_vars=present_metrics,
            var_name="metric",
            value_name="value",
        )
        frames.append(long)

    for msg in skipped:
        print(f"[W] skipped {msg}", file=sys.stderr)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    out = out.dropna(subset=["value"])
    if file_suffix and not strict_filename_suffix:
        model_family = output_suffix_label(file_suffix)
        out = out[out["model_family"] == model_family]
    return out


def aggregate_repeats(long_df: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "dataset",
        "task",
        "task_key",
        "rank_method",
        "model_name",
        "experiment",
        "model_family",
        "checkpoint",
        "metric",
    ]
    agg = (
        long_df.groupby(keys, dropna=False)["value"]
        .agg(n_repeats="count", mean="mean", std="std", median="median", min="min", max="max")
        .reset_index()
    )
    agg["sem"] = agg["std"] / np.sqrt(agg["n_repeats"])
    agg.loc[agg["n_repeats"] <= 1, "std"] = 0.0
    agg.loc[agg["n_repeats"] <= 1, "sem"] = 0.0
    return agg


def checkpoint_sort_key(name: str, user_order: list[str]) -> tuple[int, str]:
    if name in user_order:
        return user_order.index(name), name
    return CHECKPOINT_ORDER.get(name, 50_000), name


def build_presentation_table(agg_df: pd.DataFrame, checkpoint_order: list[str]) -> pd.DataFrame:
    idx_cols = ["dataset", "task", "task_key", "rank_method", "model_name", "experiment", "model_family", "metric"]
    mean = agg_df.pivot_table(index=idx_cols, columns="checkpoint", values="mean", aggfunc="first")
    nrep = agg_df.pivot_table(index=idx_cols, columns="checkpoint", values="n_repeats", aggfunc="first")

    checkpoints = sorted(mean.columns, key=lambda c: checkpoint_sort_key(str(c), checkpoint_order))
    rows = mean.reset_index()
    rows = rows[idx_cols + checkpoints]
    rows = rows.rename(columns={c: f"{c}_mean" for c in checkpoints})

    nrows = nrep.reset_index()
    nrows = nrows[idx_cols + checkpoints]
    nrows = nrows.rename(columns={c: f"{c}_n" for c in checkpoints})
    rows = rows.merge(nrows, on=idx_cols, how="left")

    mean_cols = [f"{c}_mean" for c in checkpoints]
    if mean_cols:
        rows["best_checkpoint_by_test"] = rows[mean_cols].idxmax(axis=1).str.removesuffix("_mean")
        rows["best_test_value"] = rows[mean_cols].max(axis=1)
    if "val_best_mean" in rows.columns:
        for c in checkpoints:
            col = f"{c}_mean"
            if col != "val_best_mean" and col in rows.columns:
                rows[f"val_best_minus_{c}"] = rows["val_best_mean"] - rows[col]
    return rows


def _format_md_value(value: object, digits: int) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def dataframe_to_markdown(df: pd.DataFrame, digits: int = 4) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _idx, row in df.iterrows():
        rows.append("| " + " | ".join(_format_md_value(row[c], digits) for c in cols) + " |")
    return "\n".join([header, sep, *rows])


def build_markdown_report(
    presentation_df: pd.DataFrame,
    metrics: list[str],
    checkpoint_order: list[str],
    root: Path,
    pattern: str,
    file_suffix: str,
    poolsize: int,
    n_files: int,
    digits: int = 4,
    *,
    val_best_only: bool = False,
) -> str:
    mean_cols = [f"{c}_mean" for c in checkpoint_order if f"{c}_mean" in presentation_df.columns]
    lines = [
        f"# Checkpoint Testing Summary, poolsize={poolsize}",
        "",
        f"- input_root: `{root}`",
        f"- pattern: `{pattern}`",
        f"- file_suffix: `{file_suffix or '(none)'}`",
        f"- val_best_only: {val_best_only}",
        f"- summary_csv_count: {n_files}",
        f"- metrics: {', '.join(metrics)}",
        "",
    ]

    for metric in metrics:
        metric_df = presentation_df[presentation_df["metric"] == metric].copy()
        if metric_df.empty:
            continue
        metric_df = metric_df.sort_values(["experiment", "task_key"], kind="mergesort")
        if mean_cols:
            checkpoint_means = metric_df[mean_cols]
            best_value = checkpoint_means.max(axis=1)
            worst_value = checkpoint_means.min(axis=1)
            if "val_best_mean" in metric_df.columns:
                metric_df["best_vs_val_best_diff"] = best_value - metric_df["val_best_mean"]
            else:
                metric_df["best_vs_val_best_diff"] = np.nan
            metric_df["best_vs_worst_diff"] = best_value - worst_value
        else:
            metric_df["best_vs_val_best_diff"] = np.nan
            metric_df["best_vs_worst_diff"] = np.nan

        display_cols = [
            "experiment",
            "task_key",
            *mean_cols,
            "best_vs_val_best_diff",
            "best_vs_worst_diff",
        ]
        display_df = metric_df[display_cols].rename(
            columns={
                "experiment": "object",
                "task_key": "task",
            }
        )
        lines.extend([f"## {metric}", "", dataframe_to_markdown(display_df, digits=digits), ""])

    return "\n".join(lines).rstrip() + "\n"


def _safe_paired_tests(a: np.ndarray, b: np.ndarray, min_pairs: int) -> dict[str, float | str]:
    diff = b - a
    n = int(len(diff))
    result: dict[str, float | str] = {
        "n_pairs": n,
        "mean_diff": float(np.mean(diff)) if n else math.nan,
        "median_diff": float(np.median(diff)) if n else math.nan,
        "std_diff": float(np.std(diff, ddof=1)) if n > 1 else 0.0,
        "effect_dz": math.nan,
        "paired_t_p": math.nan,
        "wilcoxon_p": math.nan,
        "test_note": "",
    }
    if n < min_pairs:
        result["test_note"] = f"fewer than {min_pairs} paired repeats"
        return result

    std_diff = float(np.std(diff, ddof=1))
    if std_diff > 0:
        result["effect_dz"] = float(np.mean(diff) / std_diff)
        result["paired_t_p"] = float(stats.ttest_rel(b, a, nan_policy="omit").pvalue)
    else:
        result["effect_dz"] = math.inf if np.mean(diff) > 0 else (-math.inf if np.mean(diff) < 0 else 0.0)
        result["paired_t_p"] = 1.0
        result["test_note"] = "all paired differences are identical"

    try:
        if np.allclose(diff, 0):
            result["wilcoxon_p"] = 1.0
        else:
            result["wilcoxon_p"] = float(stats.wilcoxon(b, a, zero_method="wilcox").pvalue)
    except ValueError as exc:
        result["wilcoxon_p"] = math.nan
        result["test_note"] = str(exc)
    return result


def benjamini_hochberg(pvalues: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=pvalues.index, dtype="float64")
    valid = pvalues.dropna().astype(float)
    if valid.empty:
        return out
    ordered = valid.sort_values()
    m = len(ordered)
    adjusted = ordered * m / np.arange(1, m + 1)
    adjusted = adjusted.iloc[::-1].cummin().iloc[::-1].clip(upper=1.0)
    out.loc[adjusted.index] = adjusted
    return out


def paired_checkpoint_tests(long_df: pd.DataFrame, checkpoint_order: list[str], min_pairs: int) -> pd.DataFrame:
    keys = ["dataset", "task", "task_key", "rank_method", "model_name", "experiment", "model_family", "metric"]
    rows: list[dict[str, object]] = []
    value_keys = [*keys, "repeat_index"]

    for group_key, group in long_df.groupby(keys, dropna=False):
        wide = group.pivot_table(index=value_keys, columns="checkpoint", values="value", aggfunc="first")
        checkpoints = sorted(wide.columns, key=lambda c: checkpoint_sort_key(str(c), checkpoint_order))
        for a_ckpt, b_ckpt in itertools.combinations(checkpoints, 2):
            paired = wide[[a_ckpt, b_ckpt]].dropna()
            test = _safe_paired_tests(
                paired[a_ckpt].to_numpy(dtype="float64"),
                paired[b_ckpt].to_numpy(dtype="float64"),
                min_pairs,
            )
            rows.append(
                {
                    **dict(zip(keys, group_key, strict=True)),
                    "checkpoint_a": a_ckpt,
                    "checkpoint_b": b_ckpt,
                    "mean_a": float(paired[a_ckpt].mean()) if len(paired) else math.nan,
                    "mean_b": float(paired[b_ckpt].mean()) if len(paired) else math.nan,
                    **test,
                }
            )

    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    for col in ("paired_t_p", "wilcoxon_p"):
        out[f"{col}_bh"] = benjamini_hochberg(out[col])
    return out


def overall_checkpoint_tests(long_df: pd.DataFrame, checkpoint_order: list[str], min_pairs: int) -> pd.DataFrame:
    keys = ["dataset", "task", "task_key", "rank_method", "metric"]
    unit_cols = ["model_name", "repeat_index"]
    rows: list[dict[str, object]] = []
    for group_key, group in long_df.groupby(keys, dropna=False):
        wide = group.pivot_table(index=[*keys, *unit_cols], columns="checkpoint", values="value", aggfunc="first")
        checkpoints = sorted(wide.columns, key=lambda c: checkpoint_sort_key(str(c), checkpoint_order))
        for a_ckpt, b_ckpt in itertools.combinations(checkpoints, 2):
            paired = wide[[a_ckpt, b_ckpt]].dropna()
            test = _safe_paired_tests(
                paired[a_ckpt].to_numpy(dtype="float64"),
                paired[b_ckpt].to_numpy(dtype="float64"),
                min_pairs,
            )
            rows.append(
                {
                    **dict(zip(keys, group_key, strict=True)),
                    "checkpoint_a": a_ckpt,
                    "checkpoint_b": b_ckpt,
                    "mean_a": float(paired[a_ckpt].mean()) if len(paired) else math.nan,
                    "mean_b": float(paired[b_ckpt].mean()) if len(paired) else math.nan,
                    "n_objects": int(paired.reset_index()["model_name"].nunique()) if len(paired) else 0,
                    **test,
                }
            )
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    for col in ("paired_t_p", "wilcoxon_p"):
        out[f"{col}_bh"] = benjamini_hochberg(out[col])
    return out


def main() -> int:
    args = parse_args()
    root = (args.root if args.root is not None else default_root()).resolve()
    if not root.is_dir():
        print(f"not a directory: {root}", file=sys.stderr)
        return 1

    metrics = args.metrics
    if metrics is None:
        metrics = [f"Recall_1@P{args.poolsize}", f"MRR@P{args.poolsize}"]

    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    long_df = load_long_results(
        root,
        args.pattern,
        metrics,
        args.file_suffix,
        val_best_only=args.val_best_only,
    )
    if long_df.empty:
        print("no usable summary rows found", file=sys.stderr)
        return 1

    agg_df = aggregate_repeats(long_df)
    ckpt_order = list(args.checkpoint_order)
    if args.val_best_only:
        ckpt_order = ["val_best"]

    presentation_df = build_presentation_table(agg_df, ckpt_order)
    paired_df = paired_checkpoint_tests(long_df, ckpt_order, args.min_pairs)
    overall_df = overall_checkpoint_tests(long_df, ckpt_order, args.min_pairs)

    suffix_label = output_suffix_label(args.file_suffix)
    if args.val_best_only:
        suffix_label = f"{suffix_label}_valbest" if suffix_label != "all" else "valbest"
    raw_dir = outdir / f"raw_pool{args.poolsize}_{suffix_label}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    report_path = outdir / f"checkpoint_pool{args.poolsize}_{suffix_label}.md"

    outputs = {
        "markdown_report": report_path,
        "raw_long": raw_dir / f"checkpoint_pool{args.poolsize}_{suffix_label}_raw_long.csv",
        "repeat_means": raw_dir / f"checkpoint_pool{args.poolsize}_{suffix_label}_repeat_means.csv",
        "checkpoint_presentation": raw_dir / f"checkpoint_pool{args.poolsize}_{suffix_label}_presentation.csv",
        "paired_tests_by_object": raw_dir / f"checkpoint_pool{args.poolsize}_{suffix_label}_paired_tests_by_object.csv",
        "paired_tests_overall": raw_dir / f"checkpoint_pool{args.poolsize}_{suffix_label}_paired_tests_overall.csv",
    }
    report = build_markdown_report(
        presentation_df,
        metrics,
        ckpt_order,
        root,
        args.pattern,
        args.file_suffix,
        args.poolsize,
        int(long_df["source_file"].nunique()),
        digits=args.digits,
        val_best_only=args.val_best_only,
    )
    report_path.write_text(report, encoding="utf-8")
    long_df.to_csv(outputs["raw_long"], index=False)
    agg_df.to_csv(outputs["repeat_means"], index=False)
    presentation_df.to_csv(outputs["checkpoint_presentation"], index=False)
    paired_df.to_csv(outputs["paired_tests_by_object"], index=False)
    overall_df.to_csv(outputs["paired_tests_overall"], index=False)

    print(f"read {long_df['source_file'].nunique()} summary CSV(s)", file=sys.stderr)
    print(f"analyzed {long_df['model_name'].nunique()} object(s), metrics={metrics}", file=sys.stderr)
    for label, path in outputs.items():
        print(f"wrote {label}: {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
