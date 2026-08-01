#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parse training logs under an experiment root, extract validation MRR (mrr.01) per
epoch, average across repeat runs, and write a wide CSV (one row per run group).

Log convention (as in gnn_tunning_*.log): after "End of Epoch N" the next
validation "mrr.01: x.xxxx" is recorded for that epoch. An initial mrr.01 before
any "End of Epoch" is ignored.

Default grouping (**graph**): one row per ``.../<graph_type>`` folder, averaging
all ``Output-*`` runs and repeat subdirs under it. Use ``--group-key output`` for
one row per ``Output-*`` only. Paths must contain an ``Output-*`` segment; flat
logs like ``EXPs/<graph>/foo.log`` are skipped.

Example:
  python aggregate_val_mrr_from_training_logs.py /path/to/Outputs/EXPs -o val_mrr_by_graph.csv
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

from exps_model_filter import normalize_model_filter, path_matches_model_filter

# Strip ANSI color / style codes in log lines
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_END_EPOCH_RE = re.compile(r"End of Epoch (\d+)")
_MRR_RE = re.compile(r"mrr\.01:\s*([0-9.eE+-]+)")


def strip_ansi(s: str) -> str:
    return _ANSI_RE.sub("", s)


def parse_val_mrr_by_epoch_from_text(text: str) -> dict[int, float]:
    """
    For each "End of Epoch N", take the *first* following "mrr.01:" value as
    validation MRR for epoch N. Ignores any mrr.01 before the first
    "End of Epoch" (e.g. pre-training eval).
    """
    out: dict[int, float] = {}
    pending_epoch: int | None = None
    for raw in text.splitlines():
        line = strip_ansi(raw)
        m = _END_EPOCH_RE.search(line)
        if m:
            pending_epoch = int(m.group(1))
            continue
        if pending_epoch is not None and "mrr.01" in line:
            m2 = _MRR_RE.search(line)
            if m2:
                out[pending_epoch] = float(m2.group(1))
                pending_epoch = None
    return out


def parse_val_mrr_by_epoch_from_file(path: Path) -> dict[int, float]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        print(f"skip (read error): {path}: {e}", file=sys.stderr)
        return {}
    return parse_val_mrr_by_epoch_from_text(text)


def _find_ancestor_output_dir(log_path: Path) -> Path | None:
    """Return the nearest ancestor directory whose name starts with ``Output-``, or None."""
    cur = log_path.resolve().parent
    while cur.name:
        if cur.name.startswith("Output-"):
            return cur
        next_p = cur.parent
        if next_p == cur:
            break
        cur = next_p
    return None


def output_group_key_for_log(root: Path, log_path: Path) -> Path | None:
    """
    Group = the ``.../<Output-*>`` directory. Logs not under any ``Output-*``
    (e.g. ``EXPs/<graph>/foo.log``) are not assigned a key — using a fixed
    ``parents[1]`` would wrongly map those to ``EXPs`` and merge unrelated runs.
    """
    root_r = root.resolve()
    out_d = _find_ancestor_output_dir(log_path)
    if out_d is None:
        return None
    try:
        out_d.relative_to(root_r)
    except ValueError:
        return None
    return out_d


def graph_group_key_for_log(root: Path, log_path: Path) -> Path | None:
    """
    .../<graph_type>/<Output-*>/.../file.log -> group = .../<graph_type> (parent of Output-*).
    """
    out_d = _find_ancestor_output_dir(log_path)
    if out_d is None:
        return None
    g = out_d.parent
    try:
        g.relative_to(root.resolve())
    except ValueError:
        return None
    return g


def discover_log_files(
    root: Path,
    pattern: str,
    model_filter: set[str] | None = None,
) -> list[Path]:
    root = root.resolve()
    out: list[Path] = []
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        for fn in filenames:
            if fnmatch.fnmatch(fn, pattern):
                fp = Path(dirpath) / fn
                if not path_matches_model_filter(root, fp, model_filter):
                    continue
                out.append(fp)
    out.sort()
    return out


def build_wide_rows(
    groups: dict[Path, list[dict[int, float]]],
    with_std: bool,
    graph_group: bool,
) -> list[dict[str, object]]:
    all_epochs: set[int] = set()
    for series_list in groups.values():
        for d in series_list:
            all_epochs.update(d.keys())
    epochs = sorted(all_epochs)
    if not epochs:
        return []

    rows: list[dict[str, object]] = []
    for gpath in sorted(groups.keys(), key=str):
        series_list = groups[gpath]
        n = len(series_list)
        if graph_group:
            gtype = gpath.name
            oname = ""
        else:
            gtype = gpath.parent.name
            oname = gpath.name
        row: dict[str, object] = {
            "object_path": str(gpath),
            "graph_type": gtype,
            "output_name": oname,
            "n_repeats": n,
        }
        for e in epochs:
            vals = [d[e] for d in series_list if e in d]
            if not vals:
                row[f"val_mrr_ep{e}"] = float("nan")
                if with_std:
                    row[f"val_mrr_ep{e}_std"] = float("nan")
            else:
                s = pd.Series(vals, dtype="float64")
                row[f"val_mrr_ep{e}"] = float(s.mean())
                if with_std:
                    row[f"val_mrr_ep{e}_std"] = float(s.std(ddof=0)) if len(vals) > 1 else 0.0
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Average validation mrr.01 per epoch from training logs and save CSV.",
    )
    ap.add_argument(
        "root",
        type=Path,
        help="Root to scan (e.g. Outputs/EXPs or a single graph type folder)",
    )
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (default: stdout in CSV form only if -o omitted; for file, pass -o)",
    )
    ap.add_argument(
        "--log-pattern",
        default="*.log",
        help='Basename glob for log files (default: "*.log")',
    )
    ap.add_argument(
        "--with-std",
        action="store_true",
        help="Also write per-epoch std across repeats (ddof=0)",
    )
    ap.add_argument(
        "--group-key",
        choices=("output", "graph"),
        default="graph",
        help="graph (default): one row per .../<graph_type> (merge all Output-* and repeats). "
        "output: one row per .../<Output-*> (repeats only averaged within that run).",
    )
    ap.add_argument(
        "--min-repeats",
        type=int,
        default=1,
        metavar="N",
        help="Warn if a group has fewer than N log files (default: 1, no error)",
    )
    ap.add_argument(
        "--model",
        action="append",
        metavar="NAME",
        help="Only include experiment folders whose name implies this model (repeat to OR several). "
        "Trailing tags: -gin, -ggnn, -s2v, -sgformer; if none of these, the run is treated as ggnn. "
        "Example: --model ggnn --model gin. Omit to include all models.",
    )
    args = ap.parse_args()

    root: Path = args.root
    if not root.is_dir():
        print(f"not a directory: {root}", file=sys.stderr)
        return 1

    model_filter = normalize_model_filter(args.model)
    if model_filter and args.model:
        print(f"model filter: {sorted(model_filter)}", file=sys.stderr)

    log_files = discover_log_files(root, args.log_pattern, model_filter)
    if not log_files:
        print(f"no log files matching {args.log_pattern!r} under {root}", file=sys.stderr)
        return 1

    # group_key -> list of per-log epoch->mrr
    groups: dict[Path, list[dict[int, float]]] = defaultdict(list)
    skipped_no_output = 0

    if args.group_key == "output":
        for lp in log_files:
            g = output_group_key_for_log(root, lp)
            if g is None:
                skipped_no_output += 1
                continue
            if not g.is_dir():
                continue
            d = parse_val_mrr_by_epoch_from_file(lp)
            if d:
                groups[g].append(d)
    else:
        # one row per <graph_type> (average all Output-* and repeats under that graph)
        for lp in log_files:
            g = graph_group_key_for_log(root, lp)
            if g is None:
                skipped_no_output += 1
                continue
            if not g.is_dir():
                print(f"[W] skip (not a directory): {g}", file=sys.stderr)
                continue
            d = parse_val_mrr_by_epoch_from_file(lp)
            if d:
                groups[g].append(d)

    if skipped_no_output:
        print(
            f"[W] skipped {skipped_no_output} log file(s) with no Output-* directory in path "
            f"(expected .../<graph>/<Output-*>/.../*.log)",
            file=sys.stderr,
        )

    for g, series_list in list(groups.items()):
        if len(series_list) < args.min_repeats:
            print(
                f"[W] {g}: only {len(series_list)} log(s) (expected >= {args.min_repeats})",
                file=sys.stderr,
            )

    rows = build_wide_rows(
        dict(groups),
        args.with_std,
        graph_group=(args.group_key == "graph"),
    )
    if not rows:
        print("no parsed epoch MRR in any log", file=sys.stderr)
        return 1

    df = pd.DataFrame(rows)

    def _ep_num(col: str) -> int:
        m = re.match(r"val_mrr_ep(\d+)", col)
        return int(m.group(1)) if m else -1

    meta_cols = [c for c in ("object_path", "graph_type", "output_name", "n_repeats") if c in df.columns]
    mean_eps = sorted(
        [c for c in df.columns if re.match(r"val_mrr_ep\d+$", c)],
        key=_ep_num,
    )
    ordered: list[str] = list(meta_cols)
    for c in mean_eps:
        ordered.append(c)
        if args.with_std:
            sc = c + "_std"
            if sc in df.columns:
                ordered.append(sc)
    tail = [c for c in df.columns if c not in ordered]
    df = df[ordered + tail]

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False)
        print(f"wrote {args.output.resolve()} ({len(df)} row(s))", file=sys.stderr)
    else:
        df.to_csv(sys.stdout, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
