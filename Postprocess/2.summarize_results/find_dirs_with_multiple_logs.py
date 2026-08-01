#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Scan a directory tree and list any folder that contains more than one log file.

Only files in that folder are counted (not in subfolders). By default matches
suffix ".log" case-sensitively.

Example:
    python find_dirs_with_multiple_logs.py /path/to/Outputs/EXPs
    python find_dirs_with_multiple_logs.py /path/to/Outputs/EXPs --min 2
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from exps_model_filter import normalize_model_filter, path_matches_model_filter


def count_logs_in_dir(folder: Path, suffix: str) -> int:
    """Count regular files directly under ``folder`` whose names end with ``suffix``."""
    if not folder.is_dir():
        return 0
    n = 0
    try:
        for name in os.listdir(folder):
            p = folder / name
            if p.is_file() and name.endswith(suffix):
                n += 1
    except OSError as e:
        print(f"skip (cannot read): {folder}: {e}", file=sys.stderr)
    return n


def find_dirs_with_many_logs(
    root: Path,
    suffix: str,
    min_count: int,
    model_filter: set[str] | None = None,
) -> list[tuple[Path, int]]:
    """Walk ``root``; for each directory, count log files; keep those with count >= min_count."""
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"not a directory: {root}")

    out: list[tuple[Path, int]] = []
    for dirpath, _dirnames, _filenames in os.walk(root, followlinks=False):
        d = Path(dirpath)
        if not path_matches_model_filter(root, d, model_filter):
            continue
        n = count_logs_in_dir(d, suffix)
        if n >= min_count:
            out.append((d, n))
    out.sort(key=lambda x: str(x[0]))
    return out


def main() -> int:
    p = argparse.ArgumentParser(
        description="List directories under ROOT that contain more than one log file "
        "(or at least --min files).",
    )
    p.add_argument(
        "root",
        type=Path,
        help="Root directory to scan (e.g. Outputs/EXPs)",
    )
    p.add_argument(
        "--suffix",
        default=".log",
        help='File name suffix to count (default: ".log")',
    )
    p.add_argument(
        "--min",
        type=int,
        default=2,
        metavar="N",
        help="Report directories with at least this many log files (default: 2, i.e. >1)",
    )
    p.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Print only paths, one per line (no counts)",
    )
    p.add_argument(
        "--model",
        action="append",
        metavar="NAME",
        help="Only walk directories under experiment folders for this model (see aggregate_val_mrr_from_training_logs). "
        "Omit to include all models.",
    )
    args = p.parse_args()

    if args.min < 1:
        print("--min must be >= 1", file=sys.stderr)
        return 2

    model_filter = normalize_model_filter(args.model)
    if model_filter and args.model and not args.quiet:
        print(f"model filter: {sorted(model_filter)}", file=sys.stderr)

    try:
        rows = find_dirs_with_many_logs(args.root, args.suffix, args.min, model_filter)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1

    if not args.quiet:
        print(f"root: {args.root.resolve()}")
        print(f"suffix: {args.suffix!r}, min count: {args.min}")
        print(f"matching directories: {len(rows)}")
        print()

    for d, n in rows:
        if args.quiet:
            print(d)
        else:
            print(f"{n}\t{d}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
