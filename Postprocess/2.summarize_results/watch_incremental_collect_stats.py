#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Watch ``EXPs/**/last/testing_Dataset-*.pkl`` for new or updated files and run
``collect_stats.py`` when something relevant changes.

``collect_stats.py`` already skips repeats that already have per-repeat result CSVs;
this script avoids spamming full-tree scans until embeddings actually change.

Parallelism is ``collect_stats.py -j`` (CPU workers per invocation).

Model filter: ``--models`` is forwarded to ``collect_stats.py`` (config ``args.model``
allowlist). The watcher also uses it to decide whether a filesystem change should
trigger a run.

**Summary CSV caveat:** each successful ``collect_stats`` run **appends** aggregate
rows to ``EXPs/summary_*.csv``. If you run this watcher many times, summaries may
contain duplicate blocks unless you remove those summary files first or post-process.

Examples::

  cd Models
  python ../Postprocess/2.summarize_results/watch_incremental_collect_stats.py \\
    ../DBs/Dataset-1_pairs \\
    /path/to/Outputs/EXPs \\
    one \\
    --interval 120 \\
    -j 8 \\
    --models sgformer

  # Single check then exit (good after a partial ``run_pipeline``):
  python ../Postprocess/2.summarize_results/watch_incremental_collect_stats.py \\
    ../DBs/Dataset-1_pairs ../path/Outputs/EXPs one --once -j 8 --models sgformer
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

_SUMMARY_DIR = Path(__file__).resolve().parent
_COLLECT_STATS = _SUMMARY_DIR / "collect_stats.py"

_DATASET_STEM = {
    "one": "testing_Dataset-1",
    "two": "testing_Dataset-2",
    "three": "testing_Dataset-3",
}


def _parse_models_allowlist(arg: str | None) -> frozenset[str] | None:
    if arg is None or not str(arg).strip():
        return None
    parts = [x.strip().lower() for x in arg.replace(",", " ").split() if x.strip()]
    return frozenset(parts)


def _repeat_dir_from_testing_pkl(pkl_path: Path) -> Path | None:
    if pkl_path.parent.name != "last":
        return None
    rd = pkl_path.parent.parent
    if (rd / "config.json").is_file():
        return rd
    return None


def _model_for_repeat(repeat_dir: Path) -> str | None:
    try:
        with open(repeat_dir / "config.json", encoding="utf-8") as f:
            data = json.load(f)
        return (data.get("args", {}).get("model") or "ggnn").lower()
    except (OSError, json.JSONDecodeError):
        return None


def _scan_fingerprints(exps_root: Path, dataset: str) -> dict[str, dict[str, float | int]]:
    stem = _DATASET_STEM[dataset]
    out: dict[str, dict[str, float | int]] = {}
    for p in exps_root.rglob(f"{stem}*.pkl"):
        if p.parent.name != "last" or not p.is_file():
            continue
        st = p.stat()
        key = str(p.resolve())
        out[key] = {"mtime": st.st_mtime, "size": int(st.st_size)}
    return out


def _change_triggers_collect(
    prev: dict[str, dict[str, float | int]],
    curr: dict[str, dict[str, float | int]],
    models_allowlist: frozenset[str] | None,
) -> bool:
    keys = set(prev) | set(curr)
    for k in keys:
        if prev.get(k) == curr.get(k):
            continue
        if models_allowlist is None:
            return True
        rd = _repeat_dir_from_testing_pkl(Path(k))
        if rd is None:
            continue
        ml = _model_for_repeat(rd)
        if ml is not None and ml in models_allowlist:
            return True
    return False


def _run_collect_stats(
    pairs_arg: str,
    exps_root: Path,
    dataset: str,
    jobs: int,
    models_csv: str | None,
    include_gin: bool,
    dry_run: bool,
) -> int:
    cmd: list[str] = [
        sys.executable,
        str(_COLLECT_STATS),
        pairs_arg,
        str(exps_root),
        dataset,
        "-j",
        str(jobs),
    ]
    if models_csv:
        cmd.extend(["--models", models_csv])
    if include_gin:
        cmd.append("--include-gin")
    print("[watch] Running:", " ".join(cmd), flush=True)
    if dry_run:
        return 0
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


def _load_state(path: Path) -> dict[str, dict[str, float | int]]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    out: dict[str, dict[str, float | int]] = {}
    if not isinstance(raw, dict):
        return {}
    for k, v in raw.items():
        if isinstance(v, dict) and "mtime" in v and "size" in v:
            out[str(k)] = {"mtime": float(v["mtime"]), "size": int(v["size"])}
    return out


def _save_state(path: Path, data: dict[str, dict[str, float | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Run collect_stats.py when testing_*.pkl files under EXPs change.",
    )
    p.add_argument(
        "pairs_csv_or_dir",
        help="pos-*.csv file or directory (same as collect_stats.py first argument)",
    )
    p.add_argument("exps_root", type=Path, help="Outputs/EXPs root")
    p.add_argument("dataset", choices=["one", "two", "three"])
    p.add_argument(
        "--state-file",
        type=Path,
        default=None,
        help="JSON fingerprint cache (default: <exps-root>/.watch_collect_stats_state_<dataset>.json)",
    )
    p.add_argument(
        "--interval",
        type=float,
        default=120.0,
        metavar="SEC",
        help="Sleep between scans when looping (default: 120). Ignored with --once.",
    )
    p.add_argument(
        "--once",
        action="store_true",
        help="Scan once, run collect_stats if needed, then exit.",
    )
    p.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=0,
        help="Forwarded to collect_stats.py -j (default 0 = CPU count there).",
    )
    p.add_argument(
        "--models",
        default=None,
        metavar="LIST",
        help="Forwarded to collect_stats.py --models (comma-separated allowlist, e.g. sgformer).",
    )
    p.add_argument("--include-gin", action="store_true")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print actions only; still updates state unless combined with care.",
    )
    args = p.parse_args()

    if not _COLLECT_STATS.is_file():
        print(f"Missing {_COLLECT_STATS}", file=sys.stderr)
        sys.exit(2)

    exps_root = args.exps_root.resolve()
    state_fp = args.state_file
    if state_fp is None:
        state_fp = exps_root / f".watch_collect_stats_state_{args.dataset}.json"
    else:
        state_fp = state_fp.resolve()

    models_allowlist = _parse_models_allowlist(args.models)

    prev = _load_state(state_fp)

    def _tick() -> None:
        nonlocal prev
        curr = _scan_fingerprints(exps_root, args.dataset)
        if not _change_triggers_collect(prev, curr, models_allowlist):
            print(
                f"[watch] No relevant change ({len(curr)} testing pkl(s) tracked).",
                flush=True,
            )
            return
        print(
            f"[watch] Detected change among testing pkls "
            f"(tracked {len(curr)}, models filter={models_allowlist!r}).",
            flush=True,
        )
        rc = _run_collect_stats(
            args.pairs_csv_or_dir,
            exps_root,
            args.dataset,
            args.jobs,
            args.models,
            args.include_gin,
            args.dry_run,
        )
        if rc != 0:
            print(f"[watch] collect_stats exited {rc}; state not updated.", flush=True)
            return
        if args.dry_run:
            print("[watch] Dry-run: not updating state file.", flush=True)
            return
        prev = curr
        _save_state(state_fp, curr)
        print(f"[watch] Updated state {state_fp}", flush=True)

    _tick()
    if args.once:
        return
    interval = max(1.0, float(args.interval))
    print(f"[watch] Loop every {interval}s; Ctrl+C to stop.", flush=True)
    try:
        while True:
            time.sleep(interval)
            _tick()
    except KeyboardInterrupt:
        print("\n[watch] Stopped.", flush=True)


if __name__ == "__main__":
    main()
