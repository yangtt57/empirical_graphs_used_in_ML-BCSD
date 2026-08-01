#!/usr/bin/env python3
# -*- coding: utf-8 -*-

##############################################################################
#                                                                            #
#  Code for the USENIX Security '24 paper:                                   #
#  Code is not Natural Language: Unlock the Power of Semantics-Oriented      #
#             Graph Representation for Binary Code Similarity Detection      #
#                                                                            #
#  MIT License                                                               #
#                                                                            #
#  Copyright (c) 2023 SJTU NSSL Lab                                     #
#                                                                            #
##############################################################################

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from os.path import basename, join
from pathlib import Path

import pandas as pd

from recall_mrr import compute_and_save_mrr_and_recall, form_result_csv_name


def _pkl_variants_for_target(target):
    """
    (pkl_basename_under_root, stem_suffix for result/summary CSV).
    Aligns with exp_best_ckpt_testing: val-best pkl, checkpoint_19, checkpoint_49.
    A repeat directory contributes to a checkpoint summary only if the matching pkl exists
    under ``last/``. For example a newer ``Output-*--MMDD_HHMMSS`` tree that only has
    ``testing_Dataset-1.pkl`` will appear in val-best aggregates but not in ``_ep19`` /
    ``_ep49`` summaries until those pkls are exported there too.
    """
    match target:
        case "one":
            stem = "testing_Dataset-1"
        case "two":
            stem = "testing_Dataset-2"
        case "three":
            stem = "testing_Dataset-3"
        case _:
            return []
    variants = [
        (f"{stem}.pkl", ""),
        (f"{stem}_ep19.pkl", "_ep19"),
        (f"{stem}_ep49.pkl", "_ep49"),
    ]
    return variants


def _effective_jobs(jobs: int) -> int:
    """jobs <= 0 -> use all logical CPUs (each job may load a full pkl — lower -j if RAM-limited)."""
    if jobs <= 0:
        return max(1, os.cpu_count() or 4)
    return max(1, jobs)


def _parse_models_allowlist(arg: str | None) -> frozenset[str] | None:
    if arg is None or not str(arg).strip():
        return None
    parts = [x.strip().lower() for x in arg.replace(",", " ").split() if x.strip()]
    return frozenset(parts)


def _summary_csv_fp(in_dir: str, result_csv: str, label: str | None) -> str:
    """
    Per-task summary path under EXPs root, e.g. summary_Dataset-2_<stem>_MRR_Recall_max.csv
    when ``label`` is ``Dataset-2``.
    """
    lab = (label or "").strip()
    if lab:
        slug = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in lab).strip("._")
        if slug:
            return join(in_dir, f"summary_{slug}_{result_csv}")
    return join(in_dir, "summary_" + result_csv)


def _repeat_dir_for_collect_root(root: str) -> Path | None:
    """Experiment repeat dir (contains config.json); outputs usually live in repeat/last/."""
    p = Path(root).resolve()
    if p.name == "last":
        cand = p.parent
        if (cand / "config.json").is_file():
            return cand
    if (p / "config.json").is_file():
        return p
    par = p.parent
    if (par / "config.json").is_file():
        return par
    return None


def _skip_collect_root(
    root: str,
    include_gin: bool,
    models_allowlist: frozenset[str] | None = None,
) -> bool:
    """Match run_pipeline: skip GIN unless --include-gin.

    If ``models_allowlist`` is set, skip repeats whose ``args.model`` is not in it
    (normalized lowercase; missing model treated as ``ggnn``).
    """
    rd = _repeat_dir_for_collect_root(root)
    if rd is None:
        return False
    try:
        with open(rd / "config.json", encoding="utf-8") as f:
            model = json.load(f).get("args", {}).get("model")
    except (OSError, json.JSONDecodeError):
        return False
    ml = (model or "ggnn").lower()
    if models_allowlist is not None and ml not in models_allowlist:
        return True
    if not include_gin and ml == "gin":
        return True
    return False


def _collect_worker(payload: dict) -> dict:
    """
    Run one compute_* job in a child process (picklable top-level entry).
    Returns {"ok", "result_fp", "msg"}.
    """
    root = payload["root"]
    pos_pair_csv = payload["pos_pair_csv"]
    rank_method = payload["rank_method"]
    stem_suffix = payload["stem_suffix"]
    mode = payload["mode"]
    result_fp = payload["result_fp"]
    try:
        if mode == "pkl":
            compute_and_save_mrr_and_recall(
                root,
                pos_pair_csv,
                payload["pkl_fp"],
                rank_method,
                stem_suffix=stem_suffix,
            )
        elif mode == "sim":
            compute_and_save_mrr_and_recall(
                root, pos_pair_csv, None, rank_method, stem_suffix=stem_suffix
            )
        else:
            return {"ok": False, "result_fp": result_fp, "msg": f"unknown mode {mode}"}
        if not os.path.isfile(result_fp):
            return {"ok": False, "result_fp": result_fp, "msg": "expected CSV missing after compute"}
        return {"ok": True, "result_fp": result_fp, "msg": ""}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "result_fp": result_fp, "msg": str(e)}


def _run_pending_parallel(pending: list[dict], jobs: int) -> None:
    if not pending:
        return
    n = min(len(pending), jobs)
    if n <= 1:
        for pl in pending:
            r = _collect_worker(pl)
            if not r["ok"]:
                print(f"[E] {r['result_fp']}: {r['msg']}", flush=True)
        return
    print(f"[D]: Parallel compute: {len(pending)} job(s), {n} worker(s)", flush=True)
    with ProcessPoolExecutor(max_workers=n) as ex:
        futs = {ex.submit(_collect_worker, pl): pl for pl in pending}
        for fut in as_completed(futs):
            r = fut.result()
            if r["ok"]:
                print(f"[D]: wrote {r['result_fp']}", flush=True)
            else:
                print(f"[E] {r['result_fp']}: {r['msg']}", flush=True)


def _write_summaries_from_ordered(
    ordered: list[tuple[str, str]],
    in_dir: str,
    pos_bn: str,
    rank_method: str,
    pkl_variants: list[tuple[str, str]],
    *,
    summary_label: str | None = None,
) -> None:
    """ordered: (stem_suffix, result_csv_fp) in walk order; only existing files are used."""
    by_suffix: dict[str, list[str]] = {suf: [] for _fn, suf in pkl_variants}
    for stem_suffix, fp in ordered:
        if os.path.isfile(fp):
            by_suffix[stem_suffix].append(fp)
    for _pkl_fn, stem_suffix in pkl_variants:
        paths = by_suffix[stem_suffix]
        if not paths:
            continue
        result_csv = form_result_csv_name(pos_bn, rank_method, stem_suffix)
        mrr_summary = pd.concat([pd.read_csv(p) for p in paths])
        summary_csv_fp = _summary_csv_fp(in_dir, result_csv, summary_label)
        if os.path.exists(summary_csv_fp):
            mrr_summary.to_csv(summary_csv_fp, mode="a", index=False, header=False)
        else:
            mrr_summary.to_csv(summary_csv_fp, mode="w", index=False, header=True)


def _plan_multivariant_jobs(
    pos_pair_csv: str,
    in_dir: str,
    pkl_variants: list[tuple[str, str]],
    rank_method: str,
    pos_bn: str,
    sim_df_csv: str,
    include_gin: bool,
    models_allowlist: frozenset[str] | None,
) -> tuple[list[tuple[str, str]], list[dict]]:
    """
    Returns (ordered_paths, pending_payloads).
    ordered_paths lists (stem_suffix, result_fp) for every cell in walk×variant order;
    pending_payloads are jobs where result_fp was missing and inputs exist.
    """
    ordered: list[tuple[str, str]] = []
    pending: list[dict] = []
    for root, _, filenames in os.walk(in_dir):
        if _skip_collect_root(root, include_gin, models_allowlist):
            continue
        for pkl_fn, stem_suffix in pkl_variants:
            result_csv = form_result_csv_name(pos_bn, rank_method, stem_suffix)
            result_csv_fp = join(root, result_csv)
            if os.path.exists(result_csv_fp):
                ordered.append((stem_suffix, result_csv_fp))
                continue
            mode = None
            extra: dict = {}
            if stem_suffix == "":
                if sim_df_csv in filenames:
                    mode = "sim"
                elif pkl_fn in filenames:
                    mode = "pkl"
                    extra["pkl_fp"] = join(root, pkl_fn)
            elif pkl_fn in filenames:
                mode = "pkl"
                extra["pkl_fp"] = join(root, pkl_fn)
            if mode is None:
                continue
            payload = {
                "root": root,
                "pos_pair_csv": pos_pair_csv,
                "rank_method": rank_method,
                "stem_suffix": stem_suffix,
                "result_fp": result_csv_fp,
                "mode": mode,
                **extra,
            }
            ordered.append((stem_suffix, result_csv_fp))
            pending.append(payload)
    return ordered, pending


def _plan_legacy_jobs(
    pos_pair_csv: str,
    in_dir: str,
    ds_pkl_fn: str,
    rank_method: str,
    pos_bn: str,
    sim_df_csv: str,
    include_gin: bool,
    models_allowlist: frozenset[str] | None,
) -> tuple[list[tuple[str, str]], list[dict]]:
    ordered: list[tuple[str, str]] = []
    pending: list[dict] = []
    stem_suffix = ""
    for root, _, filenames in os.walk(in_dir):
        if _skip_collect_root(root, include_gin, models_allowlist):
            continue
        result_csv = form_result_csv_name(pos_bn, rank_method, stem_suffix)
        result_csv_fp = join(root, result_csv)
        if os.path.exists(result_csv_fp):
            ordered.append((stem_suffix, result_csv_fp))
            continue
        mode = None
        extra: dict = {}
        if sim_df_csv in filenames:
            mode = "sim"
        elif ds_pkl_fn in filenames:
            mode = "pkl"
            extra["pkl_fp"] = join(root, ds_pkl_fn)
        if mode is None:
            continue
        payload = {
            "root": root,
            "pos_pair_csv": pos_pair_csv,
            "rank_method": rank_method,
            "stem_suffix": stem_suffix,
            "result_fp": result_csv_fp,
            "mode": mode,
            **extra,
        }
        ordered.append((stem_suffix, result_csv_fp))
        pending.append(payload)
    return ordered, pending


def collect_for_one_task(
    pos_pair_csv: str,
    in_dir: str,
    target: str | None = None,
    jobs: int = 0,
    *,
    include_gin: bool = False,
    models_allowlist: frozenset[str] | None = None,
    summary_label: str | None = None,
) -> None:
    rank_method = "max"
    pos_bn = basename(pos_pair_csv)
    sim_df_csv = pos_bn[:-4] + "_sim.csv"
    eff = _effective_jobs(jobs)
    print(in_dir, flush=True)

    ds_pkl_fn = "testing_Dataset-1.pkl"
    match target:
        case "one":
            ds_pkl_fn = "testing_Dataset-1.pkl"
        case "two":
            ds_pkl_fn = "testing_Dataset-2.pkl"
        case "three":
            ds_pkl_fn = "testing_Dataset-3.pkl"
        case _:
            print("todo!!!!!!!!!!!!!!!!!!!!!!!!!!!11")

    pkl_variants = _pkl_variants_for_target(target)
    if not pkl_variants:
        result_csv = form_result_csv_name(pos_bn, rank_method)
        print(result_csv, sim_df_csv, flush=True)
        ordered, pending = _plan_legacy_jobs(
            pos_pair_csv,
            in_dir,
            ds_pkl_fn,
            rank_method,
            pos_bn,
            sim_df_csv,
            include_gin,
            models_allowlist,
        )
        _run_pending_parallel(pending, eff)
        paths = [fp for _s, fp in ordered if os.path.isfile(fp)]
        if paths:
            mrr_summary = pd.concat([pd.read_csv(p) for p in paths])
            summary_csv_fp = _summary_csv_fp(in_dir, result_csv, summary_label)
            if os.path.exists(summary_csv_fp):
                mrr_summary.to_csv(summary_csv_fp, mode="a", index=False, header=False)
            else:
                mrr_summary.to_csv(summary_csv_fp, mode="w", index=False, header=True)
        return

    ordered, pending = _plan_multivariant_jobs(
        pos_pair_csv,
        in_dir,
        pkl_variants,
        rank_method,
        pos_bn,
        sim_df_csv,
        include_gin,
        models_allowlist,
    )
    _run_pending_parallel(pending, eff)
    _write_summaries_from_ordered(
        ordered, in_dir, pos_bn, rank_method, pkl_variants,
        summary_label=summary_label,
    )


def collect_for_all_tasks(
    pair_dir: str,
    in_dir: str,
    target: str | None,
    jobs: int = 0,
    *,
    include_gin: bool = False,
    models_allowlist: frozenset[str] | None = None,
    summary_label: str | None = None,
) -> None:
    for root, _, filenames in os.walk(pair_dir):
        for fn in filenames:
            if fn.startswith("pos-") and fn.endswith(".csv"):
                collect_for_one_task(
                    join(root, fn),
                    in_dir,
                    target,
                    jobs=jobs,
                    include_gin=include_gin,
                    models_allowlist=models_allowlist,
                    summary_label=summary_label,
                )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Collect MRR/Recall CSVs from testing pkls / sim tables."
    )
    parser.add_argument(
        "pos_pair_csv_or_dir",
        help="pos-*.csv file or directory tree containing them",
    )
    parser.add_argument("target_dir", help="EXPs root (walked for last/ outputs)")
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Dataset key: one | two | three (enables val-best + ep19 + ep49 CSVs)",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=0,
        help="Parallel workers for heavy compute (default: CPU count). "
        "Use 1 for sequential. Each worker may load a full embedding pkl — set a smaller "
        "-j if you hit OOM.",
    )
    parser.add_argument(
        "--include-gin",
        action="store_true",
        help="Collect GIN runs (args.model==gin). Default: skip, same as run_pipeline.",
    )
    parser.add_argument(
        "--models",
        default=None,
        metavar="LIST",
        help="Comma/space-separated allowlist of config args.model values "
        "(e.g. sgformer,ggnn). Default: no extra filter.",
    )
    parser.add_argument(
        "--summary-label",
        default=None,
        metavar="NAME",
        help="Insert into aggregated summary filenames, e.g. Dataset-2 -> "
        "summary_Dataset-2_<task>_MRR_Recall_max.csv (default: summary_<task>_...).",
    )
    args = parser.parse_args(argv)

    pos_pair_csv_or_dir = args.pos_pair_csv_or_dir
    target_dir = args.target_dir
    target = args.target
    summary_label = (args.summary_label or "").strip() or None
    j = args.jobs
    ig = args.include_gin
    models_allowlist = _parse_models_allowlist(args.models)
    if models_allowlist:
        print(f"[D]: Only collecting repeats with args.model in {sorted(models_allowlist)}.", flush=True)
    if not ig:
        print(
            "[D]: Skipping collect for GIN repeats "
            "(use --include-gin to include).",
            flush=True,
        )

    if os.path.isdir(pos_pair_csv_or_dir):
        print(f"[D]: Collect results of all tasks in {pos_pair_csv_or_dir}. ", flush=True)
        collect_for_all_tasks(
            pos_pair_csv_or_dir,
            target_dir,
            target,
            jobs=j,
            include_gin=ig,
            models_allowlist=models_allowlist,
            summary_label=summary_label,
        )
    elif os.path.exists(pos_pair_csv_or_dir):
        print(f"[D]: Collect for the task {pos_pair_csv_or_dir}. ", flush=True)
        collect_for_one_task(
            pos_pair_csv_or_dir,
            target_dir,
            target,
            jobs=j,
            include_gin=ig,
            models_allowlist=models_allowlist,
            summary_label=summary_label,
        )
    else:
        print(f"Error: {pos_pair_csv_or_dir} does not exists. ")
        sys.exit(1)


if __name__ == "__main__":
    main()
