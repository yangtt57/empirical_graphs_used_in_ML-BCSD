#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Run GGNN explanation configs in parallel."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[1]
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

from runtime_paths import DATA_ROOT, RESULTS_ROOT, expand_runtime_vars


DEFAULT_CFG_DIR = MODELS_DIR / "cfgs/explain/ggnn"
DEFAULT_LOG_DIR = RESULTS_ROOT / "explain_ggnn_logs"


def parse_args():
    parser = argparse.ArgumentParser(description="Run GGNN explain configs.")
    parser.add_argument("--cfg-dir", default=str(DEFAULT_CFG_DIR))
    parser.add_argument("--cfg", nargs="*", default=None, help="Specific config files.")
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--gpus", default="", help="Comma-separated GPU ids, e.g. 0,1.")
    parser.add_argument("--jobs-per-gpu", type=int, default=1,
                        help="Maximum concurrent jobs assigned to each listed GPU.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--inputdir", default=str(DATA_ROOT / "DBs"))
    parser.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR))
    parser.add_argument(
        "--explain-output-root",
        default=None,
        help="Optional root for explanation outputs; each config uses root/<cfg-stem>/.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--allow-missing-pkl", action="store_true")
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--train-ratios", default=None,
                        help="Comma-separated train keep ratios, e.g. 0.5 or 0.3,0.7.")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--edge-size", type=float, default=None)
    parser.add_argument("--edge-ent", type=float, default=None)
    parser.add_argument("--embed-loss-weight", type=float, default=None)
    parser.add_argument("--strategy", choices=("ste_keep_all", "cem_drop_isolated", "node_aware_ste_drop_isolated"),
                        default=None)
    parser.add_argument("--node-prune-mode", choices=("keep_all", "drop_isolated"),
                        default=None)
    parser.add_argument("--cem-samples", type=int, default=None)
    parser.add_argument("--cem-elite-frac", type=float, default=None)
    parser.add_argument("--cem-alpha", type=float, default=None)
    parser.add_argument("--cem-noise-scale", type=float, default=None)
    return parser.parse_args()


def load_cfg(path):
    with open(path) as f:
        return expand_runtime_vars(json.load(f))


def explain_group(cfg):
    groups = [k for k in cfg.keys() if k not in {"common", "explainer"}]
    if len(groups) != 1:
        raise ValueError(f"Expected one explain group, got {groups}")
    return groups[0]


def cfg_paths(args):
    if args.cfg:
        paths = [Path(p) for p in args.cfg]
    else:
        paths = sorted(Path(args.cfg_dir).glob("*.json"))
    return paths


def explain_data_path(cfg):
    group = explain_group(cfg)
    return Path(cfg[group]["args"]["explain_data_path"])


def output_dir(cfg):
    group = explain_group(cfg)
    return Path(cfg[group]["args"]["outputdir"])


def explanation_summary_path(cfg_path, cfg, args):
    if args.explain_output_root is not None:
        return (
            Path(args.explain_output_root)
            / cfg_path.stem
            / "explanations"
            / "explanation_summary.pkl"
        )
    out_dir = str(output_dir(cfg)).replace("/0/", "/")
    if out_dir.endswith("/0"):
        out_dir = out_dir[:-2]
    return Path(out_dir) / "explanations" / "explanation_summary.pkl"


def build_cmd(cfg_path, args):
    cfg = load_cfg(cfg_path)
    cmd = [
        sys.executable,
        str(MODELS_DIR / "main.py"),
        "--explain",
        "--dataset",
        "one",
        "--cfg",
        str(cfg_path),
        "--inputdir",
        args.inputdir,
        "--device",
        args.device,
        "-o",
        str(output_dir(cfg)),
    ]
    if args.max_pairs is not None:
        cmd.extend(["--explainer_max_pairs", str(args.max_pairs)])
    if args.explain_output_root is not None:
        explain_outputdir = Path(args.explain_output_root) / cfg_path.stem
        cmd.extend(["--explain_outputdir", str(explain_outputdir)])
    if args.batch_size is not None:
        cmd.extend(["--explainer_batch_size", str(args.batch_size)])
    if args.epochs is not None:
        cmd.extend(["--explainer_epochs", str(args.epochs)])
    if args.train_ratios is not None:
        cmd.extend(["--explainer_train_ratios", args.train_ratios])
    if args.lr is not None:
        cmd.extend(["--explainer_lr", str(args.lr)])
    if args.edge_size is not None:
        cmd.extend(["--explainer_edge_size", str(args.edge_size)])
    if args.edge_ent is not None:
        cmd.extend(["--explainer_edge_ent", str(args.edge_ent)])
    if args.embed_loss_weight is not None:
        cmd.extend(["--explainer_embed_loss_weight", str(args.embed_loss_weight)])
    if args.strategy is not None:
        cmd.extend(["--explainer_strategy", args.strategy])
    if args.node_prune_mode is not None:
        cmd.extend(["--explainer_node_prune_mode", args.node_prune_mode])
    if args.cem_samples is not None:
        cmd.extend(["--explainer_cem_samples", str(args.cem_samples)])
    if args.cem_elite_frac is not None:
        cmd.extend(["--explainer_cem_elite_frac", str(args.cem_elite_frac)])
    if args.cem_alpha is not None:
        cmd.extend(["--explainer_cem_alpha", str(args.cem_alpha)])
    if args.cem_noise_scale is not None:
        cmd.extend(["--explainer_cem_noise_scale", str(args.cem_noise_scale)])
    return cmd


def validate_job(cfg_path, args):
    cfg = load_cfg(cfg_path)
    pkl_path = explain_data_path(cfg)
    outdir = output_dir(cfg)
    saved_cfg = outdir / "config.json"

    errors = []
    if not pkl_path.exists():
        message = f"missing explain pkl: {pkl_path}"
        if args.allow_missing_pkl:
            print(f"[W] {cfg_path}: {message}", flush=True)
        else:
            errors.append(message)
    if not saved_cfg.exists():
        errors.append(f"missing saved run config: {saved_cfg}")

    if errors:
        raise FileNotFoundError(f"{cfg_path}: " + "; ".join(errors))
    return cfg


def start_job(job, args, gpu_id):
    cfg_path = job["cfg_path"]
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{cfg_path.stem}.log"
    log_fh = open(log_path, "w")
    env = os.environ.copy()
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    cmd = build_cmd(cfg_path, args)
    print(f"[D] start {cfg_path.name} gpu={gpu_id} log={log_path}", flush=True)
    print("[D] cmd:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=MODELS_DIR,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        env=env,
        text=True,
    )
    return {"proc": proc, "log_fh": log_fh, "job": job, "log_path": log_path}


def main():
    args = parse_args()
    if args.parallel < 1:
        raise ValueError("--parallel must be >= 1")
    if args.jobs_per_gpu < 1:
        raise ValueError("--jobs-per-gpu must be >= 1")
    gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if gpu_ids:
        args.parallel = min(args.parallel, len(gpu_ids) * args.jobs_per_gpu)

    jobs = []
    for cfg_path in cfg_paths(args):
        cfg = validate_job(cfg_path, args)
        summary_path = explanation_summary_path(cfg_path, cfg, args)
        if args.skip_existing and summary_path.exists():
            print(f"[D] skip existing {cfg_path.name}: {summary_path}", flush=True)
            continue
        jobs.append({"cfg_path": cfg_path, "summary_path": summary_path})

    if not jobs:
        print("[D] no jobs to run", flush=True)
        return

    for job in jobs:
        print(f"[D] job {job['cfg_path']} -> {job['summary_path']}", flush=True)
    if args.dry_run:
        return

    running = []
    next_job = 0
    failures = []
    gpu_cursor = 0
    while next_job < len(jobs) or running:
        while next_job < len(jobs) and len(running) < args.parallel:
            if gpu_ids:
                gpu_id = gpu_ids[gpu_cursor % len(gpu_ids)]
                gpu_cursor += 1
            else:
                gpu_id = None
            running.append(start_job(jobs[next_job], args, gpu_id))
            next_job += 1

        time.sleep(5)
        still_running = []
        for item in running:
            rc = item["proc"].poll()
            if rc is None:
                still_running.append(item)
                continue
            item["log_fh"].close()
            name = item["job"]["cfg_path"].name
            if rc == 0:
                print(f"[D] done {name}", flush=True)
            else:
                print(f"[E] failed {name} rc={rc} log={item['log_path']}", flush=True)
                failures.append(item)
        running = still_running

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
