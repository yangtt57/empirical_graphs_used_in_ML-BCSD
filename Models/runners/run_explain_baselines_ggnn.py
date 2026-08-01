#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Run edge-ranking baselines for GGNN pair explanations.

The output pkl format intentionally mirrors ``model_explain`` results:
each item has ``original_similarity``, ``masks`` and ``threshold_stats``.
This allows ``Postprocess/2.summarize_results/collect_explain.py`` to
summarize SimGE and all baselines with the same metric code.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODELS_DIR = Path(__file__).resolve().parents[1]
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

from config import expand_runtime_vars, load_config_from_json, set_logger_filehandler
from explain_utils import (
    SiameseModel,
    build_pruned_subgraph,
    node_only_inputs,
    process_graph,
)
from gnn_model import GNNModel, batch_to
from runtime_paths import RESULTS_ROOT


DEFAULT_CFG_DIR = MODELS_DIR / "cfgs/explain/ggnn"
DEFAULT_OUTPUT_ROOT = RESULTS_ROOT / "explain_ggnn_baselines"
DEFAULT_LOG_DIR = RESULTS_ROOT / "explain_ggnn_baseline_logs"
METHODS = ("random", "gradient", "gnnexplainer")


def parse_methods(value: str) -> list[str]:
    methods = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [item for item in methods if item not in METHODS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown methods {unknown}; choices: {','.join(METHODS)}")
    return methods


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run GGNN explanation baselines.")
    parser.add_argument("--cfg-dir", default=str(DEFAULT_CFG_DIR))
    parser.add_argument("--cfg", nargs="*", default=None)
    parser.add_argument("--methods", type=parse_methods,
                        default=list(METHODS))
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--gpus", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR))
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--random-runs", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--edge-size", type=float, default=0.01)
    parser.add_argument("--edge-ent", type=float, default=1.5)
    parser.add_argument("--node-prune-mode", choices=("keep_all", "drop_isolated"),
                        default="keep_all")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", action="store_true",
                        help=argparse.SUPPRESS)
    return parser.parse_args()


def load_json(path: Path):
    with path.open() as f:
        return expand_runtime_vars(json.load(f))


def explain_group(cfg: dict) -> str:
    groups = [k for k in cfg.keys() if k not in {"common", "explainer"}]
    if len(groups) != 1:
        raise ValueError(f"Expected one explain group, got {groups}")
    return groups[0]


def cfg_paths(args) -> list[Path]:
    if args.cfg:
        return [Path(p) for p in args.cfg]
    return sorted(Path(args.cfg_dir).glob("*.json"))


def cfg_output_dir(cfg: dict) -> Path:
    group = explain_group(cfg)
    return Path(cfg[group]["args"]["outputdir"])


def cfg_explain_data_path(cfg: dict) -> Path:
    group = explain_group(cfg)
    return Path(cfg[group]["args"]["explain_data_path"])


def method_output_path(args, cfg_path: Path, method: str) -> Path:
    return Path(args.output_root) / cfg_path.stem / f"baseline_{method}_summary.pkl"


def validate_job(cfg_path: Path):
    cfg = load_json(cfg_path)
    out_dir = cfg_output_dir(cfg)
    explain_path = cfg_explain_data_path(cfg)
    errors = []
    if not (out_dir / "config.json").exists():
        errors.append(f"missing saved config: {out_dir / 'config.json'}")
    if not explain_path.exists():
        errors.append(f"missing explain pkl: {explain_path}")
    if errors:
        raise FileNotFoundError(f"{cfg_path}: " + "; ".join(errors))
    return cfg


def build_worker_cmd(args, cfg_path: Path) -> list[str]:
    cmd = [
        sys.executable,
        Path(__file__).name,
        "--worker",
        "--cfg",
        str(cfg_path),
        "--methods",
        ",".join(args.methods),
        "--device",
        args.device,
        "--output-root",
        args.output_root,
        "--random-runs",
        str(args.random_runs),
        "--epochs",
        str(args.epochs),
        "--lr",
        str(args.lr),
        "--edge-size",
        str(args.edge_size),
        "--edge-ent",
        str(args.edge_ent),
        "--node-prune-mode",
        args.node_prune_mode,
    ]
    if args.max_pairs is not None:
        cmd.extend(["--max-pairs", str(args.max_pairs)])
    if args.skip_existing:
        cmd.append("--skip-existing")
    return cmd


def start_job(job, args, gpu_id):
    cfg_path = job["cfg_path"]
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{cfg_path.stem}.log"
    log_fh = log_path.open("w")
    env = os.environ.copy()
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    cmd = build_worker_cmd(args, cfg_path)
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


def run_scheduler(args):
    if args.parallel < 1:
        raise ValueError("--parallel must be >= 1")
    gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if gpu_ids:
        args.parallel = min(args.parallel, len(gpu_ids))

    jobs = []
    for cfg_path in cfg_paths(args):
        validate_job(cfg_path)
        if args.skip_existing:
            outputs = [method_output_path(args, cfg_path, m)
                       for m in args.methods]
            if all(p.exists() for p in outputs):
                print(f"[D] skip existing {cfg_path.name}", flush=True)
                continue
        jobs.append({"cfg_path": cfg_path})

    if not jobs:
        print("[D] no jobs to run", flush=True)
        return

    for job in jobs:
        print(f"[D] job {job['cfg_path']}", flush=True)
    if args.dry_run:
        return

    running = []
    next_job = 0
    failures = []
    while next_job < len(jobs) or running:
        while next_job < len(jobs) and len(running) < args.parallel:
            gpu_id = gpu_ids[len(running) % len(gpu_ids)] if gpu_ids else None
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
                print(f"[E] failed {name} rc={rc} log={item['log_path']}",
                      flush=True)
                failures.append(item)
        running = still_running

    if failures:
        raise SystemExit(1)


def infer_feature_type(graph_pair) -> str:
    for key in graph_pair[0].keys():
        if key == "opc" or "opc" in key:
            return key
    return "features"


def cosine_similarity(z_a, z_b):
    z_a = F.normalize(z_a, p=2, dim=-1)
    z_b = F.normalize(z_b, p=2, dim=-1)
    return (z_a * z_b).sum(dim=-1)


def graph_inputs(graph, feature_type, device):
    return batch_to(process_graph([graph["graph"]], [graph[feature_type]]),
                    device)


def edge_count(inputs) -> int:
    return int(inputs[1].shape[1])


def evaluate_with_scores(model, device, in1, in2, score_a, score_b,
                         original_sim, keep_ratios,
                         node_prune_mode="keep_all"):
    score_a = score_a.detach().to(device)
    score_b = score_b.detach().to(device)
    num_edges_a = edge_count(in1)
    num_edges_b = edge_count(in2)
    num_nodes_a = int(in1[0].shape[0])
    num_nodes_b = int(in2[0].shape[0])
    threshold_stats = {}

    for ratio in keep_ratios:
        threshold_key = f"{ratio:.2f}"
        num_keep_a = int(num_edges_a * ratio)
        num_keep_b = int(num_edges_b * ratio)

        mask_a = torch.zeros(num_edges_a, dtype=torch.bool, device=device)
        mask_b = torch.zeros(num_edges_b, dtype=torch.bool, device=device)
        if num_keep_a > 0:
            top_a = torch.topk(score_a, num_keep_a, largest=True).indices
            mask_a[top_a] = True
        if num_keep_b > 0:
            top_b = torch.topk(score_b, num_keep_b, largest=True).indices
            mask_b[top_b] = True

        in1_sub = build_pruned_subgraph(in1, mask_a, node_prune_mode)
        in2_sub = build_pruned_subgraph(in2, mask_b, node_prune_mode)

        num_sub_edges_a = int(mask_a.sum().item())
        num_sub_edges_b = int(mask_b.sum().item())
        num_sub_nodes_a = int(in1_sub[0].shape[0])
        num_sub_nodes_b = int(in2_sub[0].shape[0])
        if ratio == 0.0:
            with torch.no_grad():
                z_a_sub, z_b_sub = model(
                    *node_only_inputs(in1), *node_only_inputs(in2))
                subgraph_sim = float(cosine_similarity(
                    z_a_sub, z_b_sub).item())
        elif num_sub_edges_a == 0 or num_sub_edges_b == 0:
            subgraph_sim = 0.0
        else:
            with torch.no_grad():
                z_a_sub, z_b_sub = model(*in1_sub, *in2_sub)
                subgraph_sim = float(cosine_similarity(
                    z_a_sub, z_b_sub).item())

        threshold_stats[threshold_key] = {
            "keep_ratio": float(ratio),
            "edge_percent_a": (num_sub_edges_a / num_edges_a)
            if num_edges_a else 0.0,
            "edge_percent_b": (num_sub_edges_b / num_edges_b)
            if num_edges_b else 0.0,
            "node_percent_a": (num_sub_nodes_a / num_nodes_a)
            if num_nodes_a else 0.0,
            "node_percent_b": (num_sub_nodes_b / num_nodes_b)
            if num_nodes_b else 0.0,
            "subgraph_similarity": subgraph_sim,
            "decline": float(original_sim - subgraph_sim),
            "num_sub_nodes_a": num_sub_nodes_a,
            "num_sub_nodes_b": num_sub_nodes_b,
            "num_sub_edges_a": num_sub_edges_a,
            "num_sub_edges_b": num_sub_edges_b,
        }
    return threshold_stats


def merge_random_stats(stats_runs: list[dict]) -> dict:
    merged = {}
    for key in stats_runs[0].keys():
        rows = [stats[key] for stats in stats_runs]
        out = dict(rows[0])
        for field in ("subgraph_similarity", "decline"):
            out[field] = float(np.mean([row[field] for row in rows]))
        out["random_runs"] = len(rows)
        merged[key] = out
    return merged


def random_scores(num_edges: int, device):
    return torch.rand(num_edges, device=device)


def single_graph_saliency_scores(pair_model, in_x):
    pair_model.zero_grad(set_to_none=True)
    edge_weight = torch.ones(
        edge_count(in_x), device=in_x[0].device, requires_grad=True)
    z = pair_model.model(*in_x, edge_weight=edge_weight)
    target = z.pow(2).sum()
    target.backward()
    score = edge_weight.grad.abs().detach()
    pair_model.zero_grad(set_to_none=True)
    return score


def gradient_scores(pair_model, in1, in2):
    score_a = single_graph_saliency_scores(pair_model, in1)
    score_b = single_graph_saliency_scores(pair_model, in2)
    return score_a, score_b


class GraphEmbeddingModel(nn.Module):
    """Single-graph regression wrapper for PyG GNNExplainer.

    This follows the standard graph-level GNNExplainer setting: explain one
    graph by preserving that graph's own encoder output. Pair information is
    only used later by the shared top-k retention evaluator.
    """

    def __init__(self, pair_model):
        super().__init__()
        self.base_model = pair_model.model

    def forward(self, x, edge_index, edge_feat, graph_idx, batch_size):
        return self.base_model(x, edge_index, edge_feat, graph_idx, batch_size)


def pyg_gnnexplainer_graph_regression(pair_model, explain_inputs, epochs, lr,
                                      edge_size, edge_ent):
    from torch_geometric.explain import Explainer, GNNExplainer
    from torch_geometric.explain.algorithm.utils import clear_masks

    with torch.no_grad():
        target = pair_model.model(*explain_inputs).detach()
    wrapper = GraphEmbeddingModel(pair_model)
    wrapper.eval()
    explainer = Explainer(
        model=wrapper,
        algorithm=GNNExplainer(
            epochs=epochs,
            lr=lr,
            edge_size=edge_size,
            edge_ent=edge_ent,
        ),
        explanation_type="phenomenon",
        model_config={
            "mode": "regression",
            "task_level": "graph",
            "return_type": "raw",
        },
        node_mask_type=None,
        edge_mask_type="object",
    )
    try:
        explanation = explainer(
            explain_inputs[0],
            explain_inputs[1],
            target=target,
            edge_feat=explain_inputs[2],
            graph_idx=explain_inputs[3],
            batch_size=explain_inputs[4],
        )
        return explanation.edge_mask.detach()
    finally:
        clear_masks(wrapper)


def manual_gnnexplainer_graph_regression(pair_model, explain_inputs, epochs, lr,
                                         edge_size, edge_ent):
    """Graph-level GNNExplainer objective without PyG explain hooks.

    Some local models, notably Structure2Vec, add self-loops inside their
    message-passing layer. PyG's automatic edge-mask hook then sees a different
    edge count than the input graph and raises an assertion. Optimizing the
    model's explicit ``edge_weight`` argument keeps the mask aligned to the
    original input edges and works for all backbones used here.
    """
    with torch.no_grad():
        target = pair_model.model(*explain_inputs).detach()

    num_edges = edge_count(explain_inputs)
    device = explain_inputs[0].device
    mask_logits = nn.Parameter(torch.randn(num_edges, device=device) * 0.1)
    optimizer = torch.optim.Adam([mask_logits], lr=lr)

    for _ in range(epochs):
        optimizer.zero_grad()
        edge_mask = torch.sigmoid(mask_logits)
        pred = pair_model.model(*explain_inputs, edge_weight=edge_mask)
        loss = F.mse_loss(pred, target)
        if edge_size:
            loss = loss + edge_size * edge_mask.mean()
        if edge_ent:
            ent = -edge_mask * torch.log(edge_mask + 1e-10) - (
                1 - edge_mask) * torch.log(1 - edge_mask + 1e-10)
            loss = loss + edge_ent * ent.mean()
        loss.backward()
        optimizer.step()

    return torch.sigmoid(mask_logits).detach()


def gnnexplainer_scores(pair_model, in1, in2, original_sim, args):
    try:
        score_a = pyg_gnnexplainer_graph_regression(
            pair_model, in1, args.epochs, args.lr, args.edge_size,
            args.edge_ent)
        score_b = pyg_gnnexplainer_graph_regression(
            pair_model, in2, args.epochs, args.lr, args.edge_size,
            args.edge_ent)
    except (AssertionError, ValueError):
        score_a = manual_gnnexplainer_graph_regression(
            pair_model, in1, args.epochs, args.lr, args.edge_size,
            args.edge_ent)
        score_b = manual_gnnexplainer_graph_regression(
            pair_model, in2, args.epochs, args.lr, args.edge_size,
            args.edge_ent)
    return score_a, score_b


def run_one_method(method, pair_model, device, pairs, feature_type, args,
                   out_path: Path, log):
    keep_ratios = [i / 100.0 for i in range(100, -1, -1)]
    results = []
    pair_model.eval()

    for idx, (graph1, graph2) in enumerate(pairs):
        if (idx + 1) % 10 == 0 or idx == 0:
            log.info("%s pair %d/%d", method, idx + 1, len(pairs))

        in1 = graph_inputs(graph1, feature_type, device)
        in2 = graph_inputs(graph2, feature_type, device)
        num_edges_a = edge_count(in1)
        num_edges_b = edge_count(in2)
        if num_edges_a == 0 or num_edges_b == 0:
            log.warning("Skipping pair %d: empty edge set", idx)
            continue

        with torch.no_grad():
            z_a, z_b = pair_model(*in1, *in2)
            original_sim = float(cosine_similarity(z_a, z_b).item())

        if method == "random":
            stats_runs = []
            masks_a = []
            masks_b = []
            for _ in range(args.random_runs):
                score_a = random_scores(num_edges_a, device)
                score_b = random_scores(num_edges_b, device)
                masks_a.append(score_a.detach().cpu())
                masks_b.append(score_b.detach().cpu())
                stats_runs.append(evaluate_with_scores(
                    pair_model, device, in1, in2, score_a, score_b,
                    original_sim, keep_ratios, args.node_prune_mode))
            threshold_stats = merge_random_stats(stats_runs)
            mask_a = torch.stack(masks_a).mean(dim=0)
            mask_b = torch.stack(masks_b).mean(dim=0)
        elif method == "gradient":
            score_a, score_b = gradient_scores(pair_model, in1, in2)
            threshold_stats = evaluate_with_scores(
                pair_model, device, in1, in2, score_a, score_b,
                original_sim, keep_ratios, args.node_prune_mode)
            mask_a, mask_b = score_a.detach().cpu(), score_b.detach().cpu()
        elif method == "gnnexplainer":
            score_a, score_b = gnnexplainer_scores(
                pair_model, in1, in2, original_sim, args)
            threshold_stats = evaluate_with_scores(
                pair_model, device, in1, in2, score_a, score_b,
                original_sim, keep_ratios, args.node_prune_mode)
            mask_a, mask_b = score_a.detach().cpu(), score_b.detach().cpu()
        else:
            raise ValueError(method)

        results.append({
            "pair_id": idx,
            "graph_a": graph1,
            "graph_b": graph2,
            "original_similarity": original_sim,
            "baseline_method": method,
            "threshold_stats": threshold_stats,
            "baseline_config": {
                "method": method,
                "random_runs": args.random_runs if method == "random" else None,
                "epochs": args.epochs if method == "gnnexplainer" else None,
                "lr": args.lr if method == "gnnexplainer" else None,
                "edge_size": args.edge_size if method == "gnnexplainer" else None,
                "edge_ent": args.edge_ent if method == "gnnexplainer" else None,
                "node_prune_mode": args.node_prune_mode,
            },
            "masks": {
                "mask_a": mask_a,
                "mask_b": mask_b,
            },
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(results, f)
    log.info("Saved %s results to %s", method, out_path)


def load_model_and_pairs(cfg_path: Path, args):
    cfg = load_json(cfg_path)
    run_output = cfg_output_dir(cfg)
    explain_path = cfg_explain_data_path(cfg)
    config = load_config_from_json(run_output)
    config["outputdir"] = str(run_output)
    config["checkpoint_dir"] = str(run_output)
    config["device"] = args.device
    config["explaining"] = {
        "outputdir": str(Path(args.output_root) / cfg_path.stem),
        "explain_data_path": str(explain_path),
    }

    gnn = GNNModel(config)
    gnn._model_initialize()
    gnn.restore_model()
    pair_model = SiameseModel(gnn._model).to(gnn._device)
    pair_model.eval()

    with explain_path.open("rb") as f:
        pairs = pickle.load(f)
    if args.max_pairs is not None:
        pairs = pairs[:args.max_pairs]
    feature_type = infer_feature_type(pairs[0])
    return gnn._device, pair_model, pairs, feature_type


def run_worker(args):
    if not args.cfg or len(args.cfg) != 1:
        raise ValueError("--worker expects exactly one --cfg")
    cfg_path = Path(args.cfg[0])
    cfg = validate_job(cfg_path)
    out_dir = Path(args.output_root) / cfg_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    log, _fh = set_logger_filehandler("gnn", False, out_dir, "baseline")
    log.info("Running baselines for %s", cfg_path)
    log.info("Methods: %s", ",".join(args.methods))

    device, pair_model, pairs, feature_type = load_model_and_pairs(
        cfg_path, args)
    log.info("Loaded %d graph pairs, feature_type=%s, device=%s",
             len(pairs), feature_type, device)

    for method in args.methods:
        out_path = method_output_path(args, cfg_path, method)
        if args.skip_existing and out_path.exists():
            log.info("Skip existing %s", out_path)
            continue
        run_one_method(method, pair_model, device, pairs, feature_type, args,
                       out_path, log)


def main():
    args = parse_args()
    if args.worker:
        run_worker(args)
    else:
        run_scheduler(args)


if __name__ == "__main__":
    main()
