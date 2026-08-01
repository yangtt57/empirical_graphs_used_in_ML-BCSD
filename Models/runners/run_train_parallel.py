#!/usr/bin/env python3
"""Run training configs in parallel on GPUs or CPUs.

The training entry point in main.py runs one config process on one device.
This launcher keeps a small process pool and assigns each config to an
available GPU via CUDA_VISIBLE_DEVICES, or launches a bounded number of
CPU workers when --device cpu is selected.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

MODELS_DIR = Path(__file__).resolve().parents[1]
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

from runtime_paths import DATA_ROOT, RESULTS_ROOT


RESERVED_TOP_LEVEL_KEYS = {"common", "explainer"}


@dataclass(frozen=True)
class TrainJob:
    cfg_path: Path
    desc: str
    output_dir: Path
    output_base: str
    log_path: Path


@dataclass
class RunningJob:
    job: TrainJob
    gpu: str
    proc: subprocess.Popen
    started_at: float
    log_file: object


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch training configs in parallel on GPUs or CPUs."
    )
    parser.add_argument(
        "--configs-dir",
        default="cfgs/train/ggnn",
        help="Config directory, relative to Models/ unless absolute.",
    )
    parser.add_argument(
        "--config",
        action="append",
        default=None,
        help="Run only this config file. Can be passed multiple times.",
    )
    parser.add_argument(
        "--gpus",
        default="0,1,2,3",
        help="Comma-separated physical GPU ids to use, default: 0,1,2,3.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device passed to main.py. Use cpu to launch a CPU worker pool.",
    )
    parser.add_argument(
        "--jobs-per-gpu",
        type=int,
        default=1,
        help="Concurrent processes per GPU. Keep this at 1 unless memory allows more.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Concurrent CPU workers when --device cpu is used.",
    )
    parser.add_argument(
        "--dataset",
        default="one",
        choices=["one", "two", "three"],
        help="Dataset argument passed to main.py, default: one.",
    )
    parser.add_argument(
        "--inputdir",
        default=str(DATA_ROOT / "DBs/Dataset-1_common_pkl_filtered"),
        help="Input DB directory passed to main.py.",
    )
    parser.add_argument(
        "--output-root",
        default=str(RESULTS_ROOT / "EXPs"),
        help=(
            "Output root used as main.py -o base; defaults below "
            "MLBCSD_RESULTS_ROOT."
        ),
    )
    parser.add_argument(
        "--resume-output-dir",
        default=None,
        help=(
            "Resume a previously started run in this exact output directory. "
            "Example: Outputs/EXPs/foo/Output-bar--0423_020017 . "
            "When set, completed repeat subdirs are skipped and interrupted ones "
            "resume from the latest checkpoint."
        ),
    )
    parser.add_argument(
        "--folder-template",
        default="{desc_no_model}",
        help=(
            "Folder name under output-root. Available fields: desc, desc_no_model, "
            "config_stem. Default removes a trailing '-ggnn'."
        ),
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used to run main.py.",
    )
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Extra argument passed through to main.py. Repeat for multiple args.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands without starting training.",
    )
    return parser.parse_args()


def models_dir() -> Path:
    return MODELS_DIR


def repo_root() -> Path:
    return models_dir().parent


def resolve_from_models(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    cwd_path = Path.cwd() / path
    if cwd_path.exists():
        return cwd_path
    return models_dir() / path


def experiment_descriptions(cfg_path: Path) -> list[str]:
    with cfg_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    descs = [key for key in data.keys() if key not in RESERVED_TOP_LEVEL_KEYS]
    if not descs:
        raise ValueError(f"No experiment entries found in {cfg_path}")
    return descs


def desc_no_model(desc: str) -> str:
    suffix = "-ggnn"
    if desc.endswith(suffix):
        return desc[: -len(suffix)]
    return desc


def output_folder_name(template: str, cfg_path: Path, descs: list[str]) -> str:
    if len(descs) == 1:
        desc = descs[0]
    else:
        desc = cfg_path.stem
    return template.format(
        desc=desc,
        desc_no_model=desc_no_model(desc),
        config_stem=cfg_path.stem,
    )


def relative_to_models(path: Path) -> str:
    return os.path.relpath(path.resolve(), models_dir())


def output_arg_for_main(path: Path) -> str:
    """Return the -o value expected by main.py.

    main.py calls generate_output_dir(), which prepends "../" to the -o base
    when the base is repo-relative (e.g. Outputs/EXPs/foo). For outputs on
    another filesystem, fall back to a path relative to Models/.
    """
    path = path.resolve()
    try:
        rel = path.relative_to(repo_root())
        return rel.as_posix()
    except ValueError:
        return relative_to_models(path)


def iter_config_paths(args: argparse.Namespace) -> Iterable[Path]:
    if args.config:
        for item in args.config:
            path = Path(item)
            if not path.is_absolute():
                path = resolve_from_models(item)
            yield path
        return

    configs_dir = resolve_from_models(args.configs_dir)
    yield from sorted(configs_dir.glob("*.json"))


def build_jobs(args: argparse.Namespace) -> list[TrainJob]:
    root = repo_root()
    cfg_paths = list(iter_config_paths(args))
    if args.resume_output_dir is not None and len(cfg_paths) != 1:
        raise ValueError("--resume-output-dir requires exactly one config file.")

    output_root = root / args.output_root
    jobs: list[TrainJob] = []
    for cfg_path in cfg_paths:
        if not cfg_path.exists():
            raise FileNotFoundError(cfg_path)
        descs = experiment_descriptions(cfg_path)
        if args.resume_output_dir is not None:
            output_dir = resolve_from_models(args.resume_output_dir)
            log_dir = output_dir.parent / "_launcher_logs"
        else:
            output_root.mkdir(parents=True, exist_ok=True)
            folder = output_folder_name(args.folder_template, cfg_path, descs)
            output_dir = output_root / folder
            log_dir = output_root / "_launcher_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{cfg_path.stem}.log"
        jobs.append(
            TrainJob(
                cfg_path=cfg_path,
                desc=",".join(descs),
                output_dir=output_dir,
                output_base=(
                    relative_to_models(output_dir)
                    if args.resume_output_dir is not None
                    else output_arg_for_main(output_dir)
                ),
                log_path=log_path,
            )
        )
    return jobs


def build_command(args: argparse.Namespace, job: TrainJob) -> list[str]:
    cmd = [
        args.python,
        str(MODELS_DIR / "main.py"),
        "--train",
        "--dataset",
        args.dataset,
        "--cfg",
        relative_to_models(job.cfg_path),
        "--inputdir",
        args.inputdir,
        "--device",
        args.device,
        "-o",
        job.output_base,
    ]
    if args.resume_output_dir is not None:
        cmd.append("--resume")
    cmd.extend(args.extra_arg)
    return cmd


def terminate_running(running: list[RunningJob]) -> None:
    for item in running:
        if item.proc.poll() is None:
            item.proc.terminate()
    deadline = time.time() + 30
    for item in running:
        if item.proc.poll() is None:
            timeout = max(0.0, deadline - time.time())
            try:
                item.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                item.proc.kill()
    for item in running:
        item.log_file.close()


def main() -> int:
    args = parse_args()
    if args.device == "cuda":
        gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
        if not gpus:
            raise SystemExit("No GPU ids provided.")
        if args.jobs_per_gpu < 1:
            raise SystemExit("--jobs-per-gpu must be >= 1.")
        slots = [gpu for gpu in gpus for _ in range(args.jobs_per_gpu)]
        slot_label = "GPU"
    else:
        if args.workers is None:
            raise SystemExit("--workers is required when --device cpu is used.")
        if args.workers < 1:
            raise SystemExit("--workers must be >= 1.")
        slots = [f"cpu-{idx + 1}" for idx in range(args.workers)]
        slot_label = "CPU worker"

    jobs = build_jobs(args)
    if not jobs:
        raise SystemExit("No config files found.")
    pending = list(jobs)
    running: list[RunningJob] = []
    failed: list[tuple[TrainJob, int]] = []

    print(
        f"Prepared {len(jobs)} jobs for {len(slots)} {slot_label} slots: "
        f"{', '.join(slots)}"
    )
    for job in jobs:
        cmd = " ".join(build_command(args, job))
        print(f"[plan] {job.cfg_path.name} ({job.desc}) -> {job.output_base}")
        print(f"       log: {job.log_path}")
        if args.device == "cuda":
            print(f"       cmd: CUDA_VISIBLE_DEVICES=<gpu> {cmd}")
        else:
            print(f"       cmd: {cmd}")
    if args.dry_run:
        return 0

    interrupted = False

    def handle_signal(signum, _frame):
        nonlocal interrupted
        interrupted = True
        print(f"Received signal {signum}; terminating running jobs...")

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    try:
        while pending or running:
            if interrupted:
                terminate_running(running)
                return 130

            busy_gpus = [item.gpu for item in running]
            free_slots = [gpu for gpu in slots if busy_gpus.count(gpu) < slots.count(gpu)]
            while pending and free_slots:
                gpu = free_slots.pop(0)
                job = pending.pop(0)
                log_file = job.log_path.open("w", encoding="utf-8")
                env = os.environ.copy()
                if args.device == "cuda":
                    env["CUDA_VISIBLE_DEVICES"] = gpu
                else:
                    env.pop("CUDA_VISIBLE_DEVICES", None)
                env.setdefault("PYTHONUNBUFFERED", "1")
                cmd = build_command(args, job)
                print(f"[start] slot={gpu} cfg={job.cfg_path.name} log={job.log_path}")
                proc = subprocess.Popen(
                    cmd,
                    cwd=models_dir(),
                    env=env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                running.append(
                    RunningJob(
                        job=job,
                        gpu=gpu,
                        proc=proc,
                        started_at=time.time(),
                        log_file=log_file,
                    )
                )

            time.sleep(5)

            still_running: list[RunningJob] = []
            for item in running:
                rc = item.proc.poll()
                if rc is None:
                    still_running.append(item)
                    continue
                item.log_file.close()
                elapsed = time.time() - item.started_at
                status = "done" if rc == 0 else f"failed rc={rc}"
                print(
                    f"[{status}] slot={item.gpu} cfg={item.job.cfg_path.name} "
                    f"elapsed={elapsed / 60:.1f}m log={item.job.log_path}"
                )
                if rc != 0:
                    failed.append((item.job, rc))
            running = still_running
    finally:
        for item in running:
            item.log_file.close()

    if failed:
        print("Failed jobs:")
        for job, rc in failed:
            print(f"  rc={rc} cfg={job.cfg_path} log={job.log_path}")
        return 1
    print("All training jobs completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
