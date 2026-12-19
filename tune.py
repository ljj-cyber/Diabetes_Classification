"""Run a JSON grid, one independent training process per assigned device."""

import argparse
import itertools
import json
import os
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from config import Config, read_json, write_json
from report import summarize

ROOT = Path(__file__).resolve().parent


def expand(path, overrides):
    spec = read_json(path)
    extra = set(spec) - {"base", "prefix", "fixed", "grid", "exclude"}
    if extra:
        raise ValueError(f"Unknown grid options: {extra}")
    base = read_json(path.parent / spec["base"]) if "base" in spec else {}
    grid = spec["grid"]
    if not grid or any(not isinstance(v, list) or not v for v in grid.values()):
        raise ValueError("grid must contain nonempty lists")
    if set(grid) & (set(overrides) | {"metric", "split_file", "fold"}):
        raise ValueError("Keep the metric and split fixed. Do not override an axis of the grid.")
    excluded = spec.get("exclude", [])
    if any(not rule or not set(rule) <= set(grid) for rule in excluded):
        raise ValueError("exclude must match axes of the grid")
    prefix = spec.get("prefix", path.stem)
    if not prefix or Path(prefix).name != prefix or prefix in {".", ".."}:
        raise ValueError("Invalid experiment prefix")
    jobs = {}
    for values in itertools.product(*grid.values()):
        axes = dict(zip(grid, values))
        if any(rule.items() <= axes.items() for rule in excluded):
            continue
        cfg = Config(**{**base, **spec.get("fixed", {}), **axes, **overrides})
        if cfg.fold is not None:
            raise ValueError("Sweeps use train/tune only. Remove fold from the configuration.")
        if cfg in jobs.values():
            raise ValueError(f"Duplicate trial: {axes}")
        jobs[f"{prefix}-{len(jobs) + 1:02d}"] = cfg
    if not jobs:
        raise ValueError("No trials after exclusions")
    return jobs


def parse_overrides(items):
    result = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Expected key=value, got {item}")
        try:
            result[name] = json.loads(value)
        except json.JSONDecodeError:
            result[name] = value
    return result


def execute(jobs, root, devices, resume):
    import fcntl

    plan = {name: cfg.to_dict() for name, cfg in jobs.items()}
    if not resume:
        root.mkdir(parents=True, exist_ok=False)
    with (root / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            if read_json(root / "plan.json") != plan:
                raise ValueError("The grid changed. Use a new output directory.")
        else:
            write_json(root / "plan.json", plan)
        schedule(plan, root, devices, resume)


def schedule(plan, root, devices, resume):
    pending = queue.Queue()
    for name in plan:
        run = root / name
        if resume and (run / "summary.json").exists() and (run / "best.pt").exists():
            if read_json(run / "config.json") != plan[name]:
                raise ValueError(f"{name} configuration changed")
            print("Skip completed", name)
            continue
        pending.put(name)

    def worker(device):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "" if device == "cpu" else device
        while True:
            try:
                name = pending.get_nowait()
            except queue.Empty:
                break
            run = root / name
            if run.exists():
                i = 1
                while (root / f"{name}.previous-{i}").exists():
                    i += 1
                run.rename(root / f"{name}.previous-{i}")
            path = root / f"{name}.json"
            write_json(path, plan[name])
            command = [
                sys.executable,
                "-u",
                str(ROOT / "train.py"),
                "--config",
                str(path),
                "--output",
                str(run),
                "--device",
                "cpu" if device == "cpu" else "cuda",
            ]
            print(f"[{device}] start {name}", flush=True)
            with (root / f"{name}.log").open("a") as log:
                process = subprocess.run(
                    command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
                )
            print(f"[{device}] {name} exit={process.returncode}", flush=True)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(worker, devices))
    failed = summarize(root, [root])
    print(f"Saved {root / 'results.csv'} and {root / 'by_config.csv'}")
    if failed:
        raise SystemExit(f"Failed trials: {failed}. Inspect their logs and use --resume.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--devices", nargs="+", help="Physical GPU IDs, GPU UUIDs, or cpu")
    parser.add_argument("--jobs-per-device", type=int, default=1, help="Independent models per device")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    parser.add_argument("--only", nargs="+", metavar="RUN_ID")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    trials = expand(args.grid, parse_overrides(args.set))
    if args.only:
        missing = set(args.only) - trials.keys()
        if missing:
            parser.error(f"Unknown trial IDs: {missing}")
        trials = {k: trials[k] for k in args.only}
    for trial, cfg in trials.items():
        print(trial, cfg.backbone, cfg.head, cfg.labels, cfg.seed, cfg.lr, cfg.ce_weight)
    if not args.dry_run:
        if not args.devices or not args.output:
            parser.error("Training requires --devices and --output")
        if len(set(args.devices)) != len(args.devices) or any(
            d != "cpu" and not (d.isdigit() or (d.startswith("GPU-") and "," not in d))
            for d in args.devices
        ):
            parser.error("Use separate, distinct GPU IDs or cpu")
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            visible = set(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
            if set(args.devices) - visible - {"cpu"}:
                parser.error("Choose physical IDs already in CUDA_VISIBLE_DEVICES")
        if args.jobs_per_device < 1:
            parser.error("--jobs-per-device must be positive")
        execute(trials, args.output, args.devices * args.jobs_per_device, args.resume)
