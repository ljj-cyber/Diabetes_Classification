"""Collect one or more tuning stages. Never read reference-set scores."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from config import Config, read_json


def write_table(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summarize(root, stages):
    trials = {}
    for stage in stages:
        for name, values in read_json(stage / "plan.json").items():
            if name in trials:
                raise ValueError(f"Duplicate trial ID: {name}. Use unique grid prefixes.")
            trials[name] = (stage / name, Config(**values))
    rows, groups = [], defaultdict(list)
    for name, (run, cfg) in trials.items():
        result = run / "summary.json"
        status = "ok" if result.is_file() and (run / "best.pt").is_file() else "failed"
        record = dict(run=name, status=status, **cfg.to_dict())
        scores = {
            "epoch": "",
            "qwk": "",
            "macro_f1": "",
            "accuracy": "",
            "recall1": "",
            "recall3": "",
            "large_error": "",
            "elapsed": "",
            "peak_mib": "",
            "checkpoint": "",
        }
        if status == "ok":
            report = read_json(result)
            best = report["best"]
            scores.update({k: best[k] for k in ("epoch", "qwk", "macro_f1", "accuracy", "large_error")})
            scores.update(
                recall1=best["recall"][1],
                recall3=best["recall"][3],
                elapsed=report["elapsed"],
                peak_mib=report["peak_mib"],
                checkpoint=str(run / "best.pt"),
            )
        rows.append({**record, **scores})
        key = json.dumps({k: v for k, v in cfg.to_dict().items() if k != "seed"}, sort_keys=True)
        if any(r["seed"] == cfg.seed for r in groups[key]):
            raise ValueError(f"Duplicate seed for {name} and its comparison group")
        groups[key].append(rows[-1])
    write_table(root / "results.csv", rows)
    aggregate = []
    for config, trials in groups.items():
        ok = [r for r in trials if r["status"] == "ok"]
        row = dict(
            runs=" ".join(r["run"] for r in trials),
            completed=len(ok),
            expected=len(trials),
            **json.loads(config),
        )
        for metric in ("qwk", "macro_f1", "accuracy"):
            scores = [r[metric] for r in ok]
            row[metric + "_mean"] = statistics.mean(scores) if scores else ""
            row[metric + "_std"] = statistics.stdev(scores) if len(scores) > 1 else ""
        aggregate.append(row)
    if len({r["metric"] for r in rows}) == 1:
        primary = rows[0]["metric"] + "_mean"
        aggregate.sort(
            key=lambda r: (
                r["completed"] != r["expected"],
                -r[primary] if r["completed"] else float("inf"),
            )
        )
    write_table(root / "by_config.csv", aggregate)
    return [r["run"] for r in rows if r["status"] == "failed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    failed = summarize(args.output, args.stages)
    print(f"Tables written to {args.output}. Missing or incomplete runs: {failed}")
