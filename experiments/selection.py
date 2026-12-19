"""Replay the 2026-12-19 stage decisions using only tune predictions and metrics."""

import argparse
import csv
import hashlib
import itertools
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

SPLIT_SHA = "4ac8504c5bc6681c5f5c505d7431d985a1b0a9aa16a66875fe91e9ff85bc32b4"
MODELS = ["resnet18", "efficientnet_b0", "convnext_tiny", "convnext_small"]
HEADS = ["ce", "coral", "dual"]
LABELS = ["hard", "soft"]
SEEDS = [42, 43, 44]


def load(path):
    return json.loads(path.read_text())


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check_stage(root, stage, expected):
    """Require a full, matching run for every condition before comparing scores."""
    folder = root / stage
    plan = load(folder / "plan.json")
    assert len(plan) == expected, (stage, expected)
    rows = []
    for name, config in sorted(plan.items()):
        run = folder / name
        assert config == load(run / "config.json")
        assert config["fold"] is None and config["metric"] == "qwk"
        assert config["epochs"] == 20 and config["size"] == 384 and config["batch_size"] == 16
        assert config["weights"] == "imagenet"
        assert hashlib.sha256((run / "folds.csv").read_bytes()).hexdigest() == SPLIT_SHA
        meta = load(run / "run.json")
        assert meta["train_groups"] == 1890 and meta["validation_rows"] == 387 and meta["bf16"]
        history = [json.loads(s) for s in (run / "metrics.jsonl").read_text().splitlines()]
        assert [r["epoch"] for r in history] == list(range(1, 21))
        summary = load(run / "summary.json")
        top = summary["best"]
        assert top == max(history, key=lambda m: m["qwk"])
        assert (run / "best.pt").stat().st_size > 0
        val = read_rows(run / "validation.csv")
        target = [r for r in read_rows(run / "folds.csv") if r["split"] == "tune"]
        assert len(val) == 387
        assert [(v["id_code"], v["diagnosis"]) for v in val] == [
            (v["id_code"], v["diagnosis"]) for v in target
        ]
        counts = Counter((int(v["diagnosis"]), int(v["prediction"])) for v in val)
        assert top["confusion"] == [[counts[i, j] for j in range(5)] for i in range(5)]
        rows.append(
            dict(
                id=name,
                **config,
                **top,
                parameters=meta["parameters"],
                elapsed=summary["elapsed"],
                peak_mib=summary["peak_mib"],
            )
        )
    return rows


def mean(rows, metric="qwk"):
    return statistics.mean(r[metric] for r in rows)


def rank(rows):
    return mean(rows), mean(rows, "macro_f1"), -mean(rows, "elapsed")


def group(rows, keys):
    by_key = defaultdict(list)
    for r in rows:
        by_key[tuple(r[k] for k in keys)].append(r)
    return {k: sorted(v, key=lambda r: r["seed"]) for k, v in by_key.items()}


def ids(rows):
    return [r["id"] for r in rows]


def preferred(new, base):
    assert [r["seed"] for r in new] == [r["seed"] for r in base] == SEEDS
    return rank(new) > rank(base) and sum(x["qwk"] > y["qwk"] for x, y in zip(new, base)) >= 2


def select(root, through):
    b1 = check_stage(root, "B1", 24)
    assert set(group(b1, ["backbone", "head", "labels"])) == set(
        itertools.product(MODELS, HEADS, LABELS)
    )
    assert all(r["seed"] == 42 for r in b1)
    models = {k: [r for r in b1 if r["backbone"] == k] for k in MODELS}
    w = max(models, key=lambda k: rank(models[k]))
    result = {"backbone": w, "stage1_means": {k: mean(v) for k, v in models.items()}}
    if through == "B1":
        return result
    b2 = check_stage(root, "B2", 12)
    assert all(r["backbone"] == w for r in b2)
    full = models[w] + b2
    assert all(r["lr"] == 1e-4 and r["ce_weight"] == 0.5 for r in b1 + b2)
    arms = group(full, ["head", "labels"])
    assert all([r["seed"] for r in run] == SEEDS for run in arms.values()) and len(arms) == 6
    label = max(LABELS, key=lambda k: rank(arms["dual", k]))
    center = arms["dual", label]
    result.update(
        labels=label,
        center=ids(center),
        stage2_means={f"{k[0]}_{k[1]}": mean(v) for k, v in arms.items()},
    )
    if through == "B2":
        return result
    b3 = check_stage(root, "B3", 8)
    grid = [center[0]] + b3
    assert all(
        r["seed"] == 42 and r["backbone"] == w and r["head"] == "dual" and r["labels"] == label
        for r in grid
    )
    assert set(group(grid, ["lr", "ce_weight"])) == set(
        itertools.product([5e-5, 1e-4, 2e-4], [0.25, 0.5, 0.75])
    )
    win = max(grid, key=lambda r: rank([r]))
    need_b4 = win != center[0]
    result.update(lr=win["lr"], ce_weight=win["ce_weight"], grid_winner=win["id"], need_b4=need_b4)
    if through == "B3":
        return result
    singles = max((v for (h, _), v in arms.items() if h != "dual"), key=rank)
    challenger = center
    if need_b4:
        b4 = check_stage(root, "B4", 2)
        assert all(
            all(r[k] == win[k] for k in ["lr", "ce_weight", "labels", "head", "backbone"]) for r in b4
        )
        tuned = [win] + b4
        result.update(tuned=ids(tuned), tuned_mean=mean(tuned))
        if preferred(tuned, center):
            challenger = tuned
    final = challenger if preferred(challenger, singles) else singles
    primary = max(final, key=lambda r: rank([r]))
    result.update(
        single=ids(singles),
        dual=ids(challenger),
        selected=ids(final),
        selected_mean=mean(final),
        submit=primary["id"],
        baseline=ids(arms["ce", "hard"]),
        fixed_baseline="B1-07",
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("through", choices=["B1", "B2", "B3", "lock"])
    args = parser.parse_args()
    decision = select(args.root, args.through)
    out = args.root / f"decision_{args.through}.json"
    if out.exists() and load(out) != decision:
        raise RuntimeError(f"The decision in {out} differs from current data.")
    if not out.exists():
        out.write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps(decision, indent=2))
