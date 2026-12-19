"""Verify archived predictions and create the shareable, label-free statistics tables."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from selection import SPLIT_SHA, load, read_rows, select


def recompute(preds, column="prediction"):
    n = len(preds)
    pairs = Counter((int(r["diagnosis"]), int(r[column])) for r in preds)
    a = [sum(pairs[i, j] for j in range(5)) for i in range(5)]
    b = [sum(pairs[i, j] for i in range(5)) for j in range(5)]
    assert sum(a) == n and sum(b) == n
    observed = sum(num * (i - j) ** 2 for (i, j), num in pairs.items())
    expected = sum(a[i] * b[j] * (i - j) ** 2 for i in range(5) for j in range(5)) / n
    return {
        "qwk": 1 - observed / expected,
        "macro_f1": sum(2 * pairs[i, i] / (a[i] + b[i]) for i in range(5)) / 5,
        "accuracy": sum(pairs[i, i] for i in range(5)) / n,
        "large_error": sum(num for (i, j), num in pairs.items() if abs(i - j) >= 2) / n,
        "recall": [pairs[i, i] / a[i] for i in range(5)],
    }


def checked_scores(csvfile, expected):
    records = read_rows(csvfile)
    for v in records:
        probs = [float(v[f"p_gt_{i}"]) for i in range(4)]
        assert 1.000001 >= probs[0] >= probs[1] >= probs[2] >= probs[3] >= 0
        assert int(v["prediction"]) == sum(p > 0.5 for p in probs)
    for name, branch in expected["branches"].items():
        assert abs(recompute(records, name)["qwk"] - branch["qwk"]) < 1e-9, (csvfile, name)
    scores = recompute(records)
    for k in ["qwk", "macro_f1", "accuracy", "large_error"]:
        assert abs(scores[k] - expected[k]) < 1e-9, (csvfile, k, scores[k], expected[k])
    assert scores["recall"] == expected["recall"]
    return {k: round(v, 7) for k, v in scores.items() if k != "recall"} | {
        f"recall_{k}": round(v, 7) for k, v in enumerate(scores["recall"])
    }


def write_csv(f, rows):
    with f.open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def export(root, dest, partial=False):
    if not partial:
        choice = select(root, "lock")
        assert choice == load(root / "decision_lock.json")
    rows = []
    code = set()
    for f in sorted(root.glob("B?/B?-??/summary.json")):
        run = f.parent
        top = load(f)["best"]
        config = load(run / "config.json")
        meta = load(run / "run.json")
        sign = hashlib.sha256(json.dumps(meta["code_sha256"], sort_keys=True).encode()).hexdigest()
        code.add(sign)
        assert meta["split_sha256"] == SPLIT_SHA
        assert all(
            config[k] == v
            for k, v in {
                "weights": "imagenet",
                "size": 384,
                "epochs": 20,
                "batch_size": 16,
                "head_lr": 0.001,
                "weight_decay": 0.01,
                "dropout": 0.2,
                "metric": "qwk",
                "fusion": 0.5,
                "fold": None,
                "workers": 4,
            }.items()
        )
        row = {
            "id": run.name,
            "backbone": config["backbone"],
            "head": config["head"],
            "labels": config["labels"],
            "seed": config["seed"],
            "lr": config["lr"],
            "ce_weight": config["ce_weight"] if config["head"] == "dual" else "",
            "epoch": top["epoch"],
            **checked_scores(run / "validation.csv", top),
        }
        for key in ["argmax", "ce", "coral"]:
            row[f"{key}_qwk"] = round(top["branches"][key]["qwk"], 7) if key in top["branches"] else ""
        row.update(
            parameters=meta["parameters"],
            seconds=load(f)["elapsed"],
            peak_mib=round(load(f)["peak_mib"], 1),
            source_id=sign[:16],
        )
        rows.append(row)
    assert len(code) == 1
    dest.mkdir(exist_ok=True, parents=True)
    print(len(rows), "runs, one source signature", next(iter(code)))
    write_csv(dest / "SEARCH_RUNS.csv", rows)
    if partial:
        return
    assert len(rows) == (46 if choice["need_b4"] else 44)
    reviews = []
    selected = set(choice["selected"])
    names = selected | set(choice["baseline"]) | {choice["fixed_baseline"]}
    checks = load(root / "review.json")
    assert set(checks) == names
    for name in sorted(names):
        r = root / "review" / name
        assert len(read_rows(r / "reference.csv")) == 592
        scores = checked_scores(r / "reference.csv", load(r / "reference.json"))
        reviews.append(
            {
                "id": name,
                "seed": next(t["seed"] for t in rows if t["id"] == name),
                "selected": name in selected,
                "matched_baseline": name in choice["baseline"],
                "fixed_baseline": name == choice["fixed_baseline"],
                **scores,
                "replay_mismatches": checks[name]["tune_replay_differences"],
                "checkpoint_sha256": checks[name]["sha256"],
            }
        )
    write_csv(dest / "SEARCH_REFERENCE.csv", reviews)
    sub = read_rows(root / "review" / choice["submit"] / "submission.csv")
    test_scores = read_rows(root / "review" / choice["submit"] / "test_scores.csv")
    template = read_rows(Path(__file__).resolve().parents[1] / "data" / "sample_submission.csv")
    assert len(sub) == len(template) == len(test_scores) == 733
    assert list(sub[0]) == list(template[0])
    assert len({r["id_code"] for r in sub}) == 733
    for row, sample, test in zip(sub, template, test_scores):
        assert row["id_code"] == test["id_code"] == sample["id_code"]
        assert row["diagnosis"] == test["prediction"]
        assert int(row["diagnosis"]) == sum(float(test[f"p_gt_{i}"]) > 0.5 for i in range(4))
    print(
        "Review records",
        len(reviews),
        "submission",
        choice["submit"],
        Counter(r["diagnosis"] for r in sub),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    export(args.root, args.out, args.partial)
