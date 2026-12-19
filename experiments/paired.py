"""Descriptive uncertainty on the locked reference comparison, clustered by image."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from selection import load, read_rows


def grouped_counts(root, run):
    manifest = read_rows(root / run[:2] / run / "folds.csv")
    refs = [r for r in manifest if r["split"] == "reference"]
    preds = read_rows(root / "review" / run / "reference.csv")
    assert len(refs) == len(preds) == 592
    counts = defaultdict(lambda: np.zeros((5, 5), dtype=np.int32))
    for row, p in zip(refs, preds):
        assert (p["id_code"], p["diagnosis"]) == (row["id_code"], row["diagnosis"])
        counts[row["sha256"]][int(row["diagnosis"]), int(p["prediction"])] += 1
    assert len(counts) == 567
    return np.stack([counts[key] for key in sorted(counts)])


def scores(cm):
    cost = (np.arange(5)[:, None] - np.arange(5)) ** 2
    freq = cm.sum(axis=-1)
    est = cm.sum(axis=-2)
    expected = (freq * (est @ cost)).sum(-1) / freq.sum(-1)
    kappa = 1 - (cm * cost).sum((-2, -1)) / expected
    macro = (2 * cm.diagonal(axis1=-2, axis2=-1) / (freq + est)).mean(-1)
    return np.stack([kappa, macro], axis=-1)


def compare(root, n=5000):
    choice = load(root / "decision_lock.json")
    runs = choice["selected"] + choice["baseline"]
    cm = np.stack([grouped_counts(root, run) for run in runs])
    point = scores(cm.sum(1))
    for i, name in enumerate(runs):
        actual = load(root / "review" / name / "reference.json")
        np.testing.assert_allclose(point[i], [actual["qwk"], actual["macro_f1"]])
    # Each replicate uses the same image groups across models and all three seeds.
    groups = cm.shape[1]
    idx = np.random.default_rng(42).multinomial(groups, np.ones(groups) / groups, size=n)
    boot = scores((idx @ cm.transpose(1, 0, 2, 3).reshape(groups, -1)).reshape(n, 6, 5, 5))
    changes = boot[:, :3].mean(1) - boot[:, 3:].mean(1)
    return point[:3] - point[3:], np.quantile(changes, [0.025, 0.975], axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    diffs, ci = compare(parser.parse_args().root)
    print("QWK and macro-F1 paired differences", diffs, "mean", diffs.mean(0), "interval", ci)
