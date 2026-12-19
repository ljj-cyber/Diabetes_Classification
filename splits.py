"""The team's fixed split is independent of model initialization and data order."""

import csv
import hashlib
import io
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from config import Config
from prepare import read_csv

TEAM_SHA256 = "4ac8504c5bc6681c5f5c505d7431d985a1b0a9aa16a66875fe91e9ff85bc32b4"


def make_folds(rows, seed=42):
    y = [int(r["diagnosis"]) for r in rows]
    groups = [r["sha256"] for r in rows]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = np.empty(len(rows), dtype=int)
    for k, (_, val) in enumerate(splitter.split(y, y, groups)):
        folds[val] = k
    return [
        {"id_code": r["id_code"], "sha256": r["sha256"], "diagnosis": r["diagnosis"], "fold": str(k)}
        for r, k in zip(rows, folds)
    ]


def team_manifest(rows):
    # Recreate the agreed file on a fresh clone without committing any labels.
    records = make_folds(rows)
    groups = defaultdict(list)
    for r in records:
        if r["fold"] != "0":
            groups[r["sha256"]].append(int(r["diagnosis"]))
    labels = Counter(y for ys in groups.values() for y in ys)
    rng = random.Random(42)
    keys = sorted(groups)

    def draw():
        selected = set(rng.sample(keys, round(len(keys) / 6)))
        counts = Counter(y for g in selected for y in groups[g])
        cost = sum((counts[k] - labels[k] / 6) ** 2 / (labels[k] / 6) for k in labels)
        return cost, selected

    _, tune = min((draw() for _ in range(1500)), key=lambda item: item[0])
    for r in records:
        r["split"] = "reference" if r["fold"] == "0" else "tune" if r["sha256"] in tune else "train"
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    data = buf.getvalue().encode()
    if hashlib.sha256(data).hexdigest() != TEAM_SHA256:
        raise ValueError("Could not reproduce team split. Use scikit-learn 1.5.2 and original data.")
    return data


def split_records(rows, cfg):
    if cfg.fold is not None:
        records = make_folds(rows, cfg.seed)
        for r in records:
            r["split"] = "tune" if int(r["fold"]) == cfg.fold else "train"
        return records
    path = Path(cfg.split_file)
    if path.resolve() == Path(Config.split_file).resolve():
        if not path.exists():
            from tempfile import NamedTemporaryFile

            path.parent.mkdir(parents=True, exist_ok=True)
            data = team_manifest(rows)
            with NamedTemporaryFile(dir=path.parent, delete=False) as f:
                f.write(data)
            Path(f.name).replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != TEAM_SHA256:
            raise ValueError("Team split checksum mismatch. Use --split-file for a custom split.")
    manifest = read_csv(path)
    by_id = {r["id_code"]: r for r in manifest}
    if len(manifest) != len(rows) or set(by_id) != {r["id_code"] for r in rows}:
        raise ValueError("Split IDs must match each training image exactly once")
    records = [by_id[r["id_code"]] for r in rows]
    seen = {}
    for src, row in zip(rows, records):
        group, part = src["sha256"], row["split"]
        if src["diagnosis"] != row["diagnosis"] or row["sha256"] != group:
            raise ValueError(f"Label or image hash mismatch: {src['id_code']}")
        if seen.setdefault(group, part) != part:
            raise ValueError("Duplicate image crosses split boundaries")
    if set(seen.values()) != {"train", "tune", "reference"}:
        raise ValueError("Expected nonempty train, tune and reference splits")
    return records


def training_targets(records, mode):
    groups = defaultdict(list)
    for i, r in enumerate(records):
        if r["split"] == "train":
            groups[r["sha256"]].append(i)
    indices, targets = [], []
    for ids in groups.values():
        counts = np.bincount([int(records[i]["diagnosis"]) for i in ids], minlength=5)
        if mode == "hard":
            tied = np.flatnonzero(counts == counts.max())
            counts = np.eye(5)[tied[(len(tied) - 1) // 2]]
        indices.append(ids[0])
        targets.append(counts / counts.sum())
    return indices, np.asarray(targets, dtype=np.float32)
