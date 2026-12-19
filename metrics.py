"""Keep contest submissions separate from diagnostic per-image scores."""

import csv

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, recall_score

from objectives import decode


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def grades(y, pred):
    return {
        "qwk": float(cohen_kappa_score(y, pred, labels=range(5), weights="quadratic")),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=range(5), zero_division=0)),
        "accuracy": float((y == pred).mean()),
        "large_error": float((np.abs(y - pred) >= 2).mean()),
        "recall": recall_score(y, pred, labels=range(5), average=None, zero_division=0).tolist(),
        "confusion": confusion_matrix(y, pred, labels=range(5)).tolist(),
    }


def score(outputs, rows, fusion, *, labeled=True):
    preds, probs = decode(outputs, fusion)
    metrics = {}
    if labeled:
        y = np.array([int(r["diagnosis"]) for r in rows])
        metrics = grades(y, preds["prediction"].numpy())
        metrics["branches"] = {
            key: grades(y, values.numpy()) for key, values in preds.items() if key != "prediction"
        }
    results = []
    for i, r in enumerate(rows):
        item = {"id_code": r["id_code"]}
        if labeled:
            item["diagnosis"] = r["diagnosis"]
        item.update({key: int(v[i]) for key, v in preds.items()})
        item.update({f"p_gt_{k}": float(p) for k, p in enumerate(probs[i])})
        for name, values in outputs.items():
            item.update({f"{name}_logit_{k}": float(v) for k, v in enumerate(values[i])})
        results.append(item)
    return metrics, results


def save_submission(output, results):
    rows = [{"id_code": r["id_code"], "diagnosis": r["prediction"]} for r in results]
    if len(rows) != 733 or any(r["diagnosis"] not in range(5) for r in rows):
        raise ValueError("Invalid Diabetes test predictions")
    write_rows(output / "test_scores.csv", results)
    write_rows(output / "submission.csv", rows)
