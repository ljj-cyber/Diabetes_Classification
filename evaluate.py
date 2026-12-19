"""Only a chosen checkpoint needs reference evaluation or Kaggle prediction."""

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

import torch

from config import Config, write_json
from dataset import make_loader
from engine import Engine
from metrics import save_submission, score, write_rows
from model_factory import build_model
from prepare import prepare
from splits import split_records


def evaluate(run, split, device, workers, output=None):
    output = output or run
    output.mkdir(parents=True, exist_ok=True)
    files = (
        ["submission.csv", "test_scores.csv"] if split == "test" else [f"{split}.csv", f"{split}.json"]
    )
    if any((output / filename).exists() for filename in files):
        raise FileExistsError("Predictions already exist. Select a separate --output directory.")
    checkpoint = torch.load(run / "best.pt", weights_only=True, map_location="cpu")
    cfg = Config(**{k: v for k, v in checkpoint["args"].items() if k != "output"})
    cfg = replace(cfg, workers=workers)
    pixels, rows, test = prepare(cfg.size, workers)
    state = checkpoint["model"]
    if "split_sha256" not in checkpoint:
        # Compatibility with the original B0/CORAL checkpoint.
        if split != "test":
            raise ValueError("Historical checkpoints support test prediction only")
        state = {
            k.replace("features.", "backbone.features.", 1).replace(
                "classifier.1.", "heads.coral.", 1
            ): v
            for k, v in state.items()
        }
    if split == "test":
        indices, subset = range(len(rows), len(rows) + len(test)), test
    else:
        manifest = run / "folds.csv"
        if (
            cfg.fold is not None
            or hashlib.sha256(manifest.read_bytes()).hexdigest() != checkpoint["split_sha256"]
        ):
            raise ValueError("Need an unchanged three-way split from this run")
        records = split_records(rows, replace(cfg, split_file=str(manifest)))
        indices = [i for i, r in enumerate(records) if r["split"] == split]
        subset = [records[i] for i in indices]

    model = build_model(cfg, initialize=False)
    model.load_state_dict(state)
    engine = Engine(model, device)
    outputs = engine.predict(make_loader(cfg, device, pixels, indices))
    metrics, results = score(outputs, subset, cfg.fusion, labeled=split != "test")
    if split == "test":
        save_submission(output, results)
    else:
        write_rows(output / f"{split}.csv", results)
        write_json(output / f"{split}.json", metrics)
    print(output, split, len(results), metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=("tune", "reference", "test"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    evaluate(args.run, args.split, torch.device(args.device), args.workers, args.output)
