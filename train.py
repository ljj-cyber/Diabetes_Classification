"""Train one configuration. Use tune.py to schedule grids and evaluate.py after selection."""

import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchvision

from config import parse_run, write_json
from dataset import make_loader
from engine import Engine, make_optimizer
from metrics import save_submission, score, write_rows
from model_factory import build_model
from objectives import cumulative
from prepare import prepare
from splits import split_records, training_targets


def run(cfg, output, device_name):
    start = time.monotonic()
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Select an available CUDA device or pass --device cpu")
        torch.cuda.reset_peak_memory_stats()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if output is None:
        output = (
            Path("outputs") / f"{cfg.backbone}_{cfg.head}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}"
        )
    output.mkdir(exist_ok=False, parents=True)
    write_json(output / "config.json", cfg.to_dict())
    print("Output", output, "Config", cfg, flush=True)

    pixels, rows, test = prepare(cfg.size, cfg.workers)
    records = split_records(rows, cfg)
    write_rows(output / "folds.csv", records)
    split_hash = hashlib.sha256((output / "folds.csv").read_bytes()).hexdigest()
    train, targets = training_targets(records, cfg.labels)
    val = [i for i, r in enumerate(records) if r["split"] == "tune"]
    val_rows = [records[i] for i in val]
    train_loader = make_loader(cfg, device, pixels, train, targets)
    val_loader = make_loader(cfg, device, pixels, val)
    prior = cumulative(torch.from_numpy(targets)).mean(0)
    engine = Engine(build_model(cfg, prior), device)
    optimizer = make_optimizer(engine.model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.epochs)
    info = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "bf16": engine.amp,
        "train_groups": len(train),
        "validation_rows": len(val),
        "parameters": sum(p.numel() for p in engine.model.parameters()),
        "split_sha256": split_hash,
    }
    root = Path(__file__).resolve().parent
    sources = sorted([*root.glob("*.py"), *(root / "models").glob("*.py")])
    info["code_sha256"] = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
    }
    write_json(output / "run.json", info)
    print({key: value for key, value in info.items() if key != "code_sha256"}, flush=True)

    best = None
    with (output / "metrics.jsonl").open("x") as log:
        for epoch in range(1, cfg.epochs + 1):
            t = time.monotonic()
            loss = engine.train_epoch(train_loader, optimizer, cfg, epoch)
            metrics, results = score(engine.predict(val_loader), val_rows, cfg.fusion)
            record = dict(epoch=epoch, loss=loss, **metrics, seconds=round(time.monotonic() - t, 3))
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
            print(
                f"Epoch {epoch}: loss={loss:.4f} qwk={metrics['qwk']:.4f} "
                f"macro_f1={metrics['macro_f1']:.4f}",
                flush=True,
            )
            if best is None or record[cfg.metric] > best[cfg.metric]:
                best = record
                torch.save(
                    {
                        "model": engine.model.state_dict(),
                        "args": cfg.to_dict(),
                        "split_sha256": split_hash,
                        "epoch": epoch,
                        "qwk": best["qwk"],
                    },
                    output / "best.tmp",
                )
                (output / "best.tmp").replace(output / "best.pt")
                write_rows(output / "validation.csv", results)
            scheduler.step()

    if cfg.fold is not None:
        # Original --fold CLI produces a local submission as part of training.
        state = torch.load(output / "best.pt", weights_only=True, map_location="cpu")
        engine.model.load_state_dict(state["model"])
        indices = range(len(rows), len(rows) + len(test))
        preds = engine.predict(make_loader(cfg, device, pixels, indices))
        save_submission(output, score(preds, test, cfg.fusion, labeled=False)[1])
    summary = {
        "best": best,
        "elapsed": round(time.monotonic() - start, 2),
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0,
    }
    write_json(output / "summary.tmp", summary)
    (output / "summary.tmp").replace(output / "summary.json")
    print(f"Best epoch {best['epoch']} {cfg.metric}={best[cfg.metric]:.5f} in {output}")


if __name__ == "__main__":
    run(*parse_run())
