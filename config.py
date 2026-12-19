"""Shared run configuration. JSON supplies defaults and CLI flags override them."""

import argparse
import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass(frozen=True)
class Config:
    backbone: str = "efficientnet_b0"
    weights: str = "imagenet"
    head: str = "coral"
    labels: str = "soft"
    dropout: float = 0.2
    ce_weight: float = 0.5
    fusion: float = 0.5
    model_kwargs: dict = field(default_factory=dict)
    size: int = 384
    epochs: int = 20
    batch_size: int = 16
    workers: int = 8
    seed: int = 42
    lr: float = 1e-4
    head_lr: float = 1e-3
    weight_decay: float = 0.01
    metric: str = "qwk"
    split_file: str = "outputs/tuning_fold0/split.csv"
    fold: int | None = None  # Explicit compatibility mode for the original CLI.

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name == "fold":
                if value is not None and (type(value) is not int or value not in range(5)):
                    raise ValueError("fold must be 0..4 or null")
            elif f.type is float:
                if type(value) not in (float, int) or not math.isfinite(value):
                    raise ValueError(f"{f.name} must be a finite number")
            elif type(value) is not f.type:
                raise ValueError(f"Invalid type for {f.name}")
        for key, choices in (
            ("head", ("ce", "coral", "dual")),
            ("labels", ("hard", "soft")),
            ("metric", ("qwk", "macro_f1", "accuracy")),
        ):
            if getattr(self, key) not in choices:
                raise ValueError(f"{key} must be one of {choices}")
        if not self.backbone.isidentifier() or not self.weights:
            raise ValueError("Set a valid backbone name and weights")
        if min(self.lr, self.head_lr, self.batch_size, self.epochs) <= 0 or self.size < 64:
            raise ValueError("Positive learning rates, epochs and batch size, size >= 64 required")
        if self.weight_decay < 0 or self.workers < 0 or not 0 <= self.seed < 2**32:
            raise ValueError("Invalid weight_decay, workers or seed")
        if not 0 <= self.dropout < 1 or not 0 <= self.fusion <= 1 or not 0 < self.ce_weight < 1:
            raise ValueError("Expected dropout in [0,1), fusion in [0,1], ce_weight in (0,1)")

    def to_dict(self):
        return asdict(self)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def parse_run():
    parser = argparse.ArgumentParser(description="Train a single retina model")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    for f in fields(Config):
        kind = {"fold": int, "model_kwargs": json.loads}.get(f.name, f.type)
        parser.add_argument("--" + f.name.replace("_", "-"), type=kind, default=argparse.SUPPRESS)
    args = vars(parser.parse_args())
    path = args.pop("config")
    output, device = args.pop("output"), args.pop("device")
    try:
        cfg = Config(**{**(read_json(path) if path else {}), **args})
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    return cfg, output, device
