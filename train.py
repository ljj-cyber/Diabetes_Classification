"""EfficientNet-B0 with a rank-consistent ordinal head on grouped APTOS folds."""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from prepare import prepare


def save_csv(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def split_groups(rows, fold, seed, output):
    labels = np.array([int(r["diagnosis"]) for r in rows])
    hashes = np.array([r["sha256"] for r in rows])
    folds = np.empty(len(rows), dtype=int)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for k, (_, val) in enumerate(splitter.split(labels, labels, groups=hashes)):
        folds[val] = k
    save_csv(output / "folds.csv", ["id_code", "sha256", "diagnosis", "fold"],
             ((r["id_code"], r["sha256"], r["diagnosis"], k) for r, k in zip(rows, folds)))

    val = np.flatnonzero(folds == fold)
    groups = {}
    for i in np.flatnonzero(folds != fold):
        groups.setdefault(hashes[i], []).append(i)
    if set(groups).intersection(hashes[val]):
        raise ValueError("Duplicate leakage across folds")
    # P(Y > k | image) averaged only over the training group's annotations.
    train = [ids[0] for ids in groups.values()]
    targets = np.array([(labels[ids, None] > np.arange(4)).mean(0)
                        for ids in groups.values()], dtype=np.float32)
    return train, targets, val, labels[val]


class Retina(Dataset):
    def __init__(self, pixels, indices, targets=None):
        self.pixels = pixels
        self.indices = indices
        self.targets = targets
        self.augment = T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomRotation(12, interpolation=T.InterpolationMode.BILINEAR),
            T.ColorJitter(brightness=0.1),
        ])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        image = Image.fromarray(self.pixels[self.indices[i]])
        if self.targets is not None:
            image = self.augment(image)
            return T.functional.pil_to_tensor(image), self.targets[i]
        return T.functional.pil_to_tensor(image)


class CoralHead(nn.Module):
    """One shared score and ordered biases initialized from training prevalence."""
    def __init__(self, dim, targets):
        super().__init__()
        self.score = nn.Linear(dim, 1, bias=False)
        bias = torch.logit(torch.as_tensor(targets).mean(0), eps=1e-4)
        self.start = nn.Parameter(bias[:1].clone())
        gaps = (bias[:-1] - bias[1:]).clamp(min=1e-3)
        self.gaps = nn.Parameter(torch.expm1(gaps).log())

    def forward(self, x):
        offsets = torch.cat((self.start, self.start - F.softplus(self.gaps).cumsum(0)))
        return self.score(x) + offsets


def build_model(weights, targets):
    init = EfficientNet_B0_Weights.DEFAULT if weights == "imagenet" else None
    model = efficientnet_b0(weights=init)
    if weights not in ("imagenet", "none"):
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.classifier[1] = CoralHead(model.classifier[1].in_features, targets)
    return model


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("Choose one available GPU via CUDA_VISIBLE_DEVICES")
    device = torch.device("cuda:0")
    amp = torch.cuda.is_bf16_supported()
    print("Config", vars(args), "GPU", torch.cuda.get_device_name(device), "BF16", amp, flush=True)
    output = Path(args.output)
    output.mkdir(exist_ok=True, parents=True)
    (output / "config.json").write_text(json.dumps(vars(args), indent=2))
    pixels, rows, test = prepare(args.size, args.workers)
    train, targets, val, truth = split_groups(rows, args.fold, args.seed, output)
    print(f"Train groups {len(train)}, validation rows {len(val)}, test rows {len(test)}", flush=True)

    def loader(indices, y=None):
        return DataLoader(Retina(pixels, indices, y), batch_size=args.batch_size,
                          shuffle=y is not None, num_workers=args.workers,
                          persistent_workers=y is not None and args.workers > 0, pin_memory=True)

    train_loader = loader(train, targets)
    val_loader = loader(val)
    model = build_model(args.weights, targets).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW([{"params": model.features.parameters(), "lr": 1e-4},
                                   {"params": model.classifier.parameters(), "lr": 1e-3}])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def logits(images):
        x = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        x = (x.float() / 255 - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            return model(x).float()

    @torch.inference_mode()
    def predict(batches):
        model.eval()
        return torch.cat([(logits(x) > 0).sum(1) for x in batches]).cpu().numpy()

    best = -math.inf
    with (output / "metrics.jsonl").open("w") as log:
        for epoch in range(1, args.epochs + 1):
            model.train()
            start = time.monotonic()
            losses = torch.zeros((), device=device)
            for step, (images, y) in enumerate(train_loader, 1):
                optimizer.zero_grad(set_to_none=True)
                y = y.to(device, non_blocking=True)
                loss = F.binary_cross_entropy_with_logits(logits(images), y, reduction="sum") / len(y)
                loss.backward()
                optimizer.step()
                losses += loss.detach() * len(y)
                if step == 1 or step % 25 == 0:
                    print(f"epoch {epoch}/{args.epochs} step {step}/{len(train_loader)} "
                          f"loss {loss.item():.4f}", flush=True)
            schedule.step()
            pred = predict(val_loader)
            qwk = float(cohen_kappa_score(truth, pred, labels=list(range(5)), weights="quadratic"))
            metrics = dict(epoch=epoch, loss=losses.item() / len(train), qwk=qwk,
                           macro_f1=float(f1_score(truth, pred, average="macro", labels=list(range(5)),
                                                   zero_division=0)),
                           large_error=float(np.mean(np.abs(truth - pred) >= 2)),
                           confusion=confusion_matrix(truth, pred, labels=list(range(5))).tolist(),
                           seconds=round(time.monotonic() - start, 2))
            line = json.dumps(metrics, allow_nan=False)
            print(line, flush=True)
            print(line, file=log, flush=True)
            if qwk > best:
                best = qwk
                torch.save({"model": model.state_dict(), "epoch": epoch, "qwk": qwk,
                            "args": vars(args)}, output / "best.tmp")
                (output / "best.tmp").replace(output / "best.pt")
                save_csv(output / "validation.csv", ["id_code", "diagnosis", "prediction"],
                         ((rows[i]["id_code"], y, p) for i, y, p in zip(val, truth, pred)))

    checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    pred = predict(loader(range(len(rows), len(rows) + len(test))))
    if len(pred) != len(test) or not np.isin(pred, np.arange(5)).all():
        raise ValueError("Invalid submission predictions")
    save_csv(output / "submission.csv", ["id_code", "diagnosis"],
             ((r["id_code"], p) for r, p in zip(test, pred)))
    print(f"Done. Best epoch {checkpoint['epoch']}, QWK {best:.5f}, "
          f"submitted locally to {output / 'submission.csv'} ({len(pred)} rows)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--weights", default="imagenet", help="imagenet, none, or torchvision B0 state_dict")
    parser.add_argument("--output", default="outputs/coral_fold0")
    options = parser.parse_args()
    if options.epochs < 1:
        parser.error("--epochs must be positive")
    main(options)
