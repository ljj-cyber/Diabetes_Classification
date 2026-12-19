"""Review locked diabetes search checkpoints and export one submission, locally."""

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

import torch
from selection import SEEDS, load, read_rows, select

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import evaluate


def review(root):
    choice = load(root / "decision_lock.json")
    assert choice == select(root, "lock")
    names = sorted(set(choice["selected"] + choice["baseline"] + [choice["fixed_baseline"]]))
    print("Locked", choice["submit"], "review", names, flush=True)
    assert not (root / "review.json").exists()
    assert torch.cuda.device_count() == 1
    device = torch.device("cuda:0")
    inventory = {}
    for name in names:
        run = root / name[:2] / name
        meta = load(run / "run.json")
        assert all(
            hashlib.sha256(Path(file).read_bytes()).hexdigest() == value
            for file, value in meta["code_sha256"].items()
        )
        best = load(run / "summary.json")["best"]
        state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        assert state["args"] == load(run / "config.json")
        assert state["qwk"] == best["qwk"] and state["epoch"] == best["epoch"]
        assert state["args"]["seed"] in SEEDS
        assert all(torch.isfinite(t).all().item() for t in state["model"].values())
        inventory[name] = {
            "epoch": best["epoch"],
            "sha256": hashlib.sha256((run / "best.pt").read_bytes()).hexdigest(),
        }
        del state
        # First replay the saved tuning predictions to check checkpoint identity.
        for split in ["tune", "reference"] + (["test"] if name == choice["submit"] else []):
            out = root / "review" / name
            if not (out / ("submission.csv" if split == "test" else split + ".json")).exists():
                evaluate(run, split, device, 4, out)
            if split == "test":
                csv = read_rows(out / "submission.csv")
                template = read_rows(Path("data/sample_submission.csv"))
                assert len(csv) == 733 and list(csv[0]) == list(template[0])
                assert all(r["diagnosis"] in list("01234") for r in csv)
                assert [r["id_code"] for r in csv] == [r["id_code"] for r in template]
            else:
                valid = read_rows(out / (split + ".csv"))
                actual = [r for r in read_rows(run / "folds.csv") if r["split"] == split]
                assert [(r["id_code"], r["diagnosis"]) for r in valid] == [
                    (r["id_code"], r["diagnosis"]) for r in actual
                ]
                if split == "tune":
                    orig = read_rows(run / "validation.csv")
                    delta = sum(a["prediction"] != b["prediction"] for a, b in zip(valid, orig))
                    inventory[name]["tune_replay_differences"] = delta
                    print("tune replay", name, delta, flush=True)
            gc.collect()
    (root / "review.json").write_text(json.dumps(inventory, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    review(parser.parse_args().root)
