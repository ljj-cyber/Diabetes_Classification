import csv
import statistics
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from config import Config, write_json
from engine import make_optimizer
from metrics import write_rows
from model_factory import build_model
from objectives import cumulative, decode, loss_fn
from report import summarize
from splits import split_records, training_targets
from tune import expand, parse_overrides

ROOT = Path(__file__).resolve().parents[1]


class FrameworkTests(unittest.TestCase):
    def test_reports_merge_seeds_and_ignore_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stages = []
            for i, value in enumerate((0.7, 0.9)):
                name = f"S{i}"
                stage = root / name
                stages.append(stage)
                run = stage / name
                run.mkdir(parents=True)
                write_json(stage / "plan.json", {name: Config(seed=42 + i).to_dict()})
                best = {
                    "epoch": 1,
                    "qwk": value,
                    "accuracy": value,
                    "macro_f1": value,
                    "large_error": 0.1,
                    "recall": [value] * 5,
                }
                write_json(run / "summary.json", {"best": best, "elapsed": 1, "peak_mib": 0})
                write_json(run / "reference.json", {"qwk": 0.1})
                (run / "best.pt").touch()
            self.assertEqual(summarize(root, stages), [])
            with (root / "by_config.csv").open(encoding="utf-8-sig") as f:
                (row,) = csv.DictReader(f)
            self.assertAlmostEqual(float(row["qwk_mean"]), 0.8)
            self.assertAlmostEqual(float(row["qwk_std"]), statistics.stdev([0.7, 0.9]))

    def test_grid_matches_experiment_ids(self):
        jobs = {}
        for stage, expected in enumerate((18, 12, 8, 2), 1):
            with self.subTest(stage=stage):
                grid = expand(ROOT / f"configs/b{stage}.json", {})
                self.assertEqual(len(grid), expected)
                jobs.update(grid)
        self.assertEqual(len(jobs), 40)
        self.assertEqual(jobs["B1-18"].backbone, "convnext_tiny")
        self.assertEqual(jobs["B2-07"].seed, 44)
        self.assertEqual(jobs["B3-05"].ce_weight, 0.75)
        self.assertNotIn(
            (0.0001, 0.5), [(v.lr, v.ce_weight) for k, v in jobs.items() if k.startswith("B3")]
        )
        with self.assertRaises(ValueError):
            expand(ROOT / "configs/b1.json", {"fold": 0})
        overrides = parse_overrides(["lr=0.0002", "backbone=resnet18", "labels=hard"])
        self.assertEqual(expand(ROOT / "configs/b4.json", overrides)["B4-01"].lr, 0.0002)

    def test_extended_grid_preserves_experiments(self):
        original = expand(ROOT / "configs/b1.json", {})
        extended = expand(ROOT / "configs/b1_plus.json", {})
        self.assertEqual(len(extended), 24)
        self.assertEqual({key: extended[key] for key in original}, original)
        for offset in range(6):
            tiny = original[f"B1-{13 + offset}"]
            self.assertEqual(
                extended[f"B1-{19 + offset}"], replace(tiny, backbone="convnext_small")
            )

    def test_split_by_id_no_leakage_and_hard_soft(self):
        rows = [
            {"id_code": str(i), "diagnosis": str(y), "sha256": group, "split": split}
            for i, (y, group, split) in enumerate(
                [
                    (2, "x", "train"),
                    (3, "x", "train"),
                    (4, "y", "train"),
                    (0, "w", "tune"),
                    (1, "z", "reference"),
                ]
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "split.csv"
            write_rows(file, rows[::-1])
            cfg = Config(split_file=str(file))
            manifest = split_records(rows, cfg)
            self.assertEqual(split_records(rows, replace(cfg, seed=44)), manifest)
            indices, q = training_targets(manifest, "soft")
            self.assertEqual(indices, [0, 2])
            np.testing.assert_allclose(q[0], [0, 0, 0.5, 0.5, 0])
            np.testing.assert_allclose(cumulative(torch.tensor(q))[0], [1, 1, 0.5, 0])
            np.testing.assert_equal(training_targets(manifest, "hard")[1][0], [0, 0, 1, 0, 0])
            rows[1]["split"] = "tune"
            write_rows(file, rows)
            with self.assertRaisesRegex(ValueError, "crosses"):
                split_records(rows, cfg)

    def test_factory_and_gradients(self):
        x = torch.randn(2, 3, 64, 64)
        q = torch.eye(5)[[1, 3]]
        for backbone in (
            "resnet18",
            "efficientnet_b0",
            "convnext_tiny",
            "convnext_small",
            "example_cnn",
        ):
            cfg = Config(backbone=backbone, weights="none", head="dual")
            model = build_model(cfg)
            opt = make_optimizer(model, cfg)
            outputs = model(x)
            self.assertEqual(outputs["ce"].shape, (2, 5))
            self.assertEqual(outputs["coral"].shape, (2, 4))
            loss = loss_fn(outputs, q, cfg)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for module in (model.backbone, *model.heads.values()):
                self.assertTrue(
                    any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
                )
            opt.step()
            _, p = decode(outputs, cfg.fusion)
            self.assertTrue(torch.all(p[:, :-1] >= p[:, 1:]))
            del loss, outputs, p, model, opt

    def test_single_and_dual_head_decode(self):
        q = torch.eye(5)
        features = {"ce": q * 10, "coral": (cumulative(q) - 0.5) * 10}
        for head in ("ce", "coral", "dual"):
            cfg = Config(head=head)
            out = features if head == "dual" else {head: features[head]}
            self.assertLess(loss_fn(out, q, cfg).item(), 0.01)
            preds, _ = decode(out, 0.5)
            self.assertTrue(torch.equal(preds["prediction"], torch.arange(5)))


if __name__ == "__main__":
    unittest.main()
