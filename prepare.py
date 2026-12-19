"""Build a deterministic RGB cache and exact duplicate groups for APTOS."""
import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps

DATA = Path(__file__).resolve().parent / "data"


def cache_image(path, size):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    with Image.open(BytesIO(raw)) as src:
        image = src.convert("RGB")
    # Keep the full bright field, including a margin around the fundus.
    gray = image.convert("L")
    bbox = gray.point(lambda x: 255 if x > 8 else 0).getbbox()
    if bbox:
        left, top, right, bottom = bbox
        pad = round(min(image.size) * 0.02)
        image = image.crop((max(0, left - pad), max(0, top - pad),
                            min(image.width, right + pad), min(image.height, bottom + pad)))
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    rgb = ImageOps.pad(image, (size, size), color="black")
    return digest, rgb.tobytes()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def prepare(size, workers):
    cache = DATA / f"rgb_v1_{size}"
    rows = []
    paths = []
    for source, folder, count in [("student_train.csv", "train_images", 2929),
                                  ("sample_submission.csv", "test_images", 733)]:
        split = read_csv(DATA / source)
        if len(split) != count or len({r["id_code"] for r in split}) != count:
            raise ValueError(f"Expected {count} unique IDs in {source}")
        rows.extend(split)
        paths.extend(DATA / folder / r["id_code"] for r in split)
    if not cache.exists():
        with TemporaryDirectory(dir=DATA, prefix="rgb_build_") as tmp:
            # Sequential writes keep the cache efficient on shared storage.
            with (Path(tmp) / "rgb.bin").open("wb") as f, ThreadPoolExecutor(max(1, workers)) as pool:
                for start in range(0, len(paths), 128):
                    batch = paths[start:start + 128]
                    results = pool.map(lambda p: cache_image(p, size), batch)
                    for idx, (digest, pixels) in enumerate(results, start):
                        rows[idx]["sha256"] = digest
                        f.write(pixels)
                    print(f"RGB cache {start + len(batch)}/{len(paths)}", flush=True)
            with (Path(tmp) / "index.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["id_code", "diagnosis", "sha256"])
                writer.writeheader()
                writer.writerows(rows)
            # Publish only a complete directory. A concurrent builder can win.
            if not cache.exists():
                Path(tmp).rename(cache)
    indexed = read_csv(cache / "index.csv")
    if [r["id_code"] for r in indexed] != [r["id_code"] for r in rows]:
        raise ValueError(f"Dataset IDs changed, move {cache} aside and rebuild")
    for row, entry in zip(rows, indexed):
        row["sha256"] = entry["sha256"]
    pixels = np.memmap(cache / "rgb.bin", mode="r", dtype=np.uint8,
                       shape=(len(rows), size, size, 3))
    return pixels, rows[:2929], rows[2929:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    pixels, train, test = prepare(args.size, args.workers)
    print("Cached", pixels.shape, "training hashes", len({r["sha256"] for r in train}))
