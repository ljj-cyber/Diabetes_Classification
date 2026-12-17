"""Download or check the course split of the APTOS images."""

import csv
from pathlib import Path

import kagglehub

DATA = Path(__file__).resolve().parent / "data"
COMPETITION = "ml2026teamhw3"


def check_split(folder, manifest, count):
    with (DATA / manifest).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    names = {row["id_code"] for row in rows}
    images = {p.name for p in (DATA / folder).glob("*.png") if p.stat().st_size}
    if len(rows) != count or len(names) != count or images != names:
        raise ValueError(f"{folder} 与 {manifest} 不匹配，应有 {count} 张不同的图片")
    if folder == "train_images" and any(
        row["diagnosis"] not in {"0", "1", "2", "3", "4"} for row in rows
    ):
        raise ValueError(f"{manifest} 中存在无效的 diagnosis")


def main():
    if not DATA.exists() or not any(DATA.iterdir()):
        kagglehub.competition_download(COMPETITION, output_dir=str(DATA))
    check_split("train_images", "student_train.csv", 2929)
    check_split("test_images", "sample_submission.csv", 733)
    print(f"校验通过，训练集 2929 张，测试集 733 张。数据目录 {DATA}")


if __name__ == "__main__":
    main()
