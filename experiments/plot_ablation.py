"""Plot the matched Tiny ablation from SEARCH_RUNS.csv. Optional dependency: matplotlib."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

DOCS = Path(__file__).resolve().parents[1] / "docs"


def draw():
    with (DOCS / "SEARCH_RUNS.csv").open(encoding="utf-8-sig") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["id"][:2] in {"B1", "B2"} and r["backbone"] == "convnext_tiny"
        ]
    assert len(rows) == 18
    data = {(r["head"], r["labels"], int(r["seed"])): r for r in rows}
    arms = [(h, t) for h in ("ce", "coral", "dual") for t in ("hard", "soft")]
    ink, gray = "#132F45", "#49677B"
    colors = ["#006D74", "#D26926", "#6658BD"]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7))
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.13, top=0.75, wspace=0.15)
    fig.text(
        0.04,
        0.89,
        "ConvNeXt-Tiny   /   Matched ablations",
        color=ink,
        size=16,
        weight="bold",
    )
    handles = [
        Line2D([], [], marker=mark, ls="", ms=7, color=color, label=f"Seed {seed}")
        for seed, color, mark in zip((42, 43, 44), colors, "os^")
    ]
    handles.append(
        Line2D([], [], marker="|", ls="", color=ink, ms=13, mew=2, label="Mean")
    )
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.967),
        ncol=4,
        frameon=False,
        handletextpad=0.2,
        columnspacing=1.0,
        labelcolor=gray,
    )
    for ax, key, title in zip(axes, ("qwk", "macro_f1"), ("QWK", "Macro-F1")):
        ax.set_title(title, loc="left", color=ink, fontsize=12, weight="bold", pad=9)
        ax.set_ylim(5.5, -0.5)
        ax.set_yticks(range(6), [f"{h.upper()}   /   {t}" for h, t in arms])
        ax.tick_params(length=0, labelleft=ax == axes[0], colors=gray, pad=8)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#DFE8ED", zorder=0, lw=0.8)
        ax.margins(x=0.10)
        ax.locator_params(axis="x", nbins=6)
        ax.axhspan(1.5, 3.5, color="#F3F7F9", zorder=0)
        for i, (head, label) in enumerate(arms):
            scores = [float(data[head, label, seed][key]) for seed in (42, 43, 44)]
            ax.hlines(i, min(scores), max(scores), lw=2, color="#B4C6D2")
            for j, value in enumerate(scores):
                ax.scatter(
                    value,
                    i + (j - 1) * 0.125,
                    c=colors[j],
                    s=50,
                    marker="os^"[j],
                    zorder=3,
                    edgecolors="white",
                    linewidths=0.7,
                )
            ax.vlines(mean(scores), i - 0.30, i + 0.30, lw=1.9, color=ink, zorder=4)
    fig.savefig(DOCS / "SEARCH_ABLATION.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
