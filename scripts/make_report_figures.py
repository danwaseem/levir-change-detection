#!/usr/bin/env python3
"""Regenerate the data-driven report charts from the archived run artifacts.

The bar charts in report/figures_compressed/ were originally produced by hand,
which is how the ablation chart came to disagree with the ablation table once
those cells became three-seed means. These are rebuilt from results/ instead,
so a chart cannot drift from the number it plots.

Usage:
    python scripts/make_report_figures.py

Writes:
    report/figures_compressed/ablation_f1_bar.jpg
    report/figures_compressed/followup_f1_bar.jpg
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "results" / "experiments"
OUT = ROOT / "report" / "figures_compressed"

# Validated with the dataviz palette checker (light surface, categorical):
# lightness band, chroma floor, CVD separation, normal-vision floor, contrast.
TEAL = "#0A8FA8"
TERRACOTTA = "#CC5F1E"
INK = "#1A1A1A"
MUTED = "#5A5A5A"
GRID = "#D8D8D8"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})


def summary(name: str) -> dict:
    return json.loads((EXP / name / "summary.json").read_text())


def seed_runs(pattern: str) -> list[dict]:
    runs = [summary(d.name) for d in sorted(EXP.glob(pattern)) if (d / "summary.json").exists()]
    if not runs:
        raise SystemExit(f"no runs matched {pattern}")
    return runs


def mean_sd(pattern: str, field: str = "best_val_f1") -> tuple[float, float, int]:
    vals = [r[field] for r in seed_runs(pattern)]
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return statistics.fmean(vals), sd, len(vals)


def boundary_run_best() -> tuple[float, float]:
    """The boundary-loss run never wrote a summary, so read its metrics.csv."""
    rows = list(csv.DictReader(
        (EXP / "full_unet_bce_boundary_aug_seed1511_tile256" / "metrics.csv").open()
    ))
    best = max(rows, key=lambda r: float(r["val_f1"]))
    return float(best["val_f1"]), float(best["val_boundary_f1"])


def tidy(ax) -> None:
    """Recessive frame: horizontal grid only, no top/right spines."""
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.xaxis.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(length=0)


def ablation_chart() -> Path:
    """One series (val F1) over three one-factor settings, with seed spread.

    Single series, so one hue and no legend; the SD error bars are the point of
    the figure and are what the old hand-made version lacked.
    """
    bars = [
        ("BCE+Dice\naug on (ref.)", "full_unet_bce_dice_aug_seed*_tile256"),
        ("BCE only\naug on", "full_unet_bce_aug_seed*_tile256"),
        ("BCE+Dice\naug off", "full_unet_bce_dice_noaug_seed*"),
    ]
    labels, means, sds = [], [], []
    for label, pattern in bars:
        m, sd, n = mean_sd(pattern)
        if n != 3:
            raise SystemExit(f"expected 3 seeds for {pattern}, found {n}")
        labels.append(label)
        means.append(m)
        sds.append(sd)

    fig, ax = plt.subplots(figsize=(7.0, 2.9), dpi=200)
    x = range(len(labels))
    ax.bar(x, means, width=0.56, color=TEAL,
           yerr=sds, capsize=5, ecolor=INK, error_kw={"elinewidth": 1.4})
    for i, (m, sd) in enumerate(zip(means, sds)):
        ax.text(i, m + sd + 0.022, f"{m:.3f} ± {sd:.3f}",
                ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=INK)

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Validation F1", fontsize=10.5)
    ax.set_ylim(0, 1.0)
    ax.set_title("FC-EF one-factor ablations, three seeds each",
                 fontsize=12, color=INK, pad=10)
    tidy(ax)
    fig.tight_layout()
    path = OUT / "ablation_f1_bar.jpg"
    fig.savefig(path, format="jpg", pil_kwargs={"quality": 92})
    plt.close(fig)
    return path


def followup_chart() -> Path:
    """Two series (region F1, boundary F1) across the post-freeze runs.

    Both series are F1 on the same 0-1 scale, so they share one axis. Two
    series means a legend, and every bar is also directly labelled.
    """
    locked = summary("full_unet_bce_aug_seed1511_tile256")
    b32 = summary("full_unet_bce_dice_aug_seed1511_tile256_b32")
    e12 = summary("full_unet_bce_aug_seed1511_tile256_lr0.0005_bs8_cosine")
    bnd_f1, bnd_boundary = boundary_run_best()

    groups = [
        ("Locked\nFC-EF+BCE", locked["best_val_f1"], locked["val_boundary_f1"]),
        ("E11\nbase=32", b32["best_val_f1"], b32["val_boundary_f1"]),
        ("Boundary loss\n(indicative)", bnd_f1, bnd_boundary),
        ("E12\noptimizer", e12["best_val_f1"], e12["val_boundary_f1"]),
    ]

    fig, ax = plt.subplots(figsize=(7.4, 3.0), dpi=200)
    w = 0.36
    gap = 0.012  # surface gap between the two fills
    for i, (_, region, boundary) in enumerate(groups):
        ax.bar(i - w / 2 - gap, region, width=w, color=TEAL,
               label="Region F1" if i == 0 else None)
        ax.bar(i + w / 2 + gap, boundary, width=w, color=TERRACOTTA,
               label="Boundary F1" if i == 0 else None)
        ax.text(i - w / 2 - gap, region + 0.02, f"{region:.3f}",
                ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=INK)
        ax.text(i + w / 2 + gap, boundary + 0.02, f"{boundary:.3f}",
                ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=INK)

    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=9.5)
    ax.set_ylabel("Validation F1", fontsize=10.5)
    ax.set_ylim(0, 1.0)
    ax.set_title("After the freeze: edges improve faster than regions",
                 fontsize=12, color=INK, pad=10)
    ax.legend(frameon=False, fontsize=10, loc="upper left", ncol=2)
    tidy(ax)
    fig.tight_layout()
    path = OUT / "followup_f1_bar.jpg"
    fig.savefig(path, format="jpg", pil_kwargs={"quality": 92})
    plt.close(fig)
    return path


def main() -> None:
    for path in (ablation_chart(), followup_chart()):
        print(f"wrote {path} ({path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
