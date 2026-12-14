#!/usr/bin/env python3
"""Regenerate the data-driven report charts from the archived run artifacts.

The bar charts in report/figures_compressed/ were originally produced by hand,
which is how the ablation chart came to disagree with the ablation table once
those cells became three-seed means. These are rebuilt from results/ instead,
so a chart cannot drift from the number it plots.

Usage:
    python scripts/make_report_figures.py

Writes:
    report/figures_compressed/comparison_f1_bar.jpg
    report/figures_compressed/seed_variability_boxplot.jpg
    report/figures_compressed/ablation_f1_bar.jpg
    report/figures_compressed/followup_f1_bar.jpg

SD everywhere is the sample standard deviation (n - 1). Three-seed means use
only the width-16, lr 1e-3, batch 4, constant-schedule runs (glob patterns end
in _tile256, so variant suffixes cannot leak in).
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


PURPLE = "#6B4FA0"
GREY = "#8A8A8A"


def absdiff_val_f1() -> float:
    return json.loads((ROOT / "results" / "absdiff_baseline" / "summary.json").read_text())["f1"]


def comparison_chart() -> Path:
    """Validation F1: reference, three three-seed means, and the locked run."""
    locked = summary("full_unet_bce_aug_seed1511_tile256")["best_val_f1"]
    bars = [
        ("Abs-diff\n(reference)", absdiff_val_f1(), None, GREY),
        ("FC-Siam-diff\n(3 seeds)", *mean_sd("full_siamese_diff_bce_dice_aug_seed*_tile256")[:2], TERRACOTTA),
        ("FC-EF\n(3 seeds)", *mean_sd("full_unet_bce_dice_aug_seed*_tile256")[:2], TEAL),
        ("FC-Siam-conc\n(3 seeds)", *mean_sd("full_siamese_conc_bce_dice_aug_seed*_tile256")[:2], PURPLE),
        ("FC-EF + BCE\n(locked, seed 1511)", locked, None, INK),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 2.9), dpi=200)
    for i, (_, m, sd, color) in enumerate(bars):
        ax.bar(i, m, width=0.6, color=color, yerr=sd, capsize=5 if sd is not None else 0,
               ecolor=INK, error_kw={"elinewidth": 1.4})
        top = m + (sd or 0) + 0.02
        txt = f"{m:.3f} ± {sd:.3f}" if sd is not None else f"{m:.3f}"
        ax.text(i, top, txt, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=INK)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=9)
    ax.set_ylabel("Validation F1", fontsize=10.5)
    ax.set_ylim(0, 1.0)
    ax.set_title("Validation change-class F1 (BCE+Dice, aug on, unless stated)", fontsize=11.5, color=INK, pad=10)
    tidy(ax)
    fig.tight_layout()
    path = OUT / "comparison_f1_bar.jpg"
    fig.savefig(path, format="jpg", pil_kwargs={"quality": 92})
    plt.close(fig)
    return path


def seed_chart() -> Path:
    """Every seed as a dot, with the mean and sample-SD whisker, for the triad."""
    groups = [
        ("FC-EF", "full_unet_bce_dice_aug_seed*_tile256", TEAL),
        ("FC-Siam-diff", "full_siamese_diff_bce_dice_aug_seed*_tile256", TERRACOTTA),
        ("FC-Siam-conc", "full_siamese_conc_bce_dice_aug_seed*_tile256", PURPLE),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 2.7), dpi=200)
    for i, (label, pattern, color) in enumerate(groups):
        runs = seed_runs(pattern)
        vals = [r["best_val_f1"] for r in runs]
        m = statistics.fmean(vals)
        sd = statistics.stdev(vals)
        ax.errorbar(i, m, yerr=sd, fmt="none", ecolor=INK, elinewidth=1.6, capsize=8, zorder=2)
        ax.hlines(m, i - 0.28, i + 0.28, color=INK, linewidth=2, zorder=3)
        ax.scatter([i - 0.12, i, i + 0.12][: len(vals)], sorted(vals), s=46, color=color, zorder=4,
                   edgecolor="white", linewidth=0.8)
        ax.text(i + 0.34, m, f"mean {m:.3f}\nSD {sd:.3f}", va="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=10)
    ax.set_xlim(-0.6, len(groups) - 0.2)
    ax.set_ylabel("Validation F1", fontsize=10.5)
    ax.set_ylim(0.4, 0.85)
    ax.set_title("Seed spread, seeds 1511, 42, 123 (BCE+Dice, aug on); bar = mean ± sample SD",
                 fontsize=10.5, color=INK, pad=10)
    tidy(ax)
    fig.tight_layout()
    path = OUT / "seed_variability_boxplot.jpg"
    fig.savefig(path, format="jpg", pil_kwargs={"quality": 92})
    plt.close(fig)
    return path


def followup_chart() -> Path:
    """Left: E11 matched seed-1511 widths. Right: E12 and the interrupted boundary run.

    Left uses seed 1511 for both widths (BCE+Dice, aug on), so width is the only
    difference. Right compares against the locked seed-1511 BCE run. The boundary
    run was interrupted and never wrote a summary, so its bar is hatched and
    labelled indicative only.
    """
    pairs = [
        ("FC-EF", "full_unet_bce_dice_aug_seed1511_tile256", "full_unet_bce_dice_aug_seed1511_tile256_b32"),
        ("FC-Siam-diff", "full_siamese_diff_bce_dice_aug_seed1511_tile256", "full_siamese_diff_bce_dice_aug_seed1511_tile256_b32"),
        ("FC-Siam-conc", "full_siamese_conc_bce_dice_aug_seed1511_tile256", "full_siamese_conc_bce_dice_aug_seed1511_tile256_b32"),
    ]
    locked = summary("full_unet_bce_aug_seed1511_tile256")
    e12 = summary("full_unet_bce_aug_seed1511_tile256_lr0.0005_bs8_cosine")
    bnd_f1, bnd_boundary = boundary_run_best()

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.0), dpi=200, gridspec_kw={"width_ratios": [1.5, 1.1]})
    w = 0.36
    for i, (name, n16, n32) in enumerate(pairs):
        v16, v32 = summary(n16)["best_val_f1"], summary(n32)["best_val_f1"]
        a1.bar(i - w / 2 - 0.01, v16, width=w, color=TEAL, label="base=16" if i == 0 else None)
        a1.bar(i + w / 2 + 0.01, v32, width=w, color=TERRACOTTA, label="base=32" if i == 0 else None)
        a1.text(i - w / 2 - 0.01, v16 + 0.015, f"{v16:.3f}", ha="center", fontsize=8.5, fontweight="bold")
        a1.text(i + w / 2 + 0.01, v32 + 0.015, f"{v32:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    a1.set_xticks(range(len(pairs)))
    a1.set_xticklabels([p[0] for p in pairs], fontsize=9)
    a1.set_ylim(0, 1.0)
    a1.set_ylabel("Validation F1", fontsize=10)
    a1.set_title("E11: width, seed 1511, BCE+Dice", fontsize=10, pad=8)
    a1.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    tidy(a1)

    items = [
        ("Locked\nBCE", locked["best_val_f1"], locked["val_boundary_f1"], False),
        ("E12\nconfig", e12["best_val_f1"], e12["val_boundary_f1"], False),
        ("Boundary loss\n(interrupted)", bnd_f1, bnd_boundary, True),
    ]
    for i, (_, region, boundary, hatched) in enumerate(items):
        kw = {"hatch": "///", "edgecolor": "white"} if hatched else {}
        a2.bar(i - 0.19, region, width=0.36, color=TEAL, label="Region F1" if i == 0 else None, **kw)
        a2.bar(i + 0.19, boundary, width=0.36, color=GREY, label="Boundary F1" if i == 0 else None, **kw)
        a2.text(i - 0.19, region + 0.015, f"{region:.3f}", ha="center", fontsize=8.5, fontweight="bold")
        a2.text(i + 0.19, boundary + 0.015, f"{boundary:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    a2.set_xticks(range(len(items)))
    a2.set_xticklabels([x[0] for x in items], fontsize=8.5)
    a2.set_ylim(0, 1.18)
    a2.set_title("E12 and boundary loss, seed 1511", fontsize=10, pad=8)
    a2.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    tidy(a2)
    fig.tight_layout()
    path = OUT / "followup_f1_bar.jpg"
    fig.savefig(path, format="jpg", pil_kwargs={"quality": 92})
    plt.close(fig)
    return path


def main() -> None:
    for path in (comparison_chart(), seed_chart(), ablation_chart(), followup_chart()):
        print(f"wrote {path} ({path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
