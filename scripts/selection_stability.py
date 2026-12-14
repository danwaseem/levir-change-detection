#!/usr/bin/env python3
"""FM3 check: how unstable is best-epoch selection, and does the 0.5 threshold cost F1?

Read-only on results/: it reads every results/experiments/full_*/metrics.csv and,
for runs whose post-training analysis used best_model.pt, threshold_sweep.json.
It writes results/pending/fm3_selection_stability.json and prints Markdown.
No dataset, GPU or retraining is needed.

    python scripts/selection_stability.py

Epoch statistics skip the first WARMUP_EPOCHS epochs, where every run is still
climbing. The threshold sweep is a validation analysis only: the locked model
keeps threshold 0.5, and legacy runs whose sweep came from last-epoch weights
are left out.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WARMUP_EPOCHS = 5
OUTPUT = ROOT / "results" / "pending" / "fm3_selection_stability.json"

# The FM3 test compares the locked recipe with the same seed at lr 5e-4, batch 8, cosine.
BASELINE_RUN = "full_unet_bce_aug_seed1511_tile256"
STABILIZED_RUN = "full_unet_bce_aug_seed1511_tile256_lr0.0005_bs8_cosine"


def epoch_f1(metrics_path: Path) -> list[float]:
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        return [float(row["val_f1"]) for row in csv.DictReader(handle)]


def epoch_stats(f1: list[float], warmup: int = WARMUP_EPOCHS) -> dict:
    """Spread of validation F1 after warm-up, plus the largest single-epoch drop."""
    settled = f1[warmup:]
    if len(settled) < 2:
        raise ValueError(f"need more than {warmup + 1} epochs, got {len(f1)}")
    drops = [prev - cur for prev, cur in zip(f1, f1[1:])]
    return {
        "epochs": len(f1),
        "best_epoch": f1.index(max(f1)) + 1,
        "best_f1": max(f1),
        "settled_range": max(settled) - min(settled),
        "settled_sd": statistics.stdev(settled),
        "max_epoch_drop": max(drops),
    }


def best_threshold(run_dir: Path) -> dict | None:
    """Best validation threshold, only when the sweep was run on best_model.pt."""
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if not str(summary.get("analysis_checkpoint") or "").startswith("best_model.pt"):
        return None
    sweep = summary.get("threshold_sweep") or []
    at_half = next((x for x in sweep if abs(float(x["threshold"]) - 0.5) < 1e-9), None)
    if not sweep or at_half is None:
        return None
    top = max(sweep, key=lambda x: float(x["f1"]))
    return {
        "best_threshold": float(top["threshold"]),
        "f1_at_best": float(top["f1"]),
        "f1_at_0.5": float(at_half["f1"]),
        "gain_over_0.5": float(top["f1"]) - float(at_half["f1"]),
    }


def analyse(root: Path = ROOT) -> dict:
    runs = {}
    for metrics_path in sorted((root / "results" / "experiments").glob("full_*/metrics.csv")):
        run_dir = metrics_path.parent
        if not (run_dir / "summary.json").is_file():
            continue  # unfinished run, e.g. the interrupted boundary-loss run
        row = epoch_stats(epoch_f1(metrics_path))
        row["threshold"] = best_threshold(run_dir)
        runs[run_dir.name] = row

    comparison = None
    if BASELINE_RUN in runs and STABILIZED_RUN in runs:
        base, stab = runs[BASELINE_RUN], runs[STABILIZED_RUN]
        comparison = {
            "baseline": BASELINE_RUN,
            "stabilized": STABILIZED_RUN,
            "settled_sd": [base["settled_sd"], stab["settled_sd"]],
            "settled_range": [base["settled_range"], stab["settled_range"]],
            "max_epoch_drop": [base["max_epoch_drop"], stab["max_epoch_drop"]],
            "best_f1": [base["best_f1"], stab["best_f1"]],
        }
    gains = [r["threshold"]["gain_over_0.5"] for r in runs.values() if r["threshold"]]
    return {
        "id": "FM3",
        "question": "Is best-epoch selection noisy, and does a tuned threshold beat 0.5 on validation?",
        "warmup_epochs_skipped": WARMUP_EPOCHS,
        "runs": runs,
        "lr_batch_cosine_comparison": comparison,
        "threshold_runs_checked": len(gains),
        "max_threshold_gain_over_0.5": max(gains) if gains else None,
        "note": (
            "Validation only. The threshold sweep covers runs analysed on best_model.pt; "
            "legacy runs and the locked model's sweep need the dataset and are not included."
        ),
    }


def to_markdown(result: dict) -> str:
    lines = [
        f"| Run | Epochs | Best epoch | Best F1 | F1 SD (epoch > {WARMUP_EPOCHS}) | F1 range | "
        "Largest drop | Best thr. | F1 gain vs 0.5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in result["runs"].items():
        thr = r["threshold"]
        lines.append(
            f"| {name} | {r['epochs']} | {r['best_epoch']} | {r['best_f1']:.3f} "
            f"| {r['settled_sd']:.3f} | {r['settled_range']:.3f} | {r['max_epoch_drop']:.3f} "
            f"| {thr['best_threshold']:.1f} | {thr['gain_over_0.5']:+.3f} |"
            if thr
            else f"| {name} | {r['epochs']} | {r['best_epoch']} | {r['best_f1']:.3f} "
            f"| {r['settled_sd']:.3f} | {r['settled_range']:.3f} | {r['max_epoch_drop']:.3f} | n/a | n/a |"
        )
    return "\n".join(lines)


def main() -> int:
    result = analyse()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(to_markdown(result))
    comp = result["lr_batch_cosine_comparison"]
    if comp:
        print(
            "\nLocked recipe vs lr 5e-4 / batch 8 / cosine (seed 1511): "
            f"F1 SD {comp['settled_sd'][0]:.3f} -> {comp['settled_sd'][1]:.3f}, "
            f"largest drop {comp['max_epoch_drop'][0]:.3f} -> {comp['max_epoch_drop'][1]:.3f}"
        )
    print(f"\nWrote {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
