#!/usr/bin/env python3
"""Collect every number the slide deck shows into presentation/deck_data.json.

Read-only. Nothing is retrained or re-scored. Run this after any new run lands,
then rebuild the deck, so the slides can never drift from the artifacts:

    python presentation/collect_deck_data.py
    node presentation/build_deck.js

If the locked run changes, pass the new directory name:

    python presentation/collect_deck_data.py --locked-run <dirname>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as stats
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "results" / "experiments"
LOCKED = ROOT / "results" / "locked_test"
AUDIT = ROOT / "results" / "levir_audit"
OUT = Path(__file__).resolve().parent / "deck_data.json"

DEFAULT_LOCKED_RUN = "full_unet_bce_aug_seed1511_tile256"
PRINCIPAL = {
    "FC-EF": "full_unet_bce_dice_aug_seed*_tile256",
    "FC-Siam-diff": "full_siamese_diff_bce_dice_aug_seed*_tile256",
}


def load(run: str) -> dict:
    return json.loads((EXP / run / "summary.json").read_text())


def first_epoch(run: str) -> dict:
    with (EXP / run / "metrics.csv").open(newline="") as fh:
        return next(csv.DictReader(fh))


def group(pattern: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(EXP.glob(pattern + "/summary.json"))]


def spread(runs: list[dict], field: str) -> dict:
    vals = [r[field] for r in runs]
    return {
        "mean": round(stats.mean(vals), 4),
        "sd": round(stats.stdev(vals), 4) if len(vals) > 1 else None,
        "n": len(vals),
        "values": [round(v, 4) for v in vals],
        "seeds": sorted(r["seed"] for r in runs),
    }


def change_rates() -> dict:
    with (AUDIT / "class_distribution.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {
        r["split"]: {
            "pairs": int(r["valid_pairs"]),
            "changed_pct": round(int(r["changed_pixels"]) / int(r["total_pixels"]) * 100, 2),
            "tiles": int(r["total_pixels"]) // (256 * 256),
        }
        for r in rows
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--locked-run", default=DEFAULT_LOCKED_RUN)
    args = ap.parse_args()

    locked_dir = LOCKED / args.locked_run
    locked = json.loads((locked_dir / "summary.json").read_text())
    strata = json.loads((locked_dir / "error_strata.json").read_text())
    absdiff = json.loads((ROOT / "results" / "absdiff_baseline" / "summary.json").read_text())
    env = json.loads((ROOT / "results" / "environment.json").read_text())

    all_runs = [json.loads(p.read_text()) for p in sorted(EXP.glob("*/summary.json"))]
    total_min = sum(r["total_minutes"] for r in all_runs)

    # Pixel confusion matrix for the locked read.
    with (locked_dir / "per_image_test_metrics.csv").open(newline="") as fh:
        per_tile = list(csv.DictReader(fh))
    tp = sum(int(r["tp"]) for r in per_tile)
    fp = sum(int(r["fp"]) for r in per_tile)
    fn = sum(int(r["fn"]) for r in per_tile)
    total_px = int(locked["n_tiles"]) * 256 * 256
    tn = total_px - tp - fp - fn
    zero_f1 = sum(1 for r in per_tile if float(r["f1"]) == 0.0)

    rates = change_rates()
    train_p = rates["train"]["changed_pct"] / 100.0
    bce_run = "full_unet_bce_aug_seed1511_tile256"
    dice_run = "full_unet_bce_dice_aug_seed1511_tile256"
    ep1_bce = float(first_epoch(bce_run)["train_loss"])
    ep1_dice = float(first_epoch(dice_run)["train_loss"])

    # Threshold-grid floor check.
    floor_hits, grid = 0, None
    for r in all_runs:
        sweep = r.get("threshold_sweep") or []
        if not sweep:
            continue
        ths = [s["threshold"] for s in sweep]
        grid = (min(ths), max(ths))
        if max(sweep, key=lambda s: s["f1"])["threshold"] == min(ths):
            floor_hits += 1

    data = {
        "generated_from": "results/ artifacts; regenerate with collect_deck_data.py",
        "locked_run": args.locked_run,
        "splits": rates,
        "absdiff": {
            "f1": round(absdiff["f1"], 3),
            "threshold": absdiff["threshold"],
            "precision": round(absdiff["precision"], 3),
            "recall": round(absdiff["recall"], 3),
        },
        "principal": {
            name: {
                "f1": spread(group(pat), "best_val_f1"),
                "runs": [
                    {
                        "seed": r["seed"],
                        "f1": round(r["best_val_f1"], 3),
                        "iou": round(r["val_iou"], 3),
                        "p": round(r["val_precision"], 3),
                        "r": round(r["val_recall"], 3),
                    }
                    for r in sorted(group(pat), key=lambda x: x["seed"])
                ],
            }
            for name, pat in PRINCIPAL.items()
        },
        "singles": {
            label: {
                "f1": round(load(run)["best_val_f1"], 3),
                "iou": round(load(run)["val_iou"], 3),
                "p": round(load(run)["val_precision"], 3),
                "r": round(load(run)["val_recall"], 3),
                "params": load(run)["parameters"],
                "latency_ms": round(load(run)["batch_one_inference_seconds"] * 1000, 2),
                "minutes": round(load(run)["total_minutes"], 1),
            }
            for label, run in {
                "FC-Siam-conc": "full_siamese_conc_bce_dice_aug_seed1511_tile256",
                "FC-EF BCE": bce_run,
                "FC-EF BCE+Dice": dice_run,
                "FC-EF no-aug": "full_unet_bce_dice_noaug_seed1511_tile256",
                "FC-Siam-diff": "full_siamese_diff_bce_dice_aug_seed1511_tile256",
            }.items()
        },
        "locked": {
            "f1": round(locked["test_f1"], 3),
            "iou": round(locked["test_iou"], 3),
            "precision": round(locked["test_precision"], 3),
            "recall": round(locked["test_recall"], 3),
            "boundary_f1": round(locked["test_boundary_f1"], 3),
            "accuracy": round(locked["test_accuracy"], 3),
            "n_tiles": locked["n_tiles"],
            "params": locked["parameters"],
            "ci": [locked["bootstrap_ci"]["ci_lower"], locked["bootstrap_ci"]["ci_upper"]],
            "ci_draws": locked["bootstrap_ci"]["n_bootstrap"],
            "test_set_touched": locked["test_set_touched"],
            "retuned_after_test": locked["retuned_after_test"],
        },
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "total": total_px,
                      "fp_rate_pct": round(fp / (fp + tn) * 100, 2),
                      "recall_pct": round(tp / (tp + fn) * 100, 1)},
        "strata": {
            "empty_n": strata["strata"]["empty"]["n"],
            "empty_fa_pct": round(strata["strata"]["empty"]["false_alarm_tile_rate"] * 100, 1),
            "empty_fa_n": strata["strata"]["empty"]["n_false_alarm_tiles"],
            "small_n": strata["strata"]["small_1_to_256"]["n"],
            "small_f1": round(strata["strata"]["small_1_to_256"]["pooled_f1"], 3),
            "small_recall": round(strata["strata"]["small_1_to_256"]["pooled_recall"], 3),
            "large_n": strata["strata"]["large_gt_256"]["n"],
            "large_f1": round(strata["strata"]["large_gt_256"]["pooled_f1"], 3),
            "all_pooled_f1": round(strata["strata"]["all"]["pooled_f1"], 3),
            "all_mean_tile_f1": round(strata["strata"]["all"]["mean_tile_f1"], 3),
            "zero_f1_tiles": zero_f1,
            "zero_f1_pct": round(zero_f1 / len(per_tile) * 100, 1),
        },
        "compute": {
            "gpu": env["training_runs"]["gpu_sku"],
            "gpu_mem_mib": env["training_runs"]["gpu_memory_mib"],
            "cuda": env["training_runs"]["cuda_version"],
            "torch": env["training_runs"]["torch_version_training"],
            "python": env["training_runs"]["python_version_training"],
            "n_runs": len(all_runs),
            "total_minutes": round(total_min, 1),
            "gpu_hours": round(total_min / 60, 1),
            "mean_minutes": round(total_min / len(all_runs), 1),
            "min_minutes": round(min(r["total_minutes"] for r in all_runs), 1),
            "max_minutes": round(max(r["total_minutes"] for r in all_runs), 1),
        },
        "e9": {
            "h_train": round(-(train_p * math.log(train_p)
                               + (1 - train_p) * math.log1p(-train_p)), 3),
            "ln2": round(math.log(2.0), 3),
            "measured_ep1_bce": round(ep1_bce, 3),
            "dice_component": round(ep1_dice - ep1_bce, 3),
            "ep1_val_f1": round(float(first_epoch(bce_run)["val_f1"]), 3),
        },
        "threshold_grid": {"low": grid[0] if grid else None,
                           "high": grid[1] if grid else None,
                           "floor_hits": floor_hits,
                           "n_runs": len(all_runs)},
    }

    OUT.write_text(json.dumps(data, indent=2))
    print(f"wrote {OUT}")
    print(f"  locked test F1 {data['locked']['f1']}  CI {data['locked']['ci']}")
    print(f"  FC-EF {data['principal']['FC-EF']['f1']['mean']} "
          f"+/- {data['principal']['FC-EF']['f1']['sd']}")
    print(f"  compute {data['compute']['gpu_hours']} GPU-h over {data['compute']['n_runs']} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
