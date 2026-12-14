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
    "FC-Siam-conc": "full_siamese_conc_bce_dice_aug_seed*_tile256",
    "FC-EF BCE": "full_unet_bce_aug_seed*_tile256",
    "FC-EF no-aug": "full_unet_bce_dice_noaug_seed*_tile256",
}
# Follow-up runs added after the locked read; reported separately, never averaged
# into the groups above. The glob patterns end in _tile256 so variant suffixes
# (_b32, _lr..._cosine) cannot leak into a seed mean.
FOLLOWUP = {
    "FC-EF b32": "full_unet_bce_dice_aug_seed1511_tile256_b32",
    "FC-Siam-diff b32": "full_siamese_diff_bce_dice_aug_seed1511_tile256_b32",
    "FC-Siam-conc b32": "full_siamese_conc_bce_dice_aug_seed1511_tile256_b32",
    "FC-EF E12": "full_unet_bce_aug_seed1511_tile256_lr0.0005_bs8_cosine",
}
# The nine-run matrix and the follow-ups used different GPUs, so their wall-clock
# and latency are not comparable and must never be pooled into one mean.
MATRIX_RUNS = 9


def load(run: str) -> dict:
    return json.loads((EXP / run / "summary.json").read_text())


def first_epoch(run: str) -> dict:
    with (EXP / run / "metrics.csv").open(newline="") as fh:
        return next(csv.DictReader(fh))


def group(pattern: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(EXP.glob(pattern + "/summary.json"))]


def spread(runs: list[dict], field: str) -> dict:
    # Values and seeds in the same (seed) order. Mean kept at 6 decimals so a
    # later toFixed(3) cannot round 0.718499 up to 0.719.
    runs = sorted(runs, key=lambda r: r["seed"])
    vals = [r[field] for r in runs]
    return {
        "mean": round(stats.mean(vals), 6),
        "sd": round(stats.stdev(vals), 4) if len(vals) > 1 else None,  # sample SD (n-1)
        "n": len(vals),
        "values": [round(v, 4) for v in vals],
        "seeds": [r["seed"] for r in runs],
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
    # The original matrix is identified by the training host recorded in its
    # config (the university CUDA lab, PROJECT_ROOT=/app/dl), not by folder
    # name: the E10 seed runs reuse the plain _tile256 naming but ran later on
    # a different GPU, so wall-clock and latency must not be pooled with them.
    def on_lab_gpu(run_dir):
        cfg = json.loads((run_dir / "config.json").read_text())
        return str(cfg.get("PROJECT_ROOT", "")).startswith("/app/dl")

    matrix = [
        json.loads((d / "summary.json").read_text())
        for d in sorted(EXP.iterdir())
        if (d / "summary.json").exists() and on_lab_gpu(d)
    ]

    fm3 = json.loads((ROOT / "results" / "pending" / "fm3_selection_stability.json").read_text())
    cmp_ = fm3["lr_batch_cosine_comparison"]
    stability = {
        "baseline_sd": round(cmp_["settled_sd"][0], 3),
        "stabilized_sd": round(cmp_["settled_sd"][1], 3),
        "baseline_drop": round(cmp_["max_epoch_drop"][0], 3),
        "stabilized_drop": round(cmp_["max_epoch_drop"][1], 3),
        "max_threshold_gain": round(fm3["max_threshold_gain_over_0.5"], 3),
    }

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

    # Threshold-grid floor check. Legacy sweeps (nine original runs) were scored
    # on last-epoch weights; count them separately from the corrected ones.
    floor_hits, legacy_floor_hits, n_legacy, grid = 0, 0, 0, None
    for r in all_runs:
        sweep = r.get("threshold_sweep") or []
        if not sweep:
            continue
        ths = [s["threshold"] for s in sweep]
        grid = (min(ths), max(ths))
        legacy = r.get("secondary_artifacts_source") == "last_epoch_weights"
        n_legacy += legacy
        if max(sweep, key=lambda s: s["f1"])["threshold"] == min(ths):
            floor_hits += 1
            legacy_floor_hits += legacy

    # Gaps are differences of the DISPLAYED (3-decimal) means and run values, so
    # they match the numbers on the slides and in the report (e.g. 0.761 - 0.718
    # = 0.043; the unrounded difference is 0.0422).
    def mean_f1(pat: str) -> float:
        return round(stats.mean(r["best_val_f1"] for r in group(pat)), 3)

    ef_mean, diff_mean = mean_f1(PRINCIPAL["FC-EF"]), mean_f1(PRINCIPAL["FC-Siam-diff"])
    conc_mean, bce_mean = mean_f1(PRINCIPAL["FC-Siam-conc"]), mean_f1(PRINCIPAL["FC-EF BCE"])
    noaug_mean = mean_f1(PRINCIPAL["FC-EF no-aug"])
    e12_f1 = round(load(FOLLOWUP["FC-EF E12"])["best_val_f1"], 3)
    bce1511_raw = load(bce_run)["best_val_f1"]
    bce1511 = round(bce1511_raw, 3)
    pending = ROOT / "results" / "pending"
    e9o = json.loads((pending / "e9_overfit.json").read_text())
    e9m = json.loads((pending / "e9_overfit_mixed.json").read_text())
    e12_eval = json.loads((pending / "e12_eval.json").read_text())
    hash_audit_path = AUDIT / "label_hash_audit.json"
    hash_audit = json.loads(hash_audit_path.read_text()) if hash_audit_path.exists() else None
    boundary_run = EXP / "full_unet_bce_boundary_aug_seed1511_tile256" / "metrics.csv"
    boundary = None
    if boundary_run.exists():
        with boundary_run.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        best = max(rows, key=lambda r: float(r["val_f1"]))
        boundary = {"epochs_run": len(rows), "best_epoch": int(best["epoch"]),
                    "f1": round(float(best["val_f1"]), 3),
                    "boundary_f1": round(float(best["val_boundary_f1"]), 3),
                    "interrupted": not (boundary_run.parent / "summary.json").exists()}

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
            # From counts, not the 4-decimal stored rate (0.1905 would round to 19.1).
            "empty_fa_pct": round(strata["strata"]["empty"]["n_false_alarm_tiles"]
                                  / strata["strata"]["empty"]["n"] * 100, 1),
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
        "followup": {
            label: {
                "f1": round(load(run)["best_val_f1"], 3),
                "iou": round(load(run)["val_iou"], 3),
                "boundary_f1": round(load(run)["val_boundary_f1"], 3),
                "params": load(run)["parameters"],
                "minutes": round(load(run)["total_minutes"], 1),
            }
            for label, run in FOLLOWUP.items()
        },
        "stability": stability,
        "latency_same_model_ms": sorted(
            round(load(f"full_unet_bce_aug_seed{s}_tile256")["batch_one_inference_seconds"] * 1000, 2)
            for s in (42, 123, 1511)
        ),
        "compute": {
            "gpu": env["training_runs"]["gpu_sku"],
            "gpu_mem_mib": env["training_runs"]["gpu_memory_mib"],
            "cuda": env["training_runs"]["cuda_version"],
            "torch": env["training_runs"]["torch_version_training"],
            "python": env["training_runs"]["python_version_training"],
            "n_runs": len(all_runs),
            # Matrix only: the figure we are entitled to quote as one machine.
            "matrix_n_runs": len(matrix),
            "matrix_minutes": round(sum(r["total_minutes"] for r in matrix), 1),
            "matrix_gpu_hours": round(sum(r["total_minutes"] for r in matrix) / 60, 1),
            "matrix_mean_minutes": round(sum(r["total_minutes"] for r in matrix) / len(matrix), 1),
            "matrix_min_minutes": round(min(r["total_minutes"] for r in matrix), 1),
            "matrix_max_minutes": round(max(r["total_minutes"] for r in matrix), 1),
            "followup_n_runs": len(all_runs) - len(matrix),
            "followup_minutes": round(total_min - sum(r["total_minutes"] for r in matrix), 1),
            "followup_gpu": "NVIDIA GeForce RTX 5080 Laptop GPU",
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
                           "legacy_floor_hits": legacy_floor_hits,
                           "n_legacy": n_legacy,
                           "n_runs": len(all_runs)},
        "gaps": {
            "bce_minus_bcedice": round(bce_mean - ef_mean, 3),
            "noaug_minus_aug": round(noaug_mean - ef_mean, 3),
            "noaug_minus_aug_unrounded": round(stats.mean(r["best_val_f1"] for r in group(PRINCIPAL["FC-EF no-aug"]))
                                               - stats.mean(r["best_val_f1"] for r in group(PRINCIPAL["FC-EF"])), 4),
            "bce_minus_noaug": round(bce_mean - noaug_mean, 3),  # two factors differ
            "ef_minus_diff": round(ef_mean - diff_mean, 3),
            "conc_minus_ef": round(conc_mean - ef_mean, 3),
            "e12_minus_bce_seed1511": round(e12_f1 - bce1511, 3),
            "e12_minus_bce_mean": round(e12_f1 - bce_mean, 3),
        },
        "e9_original": {"n_tiles": e9o["n_real_tiles"], "positive_fraction": e9o["positive_pixel_fraction"],
                        "steps": e9o["steps"], "initial_bce": round(e9o["initial_bce"], 3),
                        "final_bce": round(e9o["final_bce"], 3), "overfit_ok": e9o["overfit_ok"]},
        "e9_mixed": {"positive_tiles": e9m["positive_tiles"], "empty_tiles": e9m["empty_tiles"],
                     "steps": e9m["steps"], "seconds": round(e9m["seconds"], 1), "runtime": e9m["runtime"],
                     "initial_bce": round(e9m["initial"]["bce"], 3), "final_bce": round(e9m["final"]["bce"], 3),
                     "initial_f1": round(e9m["initial"]["f1"], 3), "final_f1": round(e9m["final"]["f1"], 3),
                     "overfit_ok": e9m["overfit_ok"]},
        "boundary_run": boundary,
        "reproduction": {"original_val_f1": round(bce1511_raw, 5),
                         "reproduced_val_f1": round(e12_eval["tiled_f1"], 5),
                         "abs_diff": float(f"{abs(e12_eval['tiled_f1'] - bce1511_raw):.1e}"),
                         "by": "Rajesh Paruchuri (commit 1bdc94b), scripts/run_pending.py E12-eval",
                         "confirmed": "2026-12-13, Rajesh confirmed he ran it himself"},
        "audit": None if hash_audit is None else {
            "identical_empty_masks": hash_audit["duplicate_label_groups"][0]["count"],
            "identical_empty_per_split": hash_audit["duplicate_label_groups"][0]["per_split"],
            "byte_identical_images": len(hash_audit["byte_identical_image_groups"]),
            "nonbinary_masks": sum(hash_audit["masks_with_nonbinary_values"].values()),
            "nonbinary_px": hash_audit["nonbinary_pixels"],
            "nonbinary_fraction": float(f"{hash_audit['nonbinary_fraction_of_all_pixels']:.3g}"),
            "total_mask_px": hash_audit["total_mask_pixels"],
        },
    }

    OUT.write_text(json.dumps(data, indent=2))
    print(f"wrote {OUT}")
    print(f"  locked test F1 {data['locked']['f1']}  CI {data['locked']['ci']}")
    print(f"  FC-EF {data['principal']['FC-EF']['f1']['mean']} "
          f"+/- {data['principal']['FC-EF']['f1']['sd']}")
    print(f"  matrix {data['compute']['matrix_gpu_hours']} GPU-h over "
          f"{data['compute']['matrix_n_runs']} runs; "
          f"{data['compute']['followup_n_runs']} follow-up runs on a second GPU")
    print(f"  E12 {data['followup']['FC-EF E12']['f1']}  "
          f"selection SD {data['stability']['baseline_sd']} -> {data['stability']['stabilized_sd']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
