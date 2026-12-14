#!/usr/bin/env python3
"""E9: check the measured first-epoch loss against independently derived references.

Read-only. Nothing is retrained, re-scored or re-thresholded; the test set is
not touched. The references come from the class balance in
`results/levir_audit/class_distribution.csv`, not from any training log, so
they are an independent handle on whether the loss we logged is the loss we
think we optimised.

Three things this catches that a falling loss curve alone does not:

  * a gross label-scale problem. A first-epoch BCE below ln 2 means the
    network beat an uninformed predictor; it does not by itself prove the mask
    scale is right (E9 on mixed-mask tiles is the stronger check).
  * a loss that is not cross-entropy over the stated class balance, e.g. a
    reduction or a class weight applied by accident.
  * a rough sanity bound on the Dice term. The pure-BCE run shares
    architecture, seed and augmentation with one BCE+Dice run, but the two are
    separately trained, so subtracting their losses does NOT isolate the Dice
    term. Treat the number as context, not evidence.

What E9 does not cover: it says the objective is the one we meant to optimise,
not that the model solves the task for the right reason. The natural follow-up
is an identical-pair probe -- feed (A, A) and confirm the predicted change mask
is empty. Any mass there is a lower bound on how much of the model's output
comes from single-image texture rather than from a difference between dates.
That probe needs a forward pass, so it needs `best_model.pt`; see the
checkpoint note in `docs/REPRODUCTION.md`.

    python scripts/initial_loss_check.py
    python scripts/initial_loss_check.py --json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASS_DISTRIBUTION = ROOT / "results" / "levir_audit" / "class_distribution.csv"
EXPERIMENTS = ROOT / "results" / "experiments"

# Same architecture, seed and augmentation; only LOSS differs. The runs are
# trained separately, so the epoch-1 difference only roughly brackets the Dice
# term and does not isolate it.
BCE_RUN = "full_unet_bce_aug_seed1511_tile256"
BCE_DICE_RUN = "full_unet_bce_dice_aug_seed1511_tile256"

UNINFORMED_BCE = math.log(2.0)  # sigmoid output 0.5 everywhere
DICE_BOUNDS = (0.75, 1.0)  # Dice loss of a predictor with little mask overlap


def bernoulli_entropy(p: float) -> float:
    """BCE in nats of the best constant predictor, which outputs p everywhere."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"change rate out of range: {p}")
    return -(p * math.log(p) + (1.0 - p) * math.log1p(-p))


def change_rates(path: Path = CLASS_DISTRIBUTION) -> dict[str, float]:
    """Changed-pixel share per split, recomputed from the raw pixel counts."""
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {r["split"]: int(r["changed_pixels"]) / int(r["total_pixels"]) for r in rows}


def epoch_one(run: str) -> dict[str, float | str]:
    """First-epoch row of a run's metrics.csv, plus its configured loss."""
    run_dir = EXPERIMENTS / run
    with (run_dir / "metrics.csv").open(newline="") as fh:
        first = next(csv.DictReader(fh))
    summary = json.loads((run_dir / "summary.json").read_text())
    return {
        "run": run,
        "loss": summary["loss"],
        "train_loss": float(first["train_loss"]),
        "val_loss": float(first["val_loss"]),
        "val_f1": float(first["val_f1"]),
    }


def check() -> dict:
    rates = change_rates()
    references = {split: bernoulli_entropy(p) for split, p in rates.items()}
    bce = epoch_one(BCE_RUN)
    bce_dice = epoch_one(BCE_DICE_RUN)
    dice_component = bce_dice["train_loss"] - bce["train_loss"]

    measured = bce["train_loss"]
    constant_train = references["train"]
    checks = [
        {
            "name": "BCE is bounded by the uninformed loss",
            "detail": f"epoch-1 train BCE {measured:.4f} < ln 2 = {UNINFORMED_BCE:.4f}",
            "passed": 0.0 < measured < UNINFORMED_BCE,
            "why": "epoch 1 beat an uninformed predictor; this does not prove the mask scale",
        },
        {
            "name": "BCE beats the best constant predictor",
            "detail": (
                f"epoch-1 train BCE {measured:.4f} < H({rates['train']:.4f}) "
                f"= {constant_train:.4f}"
            ),
            "passed": measured < constant_train,
            "why": "the network learned more than the class prior inside epoch 1",
        },
        {
            "name": "Epoch-1 val F1 corroborates that",
            "detail": f"epoch-1 val F1 {bce['val_f1']:.4f} > 0",
            "passed": bce["val_f1"] > 0.0,
            "why": (
                "a constant base-rate predictor thresholds to all-'no change' "
                "at 0.5 and scores F1 = 0, so a positive F1 and a BCE below "
                "H(p) have to agree"
            ),
        },
        {
            "name": "Dice term difference is in a plausible range (not isolated)",
            "detail": (
                f"{BCE_DICE_RUN} minus {BCE_RUN} at epoch 1 = "
                f"{dice_component:.4f}, inside [{DICE_BOUNDS[0]}, {DICE_BOUNDS[1]}]"
            ),
            "passed": DICE_BOUNDS[0] <= dice_component <= DICE_BOUNDS[1],
            "why": "rough consistency only; separately trained runs do not isolate the Dice term",
        },
    ]
    return {
        "change_rates": rates,
        "constant_predictor_bce": references,
        "uninformed_bce": UNINFORMED_BCE,
        "bce_run": bce,
        "bce_dice_run": bce_dice,
        "dice_component": dice_component,
        "checks": checks,
        "all_passed": all(c["passed"] for c in checks),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    args = ap.parse_args()

    result = check()
    if args.json:
        print(json.dumps(result, indent=2))
        return 0 if result["all_passed"] else 1

    print("E9  first-epoch loss verification (nats; all values read-only)\n")
    print("Reference BCE of a constant predictor at each split's change rate")
    print(f"{'split':>8}{'change rate':>14}{'H(p)':>10}")
    for split in ("train", "val", "test"):
        p = result["change_rates"][split]
        print(f"{split:>8}{p:>13.2%}{result['constant_predictor_bce'][split]:>10.4f}")
    print(f"{'uninformed (p = 0.5)':>32}{result['uninformed_bce']:>10.4f}")

    print("\nMeasured first epoch")
    for run in (result["bce_run"], result["bce_dice_run"]):
        print(
            f"  {run['run']:<46} loss={run['loss']:<9}"
            f" train={run['train_loss']:.4f} val={run['val_loss']:.4f}"
            f" val_f1={run['val_f1']:.4f}"
        )
    print(f"  BCE+Dice minus BCE, epoch 1{'':<19} {result['dice_component']:.4f}")

    print("\nChecks")
    for c in result["checks"]:
        print(f"  [{'pass' if c['passed'] else 'FAIL'}] {c['name']}")
        print(f"         {c['detail']}")
        print(f"         so: {c['why']}")

    print(
        "\nCaveat: the two runs are trained separately and diverge after the first\n"
        "optimiser step, so this loss difference does NOT isolate the Dice term.\n"
        "Treat it as rough context, not as evidence."
    )
    print("\nVERDICT:", "all checks passed" if result["all_passed"] else "CHECK FAILED")
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
