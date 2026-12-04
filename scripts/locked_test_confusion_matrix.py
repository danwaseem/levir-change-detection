#!/usr/bin/env python3
"""Print the pooled pixel confusion matrix for the locked test run.

Read-only: sums TP/FP/FN from per_image_test_metrics.csv and derives TN from
the known pixel count (n_tiles x 256 x 256). Nothing is re-scored and the test
set is not touched again.

    python scripts/locked_test_confusion_matrix.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "locked_test" / "full_unet_bce_aug_seed1511_tile256"
TILE_PIXELS = 256 * 256


def confusion_counts(run_dir: Path = RUN) -> dict[str, int]:
    per_tile = pd.read_csv(run_dir / "per_image_test_metrics.csv")
    summary = json.loads((run_dir / "summary.json").read_text())
    total = int(summary["n_tiles"]) * TILE_PIXELS
    tp, fp, fn = (int(per_tile[c].sum()) for c in ("tp", "fp", "fn"))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": total - tp - fp - fn, "total": total}


def main() -> None:
    c = confusion_counts()
    pos, neg = c["tp"] + c["fn"], c["fp"] + c["tn"]
    precision = c["tp"] / (c["tp"] + c["fp"])
    recall = c["tp"] / pos
    f1 = 2 * c["tp"] / (2 * c["tp"] + c["fp"] + c["fn"])
    print("Locked test pixel confusion matrix (rows = truth)")
    print(f"{'':>20}{'pred change':>22}{'pred no change':>22}")
    print(f"{'changed':>20}{c['tp']:>14,} ({c['tp']/pos:5.1%}){c['fn']:>14,} ({c['fn']/pos:5.1%})")
    print(f"{'unchanged':>20}{c['fp']:>14,} ({c['fp']/neg:5.1%}){c['tn']:>14,} ({c['tn']/neg:5.1%})")
    print(f"\nTotal pixels {c['total']:,} | P {precision:.4f} | R {recall:.4f} | F1 {f1:.4f}")


if __name__ == "__main__":
    main()
