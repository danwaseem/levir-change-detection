#!/usr/bin/env python3
"""Group the full_* runs by configuration and print mean and sample SD per metric.

Read-only: it only reads results/experiments/full_*/summary.json and prints a
Markdown table. Nothing under results/ is written or changed.

    python scripts/summarize_seeds.py
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["best_val_f1", "val_iou", "val_precision", "val_recall", "val_boundary_f1"]


# Training settings that make a run a different configuration, not another seed.
# Defaults are the values of the original nine-run matrix.
VARIANT_FIELDS = {"BASE_CHANNELS": 16, "LEARNING_RATE": 1e-3, "BATCH_SIZE": 4, "USE_COSINE": False}


def load_summaries(root: Path = ROOT) -> list[dict]:
    summaries = []
    for path in sorted((root / "results" / "experiments").glob("full_*/summary.json")):
        summary = json.loads(path.read_text())
        config_path = path.parent / "config.json"
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        summary["_variant"] = {k: config.get(k, v) for k, v in VARIANT_FIELDS.items()}
        summaries.append(summary)
    return summaries


def variant_label(variant: dict) -> str:
    """Short label for settings that differ from the original matrix; '' when none do."""
    parts = []
    if variant.get("BASE_CHANNELS", 16) != 16:
        parts.append(f"width {variant['BASE_CHANNELS']}")
    if abs(float(variant.get("LEARNING_RATE", 1e-3)) - 1e-3) > 1e-12:
        parts.append(f"lr {variant['LEARNING_RATE']:g}")
    if variant.get("BATCH_SIZE", 4) != 4:
        parts.append(f"batch {variant['BATCH_SIZE']}")
    if variant.get("USE_COSINE", False):
        parts.append("cosine")
    return ", ".join(parts)


def config_key(summary: dict) -> tuple[str, str, bool, str]:
    variant = summary.get("_variant", {})
    return (summary["paper_name"], summary["loss"], bool(summary["augment"]), variant_label(variant))


def summarize(summaries: list[dict]) -> list[dict]:
    """Return one row per configuration with mean, sample SD (n-1) and seeds."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for s in summaries:
        groups[config_key(s)].append(s)

    rows = []
    for (name, loss, aug, variant), runs in sorted(groups.items()):
        row = {
            "model": name,
            "loss": loss,
            "augment": aug,
            "variant": variant,
            "seeds": sorted(r["seed"] for r in runs),
            "train_minutes_mean": statistics.mean(r["total_minutes"] for r in runs),
        }
        for m in METRICS:
            values = [float(r[m]) for r in runs]
            row[f"{m}_mean"] = statistics.mean(values)
            row[f"{m}_sd"] = statistics.stdev(values) if len(values) > 1 else None
        rows.append(row)
    return rows


def to_markdown(rows: list[dict]) -> str:
    lines = [
        "| Model | Loss | Aug | Variant | Seeds | Val F1 (mean ± SD) | IoU | P | R | Bnd F1 | Train min |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        sd = r["best_val_f1_sd"]
        f1 = f"{r['best_val_f1_mean']:.3f}" + (f" ± {sd:.3f}" if sd is not None else "")
        lines.append(
            f"| {r['model']} | {r['loss']} | {r['augment']} | {r['variant'] or 'original'} "
            f"| {', '.join(map(str, r['seeds']))} "
            f"| {f1} | {r['val_iou_mean']:.3f} | {r['val_precision_mean']:.3f} "
            f"| {r['val_recall_mean']:.3f} | {r['val_boundary_f1_mean']:.3f} "
            f"| {r['train_minutes_mean']:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    print(to_markdown(summarize(load_summaries())))
    print("\nSD is the sample standard deviation (n - 1). Single-seed rows show no SD.")
    print("Variant 'original' is the original matrix setting: width 16, lr 1e-3, batch 4, no cosine.")
    print("Train minutes mix two GPUs (RTX 4090 for the nine-run matrix, RTX 5080 Laptop for E10-E12).")


if __name__ == "__main__":
    main()
