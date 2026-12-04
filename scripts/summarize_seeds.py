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


def load_summaries(root: Path = ROOT) -> list[dict]:
    paths = sorted((root / "results" / "experiments").glob("full_*/summary.json"))
    return [json.loads(p.read_text()) for p in paths]


def config_key(summary: dict) -> tuple[str, str, bool]:
    return (summary["paper_name"], summary["loss"], bool(summary["augment"]))


def summarize(summaries: list[dict]) -> list[dict]:
    """Return one row per configuration with mean, sample SD (n-1) and seeds."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for s in summaries:
        groups[config_key(s)].append(s)

    rows = []
    for (name, loss, aug), runs in sorted(groups.items()):
        row = {
            "model": name,
            "loss": loss,
            "augment": aug,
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
        "| Model | Loss | Aug | Seeds | Val F1 (mean ± SD) | IoU | P | R | Bnd F1 | Train min |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        sd = r["best_val_f1_sd"]
        f1 = f"{r['best_val_f1_mean']:.3f}" + (f" ± {sd:.3f}" if sd is not None else "")
        lines.append(
            f"| {r['model']} | {r['loss']} | {r['augment']} | {', '.join(map(str, r['seeds']))} "
            f"| {f1} | {r['val_iou_mean']:.3f} | {r['val_precision_mean']:.3f} "
            f"| {r['val_recall_mean']:.3f} | {r['val_boundary_f1_mean']:.3f} "
            f"| {r['train_minutes_mean']:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    print(to_markdown(summarize(load_summaries())))
    print("\nSD is the sample standard deviation (n - 1). Single-seed rows show no SD.")


if __name__ == "__main__":
    main()
