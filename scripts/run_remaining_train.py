#!/usr/bin/env python3
"""Train the two remaining stretch runs: boundary-weighted loss, then 512 tiles."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from levir_cd.config import ExperimentConfig  # noqa: E402
from levir_cd.train import run_experiment  # noqa: E402

LOG = ROOT / "results" / "pending" / "gpu_progress.log"


def log(message: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def cfg(**kwargs) -> ExperimentConfig:
    config = ExperimentConfig(PROJECT_ROOT=str(ROOT), RUN_MODE="full", NUM_WORKERS=4, **kwargs)
    config.validate()
    return config


def run(role: str, config: ExperimentConfig) -> None:
    if (config.run_dir / "summary.json").is_file() and (config.run_dir / "best_model.pt").is_file():
        log(f"SKIP {role} {config.run_name}")
        return
    log(f"START {role} {config.run_name}")
    started = time.perf_counter()
    summary = run_experiment(config)
    log(
        f"DONE {role} {config.run_name} | best_val_f1={summary.get('best_val_f1')} "
        f"| minutes={(time.perf_counter() - started) / 60:.1f}"
    )


def main() -> int:
    torch.backends.cudnn.benchmark = True
    run("boundary", cfg(MODEL="unet", LOSS="bce_boundary", AUGMENT=True, SEED=1511))
    try:
        run("tile512", cfg(MODEL="unet", LOSS="bce_dice", AUGMENT=True, SEED=1511, TILE_SIZE=512))
    except torch.OutOfMemoryError:
        log("512 batch 4 ran out of memory; retrying at batch 2")
        torch.cuda.empty_cache()
        run("tile512", cfg(MODEL="unet", LOSS="bce_dice", AUGMENT=True, SEED=1511, TILE_SIZE=512, BATCH_SIZE=2))
    log("REMAINING TRAINING FINISHED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
