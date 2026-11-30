"""Fast checks for the read-only report helper scripts (no GPU, no dataset)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_summarize_seeds_groups_main_comparison():
    mod = _load("summarize_seeds")
    rows = {(r["model"], r["loss"], r["augment"]): r for r in mod.summarize(mod.load_summaries())}

    fc_ef = rows[("FC-EF (6-channel U-Net)", "bce_dice", True)]
    siam = rows[("FC-Siam-diff", "bce_dice", True)]
    assert fc_ef["seeds"] == [42, 123, 1511]
    assert siam["seeds"] == [42, 123, 1511]
    assert fc_ef["best_val_f1_mean"] == pytest.approx(0.7185, abs=5e-4)
    assert fc_ef["best_val_f1_sd"] == pytest.approx(0.0140, abs=5e-4)
    assert siam["best_val_f1_mean"] == pytest.approx(0.5435, abs=5e-4)
    assert siam["best_val_f1_sd"] == pytest.approx(0.0551, abs=5e-4)


def test_single_seed_rows_have_no_sd():
    mod = _load("summarize_seeds")
    single = [r for r in mod.summarize(mod.load_summaries()) if len(r["seeds"]) == 1]
    assert single, "expected the single-seed ablation runs"
    assert all(r["best_val_f1_sd"] is None for r in single)


def test_confusion_matrix_matches_locked_summary():
    mod = _load("locked_test_confusion_matrix")
    c = mod.confusion_counts()
    assert c["total"] == 2048 * 256 * 256
    assert c["tp"] + c["fp"] + c["fn"] + c["tn"] == c["total"]
    f1 = 2 * c["tp"] / (2 * c["tp"] + c["fp"] + c["fn"])
    assert f1 == pytest.approx(0.7798, abs=1e-4)
