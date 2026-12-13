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
    rows = {
        (r["model"], r["loss"], r["augment"], r["variant"]): r
        for r in mod.summarize(mod.load_summaries())
    }

    fc_ef = rows[("FC-EF (6-channel U-Net)", "bce_dice", True, "")]
    siam = rows[("FC-Siam-diff", "bce_dice", True, "")]
    assert fc_ef["seeds"] == [42, 123, 1511]
    assert siam["seeds"] == [42, 123, 1511]
    assert fc_ef["best_val_f1_mean"] == pytest.approx(0.7185, abs=5e-4)
    assert fc_ef["best_val_f1_sd"] == pytest.approx(0.0140, abs=5e-4)
    assert siam["best_val_f1_mean"] == pytest.approx(0.5435, abs=5e-4)
    assert siam["best_val_f1_sd"] == pytest.approx(0.0551, abs=5e-4)


def test_follow_up_seeds_and_variants_group_separately():
    """E10 seeds join their configuration; width-32 and lr runs never join a seed mean."""
    mod = _load("summarize_seeds")
    rows = {
        (r["model"], r["loss"], r["augment"], r["variant"]): r
        for r in mod.summarize(mod.load_summaries())
    }
    conc = rows[("FC-Siam-conc", "bce_dice", True, "")]
    bce = rows[("FC-EF (6-channel U-Net)", "bce", True, "")]
    noaug = rows[("FC-EF (6-channel U-Net)", "bce_dice", False, "")]
    for row in (conc, bce, noaug):
        assert row["seeds"] == [42, 123, 1511]
    assert conc["best_val_f1_mean"] == pytest.approx(0.7632, abs=5e-4)
    assert bce["best_val_f1_mean"] == pytest.approx(0.7700, abs=5e-4)
    assert noaug["best_val_f1_mean"] == pytest.approx(0.7607, abs=5e-4)

    wide = rows[("FC-EF (6-channel U-Net)", "bce_dice", True, "width 32")]
    lr = rows[("FC-EF (6-channel U-Net)", "bce", True, "lr 0.0005, batch 8, cosine")]
    assert wide["seeds"] == [1511] and lr["seeds"] == [1511]
    assert lr["best_val_f1_mean"] == pytest.approx(0.8656, abs=5e-4)


def test_single_seed_rows_have_no_sd():
    mod = _load("summarize_seeds")
    single = [r for r in mod.summarize(mod.load_summaries()) if len(r["seeds"]) == 1]
    assert single, "expected the single-seed ablation runs"
    assert all(r["best_val_f1_sd"] is None for r in single)


def test_bernoulli_entropy_matches_known_points():
    mod = _load("initial_loss_check")
    assert mod.bernoulli_entropy(0.5) == pytest.approx(mod.UNINFORMED_BCE)
    assert mod.bernoulli_entropy(0.0459) == pytest.approx(0.1862, abs=5e-4)
    for bad in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError):
            mod.bernoulli_entropy(bad)


def test_initial_loss_check_passes_on_saved_artifacts():
    mod = _load("initial_loss_check")
    result = mod.check()
    # Change rates are recomputed from pixel counts, not read from the report.
    assert result["change_rates"]["train"] == pytest.approx(0.0459, abs=5e-5)
    assert result["change_rates"]["test"] == pytest.approx(0.0509, abs=5e-5)
    # The measured first epoch beats the best constant predictor.
    assert result["bce_run"]["train_loss"] < result["constant_predictor_bce"]["train"]
    assert result["dice_component"] == pytest.approx(0.8801, abs=5e-4)
    assert result["all_passed"], [c for c in result["checks"] if not c["passed"]]


def test_confusion_matrix_matches_locked_summary():
    mod = _load("locked_test_confusion_matrix")
    c = mod.confusion_counts()
    assert c["total"] == 2048 * 256 * 256
    assert c["tp"] + c["fp"] + c["fn"] + c["tn"] == c["total"]
    f1 = 2 * c["tp"] / (2 * c["tp"] + c["fp"] + c["fn"])
    assert f1 == pytest.approx(0.7798, abs=1e-4)


def test_selection_stability_on_saved_artifacts():
    """FM3: the lr 5e-4 / batch 8 / cosine run is steadier than the locked recipe."""
    mod = _load("selection_stability")
    result = mod.analyse()
    comp = result["lr_batch_cosine_comparison"]
    assert comp is not None
    base_sd, stable_sd = comp["settled_sd"]
    assert stable_sd < base_sd
    assert comp["max_epoch_drop"][1] < comp["max_epoch_drop"][0]
    # Sweeps from last-epoch weights (legacy runs) are never used.
    assert result["runs"]["full_unet_bce_aug_seed1511_tile256"]["threshold"] is None
    assert result["threshold_runs_checked"] >= 10
    # The interrupted boundary-loss run has no summary and is skipped.
    assert "full_unet_bce_boundary_aug_seed1511_tile256" not in result["runs"]


def test_epoch_stats_skips_warmup():
    mod = _load("selection_stability")
    stats = mod.epoch_stats([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.5, 0.7], warmup=5)
    assert stats["best_epoch"] == 8
    assert stats["settled_range"] == pytest.approx(0.2)
    assert stats["max_epoch_drop"] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        mod.epoch_stats([0.1, 0.2], warmup=5)
