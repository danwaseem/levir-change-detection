# Cross-member reproduction evidence

**Data / abs-diff / audit (+ freeze support):** Sneha Singh  
**Models / GPU matrix / locked test (+ summary QA support):** Danish Waseem  
**Configs / losses / gallery (+ GPU matrix configs):** Ritika Mukesh Neema  
**Metrics / tables / reproduction (+ locked-test verify):** Rajesh Paruchuri  
**Initial record:** 2026-11-18  
**Re-verified:** 2026-11-18 (Rajesh on clean `main`)  
*Note (2026-12-13): this line and the 2026-11-18 sign-off were committed by Sneha; git shows no commit by Rajesh before 2026-11-29. Rajesh to confirm he ran these commands on that date. His 2026-12-13 confirmation below covers the validation re-run only, not this 2026-11-18 check.*
**Scoring-integrity follow-up:** 2026-11-23 (secondary-field labels + stronger verifier on `main`)

This check does **not** require full retraining. It verifies that reported numbers match on-disk artifacts.

## Commands run

```bash
PYTHONPATH=src python scripts/run_plan.py --aggregate-only
python scripts/verify_reported_metrics.py
PYTHONPATH=src python -c "import json; from pathlib import Path; s=json.loads(Path('results/locked_test/full_unet_bce_aug_seed1511_tile256/summary.json').read_text()); print(round(s['test_f1'],3), round(s['test_iou'],3))"
PYTHONPATH=src python -c "import json; from pathlib import Path; s=json.loads(Path('results/absdiff_baseline/summary.json').read_text()); print(round(s['f1'],3))"
```

Locked-test strata / bootstrap CI (no GPU): `results/locked_test/full_unet_bce_aug_seed1511_tile256/error_strata.json`.

Optional smoke (`scripts/run_smoke.py`) exercises code paths without LEVIR; it is **not** used as a LEVIR score.

## Reproduced values (from artifacts)

| Check | Expected (report) | Observed on disk | Match? |
| --- | ---: | ---: | --- |
| Locked test F1 | 0.780 | 0.780 | yes |
| Locked test IoU | 0.639 | 0.639 | yes |
| Abs-diff val F1 | 0.129 | 0.129 | yes |

### Per-run validation F1 (artifact read)

| Run directory | Model | Loss | Seed | Val F1 |
| --- | --- | --- | ---: | ---: |
| `full_siamese_conc_bce_dice_aug_seed1511_tile256` | FC-Siam-conc | bce_dice | 1511 | 0.7730 |
| `full_siamese_diff_bce_dice_aug_seed123_tile256` | FC-Siam-diff | bce_dice | 123 | 0.5208 |
| `full_siamese_diff_bce_dice_aug_seed1511_tile256` | FC-Siam-diff | bce_dice | 1511 | 0.5033 |
| `full_siamese_diff_bce_dice_aug_seed42_tile256` | FC-Siam-diff | bce_dice | 42 | 0.6063 |
| `full_unet_bce_aug_seed1511_tile256` | FC-EF | bce | 1511 | 0.7777 |
| `full_unet_bce_dice_aug_seed123_tile256` | FC-EF | bce_dice | 123 | 0.7261 |
| `full_unet_bce_dice_aug_seed1511_tile256` | FC-EF | bce_dice | 1511 | 0.7024 |
| `full_unet_bce_dice_aug_seed42_tile256` | FC-EF | bce_dice | 42 | 0.7270 |
| `full_unet_bce_dice_noaug_seed1511_tile256` | FC-EF | bce_dice | 1511 | 0.7455 |

## Discrepancies / fixes

None for locked test F1/IoU, abs-diff **F1**, or the nine `full_*` **best_val_f1** values on re-verification.

### Secondary-field reading rules (do not invent numbers)

| Field in `results/experiments/full_*/summary.json` | Trust for report claims? | Note |
| --- | --- | --- |
| `best_val_f1`, `val_precision`, `val_recall`, `val_iou`, `val_boundary_f1` | Yes | Match best epoch in that run’s `metrics.csv` |
| `threshold_sweep`, embedded `per_image_val_summary`, embedded `failure_summary` | No (legacy runs) | Labeled `secondary_artifacts_source: last_epoch_weights`, computed after early stop, before the best-checkpoint reload fix |
| Locked-test `failure_summary` / `error_strata.json` | Yes | Scored from listed `best_model.pt` |
| Abs-diff `f1` / `iou` / `precision` / `recall` | Yes | Unchanged by the tn fix |
| Abs-diff `accuracy` / `tn` | Yes (after fix) | Older copies had `tn=0` so accuracy wrongly equaled IoU; current file has real `tn` |

`scripts/verify_reported_metrics.py` now checks headline locked/abs-diff numbers, abs-diff `tn`, and that each `full_*` `best_val_f1` matches `metrics.csv`, and that last-epoch sweeps are labeled.

## Environment note

See `results/environment.json`. Training: university CUDA lab (`PROJECT_ROOT=/app/dl`). Verification host: Darwin arm64, PyTorch **2.10.0**.

## Checkpoint note

Backup of the **original nine-run matrix** checkpoints (best/last model, summary, metrics, config per run; 45 files, dated 2026-11-07), on Google Drive: https://drive.google.com/file/d/1UYc04gqsm2OitYEezJtXVYsHnYeSnRVI/view?usp=sharing . It does **not** contain the ten follow-up runs or the interrupted boundary-loss run. Scope was checked from the local copy of the archive (`levir_checkpoints_backup.zip`). In that copy, the locked checkpoint `full_unet_bce_aug_seed1511_tile256/best_model.pt` has SHA-256 `0e9ac2677c8db31b5333dcd9f89e0851005792af9b6b6d07beb6db3b7dc18783`, identical to the repo copy; check the Drive download against this hash.

`*.pt` weights are gitignored. Metric summaries under `results/` are sufficient for this non-retrain verification. Forward-pass re-score needs `best_model.pt` from the team GPU store or a retrain from `configs/full_unet_bce_aug_seed1511_tile256.json`.

## Manifest path note

`results/levir_audit/split_manifest.csv` contains absolute image paths from the host that built it. Stem-overlap counts in `stem_overlap_report.json` remain valid without those files. To train or re-score on a new machine, set `LEVIR_DATA_ROOT` and rebuild the manifest with the dataset audit before loading tiles.

## Follow-up artifacts and final verification pass (2026-12-13)

Scope: the ten completed follow-up runs (RTX 5080 Laptop GPU, torch 2.11.0+cu128), the interrupted boundary-loss run, the mixed-mask E9, and the final report corrections. No training and no locked-test evaluation was run in this pass.

Commands run (Linux VM, Python 3.10, CPU torch 2.14.1):

```bash
PYTHONPATH=src python -m pytest -q          # VM: 24 passed, 1 skipped, 1 failed (disk space, see below)
python scripts/verify_reported_metrics.py   # 50 OK lines, exit 0, no FAIL
python scripts/summarize_seeds.py           # sample SD (n-1): reproduces every mean and SD in the report
python scripts/make_report_figures.py       # regenerates the four report charts from saved summaries
python report/sync_markdown.py              # regenerates report/report.md from the .tex
```

Failed check, reported as is: `tests/test_smoke_models.py::test_ensure_manifest_downloads_when_missing` fails on this VM with `OSError` because it needs about 5 GB free and the VM had 3.4 GB. Root cause confirmed: `download_levir` in `src/levir_cd/audit.py` refuses to start when `shutil.disk_usage(dest).free` is under 5 GB, even though the test serves tiny fake zips. With only free-space reporting patched by a throwaway pytest plugin outside the repo, the same test passed (1 passed); without it, it failed. The test was not modified. To retry on a machine with at least 5 GB free in the temp folder: `PYTHONPATH=src python -m pytest -q tests/test_smoke_models.py::test_ensure_manifest_downloads_when_missing --basetemp="$HOME/pytest-levir-tmp"`.

**Resolved locally (2026-12-13):** Danish ran the full suite on his own machine: 25 passed, 1 skipped, 0 failed, including this test. No test was modified.

Values re-derived from artifacts (match the report): FC-EF 0.718 ± 0.014, FC-Siam-diff 0.543 ± 0.055, FC-Siam-conc 0.763 ± 0.020 (BCE+Dice, aug, seeds 1511/42/123); FC-EF BCE 0.770 ± 0.022; no-aug 0.761 ± 0.034; gaps 0.052 (BCE vs BCE+Dice) and 0.043 (no-aug vs aug); E12 val F1 0.866 (+0.088 vs the seed-1511 BCE run, +0.096 vs the three-seed BCE mean); E11 width 16 to 32 at seed 1511: FC-EF 0.702 to 0.764, Siam-diff 0.503 to 0.530, Siam-conc 0.773 to 0.772. Locked-test files and `results/pending/` were not modified.

Mixed-mask E9 (`results/pending/e9_overfit_mixed.json`, `scripts/run_e9_mixed.py`): 6 positive + 2 empty training tiles, FC-EF, BCE, seed 1511, 300 steps, lr 1e-3, no augmentation. BCE 0.7686 to 0.0482, train F1 0.0323 to 0.9770, `overfit_ok` true, 14.34 s, Apple Silicon MPS, torch 2.15.0. The original E9 (`e9_overfit.json`, 8 empty tiles) is kept; it contains no positive pixels.

Gallery: `scripts/create_six_example_gallery.py` re-runs the frozen checkpoint on CPU/MPS for tiles 72, 939, 95, 33, 762, 720. These are verification reads of one locked result, not new evaluations. Tile 95 shows 14,295 predicted pixels on the Mac against 14,289 in the saved CUDA output (6 pixels).

Dataset audit facts, re-derivable with `python scripts/label_hash_audit.py --root $LEVIR_DATA_ROOT` (output `results/levir_audit/label_hash_audit.json`, reads labels and image bytes only): 65 empty label masks, all byte-identical (47 train / 8 val / 10 test); 709 nonbinary pixels (1.06e-6 of 667,942,912); 0 byte-identical A or B images out of 1,274; filename-stem overlap 0. The detailed audit was committed on 2026-11-28, after the locked test (2026-11-08). Geographic leakage remains unresolved: 0 of 30 images checked had coordinates.

Hardware and software, by run group (never pooled):

| Group | GPU | Software | Notes |
| --- | --- | --- | --- |
| Original nine runs | RTX 4090, 24,564 MiB | Python 3.10.22, PyTorch 2.5.1+cu121, CUDA 12.1, driver 610.47.03 | 431.0 min total; recovered from lab logs |
| Ten completed follow-up runs | RTX 5080 Laptop | PyTorch 2.11.0+cu128 | 431.6 min total |
| Interrupted boundary-loss run | RTX 5080 Laptop | same | no `summary.json`; best val F1 0.7924 at epoch 20 of 23; indicative only |
| Artifact verification and gallery | Darwin arm64, CPU/MPS | Python 3.13.5, PyTorch 2.10.0 (E9 mixed: 2.15.0) | no training |

Batch-1 latency uses 3 warm-up and 10 timed forward passes with device synchronization on one validation tile already on the device; data loading and host-to-device transfer are excluded. Latencies from different GPUs are not compared.

## Cross-member reproduction of an evaluation result

**Requirement:** at least one evaluation result reproduced by a member who did not author that component.

### Completed: locked model's validation F1, reproduced by Rajesh (confirmed 2026-12-13)

| Field | Value |
| --- | --- |
| Result reproduced | Validation change-class F1 of the locked FC-EF+BCE checkpoint (seed 1511, best epoch 13) |
| Component author | Danish Waseem trained the run on the RTX 4090 (`da5f985`, 2026-11-08) using the training loop in `src/levir_cd/train.py` |
| Reproducer | Rajesh Paruchuri, who did not train this model. He confirmed to Danish by text message on 2026-12-13 that he ran this step himself. Commit `1bdc94b` (Rajesh, 2026-12-13) adds `results/pending/e12_eval.json` and the code in `scripts/run_pending.py` (`run_e12_eval`) |
| Command | `python scripts/run_pending.py` (the E12-eval step, `run_e12_eval`) |
| Configuration | Checkpoint `results/experiments/full_unet_bce_aug_seed1511_tile256/best_model.pt`; 64 validation pairs; 16 non-overlapping 256x256 tiles per pair; pixels /255; sigmoid; threshold 0.5; masks >=128; TP/FP/FN pooled. The prediction loop is separate code from the training loop's evaluation |
| Hardware | RTX 5080 Laptop GPU (recorded in `e12_eval.json`), not the original RTX 4090 |
| Original | `best_val_f1` = 0.7777197 (`summary.json`, from training) |
| Reproduced | `tiled_f1` = 0.7777183 |
| Discrepancy | 1.5e-6 absolute, consistent with GPU floating-point differences. No other discrepancy |
| Not covered | The locked **test** score was not re-run (by design). Training was not reproduced |

**Confirmation:** on 2026-12-13 Rajesh confirmed to Danish by text message that he personally ran this validation re-evaluation of Danish's frozen checkpoint. This confirmation covers this re-run only; it does not confirm the 2026-11-18 sign-off below.

### Supporting (not a forward pass)

- `scripts/locked_test_confusion_matrix.py` (Rajesh, `bcd5b12`, 2026-11-29) recomputes the pooled locked-test F1 from Danish's saved per-tile counts: F1 0.7798 (report 0.780). This re-derives the aggregate; it does not re-run the model.
- `scripts/create_six_example_gallery.py` (Danish) re-runs the frozen checkpoint on six test tiles on CPU/MPS; tile 95 differs by 6 pixels. Danish authored the locked run, so this is not cross-member.

### Optional second confirmation (Sneha or Ritika, about 1 minute on a laptop CPU)

Neither trained the locked model nor wrote `run_pending.py`. Validation only; the test split is never read.

```bash
git checkout main && git pull --ff-only
python -m pip install -r requirements.txt
# get best_model.pt for full_unet_bce_aug_seed1511_tile256 from the Drive backup (link above)
# and place it at results/experiments/full_unet_bce_aug_seed1511_tile256/best_model.pt
PYTHONPATH=src python scripts/rescore_val_checkpoint.py \
  --root /path/to/levir-cd \
  --checkpoint results/experiments/full_unet_bce_aug_seed1511_tile256/best_model.pt \
  --out /tmp/rescore_val.json
```

Expected: `f1` about 0.7777 (n_pairs 64, checkpoint_epoch 13). A difference under about 1e-4 is floating-point noise. Then fill in:

| Reviewer | Date | Machine / torch | Observed F1 | Discrepancy |
| --- | --- | --- | --- | --- |
| pending | pending | pending | pending | pending |

A dry run of this script on a Linux CPU VM by the AI assistant (not a team member, not counted as reproduction) gave F1 0.7777068 (TP 2,270,806, FP 752,674, FN 545,462), a difference of 1.3e-5 from the original.

The 2026-11-18 sign-off below covers the original nine runs only.

## Sign-off

| Role | Name | Date | Result |
| --- | --- | --- | --- |
| Abs-diff / audit (+ freeze support) | Sneha Singh | 2026-11-18 | Reference + leakage artifacts |
| GPU / locked test (+ summary QA) | Danish Waseem | 2026-11-18 | Runs + locked test on disk |
| Configs / losses / gallery | Ritika Mukesh Neema | 2026-11-18 | Config index + loss/aug wiring + gallery |
| Metrics / reproduction (+ verify) | Rajesh Paruchuri | 2026-11-18 | Artifact numbers match report |
