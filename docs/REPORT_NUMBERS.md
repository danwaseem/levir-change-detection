# Where the report numbers come from

Every number in the report can be traced to a file in this repo. Use
this page to re-check a number before quoting it. All commands are read-only.

| Report number | Value | Source | How to re-check |
| --- | --- | --- | --- |
| Locked test F1 / IoU / P / R | 0.780 / 0.639 / 0.770 / 0.790 | `results/locked_test/full_unet_bce_aug_seed1511_tile256/summary.json` | `make verify` |
| Test bootstrap 95% CI | [0.770, 0.789] (10,000 draws) | same file, `bootstrap_ci` | read the JSON |
| Test boundary F1 | 0.356 | same file, `test_boundary_f1` | read the JSON |
| Test pixel confusion matrix | TP 5,403,787 · FP 1,617,437 · FN 1,433,617 · TN 125,762,887 | `per_image_test_metrics.csv` (TN = 2048 × 256² − TP − FP − FN) | `make confusion` |
| Error groups (empty / small / large) | 1,113 / 61 / 874 tiles | `error_strata.json` | read the JSON |
| FC-EF BCE+Dice, 3 seeds | 0.718 ± 0.014 | `results/experiments/full_unet_bce_dice_aug_seed*/summary.json` | `make seeds` |
| FC-Siam-diff BCE+Dice, 3 seeds | 0.543 ± 0.055 | `results/experiments/full_siamese_diff_*/summary.json` | `make seeds` |
| FC-Siam-conc BCE+Dice, 3 seeds | 0.763 ± 0.020 | `results/experiments/full_siamese_conc_bce_dice_aug_seed*_tile256/summary.json` | `make seeds` |
| FC-EF BCE-only, 3 seeds | 0.770 ± 0.022 | `results/experiments/full_unet_bce_aug_seed*_tile256/summary.json` | `make seeds` |
| FC-EF no-aug, 3 seeds | 0.761 ± 0.034 | `results/experiments/full_unet_bce_dice_noaug_seed*/summary.json` | `make seeds` |
| Locked checkpoint's own val F1 | 0.778 (seed 1511, epoch 13) | `full_unet_bce_aug_seed1511_tile256/summary.json` | `make verify` |
| E11 width base=32 (EF / diff / conc) | 0.764 / 0.530 / 0.772 | the three `*_tile256_b32/summary.json` runs | read the JSON |
| E12 optimizer config | val F1 0.866, boundary F1 0.500 | `full_unet_bce_aug_seed1511_tile256_lr0.0005_bs8_cosine/summary.json` | read the JSON |
| Selection noise (locked → E12) | SD 0.077 → 0.035, max epoch drop 0.158 → 0.050 | `results/pending/fm3_selection_stability.json` | read the JSON |
| Boundary-aware loss (indicative) | val F1 0.792, boundary F1 0.421 at epoch 20 | `full_unet_bce_boundary_aug_seed1511_tile256/metrics.csv` | read the CSV |
| Abs-diff baseline val F1 | 0.129 (threshold 0.4) | `results/absdiff_baseline/summary.json` | `make verify` |
| Changed-pixel share per split | 4.59% / 4.20% / 5.09% | `results/levir_audit/class_distribution.csv` | read the CSV |
| Grey-valued masks | 32 (24 / 3 / 5) | `results/levir_audit/quality_issues.csv` | read the CSV |
| Byte-identical label files | 65, all empty masks (47 train / 8 val / 10 test); the `quality_issues.csv` detail field lists only 10 | `results/levir_audit/label_hash_audit.json` | `python scripts/label_hash_audit.py --root $LEVIR_DATA_ROOT` |
| Nonbinary pixels | 709 px = 1.06e-6 of 667,942,912 mask px (2.28e-5 of 31,066,643 changed px) | `label_hash_audit.json`; also `quality_issues.csv`, `class_distribution.csv` | `python scripts/label_hash_audit.py` |
| Byte-identical A/B images | 0 of 1,274 | `label_hash_audit.json` (`byte_identical_image_groups`) | `python scripts/label_hash_audit.py` |
| GPU hours, main matrix | 7.2 h over 9 runs | `total_minutes` in each matrix `summary.json` | sum the field |
| GPU minutes, follow-up runs | 431.6 min over 10 completed runs, plus about 46 min for the interrupted boundary run (about 476 min in total) | `total_minutes` per follow-up `summary.json`, `elapsed_seconds` for the boundary run | sum the fields |
| Constant-predictor BCE, H(p) per split | 0.186 / 0.174 / 0.201 nats | derived from `class_distribution.csv` | `make initloss` |
| Uninformed BCE (p = 0.5) | ln 2 = 0.693 nats | closed form | `make initloss` |
| Measured epoch-1 train BCE | 0.163 | `full_unet_bce_aug_seed1511_tile256/metrics.csv` | `make initloss` |
| First-epoch loss difference, BCE+Dice minus BCE | 0.880 | the two `seed1511` aug runs; separately trained, so this does NOT isolate the Dice term and is not cited as evidence in the report | `make initloss` |

## Conventions

- **± is the sample standard deviation (n − 1)** over seeds 42, 123 and 1511.
  Population SD would give 0.011 and 0.045 instead (FC-EF and FC-Siam-diff, F1); we report the sample SD, 0.014 and 0.055. FC-Siam-conc: 0.763 ± 0.020.
- **Two GPUs, never pooled.** The nine matrix runs have
  `PROJECT_ROOT` starting `/app/dl` (RTX 4090); the ten follow-up runs were
  executed later on an RTX 5080 Laptop GPU. That field is the only reliable
  discriminator, because the follow-up seed runs reuse the plain run names. Do
  not average wall-clock or latency across the two sets.
- **One run is incomplete and the tooling skips it.**
  `full_unet_bce_boundary_aug_seed1511_tile256` has only `config.json` and
  `metrics.csv` — it was interrupted at epoch 23 of 30 and never wrote a
  `summary.json`, so `summarize_seeds.py` and `verify_reported_metrics.py`
  do not see it. Its numbers are read from `metrics.csv` at the best epoch and
  the report labels them indicative, not a completed arm.
- **Do not quote a latency comparison between architectures.** Batch-1 latency
  for one identical FC-EF config measures 1.37 / 2.72 / 3.43 ms across its three
  seeds — a 2.5× spread for the same network, larger than any between-model
  difference. The report withdraws that comparison; only the parameter counts
  support a size claim.
- Values are rounded from the full-precision number, not from an already
  rounded one: 0.74548 is reported as 0.745 (not 0.746) and 0.37446 as 0.374.
- Only the headline fields (`best_val_f1`, `val_precision`, `val_recall`,
  `val_iou`, `val_boundary_f1`) of the experiment summaries are cited. The
  `threshold_sweep` and embedded failure summaries in older runs come from
  last-epoch weights; see `docs/REPRODUCTION.md`.
- **Do not quote an optimal threshold from `threshold_sweep`.** The grid is
  0.3–0.7 and the F1 argmax lands on 0.3, the grid *floor*, in 8 of the 9
  runs, so the sweep cannot distinguish "0.3 is best" from "the optimum is
  below 0.3 and we never looked". That is on top of the last-epoch-weights
  problem above. The reported test number uses the pre-registered threshold
  0.5 and is unaffected; widening the grid downwards is listed as future work.
- Do not read image paths out of `results/levir_audit/split_manifest.csv`;
  they are absolute paths from the host that built it. See the manifest path
  note in `docs/REPRODUCTION.md` for how to rebuild it on another machine.
