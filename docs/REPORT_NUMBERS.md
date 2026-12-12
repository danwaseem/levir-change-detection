# Where the progress-report numbers come from

Every number in the progress report can be traced to a file in this repo. Use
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
| Single-seed runs (conc, BCE, no-aug) | 0.773 / 0.778 / 0.745 | matching `summary.json` files | `make seeds` |
| Abs-diff baseline val F1 | 0.129 (threshold 0.4) | `results/absdiff_baseline/summary.json` | `make verify` |
| Changed-pixel share per split | 4.59% / 4.20% / 5.09% | `results/levir_audit/class_distribution.csv` | read the CSV |
| Grey-valued masks | 32 (24 / 3 / 5) | `results/levir_audit/quality_issues.csv` | read the CSV |
| Byte-identical label files | 10, all empty masks | `quality_issues.csv` + `image_mask_quality.csv` (0 changed px) | read the CSVs |
| GPU hours used | 7.2 h over 9 runs | `total_minutes` in each `full_*/summary.json` | sum the field |
| Constant-predictor BCE, H(p) per split | 0.186 / 0.174 / 0.201 nats | derived from `class_distribution.csv` | `make initloss` |
| Uninformed BCE (p = 0.5) | ln 2 = 0.693 nats | closed form | `make initloss` |
| Measured epoch-1 train BCE | 0.163 | `full_unet_bce_aug_seed1511_tile256/metrics.csv` | `make initloss` |
| Implied Dice component at epoch 1 | 0.880 | the two `seed1511` aug runs, BCE+Dice minus BCE | `make initloss` |

## Conventions

- **± is the sample standard deviation (n − 1)** over seeds 42, 123 and 1511.
  Population SD would give 0.011 and 0.045 instead; we report the sample SD.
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
