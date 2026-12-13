# Pending experiments E9–E13

GPU: NVIDIA GeForce RTX 5080 Laptop GPU. Finished 2026-12-12 18:45. Training process exited 0.

Scores below are validation change-class F1 at threshold 0.5 unless noted. Original seed-1511 numbers are from the course report, not retrained here.

## E9 — pipeline sanity

Eight real tiles from the first training pair. Those tiles contained no changed pixels.

| Check | Value |
| --- | ---: |
| Initial BCE | 0.645 |
| All-zero-logit BCE | 0.693 |
| BCE after 200 steps | 0.095 |

The loss fell steadily, so the real-image path and BCE loss are working. It did not reach a near-zero overfit in 200 steps.

## E10 — seeds 42 and 123

| Experiment | Seed 1511 (original) | Seed 42 | Seed 123 |
| --- | ---: | ---: | ---: |
| FC-Siam-conc, BCE+Dice, aug | 0.773 | 0.740 | 0.776 |
| FC-EF, BCE only, aug | 0.778 | 0.745 | 0.787 |
| FC-EF, BCE+Dice, no aug | 0.745 | 0.800 | 0.737 |

Three-seed means, including the original seed: conc **0.763**, BCE-only **0.770**, no-augmentation **0.761**.

BCE-only stays above the original BCE+Dice seed-1511 score (0.702) on both new seeds. The no-augmentation gain does not: seed 42 is higher (0.800) and seed 123 is lower (0.737).

## E11 — width 32, seed 1511, BCE+Dice, aug

| Model | Width 16 (original) | Width 32 |
| --- | ---: | ---: |
| FC-EF | 0.702 | 0.764 |
| FC-Siam-diff | 0.503 | 0.530 |
| FC-Siam-conc | 0.773 | 0.772 |

Wider FC-EF improves. Difference fusion stays well behind early fusion, so H1 is still not supported at width 32. Concatenation fusion stays about even with the wider FC-EF.

## E12 — robustness

Locked FC-EF checkpoint, validation, 64 pairs:

| Check | F1 |
| --- | ---: |
| Tiled 256 | 0.778 |
| Full 1024 image | 0.786 |
| Boundary, 1 pixel | 0.546 |
| Boundary, 3 pixel tolerance | 0.721 |
| Brightness ×0.8 on image B | 0.728 |
| Brightness ×1.2 on image B | 0.737 |

Retrain of FC-EF, BCE, seed 1511, learning rate 5e-4, batch 8, cosine decay: best validation F1 **0.866** (57 minutes). This is a validation result. It does not replace the locked test F1 of 0.780.

## E13 — lat/long leakage

Blocked. 0 of 30 sampled images contain latitude or longitude. The public LEVIR-CD archives do not include coordinates, so a neighbourhood distance was not invented. Filename-stem overlap from the original audit remains 0.

## Object-size recall, validation, full-image inference

Mean recall of each connected change region. Width 16 and width 32 are both FC-EF, BCE+Dice, seed 1511.

| Region size (pixels) | N | Width 16 recall | Width 32 recall |
| --- | ---: | ---: | ---: |
| 1–64 | 93 | 0.065 | 0.026 |
| 65–256 | 153 | 0.165 | 0.239 |
| 257–1024 | 1655 | 0.728 | 0.717 |
| >1024 | 961 | 0.684 | 0.734 |

Width 32 helps buildings larger than 64 pixels and hurts the tiniest ones. It does not fix small-object misses.

## False alarms on the locked FC-EF checkpoint

Correlation of false-positive pixels with mean |before−after| is **0.30** on all 1,024 validation tiles and **−0.02** on the 588 empty tiles. Empty-tile false alarms are not explained by a brighter date-to-date difference.

The 20 worst tiles are in `results/pending/worst20_false_alarms.png`. Looking at them:

- val_64 tiles have an empty label while the prediction paints roads and rooftops. The two dates do not show a clean new building, so this is an appearance false alarm.
- val_51, val_39, val_13, and val_20 already have a large label, and the prediction spills past it.
- val_57 tiles have an empty label and a false alarm on one building edge.

## Quality per compute

A 256² forward is **4.70 GFLOP** at width 16 (483k parameters, F1 0.702, 0.150 F1 per GFLOP) and **18.55 GFLOP** at width 32 (1.93M parameters, F1 0.764, 0.041 F1 per GFLOP). The wider net gains F1 and loses efficiency. The lower-learning-rate FC-EF reaches F1 0.866 at the same 4.70 GFLOP, which is the best F1 per GFLOP of the FC-EF runs (0.184).

## FM3 — selection stability and threshold

From saved `metrics.csv` and `threshold_sweep.json` only (`make stability`, output in
`results/pending/fm3_selection_stability.json`). Epochs 1–5 are skipped as warm-up.

| Seed 1511, FC-EF, BCE | Epoch F1 SD | Epoch F1 range | Largest one-epoch drop | Best val F1 |
| --- | ---: | ---: | ---: | ---: |
| Locked recipe (lr 1e-3, batch 4, constant) | 0.077 | 0.255 | 0.158 | 0.778 |
| lr 5e-4, batch 8, cosine | 0.035 | 0.136 | 0.050 | 0.866 |

The lower learning rate, larger batch and cosine decay roughly halve the epoch-to-epoch swing,
which fits the FM3 hypothesis that best-epoch selection at lr 1e-3 / batch 4 partly rewards noise.
This is one seed.

Threshold sweep (0.3–0.7) on the 10 runs analysed on `best_model.pt`: the best threshold beats 0.5
by at most +0.035 F1 (FC-Siam-diff width 32) and by ≤ +0.010 for every FC-EF and FC-Siam-conc run.
The fixed 0.5 threshold is not what holds these models back. Legacy runs, including the locked
model, have sweeps from last-epoch weights and are left out; sweeping the locked model needs the
dataset.

## Not finished

- **Boundary-weighted BCE** (`full_unet_bce_boundary_aug_seed1511_tile256`): stopped after
  epoch 23 of 30 with no `summary.json` or checkpoint. Its best logged validation F1 is 0.792
  (epoch 20), but the run was cut short, so this is not a reported score. Re-run with `scripts/run_remaining_train.py`.
- **512-pixel tiles**: queued after the boundary run in `scripts/run_remaining_train.py`; not run.
- **Reproducibility retrain** (FC-EF, BCE, seed 1511, original config): not run. The lr 5e-4 run
  uses a different config and does not count.
- **Threshold sweep on the locked checkpoint** and **training with per-date brightness jitter**:
  need the dataset; not run. E12 only perturbs brightness at evaluation time.

All of these need LEVIR-CD and a GPU.

## IEEE file

`report/DATA255_BuildSafeVision_IEEE.docx` and `report/DATA255_BuildSafeVision_IEEE.pdf` were generated from the original report text. They do not include these new runs.

## Where the files are

- Per-run metrics and checkpoints: `results/experiments/`
- E9, E12 eval, E13, FM3: `results/pending/`
- Live log: `results/pending/gpu_progress.log`

### E9 follow-up: Mixed-mask tiny-batch overfit check

The original E9 used eight empty-mask tiles. A follow-up
check used six positive-mask tiles and two empty-mask tiles
from the training split only.

- Model: FC-EF with BCE
- Environment: Apple Silicon, MPS, PyTorch 2.15.0
- Initial BCE: 0.7686
- Initial F1: 0.0323
- Final BCE: 0.0482
- Final training F1: 0.9770
- Optimization steps: 300
- Diagnostic result: PASS

Both diagnostic targets were achieved: BCE below 0.05
and training F1 >= 0.95. This confirms that the model can
memorize a small mixed-mask training subset.

Script: scripts/run_e9_mixed.py
Results: results/pending/e9_overfit_mixed.json

No validation or test data was used in this follow-up.
The original E9 result and locked-test F1 remain unchanged.
