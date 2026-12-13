# Reported experiment configs

These JSON files mirror `results/experiments/*/config.json` for the nine GPU runs in the final report.

| Config | Model | Loss | Seed | Val F1 |
| --- | --- | --- | ---: | ---: |
| `configs/full_siamese_conc_bce_dice_aug_seed1511_tile256.json` | siamese_conc | bce_dice | 1511 | 0.7730 |
| `configs/full_siamese_diff_bce_dice_aug_seed123_tile256.json` | siamese_diff | bce_dice | 123 | 0.5208 |
| `configs/full_siamese_diff_bce_dice_aug_seed1511_tile256.json` | siamese_diff | bce_dice | 1511 | 0.5033 |
| `configs/full_siamese_diff_bce_dice_aug_seed42_tile256.json` | siamese_diff | bce_dice | 42 | 0.6063 |
| `configs/full_unet_bce_aug_seed1511_tile256.json` | unet | bce | 1511 | 0.7777 |
| `configs/full_unet_bce_dice_aug_seed123_tile256.json` | unet | bce_dice | 123 | 0.7261 |
| `configs/full_unet_bce_dice_aug_seed1511_tile256.json` | unet | bce_dice | 1511 | 0.7024 |
| `configs/full_unet_bce_dice_aug_seed42_tile256.json` | unet | bce_dice | 42 | 0.7270 |
| `configs/full_unet_bce_dice_noaug_seed1511_tile256.json` | unet | bce_dice | 1511 | 0.7455 |

Locked evaluation setup: `configs/full_unet_bce_aug_seed1511_tile256.json` (FC-EF, BCE, augmentation on, seed 1511, threshold 0.5).

## Follow-up runs (E10–E12, validation only)

Run on an NVIDIA GeForce RTX 5080 Laptop GPU on 2026-12-12 with `scripts/run_pending.py`.
They were trained after the locked test, so none of them replaces the locked test F1 of 0.780.
Suffixes in the name mark a variant (`_b32` width 32; `_lr…_bs…_cosine` learning rate, batch and schedule).

| Config | Exp. | Model | Loss | Seed | Width | LR / batch / schedule | Val F1 |
| --- | --- | --- | --- | ---: | ---: | --- | ---: |
| `configs/full_siamese_conc_bce_dice_aug_seed42_tile256.json` | E10 | siamese_conc | bce_dice | 42 | 16 | 0.001 / 4 / constant | 0.7404 |
| `configs/full_siamese_conc_bce_dice_aug_seed123_tile256.json` | E10 | siamese_conc | bce_dice | 123 | 16 | 0.001 / 4 / constant | 0.7762 |
| `configs/full_unet_bce_aug_seed42_tile256.json` | E10 | unet | bce | 42 | 16 | 0.001 / 4 / constant | 0.7454 |
| `configs/full_unet_bce_aug_seed123_tile256.json` | E10 | unet | bce | 123 | 16 | 0.001 / 4 / constant | 0.7870 |
| `configs/full_unet_bce_dice_noaug_seed42_tile256.json` | E10 | unet | bce_dice | 42 | 16 | 0.001 / 4 / constant | 0.7997 |
| `configs/full_unet_bce_dice_noaug_seed123_tile256.json` | E10 | unet | bce_dice | 123 | 16 | 0.001 / 4 / constant | 0.7368 |
| `configs/full_unet_bce_dice_aug_seed1511_tile256_b32.json` | E11 | unet | bce_dice | 1511 | 32 | 0.001 / 4 / constant | 0.7643 |
| `configs/full_siamese_diff_bce_dice_aug_seed1511_tile256_b32.json` | E11 | siamese_diff | bce_dice | 1511 | 32 | 0.001 / 4 / constant | 0.5298 |
| `configs/full_siamese_conc_bce_dice_aug_seed1511_tile256_b32.json` | E11 | siamese_conc | bce_dice | 1511 | 32 | 0.001 / 4 / constant | 0.7724 |
| `configs/full_unet_bce_aug_seed1511_tile256_lr0.0005_bs8_cosine.json` | E12 | unet | bce | 1511 | 16 | 0.0005 / 8 / cosine | 0.8656 |

The boundary-weighted BCE run (`results/experiments/full_unet_bce_boundary_aug_seed1511_tile256/`)
stopped after epoch 23 without a `summary.json`, so it has no config here and no reported score.
