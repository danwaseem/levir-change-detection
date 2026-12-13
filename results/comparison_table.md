# Comparison table

Built from `summary.json` files. Validation F1 selects each checkpoint.
Overall accuracy is not the selection metric. Synthetic smoke runs are not LEVIR scores.

This table uses `best_val_f1` and related headline fields only. Do not copy
`threshold_sweep` from the same summaries into the report (legacy last-epoch
secondary blocks; see `docs/REPRODUCTION.md`).

Run is the run folder; a `_b32`, `_lr…`, `_bs…` or `_cosine` suffix marks a
width, learning-rate, batch or schedule variant, which is not another seed of the
base configuration. Ckpt is the size of `best_model.pt`. Latency and checkpoint
size come from the GPU each run trained on.

| Run | Paper name | Loss | Aug | Seed | Val F1 | IoU | P | R | Boundary F1 | Params | Ckpt (MB) | Infer (s) | Synthetic |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| full_siamese_conc_bce_dice_aug_seed123_tile256 | FC-Siam-conc | bce_dice | True | 123 | 0.7762 | 0.6343 | 0.8280 | 0.7306 | 0.3567 | 563889 | 6.9 | 0.0071 | False |
| full_siamese_conc_bce_dice_aug_seed1511_tile256 | FC-Siam-conc | bce_dice | True | 1511 | 0.7730 | 0.6300 | 0.8357 | 0.7191 | 0.3518 | 563889 | 6.9 | 0.0028 | False |
| full_siamese_conc_bce_dice_aug_seed1511_tile256_b32 | FC-Siam-conc | bce_dice | True | 1511 | 0.7724 | 0.6292 | 0.7819 | 0.7632 | 0.3407 | 2251617 | 27.1 | 0.0197 | False |
| full_siamese_conc_bce_dice_aug_seed42_tile256 | FC-Siam-conc | bce_dice | True | 42 | 0.7404 | 0.5879 | 0.8295 | 0.6686 | 0.3457 | 563889 | 6.9 | 0.0070 | False |
| full_siamese_diff_bce_dice_aug_seed123_tile256 | FC-Siam-diff | bce_dice | True | 123 | 0.5208 | 0.3521 | 0.9409 | 0.3601 | 0.2190 | 482737 | 5.9 | 0.0021 | False |
| full_siamese_diff_bce_dice_aug_seed1511_tile256 | FC-Siam-diff | bce_dice | True | 1511 | 0.5033 | 0.3363 | 0.6735 | 0.4018 | 0.2105 | 482737 | 5.9 | 0.0021 | False |
| full_siamese_diff_bce_dice_aug_seed1511_tile256_b32 | FC-Siam-diff | bce_dice | True | 1511 | 0.5298 | 0.3604 | 0.8719 | 0.3805 | 0.2531 | 1927009 | 23.2 | 0.0173 | False |
| full_siamese_diff_bce_dice_aug_seed42_tile256 | FC-Siam-diff | bce_dice | True | 42 | 0.6063 | 0.4350 | 0.6083 | 0.6042 | 0.2265 | 482737 | 5.9 | 0.0021 | False |
| full_unet_bce_aug_seed123_tile256 | FC-EF (6-channel U-Net) | bce | True | 123 | 0.7870 | 0.6487 | 0.8397 | 0.7404 | 0.3814 | 483169 | 5.9 | 0.0034 | False |
| full_unet_bce_aug_seed1511_tile256 | FC-EF (6-channel U-Net) | bce | True | 1511 | 0.7777 | 0.6363 | 0.7511 | 0.8063 | 0.3378 | 483169 | 5.9 | 0.0014 | False |
| full_unet_bce_aug_seed1511_tile256_lr0.0005_bs8_cosine | FC-EF (6-channel U-Net) | bce | True | 1511 | 0.8656 | 0.7631 | 0.8912 | 0.8415 | 0.5004 | 483169 | 5.9 | 0.0030 | False |
| full_unet_bce_aug_seed42_tile256 | FC-EF (6-channel U-Net) | bce | True | 42 | 0.7454 | 0.5941 | 0.7991 | 0.6984 | 0.3384 | 483169 | 5.9 | 0.0027 | False |
| full_unet_bce_dice_aug_seed123_tile256 | FC-EF (6-channel U-Net) | bce_dice | True | 123 | 0.7261 | 0.5700 | 0.7529 | 0.7012 | 0.3276 | 483169 | 5.9 | 0.0014 | False |
| full_unet_bce_dice_aug_seed1511_tile256 | FC-EF (6-channel U-Net) | bce_dice | True | 1511 | 0.7024 | 0.5413 | 0.7339 | 0.6734 | 0.3108 | 483169 | 5.9 | 0.0015 | False |
| full_unet_bce_dice_aug_seed1511_tile256_b32 | FC-EF (6-channel U-Net) | bce_dice | True | 1511 | 0.7643 | 0.6185 | 0.8294 | 0.7086 | 0.3701 | 1927873 | 23.2 | 0.0098 | False |
| full_unet_bce_dice_aug_seed42_tile256 | FC-EF (6-channel U-Net) | bce_dice | True | 42 | 0.7270 | 0.5711 | 0.7067 | 0.7485 | 0.3234 | 483169 | 5.9 | 0.0014 | False |
| full_unet_bce_dice_noaug_seed123_tile256 | FC-EF (6-channel U-Net) | bce_dice | False | 123 | 0.7368 | 0.5833 | 0.7268 | 0.7470 | 0.3290 | 483169 | 5.9 | 0.0024 | False |
| full_unet_bce_dice_noaug_seed1511_tile256 | FC-EF (6-channel U-Net) | bce_dice | False | 1511 | 0.7455 | 0.5942 | 0.7644 | 0.7275 | 0.3428 | 483169 | 5.9 | 0.0014 | False |
| full_unet_bce_dice_noaug_seed42_tile256 | FC-EF (6-channel U-Net) | bce_dice | False | 42 | 0.7997 | 0.6662 | 0.7572 | 0.8472 | 0.3832 | 483169 | 5.9 | 0.0030 | False |
