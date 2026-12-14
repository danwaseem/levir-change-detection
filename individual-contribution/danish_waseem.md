# Individual contribution statement: Danish Waseem

**Team:** BuildSafe Vision · DATA 255 Fall 2026

## What I did
- **Models:** implemented FC-EF, FC-Siam-diff and FC-Siam-conc in `src/levir_cd/models.py`.
- **Nine-run RTX 4090 matrix:** ran the original nine runs (`results/experiments/full_*`): three seeds each of FC-EF and FC-Siam-diff, one FC-Siam-conc, one BCE-only, one no-augmentation run. Follow-up runs on a second GPU (not mine alone) later added seeds 42 and 123 for the last three, so each cell now has three seeds.
- **Locked test:** froze the choices and ran the single locked-test scoring (commit 2026-11-08): F1 0.780, IoU 0.639, precision 0.770, recall 0.790, boundary F1 0.356, bootstrap CI [0.770, 0.789]. Nothing was retuned afterwards.
- **H1 and H2:** analysis and write-up. H1 (difference fusion) and H2 are not supported. Concatenation fusion is competitive (0.763 ± 0.020 vs FC-EF 0.718 ± 0.014).
- **Dataset-quality audit:** `scripts/levir_quality_audit.py` outputs in `results/levir_audit/` (class distribution, image/mask quality, quality issues; commit 2026-11-28), scripted with ChatGPT assistance.
- **Checkpoint backup and artifact verification:** backed up the original nine-run checkpoints to Google Drive (see `docs/REPRODUCTION.md`) and documented the recovered GPU environment (commit 2026-11-28).
- **Six-example gallery:** `scripts/create_six_example_gallery.py`, tiles 72, 939, 95, 33, 762, 720, reproduced from the frozen checkpoint (commit 2026-11-28), scripted with ChatGPT assistance.
- **Mixed-mask E9:** `scripts/run_e9_mixed.py` and `results/pending/e9_overfit_mixed.json`: 6 positive plus 2 empty training tiles, BCE 0.7686 to 0.0482, train F1 0.0323 to 0.9770, PASS, written with ChatGPT assistance. It shows small-subset memorization only.
- **Support:** Siamese/dataloader integration with Sneha's tile protocol; per-run `summary.json` QA with Rajesh before the report freeze.

## Cross-review activity
- **PR #5 (Rajesh, `feature/e10-e12-results`):** reviewed the E10 to E12 experiment results and their configurations. With ChatGPT assistance, inspected the changes to `config.py`, `train.py`, `losses.py`, `plan.py` and `summarize_seeds.py`. Checked backward compatibility with the original nine runs, how seeds are grouped in the summaries, and how unfinished experiments (the interrupted boundary-loss run) are handled. Then merged PR #5. I did not re-run Rajesh's GPU experiments; my review was of code, configs and saved results.
- **E9 follow-up from that review:** identified that the original E9 used eight empty-mask tiles, so it could not show the model learns positive pixels. Completed the mixed-mask E9 (six positive and two empty training tiles) with AI coding assistance; result above.
- Reviewed `docs/REPRODUCTION.md`, the comparison table, and `results/report_figures/` against locked-test and per-run `summary.json` values.

## Experiment I can explain in depth
The principal comparison under matched BCE+Dice (seeds 1511, 42, 123, sample SD): FC-EF 0.718 ± 0.014, FC-Siam-diff 0.543 ± 0.055, FC-Siam-conc 0.763 ± 0.020. Only the architecture changes. Siam-diff is both lower and less stable (its precision ranges 0.608 to 0.941 across seeds). The BCE-only ablation (0.770 ± 0.022) and no-augmentation ablation (0.761 ± 0.034) give gaps of 0.052 and 0.043 against FC-EF, and the locked FC-EF+BCE seed-1511 model scores test F1 0.780.

## AI assistance
Claude and ChatGPT were used. The report's Assistance Disclosure lists the components. I ran and reviewed the scripts and checked the numbers against `results/`.
