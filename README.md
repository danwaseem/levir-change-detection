# Deep Learning for Building Change Detection in Multi-Temporal Satellite Imagery

**Course:** DATA 255 Deep Learning Vision · Fall 2026  
**Team:** BuildSafe Vision: Sneha Singh · Ritika Mukesh Neema · Danish Waseem · Rajesh Paruchuri  
**Repo:** https://github.com/danwaseem/levir-change-detection

Compares a six-channel U-Net (**FC-EF**) with shared-encoder Siamese U-Nets on [LEVIR-CD](https://justchenhao.github.io/LEVIR/) for building construction and demolition.

---

## Results

| Method | Split | F1 | Notes |
| --- | --- | ---: | --- |
| Abs RGB difference | val | 0.129 | Non-learned reference |
| FC-EF (BCE+Dice, mean 3 seeds) | val | 0.718 | Principal comparison |
| FC-Siam-diff (BCE+Dice, mean 3 seeds) | val | 0.543 | H1 not supported |
| FC-Siam-conc (BCE+Dice, mean 3 seeds) | val | 0.763 | Competitive with FC-EF (higher mean) |
| FC-EF BCE (mean 3 seeds) | val | 0.770 | Ablation |
| FC-EF no-aug (mean 3 seeds) | val | 0.761 | Ablation |
| FC-EF E12 config (lr 5e-4, batch 8, cosine) | val | 0.866 | Three settings changed together; one seed; validation only; does not replace the frozen model |
| FC-EF BCE (locked) | val → **test** | 0.778 → **0.780** | Chosen after freeze |

**H1** (Siam-diff > FC-EF) and **H2** (BCE+Dice > BCE) were **not supported**. H1 concerns difference fusion only: FC-Siam-conc (0.763 ± 0.020) is competitive with FC-EF (0.718 ± 0.014). ± is the sample SD (n − 1) over seeds 1511, 42, 123. Absolute difference is weaker than every learned model.

The E12 run (+0.096 over the three-seed BCE mean) changes three settings at once, so it cannot be traced to one factor. It exceeds the loss (0.052) and augmentation (0.043) gaps but not the FC-EF vs FC-Siam-diff gap (0.175). It does not replace the frozen model.

Locked-test reliability (no retrain): tile-bootstrap 95% CI on pooled F1 **[0.770, 0.789]**; error strata (empty / small / large) in [`results/locked_test/full_unet_bce_aug_seed1511_tile256/error_strata.json`](results/locked_test/full_unet_bce_aug_seed1511_tile256/error_strata.json) (report Table VI).

The final report and presentation were submitted on Canvas and are not kept in this repository. Figures: [`results/report_figures/`](results/report_figures/) · Gallery: [`results/experiments/full_unet_bce_aug_seed1511_tile256/validation_gallery.png`](results/experiments/full_unet_bce_aug_seed1511_tile256/validation_gallery.png)

---

## Deliverables

| Document | Path |
| --- | --- |
| Proposal | [`docs/Data255_ProjectProposal.pdf`](docs/Data255_ProjectProposal.pdf) |
| Final report and presentation | Submitted on Canvas; not stored in this repository |
| Reproduction evidence | [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) |
| Team work division | [`docs/TEAM_WORK_DIVISION.md`](docs/TEAM_WORK_DIVISION.md) |
| Week 1–8 milestone map | [`docs/MILESTONE_EVIDENCE.md`](docs/MILESTONE_EVIDENCE.md) |
| Individual statements | [`individual-contribution/`](individual-contribution/) |

Individual statements: [Sneha](individual-contribution/sneha_singh.md) · [Ritika](individual-contribution/ritika_mukesh_neema.md) · [Danish](individual-contribution/danish_waseem.md) · [Rajesh](individual-contribution/rajesh_paruchuri.md)

---

## Team roles (even split: lead + support)

| Member | Technical lead | Also supports |
| --- | --- | --- |
| **Sneha Singh** | Data, leakage audit, abs-diff, protocol, Week 3 card | Danish (freeze checklist); Ritika (config protocol fields) |
| **Danish Waseem** | Models, GPU 9-run matrix, locked test, H1/H2 | Sneha (Siamese/dataloader); Rajesh (summary.json QA) |
| **Ritika Mukesh Neema** | Configs, `losses.py`, feasibility/smoke, Week 4, gallery, responsible-use | Sneha (dataset-card review); Danish (GPU config matrix) |
| **Rajesh Paruchuri** | Metrics, comparison/latency, figures, environment, reproduction, E10–E12 follow-up experiments | Danish (locked-test verify); Ritika (compute rows) |

Full checklist and cross-review pairs: [`docs/TEAM_WORK_DIVISION.md`](docs/TEAM_WORK_DIVISION.md).

---

## Status

| Deliverable | Status |
| --- | --- |
| Code (Daudt triad, losses, metrics, abs-diff, audits, tests) | Done |
| GPU 9-run matrix (RTX 4090) + comparison table | Done |
| Follow-up runs (RTX 5080 Laptop): 10 completed (extra seeds, width 32, E12 config) + 1 interrupted boundary-loss run (indicative only) | Done / interrupted |
| Locked test (FC-EF BCE, seed 1511) | Done, test F1 **0.780** (one scoring run; later artifact reads and the six-tile gallery are verification only) |
| Locked-test error strata + bootstrap CI | Done: `error_strata.json` / report Table VI |
| Artifact metric verifier (no GPU) | Done: `scripts/verify_reported_metrics.py` |
| Cross-member reproduction | Done: Rajesh re-ran the frozen locked checkpoint on validation (F1 0.77772 vs 0.77772), confirmed 2026-12-13; see [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) |
| Unit tests | 25 passed, 1 skipped, 0 failed (Danish's machine, 2026-12-13) |
| Leakage audit | Stem overlap = 0. Geographic leakage **unresolved** (no coordinates in our copy). 65 byte-identical empty masks appear in all three splits (47 / 8 / 10) |
| Report write-up + figures | Done |
| Assistance disclosure | Done: Claude and ChatGPT, see the report's Assistance Disclosure |
| Presentation deck | Done (submitted on Canvas) |
| Confidential peer assessment | Each member / Canvas (outside repo) |

No further training is required for submission. Numbers come only from `results/`.

**Checkpoints.** Weights are not in git. A backup of the checkpoints of the **original nine-run matrix** is on Google Drive: https://drive.google.com/file/d/1UYc04gqsm2OitYEezJtXVYsHnYeSnRVI/view?usp=sharing. It does not contain the follow-up runs' checkpoints. See [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md).

**Cite from summaries:** `best_val_f1` (and matching `val_*` headline fields) and locked-test metrics. Do **not** cite `threshold_sweep` or embedded val `failure_summary` / `per_image_val_summary` inside the nine legacy `full_*/summary.json` files; those secondary blocks are labeled `last_epoch_weights` (see `docs/REPRODUCTION.md`). Error analysis in the report uses locked-test strata.

---

## Dataset

[LEVIR-CD](https://justchenhao.github.io/LEVIR/): 637×1024² RGB pairs (Texas, 0.5 m/px) with binary building-change masks (31,333 change instances; one expert annotator, double-checked by another). First released in 2020 with no explicit version id; downloads via Baidu Drive and Google Drive. The project page names no license: it says academic use only, no commercial use, Google Earth terms apply. The page mentions a 2023 update adding latitude/longitude, which our copy lacks. Imagery is **not** in Git. We did not record the download date.

| Split | Pairs | 256² tiles |
| --- | ---: | ---: |
| Train | 445 | 7,120 |
| Val | 64 | 1,024 |
| Test | 128 | 2,048 |

Stem overlap across splits: **0** ([`results/levir_audit/stem_overlap_report.json`](results/levir_audit/stem_overlap_report.json)). Other audit facts: 32 masks with grey pixels (709 px, 1.06e-6 of all mask pixels); 65 byte-identical empty masks across train / val / test; 0 byte-identical images out of 1,274. Evidence: [`results/levir_audit/label_hash_audit.json`](results/levir_audit/label_hash_audit.json), regenerated with `python scripts/label_hash_audit.py --root $LEVIR_DATA_ROOT` (reads labels and image bytes only). Geographic leakage could not be checked.

```bash
export LEVIR_DATA_ROOT="/path/to/levir-cd"   # train/val/test with A/, B/, label/
```

`results/levir_audit/split_manifest.csv` stores host-local image paths from the machine that built it. Stem-overlap counts are still valid. To rebuild paths on a new host after setting `LEVIR_DATA_ROOT`, re-run the dataset audit (`notebooks/01_dataset_audit.ipynb` or the audit helpers). Reported metric summaries under `results/` do **not** need that rebuild.

---

## Architecture

We follow the Daudt et al. (2018) change-detection triad and score with change-class F1 (Chen & Shi, 2020). Code: [`src/levir_cd/models.py`](src/levir_cd/models.py). Related work: [`docs/RELATED_WORK.md`](docs/RELATED_WORK.md). We do **not** reproduce STANet attention.

| Paper name | `MODEL` | What it does |
| --- | --- | --- |
| **FC-EF** | `unet` | Stack A and B as 6 channels → one U-Net |
| **FC-Siam-diff** | `siamese_diff` | Shared encoder; fuse with \|fA−fB\| |
| **FC-Siam-conc** | `siamese_conc` | Shared encoder; fuse by concatenating features |

All learned paths: logits → sigmoid → threshold **0.5** → change-class F1 / IoU / P / R. Width `base=16`. Checkpoint by validation F1.

![LEVIR-CD Building Change Detection Architecture](docs/architecture.jpg)

The diagram above shows all three architectures side by side: FC-EF (early fusion, teal), FC-Siam-diff (difference fusion, amber), and FC-Siam-conc (concatenation fusion, blue). Both input tiles feed into each architecture. The metrics strip shows locked-test results for the best model (FC-EF BCE): **F1 0.780 · IoU 0.639 · Precision 0.770 · Recall 0.790**. The bottom panel summarises the four-step evaluation protocol: official split → tile after split → train/val → locked test.

```text
Official LEVIR split (445 / 64 / 128 pairs)
        │
        ▼
16 non-overlapping 256×256 tiles per pair (after split)
        │
        ├── Absolute RGB difference (reference baseline)
        └── FC-EF | FC-Siam-diff | FC-Siam-conc
                 │
                 ▼
        sigmoid → threshold 0.5
                 │
                 ▼
        change-class F1 / IoU / Precision / Recall
```

---

## Setup

```bash
git clone https://github.com/danwaseem/levir-change-detection.git
cd levir-change-detection

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

Quick check (no LEVIR needed):

```bash
PYTHONPATH=src python scripts/run_smoke.py
PYTHONPATH=src python -m pytest -q
```

Do **not** commit smoke folders or `.pt` checkpoints.

---

## Reproduce experiments

| Goal | Command | Needs LEVIR? |
| --- | --- | --- |
| Smoke (code only) | `PYTHONPATH=src python scripts/run_smoke.py` | No |
| Unit tests | `PYTHONPATH=src python -m pytest -q` | No |
| Abs-diff baseline (val) | `PYTHONPATH=src python scripts/run_baseline.py` | Yes |
| Full 9-run matrix | `PYTHONPATH=src python scripts/run_plan.py --mode full` | Yes (GPU) |
| Seed summaries (sample SD) | `python scripts/summarize_seeds.py` | Summaries on disk |
| Label/image hash audit | `python scripts/label_hash_audit.py --root $LEVIR_DATA_ROOT` | Yes (read-only) |
| Report figures | `python scripts/make_report_figures.py` | Summaries on disk |
| Deck success/failure panel | `python scripts/make_deck_gallery.py` | Saved gallery figures |
| Mixed-mask overfit check (E9) | `PYTHONPATH=src python scripts/run_e9_mixed.py` | Yes (train tiles only) |
| Build comparison table | `PYTHONPATH=src python scripts/run_plan.py --aggregate-only` | Summaries on disk |
| Verify report numbers (no GPU) | `python scripts/verify_reported_metrics.py` | Summaries on disk |
| Locked test (do not re-run) | `PYTHONPATH=src python scripts/run_locked_test.py --checkpoint …/best_model.pt --i-confirm-choices-are-frozen` | Yes |

The full matrix already ran on the university GPU lab. Re-running is optional. Artifact check: [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md). Reported configs: [`configs/INDEX.md`](configs/INDEX.md).

---

## Repository layout

```text
.
├── README.md
├── individual-contribution/   # per-member contribution statements
├── configs/                   # JSON configs for the reported GPU runs
├── docs/                      # proposal, related work, week3/4 Canvas, slide outline
├── results/
│   ├── absdiff_baseline/
│   ├── levir_audit/           # stem overlap + manifest
│   ├── report_figures/        # loss / P-R / bar charts
│   ├── experiments/           # per-run summaries (+ locked gallery)
│   ├── locked_test/           # locked summary + error_strata.json
│   └── comparison_table.md
├── src/levir_cd/
├── scripts/                   # run_smoke, run_plan, run_baseline, run_locked_test,
│                              # verify_reported_metrics
├── notebooks/
└── tests/
```

---

## Credits

LEVIR-CD: Chen & Shi (2020). Academic use only.  
Team work details: [`docs/TEAM_WORK_DIVISION.md`](docs/TEAM_WORK_DIVISION.md).

AI assistance: Claude (Claude Code and chat) and ChatGPT were used; components and verification are listed in the report's Assistance Disclosure.
