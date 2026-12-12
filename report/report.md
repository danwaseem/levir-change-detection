# Deep Learning for Building Change Detection in Multi-Temporal Satellite Imagery

Sneha Singh, Ritika Mukesh Neema, Danish Waseem, and Rajesh Paruchuri

Department of Applied Data Science, San Jose State University, San Jose, CA, USA

DATA 255 Deep Learning Vision, Fall 2026 · Team BuildSafe Vision

GitHub: https://github.com/danwaseem/levir-change-detection

> **Source of truth.** This markdown mirrors `report_ieee.tex`, which builds the
> submitted IEEE PDF (`pdflatex report_ieee.tex`, 8 pages). A Word/DOCX build of
> the same content is produced by `build_ieee_report.py`. Every number traces to
> an artifact under `results/`; see `docs/REPORT_NUMBERS.md`.

## Abstract

Building change detection from bi-temporal satellite imagery is hard because illumination, vegetation, and sensor variation mimic structural change while real construction or demolition covers only about 5% of pixels. We evaluate early-fusion against Siamese late-fusion U-Nets for binary building-change segmentation on LEVIR-CD under a single matched protocol. We reimplement the Daudt triad (FC-EF, FC-Siam-diff, FC-Siam-conc) in one PyTorch package, score a non-learned absolute RGB-difference reference on the same tiles and metrics, and run a nine-run GPU matrix with three seeds on the principal comparison plus one-factor loss and augmentation ablations. The primary metric, change-class F1 at threshold 0.5, was fixed in the project proposal before any run. Selection used validation only; the test split was frozen on 2026-11-08 and read once. FC-EF reaches mean validation F1 0.718 ± 0.014 under BCE+Dice over three seeds, FC-Siam-diff 0.543 ± 0.055, and FC-Siam-conc 0.773 on one seed; absolute difference reaches 0.129. BCE-only FC-EF is strongest on validation (0.778) and scores locked test F1 0.780, IoU 0.639, with a 10,000-draw tile-bootstrap 95% interval of [0.770, 0.789]. At width base=16 neither Siamese late fusion nor the added Dice term beats early fusion, so both stated hypotheses are not supported. Stratified analysis shows where the score comes from: tiles with more than 256 changed pixels reach pooled F1 0.790, tiles with 1-256 changed pixels reach 0.088, and 19.0% of empty tiles carry a false alarm.

**Index Terms—** change detection, remote sensing, U-Net, Siamese networks, LEVIR-CD, semantic segmentation, class imbalance

## I. Introduction

Urban mapping needs construction and demolition signals, not every brightness shift between two satellite dates. Shadows, vegetation, seasonal color, and sensor conditions all look like change even when no building moved. We treat the task as dense binary segmentation over a registered before/after pair: every pixel is change or no-change.

**Research question.** Holding the official splits, 256 × 256 tiles, optimizer, schedule, and metrics fixed, does a shared-encoder Siamese U-Net beat a six-channel early-fusion U-Net (FC-EF) on building-change F1, and how do loss choice and paired geometric augmentation change accuracy and compute?

**Hypotheses**, both registered in the proposal before any run. (H1) FC-Siam-diff improves change-class F1 and IoU over FC-EF by comparing dates in feature space, possibly at higher inference cost. (H2) BCE+Dice finds rare change pixels better than BCE alone. Success means honest evidence for or against these claims on a controlled course budget, not an operational monitor.

**Contribution.** We deliver one shared PyTorch codebase covering the Daudt triad on LEVIR-CD, a scored non-learned reference, a nine-run GPU matrix with three seeds on the principal comparison, a dataset audit that names questionable samples, freeze-before-test discipline enforced in code, stratified error analysis with four named failure modes, an independent first-epoch loss verification, and a cross-member artifact reproduction check. All of it is public.

**Scope.** This is a controlled course question answered with mixed evidence. We do not claim state-of-the-art LEVIR numbers, STANet reproduction, or readiness for city-scale monitoring. Section 8 lists the claims we explicitly do not make. Every number below comes from an executed run archived under `results/`.


| **Item**           | **Our choice**                            |
|:-------------------|:------------------------------------------|
| Task               | Binary building-change segmentation       |
| Data               | LEVIR-CD (637 pairs, Texas VHR, 0.5 m/px) |
| Reference          | Absolute RGB difference (val F1 0.129)    |
| Strong baseline    | FC-EF 6-ch U-Net (base=16, 483,169 par.)  |
| Investigation      | FC-Siam-diff / FC-Siam-conc               |
| Pretrained weights | None; all nets trained from scratch       |
| LR schedule        | None; constant Adam 1e-3 throughout       |
| Primary metric     | Change-class F1 @ 0.5 (fixed in proposal) |
| Test policy        | Frozen 2026-11-08, read once, no retuning |
| Main result        | Locked test F1 0.780 (FC-EF + BCE)        |
| H1 / H2            | Neither supported at this width           |

Project at a Glance


## II. Related Work and Reuse Boundary

Chen and Shi released LEVIR-CD together with STANet and popularized change-class F1 for building change detection . The dataset holds 637 very-high-resolution Google Earth pairs (1024 × 1024, 0.5 m/pixel, Texas) with more than 31k labeled change instances. We use their data, their official split, and their F1-first metric style, but we do not rebuild STANet attention or its batch-balanced contrastive loss.

U-Net is the standard encoder–decoder for dense labels . Daudt et al. compared FC-EF, FC-Siam-diff, and FC-Siam-conc for change detection ; those three designs are the architectures we reimplement. Transformer models such as BIT and ChangeFormer raise the public LEVIR ceiling with heavier backbones , and Open-CD tables with the change-detection reality check place typical FC-style scores near 0.81–0.86 under far richer schedules . Those numbers are context only and are not comparable to ours: our nets use width base=16 (0.48–0.56M parameters), train from scratch, and get at most 30 epochs.

Because changed pixels are rare, we study BCE against BCE+Dice, following the Dice-overlap objective popularized for imbalanced segmentation . Table 2 separates what we reused from what the team wrote, as required for an honest contribution claim.


| **Component**                            | **Origin**        |
|:-----------------------------------------|:------------------|
| LEVIR-CD imagery and masks               | Reused, dataset   |
| FC-EF / Siam-diff / Siam-conc designs    | Reused, concepts  |
| U-Net encoder–decoder pattern            | Reused, concept   |
| Soft-Dice objective                      | Reused, concept   |
| PyTorch, NumPy, Pillow, Matplotlib       | Reused, libraries |
| All model code (`models.py`)             | Team-written      |
| Losses, dataloader, tiling, augmentation | Team-written      |
| Metrics, boundary F1, strata, bootstrap  | Team-written      |
| Dataset audit and leakage check          | Team-written      |
| Training loop, early stop, freeze gate   | Team-written      |
| Abs-difference reference and its sweep   | Team-written      |
| Pretrained weights of any kind           | Not used          |

Reused Components vs. Team-Written Code


## III. Dataset, Audit, and Evaluation Protocol

### Source, license, and targets

LEVIR-CD provides binary building construction and demolition masks for academic use under Google Earth imagery terms; we use the public release hosted by the authors, accessed September 2026, and redistribute no imagery. The target is a per-pixel binary label: 1 where a building appeared or disappeared between the two dates, 0 everywhere else. Masks are binarized at intensity  ≥ 128. The official pair split is 445 train / 64 val / 128 test. We cut each 1024 × 1024 pair into 16 non-overlapping 256 × 256 tiles *only after* the pair has been assigned to a split, so the split is grouped by pair and no tile from one pair can appear in two splits (Table 3).


| **Split** | **Pairs** | **Tiles** | **Changed px** | **Role**        |
|:----------|----------:|----------:|---------------:|:----------------|
| Train     |       445 |     7,120 |          4.59% | Learn weights   |
| Val       |        64 |     1,024 |          4.20% | Select / ablate |
| Test      |       128 |     2,048 |          5.09% | One locked read |

Splits and Class Balance


### Audit, bias, privacy, and questionable samples

We audited all 637 pairs before training (). Filename-stem overlap across the three official splits is exactly 0, which rules out trivial identity leakage. Thirty-two masks are not strictly binary: they carry grey pixels at values 156 or 254, 24 in train, 3 in val, 5 in test, affecting 709 pixels in total and at most 134 in any one mask. The  ≥ 128 threshold resolves every one of them deterministically, and 709 pixels is 5 × 10<sup> − 6</sup> of the corpus, so we kept those pairs and report the count rather than silently dropping data. Ten training label files are byte-identical to each other; all ten are empty masks, and all ten sit inside train, so they duplicate the no-change class slightly but cannot leak across splits.

**Bias.** The imagery is Texas-only, from one provider, at one resolution, over a specific period of suburban growth. Building styles, roof materials, lot geometry, and vegetation are therefore narrow, and we make no cross-region claim. **Privacy.** At 0.5 m/pixel the resolvable unit is a building footprint; individual people, faces, and license plates are not resolvable, and the labels describe structures, not occupants. No personal data is processed. **Limits of the audit.** Stem overlap is a filename check, not a geographic one; adjacent scenes could still correlate across splits. A lat/long neighborhood audit needs per-pair coordinates that we could not source from the public release, so this remains an open limitation rather than a cleared risk.

### Preprocessing and pretraining overlap

Preprocessing is a fixed scale by 1/255 into \[0, 1\] with no learned or fitted statistics: we deliberately use no dataset mean/std normalization, so there is no quantity that could be fit on validation or test and leak backwards. Tiling and binarization are likewise fixed rules, not fitted. Augmentation is applied inside the training loader only. No pretrained or externally initialized weights are used anywhere in the study, so pretraining overlap with LEVIR-CD is zero by construction; this also removes the usual confound where an ImageNet-pretrained backbone has already seen related imagery.

### Metrics and test policy

The primary metric is change-class F1 at threshold 0.5, chosen and written into the project proposal before any experiment ran. We chose it because the positive class is about 5% of pixels, which makes overall accuracy uninformative: a constant no-change predictor already scores 94.9% accuracy on test while scoring F1 exactly 0. Secondary metrics are IoU, precision, recall, and a boundary F1 computed on a 3 × 3 dilation-minus-erosion band. Learned models keep threshold 0.5 throughout; only the non-learned reference gets a validation-chosen threshold (0.4), because it has no other parameter to set. Model selection is on validation F1 alone. The test split was frozen on 2026-11-08, is gated in code behind an explicit confirmation flag, was read exactly once, and nothing was retuned afterwards; the run summary records  true and  false.

## IV. Methods

The study has three roles. *Reference baseline*: per-pixel absolute RGB difference, thresholded, no learning. *Strong baseline*: FC-EF, a six-channel early-fusion U-Net. *Team investigation*: shared-encoder FC-Siam-diff and FC-Siam-conc. Fig. 1 shows the shared pipeline; every learned path ends in logits, sigmoid, then threshold 0.5.

<figure><img src="architecture.jpg" id="fig:pipeline" alt="Pipeline. Official LEVIR split first, then non-overlapping 256\times256 tiling; the absolute-difference reference and all three networks share one dataloader, metric module, and evaluation path." /><figcaption aria-hidden="true">Pipeline. Official LEVIR split first, then non-overlapping <span class="math inline">256 × 256</span> tiling; the absolute-difference reference and all three networks share one dataloader, metric module, and evaluation path.</figcaption></figure>

**Architecture, specified for reimplementation.** The shared unit is a ConvBlock: 3 × 3 convolution with padding 1 and no bias, BatchNorm, ReLU, repeated twice. FC-EF stacks the two dates into 6 input channels and runs an encoder with channel ladder 16, 32, 64 and a 128-channel bottleneck, MaxPool(2) between stages; the decoder uses ConvTranspose2d with kernel 2 and stride 2, concatenates the matching skip, applies a ConvBlock, and ends in a 1 × 1 convolution to a single logit channel. The Siamese variants run one weight-shared 3-channel encoder over each date and fuse at every skip and at the bottleneck, by absolute difference \|*f*<sub>*A*</sub> − *f*<sub>*B*</sub>\| for Siam-diff or by channel concatenation for Siam-conc; concatenation doubles the fused width, which is the whole parameter difference between them. Parameter counts are 483,169 (FC-EF), 482,737 (Siam-diff), and 563,889 (Siam-conc). Initialization is PyTorch default; there is no custom init.

**Loss.** BCE is binary cross-entropy with logits, unweighted, with no `pos_weight` and no class rebalancing. Soft Dice is computed per sample over the spatial and channel dimensions as
$$\\mathcal{L}\_{\\text{Dice}} = 1 - \\frac{2\\sum p y + \\varepsilon}{\\sum p + \\sum y + \\varepsilon},\\quad \\varepsilon = 1.0,$$
then averaged over the batch. The combined objective is their unweighted sum, ℒ<sub>BCE</sub> + ℒ<sub>Dice</sub>, at ratio 1:1.

**Optimization.** Adam, learning rate 1e-3, weight decay 1e-4, batch size 4, four dataloader workers. There is *no* learning-rate scheduler: the rate is constant for the whole run. There is no mixed precision, no gradient clipping, and no accumulation. Training runs at most 30 epochs with early stopping on validation F1, patience 8, a minimum of 12 epochs, and a minimum improvement of 1e-4; the reported checkpoint is always the best-validation-F1 epoch, not the last. Augmentation is synchronized horizontal and vertical flips and 90-degree rotations applied identically to A, B, and the mask, so geometry stays registered across dates; no photometric augmentation is used, because color jitter would simulate exactly the illumination confound we are trying to measure. Seeds for the principal comparison are 1511, 42, and 123.

## V. Experimental Design and Fairness

Nine full GPU runs make the study: three seeds of FC-EF and three of FC-Siam-diff under BCE+Dice with augmentation, one FC-Siam-conc seed to complete the triad, one FC-EF BCE-only ablation, and one FC-EF no-augmentation ablation. Every config is archived in `configs/`. The principal comparison changes exactly one thing, the architecture, and each ablation changes exactly one factor while architecture, seed, and everything else stay fixed.

**Tuning effort is equal by construction**, and this is the fairness point that matters most. No architecture received a hyperparameter search. Learning rate, weight decay, batch size, epoch budget, early-stopping rule, threshold, tiling, augmentation policy, and seeds were set once, before the matrix ran, and applied identically to all three networks. No arm was restarted, extended, or re-rolled after a poor result. The consequence is stated plainly: our numbers are not each architecture’s best attainable score, they are each architecture’s score under one shared budget, which is the only comparison this design supports.


| **Factor**                    | **Across arms**                       |
|:------------------------------|:--------------------------------------|
| Pretraining                   | None for every arm                    |
| Input resolution              | 256 × 256 tiles, identical            |
| Train / val / test data       | Identical tiles, identical order      |
| Epoch budget and early stop   | Identical (30 max, patience 8)        |
| Optimizer and LR              | Identical (Adam 1e-3, wd 1e-4)        |
| Evaluation code and threshold | Identical (shared module, 0.5)        |
| Tuning / search effort        | Zero for every arm                    |
| Model size                    | 483k / 483k / 564k (varies by design) |

Controlled Differences Between Arms


**Timing protocol.** Batch-1 latency is measured after training on the GPU with 3 warm-up forward passes, then 10 timed forward passes, with explicit device synchronization around the timed region. Data loading, host-to-device transfer, and preprocessing are outside that number, so it is a pure forward-pass cost and should not be read as end-to-end throughput. Training wall-clock is measured per epoch and summed per run.

**Verification.** A second team member re-derived the locked-test and absolute-difference numbers from the on-disk summaries without retraining, and re-checks every headline number against `metrics.csv` in continuous integration. Unit and smoke tests exercise the model, loss, and metric paths without needing LEVIR on the machine.

## VI. Results

### Reference floor and overview

Absolute RGB difference reaches validation F1 0.129 at its best threshold (0.4), with precision 0.096 and recall 0.193. That floor is the point: the task is not solvable by comparing pixels, because illumination and vegetation shifts produce far more difference mass than buildings do. Fig. 2 places every headline number on one axis.

<figure><img src="comparison_f1_bar.jpg" id="fig:compare" alt="Validation change-class F1 for the reference, the two three-seed means, the triad-completion run, and the locked FC-EF+BCE model (0.778)." /><figcaption aria-hidden="true">Validation change-class F1 for the reference, the two three-seed means, the triad-completion run, and the locked FC-EF+BCE model (0.778).</figcaption></figure>

### Principal comparison

Table 5 is the matched BCE+Dice comparison, every seed shown individually. FC-EF averages 0.718 ± 0.014 across three seeds; FC-Siam-diff averages 0.543 ± 0.055 on the same seeds; FC-Siam-conc reaches 0.773 on its single seed. Spread appears in Fig. 3. Two things are visible. Early fusion is both higher and roughly four times more stable than difference fusion at this width. And the gap is not a Siamese-versus-early-fusion gap, because concatenation fusion is competitive with FC-EF; it is specific to difference fusion. The Siam-diff seeds also disagree about *how* they fail: seed 123 reaches precision 0.941 at recall 0.360, while seed 42 sits near 0.61 on both. A model whose operating point moves that far on a seed change is not a model we would trust at this capacity.


| **Model**              | **Seed** | **Val F1** | **IoU** | **P** | **R** |
|:-----------------------|:---------|-----------:|--------:|------:|------:|
| FC-EF                  | 1511     |      0.702 |   0.541 | 0.734 | 0.673 |
| FC-EF                  | 42       |      0.727 |   0.571 | 0.707 | 0.749 |
| FC-EF                  | 123      |      0.726 |   0.570 | 0.753 | 0.701 |
| FC-EF mean             | 3 seeds  |      0.718 |   0.561 | 0.731 | 0.708 |
| FC-EF sample SD        | 3 seeds  |      0.014 |   0.017 | 0.023 | 0.038 |
| Siam-diff              | 1511     |      0.503 |   0.336 | 0.674 | 0.402 |
| Siam-diff              | 42       |      0.606 |   0.435 | 0.608 | 0.604 |
| Siam-diff              | 123      |      0.521 |   0.352 | 0.941 | 0.360 |
| Siam-diff mean         | 3 seeds  |      0.543 |   0.374 | 0.741 | 0.455 |
| Siam-diff SD           | 3 seeds  |      0.055 |   0.053 | 0.176 | 0.131 |
| Siam-conc<sup>\*</sup> | 1511     |      0.773 |   0.630 | 0.836 | 0.719 |

Principal and Triad Runs (BCE+Dice, Aug On)


  

<sup>\*</sup>Single-seed triad completion under identical loss and augmentation settings; not part of the Siam-diff mean used to judge H1. Spread is the sample standard deviation (*n* − 1). Latency is in Table 10.

<figure><img src="seed_variability_boxplot.jpg" id="fig:seeds" alt="Seed spread for the principal BCE+Dice comparison. FC-EF is higher and markedly tighter than FC-Siam-diff." /><figcaption aria-hidden="true">Seed spread for the principal BCE+Dice comparison. FC-EF is higher and markedly tighter than FC-Siam-diff.</figcaption></figure>

### Reliability and the two uncertainty sources

We keep two different uncertainties apart, because they answer different questions. *Training variability* is how much the score moves when only the seed changes, with the data fixed: sample SD 0.014 for FC-EF and 0.055 for FC-Siam-diff over seeds 1511, 42, and 123. *Finite-test-sample uncertainty* is how much the score would move on a different draw of test tiles, with the model fixed: a 10,000-draw tile bootstrap of pooled test F1 gives 95% interval \[0.770, 0.789\], a half-width of about 0.010. For this study the seed effect on the weaker arm is roughly five times the test-sampling effect, which is why we ran three seeds rather than reporting one run with a confidence interval.

We make no statistical significance claim. Three seeds cannot support a hypothesis test, and we do not run one; the 0.718 against 0.543 gap is reported as a large and consistent difference under matched budgets, not as a *p*-value. FC-Siam-conc and both ablations are single-seed and are labeled as such everywhere they appear; no conclusion rests on a single-seed number alone.

**Artifact discipline.** Every table metric is the best-validation-F1 record from that run’s `summary.json`, cross-checked against `metrics.csv`. We do not quote the legacy validation `threshold_sweep` blocks in the stored summaries: they were computed from last-epoch weights after early stopping, and are labeled as such in the artifacts. Separately, we do not quote an optimal threshold from those sweeps at all, because the sweep grid runs 0.3–0.7 and the F1 argmax lands on the grid *floor* of 0.3 in 8 of 9 runs, which cannot distinguish a true optimum at 0.3 from an optimum below the grid. The reported numbers use the pre-registered 0.5 and are unaffected.

### One-factor ablations

Table 6 holds architecture and seed fixed at FC-EF and 1511, changing one factor at a time. Both results contradict our expectations. Dropping Dice raises validation F1 from 0.702 to 0.778, and dropping augmentation raises it from 0.702 to 0.745. We report these as single-seed results, which matters: the FC-EF seed SD is 0.014, so the 0.043 no-augmentation gap is about three seed-SDs and the 0.076 BCE gap is about five, but with one seed per cell we cannot separate the factor from seed noise with confidence. The BCE result is the stronger of the two and is the configuration we locked. A plausible reading of the Dice result is that at 4.6% positive rate the per-sample Dice term is dominated by the many near-empty tiles, where its gradient is noisy; we did not test that explanation, and label it a conjecture.


| **Setting**             | **Val F1** |   **IoU** | **P** | **R** |
|:------------------------|-----------:|----------:|------:|------:|
| BCE+Dice, aug on (ref.) |      0.702 |     0.541 | 0.734 | 0.673 |
| BCE only, aug on        |  **0.778** | **0.636** | 0.751 | 0.806 |
| BCE+Dice, aug off       |      0.745 |     0.594 | 0.764 | 0.728 |

FC-EF One-Factor Ablations (Seed 1511)


<figure><img src="ablation_f1_bar.jpg" id="fig:ablation" alt="FC-EF one-factor ablations at seed 1511. BCE-only is strongest." /><figcaption aria-hidden="true">FC-EF one-factor ablations at seed 1511. BCE-only is strongest.</figcaption></figure>

<figure><img src="val_f1_trajectories.jpg" id="fig:traj" alt="Validation F1 per epoch at seed 1511. FC-EF+BCE rises fastest and peaks highest among matched runs." /><figcaption aria-hidden="true">Validation F1 per epoch at seed 1511. FC-EF+BCE rises fastest and peaks highest among matched runs.</figcaption></figure>

### Locked test

The locked configuration is FC-EF + BCE + augmentation at seed 1511, selected on validation F1 0.778 at epoch 13. Fig. 6 shows its learning curves and Fig. 7 its validation precision/recall trace. Table 7 reports the single test read. Test tracks validation within 0.002 F1, so the freeze held and the validation protocol was not overfit. Table 8 gives the full pixel confusion matrix behind that number: the model finds 79.0% of changed pixels and raises false alarms on 1.27% of unchanged pixels, but because unchanged pixels outnumber changed ones about 19 to 1, that small rate still produces 1.62M false positives against 5.40M true positives, which is exactly why precision sits at 0.770.

<figure><img src="locked_learning_curves.jpg" id="fig:curves" alt="Locked FC-EF+BCE training and validation loss with validation F1 and IoU. Best epoch 13." /><figcaption aria-hidden="true">Locked FC-EF+BCE training and validation loss with validation F1 and IoU. Best epoch 13.</figcaption></figure>

<figure><img src="locked_precision_recall.jpg" id="fig:pr" alt="Validation precision and recall per epoch for the locked run." /><figcaption aria-hidden="true">Validation precision and recall per epoch for the locked run.</figcaption></figure>


| **Split**         |                                        **F1** | **IoU** | **P** | **R** | **Bnd F1** |
|:------------------|----------------------------------------------:|--------:|------:|------:|-----------:|
| Val (best ep. 13) |                                         0.778 |   0.636 | 0.751 | 0.806 |      0.338 |
| Test (one read)   |                                         0.780 |   0.639 | 0.770 | 0.790 |      0.356 |
| Test 95% CI       | \[0.770, 0.789\], 10,000 tile-bootstrap draws |         |       |       |            |

Locked Test, Read Once



| **Truth ∖ Pred** | **Change** | **No change** | **Row total** |
|:-----------------|-----------:|--------------:|--------------:|
| Changed          |  5,403,787 |     1,433,617 |     6,837,404 |
| Unchanged        |  1,617,437 |   125,762,887 |   127,380,324 |
| Column total     |  7,021,224 |   127,196,504 |   134,217,728 |

Locked-Test Pixel Confusion Matrix


## VII. Error Analysis

Table 9 stratifies the 2,048 locked-test tiles by how much change the ground truth actually contains, computed from per-tile metrics with no retrain. The headline 0.780 is almost entirely earned on large-change tiles. Pooled F1 is 0.780 while mean per-tile F1 is only 0.297, and 59.1% of tiles score exactly zero; that is not a contradiction but a direct consequence of pooling, since 1,113 of 2,048 tiles contain no change at all and any false positive there scores zero with no way to recover.


| **Stratum**                | **N** | **Pooled F1** | **Mean tile F1** | **Signal**        |
|:---------------------------|------:|--------------:|-----------------:|:------------------|
| Empty (0 px)               |  1113 |           n/a |              n/a | 19.0% false alarm |
| Small (1–256 px)           |    61 |         0.088 |            0.078 | recall 0.129      |
| Large (&gt;<!-- -->256 px) |   874 |         0.790 |            0.691 | recall 0.791      |
| All tiles                  |  2048 |         0.780 |            0.297 | CI 0.770–0.789    |

Locked-Test Error Strata (No Retrain)


<figure><img src="six_annotated_part1.jpg" id="fig:gallery1" alt="Qualitative successes and a false alarm, locked test: before, after, ground truth, prediction at 0.5. Tile 72, a large building change recovered cleanly; tile 939, a smaller change still recovered; tile 95, an empty ground truth where the model predicts change anyway (FM2)." /><figcaption aria-hidden="true">Qualitative successes and a false alarm, locked test: before, after, ground truth, prediction at 0.5. Tile 72, a large building change recovered cleanly; tile 939, a smaller change still recovered; tile 95, an empty ground truth where the model predicts change anyway (FM2).</figcaption></figure>

<figure><img src="six_annotated_part2.jpg" id="fig:gallery2" alt="Three failure cases from the same locked run. Tile 33, a true change missed entirely (FM1); tile 762, change predicted with no pixel overlap with the label; tile 720, over-segmentation, where predicted area far exceeds the labelled footprint (FM4)." /><figcaption aria-hidden="true">Three failure cases from the same locked run. Tile 33, a true change missed entirely (FM1); tile 762, change predicted with no pixel overlap with the label; tile 720, over-segmentation, where predicted area far exceeds the labelled footprint (FM4).</figcaption></figure>

Figs. 8 and 9 show six documented tiles from this run, chosen before the strata were computed: two successes, and four failures spanning every category below. Four failure modes recur.

**FM1, small-structure misses.** Tiles with 1–256 changed pixels reach pooled F1 0.088 and 49 of 61 score exactly zero. Cause is a method limitation, not a data one: three max-pool stages reduce a 256 × 256 tile to 32 × 32 at the bottleneck, so a 16 × 16-pixel building survives as roughly two cells, and the unweighted BCE gradient from those pixels is negligible against the background. Proposed remedy, untested here: a shallower stride or a multi-scale head, with the evaluation code unchanged.

**FM2, false alarms on empty tiles.** 212 of 1,113 no-change tiles carry at least one predicted change pixel, a 19.0% rate. Cause is data-side, the illumination and vegetation confound the reference baseline also fell to. The diagnostic we designed but could not run within budget is an identical-pair probe: feed (*A*, *A*) and measure predicted mass, which under a correct model must be zero, so any mass is a direct lower bound on single-image texture shortcutting.

**FM3, operating-point instability under difference fusion.** Across seeds, FC-Siam-diff precision ranges 0.608–0.941 and recall 0.360–0.604. Cause is method-side: \|*f*<sub>*A*</sub> − *f*<sub>*B*</sub>\| discards *which* date had the building, so construction and demolition collapse into one signal and the decoder must recover sign from context. Concatenation keeps that information and does not show the instability, which is consistent with this reading.

**FM4, boundary thickening.** Boundary F1 is 0.356 against region F1 0.780, so roughly half the region quality is lost at edges. Cause is method-side: transposed-convolution upsampling from a 32 × 32 bottleneck cannot place a crisp edge at 0.5 m resolution. Remedy proposed, untested: a boundary-aware loss term or a tolerance band in the metric for a secondary reading.

**Hypotheses.** H1 is not supported: FC-Siam-diff scores 0.543 against FC-EF 0.718. Because FC-Siam-conc reaches 0.773 on one seed, the finding is specific to difference fusion at this capacity and is not a verdict on Siamese designs in general. H2 is not supported: BCE alone scores 0.778 against BCE+Dice 0.702 on the ablation seed.

### Independent correctness checks

Two checks test the pipeline rather than the model. First, *trivial-predictor anchors*: a constant all-change predictor scores validation F1 0.081 and a constant all-no-change predictor scores 0, confirming the metric rewards neither degenerate output. Second, an *independent first-epoch loss verification* (`make initloss`). From the measured class balance alone, a constant base-rate predictor must score cross-entropy *H*(0.0459) = 0.186 nats and an uninformed one ln 2 = 0.693. The measured first-epoch training BCE is 0.163: below ln 2, which rules out labels left at 0/255 scale, and below *H*(*p*), meaning the network beat the class prior inside one epoch. Epoch-1 validation F1 of 0.524 corroborates that independently, since a constant base-rate predictor thresholds to all-no-change and scores F1 0. The BCE+Dice and BCE runs at seed 1511 differ only in the loss, and their first-epoch difference of 0.880 falls where a Dice term should sit when predicted and true masks barely overlap. Two scoring defects found in internal review were fixed before the locked read: post-training analyses were running on last-epoch rather than best-epoch weights, and the reference baseline’s accuracy omitted true negatives.

## VIII. Compute, Claims, and Responsible Use

Training ran in a containerized university GPU lab on a single NVIDIA GeForce RTX 4090 with 24,564 MiB of memory, driver 610.47.03, CUDA 12.1, PyTorch 2.5.1+cu121, Python 3.10.22. The nine runs consumed 431 minutes of wall clock in total, 7.2 GPU-hours, averaging 47.9 minutes per run with a range of 29.1 to 67.3 minutes; the spread tracks how early the early-stopping rule fired, between 12 and 28 epochs. Input is 256 × 256 × 6 at batch size 4. Artifact verification ran separately on Darwin arm64 with Python 3.13.5 and PyTorch 2.10.0, CPU only. Checkpoints are excluded from version control; the archived metric summaries are sufficient to re-derive every number without retraining.


| **Model**        | **Params** | **Train** | **Batch-1** | **Val F1** |
|:-----------------|-----------:|----------:|------------:|-----------:|
| FC-EF (BCE)      |    483,169 |  50.7 min |     1.37 ms |      0.778 |
| FC-EF (BCE+Dice) |    483,169 |  63.1 min |     1.51 ms |      0.702 |
| FC-Siam-diff     |    482,737 |  46.5 min |     2.13 ms |      0.503 |
| FC-Siam-conc     |    563,889 |  48.4 min |     2.84 ms |      0.773 |

Compute and Cost (Seed 1511)


At 1.37 ms per tile, FC-EF forwards about 730 tiles/s, roughly 46 full 1024 × 1024 pairs per second on this GPU, excluding I/O and preprocessing. It is both the most accurate and the cheapest of the learned models, so on this evidence there is no accuracy–cost tradeoff to negotiate at base=16.

**Claims we do not make.** We do not claim state of the art on LEVIR-CD, nor any comparison with STANet, BIT, ChangeFormer, or Open-CD entries ; those are context only and were trained under schedules we did not match. We do not claim that Siamese architectures are inferior in general, only that difference fusion underperforms at base=16 under this budget. We do not claim BCE+Dice is a bad objective, only that it did not help here on one seed. We do not claim statistical significance for any comparison. We do not claim geographic generalization beyond Texas, sensor generalization beyond 0.5 m/px Google Earth imagery, or that the filename-stem check clears geographic leakage.

**Responsible use.** LEVIR-CD is licensed for academic use under Google Earth terms and we redistribute none of it. This is a course study, not a deployable system: there is no inference service, no monitoring pipeline, and no operational validation. We make no medical, safety-critical, legal, enforcement, or surveillance claims. Two concrete misuse risks follow from our own error analysis and should gate any reuse. A 19.0% false-alarm rate on unchanged tiles makes the model unsuitable for any automated action against a property owner; and near-zero recall on small structures means absence of a detection is not evidence that nothing was built. Any downstream use requires a human reviewer on every positive and an explicit understanding that negatives are unreliable at small scales.

## IX. Future Work

Hold the protocol fixed and widen capacity past base=16, so the Daudt comparison is not capacity-bound; our negative H1 may simply not survive at a width where difference fusion has room to work. Add seeds to FC-Siam-conc and to both ablations, which are the weakest links in the current evidence. Run the identical-pair probe of FM2 to quantify texture shortcutting. Extend the threshold grid below 0.3 so the sweep floor stops binding. Replace the filename-stem check with a lat/long neighborhood audit if coordinates can be sourced. Attack small-object recall with a multi-scale head or boundary-aware loss, leaving the evaluation code untouched so results stay comparable.

## X. Conclusion

Under one matched LEVIR-CD protocol, learned segmentation beats pixel differencing decisively, 0.780 against 0.129 F1. Early fusion beat difference fusion on the three-seed comparison, 0.718 against 0.543, and was four times more stable across seeds; BCE alone beat BCE+Dice in the controlled ablation; the frozen FC-EF+BCE model scored test F1 0.780 with a bootstrap interval of \[0.770, 0.789\]. Both registered hypotheses are therefore not supported at base=16. We think the negative answer is the useful one here, because the comparison was fair by construction, the test split was read once, and the stratified analysis shows precisely where the headline number comes from and where the model fails.

## Contributions

All four members contributed substantively; the split below is lead and support. Per-member artifact lists are in and .


| **Member** | **Lead**                                                                                                               | **Supports**                      |
|:-----------|:-----------------------------------------------------------------------------------------------------------------------|:----------------------------------|
| Sneha      | Dataset audit, leakage check, abs-diff reference, protocol and freeze                                                  | Split manifest, dataset card      |
| Danish     | Model implementations, nine-run GPU matrix, locked-test execution, H1/H2                                               | Dataloader, summary QA            |
| Ritika     | Config and seed matrix, loss implementations, failure-mode gallery, scoring-integrity fixes, initial-loss verification | Responsible-use text, GPU configs |
| Rajesh     | Metrics module, latency protocol, figures, environment capture, report build                                           | Locked-test verification          |

Team Contributions (Lead + Support)


## Assistance Disclosure

Anthropic Claude (Claude Code) was used as a coding and writing assistant in three specific ways. First, *code review*: it reviewed the training and scoring code and identified two defects the team then fixed, namely post-training analyses running on last-epoch instead of best-epoch weights, and the absolute-difference baseline omitting true negatives from its accuracy. Second, it wrote the first-epoch loss verification script described in Section VII-A, which the team reviewed and ran. Third, it assisted with wording and structure of this report. All experiments, all training runs, the dataset audit, the figures, and the freeze protocol were designed and executed by the team. Every number in this report was produced by an executed run and re-checked against the artifact files under `results/` by a team member; no value was supplied by a language model.

## References

[1] H. Chen and Z. Shi, "A spatial-temporal attention-based method and a new dataset for remote sensing image change detection," *Remote Sensing*, vol. 12, no. 10, art. 1662, 2020, doi: 10.3390/rs12101662. Dataset: https://justchenhao.github.io/LEVIR/.

[2] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in *Proc. MICCAI*, 2015, pp. 234-241, doi: 10.1007/978-3-319-24574-4_28.

[3] R. C. Daudt, B. Le Saux, and A. Boulch, "Fully convolutional Siamese networks for change detection," in *Proc. IEEE ICIP*, 2018, pp. 4063-4067, doi: 10.1109/ICIP.2018.8451652.

[4] H. Chen and Z. Shi, STANet (public research implementation). https://github.com/justchenhao/STANet (accessed Nov. 2026).

[5] Open-CD, LEVIR-CD benchmark tables (context only). https://github.com/likyoo/open-cd (accessed Nov. 2026).

[6] I. Corley, C. Robinson, and A. Ortiz, "A change detection reality check," arXiv:2402.06994, 2024 (context only).

[7] H. Chen, Z. Qi, and Z. Shi, "Remote sensing image change detection with transformers," *IEEE Trans. Geosci. Remote Sens.*, vol. 60, 2022, art. 5607514, doi: 10.1109/TGRS.2021.3095166 (context only).

[8] W. G. C. Bandara and V. M. Patel, "A transformer-based Siamese network for change detection," in *Proc. IEEE IGARSS*, 2022, pp. 207-210, doi: 10.1109/IGARSS46834.2022.9883686 (context only).

[9] F. Milletari, N. Navab, and S.-A. Ahmadi, "V-Net: Fully convolutional neural networks for volumetric medical image segmentation," in *Proc. 3DV*, 2016, pp. 565-571, doi: 10.1109/3DV.2016.79.
