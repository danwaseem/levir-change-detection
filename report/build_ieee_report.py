#!/usr/bin/env python3
"""Build the DATA 255 LEVIR-CD final report in IEEE two-column Word format.

Creates the DOCX (Times New Roman, two-column), then export to PDF with Word
or LibreOffice. Content is kept in step with report/report.md; every number
traces to an artifact under results/ (see docs/REPORT_NUMBERS.md).
"""
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, Twips

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures_compressed"
OUT = ROOT / "DATA255_BuildSafeVision_IEEE.docx"
PDF_OUT = ROOT / "DATA255_BuildSafeVision_IEEE.pdf"
FIG_W = Inches(3.45)


def set_run_font(run, size=10, bold=False, italic=False):
    run.font.name = "Times New Roman"
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), "Times New Roman")


def add_page_field(paragraph):
    run = paragraph.add_run()
    set_run_font(run, size=8)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(end)


def set_columns(section, n, space_twips=288):
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), str(n))
    if n > 1:
        cols.set(qn("w:space"), str(space_twips))
    else:
        cols.attrib.pop(qn("w:space"), None)


def configure_page(section):
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.left_margin = Inches(0.63)
    section.right_margin = Inches(0.63)
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.6)
    section.header_distance = Inches(0.3)
    section.footer_distance = Inches(0.3)
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    add_page_field(p)


def P(doc, text="", size=10, bold=False, italic=False, align="justify",
      before=0, after=0, first=0, center=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = 1.2
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    if first:
        pf.first_line_indent = Inches(first)
    if center or align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "left":
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if text:
        run = p.add_run(text)
        set_run_font(run, size=size, bold=bold, italic=italic)
    return p


def heading(doc, text):
    return P(doc, text, size=10, bold=True, align="center", before=12, after=4, center=True)


def subhead(doc, text):
    return P(doc, text, size=10, italic=True, align="left", before=8, after=2)


def body(doc, text, indent=True):
    return P(doc, text, size=10, align="justify", before=0, after=3, first=0.15 if indent else 0)


def caption(doc, text):
    return P(doc, text, size=8, align="center", before=1, after=6, center=True)


def figure(doc, path, cap, width=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run()
    run.add_picture(str(path), width=width or FIG_W)
    caption(doc, cap)


def shade_header(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "F2F2F2")
    shd.set(qn("w:val"), "clear")
    tcPr.append(shd)


def set_cell_border(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "666666")
        tcBorders.append(el)
    tcPr.append(tcBorders)


def set_table_fixed(table, widths):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tbl = table._tbl
    tblPr = tbl.tblPr
    total = sum(widths)
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:w"), str(total))
    tblW.set(qn("w:type"), "dxa")
    layout = tblPr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tblPr.append(layout)
    layout.set(qn("w:type"), "fixed")
    grid = tbl.find(qn("w:tblGrid"))
    if grid is not None:
        for child in list(grid):
            grid.remove(child)
    else:
        grid = OxmlElement("w:tblGrid")
        tblPr.addnext(grid)
    for w in widths:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(w))
        grid.append(gc)
    for row in table.rows:
        for cell, w in zip(row.cells, widths):
            cell.width = Twips(w)
            tcPr = cell._tc.get_or_add_tcPr()
            tcW = tcPr.find(qn("w:tcW"))
            if tcW is None:
                tcW = OxmlElement("w:tcW")
                tcPr.append(tcW)
            tcW.set(qn("w:w"), str(w))
            tcW.set(qn("w:type"), "dxa")


def add_table(doc, headers, rows, widths, font_size=8, compact=False):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    set_table_fixed(table, widths)
    pad = Pt(0) if compact else Pt(1)
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = pad
        p.paragraph_format.space_after = pad
        if compact:
            p.paragraph_format.line_spacing = 1.0
        run = p.add_run(h)
        set_run_font(run, size=font_size, bold=True)
        shade_header(cell)
        set_cell_border(cell)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = table.rows[i + 1].cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (j == 0 or compact) else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = pad
            p.paragraph_format.space_after = pad
            if compact:
                p.paragraph_format.line_spacing = 1.0
            run = p.add_run(val)
            set_run_font(run, size=font_size)
            set_cell_border(cell)
            if compact:
                # Avoid mid-number wraps that look like overlaps in narrow IEEE columns.
                tcPr = cell._tc.get_or_add_tcPr()
                no_wrap = tcPr.find(qn("w:noWrap"))
                if no_wrap is None:
                    tcPr.append(OxmlElement("w:noWrap"))
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(8 if compact else 6)
    return table


def table_title(doc, text, before=8, after=2):
    P(doc, text, size=8, bold=True, align="center", before=before, after=after, center=True)




ABSTRACT = (
    "Building change detection from bi-temporal satellite imagery is hard because "
    "illumination, vegetation, and sensor variation mimic structural change while real "
    "construction or demolition covers only about 5% of pixels. We evaluate early-fusion "
    "against Siamese late-fusion U-Nets for binary building-change segmentation on "
    "LEVIR-CD under a single matched protocol. We reimplement the Daudt triad (FC-EF, "
    "FC-Siam-diff, FC-Siam-conc) in one PyTorch package, score a non-learned absolute "
    "RGB-difference reference on the same tiles and metrics, and run a nine-run GPU matrix "
    "with three seeds on the principal comparison plus one-factor loss and augmentation "
    "ablations. The primary metric, change-class F1 at threshold 0.5, was fixed in the "
    "project proposal before any run. Selection used validation only; the test split was "
    "frozen on 2026-11-08 and read once. FC-EF reaches mean validation F1 0.718 +/- 0.014 "
    "under BCE+Dice over three seeds, FC-Siam-diff 0.543 +/- 0.055, and FC-Siam-conc 0.773 "
    "on one seed; absolute difference reaches 0.129. BCE-only FC-EF is strongest on "
    "validation (0.778) and scores locked test F1 0.780, IoU 0.639, with a 10,000-draw "
    "tile-bootstrap 95% interval of [0.770, 0.789]. At width base=16 neither Siamese late "
    "fusion nor the added Dice term beats early fusion, so both stated hypotheses are not "
    "supported. Stratified analysis shows where the score comes from: tiles with more than "
    "256 changed pixels reach pooled F1 0.790, tiles with 1-256 changed pixels reach 0.088, "
    "and 19.0% of empty tiles carry a false alarm."
)

INDEX_TERMS = (
    "change detection, remote sensing, U-Net, Siamese networks, LEVIR-CD, "
    "semantic segmentation, class imbalance"
)


def build_body(doc, FIG, Inches, Pt, WD_BREAK, heading, subhead, body, figure,
               table_title, add_table, P):

    # ---------------------------------------------------------------- I
    heading(doc, "I.  INTRODUCTION")
    body(doc,
         "Urban mapping needs construction and demolition signals, not every brightness "
         "shift between two satellite dates. Shadows, vegetation, seasonal color, and "
         "sensor conditions all look like change even when no building moved. We treat the "
         "task as dense binary segmentation over a registered before/after pair: every "
         "pixel is change or no-change.", indent=False)
    body(doc,
         "Research question. Holding the official splits, 256x256 tiles, optimizer, "
         "schedule, and metrics fixed, does a shared-encoder Siamese U-Net beat a "
         "six-channel early-fusion U-Net (FC-EF) on building-change F1, and how do loss "
         "choice and paired geometric augmentation change accuracy and compute?")
    body(doc,
         "Hypotheses, both registered in the proposal before any run. (H1) FC-Siam-diff "
         "improves change-class F1 and IoU over FC-EF by comparing dates in feature space, "
         "possibly at higher inference cost. (H2) BCE+Dice finds rare change pixels better "
         "than BCE alone. Success means honest evidence for or against these claims on a "
         "controlled course budget, not an operational monitor.")
    body(doc,
         "Contribution. We deliver one shared PyTorch codebase covering the Daudt triad on "
         "LEVIR-CD, a scored non-learned reference, a nine-run GPU matrix with three seeds "
         "on the principal comparison, a dataset audit that names questionable samples, "
         "freeze-before-test discipline enforced in code, stratified error analysis with "
         "four named failure modes, an independent first-epoch loss verification, and a "
         "cross-member artifact reproduction check. All of it is public.")
    body(doc,
         "Scope. This is a controlled course question answered with mixed evidence. We do "
         "not claim state-of-the-art LEVIR numbers, STANet reproduction, or readiness for "
         "city-scale monitoring. Section VIII lists the claims we explicitly do not make. "
         "Every number below comes from an executed run archived under results/.")

    table_title(doc, "TABLE I.  PROJECT AT A GLANCE")
    add_table(doc, ["Item", "Our choice"], [
        ["Task", "Binary building-change segmentation"],
        ["Data", "LEVIR-CD (637 pairs, Texas VHR, 0.5 m/px)"],
        ["Reference", "Absolute RGB difference (val F1 0.129)"],
        ["Strong baseline", "FC-EF 6-ch U-Net (base=16, 483,169 par.)"],
        ["Investigation", "FC-Siam-diff / FC-Siam-conc"],
        ["Pretrained weights", "None. All nets trained from scratch"],
        ["LR schedule", "None. Constant Adam 1e-3 throughout"],
        ["Primary metric", "Change-class F1 @ 0.5 (fixed in proposal)"],
        ["Test policy", "Frozen 2026-11-08, read once, no retuning"],
        ["Main result", "Locked test F1 0.780 (FC-EF + BCE)"],
        ["H1 / H2", "Neither supported at this width"],
    ], [1500, 3500], font_size=7, compact=True)

    # ---------------------------------------------------------------- II
    heading(doc, "II.  RELATED WORK AND REUSE BOUNDARY")
    body(doc,
         "Chen and Shi released LEVIR-CD together with STANet and popularized change-class "
         "F1 for building change detection [1], [4]. The dataset holds 637 very-high-"
         "resolution Google Earth pairs (1024x1024, 0.5 m/pixel, Texas) with more than 31k "
         "labeled change instances. We use their data, their official split, and their "
         "F1-first metric style, but we do not rebuild STANet attention or its "
         "batch-balanced contrastive loss.", indent=False)
    body(doc,
         "U-Net is the standard encoder-decoder for dense labels [2]. Daudt et al. compared "
         "FC-EF, FC-Siam-diff, and FC-Siam-conc for change detection [3]; those three "
         "designs are the architectures we reimplement. Transformer models such as BIT and "
         "ChangeFormer raise the public LEVIR ceiling with heavier backbones [7], [8], and "
         "Open-CD tables with the change-detection reality check place typical FC-style "
         "scores near 0.81-0.86 under far richer schedules [5], [6]. Those numbers are "
         "context only and are not comparable to ours: our nets use width base=16 "
         "(0.48-0.56M parameters), train from scratch, and get at most 30 epochs.")
    body(doc,
         "Because changed pixels are rare, we study BCE against BCE+Dice, following the "
         "Dice-overlap objective popularized for imbalanced segmentation [9]. Table II "
         "separates what we reused from what the team wrote, as required for an honest "
         "contribution claim.")

    table_title(doc, "TABLE II.  REUSED COMPONENTS VS. TEAM-WRITTEN CODE")
    add_table(doc, ["Component", "Origin"], [
        ["LEVIR-CD imagery and masks", "Reused, dataset [1]"],
        ["FC-EF / Siam-diff / Siam-conc designs", "Reused, concepts [3]"],
        ["U-Net encoder-decoder pattern", "Reused, concept [2]"],
        ["Soft-Dice objective", "Reused, concept [9]"],
        ["PyTorch, NumPy, Pillow, Matplotlib", "Reused, libraries"],
        ["All model code (models.py)", "Team-written"],
        ["Losses, dataloader, tiling, augmentation", "Team-written"],
        ["Metrics, boundary F1, strata, bootstrap", "Team-written"],
        ["Dataset audit and leakage check", "Team-written"],
        ["Training loop, early stop, freeze gate", "Team-written"],
        ["Abs-difference reference and its sweep", "Team-written"],
        ["Pretrained weights of any kind", "Not used"],
    ], [3100, 1900], font_size=7, compact=True)

    # ---------------------------------------------------------------- III
    heading(doc, "III.  DATASET, AUDIT, AND EVALUATION PROTOCOL")

    subhead(doc, "A.  Source, license, and targets")
    body(doc,
         "LEVIR-CD [1] provides binary building construction and demolition masks for "
         "academic use under Google Earth imagery terms; we use the public release hosted "
         "by the authors, accessed September 2026, and redistribute no imagery. The target "
         "is a per-pixel binary label: 1 where a building appeared or disappeared between "
         "the two dates, 0 everywhere else. Masks are binarized at intensity >= 128. The "
         "official pair split is 445 train / 64 val / 128 test. We cut each 1024x1024 pair "
         "into 16 non-overlapping 256x256 tiles only after the pair has been assigned to a "
         "split, so the split is grouped by pair and no tile from one pair can appear in "
         "two splits (Table III).", indent=False)

    table_title(doc, "TABLE III.  SPLITS AND CLASS BALANCE")
    add_table(doc, ["Split", "Pairs", "Tiles", "Changed px", "Role"], [
        ["Train", "445", "7,120", "4.59%", "Learn weights"],
        ["Val", "64", "1,024", "4.20%", "Select / ablate"],
        ["Test", "128", "2,048", "5.09%", "One locked read"],
    ], [800, 650, 800, 1050, 1700], font_size=7, compact=True)

    subhead(doc, "B.  Audit, bias, privacy, and questionable samples")
    body(doc,
         "We audited all 637 pairs before training (scripts/levir_quality_audit.py). "
         "Filename-stem overlap across the three official splits is exactly 0, which rules "
         "out trivial identity leakage. Thirty-two masks are not strictly binary: they "
         "carry grey pixels at values 156 or 254, 24 in train, 3 in val, 5 in test, "
         "affecting 709 pixels in total and at most 134 in any one mask. The >= 128 "
         "threshold resolves every one of them deterministically, and 709 pixels is 5e-6 of "
         "the corpus, so we kept those pairs and report the count rather than silently "
         "dropping data. Ten training label files are byte-identical to each other; all ten "
         "are empty masks, and all ten sit inside train, so they duplicate the no-change "
         "class slightly but cannot leak across splits.", indent=False)
    body(doc,
         "Bias. The imagery is Texas-only, from one provider, at one resolution, over a "
         "specific period of suburban growth. Building styles, roof materials, lot "
         "geometry, and vegetation are therefore narrow, and we make no cross-region claim. "
         "Privacy. At 0.5 m/pixel the resolvable unit is a building footprint; individual "
         "people, faces, and license plates are not resolvable, and the labels describe "
         "structures, not occupants. No personal data is processed. Limits of the audit. "
         "Stem overlap is a filename check, not a geographic one; adjacent scenes could "
         "still correlate across splits. A lat/long neighborhood audit needs per-pair "
         "coordinates that we could not source from the public release, so this remains an "
         "open limitation rather than a cleared risk.")

    subhead(doc, "C.  Preprocessing and pretraining overlap")
    body(doc,
         "Preprocessing is a fixed scale by 1/255 into [0,1] with no learned or fitted "
         "statistics: we deliberately use no dataset mean/std normalization, so there is no "
         "quantity that could be fit on validation or test and leak backwards. Tiling and "
         "binarization are likewise fixed rules, not fitted. Augmentation is applied inside "
         "the training loader only. No pretrained or externally initialized weights are "
         "used anywhere in the study, so pretraining overlap with LEVIR-CD is zero by "
         "construction; this also removes the usual confound where an ImageNet-pretrained "
         "backbone has already seen related imagery.", indent=False)

    subhead(doc, "D.  Metrics and test policy")
    body(doc,
         "The primary metric is change-class F1 at threshold 0.5, chosen and written into "
         "the project proposal before any experiment ran. We chose it because the positive "
         "class is about 5% of pixels, which makes overall accuracy uninformative: a "
         "constant no-change predictor already scores 94.9% accuracy on test while scoring "
         "F1 exactly 0. Secondary metrics are IoU, precision, recall, and a boundary F1 "
         "computed on a 3x3 dilation-minus-erosion band. Learned models keep threshold 0.5 "
         "throughout; only the non-learned reference gets a validation-chosen threshold "
         "(0.4), because it has no other parameter to set. Model selection is on validation "
         "F1 alone. The test split was frozen on 2026-11-08, is gated in code behind an "
         "explicit confirmation flag, was read exactly once, and nothing was retuned "
         "afterwards; the run summary records test_set_touched: true and "
         "retuned_after_test: false.", indent=False)

    # ---------------------------------------------------------------- IV
    heading(doc, "IV.  METHODS")
    body(doc,
         "The study has three roles. Reference baseline: per-pixel absolute RGB difference, "
         "thresholded, no learning. Strong baseline: FC-EF, a six-channel early-fusion "
         "U-Net. Team investigation: shared-encoder FC-Siam-diff and FC-Siam-conc. Fig. 1 "
         "shows the shared pipeline; every learned path ends in logits, sigmoid, then "
         "threshold 0.5.", indent=False)
    figure(doc, FIG / "architecture.jpg",
           "Fig. 1. Pipeline. Official LEVIR split first, then non-overlapping 256x256 "
           "tiling; the absolute-difference reference and all three networks share one "
           "dataloader, metric module, and evaluation path.")
    body(doc,
         "Architecture, specified for reimplementation. The shared unit is a ConvBlock: "
         "3x3 convolution with padding 1 and no bias, BatchNorm, ReLU, repeated twice. "
         "FC-EF stacks the two dates into 6 input channels and runs an encoder with channel "
         "ladder 16, 32, 64 and a 128-channel bottleneck, MaxPool(2) between stages; the "
         "decoder uses ConvTranspose2d with kernel 2 and stride 2, concatenates the "
         "matching skip, applies a ConvBlock, and ends in a 1x1 convolution to a single "
         "logit channel. The Siamese variants run one weight-shared 3-channel encoder over "
         "each date and fuse at every skip and at the bottleneck, by absolute difference "
         "|fA - fB| for Siam-diff or by channel concatenation for Siam-conc; concatenation "
         "doubles the fused width, which is the whole parameter difference between them. "
         "Parameter counts are 483,169 (FC-EF), 482,737 (Siam-diff), and 563,889 "
         "(Siam-conc). Initialization is PyTorch default; there is no custom init.")
    body(doc,
         "Loss. BCE is binary cross-entropy with logits, unweighted, with no pos_weight and "
         "no class rebalancing. Soft Dice is computed per sample over the spatial and "
         "channel dimensions as 1 - (2*sum(p*y) + eps) / (sum(p) + sum(y) + eps) with "
         "eps = 1.0, then averaged over the batch. The combined objective is their "
         "unweighted sum, BCE + Dice, at ratio 1:1.")
    body(doc,
         "Optimization. Adam, learning rate 1e-3, weight decay 1e-4, batch size 4, four "
         "dataloader workers. There is no learning-rate scheduler: the rate is constant for "
         "the whole run. There is no mixed precision, no gradient clipping, and no "
         "accumulation. Training runs at most 30 epochs with early stopping on validation "
         "F1, patience 8, a minimum of 12 epochs, and a minimum improvement of 1e-4; the "
         "reported checkpoint is always the best-validation-F1 epoch, not the last. "
         "Augmentation is synchronized horizontal and vertical flips and 90-degree "
         "rotations applied identically to A, B, and the mask, so geometry stays registered "
         "across dates; no photometric augmentation is used, because color jitter would "
         "simulate exactly the illumination confound we are trying to measure. Seeds for "
         "the principal comparison are 1511, 42, and 123.")

    # ---------------------------------------------------------------- V
    heading(doc, "V.  EXPERIMENTAL DESIGN AND FAIRNESS")
    body(doc,
         "Nine full GPU runs make the study: three seeds of FC-EF and three of FC-Siam-diff "
         "under BCE+Dice with augmentation, one FC-Siam-conc seed to complete the triad, one "
         "FC-EF BCE-only ablation, and one FC-EF no-augmentation ablation. Every config is "
         "archived in configs/. The principal comparison changes exactly one thing, the "
         "architecture, and each ablation changes exactly one factor while architecture, "
         "seed, and everything else stay fixed.", indent=False)
    body(doc,
         "Tuning effort is equal by construction and this is the fairness point that "
         "matters most. No architecture received a hyperparameter search. Learning rate, "
         "weight decay, batch size, epoch budget, early-stopping rule, threshold, tiling, "
         "augmentation policy, and seeds were set once, before the matrix ran, and applied "
         "identically to all three networks. No arm was restarted, extended, or re-rolled "
         "after a poor result. The consequence is stated plainly: our numbers are not each "
         "architecture's best attainable score, they are each architecture's score under "
         "one shared budget, which is the only comparison this design supports.")

    table_title(doc, "TABLE IV.  CONTROLLED DIFFERENCES BETWEEN ARMS")
    add_table(doc, ["Factor", "Across arms"], [
        ["Pretraining", "None for every arm"],
        ["Input resolution", "256x256 tiles, identical"],
        ["Train / val / test data", "Identical tiles, identical order"],
        ["Epoch budget and early stop", "Identical (30 max, patience 8)"],
        ["Optimizer and LR", "Identical (Adam 1e-3, wd 1e-4)"],
        ["Evaluation code and threshold", "Identical (shared module, 0.5)"],
        ["Tuning / search effort", "Zero for every arm"],
        ["Model size", "483k / 483k / 564k (varies by design)"],
    ], [1900, 3100], font_size=7, compact=True)

    body(doc,
         "Timing protocol. Batch-1 latency is measured after training on the GPU with 3 "
         "warm-up forward passes, then 10 timed forward passes, with explicit device "
         "synchronization around the timed region. Data loading, host-to-device transfer, "
         "and preprocessing are outside that number, so it is a pure forward-pass cost and "
         "should not be read as end-to-end throughput. Training wall-clock is measured per "
         "epoch and summed per run.")
    body(doc,
         "Verification. A second team member re-derived the locked-test and "
         "absolute-difference numbers from the on-disk summaries without retraining, and "
         "scripts/verify_reported_metrics.py re-checks every headline number against "
         "metrics.csv in continuous integration. Unit and smoke tests exercise the model, "
         "loss, and metric paths without needing LEVIR on the machine.")

    # ---------------------------------------------------------------- VI
    heading(doc, "VI.  RESULTS")

    subhead(doc, "A.  Reference floor and overview")
    body(doc,
         "Absolute RGB difference reaches validation F1 0.129 at its best threshold (0.4), "
         "with precision 0.096 and recall 0.193. That floor is the point: the task is not "
         "solvable by comparing pixels, because illumination and vegetation shifts produce "
         "far more difference mass than buildings do. Fig. 2 places every headline number "
         "on one axis.", indent=False)
    figure(doc, FIG / "comparison_f1_bar.jpg",
           "Fig. 2. Validation change-class F1 for the reference, the two three-seed means, "
           "the triad-completion run, and the locked FC-EF+BCE model (0.778).")

    subhead(doc, "B.  Principal comparison")
    body(doc,
         "Table V is the matched BCE+Dice comparison, every seed shown individually. FC-EF "
         "averages 0.718 +/- 0.014 across three seeds; FC-Siam-diff averages 0.543 +/- "
         "0.055 on the same seeds; FC-Siam-conc reaches 0.773 on its single seed. Spread "
         "appears in Fig. 3. Two things are visible. Early fusion is both higher and "
         "roughly four times more stable than difference fusion at this width. And the gap "
         "is not a Siamese-versus-early-fusion gap, because concatenation fusion is "
         "competitive with FC-EF; it is specific to difference fusion. The Siam-diff seeds "
         "also disagree about how they fail: seed 123 reaches precision 0.941 at recall "
         "0.360, while seed 42 sits near 0.61 on both. A model whose operating point moves "
         "that far on a seed change is not a model we would trust at this capacity.",
         indent=False)
    table_title(doc, "TABLE V.  PRINCIPAL AND TRIAD RUNS (BCE+DICE, AUG ON)")
    add_table(doc, ["Model", "Seed", "Val F1", "IoU", "P", "R"], [
        ["FC-EF", "1511", "0.702", "0.541", "0.734", "0.673"],
        ["FC-EF", "42", "0.727", "0.571", "0.707", "0.749"],
        ["FC-EF", "123", "0.726", "0.570", "0.753", "0.701"],
        ["FC-EF mean", "3 seeds", "0.718", "0.561", "0.731", "0.708"],
        ["FC-EF sample SD", "3 seeds", "0.014", "0.017", "0.023", "0.038"],
        ["Siam-diff", "1511", "0.503", "0.336", "0.674", "0.402"],
        ["Siam-diff", "42", "0.606", "0.435", "0.608", "0.604"],
        ["Siam-diff", "123", "0.521", "0.352", "0.941", "0.360"],
        ["Siam-diff mean", "3 seeds", "0.543", "0.374", "0.741", "0.455"],
        ["Siam-diff SD", "3 seeds", "0.055", "0.053", "0.176", "0.131"],
        ["Siam-conc*", "1511", "0.773", "0.630", "0.836", "0.719"],
    ], [1150, 700, 800, 750, 750, 750], font_size=7, compact=True)
    body(doc,
         "*Single-seed triad completion under identical loss and augmentation settings; it "
         "is not part of the Siam-diff mean used to judge H1. Spread is the sample standard "
         "deviation (n-1). Latency is in Table X.", indent=False)
    figure(doc, FIG / "seed_variability_boxplot.jpg",
           "Fig. 3. Seed spread for the principal BCE+Dice comparison. FC-EF is higher and "
           "markedly tighter than FC-Siam-diff.")

    subhead(doc, "C.  Reliability and the two uncertainty sources")
    body(doc,
         "We keep two different uncertainties apart, because they answer different "
         "questions. Training variability is how much the score moves when only the seed "
         "changes, with the data fixed: sample SD 0.014 for FC-EF and 0.055 for "
         "FC-Siam-diff over seeds 1511, 42, and 123. Finite-test-sample uncertainty is how "
         "much the score would move on a different draw of test tiles, with the model "
         "fixed: a 10,000-draw tile bootstrap of pooled test F1 gives 95% interval [0.770, "
         "0.789], a half-width of about 0.010. For this study the seed effect on the weaker "
         "arm is roughly five times the test-sampling effect, which is why we ran three "
         "seeds rather than reporting one run with a confidence interval.", indent=False)
    body(doc,
         "We make no statistical significance claim. Three seeds cannot support a "
         "hypothesis test, and we do not run one; the 0.718 against 0.543 gap is reported "
         "as a large and consistent difference under matched budgets, not as a p-value. "
         "FC-Siam-conc and both ablations are single-seed and are labeled as such "
         "everywhere they appear; no conclusion rests on a single-seed number alone.")
    body(doc,
         "Artifact discipline. Every table metric is the best-validation-F1 record from "
         "that run's summary.json, cross-checked against metrics.csv. We do not quote the "
         "legacy validation threshold_sweep blocks in the stored summaries: they were "
         "computed from last-epoch weights after early stopping, and are labeled as such in "
         "the artifacts. Separately, we do not quote an optimal threshold from those "
         "sweeps at all, because the sweep grid runs 0.3-0.7 and the F1 argmax lands on the "
         "grid floor of 0.3 in 8 of 9 runs, which cannot distinguish a true optimum at 0.3 "
         "from an optimum below the grid. The reported numbers use the pre-registered 0.5 "
         "and are unaffected.")

    subhead(doc, "D.  One-factor ablations")
    body(doc,
         "Table VI holds architecture and seed fixed at FC-EF and 1511, changing one factor "
         "at a time. Both results contradict our expectations. Dropping Dice raises "
         "validation F1 from 0.702 to 0.778, and dropping augmentation raises it from 0.702 "
         "to 0.745. We report these as single-seed results, which matters: the FC-EF seed "
         "SD is 0.014, so the 0.043 no-augmentation gap is about three seed-SDs and the "
         "0.076 BCE gap is about five, but with one seed per cell we cannot separate the "
         "factor from seed noise with confidence. The BCE result is the stronger of the "
         "two and is the configuration we locked. A plausible reading of the Dice result is "
         "that at 4.6% positive rate the per-sample Dice term is dominated by the many "
         "near-empty tiles, where its gradient is noisy; we did not test that explanation, "
         "and label it a conjecture.", indent=False)
    table_title(doc, "TABLE VI.  FC-EF ONE-FACTOR ABLATIONS (SEED 1511)")
    add_table(doc, ["Setting", "Val F1", "IoU", "P", "R"], [
        ["BCE+Dice, aug on (ref.)", "0.702", "0.541", "0.734", "0.673"],
        ["BCE only, aug on", "0.778", "0.636", "0.751", "0.806"],
        ["BCE+Dice, aug off", "0.745", "0.594", "0.764", "0.728"],
    ], [1950, 800, 750, 750, 750], font_size=7, compact=True)
    figure(doc, FIG / "ablation_f1_bar.jpg",
           "Fig. 4. FC-EF one-factor ablations at seed 1511. BCE-only is strongest.")
    figure(doc, FIG / "val_f1_trajectories.jpg",
           "Fig. 5. Validation F1 per epoch at seed 1511. FC-EF+BCE rises fastest and peaks "
           "highest among matched runs.")

    subhead(doc, "E.  Locked test")
    body(doc,
         "The locked configuration is FC-EF + BCE + augmentation at seed 1511, selected on "
         "validation F1 0.778 at epoch 13. Fig. 6 shows its learning curves and Fig. 7 its "
         "validation precision/recall trace. Table VII reports the single test read. Test "
         "tracks validation within 0.002 F1, so the freeze held and the validation protocol "
         "was not overfit. Table VIII gives the full pixel confusion matrix behind that "
         "number: the model finds 79.0% of changed pixels and raises false alarms on 1.27% "
         "of unchanged pixels, but because unchanged pixels outnumber changed ones about "
         "19 to 1, that small rate still produces 1.62M false positives against 5.40M true "
         "positives, which is exactly why precision sits at 0.770.", indent=False)
    figure(doc, FIG / "locked_learning_curves.jpg",
           "Fig. 6. Locked FC-EF+BCE training and validation loss with validation F1 and "
           "IoU. Best epoch 13, marked.")
    figure(doc, FIG / "locked_precision_recall.jpg",
           "Fig. 7. Validation precision and recall per epoch for the locked run.")
    table_title(doc, "TABLE VII.  LOCKED TEST, READ ONCE")
    add_table(doc, ["Split", "F1", "IoU", "P", "R", "Bnd F1"], [
        ["Val (best ep. 13)", "0.778", "0.636", "0.751", "0.806", "0.338"],
        ["Test (one read)", "0.780", "0.639", "0.770", "0.790", "0.356"],
        ["Test 95% CI", "0.770-0.789", "-", "-", "-", "-"],
    ], [1300, 1000, 600, 600, 600, 700], font_size=7, compact=True)
    table_title(doc, "TABLE VIII.  LOCKED-TEST PIXEL CONFUSION MATRIX")
    add_table(doc, ["Truth \\ Pred", "Change", "No change", "Row total"], [
        ["Changed", "5,403,787", "1,433,617", "6,837,404"],
        ["Unchanged", "1,617,437", "125,762,887", "127,380,324"],
        ["Column total", "7,021,224", "127,196,504", "134,217,728"],
    ], [1200, 1300, 1300, 1300], font_size=7, compact=True)

    # ---------------------------------------------------------------- VII
    heading(doc, "VII.  ERROR ANALYSIS")
    body(doc,
         "Table IX stratifies the 2,048 locked-test tiles by how much change the ground "
         "truth actually contains, computed from per-tile metrics with no retrain. The "
         "headline 0.780 is almost entirely earned on large-change tiles. Pooled F1 is "
         "0.780 while mean per-tile F1 is only 0.297, and 59.1% of tiles score exactly "
         "zero; that is not a contradiction but a direct consequence of pooling, since "
         "1,113 of 2,048 tiles contain no change at all and any false positive there scores "
         "zero with no way to recover.", indent=False)
    table_title(doc, "TABLE IX.  LOCKED-TEST ERROR STRATA (NO RETRAIN)")
    add_table(doc, ["Stratum", "N", "Pooled F1", "Mean tile F1", "Signal"], [
        ["Empty (0 px)", "1113", "n/a", "n/a", "19.0% false alarm"],
        ["Small (1-256 px)", "61", "0.088", "0.078", "recall 0.129"],
        ["Large (>256 px)", "874", "0.790", "0.691", "recall 0.791"],
        ["All tiles", "2048", "0.780", "0.297", "CI 0.770-0.789"],
    ], [1250, 500, 800, 900, 1550], font_size=7, compact=True)
    figure(doc, FIG / "six_annotated_part1.jpg",
           "Fig. 8. Qualitative successes and a false alarm, locked test: before, after, "
           "ground truth, prediction at 0.5. Tile 72, a large building change recovered "
           "cleanly; tile 939, a smaller change still recovered; tile 95, an empty ground "
           "truth where the model predicts change anyway (FM2).", width=Inches(3.35))
    figure(doc, FIG / "six_annotated_part2.jpg",
           "Fig. 9. Three failure cases from the same locked run. Tile 33, a true change "
           "missed entirely (FM1); tile 762, change predicted with no pixel overlap with "
           "the label; tile 720, over-segmentation, where predicted area far exceeds the "
           "labelled footprint (FM4).", width=Inches(3.35))
    body(doc,
         "Figs. 8 and 9 show six documented tiles from this run, chosen before the strata "
         "were computed: two successes, and four failures spanning every category "
         "below. Four failure modes recur. FM1, small-structure misses. Tiles with 1-256 changed "
         "pixels reach pooled F1 0.088 and 49 of 61 score exactly zero. Cause is a method "
         "limitation, not a data one: three max-pool stages reduce a 256x256 tile to 32x32 "
         "at the bottleneck, so a 16x16-pixel building survives as roughly two cells, and "
         "the unweighted BCE gradient from those pixels is negligible against the "
         "background. Proposed remedy, untested here: a shallower stride or a multi-scale "
         "head, with the evaluation code unchanged.", indent=False)
    body(doc,
         "FM2, false alarms on empty tiles. 212 of 1,113 no-change tiles carry at least one "
         "predicted change pixel, a 19.0% rate. Cause is data-side, the illumination and "
         "vegetation confound the reference baseline also fell to. The diagnostic we "
         "designed but could not run within budget is an identical-pair probe: feed (A, A) "
         "and measure predicted mass, which under a correct model must be zero, so any mass "
         "is a direct lower bound on single-image texture shortcutting.")
    body(doc,
         "FM3, operating-point instability under difference fusion. Across seeds, "
         "FC-Siam-diff precision ranges 0.608-0.941 and recall 0.360-0.604. Cause is "
         "method-side: |fA - fB| discards which date had the building, so construction and "
         "demolition collapse into one signal and the decoder must recover sign from "
         "context. Concatenation keeps that information and does not show the instability, "
         "which is consistent with this reading.")
    body(doc,
         "FM4, boundary thickening. Boundary F1 is 0.356 against region F1 0.780, so "
         "roughly half the region quality is lost at edges. Cause is method-side: "
         "transposed-convolution upsampling from a 32x32 bottleneck cannot place a crisp "
         "edge at 0.5 m resolution. Remedy proposed, untested: a boundary-aware loss term "
         "or a tolerance band in the metric for a secondary reading.")
    body(doc,
         "Hypotheses. H1 is not supported: FC-Siam-diff scores 0.543 against FC-EF 0.718. "
         "Because FC-Siam-conc reaches 0.773 on one seed, the finding is specific to "
         "difference fusion at this capacity and is not a verdict on Siamese designs in "
         "general. H2 is not supported: BCE alone scores 0.778 against BCE+Dice 0.702 on "
         "the ablation seed.")

    subhead(doc, "A.  Independent correctness checks")
    body(doc,
         "Two checks test the pipeline rather than the model. First, trivial-predictor "
         "anchors: a constant all-change predictor scores validation F1 0.081 and a "
         "constant all-no-change predictor scores 0, confirming the metric rewards neither "
         "degenerate output. Second, an independent first-epoch loss verification "
         "(make initloss). From the measured class balance alone, a constant base-rate "
         "predictor must score cross-entropy H(0.0459) = 0.186 nats and an uninformed one "
         "ln 2 = 0.693. The measured first-epoch training BCE is 0.163: below ln 2, which "
         "rules out labels left at 0/255 scale, and below H(p), meaning the network beat "
         "the class prior inside one epoch. Epoch-1 validation F1 of 0.524 corroborates "
         "that independently, since a constant base-rate predictor thresholds to "
         "all-no-change and scores F1 0. The BCE+Dice and BCE runs at seed 1511 differ only "
         "in the loss, and their first-epoch difference of 0.880 falls where a Dice term "
         "should sit when predicted and true masks barely overlap. Two scoring defects "
         "found in internal review were fixed before the locked read: post-training "
         "analyses were running on last-epoch rather than best-epoch weights, and the "
         "reference baseline's accuracy omitted true negatives.", indent=False)

    # ---------------------------------------------------------------- VIII
    heading(doc, "VIII.  COMPUTE, CLAIMS, AND RESPONSIBLE USE")
    body(doc,
         "Training ran in a containerized university GPU lab on a single NVIDIA GeForce RTX "
         "4090 with 24,564 MiB of memory, driver 610.47.03, CUDA 12.1, PyTorch 2.5.1+cu121, "
         "Python 3.10.22. The nine runs consumed 431 minutes of wall clock in total, 7.2 "
         "GPU-hours, averaging 47.9 minutes per run with a range of 29.1 to 67.3 minutes; "
         "the spread tracks how early the early-stopping rule fired, between 12 and 28 "
         "epochs. Input is 256x256x6 at batch size 4. Artifact verification ran separately "
         "on Darwin arm64 with Python 3.13.5 and PyTorch 2.10.0, CPU only. Checkpoints are "
         "excluded from version control; the archived metric summaries are sufficient to "
         "re-derive every number without retraining.", indent=False)
    table_title(doc, "TABLE X.  COMPUTE AND COST (SEED 1511)")
    add_table(doc, ["Model", "Params", "Train", "Batch-1", "Val F1"], [
        ["FC-EF (BCE)", "483,169", "50.7 min", "1.37 ms", "0.778"],
        ["FC-EF (BCE+Dice)", "483,169", "63.1 min", "1.51 ms", "0.702"],
        ["FC-Siam-diff", "482,737", "46.5 min", "2.13 ms", "0.503"],
        ["FC-Siam-conc", "563,889", "48.4 min", "2.84 ms", "0.773"],
    ], [1500, 900, 900, 850, 850], font_size=7, compact=True)
    body(doc,
         "At 1.37 ms per tile, FC-EF forwards about 730 tiles/s, roughly 46 full 1024x1024 "
         "pairs per second on this GPU, excluding I/O and preprocessing. It is both the "
         "most accurate and the cheapest of the learned models, so on this evidence there "
         "is no accuracy-cost tradeoff to negotiate at base=16.")
    body(doc,
         "Claims we do not make. We do not claim state of the art on LEVIR-CD, nor any "
         "comparison with STANet, BIT, ChangeFormer, or Open-CD entries [4]-[8]; those are "
         "context only and were trained under schedules we did not match. We do not claim "
         "that Siamese architectures are inferior in general, only that difference fusion "
         "underperforms at base=16 under this budget. We do not claim BCE+Dice is a bad "
         "objective, only that it did not help here on one seed. We do not claim "
         "statistical significance for any comparison. We do not claim geographic "
         "generalization beyond Texas, sensor generalization beyond 0.5 m/px Google Earth "
         "imagery, or that the filename-stem check clears geographic leakage.")
    body(doc,
         "Responsible use. LEVIR-CD is licensed for academic use under Google Earth terms "
         "[1] and we redistribute none of it. This is a course study, not a deployable "
         "system: there is no inference service, no monitoring pipeline, and no "
         "operational validation. We make no medical, safety-critical, legal, enforcement, "
         "or surveillance claims. Two concrete misuse risks follow from our own error "
         "analysis and should gate any reuse. A 19.0% false-alarm rate on unchanged tiles "
         "makes the model unsuitable for any automated action against a property owner; and "
         "near-zero recall on small structures means absence of a detection is not evidence "
         "that nothing was built. Any downstream use requires a human reviewer on every "
         "positive and an explicit understanding that negatives are unreliable at small "
         "scales.")

    # ---------------------------------------------------------------- IX
    heading(doc, "IX.  FUTURE WORK")
    body(doc,
         "Hold the protocol fixed and widen capacity past base=16, so the Daudt comparison "
         "is not capacity-bound; our negative H1 may simply not survive at a width where "
         "difference fusion has room to work. Add seeds to FC-Siam-conc and to both "
         "ablations, which are the weakest links in the current evidence. Run the "
         "identical-pair probe of FM2 to quantify texture shortcutting. Extend the "
         "threshold grid below 0.3 so the sweep floor stops binding. Replace the "
         "filename-stem check with a lat/long neighborhood audit if coordinates can be "
         "sourced. Attack small-object recall with a multi-scale head or boundary-aware "
         "loss, leaving the evaluation code untouched so results stay comparable.",
         indent=False)

    # ---------------------------------------------------------------- X
    heading(doc, "X.  CONCLUSION")
    body(doc,
         "Under one matched LEVIR-CD protocol, learned segmentation beats pixel differencing "
         "decisively, 0.780 against 0.129 F1. Early fusion beat difference fusion on the "
         "three-seed comparison, 0.718 against 0.543, and was four times more stable across "
         "seeds; BCE alone beat BCE+Dice in the controlled ablation; the frozen FC-EF+BCE "
         "model scored test F1 0.780 with a bootstrap interval of [0.770, 0.789]. Both "
         "registered hypotheses are therefore not supported at base=16. We think the "
         "negative answer is the useful one here, because the comparison was fair by "
         "construction, the test split was read once, and the stratified analysis shows "
         "precisely where the headline number comes from and where the model fails.",
         indent=False)


def build():
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10)
    rPr = normal.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), "Times New Roman")

    sec0 = doc.sections[0]
    configure_page(sec0)
    set_columns(sec0, 1)

    P(doc, "Deep Learning for Building Change Detection",
      size=16, bold=True, align="center", before=0, after=0, center=True)
    P(doc, "in Multi-Temporal Satellite Imagery",
      size=16, bold=True, align="center", before=0, after=6, center=True)
    P(doc, "Sneha Singh, Ritika Mukesh Neema, Danish Waseem, and Rajesh Paruchuri",
      size=11, align="center", before=2, after=0, center=True)
    P(doc, "Department of Applied Data Science, San Jose State University, San Jose, CA, USA",
      size=10, italic=True, align="center", before=0, after=0, center=True)
    P(doc, "DATA 255 Deep Learning Vision, Fall 2026  \u00b7  Team BuildSafe Vision",
      size=10, align="center", before=0, after=2, center=True)
    P(doc, "GitHub: https://github.com/danwaseem/levir-change-detection",
      size=9, align="center", before=0, after=8, center=True)

    abs_p = P(doc, "", size=9, align="justify", before=2, after=2)
    r1 = abs_p.add_run("Abstract\u2014")
    set_run_font(r1, size=9, bold=True, italic=True)
    r2 = abs_p.add_run(ABSTRACT)
    set_run_font(r2, size=9, bold=True)

    idx_p = P(doc, "", size=9, align="justify", before=2, after=4)
    a = idx_p.add_run("Index Terms\u2014")
    set_run_font(a, size=9, bold=True, italic=True)
    b = idx_p.add_run(INDEX_TERMS)
    set_run_font(b, size=9, bold=True)

    sec1 = doc.add_section(WD_SECTION.CONTINUOUS)
    configure_page(sec1)
    set_columns(sec1, 2, 288)

    build_body(doc, FIG, Inches, Pt, WD_BREAK, heading, subhead, body, figure,
               table_title, add_table, P)

    heading(doc, "CONTRIBUTIONS")
    body(doc,
         "All four members contributed substantively; the split below is lead and support. "
         "Per-member artifact lists are in individual-contribution/ and "
         "docs/TEAM_WORK_DIVISION.md.", indent=False)
    table_title(doc, "TABLE XI.  TEAM CONTRIBUTIONS (LEAD + SUPPORT)", before=4, after=1)
    add_table(doc, ["Member", "Lead", "Supports"], [
        ["Sneha", "Dataset audit, leakage check, abs-diff reference, protocol and freeze",
         "Split manifest, dataset card"],
        ["Danish", "Model implementations, nine-run GPU matrix, locked-test execution, H1/H2",
         "Dataloader, summary QA"],
        ["Ritika", "Config and seed matrix, loss implementations, failure-mode gallery, "
         "scoring-integrity fixes, initial-loss verification",
         "Responsible-use text, GPU configs"],
        ["Rajesh", "Metrics module, latency protocol, figures, environment capture, report build",
         "Locked-test verification"],
    ], [800, 2500, 1400], font_size=7, compact=True)

    heading(doc, "ASSISTANCE DISCLOSURE")
    body(doc,
         "Anthropic Claude (Claude Code) was used as a coding and writing assistant in "
         "three specific ways. First, code review: it reviewed the training and scoring "
         "code and identified two defects the team then fixed, namely post-training "
         "analyses running on last-epoch instead of best-epoch weights, and the "
         "absolute-difference baseline omitting true negatives from its accuracy. Second, "
         "it wrote the first-epoch loss verification script described in Section VII-A, "
         "which the team reviewed and ran. Third, it assisted with wording and structure of "
         "this report. All experiments, all training runs, the dataset audit, the figures, "
         "and the freeze protocol were designed and executed by the team. Every number in "
         "this report was produced by an executed run and re-checked against the artifact "
         "files under results/ by a team member; no value was supplied by a language "
         "model.", indent=False)

    heading(doc, "REFERENCES")
    refs = [
        "[1]  H. Chen and Z. Shi, \u201cA spatial-temporal attention-based method and a new "
        "dataset for remote sensing image change detection,\u201d Remote Sensing, vol. 12, "
        "no. 10, art. 1662, 2020, doi: 10.3390/rs12101662. Dataset: "
        "https://justchenhao.github.io/LEVIR/.",
        "[2]  O. Ronneberger, P. Fischer, and T. Brox, \u201cU-Net: Convolutional networks for "
        "biomedical image segmentation,\u201d in Proc. MICCAI, 2015, pp. 234\u2013241, "
        "doi: 10.1007/978-3-319-24574-4_28.",
        "[3]  R. C. Daudt, B. Le Saux, and A. Boulch, \u201cFully convolutional Siamese "
        "networks for change detection,\u201d in Proc. IEEE ICIP, 2018, pp. 4063\u20134067, "
        "doi: 10.1109/ICIP.2018.8451652.",
        "[4]  H. Chen and Z. Shi, STANet (public research implementation). "
        "https://github.com/justchenhao/STANet (accessed Nov. 2026).",
        "[5]  Open-CD, LEVIR-CD benchmark tables (context only). "
        "https://github.com/likyoo/open-cd (accessed Nov. 2026).",
        "[6]  I. Corley, C. Robinson, and A. Ortiz, \u201cA change detection reality check,\u201d "
        "arXiv:2402.06994, 2024 (context only).",
        "[7]  H. Chen, Z. Qi, and Z. Shi, \u201cRemote sensing image change detection with "
        "transformers,\u201d IEEE Trans. Geosci. Remote Sens., vol. 60, 2022, art. 5607514, "
        "doi: 10.1109/TGRS.2021.3095166 (context only).",
        "[8]  W. G. C. Bandara and V. M. Patel, \u201cA transformer-based Siamese network for "
        "change detection,\u201d in Proc. IEEE IGARSS, 2022, pp. 207\u2013210, "
        "doi: 10.1109/IGARSS46834.2022.9883686 (context only).",
        "[9]  F. Milletari, N. Navab, and S.-A. Ahmadi, \u201cV-Net: Fully convolutional neural "
        "networks for volumetric medical image segmentation,\u201d in Proc. 3DV, 2016, "
        "pp. 565\u2013571, doi: 10.1109/3DV.2016.79.",
    ]
    for ref in refs:
        p = P(doc, ref, size=8, align="justify", before=0, after=2)
        p.paragraph_format.left_indent = Inches(0.2)
        p.paragraph_format.first_line_indent = Inches(-0.2)

    doc.save(OUT)
    print(OUT, OUT.stat().st_size)


if __name__ == "__main__":
    build()
