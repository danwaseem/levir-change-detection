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
    "under BCE+Dice over three seeds, FC-Siam-diff 0.543 +/- 0.055, and FC-Siam-conc 0.763 "
    "+/- 0.020; absolute difference reaches 0.129. BCE-only FC-EF is strongest on "
    "validation (0.770 +/- 0.022) and its seed-1511 checkpoint scores locked test F1 0.780, "
    "IoU 0.639, with a 10,000-draw tile-bootstrap 95% interval of [0.770, 0.789]. Neither "
    "Siamese late fusion nor the added Dice term beats early fusion at base=16 or at "
    "base=32, so both stated hypotheses are not supported. A follow-up run that changes "
    "only the optimizer settings (lr 5e-4, batch 8, cosine schedule) reaches validation F1 "
    "0.866, a larger margin than any architecture difference we measured; we report this as "
    "a limitation of the comparison's regime rather than as a new headline, since the test "
    "split stays frozen on the pre-registered model. Stratified analysis shows where the "
    "score comes from: tiles with more than "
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
         "Table I summarizes the study in one view. Every number below comes from an "
         "executed run archived under results/.")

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
         "dataloader workers. The nine-run matrix uses no learning-rate scheduler: the rate "
         "is constant for the whole run. A cosine schedule was added to the codebase "
         "afterwards for the follow-up runs in Section VI-F and is off for every run in the "
         "principal comparison and the ablations. There is no mixed precision, no gradient clipping, and no "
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
         "one shared budget, which is the only comparison this design supports. Table IV lists "
         "what was held constant and what was allowed to vary.")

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
         "0.055 on the same seeds; FC-Siam-conc averages 0.763 +/- 0.020. Spread "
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
        ["Siam-conc", "1511", "0.773", "0.630", "0.836", "0.719"],
        ["Siam-conc", "42", "0.740", "0.588", "0.830", "0.669"],
        ["Siam-conc", "123", "0.776", "0.634", "0.828", "0.731"],
        ["Siam-conc mean", "3 seeds", "0.763", "0.617", "0.831", "0.706"],
        ["Siam-conc SD", "3 seeds", "0.020", "0.026", "0.004", "0.033"],
        ["E11, width base=32", "", "", "", "", ""],
        ["FC-EF", "1511", "0.764", "0.618", "0.829", "0.709"],
        ["Siam-diff", "1511", "0.530", "0.360", "0.872", "0.381"],
        ["Siam-conc", "1511", "0.772", "0.629", "0.782", "0.763"],
    ], [1150, 700, 800, 750, 750, 750], font_size=7, compact=True)
    body(doc,
         "All rows share loss, augmentation and schedule; only the named factor changes. "
         "Spread is the sample standard deviation (n-1). Doubling width to 32 lifts FC-EF "
         "and leaves the ordering intact, so H1 fails at both widths.", indent=False)
    figure(doc, FIG / "seed_variability_boxplot.jpg",
           "Fig. 3. Seed spread for the principal BCE+Dice comparison. FC-EF is higher and "
           "markedly tighter than FC-Siam-diff.")

    subhead(doc, "C.  Reliability and the sources of uncertainty")
    body(doc,
         "We keep three different uncertainties apart, because they answer different "
         "questions. Training variability is how much the score moves when only the seed "
         "changes, with the data fixed: sample SD 0.014 for FC-EF and 0.055 for "
         "FC-Siam-diff over seeds 1511, 42, and 123. Finite-test-sample uncertainty is how "
         "much the score would move on a different draw of test tiles, with the model "
         "fixed: a 10,000-draw tile bootstrap of pooled test F1 gives 95% interval [0.770, "
         "0.789], a half-width of about 0.010. For this study the seed effect on the weaker "
         "arm is roughly five times the test-sampling effect, which is why we ran three "
         "seeds rather than reporting one run with a confidence interval.", indent=False)
    body(doc,
         "There is a third source we initially missed, and it is the one that most limits "
         "what the ablations can claim: selection noise. Measuring the epoch-to-epoch "
         "spread of validation F1 after a five-epoch warm-up, the locked run wobbles with "
         "SD 0.077 and a worst single-epoch drop of 0.158. Best-epoch selection therefore "
         "picks the top of a noisy trace. That matters because the ablation gaps in "
         "Section VI-D are 0.052 and 0.009 on three-seed means, the same order as, or "
         "smaller than, the within-run wobble that selection is choosing from. The "
         "follow-up configuration in Section VI-F cuts that SD to 0.035, which is the right "
         "fix, but it arrived after the freeze.")
    body(doc,
         "We make no statistical significance claim. Three seeds cannot support a "
         "hypothesis test, and we do not run one; the 0.718 against 0.543 gap is reported "
         "as a large and consistent difference under matched budgets, not as a p-value.")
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
         "Table VI holds the architecture fixed at FC-EF and changes one factor at a time, "
         "now on three seeds per cell. Both results contradict our expectations. Dropping "
         "Dice raises mean validation F1 from 0.718 to 0.770, and dropping augmentation "
         "raises it from 0.718 to 0.761. Fig. 4 plots the three cells with their seed "
         "spread.", indent=False)
    body(doc,
         "How far these support a conclusion is a question we want to answer carefully, "
         "because two of the three spreads overlap. The BCE gap of 0.052 is about 2.4 "
         "pooled SDs and is the firmer of the two. The augmentation gap of 0.043 comes with "
         "an SD of 0.034 on the no-augmentation arm, so the intervals overlap and we treat "
         "that result as suggestive only. Both gaps are also at or below the 0.077 "
         "within-run selection noise reported above, which is the stronger caveat: the "
         "differences we are measuring are not large relative to the noise in the procedure "
         "that picked each checkpoint. We therefore state H2 as not supported, BCE did not "
         "lose, rather than claiming BCE is better. A plausible reading of the Dice result "
         "is that at 4.6% positive rate the per-sample Dice term is dominated by the many "
         "near-empty tiles, where its gradient is noisy; we did not test that explanation, "
         "and label it a conjecture.")
    table_title(doc, "TABLE VI.  FC-EF ONE-FACTOR ABLATIONS, THREE SEEDS EACH")
    add_table(doc, ["Setting", "Val F1", "SD", "IoU", "R"], [
        ["BCE+Dice, aug on (ref.)", "0.718", "0.014", "0.561", "0.708"],
        ["BCE only, aug on", "0.770", "0.022", "0.626", "0.748"],
        ["BCE+Dice, aug off", "0.761", "0.034", "0.615", "0.774"],
    ], [1950, 800, 750, 750, 750], font_size=7, compact=True)
    figure(doc, FIG / "ablation_f1_bar.jpg",
           "Fig. 4. FC-EF one-factor ablations, three seeds each. Error bars are the sample "
           "SD; the no-augmentation interval overlaps the reference, which is why we call "
           "that result suggestive only.")

    subhead(doc, "E.  Locked test")
    body(doc,
         "The locked configuration is FC-EF + BCE + augmentation at seed 1511, selected on "
         "validation F1 0.778 at epoch 13. Fig. 5 shows its learning curves. "
         "Table VII reports the single test read. Test "
         "tracks validation within 0.002 F1, so the freeze held and the validation protocol "
         "was not overfit. Table VIII gives the full pixel confusion matrix behind that "
         "number: the model finds 79.0% of changed pixels and raises false alarms on 1.27% "
         "of unchanged pixels, but because unchanged pixels outnumber changed ones about "
         "19 to 1, that small rate still produces 1.62M false positives against 5.40M true "
         "positives, which is exactly why precision sits at 0.770.", indent=False)
    figure(doc, FIG / "locked_learning_curves.jpg",
           "Fig. 5. Locked FC-EF+BCE training and validation loss with validation F1 and "
           "IoU. Best epoch 13, marked.")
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

    subhead(doc, "F.  Follow-up runs after the freeze")
    body(doc,
         "Eleven further runs were added after the locked read, on a second GPU. They cannot "
         "change the reported test number and we did not re-open the test split; they exist "
         "to probe how far the conclusions travel.", indent=False)
    body(doc,
         "E11, capacity. Doubling width to base=32 lifts FC-EF from 0.718 to 0.764 and "
         "FC-Siam-conc from 0.763 to 0.772, while FC-Siam-diff stays at 0.530. The ordering "
         "is unchanged, so H1 fails at twice the width as well. This closes the most obvious "
         "objection to our negative result, that base=16 was simply too small for late "
         "fusion to show its advantage.")
    body(doc,
         "E12, training configuration. One run changes only the optimizer settings, "
         "learning rate 5e-4, batch 8, cosine schedule, and reaches validation F1 0.866, "
         "with boundary F1 0.500 against 0.338 for the locked model.")
    body(doc,
         "Boundary-aware loss. A one-factor loss swap on the locked configuration reaches "
         "validation F1 0.792 and boundary F1 0.421 at its best epoch, against 0.778 and "
         "0.338, which is the FM4 remedy of Section VII working as predicted. The run was "
         "interrupted before its budget ended and wrote no summary, so it is indicative "
         "only; we record it because it is the one follow-up that tests a proposed remedy "
         "rather than a fixed setting.")
    figure(doc, FIG / "followup_f1_bar.jpg",
           "Fig. 6. Post-freeze runs against the locked model. Boundary F1 moves "
           "proportionally further than region F1 in every case, so the edge weakness of FM4 "
           "is the most tractable of our failure modes.")
    body(doc,
         "Fig. 6 puts all three against the locked model. The E12 number is the most important "
         "caveat in this report, so we state it "
         "plainly. The gain from tuning the optimizer, +0.096 over the same architecture's "
         "three-seed mean, is larger than any architecture difference we measured, and far "
         "larger than the 0.052 and 0.043 ablation gaps the study was designed to resolve. "
         "Two consequences follow. First, our architecture comparison was run in an "
         "undertrained regime, where training configuration dominates; H1 and H2 are "
         "answered for that regime and not in general, and it remains possible that late "
         "fusion would respond differently to a stronger schedule. Second, the "
         "pre-registered protocol worked exactly as intended but cost us the better model: "
         "0.866 arrived after the freeze, so the number we report on test is 0.780 from the "
         "model we committed to. We think honouring the freeze is the right call and we note "
         "the cost rather than quietly re-locking.")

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
           "Fig. 7. Qualitative successes and a false alarm, locked test: before, after, "
           "ground truth, prediction at 0.5. Tile 72, a large building change recovered "
           "cleanly; tile 939, a smaller change still recovered; tile 95, an empty ground "
           "truth where the model predicts change anyway (FM2).", width=Inches(3.35))
    figure(doc, FIG / "six_annotated_part2.jpg",
           "Fig. 8. Three failure cases from the same locked run. Tile 33, a true change "
           "missed entirely (FM1); tile 762, change predicted with no pixel overlap with "
           "the label; tile 720, over-segmentation, where predicted area far exceeds the "
           "labelled footprint (FM4).", width=Inches(3.35))
    body(doc,
         "Figs. 7 and 8 show six documented tiles from this run, chosen before the strata "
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
         "which is consistent with this reading. A follow-up check quantifies the selection "
         "side of FM3 directly: epoch-to-epoch validation F1 after warm-up has SD 0.077 on "
         "the locked run, falling to 0.035 under the E12 configuration, so most of this "
         "instability is a training-schedule artifact rather than an intrinsic property of "
         "the architecture.")
    body(doc,
         "FM4, boundary thickening. Boundary F1 is 0.356 against region F1 0.780, so "
         "roughly half the region quality is lost at edges. Cause is method-side: "
         "transposed-convolution upsampling from a 32x32 bottleneck cannot place a crisp "
         "edge at 0.5 m resolution. The remedy we proposed, a boundary-aware loss term, was "
         "tried after the freeze and does help: swapping only the loss on the locked "
         "configuration raises boundary F1 from 0.338 to 0.421 and region F1 from 0.778 to "
         "0.792 on validation. That run was interrupted at epoch 23 of its 30-epoch budget "
         "and never wrote a summary, so we treat it as indicative rather than as a "
         "completed arm, and it did not reopen the test split.")
    body(doc,
         "Hypotheses. H1 is not supported: FC-Siam-diff scores 0.543 +/- 0.055 against "
         "FC-EF 0.718 +/- 0.014, and the ordering survives at base=32. Because FC-Siam-conc "
         "reaches 0.763 +/- 0.020, the finding is specific to difference fusion rather than "
         "a verdict on Siamese designs in general. H2 is not supported: BCE alone scores "
         "0.770 +/- 0.022 against BCE+Dice 0.718 +/- 0.014, though Section VI-C explains why "
         "we read this as 'Dice did not help' rather than 'BCE is better'.")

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
         "The nine-run matrix ran in a containerized university GPU lab on a single NVIDIA "
         "GeForce RTX 4090 with 24,564 MiB of memory, driver 610.47.03, CUDA 12.1, PyTorch "
         "2.5.1+cu121, Python 3.10.22, consuming 431 minutes of wall clock, 7.2 GPU-hours, "
         "averaging 47.9 minutes per run over a range of 29.1 to 67.3 minutes; the spread "
         "tracks how early the early-stopping rule fired, between 12 and 28 epochs. The eleven "
         "follow-up runs of Section VI-F ran later on an RTX 5080 Laptop GPU and add 476 "
         "minutes. Wall-clock and latency are therefore not comparable across the two sets, "
         "and we never average them. Input is 256x256x6 at batch size 4. Artifact "
         "verification ran separately "
         "on Darwin arm64 with Python 3.13.5 and PyTorch 2.10.0, CPU only. Checkpoints are "
         "excluded from version control; the archived metric summaries are sufficient to "
         "re-derive every number without retraining.", indent=False)
    table_title(doc, "TABLE X.  PER-RUN COST. LATENCY IS NOT COMPARABLE ACROSS ROWS")
    add_table(doc, ["Model", "Params", "Train", "Batch-1", "Val F1"], [
        ["FC-EF (BCE)", "483,169", "50.7 min", "1.37 ms", "0.778"],
        ["FC-EF (BCE+Dice)", "483,169", "63.1 min", "1.51 ms", "0.702"],
        ["FC-Siam-diff", "482,737", "46.5 min", "2.13 ms", "0.503"],
        ["FC-Siam-conc", "563,889", "48.4 min", "2.84 ms", "0.773"],
        ["FC-EF, base=32", "1,927,873", "56.4 min", "9.82 ms", "0.764"],
        ["FC-EF, E12 config", "483,169", "56.7 min", "2.98 ms", "0.866"],
    ], [1500, 900, 900, 850, 850], font_size=7, compact=True)
    body(doc,
         "We withdraw the cost comparison we originally drew between architectures. Batch-1 "
         "latency for one identical FC-EF configuration measures 1.37, 2.72 and 3.43 ms "
         "across its three seeds, a 2.5-fold spread for the same network, caused by which "
         "GPU and what load the run happened to get. That within-model spread exceeds the "
         "between-model differences in Table X, so the table cannot support a claim that "
         "one architecture is cheaper than another. What the parameter counts do support is "
         "that all three models are small and within 17% of each other, except at base=32 "
         "where they grow about fourfold. A defensible latency comparison needs all models "
         "benchmarked back to back on one idle device, which we did not do.")
    body(doc,
         "Claims we do not make. We do not claim state of the art on LEVIR-CD, nor any "
         "comparison with STANet, BIT, ChangeFormer, or Open-CD entries [4]-[8]; those are "
         "context only and were trained under schedules we did not match. We do not claim "
         "that Siamese architectures are inferior in general, only that difference fusion "
         "underperforms at base=16 under this budget. We do not claim BCE+Dice is a bad "
         "objective, only that it did not help here. We do not claim our architecture "
         "ranking holds under a stronger training schedule: Section VI-F shows optimizer "
         "settings moving the score further than architecture did. We no longer claim FC-EF "
         "is the cheapest model, because our latency measurements are not comparable across "
         "runs. We do not claim "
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
         "The clearest next step is to rerun the whole matrix under the E12 configuration "
         "and re-freeze. Section VI-F shows the architecture comparison was made in an "
         "undertrained regime, and the only way to know whether H1 survives a properly "
         "trained one is to give every arm the better schedule and repeat the protocol end "
         "to end, including a fresh test split commitment. Beyond that: benchmark all models "
         "back to back on one idle device so a cost comparison becomes possible; run the "
         "identical-pair probe of FM2 to quantify texture shortcutting; extend the threshold "
         "grid below 0.3 so the sweep floor stops binding; replace the filename-stem check "
         "with a lat/long neighborhood audit if coordinates can be sourced; and attack "
         "small-object recall with a multi-scale head, leaving the evaluation code untouched "
         "so results stay comparable.",
         indent=False)

    # ---------------------------------------------------------------- X
    heading(doc, "X.  CONCLUSION")
    body(doc,
         "Under one matched LEVIR-CD protocol, learned segmentation beats pixel differencing "
         "decisively, 0.780 against 0.129 F1. Early fusion beat difference fusion on the "
         "three-seed comparison, 0.718 +/- 0.014 against 0.543 +/- 0.055, four times more "
         "stable across seeds, and the ordering held when we doubled the width; adding Dice "
         "did not help. The frozen FC-EF+BCE model scored test F1 0.780 with a bootstrap "
         "interval of [0.770, 0.789]. Both registered hypotheses are therefore not "
         "supported.", indent=False)
    body(doc,
         "The result we did not expect is how little of that was about architecture. "
         "Changing only the optimizer settings moved validation F1 by 0.096, more than twice "
         "the largest gap the study was built to measure, which places our comparison in an "
         "undertrained regime and bounds how far the negative answers generalize. We report "
         "it as a limitation because the freeze had already happened, and a protocol is only "
         "worth something if it still binds when it costs you the better number. What the "
         "study does establish is narrower but sound: under one shared budget, fairly "
         "applied, difference fusion was worse and less stable than early fusion, and we can "
         "show exactly where the headline score comes from and where the model fails.")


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
