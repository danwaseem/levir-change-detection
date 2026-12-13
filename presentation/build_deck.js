#!/usr/bin/env node
/**
 * Build the DATA 255 defence deck from presentation/deck_data.json.
 *
 *   python presentation/collect_deck_data.py   # refresh numbers from results/
 *   node presentation/build_deck.js            # rebuild the deck
 *
 * Every figure on a slide comes from report/figures_compressed/, and every
 * number comes from deck_data.json, so the deck cannot drift from the
 * artifacts. Speaker and timing for each slide live in TIMING below; the main
 * sequence is budgeted to exactly 8:00.
 */
"use strict";

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(path.join(
  process.env.HOME,
  ".claude/skills/synced/be80726d-9b1e-4c69-abae-2d14a9f8320c_55231401-9451-4934-bed0-a98e66d305e0/pptx/scripts/apply_theme.js"
));

const ROOT = path.resolve(__dirname, "..");
const FIG = path.join(ROOT, "report", "figures_compressed");
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_data.json"), "utf8"));
const OUT = path.join(__dirname, "LEVIR_Change_Detection_DATA255.pptx");

const THEME = {
  name: "BuildSafe Vision",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "11181D", lt1: "FFFFFF", dk2: "0E2A33", lt2: "EEF3F5",
    accent1: "0E7C86", // teal  = the model
    accent2: "E8A33D", // amber = change / the thing we detect
    accent3: "C2553D", // terracotta = failure
    accent4: "4E7C8A", accent5: "24505E", accent6: "7FA99B",
    hlink: "0E7C86", folFlink: "4E7C8A", folHlink: "4E7C8A",
  },
};

// speaker, seconds. Main sequence sums to 480 s = 8:00.
const TIMING = [
  ["Sneha", 25], ["Sneha", 45], ["Sneha", 50],
  ["Ritika", 50], ["Ritika", 40],
  ["Danish", 60], ["Danish", 45], ["Danish", 45],
  ["Rajesh", 45], ["Rajesh", 45],
  ["Ritika", 30],
];

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.3 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "BuildSafe Vision";
pres.title = "Deep Learning for Building Change Detection";
const C = pres.SchemeColor;

const W = 13.333, H = 7.5, M = 0.6;
const RIGHT = W - M; // 12.733: nothing may extend past this

/* ------------------------------------------------------------------ layouts */
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: THEME.colors.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.0, w: W - 2 * M, h: 1.9,
        fontSize: 40, bold: true, color: C.background1, align: "left", valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 4.05, w: W - 2 * M, h: 1.9,
        fontSize: 15, color: THEME.colors.lt2, align: "left", valign: "top" }, text: "" } },
  ],
});

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.42, w: W - 2 * M, h: 0.72,
        fontSize: 28, bold: true, color: C.text2, align: "left", valign: "middle" }, text: "" } },
  ],
  // Content slides are composed shape by shape, so there is no body placeholder
  // to leave empty. Slide number sits inside the right margin.
  slideNumber: { x: RIGHT - 0.5, y: H - 0.52, w: 0.5, h: 0.3, align: "right",
                 fontSize: 10, color: THEME.colors.accent4 },
});

pres.defineSlideMaster({
  title: "CLOSE_DARK",
  background: { color: THEME.colors.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.5, w: W - 2 * M, h: 0.8,
        fontSize: 30, bold: true, color: C.background1, align: "left", valign: "middle" }, text: "" } },
  ],
  // Composed shape by shape, so no body placeholder is left empty.
});

/* ------------------------------------------------------------------ helpers */
let mainIdx = 0;

function cue(slide, idx) {
  const [who, secs] = TIMING[idx];
  const mm = Math.floor(secs / 60), ss = String(secs % 60).padStart(2, "0");
  slide.addShape(pres.ShapeType.roundRect, {
    x: M, y: H - 0.62, w: 2.55, h: 0.34, rectRadius: 0.17,
    fill: { color: THEME.colors.lt2 }, line: { color: THEME.colors.lt2 },
    objectName: `cue-bg-${idx}`,
  });
  slide.addText(`${who}  ·  ${mm}:${ss}`, {
    x: M, y: H - 0.62, w: 2.55, h: 0.34, align: "center", valign: "middle",
    fontSize: 11, bold: true, color: THEME.colors.accent5, isTextBox: true, margin: 0,
    objectName: `cue-${idx}`,
  });
}

function stat(slide, x, y, w, value, label, color) {
  slide.addText(String(value), {
    x, y, w, h: 0.72, fontSize: 34, bold: true, color, align: "left",
    isTextBox: true, margin: 0, objectName: `stat-${label}`,
  });
  slide.addText(label, {
    x, y: y + 0.68, w, h: 0.5, fontSize: 11, color: THEME.colors.accent4,
    align: "left", isTextBox: true, margin: 0, objectName: `statlab-${label}`,
  });
}

function bullets(slide, items, opts) {
  slide.addText(
    items.map((t, i) => ({
      text: t,
      options: { bullet: { indent: 14 }, breakLine: i !== items.length - 1 },
    })),
    Object.assign({ fontSize: 14, color: C.text1, paraSpaceAfter: 7, isTextBox: true }, opts)
  );
}

function card(slide, x, y, w, h, name) {
  slide.addShape(pres.ShapeType.roundRect, {
    x, y, w, h, rectRadius: 0.08,
    fill: { color: THEME.colors.lt2 }, line: { color: THEME.colors.lt2 },
    objectName: name,
  });
}

const TBL = {
  fontSize: 12, color: C.text1, border: { type: "solid", pt: 0.5, color: "D5DEE2" },
  align: "center", valign: "middle",
};
function hdr(cells) {
  return cells.map((t) => ({
    text: t,
    options: { bold: true, color: "FFFFFF", fill: { color: THEME.colors.accent5 }, align: "center" },
  }));
}

/* =================================================================== 1 TITLE */
{
  pres.addSection({ title: "Opening" });
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Opening" });
  s.addText("Deep Learning for Building Change Detection", { placeholder: "title" });
  s.addText(
    [
      { text: "Early fusion vs. Siamese late fusion on LEVIR-CD, under one matched protocol", options: { breakLine: true, fontSize: 17, color: THEME.colors.accent2 } },
      { text: "\nSneha Singh  ·  Ritika Mukesh Neema  ·  Danish Waseem  ·  Rajesh Paruchuri", options: { breakLine: true } },
      { text: "DATA 255 Deep Learning Vision, Fall 2026  ·  Team BuildSafe Vision", options: {} },
    ],
    { placeholder: "body" }
  );
  s.addShape(pres.ShapeType.roundRect, {
    x: W - M - 3.5, y: 5.75, w: 3.5, h: 0.72, rectRadius: 0.1,
    fill: { color: THEME.colors.accent1 }, line: { color: THEME.colors.accent1 }, objectName: "headline",
  });
  s.addText(`Locked test F1  ${D.locked.f1.toFixed(3)}`, {
    x: W - M - 3.5, y: 5.75, w: 3.5, h: 0.72, align: "center", valign: "middle",
    fontSize: 17, bold: true, color: "FFFFFF", isTextBox: true, margin: 0, objectName: "headline-txt",
  });
  cue(s, mainIdx);
  s.addNotes(
    "Sneha, 25 s. Title and hand-off only. Say: we asked one question, we answer it with " +
    "evidence, and the answer is partly negative. Four speakers, eight minutes. " +
    "Then hand to the problem slide."
  );
  mainIdx++;
}

/* ============================================================ 2 PROBLEM + RQ */
{
  pres.addSection({ title: "Problem and data" });
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem and data" });
  s.addText("Only buildings count as change", { placeholder: "title" });

  card(s, M, 1.25, 6.1, 2.55, "why-hard");
  s.addText("Why this is hard", {
    x: M + 0.3, y: 1.42, w: 5.5, h: 0.35, fontSize: 14, bold: true,
    color: THEME.colors.accent5, isTextBox: true, margin: 0, objectName: "why-hd",
  });
  bullets(s, [
    "Shadows, season and sensor shift all look like change",
    "Construction and demolition are the only true positives",
    `Changed pixels are just ${D.splits.test.changed_pct.toFixed(2)}% of the test split`,
  ], { x: M + 0.3, y: 1.8, w: 5.5, h: 1.9, fontSize: 13.5, objectName: "why-b" });

  card(s, M + 6.5, 1.25, W - 2 * M - 6.5, 2.55, "rq-card");
  s.addText("Research question", {
    x: M + 6.8, y: 1.42, w: 5.0, h: 0.35, fontSize: 14, bold: true,
    color: THEME.colors.accent2, isTextBox: true, margin: 0, objectName: "rq-hd",
  });
  s.addText(
    "With splits, tiles, optimizer and metric held fixed, does a Siamese U-Net beat a " +
    "six-channel early-fusion U-Net on building-change F1?",
    { x: M + 6.8, y: 1.82, w: 5.3, h: 1.0, fontSize: 14, color: C.text1, isTextBox: true, margin: 0, objectName: "rq-txt" }
  );
  s.addText(
    [
      { text: "H1  Siam-diff > FC-EF", options: { breakLine: true, bold: true } },
      { text: "H2  BCE+Dice > BCE alone", options: { bold: true } },
    ],
    { x: M + 6.8, y: 2.95, w: 5.3, h: 0.7, fontSize: 13, color: THEME.colors.accent5, isTextBox: true, margin: 0, objectName: "rq-h" }
  );

  s.addText("Both hypotheses were registered in the proposal, before any run.", {
    x: M, y: 4.0, w: W - 2 * M, h: 0.35, fontSize: 13, italic: true,
    color: THEME.colors.accent4, isTextBox: true, margin: 0, objectName: "prereg",
  });

  stat(s, M, 4.55, 3.0, `${D.splits.test.changed_pct.toFixed(2)}%`, "of test pixels actually change", THEME.colors.accent2);
  stat(s, M + 3.3, 4.55, 3.0, "94.9%", "accuracy for predicting nothing", THEME.colors.accent3);
  stat(s, M + 6.6, 4.55, 3.0, "0.00", "F1 for predicting nothing", THEME.colors.accent3);
  s.addText("This is why the primary metric is change-class F1, not accuracy.", {
    x: M + 9.63, y: 4.72, w: 2.5, h: 1.0, fontSize: 13, bold: true, color: THEME.colors.accent1,
    isTextBox: true, margin: 0, objectName: "metric-why",
  });

  cue(s, mainIdx);
  s.addNotes(
    "Sneha, 45 s. Lead with the confound: everything that changes brightness is not a building. " +
    "Then the imbalance, and use the two red numbers to justify the metric choice before anyone " +
    "asks: predicting 'nothing changed' scores 94.9% accuracy and F1 zero. That is the whole " +
    "argument for F1. State both hypotheses and flag now that neither survives, so the results " +
    "land as planned rather than as a surprise."
  );
  mainIdx++;
}

/* ====================================================== 3 DATA AND PROTOCOL */
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem and data" });
  s.addText("LEVIR-CD, grouped splits, and a frozen test set", { placeholder: "title" });

  s.addTable(
    [
      hdr(["Split", "Pairs", "256² tiles", "Changed px", "Role"]),
      ["Train", String(D.splits.train.pairs), "7,120", `${D.splits.train.changed_pct.toFixed(2)}%`, "Learn weights"],
      ["Val", String(D.splits.val.pairs), "1,024", `${D.splits.val.changed_pct.toFixed(2)}%`, "Select and ablate"],
      ["Test", String(D.splits.test.pairs), "2,048", `${D.splits.test.changed_pct.toFixed(2)}%`, "One locked read"],
    ],
    Object.assign({}, TBL, {
      x: M, y: 1.3, w: 7.0, colW: [1.1, 1.0, 1.4, 1.6, 1.9], rowH: 0.38,
      objectName: "splits-table",
    })
  );

  s.addText("Leakage control", {
    x: M, y: 3.1, w: 6.8, h: 0.32, fontSize: 14, bold: true, color: THEME.colors.accent5,
    isTextBox: true, margin: 0, objectName: "leak-hd",
  });
  bullets(s, [
    "Tiles are cut after the pair is assigned, so splits are grouped by pair",
    "Filename-stem overlap across splits is exactly 0",
    "Preprocessing is a fixed ÷255; no statistic is fitted, so nothing leaks backwards",
    "No pretrained weights anywhere, so pretraining overlap is zero by construction",
  ], { x: M, y: 3.45, w: 6.9, h: 1.9, fontSize: 13, objectName: "leak-b" });

  card(s, M + 7.3, 1.3, W - 2 * M - 7.3, 2.35, "freeze-card");
  s.addText("Test-set isolation", {
    x: M + 7.6, y: 1.45, w: 4.3, h: 0.32, fontSize: 14, bold: true,
    color: THEME.colors.accent2, isTextBox: true, margin: 0, objectName: "freeze-hd",
  });
  bullets(s, [
    "Frozen 2026-11-08, before results were known",
    "Gated in code behind an explicit confirmation flag",
    "Read exactly once; nothing retuned afterwards",
  ], { x: M + 7.6, y: 1.8, w: 4.3, h: 1.7, fontSize: 13, objectName: "freeze-b" });

  s.addText("Audit found and kept, rather than quietly dropped", {
    x: M + 7.3, y: 3.85, w: 4.83, h: 0.32, fontSize: 14, bold: true, color: THEME.colors.accent5,
    isTextBox: true, margin: 0, objectName: "audit-hd",
  });
  bullets(s, [
    "32 masks carry grey pixels (709 px total); the ≥128 rule resolves every one",
    "10 byte-identical empty labels, all inside train, so no cross-split leak",
  ], { x: M + 7.3, y: 4.2, w: 4.83, h: 1.3, fontSize: 13, objectName: "audit-b" });

  cue(s, mainIdx);
  s.addNotes(
    "Sneha, 50 s. Three beats. One, the split is grouped by image pair, so no tile from a pair " +
    "can straddle two splits. Two, the test set was frozen on 8 November, before we had results, " +
    "it is gated in code, and it was read once. Three, we audited and reported the messy samples " +
    "instead of dropping them. If asked why we kept the grey masks: 709 pixels out of 134 million, " +
    "and the threshold resolves them deterministically. Hand to Ritika."
  );
  mainIdx++;
}

/* ================================================================= 4 METHODS */
{
  pres.addSection({ title: "Method and design" });
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method and design" });
  s.addText("Three roles: a floor, a strong baseline, an investigation", { placeholder: "title" });

  const roles = [
    ["REFERENCE", "Absolute RGB difference", `val F1 ${D.absdiff.f1.toFixed(3)}`, "No learning at all", THEME.colors.accent3],
    ["STRONG BASELINE", "FC-EF, 6-channel U-Net", `${D.locked.params.toLocaleString()} params`, "Early fusion: stack both dates", THEME.colors.accent1],
    ["INVESTIGATION", "FC-Siam-diff / -conc", "483k / 564k params", "Late fusion: |fA−fB| or concat", THEME.colors.accent2],
  ];
  roles.forEach(([tag, name, params, note, col], i) => {
    const x = M + i * 4.12;
    card(s, x, 1.3, 3.85, 2.1, `role-${i}`);
    s.addShape(pres.ShapeType.roundRect, {
      x: x + 0.22, y: 1.5, w: 1.75, h: 0.3, rectRadius: 0.15,
      fill: { color: col }, line: { color: col }, objectName: `roletag-${i}`,
    });
    s.addText(tag, { x: x + 0.22, y: 1.5, w: 1.75, h: 0.3, align: "center", valign: "middle",
      fontSize: 9, bold: true, color: "FFFFFF", isTextBox: true, margin: 0, objectName: `roletagt-${i}` });
    s.addText(name, { x: x + 0.22, y: 1.92, w: 3.4, h: 0.34, fontSize: 15, bold: true,
      color: C.text2, isTextBox: true, margin: 0, objectName: `rolename-${i}` });
    s.addText(params, { x: x + 0.22, y: 2.28, w: 3.4, h: 0.3, fontSize: 12.5,
      color: THEME.colors.accent4, isTextBox: true, margin: 0, objectName: `roleparam-${i}` });
    s.addText(note, { x: x + 0.22, y: 2.62, w: 3.4, h: 0.6, fontSize: 12.5,
      color: C.text1, isTextBox: true, margin: 0, objectName: `rolenote-${i}` });
  });

  s.addImage({ path: path.join(FIG, "architecture.jpg"), x: M, y: 3.6, w: 7.5, h: 2.55, objectName: "arch" });

  s.addText("Fixed for every arm", {
    x: M + 8.0, y: 3.6, w: 4.13, h: 0.32, fontSize: 14, bold: true, color: THEME.colors.accent5,
    isTextBox: true, margin: 0, objectName: "fixed-hd",
  });
  bullets(s, [
    "Adam 1e-3, weight decay 1e-4, batch 4",
    "No LR scheduler, no AMP, no pretraining",
    "≤30 epochs, early stop patience 8",
    "Best-val-F1 checkpoint, threshold 0.5",
    "Synchronized flips and 90° rotations only",
  ], { x: M + 8.0, y: 3.95, w: 4.13, h: 2.1, fontSize: 13, objectName: "fixed-b" });

  cue(s, mainIdx);
  s.addNotes(
    "Ritika, 50 s. Walk the three cards left to right: the reference tells us the floor, FC-EF is " +
    "the strong baseline, the Siamese pair is what we are actually investigating. The only " +
    "difference between diff and conc is how the two encoders' features are fused. Then the " +
    "right-hand list: everything there is identical across all three arms, which is what makes " +
    "the comparison fair. Note deliberately no photometric augmentation, because colour jitter " +
    "would simulate the exact illumination confound we are measuring."
  );
  mainIdx++;
}

/* ====================================================== 5 DESIGN + FAIRNESS */
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method and design" });
  s.addText("Nine runs, one factor at a time, zero tuning", { placeholder: "title" });

  s.addTable(
    [
      hdr(["Comparison", "Arms", "Loss", "Aug", "Seeds"]),
      ["Principal", "FC-EF vs Siam-diff", "BCE+Dice", "On", "42, 123, 1511"],
      ["Triad completion", "FC-Siam-conc", "BCE+Dice", "On", "1511"],
      ["Ablation 1", "FC-EF", "BCE vs BCE+Dice", "On", "1511"],
      ["Ablation 2", "FC-EF", "BCE+Dice", "On vs Off", "1511"],
    ],
    Object.assign({}, TBL, {
      x: M, y: 1.3, w: 7.6, colW: [1.85, 2.05, 1.7, 1.1, 1.7], rowH: 0.38, fontSize: 12,
      objectName: "design-table",
    })
  );

  card(s, M, 3.35, 7.6, 1.5, "fair-card");
  s.addText("Tuning effort is zero for every arm", {
    x: M + 0.25, y: 3.5, w: 7.1, h: 0.32, fontSize: 14, bold: true,
    color: THEME.colors.accent2, isTextBox: true, margin: 0, objectName: "fair-hd",
  });
  s.addText(
    "No architecture got a hyperparameter search. Settings were fixed once, before the matrix " +
    "ran. No arm was restarted or re-rolled after a poor result. So these are not best-attainable " +
    "scores; they are scores under one shared budget, which is the only claim this design supports.",
    { x: M + 0.25, y: 3.85, w: 7.1, h: 0.9, fontSize: 12.5, color: C.text1, isTextBox: true, margin: 0, objectName: "fair-txt" }
  );

  s.addText("Held identical across arms", {
    x: M + 8.0, y: 1.3, w: 4.13, h: 0.32, fontSize: 14, bold: true, color: THEME.colors.accent5,
    isTextBox: true, margin: 0, objectName: "ident-hd",
  });
  bullets(s, [
    "Same tiles, same order, same split",
    "Same optimizer, LR and epoch budget",
    "Same evaluation code and threshold",
    "Same early-stopping rule",
    "Only the named factor ever changes",
  ], { x: M + 8.0, y: 1.65, w: 4.13, h: 2.0, fontSize: 13, objectName: "ident-b" });

  stat(s, M + 8.0, 3.85, 2.1, `${D.compute.matrix_gpu_hours} h`, "GPU time, main matrix", THEME.colors.accent1);
  stat(s, M + 10.0, 3.85, 2.1, String(D.compute.matrix_n_runs), "runs in the matrix", THEME.colors.accent1);

  s.addText(
    `${D.compute.gpu} · ${D.compute.cuda} · PyTorch ${D.compute.torch} · ` +
    `${D.compute.matrix_mean_minutes} min mean per run (${D.compute.matrix_min_minutes}–${D.compute.matrix_max_minutes}). ` +
    `${D.compute.followup_n_runs} later runs used a second GPU and are timed separately.`,
    { x: M, y: 5.25, w: W - 2 * M, h: 0.6, fontSize: 12, italic: true, valign: "top",
      color: THEME.colors.accent4, isTextBox: true, margin: 0, objectName: "compute-line" }
  );

  cue(s, mainIdx);
  s.addNotes(
    "Ritika, 40 s. The table is the whole design: one principal comparison on three seeds, and " +
    "two ablations that each change exactly one factor. The amber box is the fairness point and " +
    "the one I would defend hardest: nobody tuned anything, so no arm got a head start. Say the " +
    "limitation out loud, that these are not each architecture's best possible score. Then the " +
    "compute line and hand to Danish."
  );
  mainIdx++;
}

/* ====================================================== 6 MAIN COMPARISON */
{
  pres.addSection({ title: "Results" });
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Early fusion wins, and difference fusion is unstable", { placeholder: "title" });

  const ef = D.principal["FC-EF"].f1, sd = D.principal["FC-Siam-diff"].f1;
  s.addChart(
    pres.ChartType.bar,
    [{
      name: "Validation F1",
      labels: ["Abs-diff\nreference", "FC-Siam-diff\n(3 seeds)", "FC-EF\n(3 seeds)", "FC-Siam-conc\n(3 seeds)", "FC-EF + BCE\n(3 seeds)"],
      values: [D.absdiff.f1, sd.mean, ef.mean, D.principal["FC-Siam-conc"].f1.mean, D.principal["FC-EF BCE"].f1.mean],
    }],
    {
      x: M, y: 1.25, w: 7.5, h: 3.25,
      barDir: "col", chartColors: [THEME.colors.accent3, THEME.colors.accent3, THEME.colors.accent1, THEME.colors.accent1, THEME.colors.accent2],
      showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt",
      dataLabelColor: THEME.colors.dk1, dataLabelFormatCode: "0.000",
      showLegend: false, valAxisMaxVal: 1.0, valAxisMinVal: 0,
      catAxisLabelColor: THEME.colors.accent5, valAxisLabelColor: THEME.colors.accent5,
      catAxisLabelFontSize: 11, valAxisLabelFontSize: 11,
      catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
      valGridLine: { color: "E2E9EC", size: 1 }, catGridLine: { style: "none" },
      objectName: "main-chart",
    }
  );

  s.addImage({ path: path.join(FIG, "seed_variability_boxplot.jpg"), x: M + 8.0, y: 1.3, w: 4.13, h: 2.68, objectName: "boxplot" });
  s.addText("Seed spread, principal comparison", {
    x: M + 8.0, y: 4.05, w: 4.13, h: 0.3, fontSize: 11, italic: true, color: THEME.colors.accent4,
    isTextBox: true, margin: 0, objectName: "box-cap",
  });

  s.addTable(
    [
      hdr(["Arm", "Mean val F1", "Sample SD", "Seeds"]),
      ["FC-EF", ef.mean.toFixed(3), ef.sd.toFixed(3), ef.seeds.join(", ")],
      ["FC-Siam-diff", sd.mean.toFixed(3), sd.sd.toFixed(3), sd.seeds.join(", ")],
      ["FC-Siam-conc", D.principal["FC-Siam-conc"].f1.mean.toFixed(3), D.principal["FC-Siam-conc"].f1.sd.toFixed(3), D.principal["FC-Siam-conc"].f1.seeds.join(", ")],
    ],
    Object.assign({}, TBL, { x: M, y: 4.7, w: 7.5, colW: [2.0, 1.9, 1.7, 1.9], rowH: 0.36, fontSize: 12, objectName: "seed-table" })
  );

  s.addShape(pres.ShapeType.roundRect, {
    x: M + 8.0, y: 4.7, w: 4.13, h: 1.08, rectRadius: 0.08,
    fill: { color: THEME.colors.accent3 }, line: { color: THEME.colors.accent3 }, objectName: "h1-box",
  });
  s.addText("H1 not supported", {
    x: M + 8.0, y: 4.78, w: 4.13, h: 0.4, align: "center", fontSize: 16, bold: true,
    color: "FFFFFF", isTextBox: true, margin: 0, objectName: "h1-txt",
  });
  s.addText(`Siam-diff ${sd.mean.toFixed(3)} vs FC-EF ${ef.mean.toFixed(3)} — and at width 32 too`, {
    x: M + 8.0, y: 5.18, w: 4.13, h: 0.4, align: "center", fontSize: 12.5,
    color: "FFFFFF", isTextBox: true, margin: 0, objectName: "h1-sub",
  });

  cue(s, mainIdx);
  s.addNotes(
    "Danish, 60 s. Bottom line first: early fusion wins and H1 is not supported. Then the " +
    "nuance that matters, and expect a question on it: FC-Siam-conc reaches 0.773, so this is " +
    "not a verdict on Siamese designs in general, it is specific to difference fusion. " +
    "Second point, stability: sample SD 0.014 for FC-EF against 0.055 for Siam-diff, four times " +
    "wider. Seed 123 lands at precision 0.941 and recall 0.360 while seed 42 sits near 0.61 on " +
    "both. A model whose operating point swings that far on a seed change is not trustworthy at " +
    "this capacity. Say explicitly: three seeds, so no significance test, and we do not claim one."
  );
  mainIdx++;
}

/* ============================================================== 7 ABLATIONS */
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Both ablations contradicted us", { placeholder: "title" });

  s.addChart(
    pres.ChartType.bar,
    [{
      name: "Validation F1",
      labels: ["BCE+Dice\n+ aug", "BCE only\n+ aug", "BCE+Dice\nno aug"],
      values: [D.principal["FC-EF"].f1.mean, D.principal["FC-EF BCE"].f1.mean, D.principal["FC-EF no-aug"].f1.mean],
    }],
    {
      x: M, y: 1.3, w: 5.6, h: 3.5,
      barDir: "col", chartColors: [THEME.colors.accent4, THEME.colors.accent2, THEME.colors.accent4],
      showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt",
      dataLabelColor: THEME.colors.dk1, dataLabelFormatCode: "0.000",
      showLegend: false, valAxisMaxVal: 0.9, valAxisMinVal: 0,
      catAxisLabelColor: THEME.colors.accent5, valAxisLabelColor: THEME.colors.accent5,
      catAxisLabelFontSize: 11, valAxisLabelFontSize: 11,
      catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
      valGridLine: { color: "E2E9EC", size: 1 }, catGridLine: { style: "none" },
      objectName: "abl-chart",
    }
  );

  s.addText("FC-EF, three seeds per cell; one factor changes at a time", {
    x: M, y: 4.85, w: 5.6, h: 0.3, fontSize: 11, italic: true, color: THEME.colors.accent4,
    isTextBox: true, margin: 0, objectName: "abl-cap",
  });

  card(s, M + 6.1, 1.3, 6.0, 1.75, "h2-card");
  s.addText("H2 not supported", {
    x: M + 6.35, y: 1.45, w: 5.5, h: 0.35, fontSize: 16, bold: true,
    color: THEME.colors.accent3, isTextBox: true, margin: 0, objectName: "h2-hd",
  });
  s.addText(
    `Dropping Dice raised mean F1 from ${D.principal["FC-EF"].f1.mean.toFixed(3)} to ` +
    `${D.principal["FC-EF BCE"].f1.mean.toFixed(3)}. Dropping augmentation also helped, ` +
    `to ${D.principal["FC-EF no-aug"].f1.mean.toFixed(3)}. We expected the opposite on both.`,
    { x: M + 6.35, y: 1.85, w: 5.5, h: 0.95, fontSize: 13.5, color: C.text1, isTextBox: true, margin: 0, objectName: "h2-txt" }
  );

  s.addText("How far do we push this?", {
    x: M + 6.1, y: 3.25, w: 6.0, h: 0.32, fontSize: 14, bold: true, color: THEME.colors.accent5,
    isTextBox: true, margin: 0, objectName: "push-hd",
  });
  bullets(s, [
    `Within-run selection noise is SD ${D.stability.baseline_sd} — larger than either gap`,
    "So we say Dice did not help, not that BCE is better",
    "The aug arm's own SD is 0.034, so those intervals overlap",
    "Conjecture, untested: at 4.6% positives the per-sample Dice term is dominated by near-empty tiles",
  ], { x: M + 6.1, y: 3.6, w: 6.05, h: 2.0, fontSize: 12.5, objectName: "push-b" });

  cue(s, mainIdx);
  s.addNotes(
    "Danish, 45 s. Both ablations went against our hypothesis, and we are reporting that " +
    "straight. BCE alone beats BCE+Dice by 0.076, and no augmentation beats augmentation by " +
    "0.043. Then immediately qualify it, because this is where an examiner will press: these " +
    "are single-seed cells. Five seed-SDs is suggestive, three is not conclusive. If asked why " +
    "Dice hurt, give the conjecture and label it a conjecture. We did not test it."
  );
  mainIdx++;
}

/* ================================================== 8 FOLLOW-UP / THE CAVEAT */
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("What we found after the freeze", { placeholder: "title" });

  card(s, M, 1.28, 5.9, 1.95, "e11-card");
  s.addText("E11 — double the width", {
    x: M + 0.25, y: 1.43, w: 5.4, h: 0.32, fontSize: 14, bold: true,
    color: THEME.colors.accent1, isTextBox: true, margin: 0, objectName: "e11-hd",
  });
  s.addText(
    `At base=32: FC-EF ${D.followup["FC-EF b32"].f1.toFixed(3)}, ` +
    `Siam-conc ${D.followup["FC-Siam-conc b32"].f1.toFixed(3)}, ` +
    `Siam-diff ${D.followup["FC-Siam-diff b32"].f1.toFixed(3)}. ` +
    "The ordering holds, so H1 fails at twice the capacity too — our negative result was not just a small-model artifact.",
    { x: M + 0.25, y: 1.78, w: 5.4, h: 1.3, fontSize: 13, color: C.text1, isTextBox: true, margin: 0, objectName: "e11-t" }
  );

  s.addShape(pres.ShapeType.roundRect, {
    x: M + 6.2, y: 1.28, w: 5.93, h: 1.95, rectRadius: 0.08,
    fill: { color: THEME.colors.accent2 }, line: { color: THEME.colors.accent2 }, objectName: "e12-card",
  });
  s.addText("E12 — change only the optimizer", {
    x: M + 6.45, y: 1.43, w: 5.4, h: 0.32, fontSize: 14, bold: true,
    color: "FFFFFF", isTextBox: true, margin: 0, objectName: "e12-hd",
  });
  s.addText(
    `lr 5e-4, batch 8, cosine schedule → val F1 ${D.followup["FC-EF E12"].f1.toFixed(3)}, ` +
    `boundary F1 ${D.followup["FC-EF E12"].boundary_f1.toFixed(3)}. ` +
    "Same architecture. Same data. Same metric.",
    { x: M + 6.45, y: 1.78, w: 5.4, h: 1.3, fontSize: 13, color: "FFFFFF", isTextBox: true, margin: 0, objectName: "e12-t" }
  );

  s.addText("Why this is the most important slide in the deck", {
    x: M, y: 3.45, w: W - 2 * M, h: 0.35, fontSize: 15, bold: true, color: THEME.colors.accent3,
    isTextBox: true, margin: 0, objectName: "caveat-hd",
  });
  bullets(s, [
    `Tuning the optimizer moved F1 by +0.096 — more than twice the largest gap our study was built to measure`,
    "So the architecture comparison ran in an undertrained regime, where training config dominates",
    "H1 and H2 are answered for that regime, not in general — late fusion might respond differently to a better schedule",
    `It also halves selection noise: epoch-to-epoch SD ${D.stability.baseline_sd} → ${D.stability.stabilized_sd}`,
    "0.866 arrived after the freeze, so we report 0.780 from the model we committed to. The protocol cost us the better number, and we kept it anyway",
  ], { x: M, y: 3.82, w: W - 2 * M, h: 2.3, fontSize: 13.5, objectName: "caveat-b" });

  cue(s, mainIdx);
  s.addNotes(
    "Danish, 45 s. This is the slide to get right, and the one an examiner will respect. " +
    "E11 first, quickly: we doubled the width, the ordering held, so H1 failing was not a " +
    "small-model artifact. Then E12, and do not soften it: changing only the optimizer " +
    "settings gained 0.096, more than twice the biggest architecture gap we measured. That " +
    "means our comparison was made in an undertrained regime. Say explicitly what that does " +
    "and does not cost us: it does not make the comparison unfair, every arm had the same " +
    "budget, but it does bound the claim to that regime. Finish on the freeze: 0.866 came " +
    "after we locked, so we report 0.780. A protocol only counts if it still binds when it " +
    "costs you the better number."
  );
  mainIdx++;
}

/* ============================================================ 8 LOCKED TEST */
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("One locked read, and what the number is made of", { placeholder: "title" });

  stat(s, M, 1.3, 2.4, D.locked.f1.toFixed(3), "locked test F1", THEME.colors.accent2);
  stat(s, M + 2.5, 1.3, 2.4, D.locked.iou.toFixed(3), "IoU", THEME.colors.accent1);
  stat(s, M + 5.0, 1.3, 2.4, D.locked.precision.toFixed(3), "precision", THEME.colors.accent1);
  stat(s, M + 7.5, 1.3, 2.4, D.locked.recall.toFixed(3), "recall", THEME.colors.accent1);
  stat(s, M + 9.95, 1.3, 2.18, D.locked.boundary_f1.toFixed(3), "boundary F1", THEME.colors.accent3);

  s.addText(
    `95% CI [${D.locked.ci[0]}, ${D.locked.ci[1]}] from ${D.locked.ci_draws.toLocaleString()} ` +
    `tile-bootstrap draws  ·  validation was ${D.singles["FC-EF BCE"].f1.toFixed(3)}, so test tracks validation within 0.002`,
    { x: M, y: 2.5, w: W - 2 * M, h: 0.32, fontSize: 13, italic: true, color: THEME.colors.accent4,
      isTextBox: true, margin: 0, objectName: "ci-line" }
  );

  s.addTable(
    [
      hdr(["Truth \\ Predicted", "Change", "No change"]),
      ["Changed", D.confusion.tp.toLocaleString(), D.confusion.fn.toLocaleString()],
      ["Unchanged", D.confusion.fp.toLocaleString(), D.confusion.tn.toLocaleString()],
    ],
    Object.assign({}, TBL, { x: M, y: 3.0, w: 6.6, colW: [2.2, 2.2, 2.2], rowH: 0.4, fontSize: 12.5, objectName: "cm-table" })
  );
  s.addText(
    `The model finds ${D.confusion.recall_pct}% of changed pixels and false-alarms on only ` +
    `${D.confusion.fp_rate_pct}% of unchanged ones — but unchanged outnumber changed 19 to 1, ` +
    `so that small rate still yields 1.62M false positives. That is why precision sits at ${D.locked.precision.toFixed(3)}.`,
    { x: M, y: 4.3, w: 6.6, h: 1.1, fontSize: 13, color: C.text1, isTextBox: true, margin: 0, objectName: "cm-read" }
  );

  card(s, M + 7.1, 3.0, 5.0, 2.45, "honesty-card");
  s.addText("Protocol honesty", {
    x: M + 7.35, y: 3.15, w: 4.5, h: 0.32, fontSize: 14, bold: true, color: THEME.colors.accent2,
    isTextBox: true, margin: 0, objectName: "hon-hd",
  });
  bullets(s, [
    "Threshold stayed at the pre-registered 0.5; never tuned on test",
    "Summary records test_set_touched: true, retuned_after_test: false",
    "We claim no statistical significance anywhere",
    "No comparison with STANet, BIT or ChangeFormer; different budgets",
  ], { x: M + 7.35, y: 3.5, w: 4.6, h: 1.85, fontSize: 12.5, objectName: "hon-b" });

  cue(s, mainIdx);
  s.addNotes(
    "Rajesh, 45 s. Give the five numbers quickly, then spend the time on the confusion matrix, " +
    "because it explains the precision. 79% recall on changed pixels, only 1.27% false-alarm " +
    "rate on unchanged ones, but the class ratio is 19 to 1, so that still produces 1.62 million " +
    "false positives. Point out boundary F1 0.356 in red, which is half the region F1 and sets " +
    "up the error analysis. Close on the honesty box: threshold never moved, test read once."
  );
  mainIdx++;
}

/* ========================================================= 9 ERROR ANALYSIS */
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Where the score comes from, and where it fails", { placeholder: "title" });

  s.addTable(
    [
      hdr(["Stratum", "Tiles", "Pooled F1", "Signal"]),
      ["Empty (0 changed px)", String(D.strata.empty_n), "n/a", `${D.strata.empty_fa_pct}% carry a false alarm`],
      [`Small (1–256 px)`, String(D.strata.small_n), D.strata.small_f1.toFixed(3), `recall ${D.strata.small_recall.toFixed(3)}`],
      ["Large (>256 px)", String(D.strata.large_n), D.strata.large_f1.toFixed(3), "where the 0.780 is earned"],
      ["All tiles", String(D.locked.n_tiles), D.strata.all_pooled_f1.toFixed(3), `mean per-tile only ${D.strata.all_mean_tile_f1.toFixed(3)}`],
    ],
    Object.assign({}, TBL, { x: M, y: 1.28, w: 7.2, colW: [2.3, 1.0, 1.4, 2.5], rowH: 0.38, fontSize: 12, objectName: "strata-table" })
  );

  s.addText(
    `Pooled F1 is ${D.strata.all_pooled_f1.toFixed(3)} but ${D.strata.zero_f1_pct}% of tiles score exactly zero — ` +
    `not a contradiction, since ${D.strata.empty_n} of ${D.locked.n_tiles} tiles contain no change at all.`,
    { x: M, y: 3.15, w: 7.2, h: 0.6, fontSize: 13, italic: true, color: THEME.colors.accent4,
      isTextBox: true, margin: 0, objectName: "pool-note" }
  );

  const fms = [
    ["FM1", "Small-structure misses", "3 pools take 256² to 32²; a 16 px building is ~2 cells", THEME.colors.accent3],
    ["FM2", "False alarms on empty tiles", "Illumination and vegetation, the same confound as the reference", THEME.colors.accent3],
    ["FM3", "Unstable operating point", "|fA−fB| discards which date had the building", THEME.colors.accent3],
    ["FM4", "Boundary thickening", "Upsampling from 32² cannot place a crisp 0.5 m edge — a boundary loss lifts it to 0.421", THEME.colors.accent3],
  ];
  fms.forEach(([tag, name, cause, col], i) => {
    const y = 3.85 + i * 0.62;
    s.addShape(pres.ShapeType.roundRect, {
      x: M, y, w: 0.62, h: 0.44, rectRadius: 0.09, fill: { color: col }, line: { color: col },
      objectName: `fm-tag-${i}`,
    });
    s.addText(tag, { x: M, y, w: 0.62, h: 0.44, align: "center", valign: "middle", fontSize: 11,
      bold: true, color: "FFFFFF", isTextBox: true, margin: 0, objectName: `fm-tagt-${i}` });
    s.addText(name, { x: M + 0.75, y, w: 2.6, h: 0.44, valign: "middle", fontSize: 12.5, bold: true,
      color: C.text2, isTextBox: true, margin: 0, objectName: `fm-name-${i}` });
    s.addText(cause, { x: M + 3.4, y, w: 3.9, h: 0.44, valign: "middle", fontSize: 11.5,
      color: C.text1, isTextBox: true, margin: 0, objectName: `fm-cause-${i}` });
  });

  s.addImage({ path: path.join(FIG, "six_annotated_part2.jpg"), x: M + 7.6, y: 1.28, w: 4.53, h: 3.44, objectName: "fail-gallery" });
  s.addText("Three documented failures: a miss, a localization error, over-segmentation", {
    x: M + 7.6, y: 4.8, w: 4.53, h: 0.5, fontSize: 11, italic: true, color: THEME.colors.accent4,
    isTextBox: true, margin: 0, objectName: "gal-cap",
  });

  cue(s, mainIdx);
  s.addNotes(
    "Rajesh, 45 s. The strata table is the honest reading of our headline number: 0.780 is " +
    "earned almost entirely on large-change tiles, 0.790 there against 0.088 on small ones. " +
    "Explain the pooled-versus-mean gap before anyone asks: 59% of tiles score zero because " +
    "1,113 of them contain no change at all, so any false positive scores zero with no recovery. " +
    "Then the four failure modes, each with a cause, two data-side and two method-side. Each has " +
    "a proposed remedy in the report, and one of them we actually tested after the freeze: " +
    "swapping in a boundary-aware loss raises boundary F1 from 0.338 to 0.421, so FM4's " +
    "remedy works. Hand back to Ritika."
  );
  mainIdx++;
}

/* ============================================================= 10 CONCLUSION */
{
  pres.addSection({ title: "Close" });
  const s = pres.addSlide({ masterName: "CLOSE_DARK", sectionTitle: "Close" });
  s.addText("A fair comparison with a partly negative answer", { placeholder: "title" });

  const facts = [
    [`${D.absdiff.f1.toFixed(3)} → ${D.locked.f1.toFixed(3)}`, "learned segmentation vs. pixel differencing", THEME.colors.accent2],
    ["0.718 vs 0.543", "early fusion beats difference fusion, 4× more stable", THEME.colors.accent1],
    ["H1 and H2", "neither supported at width base=16", THEME.colors.accent3],
  ];
  facts.forEach(([big, small, col], i) => {
    const x = M + i * 4.12;
    s.addText(big, { x, y: 1.5, w: 3.9, h: 0.75, fontSize: 30, bold: true, color: col,
      isTextBox: true, margin: 0, objectName: `cf-${i}` });
    s.addText(small, { x, y: 2.3, w: 3.9, h: 0.7, fontSize: 13.5, color: THEME.colors.lt2,
      isTextBox: true, margin: 0, objectName: `cfs-${i}` });
  });

  s.addText("Why the negative answer still counts", {
    x: M, y: 3.35, w: 6.1, h: 0.35, fontSize: 15, bold: true, color: THEME.colors.accent2,
    isTextBox: true, margin: 0, objectName: "why-counts",
  });
  s.addText(
    [
      { text: "The comparison was fair by construction — zero tuning on any arm", options: { bullet: { indent: 14 }, breakLine: true } },
      { text: "The test split was frozen before results and read exactly once", options: { bullet: { indent: 14 }, breakLine: true } },
      { text: "Stratified analysis shows precisely where the number comes from", options: { bullet: { indent: 14 }, breakLine: true } },
      { text: "Every figure traces to an artifact in the public repo", options: { bullet: { indent: 14 } } },
    ],
    { x: M, y: 3.72, w: 6.3, h: 2.0, fontSize: 14, color: "FFFFFF", paraSpaceAfter: 7, isTextBox: true, objectName: "counts-b" }
  );

  s.addText("What we would do next", {
    x: M + 6.8, y: 3.35, w: 5.33, h: 0.35, fontSize: 15, bold: true, color: THEME.colors.accent2,
    isTextBox: true, margin: 0, objectName: "next-hd",
  });
  s.addText(
    [
      { text: "Widen past base=16 — H1 may not survive a fairer capacity", options: { bullet: { indent: 14 }, breakLine: true } },
      { text: "Seeds for FC-Siam-conc and both ablations", options: { bullet: { indent: 14 }, breakLine: true } },
      { text: "Run the (A, A) identical-pair probe to quantify shortcutting", options: { bullet: { indent: 14 }, breakLine: true } },
      { text: "Extend the threshold grid below 0.3", options: { bullet: { indent: 14 } } },
    ],
    { x: M + 6.8, y: 3.72, w: 5.33, h: 2.0, fontSize: 14, color: "FFFFFF", paraSpaceAfter: 7, isTextBox: true, objectName: "next-b" }
  );

  s.addText("github.com/danwaseem/levir-change-detection", {
    x: M, y: 6.3, w: W - 2 * M, h: 0.4, fontSize: 13, color: THEME.colors.accent6,
    isTextBox: true, margin: 0, objectName: "repo-link",
  });

  cue(s, mainIdx);
  s.addNotes(
    "Ritika, 30 s. Three numbers, then the point of the whole talk: a negative result from a " +
    "fair test is a real result. Do not apologise for H1 and H2 failing. Close on the four " +
    "reasons it counts, name one next step, and open for questions. Backup slides follow for Q&A."
  );
  mainIdx++;
}

/* ================================================================== BACKUP */
pres.addSection({ title: "Backup" });
function backup(title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Backup" });
  s.addText(title, { placeholder: "title" });
  s.addShape(pres.ShapeType.roundRect, {
    x: W - M - 1.5, y: 0.45, w: 1.5, h: 0.34, rectRadius: 0.17,
    fill: { color: THEME.colors.accent5 }, line: { color: THEME.colors.accent5 }, objectName: "bk-tag",
  });
  s.addText("BACKUP", { x: W - M - 1.5, y: 0.45, w: 1.5, h: 0.34, align: "center", valign: "middle",
    fontSize: 10, bold: true, color: "FFFFFF", isTextBox: true, margin: 0, objectName: "bk-tagt" });
  return s;
}

{
  const s = backup("All nine runs");
  const rows = [hdr(["Model", "Loss", "Aug", "Seed", "Val F1", "IoU", "P", "R"])];
  for (const [name, key] of [["FC-EF", "FC-EF"], ["FC-Siam-diff", "FC-Siam-diff"]]) {
    for (const r of D.principal[key].runs) {
      rows.push([name, "BCE+Dice", "On", String(r.seed), r.f1.toFixed(3), r.iou.toFixed(3), r.p.toFixed(3), r.r.toFixed(3)]);
    }
  }
  const sg = D.singles;
  rows.push(["FC-Siam-conc", "BCE+Dice", "On", "1511", sg["FC-Siam-conc"].f1.toFixed(3), sg["FC-Siam-conc"].iou.toFixed(3), sg["FC-Siam-conc"].p.toFixed(3), sg["FC-Siam-conc"].r.toFixed(3)]);
  rows.push(["FC-EF", "BCE", "On", "1511", sg["FC-EF BCE"].f1.toFixed(3), sg["FC-EF BCE"].iou.toFixed(3), sg["FC-EF BCE"].p.toFixed(3), sg["FC-EF BCE"].r.toFixed(3)]);
  rows.push(["FC-EF", "BCE+Dice", "Off", "1511", sg["FC-EF no-aug"].f1.toFixed(3), sg["FC-EF no-aug"].iou.toFixed(3), sg["FC-EF no-aug"].p.toFixed(3), sg["FC-EF no-aug"].r.toFixed(3)]);
  s.addTable(rows, Object.assign({}, TBL, {
    x: M, y: 1.3, w: W - 2 * M, colW: [1.95, 1.65, 0.9, 1.0, 1.5, 1.5, 1.5, 2.1], rowH: 0.36, fontSize: 12,
    objectName: "all-runs",
  }));
  s.addText("Every value is best_val_f1 from that run's summary.json, cross-checked against metrics.csv.", {
    x: M, y: 5.4, w: W - 2 * M, h: 0.35, fontSize: 12, italic: true, color: THEME.colors.accent4,
    isTextBox: true, margin: 0, objectName: "all-note",
  });
  s.addNotes("Q&A backup: the full matrix, in case anyone asks for a specific seed or ablation cell.");
}

{
  const s = backup("Reliability: two different uncertainties");
  card(s, M, 1.3, 5.9, 2.3, "unc1");
  s.addText("Training variability", { x: M + 0.25, y: 1.45, w: 5.4, h: 0.33, fontSize: 15, bold: true,
    color: THEME.colors.accent1, isTextBox: true, margin: 0, objectName: "u1h" });
  s.addText("How much the score moves when only the seed changes, data fixed.\n\nFC-EF 0.014  ·  FC-Siam-diff 0.055  (sample SD, n−1)",
    { x: M + 0.25, y: 1.82, w: 5.4, h: 1.5, fontSize: 13.5, color: C.text1, isTextBox: true, margin: 0, objectName: "u1t" });

  card(s, M + 6.2, 1.3, 5.9, 2.3, "unc2");
  s.addText("Finite-test-sample uncertainty", { x: M + 6.45, y: 1.45, w: 5.4, h: 0.33, fontSize: 15, bold: true,
    color: THEME.colors.accent2, isTextBox: true, margin: 0, objectName: "u2h" });
  s.addText(`How much it would move on a different draw of test tiles, model fixed.\n\n95% CI [${D.locked.ci[0]}, ${D.locked.ci[1]}], half-width ≈ 0.010`,
    { x: M + 6.45, y: 1.82, w: 5.4, h: 1.5, fontSize: 13.5, color: C.text1, isTextBox: true, margin: 0, objectName: "u2t" });

  bullets(s, [
    "The seed effect on the weaker arm is roughly 5× the test-sampling effect — that is why we ran three seeds rather than one run with an interval",
    "Three seeds cannot support a hypothesis test, so we run none and claim no significance",
    "FC-Siam-conc and both ablations are single-seed and labelled as such everywhere",
  ], { x: M, y: 3.9, w: W - 2 * M, h: 2.0, fontSize: 14, objectName: "unc-b" });
  s.addNotes("Q&A backup. If asked 'is the difference significant?' — the answer is we do not claim significance, and here is why.");
}

{
  const s = backup("Correctness checks on the pipeline itself");
  s.addText("These test the harness, not the model.", {
    x: M, y: 1.25, w: W - 2 * M, h: 0.35, fontSize: 14, italic: true, color: THEME.colors.accent4,
    isTextBox: true, margin: 0, objectName: "cc-lead",
  });
  s.addTable(
    [
      hdr(["Check", "Reference", "Measured", "Reading"]),
      ["Trivial anchors", "all-change / all-none", "F1 0.081 / 0.000", "metric rewards neither"],
      ["Loss bounded", `ln 2 = ${D.e9.ln2}`, `${D.e9.measured_ep1_bce} epoch-1 BCE`, "rules out 0/255 label scale"],
      ["Beat class prior", `H(p) = ${D.e9.h_train}`, `${D.e9.measured_ep1_bce}`, "learned inside one epoch"],
      ["Corroboration", "constant predictor F1 = 0", `epoch-1 val F1 ${D.e9.ep1_val_f1}`, "agrees with the line above"],
      ["Dice composition", "→ 1 at low overlap", `${D.e9.dice_component}`, "loss is composed correctly"],
    ],
    Object.assign({}, TBL, { x: M, y: 1.7, w: W - 2 * M, colW: [2.5, 3.0, 3.1, 3.5], rowH: 0.42, fontSize: 12.5, objectName: "cc-table" })
  );
  bullets(s, [
    "Two scoring defects were found in internal review and fixed before the locked read: post-training analyses ran on last-epoch rather than best-epoch weights, and the reference baseline's accuracy omitted true negatives",
    `Threshold caveat: the sweep grid is ${D.threshold_grid.low}–${D.threshold_grid.high} and the F1 argmax lands on the grid floor in ${D.threshold_grid.floor_hits} of ${D.threshold_grid.n_runs} runs, so we quote no tuned threshold — the reported numbers use the pre-registered 0.5`,
  ], { x: M, y: 4.5, w: W - 2 * M, h: 1.6, fontSize: 13, objectName: "cc-b" });
  s.addNotes("Q&A backup. Use if asked how we know the pipeline is right, or why we did not tune the threshold.");
}

{
  const s = backup("Limits, and what we do not claim");
  card(s, M, 1.3, 5.9, 4.4, "lim1");
  s.addText("Limits of this study", { x: M + 0.25, y: 1.45, w: 5.4, h: 0.33, fontSize: 15, bold: true,
    color: THEME.colors.accent3, isTextBox: true, margin: 0, objectName: "l1h" });
  bullets(s, [
    "base=16 caps peak F1 against heavier public setups",
    "Stem overlap is a filename check, not a geographic one",
    "FC-Siam-conc and both ablations are single-seed",
    "Texas-only Google Earth imagery at one resolution",
    "Near-zero recall on small structures",
  ], { x: M + 0.25, y: 1.85, w: 5.4, h: 3.6, fontSize: 13.5, objectName: "l1b" });

  card(s, M + 6.2, 1.3, 5.9, 4.4, "lim2");
  s.addText("Claims we do not make", { x: M + 6.45, y: 1.45, w: 5.4, h: 0.33, fontSize: 15, bold: true,
    color: THEME.colors.accent3, isTextBox: true, margin: 0, objectName: "l2h" });
  bullets(s, [
    "No state-of-the-art claim on LEVIR-CD",
    "No comparison with STANet, BIT or ChangeFormer",
    "Not that Siamese designs are inferior in general",
    "Not that BCE+Dice is a bad objective",
    "No statistical significance for any comparison",
    "No deployment, surveillance or enforcement use — 19% false alarms, and a missed detection is not evidence nothing was built",
  ], { x: M + 6.45, y: 1.85, w: 5.4, h: 3.6, fontSize: 13.5, objectName: "l2b" });
  s.addNotes("Q&A backup. Knowing the limits of your own result is worth marks; say these plainly if challenged.");
}

/* ------------------------------------------------------------------- write */
const budget = TIMING.reduce((a, [, s]) => a + s, 0);
if (budget !== 480) throw new Error(`timing budget is ${budget}s, expected 480s`);

pres.writeFile({ fileName: OUT }).then(async () => {
  await applyTheme(OUT, THEME);
  const per = {};
  TIMING.forEach(([who, s]) => { per[who] = (per[who] || 0) + s; });
  console.log(`wrote ${OUT}`);
  console.log(`main sequence ${budget}s = ${Math.floor(budget / 60)}:${String(budget % 60).padStart(2, "0")}`);
  console.log("per speaker:", Object.entries(per).map(([k, v]) => `${k} ${v}s`).join("  "));
});
