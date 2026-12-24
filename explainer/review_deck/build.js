const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require("/root/.claude/skills/synced/25278625-1509-40c0-953d-c4bac46c2119_a3fc50a8-c9b3-4729-bb93-e7f40c882fd2/pptx/scripts/apply_theme.js");

const DOCS = "/home/user/FreeTraining-OVSS/docs";
const OUT = path.join(__dirname, "OVSS_label_budget_review.pptx");

const THEME = {
  name: "Label Budget",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1C2A33", lt1: "FFFFFF", dk2: "0B3C49", lt2: "EEF3F4",
    accent1: "0B6E79", accent2: "E0A33A", accent3: "7A9E3B", accent4: "B4483B",
    accent5: "5B7F95", accent6: "8C6BA8", hlink: "0B6E79", folHlink: "5B7F95",
  },
};
const HEX = { teal: "0B6E79", amber: "E0A33A", olive: "7A9E3B", brick: "B4483B", slate: "5B7F95", plum: "8C6BA8",
  ink: "1C2A33", grid: "D5DEE1", muted: "5E6E76", pale: "EEF3F4" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "A Handful of Labelled Tiles";
pres.author = "Priyanshu Kumar, Raj Gautam";
const C = pres.SchemeColor;
const W = 13.333, H = 7.5, MX = 0.6;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "TITLE", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 1.7, w: W - 2 * MX, h: 2.0, fontFace: THEME.headFontFace,
      fontSize: 38, bold: true, color: C.background1, valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: MX, y: 3.9, w: W - 2 * MX, h: 1.0, fontSize: 20,
      color: C.background2, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 2.6, w: W - 2 * MX, h: 1.3, fontFace: THEME.headFontFace,
      fontSize: 40, bold: true, color: C.background1, valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: MX, y: 4.0, w: W - 2 * MX, h: 1.0, fontSize: 20,
      color: C.background2, valign: "top" }, text: "" } },
  ],
  slideNumber: { x: W - 1.0, y: H - 0.5, w: 0.6, h: 0.3, fontSize: 11, color: "CADBDF" },
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.35, w: W - 2 * MX, h: 0.85, fontFace: THEME.headFontFace,
      fontSize: 30, bold: true, color: C.text2, valign: "middle" }, text: "" } },
    { text: { text: "A Handful of Labelled Tiles  |  IIITDM Kurnool", options: { x: MX, y: H - 0.45, w: 6, h: 0.3, fontSize: 10, color: HEX.muted } } },
  ],
  slideNumber: { x: W - 1.0, y: H - 0.45, w: 0.6, h: 0.3, fontSize: 10, color: HEX.muted },
});

// ---------------------------------------------------------------- helpers
// "a_{c} b" -> runs with subscripts; extra options applied to every run; last run gets breakLine if asked
function fx(str, o = {}, brk = false) {
  const parts = str.split(/(_\{[^}]*\})/).filter((x) => x.length);
  return parts.map((t, i) => {
    const sub = t.startsWith("_{");
    const r = { text: sub ? t.slice(2, -1) : t, options: Object.assign({}, o, sub ? { subscript: true } : {}) };
    if (brk && i === parts.length - 1) r.options.breakLine = true;
    return r;
  });
}
function body(slide, items, o = {}) {
  const runs = items.map((t, i) => {
    const last = i === items.length - 1;
    if (typeof t === "string") return { text: t, options: { bullet: o.bullet !== false, breakLine: !last } };
    return { text: t.text, options: Object.assign({ bullet: o.bullet !== false, breakLine: !last }, t.options || {}) };
  });
  slide.addText(runs, Object.assign({ x: MX, y: 1.35, w: W - 2 * MX, h: 5.4, fontSize: 18, color: C.text1,
    valign: "top", paraSpaceAfter: 8, isTextBox: true }, o.box || {}));
}
function stat(slide, x, y, w, big, label, color) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 1.75, fill: { color: HEX.pale }, line: { color: HEX.pale }, rectRadius: 0.12 });
  slide.addText(big, { x: x + 0.15, y: y + 0.12, w: w - 0.3, h: 0.95, fontSize: 40, bold: true, color: color || HEX.teal,
    fontFace: THEME.headFontFace, align: "left", valign: "middle", isTextBox: true, margin: 0 });
  slide.addText(label, { x: x + 0.15, y: y + 1.05, w: w - 0.3, h: 0.62, fontSize: 13, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
}
function table(slide, rows, o) {
  const hdr = rows[0].map((h) => ({ text: h, options: { bold: true, color: "FFFFFF", fill: { color: HEX.teal }, fontSize: o.fs || 13 } }));
  const rest = rows.slice(1).map((r, i) => r.map((c) => {
    const cell = typeof c === "object" ? c : { text: String(c) };
    cell.options = Object.assign({ fontSize: o.fs || 13, color: HEX.ink, fill: { color: i % 2 ? "FFFFFF" : "F4F7F8" } }, cell.options || {});
    return cell;
  }));
  slide.addTable([hdr, ...rest], Object.assign({ x: MX, y: 1.4, w: W - 2 * MX, border: { type: "solid", pt: 0.5, color: HEX.grid },
    valign: "middle", margin: 0.06 }, o));
}
function figure(slide, file, px, py, box) {
  const r = Math.min(box.w / px, box.h / py);
  const w = px * r, h = py * r;
  slide.addImage({ path: path.join(DOCS, file), x: box.x + (box.w - w) / 2, y: box.y + (box.h - h) / 2, w, h });
}
function caption(slide, text, y) {
  slide.addText(text, { x: MX, y: y || 6.55, w: W - 2 * MX, h: 0.45, fontSize: 12, italic: true, color: HEX.muted, isTextBox: true, margin: 0 });
}
function note(slide, text, o = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, Object.assign({ x: MX, y: 5.9, w: W - 2 * MX, h: 0.75, fill: { color: "FFF5E3" },
    line: { color: "FFF5E3" }, rectRadius: 0.08 }, o.shape || {}));
  slide.addText(text, Object.assign({ x: MX + 0.2, y: 5.9, w: W - 2 * MX - 0.4, h: 0.75, fontSize: 15, color: HEX.ink, valign: "middle",
    isTextBox: true, margin: 0 }, o.text || {}));
}
const chartBase = (title) => ({
  showTitle: true, title, titleFontSize: 14, titleColor: HEX.ink, titleFontFace: "+mn-lt",
  catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" },
  legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: HEX.ink, dataLabelFontFace: "+mn-lt", dataLabelFontSize: 10,
  dataLabelColor: HEX.ink,
});
let sec = "";
function add(master, title, sub) {
  const s = pres.addSlide({ masterName: master, sectionTitle: sec });
  if (title) s.addText(title, { placeholder: "title" });
  if (sub) s.addText(sub, { placeholder: "body" });
  return s;
}
function section(t) { sec = t; pres.addSection({ title: t }); }

// ================================================================ 1 title
section("Opening");
let s = add("TITLE", "A Handful of Labelled Tiles: Pricing Method Progress and the Evaluation Choices Behind It in Training-Free Open-Vocabulary Remote-Sensing Segmentation",
  "Priyanshu Kumar  ·  Raj Gautam\nSupervisor: Dr. Shounak Chakraborty  ·  Department of CSE, IIITDM Kurnool  ·  Progress review, November 2026");
s.addNotes("Title is fixed and matches the manuscript in paper_audit/main.tex.");

// ================================================================ 2 the work in one slide
s = add("CONTENT", "The work in one slide");
s.addText([
  { text: "Type of work: ", options: { bold: true } },
  { text: "an evaluation study with a released protocol, not a new segmentation architecture.", options: { breakLine: true } },
  { text: "Central question: ", options: { bold: true } },
  { text: "when a training-free method reports “+2 mIoU without labels”, how much is that worth, and which unreported evaluation choices produce it?", options: {} },
], { x: MX, y: 1.3, w: W - 2 * MX, h: 1.3, fontSize: 18, color: C.text1, valign: "top", paraSpaceAfter: 6, isTextBox: true });
stat(s, MX, 2.85, 3.85, "22", "published method steps priced in a single common unit: labelled calibration tiles");
stat(s, MX + 4.07, 2.85, 3.85, "5 tiles", "median price of a published step; 17 of 22 steps cost ≤ 200 tiles", HEX.amber);
stat(s, MX + 8.14, 2.85, 3.85, "6 × 10", "benchmarks × pipelines in a pre-registered audit of six hidden evaluation choices", HEX.olive);
note(s, "Every experiment is pre-registered (predictions, pass bars and gates written before running), and every run first reproduces the published baseline exactly.", { shape: { y: 5.0, h: 0.9 }, text: { y: 5.0, h: 0.9 } });

// ================================================================ 3 background
section("Background and problem");
s = add("CONTENT", "Open-vocabulary segmentation of remote-sensing images");
body(s, [
  "Task: label every pixel of an aerial or satellite tile with a class from a vocabulary given as text (building, road, water, …)",
  "“Training-free”: no weights are trained on the target dataset; the vocabulary and a few settings are chosen per dataset",
  "Rapid progress since 2024: CLIP-based pipelines (SegEarth-OV, ConInfer) and, from late 2025, SAM 3-based pipelines (SegEarth-OV3, ProC-SAM3)",
  "Methods are ranked by mIoU on tiled benchmarks: LoveDA, Potsdam, Vaihingen, UAVid, OpenEarthMap, DLRSD",
], { box: { w: 7.4 } });
figure(s, "seg_pred.png", 1182, 590, { x: 8.2, y: 1.45, w: 4.55, h: 2.3 });
s.addText("An aerial tile and its SegEarth-OV3 prediction (our run).", { x: 8.2, y: 3.85, w: 4.55, h: 0.4, fontSize: 12, italic: true, color: HEX.muted, isTextBox: true, margin: 0 });
s.addText("Every pipeline ends in the same decision step: a per-pixel argmax over class scores, then a confidence threshold. That last step is where this work starts.",
  { x: 8.2, y: 4.5, w: 4.55, h: 1.6, fontSize: 16, color: C.text2, italic: true, isTextBox: true, margin: 0 });

// ================================================================ 4 pipeline + formula
s = add("CONTENT", "The pipeline and its decision rule");
const boxes = [["Aerial tile", HEX.slate], ["SAM 3 / CLIP encoder\n(frozen)", HEX.teal], ["Score map per class\ns_c(x) ∈ [0, 1]", HEX.teal], ["Decision rule\nargmax + threshold", HEX.amber], ["Label map", HEX.slate]];
boxes.forEach((b, i) => {
  const x = MX + i * 2.5;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.55, w: 2.1, h: 1.15, fill: { color: b[1] }, line: { color: b[1] }, rectRadius: 0.1 });
  s.addText(b[0], { x, y: 1.55, w: 2.1, h: 1.15, fontSize: 14, bold: true, color: "FFFFFF", align: "center", valign: "middle", isTextBox: true });
  if (i < boxes.length - 1) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.15, y: 1.95, w: 0.32, h: 0.35, fill: { color: HEX.grid }, line: { color: HEX.grid } });
});
s.addText("Class-name prompts (the vocabulary)", { x: MX + 2.5, y: 2.8, w: 2.1, h: 0.5, fontSize: 12, color: HEX.muted, align: "center", isTextBox: true });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: 3.55, w: W - 2 * MX, h: 2.2, fill: { color: HEX.pale }, line: { color: HEX.pale }, rectRadius: 0.1 });
s.addText([
  { text: "Published rule (one threshold τ per dataset):", options: { bold: true, breakLine: true } },
  ...fx("ĉ(x) = argmax_{c} s_{c}(x);   label = ĉ  if  s_{ĉ}(x) ≥ τ,   else the catch-all class (“background”, “clutter”)", { fontFace: "Cambria", fontSize: 20 }, true),
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Calibrated rule (fitted on n labelled tiles):", options: { bold: true, breakLine: true } },
  ...fx("ĉ(x) = argmax_{c} w_{c} · s_{c}(x);   label = ĉ  if  s_{ĉ}(x) ≥ τ_{ĉ}   — one threshold τ_{c} and one scale w_{c} per class", { fontFace: "Cambria", fontSize: 20 }),
], { x: MX + 0.3, y: 3.6, w: W - 2 * MX - 0.6, h: 2.1, fontSize: 16, color: C.text1, valign: "middle", isTextBox: true });
note(s, "The threshold τ is set per dataset in every paper; how it was selected is not reported. It sits at the very end of the pipeline and decides millions of pixels.", { shape: { y: 5.95 }, text: { y: 5.95 } });

// ================================================================ 5 what we observed
s = add("CONTENT", "The motivating measurement");
stat(s, MX, 1.45, 3.85, "29.68%", "of real land-cover pixels on LoveDA are sent to the catch-all class at the published τ = 0.5 (323 M pixels)", HEX.brick);
stat(s, MX + 4.07, 1.45, 3.85, "3 : 1", "discarded pixels outnumber pixels given a wrong real class", HEX.amber);
stat(s, MX + 8.14, 1.45, 3.85, "1.73", "wrong pixels for every right one when the single threshold is simply lowered (0.5 → 0.1), costing 5.54 mIoU", HEX.slate);
body(s, [
  "The dominant error of the strongest training-free model is silence, not confusion",
  "A single threshold is the wrong shape: the best per-class thresholds on LoveDA span 0.17 to 0.60, in opposite directions for different classes",
  "So the question becomes: what does it cost, in labels, to set the decision rule properly, and how does that cost compare with a published method’s gain?",
], { box: { y: 3.55, h: 2.4, fontSize: 17 } });

// ================================================================ 6 baseline reproduction
s = add("CONTENT", "Reproduction gate: our numbers match the published baseline");
table(s, [
  ["Dataset", "SegEarth-OV3 published (mIoU)", "Our reproduction", "Note"],
  ["LoveDA", "47.4", "47.38", "primary gate for every run"],
  ["Potsdam", "57.8", "57.83", ""],
  ["Vaihingen", "60.8", "60.76", ""],
  ["UAVid", "54.7", "56.86", "70 val frames (published: test crops); difference reported"],
  ["OpenEarthMap", "42.9", "44.16", "384 of 500 tiles, anchor only"],
  ["DLRSD", "— (no published row)", "37.89", "added benchmark: 17 classes, no catch-all"],
], { y: 1.45, colW: [2.2, 3.4, 2.4, 4.13], fs: 16, rowH: 0.5 });
note(s, "Rule used throughout: a run first reproduces a recorded number; if it does not, the run stops. ConInfer also reproduced (LoveDA 39.79 vs 39.33, Potsdam 50.52 vs 49.99).", { shape: { y: 5.4 }, text: { y: 5.4 } });

// ================================================================ 7 section: calibration
section("Calibration as a unit of measurement");
add("SECTION", "Part 1. Calibration as a unit of measurement", "Per-class thresholds and scales, the law that governs them, and what they recover");

// ================================================================ 8 threshold law formula
s = add("CONTENT", "Where the optimal threshold sits: the threshold law");
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: 1.45, w: 6.0, h: 2.2, fill: { color: HEX.pale }, line: { color: HEX.pale }, rectRadius: 0.1 });
s.addText([
  { text: "IoU-optimal threshold τ* for class c:", options: { bold: true, breakLine: true } },
  { text: "q(τ*) = IoU / (1 + IoU)", options: { fontFace: "Cambria", fontSize: 30, color: HEX.teal, bold: true, breakLine: true } },
  { text: "q(τ) = local precision: the fraction of pixels exactly at the threshold that are correct", options: { fontSize: 14 } },
], { x: MX + 0.25, y: 1.5, w: 5.5, h: 2.1, fontSize: 16, color: C.text1, valign: "middle", isTextBox: true });
body(s, [
  "The IoU form of Lipton et al. (2014); new here is the setting: uncalibrated open-vocabulary scores",
  "Holds on 6 of 7 score caches and on both backbone families (SAM 3, CLIP)",
  "It explains why 12 label-free threshold rules failed: they used average precision, which misses the target by 5.2× to 29.8×",
  "It shows why labels are needed: local precision is a property of the labels",
], { box: { x: 6.95, y: 1.45, w: 5.8, h: 4.3, fontSize: 16 } });
note(s, "Consequence for the paper: a per-class threshold is a per-class calibration, and its price can be measured in labelled tiles.", { shape: { y: 5.95 }, text: { y: 5.95 } });

// ================================================================ 9 figure: threshold law
s = add("CONTENT", "Figure: the law on real data (LoveDA)");
figure(s, "fig13_threshold_law.png", 2760, 860, { x: MX, y: 1.5, w: W - 2 * MX, h: 4.4 });
caption(s, "At the IoU peak (dotted line) the local precision (red) crosses the target IoU/(1+IoU) (green). Water, forest and road; our measurement.", 6.2);

// ================================================================ 10 lever gains chart
s = add("CONTENT", "Calibration gains on five benchmarks");
s.addChart(pres.charts.BAR, [
  { name: "Per-class threshold", labels: ["LoveDA", "Potsdam", "Vaihingen", "UAVid", "DLRSD"], values: [1.36, 0.58, 2.11, 1.02, 1.42] },
  { name: "+ per-class scale", labels: ["LoveDA", "Potsdam", "Vaihingen", "UAVid", "DLRSD"], values: [0.86, 5.36, -0.01, 6.65, 4.55] },
], Object.assign(chartBase("Land-cover mIoU gain over the published rule (200 labelled tiles, fair-evaluation record, draw 0)"), {
  x: MX, y: 1.35, w: 7.6, h: 4.9, barGrouping: "clustered", chartColors: [HEX.teal, HEX.amber], showLegend: true, legendPos: "b",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.00;-0.00", valAxisLabelFormatCode: "0",
}));
body(s, [
  "No weights are trained; 2 numbers per class are fitted",
  "Verified end to end with the evaluation script on 5 datasets",
  "The scale is not class-prior correction: it beats Menon et al.’s logit adjustment by +0.21 to +6.65",
  "Cost: threshold fit ≤ 1 s, scale fit 1–14 min on a CPU",
], { box: { x: 8.5, y: 1.5, w: 4.25, h: 4.6, fontSize: 15 } });

// ================================================================ 11 recovered pixels
s = add("CONTENT", "Discarded pixels: how many come back, how many are right");
const rp = [["Dataset", "Rule", "Discarded (real px)", "Recovered", "Of recovered, correct", "Wrong per right", "Newly discarded"],
  ["LoveDA", "A published", "29.23%", "—", "—", "—", "—"], ["", "C calibrated", "21.12%", "8.50%", "71.9%", "0.39", "0.39%"], ["", "F + student", "13.52%", "18.72%", "90.3%", "0.11", "3.00%"],
  ["Potsdam", "A published", "4.78%", "—", "—", "—", "—"], ["", "C calibrated", "6.34%", "2.05%", "64.5%", "0.55", "3.60%"], ["", "F + student", "1.01%", "4.34%", "78.7%", "0.27", "0.57%"],
  ["Vaihingen", "A published", "7.71%", "—", "—", "—", "—"], ["", "C calibrated", "3.21%", "6.12%", "63.0%", "0.59", "1.63%"], ["", "F + student", "0.81%", "7.26%", "80.0%", "0.25", "0.36%"],
  ["DLRSD", "A published", "6.29%", "—", "—", "—", "—"], ["", "C calibrated", "13.49%", "3.11%", "67.1%", "0.49", "10.31%"], ["", "F + student", "2.46%", "5.52%", "84.3%", "0.19", "1.69%"]];
table(s, rp, { y: 1.3, colW: [1.5, 1.7, 2.05, 1.5, 2.15, 1.6, 1.63], fs: 12, rowH: 0.29 });
note(s, "Lowering LoveDA’s single threshold recovers pixels at only 36.6% correct; the per-class rule recovers at 72–90%. Calibration is a selective decision rule, not a looser one. (First calibration draw, mean of 2 seeds.)", { shape: { y: 5.55, h: 0.95 }, text: { y: 5.55, h: 0.95 } });

// ================================================================ 12 how many labels
s = add("CONTENT", "How many labelled tiles does calibration need?");
const nlab = ["5", "25", "50", "100", "200"];
s.addChart(pres.charts.LINE, [
  { name: "LoveDA", labels: nlab, values: [-2.33, -0.38, -0.05, 0.32, 0.65] },
  { name: "Potsdam", labels: nlab, values: [-1.42, -0.86, -0.35, 0.86, 0.38] },
  { name: "Vaihingen", labels: nlab, values: [0.72, 2.05, 2.05, 2.14, 2.01] },
  { name: "UAVid", labels: nlab, values: [-0.24, 0.96, 1.03, 1.02, 1.02] },
  { name: "DLRSD", labels: nlab, values: [-5.83, -2.46, -0.72, 1.26, 1.81] },
], Object.assign(chartBase("Per-class threshold vs published rule, by number of labelled tiles (land-cover mIoU, mean of 3 draws)"), {
  x: MX, y: 1.35, w: 7.6, h: 4.9, chartColors: [HEX.teal, HEX.amber, HEX.olive, HEX.brick, HEX.plum], lineSize: 2, lineDataSymbolSize: 7,
  showLegend: true, legendPos: "b", valAxisLabelFormatCode: "0", catAxisTitle: "labelled tiles", showCatAxisTitle: true,
  catAxisTitleFontSize: 12, catAxisTitleColor: HEX.muted,
}));
body(s, [
  "Fewer tiles can be used; the label curve is measured, not assumed",
  "Below about 25–50 tiles a refitted threshold can hurt: each class needs enough pixels near its own threshold, and rare classes have few",
  "From about 100 tiles it is positive on all five datasets",
  "This is why every price in the paper carries a label budget, and why the paper reports the curve 5 / 25 / 50 / 100 / 200",
], { box: { x: 8.5, y: 1.5, w: 4.25, h: 4.7, fontSize: 15 } });

// ================================================================ 13 section price list
section("Pricing published progress");
add("SECTION", "Part 2. Pricing published progress in labelled tiles", "One common unit for every method step");

// ================================================================ 14 price definition
s = add("CONTENT", "The price of a method step");
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: 1.45, w: W - 2 * MX, h: 1.6, fill: { color: HEX.pale }, line: { color: HEX.pale }, rectRadius: 0.1 });
s.addText([
  ...fx("price(old → new) = smallest n such that  mIoU_{land}(old + per-class τ fitted on n tiles)  ≥  mIoU_{land}(new, published)", { fontFace: "Cambria", fontSize: 19 }, true),
  { text: "Same evaluation tiles for both methods; ten calibration draws; intervals over draws.", options: { fontSize: 14, color: HEX.muted } },
], { x: MX + 0.3, y: 1.5, w: W - 2 * MX - 0.6, h: 1.5, color: C.text1, valign: "middle", isTextBox: true });
stat(s, MX, 3.35, 3.85, "17 / 22", "published method steps are matched by ≤ 200 labelled tiles");
stat(s, MX + 4.07, 3.35, 3.85, "> 200", "the change of backbone to SAM 3 is not matched on any dataset: a real advance", HEX.olive);
stat(s, MX + 8.14, 3.35, 3.85, "> 200", "three unreported label-free choices also cost more: orthophoto context (Potsdam, Vaihingen), one prompt word (UAVid)", HEX.amber);
note(s, "Reading: most incremental steps are worth about as much as labelling a handful of tiles; the backbone and a few unreported protocol choices are worth far more.", { shape: { y: 5.45 }, text: { y: 5.45 } });

// ================================================================ 15 figure: price list
s = add("CONTENT", "Figure: the price list");
figure(s, "fig_price_list.png", 1720, 2288, { x: MX, y: 1.25, w: 6.3, h: 5.75 });
s.addText([
  { text: "Each row is one published step (older method → newer method) on one dataset.", options: { breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "The dot is the number of labelled tiles at which the older method, calibrated, reaches the newer method’s land-cover mIoU; bars are intervals over draws.", options: { breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Bottom blocks: backbone change and unreported choices, all above 200.", options: {} },
], { x: 7.3, y: 1.6, w: 5.4, h: 4.6, fontSize: 16, color: C.text1, valign: "top", isTextBox: true });

// ================================================================ 16 section audit
section("Audit of hidden evaluation choices");
add("SECTION", "Part 3. Six evaluation choices that papers do not report", "Pre-registered audit: six benchmarks, ten pipelines");

// ================================================================ 17 six choices table
s = add("CONTENT", "What each hidden choice is worth");
table(s, [
  ["Choice", "What we measured", "Effect"],
  ["Threshold", "per-class τ and scale vs the published single τ", "threshold +0.6 to +2.1, scale up to +6.7 land-cover mIoU; selection not reported"],
  ["Vocabulary", "one class word changed, everything else fixed", "UAVid +3.53, Potsdam −2.71 under the same rule; LoveDA “barren” synonyms +4.94"],
  ["Crop / context", "the tile vs the tile inside its real orthophoto window", "Potsdam +4.25, Vaihingen +2.82 (label-free); LoveDA not significant"],
  ["Batch", "ConInfer’s batch size and order", "batch 50 vs 8: +2.8 / +3.2; the sorted order beats all 23 random orders"],
  ["Statistical unit", "tiles vs scenes as the unit of resampling", "design effect 3.2–8.2; 27% of tile-significant steps lose significance"],
  ["Ground sampling distance", "same scenes resampled to coarser resolution (up to 16×)", "SAM 3’s lead over CLIP survives equal calibration at every resolution"],
], { y: 1.4, colW: [2.2, 4.5, 5.43], fs: 15, rowH: 0.68 });

// ================================================================ 18 figure context
s = add("CONTENT", "Figure: context helps, and it can also mislead");
figure(s, "fig_context_qual.png", 1440, 1120, { x: MX, y: 1.25, w: 7.2, h: 5.6 });
s.addText([
  { text: "Top row: giving SAM 3 the real orthophoto around the tile raises the tile’s own mIoU (66.7 → 70.9).", options: { breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Middle and bottom: a grass-rich or tree-rich surround paints that class onto the tile (spillover) for SAM 3, while ConInfer erases it (contrast).", options: { breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "A crop choice is therefore not neutral, and it is not reported.", options: { bold: true } },
], { x: 8.1, y: 1.6, w: 4.65, h: 4.8, fontSize: 16, color: C.text1, valign: "top", isTextBox: true });

// ================================================================ 19 figure vocab
s = add("CONTENT", "Figure: one word moves a dataset more than a method");
figure(s, "fig11_vocab_lever.png", 2619, 749, { x: MX, y: 1.6, w: W - 2 * MX, h: 3.7 });
caption(s, "(a) UAVid: “vegetation” → “low vegetation” moves 56.86 → 60.39 mIoU. (b) The same rule hurts Potsdam. (c) Retyping the word and fitting the per-class scale reach the same point (0.07 apart): they substitute.", 5.6);

// ================================================================ 20 equal calibration
s = add("CONTENT", "Equal calibration: the ranking and the 2026 challengers");
table(s, [
  ["Comparison (land-cover mIoU)", "Gap at published settings", "Gap under equal calibration"],
  ["ProC-SAM3 (2026) vs SegEarth-OV3, LoveDA", "−1.27", "−0.42"],
  ["ProC-SAM3 (2026) vs SegEarth-OV3, Potsdam", "+0.95", "−0.27 (lead absorbed)"],
  ["ConInfer (2026) vs SegEarth-OV, Potsdam", "−0.08", "−1.92"],
  ["ConInfer (2026) vs SegEarth-OV, LoveDA", "+0.95", "−3.41"],
  ["Six CLIP methods: order before vs after calibration", "—", "Kendall τ +0.81 to +1.00 (order survives)"],
], { y: 1.45, colW: [6.4, 2.6, 3.13], fs: 16, rowH: 0.55 });
note(s, "Finding: progress within the CLIP lineage is real, but no 2026 challenger keeps a land-cover lead that is resolved at the scene level once both sides receive the same labels.", { shape: { y: 5.2 }, text: { y: 5.2 } });

// ================================================================ 21 label-free routes
section("Can the labels be avoided?");
s = add("CONTENT", "Avoiding labels: four routes, each closed for a reason");
table(s, [
  ["Route without target labels", "Best result", "Measured reason it fails"],
  ["Hand-made rules from the model’s own scores (12 rules)", "curve error 0.111; ±0.05 needed", "average precision ≠ local precision (5–30× off)"],
  ["Agreement between three models", "LoveDA −3.13, Potsdam −1.46", "models err on the same pixels of the same class"],
  ["Transfer from other regions or datasets", "0 of 8 pairs beat copying", "the shift is in appearance, not class frequency"],
  ["Learned estimator / probe across datasets", "median +0.64 (bar +1.60); probe Z median −0.17", "unlabelled score histograms do not fix a class’s precision curve"],
], { y: 1.45, colW: [4.4, 3.6, 4.13], fs: 15, rowH: 0.65 });
note(s, "26 label-free attempts in total. Several raise SegEarth-OV3 on some datasets (context +4.25, one word +3.53), but none does so on most benchmarks. Hence the paper calls the setting few-label and reports the label curve.", { shape: { y: 4.9, h: 0.95 }, text: { y: 4.9, h: 0.95 } });

// ================================================================ 22 section labels better spent
section("Where should a small label budget go?");
add("SECTION", "Part 4. Where should a small label budget go?", "Thresholds, scales, learned prompts, a trained student, or fusion");

// ================================================================ 23 student chart
s = add("CONTENT", "200 labelled tiles: train a small student and fuse it with SAM 3");
const dsx = ["LoveDA", "Potsdam", "Vaihingen", "UAVid", "DLRSD"];
s.addChart(pres.charts.BAR, [
  { name: "Student alone (SegFormer-B2)", labels: dsx, values: [10.78, 7.12, 5.94, 1.69, 25.57] },
  { name: "Student fused with SAM 3", labels: dsx, values: [11.59, 9.18, 7.80, 4.20, 23.18] },
], Object.assign(chartBase("Gain over calibrated SAM 3 at 200 labelled tiles (land-cover mIoU)"), {
  x: MX, y: 1.35, w: 7.6, h: 4.9, barGrouping: "clustered", chartColors: [HEX.slate, HEX.teal], showLegend: true, legendPos: "b",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.00", valAxisLabelFormatCode: "0",
}));
s.addText([
  { text: "Fusion rule", options: { bold: true, breakLine: true } },
  ...fx("ĉ = argmax_{c} [ log s_{c} + log w_{c} + α · log p_{c} ]", { fontFace: "Cambria", fontSize: 17, color: HEX.teal }, true),
  { text: "p = student probability; α fitted on the same tiles; α = 0 falls back to SAM 3.", options: { fontSize: 13, breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Verified end to end (full mIoU, published → calibrated → fused):", options: { bold: true, breakLine: true } },
  { text: "Potsdam 57.88 → 62.30 → 69.61", options: { breakLine: true } },
  { text: "Vaihingen 60.76 → 62.36 → 72.49", options: { breakLine: true } },
  { text: "LoveDA 47.58 → 48.73 → 60.60", options: {} },
], { x: 8.5, y: 1.45, w: 4.25, h: 4.8, fontSize: 15, color: C.text1, valign: "top", isTextBox: true });
caption(s, "Scene-disjoint labelled tiles where the data allow it; mean of 2 seeds; DLRSD and UAVid from their own student runs.", 6.4);

// ================================================================ 24 learned prompts
s = add("CONTENT", "Learned concept prompts on frozen SAM 3 (Stages A and B)");
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: 1.4, w: 4.6, h: 2.2, fill: { color: HEX.pale }, line: { color: HEX.pale }, rectRadius: 0.1 });
s.addText([
  { text: "Text features of each class word:", options: { bold: true, breakLine: true } },
  ...fx("ℓ′_{q} = ℓ_{q} + δ_{q} + s", { fontFace: "Cambria", fontSize: 26, color: HEX.teal, bold: true }, true),
  { text: "one 32 × 256 correction per class word, plus one shared vector s; SAM 3 frozen; trained with BCE on n labelled tiles; scored through the published pipeline", options: { fontSize: 13 } },
], { x: MX + 0.2, y: 1.45, w: 4.2, h: 2.1, fontSize: 15, color: C.text1, valign: "middle", isTextBox: true });
s.addChart(pres.charts.LINE, [
  { name: "LoveDA", labels: nlab, values: [0.63, 1.25, -0.53, 0.50, 0.46] },
  { name: "Potsdam", labels: nlab, values: [-1.04, -1.51, 0.81, 1.34, 2.46] },
  { name: "Vaihingen", labels: nlab, values: [2.19, 1.94, 2.26, 3.08, 3.03] },
  { name: "UAVid", labels: nlab, values: [1.12, 0.51, 1.26, 1.95, 2.26] },
  { name: "DLRSD", labels: nlab, values: [5.62, 1.47, 2.08, 8.03, 10.00] },
], Object.assign(chartBase("Learned prompts + τ minus threshold + scale, same labelled tiles (land-cover mIoU, 3 draws)"), {
  x: 5.45, y: 1.3, w: 7.3, h: 4.6, chartColors: [HEX.teal, HEX.amber, HEX.olive, HEX.brick, HEX.plum], lineSize: 2, lineDataSymbolSize: 7,
  showLegend: true, legendPos: "b", valAxisLabelFormatCode: "0", catAxisTitle: "labelled tiles", showCatAxisTitle: true,
  catAxisTitleFontSize: 12, catAxisTitleColor: HEX.muted,
}));
body(s, [
  "Beats both calibrations at 25 tiles on 3 of 5 (scene intervals)",
  "Classes never labelled are not harmed (5 of 5)",
  "Does not transfer across datasets with zero labels",
  "Weak on LoveDA (also reported by Heo & Park)",
], { box: { x: MX, y: 3.8, w: 4.6, h: 2.6, fontSize: 14 } });

// ================================================================ 25 stage C
s = add("CONTENT", "Stage C (running): learned prompts vs a trained student");
table(s, [
  ["Draw 0, 25 labelled tiles", "Calibrated SAM 3", "Learned prompts", "Student fusion (published prompts)", "Student fusion (learned prompts)", "Prompts add"],
  ["LoveDA", "49.52", "47.67", "52.88", "52.08", "−0.80"],
  ["Potsdam", "70.49", "69.64", "76.69", "78.26", "+1.57"],
  ["Vaihingen", "73.03", "75.19", "78.62", "79.46", "+0.84"],
  ["UAVid", "64.42", "65.56", "66.54", "68.17", "+1.64"],
  ["DLRSD", "33.45", "35.57", "42.84", "43.78", "+0.94"],
], { y: 1.45, colW: [2.6, 1.9, 1.9, 2.25, 2.25, 1.23], fs: 16, rowH: 0.5 });
note(s, "Ceiling check (fusion weight chosen with hindsight): passed on 4 of 5, so the full run (3 draws, 5 / 25 / 200 tiles, 135 students) continues. Even with 25 tiles, a fused student is the largest single gain.", { shape: { y: 4.65, h: 0.95 }, text: { y: 4.65, h: 0.95 } });

// ================================================================ 26 comparison with latest papers
section("Positioning and contributions");
s = add("CONTENT", "Comparison with recent work");
table(s, [
  ["Work (year)", "What it does", "Gap we address"],
  ["SegEarth-OV3 (2025)", "training-free SAM 3 pipeline for remote sensing", "threshold per dataset, selection not reported → priced and calibrated"],
  ["ProC-SAM3 (GRSL 2026)", "prompt pool on SAM 3", "gain absorbed under equal calibration"],
  ["ConInfer (CVPR Findings 2026)", "context-aware inference", "depends on batch size and order; lead reverses after calibration"],
  ["TMPA (CVPR 2026)", "per-image prompt adaptation", "per-dataset settings in code, selection not reported"],
  ["Lim et al. (IEEE Access 2026)", "context from windows inside the image", "we measure outside-tile context, its cost and its spillover hazard"],
  ["GLA-CLIP, OV-Stitcher (2026)", "keys/values across windows", "we show the gain needs no location-specific context"],
  ["Heo & Park (arXiv 2026)", "few-shot textual inversion on frozen SegEarth-OV3", "no comparison with calibration or a student on the same labels"],
  ["M2C (MICCAI 2026)", "learned concept embedding for SAM 3 (medical)", "binary task; no multi-class decision rule"],
  ["RSKT-Seg (AAAI 2026)", "trained open-vocabulary segmenter", "pricing against SAM 3 prepared (awaiting released weights)"],
], { y: 1.3, colW: [3.0, 4.2, 4.93], fs: 13, rowH: 0.48 });

// ================================================================ 27 never before
s = add("CONTENT", "Experiments not reported in the literature we surveyed");
const nov = [
  ["Price list", "every published step valued in labelled calibration tiles, with intervals"],
  ["Equal-calibration re-ranking", "ten pipelines, five benchmarks, same labels for all"],
  ["Threshold law for open-vocabulary scores", "validated on 7 caches; diagnoses 12 failed label-free rules"],
  ["Scene-level statistics", "design effect of remote-sensing benchmarks; 27% of steps not resolved"],
  ["Hidden choices", "batch order, spillover from surrounding context, vocabulary sensitivity"],
  ["Label-budget comparison", "thresholds vs scales vs learned prompts vs student vs fusion on the same tiles"],
];
nov.forEach((r, i) => {
  const x = MX + (i % 2) * 6.1, y = 1.4 + Math.floor(i / 2) * 1.55;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 5.9, h: 1.35, fill: { color: HEX.pale }, line: { color: HEX.pale }, rectRadius: 0.1 });
  s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: y + 0.38, w: 0.6, h: 0.6, fill: { color: HEX.teal }, line: { color: HEX.teal } });
  s.addText(String(i + 1), { x: x + 0.2, y: y + 0.38, w: 0.6, h: 0.6, fontSize: 18, bold: true, color: "FFFFFF", align: "center", valign: "middle", isTextBox: true, margin: 0 });
  s.addText([{ text: r[0], options: { bold: true, breakLine: true } }, { text: r[1], options: { fontSize: 14 } }],
    { x: x + 1.0, y: y + 0.1, w: 4.75, h: 1.15, fontSize: 16, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
});

// ================================================================ 28 contributions
s = add("CONTENT", "Contributions");
const contrib = [
  ["A common unit for progress", "Method steps are priced in labelled calibration tiles. 17 of 22 published steps cost ≤ 200 tiles (median 5); the SAM 3 backbone does not."],
  ["An audit of six unreported choices", "Threshold, vocabulary, crop, batch, statistical unit and resolution, pre-registered on six benchmarks and ten pipelines, with failed predictions reported."],
  ["A law for the decision step", "The IoU-optimal threshold condition holds for uncalibrated open-vocabulary scores and explains why label-free threshold rules fail."],
  ["Guidance for small label budgets", "Measured label curves for calibration, learned prompts, a student and fusion on the same tiles, plus a released equal-calibration tool."],
];
contrib.forEach((r, i) => {
  const y = 1.35 + i * 1.28;
  s.addShape(pres.shapes.OVAL, { x: MX, y: y + 0.2, w: 0.65, h: 0.65, fill: { color: [HEX.teal, HEX.amber, HEX.olive, HEX.slate][i] }, line: { color: "FFFFFF" } });
  s.addText(String(i + 1), { x: MX, y: y + 0.2, w: 0.65, h: 0.65, fontSize: 20, bold: true, color: "FFFFFF", align: "center", valign: "middle", isTextBox: true, margin: 0 });
  s.addText([{ text: r[0], options: { bold: true, fontSize: 18, breakLine: true } }, { text: r[1], options: { fontSize: 15 } }],
    { x: MX + 0.95, y, w: W - 2 * MX - 0.95, h: 1.1, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
});

// ================================================================ 29 reviews
section("Readiness");
s = add("CONTENT", "October peer reviews and what changed");
table(s, [
  ["Reviewer concern (scores 4 / 3 / 3)", "Change made"],
  ["Novelty limited: thresholds, scaling, overlap-tile exist", "Reframed as an evaluation study; the contribution is the price list and the audit, not the levers"],
  ["Needs ~200 target labels; contradicts “training-free”", "Labels became the unit of measurement; called few-label; label curve 5–200 reported"],
  ["Calibration does not transfer across domains", "Four transfer routes tested; cause measured (appearance shift) and mitigations stated"],
  ["Scale gain inconsistent; when and why?", "Where it acts, the failed size rule, and search-range sensitivity reported"],
  ["Missing logit-adjustment baseline", "Compared with Menon et al.: the scale is not prior correction (+0.21 to +6.65)"],
  ["Cost of the context window not reported", "Cost table: ×1.09–1.10 s per tile, 5.4 → 5.8 GB, one encoder pass"],
  ["Writing fragmented, project jargon", "Rewritten: abstract 249 words, terms defined once, one story per section"],
], { y: 1.4, colW: [5.2, 6.93], fs: 15, rowH: 0.55 });

// ================================================================ 30 status & plan
s = add("CONTENT", "Status and publication plan");
stat(s, MX, 1.4, 3.85, "22 pp", "manuscript compiling, with supplement; every number generated from result files, none typed by hand");
stat(s, MX + 4.07, 1.4, 3.85, "95", "pre-registration documents, each with predictions, bars and reproduction gates", HEX.olive);
stat(s, MX + 8.14, 1.4, 3.85, "1 tool", "equal-calibration protocol released (numpy only)", HEX.amber);
body(s, [
  "Running: Stage C (prompts vs a trained student, ~1.5 days of GPU time)",
  "Next: audit of Heo & Park’s few-shot method on our tiles at equal labels, with their released code",
  "Then: one integrated paper (pricing, audit, label-budget guidance) for a remote-sensing journal, with a shorter workshop version",
  "Decision requested: venue choice and page budget",
], { box: { y: 3.55, h: 2.9, fontSize: 19 } });

// ================================================================ 31 close
section("Closing");
add("TITLE", "Summary", "Published gains are mostly worth a handful of labelled tiles; the backbone and a few unreported evaluation choices are worth more. We measure both, explain the decision step with a law, and show where a small label budget should go.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
