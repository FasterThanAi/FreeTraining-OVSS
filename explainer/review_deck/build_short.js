const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require("/root/.claude/skills/synced/25278625-1509-40c0-953d-c4bac46c2119_a3fc50a8-c9b3-4729-bb93-e7f40c882fd2/pptx/scripts/apply_theme.js");

const DOCS = "/home/user/FreeTraining-OVSS/docs";
const OUT = path.join(__dirname, "OVSS_review_short.pptx");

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
section("Introduction");
let s = add("TITLE", "A Handful of Labelled Tiles: Pricing Method Progress and the Evaluation Choices Behind It in Training-Free Open-Vocabulary Remote-Sensing Segmentation",
  "Priyanshu Kumar  ·  Raj Gautam\nSupervisor: Dr. Shounak Chakraborty  ·  Department of CSE, IIITDM Kurnool  ·  November 2026");

// ================================================================ 2 what the project is about
s = add("CONTENT", "What this project is about");
s.addText([
  { text: "New papers on training-free segmentation of aerial images each report a small gain, usually 1–3 mIoU, “without using labels”.", options: { breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "We asked a simple question: ", options: { bold: true } },
  { text: "how much is each of these gains really worth? We compare every gain with what an older method achieves when we label a few tiles and use them to tune it.", options: {} },
], { x: MX, y: 1.35, w: W - 2 * MX, h: 1.6, fontSize: 18, color: C.text1, valign: "top", isTextBox: true });
stat(s, MX, 3.15, 3.85, "22", "published improvements measured in this way");
stat(s, MX + 4.07, 3.15, 3.85, "5 tiles", "is what half of them are worth: labelling 5 tiles gives the older method the same gain", HEX.amber);
stat(s, MX + 8.14, 3.15, 3.85, "6 + 10", "datasets and methods tested under the same rules", HEX.olive);
note(s, "Before every experiment we wrote down what we expected and what would count as success. Every run first had to reproduce the published numbers, e.g. LoveDA 47.38 against the published 47.4.", { shape: { y: 5.3, h: 0.95 }, text: { y: 5.3, h: 0.95 } });

// ================================================================ 3 how the model decides
section("The problem");
s = add("CONTENT", "How these models label a pixel");
const boxes = [["Aerial tile", HEX.slate], ["SAM 3 or CLIP\n(not trained by us)", HEX.teal], ["One score per class\nfor every pixel", HEX.teal], ["Pick the highest score,\nkeep it if ≥ threshold", HEX.amber], ["Label map", HEX.slate]];
boxes.forEach((b, i) => {
  const x = MX + i * 2.5;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.5, w: 2.1, h: 1.15, fill: { color: b[1] }, line: { color: b[1] }, rectRadius: 0.1 });
  s.addText(b[0], { x, y: 1.5, w: 2.1, h: 1.15, fontSize: 14, bold: true, color: "FFFFFF", align: "center", valign: "middle", isTextBox: true });
  if (i < boxes.length - 1) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.15, y: 1.9, w: 0.32, h: 0.35, fill: { color: HEX.grid }, line: { color: HEX.grid } });
});
s.addText("Class names given as text: building, road, water, …", { x: MX + 2.2, y: 2.75, w: 2.7, h: 0.45, fontSize: 12, color: HEX.muted, align: "center", isTextBox: true });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: 3.4, w: W - 2 * MX, h: 2.3, fill: { color: HEX.pale }, line: { color: HEX.pale }, rectRadius: 0.1 });
s.addText([
  { text: "What papers do: one threshold τ for every class", options: { bold: true, breakLine: true } },
  ...fx("label = argmax_{c} s_{c}   if its score ≥ τ,   otherwise “background”", { fontFace: "Cambria", fontSize: 20 }, true),
  { text: " ", options: { fontSize: 8, breakLine: true } },
  ...fx("What we do: a threshold τ_{c} and a weight w_{c} for each class, set from a few labelled tiles", { bold: true }, true),
  ...fx("label = argmax_{c} w_{c} · s_{c}   if its score ≥ τ_{c},   otherwise “background”", { fontFace: "Cambria", fontSize: 20 }),
], { x: MX + 0.3, y: 3.45, w: W - 2 * MX - 0.6, h: 2.2, fontSize: 16, color: C.text1, valign: "middle", isTextBox: true });
note(s, "The single threshold τ is chosen by hand for each dataset, and no paper explains how. Yet it decides the label of millions of pixels.", { shape: { y: 5.9 }, text: { y: 5.9 } });

// ================================================================ 4 the problem
s = add("CONTENT", "The problem we noticed");
stat(s, MX, 1.4, 3.85, "29.7%", "of real land-cover pixels on LoveDA are thrown away as “background” by the best current model", HEX.brick);
stat(s, MX + 4.07, 1.4, 3.85, "3 : 1", "thrown-away pixels outnumber pixels given a wrong class", HEX.amber);
stat(s, MX + 8.14, 1.4, 3.85, "1.73", "wrong pixels come back for every correct one if you simply lower the threshold", HEX.slate);
body(s, [
  "So the model’s main mistake is not a wrong class: it is staying silent",
  "One threshold cannot suit every class: on LoveDA the best value is 0.17 for water but about 0.6 for agricultural land",
  "Fixing this needs a few labels. Our question: how many, and how does that compare with what new methods gain?",
], { box: { y: 3.5, h: 2.6, fontSize: 18 } });

// ================================================================ 5 threshold law + figure
section("Our measurements");
s = add("CONTENT", "Why setting the threshold needs labels");
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: 1.35, w: 4.6, h: 1.9, fill: { color: HEX.pale }, line: { color: HEX.pale }, rectRadius: 0.1 });
s.addText([
  { text: "Best threshold for a class:", options: { bold: true, breakLine: true } },
  { text: "q(τ*) = IoU / (1 + IoU)", options: { fontFace: "Cambria", fontSize: 26, color: HEX.teal, bold: true, breakLine: true } },
  { text: "q = share of the pixels right at the threshold that are correct", options: { fontSize: 13 } },
], { x: MX + 0.2, y: 1.4, w: 4.2, h: 1.8, fontSize: 15, color: C.text1, valign: "middle", isTextBox: true });
s.addText([
  { text: "We checked this rule on 7 sets of model outputs; it holds on 6 (it is the IoU version of a known result by Lipton et al., 2014).", options: { bullet: true, breakLine: true } },
  { text: "To use it you must know how often the model is right near the threshold, and only labels tell you that.", options: { bullet: true, breakLine: true } },
  { text: "This is why 12 label-free ways of choosing the threshold all failed.", options: { bullet: true } },
], { x: 5.5, y: 1.35, w: 7.25, h: 1.95, fontSize: 15, color: C.text1, valign: "top", paraSpaceAfter: 6, isTextBox: true });
figure(s, "fig13_threshold_law.png", 2760, 860, { x: MX, y: 3.45, w: W - 2 * MX, h: 2.8 });
caption(s, "LoveDA, three classes. The best threshold (dotted line) sits exactly where the red curve crosses the green target.", 6.35);

// ================================================================ 6 gains
s = add("CONTENT", "A small fix gives a clear gain");
s.addChart(pres.charts.BAR, [
  { name: "Per-class threshold", labels: ["LoveDA", "Potsdam", "Vaihingen", "UAVid", "DLRSD"], values: [1.36, 0.58, 2.11, 1.02, 1.42] },
  { name: "+ per-class weight", labels: ["LoveDA", "Potsdam", "Vaihingen", "UAVid", "DLRSD"], values: [0.86, 5.36, -0.01, 6.65, 4.55] },
], Object.assign(chartBase("mIoU gain over the published setting, using 200 labelled tiles"), {
  x: MX, y: 1.35, w: 7.6, h: 4.9, barGrouping: "clustered", chartColors: [HEX.teal, HEX.amber], showLegend: true, legendPos: "b",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.00;-0.00", valAxisLabelFormatCode: "0",
}));
body(s, [
  "Nothing is trained: only two numbers per class are fitted",
  "Fitting takes seconds to minutes on an ordinary CPU",
  "Checked end to end with the full evaluation pipeline on 5 datasets",
  "The per-class weight is not the same as the standard “logit adjustment” correction: it beats it by up to 6.65 mIoU",
], { box: { x: 8.5, y: 1.5, w: 4.25, h: 4.6, fontSize: 15 } });

// ================================================================ 7 recovered pixels
s = add("CONTENT", "Are the pixels we bring back correct?");
table(s, [
  ["Dataset", "Thrown away (published)", "Our per-class rule: thrown away", "…returned pixels correct", "+ small network: thrown away", "…returned pixels correct"],
  ["LoveDA", "29.23%", "21.12%", "71.9%", "13.52%", "90.3%"],
  ["Potsdam", "4.78%", "6.34%", "64.5%", "1.01%", "78.7%"],
  ["Vaihingen", "7.71%", "3.21%", "63.0%", "0.81%", "80.0%"],
  ["DLRSD", "6.29%", "13.49%", "67.1%", "2.46%", "84.3%"],
], { y: 1.45, colW: [1.8, 2.0, 2.3, 2.0, 2.2, 1.83], fs: 16, rowH: 0.6 });
note(s, "If you simply lower LoveDA’s single threshold, only 37% of the pixels that come back are correct. Our per-class rule brings back pixels that are 64–72% correct, and 79–90% with the small network. On Potsdam and DLRSD the per-class rule also throws away more pixels; we report that too.", { shape: { y: 4.9, h: 1.0 }, text: { y: 4.9, h: 1.0 } });

// ================================================================ 8 how many labels
s = add("CONTENT", "How many labelled tiles are enough?");
const nlab = ["5", "25", "50", "100", "200"];
s.addChart(pres.charts.LINE, [
  { name: "LoveDA", labels: nlab, values: [-2.33, -0.38, -0.05, 0.32, 0.65] },
  { name: "Potsdam", labels: nlab, values: [-1.42, -0.86, -0.35, 0.86, 0.38] },
  { name: "Vaihingen", labels: nlab, values: [0.72, 2.05, 2.05, 2.14, 2.01] },
  { name: "UAVid", labels: nlab, values: [-0.24, 0.96, 1.03, 1.02, 1.02] },
  { name: "DLRSD", labels: nlab, values: [-5.83, -2.46, -0.72, 1.26, 1.81] },
], Object.assign(chartBase("Gain from per-class thresholds as the number of labelled tiles grows (mIoU)"), {
  x: MX, y: 1.35, w: 7.6, h: 4.9, chartColors: [HEX.teal, HEX.amber, HEX.olive, HEX.brick, HEX.plum], lineSize: 2, lineDataSymbolSize: 7,
  showLegend: true, legendPos: "b", valAxisLabelFormatCode: "0", catAxisTitle: "labelled tiles", showCatAxisTitle: true,
  catAxisTitleFontSize: 12, catAxisTitleColor: HEX.muted,
}));
body(s, [
  "With only 5 tiles, tuning can make things worse: rare classes have too few labelled pixels to set their threshold",
  "From about 100 tiles it helps on all five datasets",
  "So we never quote one number: we report 5, 25, 50, 100 and 200 tiles",
], { box: { x: 8.5, y: 1.5, w: 4.25, h: 4.6, fontSize: 16 } });

// ================================================================ 9 price
s = add("CONTENT", "Turning every published gain into a number of tiles");
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: 1.35, w: W - 2 * MX, h: 1.5, fill: { color: HEX.pale }, line: { color: HEX.pale }, rectRadius: 0.1 });
s.addText([
  { text: "Example: ", options: { bold: true } },
  { text: "method B beats method A by 2 mIoU. If A, tuned on 5 labelled tiles, also gains 2 mIoU, then B’s improvement is worth 5 labelled tiles. We call this its price.", options: {} },
], { x: MX + 0.3, y: 1.4, w: W - 2 * MX - 0.6, h: 1.4, fontSize: 18, color: C.text1, valign: "middle", isTextBox: true });
stat(s, MX, 3.15, 3.85, "17 of 22", "published improvements are worth fewer than 200 labelled tiles; half are worth 5 or fewer");
stat(s, MX + 4.07, 3.15, 3.85, "> 200", "switching to the SAM 3 model is worth more than 200 tiles on every dataset: a real step forward", HEX.olive);
stat(s, MX + 8.14, 3.15, 3.85, "> 200", "also true for two choices papers don’t report: the area around a tile, and one class word", HEX.amber);
note(s, "In short, most new methods are worth about as much as labelling a handful of tiles. The model change and a few unreported settings matter far more.", { shape: { y: 5.25 }, text: { y: 5.25 } });

// ================================================================ 10 hidden choices
s = add("CONTENT", "Six settings papers don’t report");
table(s, [
  ["Setting", "What we changed", "Effect on mIoU"],
  ["Threshold", "one threshold vs one per class", "up to +2.1 (threshold), up to +6.7 (with weights)"],
  ["Class words", "one word in the class list", "UAVid +3.53 but Potsdam −2.71 with the same rule"],
  ["Area around the tile", "tile alone vs tile inside its real surroundings", "Potsdam +4.25, Vaihingen +2.82, no labels needed"],
  ["Batch size (ConInfer)", "batch of 50 vs batch of 8 images", "+2.8 to +3.2; the image order also matters"],
  ["How significance is tested", "single tiles vs whole scenes", "27% of “significant” improvements stop being significant"],
  ["Image resolution", "same scenes, coarser pixels", "SAM 3 stays ahead of CLIP at every resolution"],
], { y: 1.4, colW: [3.0, 4.3, 4.83], fs: 15, rowH: 0.62 });
note(s, "None of these settings is reported in the papers we compared, yet each one can move results as much as a new method does.", { shape: { y: 5.85 }, text: { y: 5.85 } });

// ================================================================ 11 context figure
s = add("CONTENT", "Example: what the model sees around a tile changes its answer");
figure(s, "fig_context_qual.png", 1440, 1120, { x: MX, y: 1.25, w: 7.2, h: 5.6 });
s.addText([
  { text: "Top row: showing SAM 3 the real area around the tile improves the tile itself (66.7 → 70.9 mIoU).", options: { breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Rows 2–3: if the surroundings are full of grass or trees, SAM 3 starts painting grass or trees onto the tile, while ConInfer removes them.", options: { breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "So how a dataset is cut into tiles is not a neutral choice.", options: { bold: true } },
], { x: 8.1, y: 1.6, w: 4.65, h: 4.8, fontSize: 16, color: C.text1, valign: "top", isTextBox: true });

// ================================================================ 12 equal calibration
s = add("CONTENT", "With the same labels, the newest methods lose their lead");
table(s, [
  ["Comparison", "Gap as published", "Gap when both get the same labels"],
  ["ProC-SAM3 (2026) vs SegEarth-OV3, LoveDA", "−1.27", "−0.42"],
  ["ProC-SAM3 (2026) vs SegEarth-OV3, Potsdam", "+0.95", "−0.27"],
  ["ConInfer (2026) vs SegEarth-OV, Potsdam", "−0.08", "−1.92"],
  ["ConInfer (2026) vs SegEarth-OV, LoveDA", "+0.95", "−3.41"],
  ["Six older CLIP methods: ranking before vs after", "—", "same order (rank correlation 0.81–1.00)"],
], { y: 1.45, colW: [5.6, 2.6, 3.93], fs: 16, rowH: 0.55 });
note(s, "Progress among the older CLIP methods is real: their order does not change. But none of the 2026 methods we tested stays ahead once the older method gets the same few labels.", { shape: { y: 5.2, h: 0.95 }, text: { y: 5.2, h: 0.95 } });

// ================================================================ 13 avoiding labels
s = add("CONTENT", "Can we avoid labels altogether? We tried four ways");
table(s, [
  ["Idea", "Result", "Why it did not work"],
  ["Rules based on the model’s own scores (12 rules)", "not accurate enough", "they measure average correctness, not correctness near the threshold"],
  ["Let three different models vote", "LoveDA −3.13, Potsdam −1.46", "the models make the same mistakes on the same pixels"],
  ["Reuse settings from another region or dataset", "never better than copying them", "images look different between regions"],
  ["Learn the settings from other datasets", "small gains, mostly below target", "unlabelled scores do not reveal how often a class is right"],
], { y: 1.45, colW: [4.3, 3.4, 4.43], fs: 15, rowH: 0.7 });
note(s, "In total we tried 26 label-free ideas. Some help on one dataset (the surrounding area: +4.25 on Potsdam), but none works on most datasets. So we describe our setting honestly as “few-label”.", { shape: { y: 4.9, h: 0.95 }, text: { y: 4.9, h: 0.95 } });

// ================================================================ 14 student
section("Spending a few labels well");
s = add("CONTENT", "A better use of 200 labels: a small network + SAM 3");
const dsx = ["LoveDA", "Potsdam", "Vaihingen", "UAVid", "DLRSD"];
s.addChart(pres.charts.BAR, [
  { name: "Small network alone (SegFormer-B2)", labels: dsx, values: [10.78, 7.12, 5.94, 1.69, 25.57] },
  { name: "Small network combined with SAM 3", labels: dsx, values: [11.59, 9.18, 7.80, 4.20, 23.18] },
], Object.assign(chartBase("Gain over SAM 3 with tuned thresholds, both using 200 labelled tiles (mIoU)"), {
  x: MX, y: 1.35, w: 7.6, h: 4.9, barGrouping: "clustered", chartColors: [HEX.slate, HEX.teal], showLegend: true, legendPos: "b",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.00", valAxisLabelFormatCode: "0",
}));
s.addText([
  { text: "How they are combined", options: { bold: true, breakLine: true } },
  ...fx("label = argmax_{c} [ log s_{c} + log w_{c} + α · log p_{c} ]", { fontFace: "Cambria", fontSize: 16, color: HEX.teal }, true),
  { text: "s = SAM 3 score, p = small network’s probability, α is learned (α = 0 means SAM 3 alone).", options: { fontSize: 13, breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Checked on the full pipeline (mIoU):", options: { bold: true, breakLine: true } },
  { text: "Potsdam 57.9 → 69.6", options: { breakLine: true } },
  { text: "Vaihingen 60.8 → 72.5", options: { breakLine: true } },
  { text: "LoveDA 47.6 → 60.6", options: {} },
], { x: 8.5, y: 1.45, w: 4.25, h: 4.8, fontSize: 15, color: C.text1, valign: "top", isTextBox: true });
caption(s, "With fewer labels the small network alone gets much worse (LoveDA −21 at 25 tiles), but combining it with SAM 3 never hurts.", 6.4);

// ================================================================ 15 learned prompts
s = add("CONTENT", "Teaching SAM 3 better class words from a few labels");
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: 1.4, w: 4.6, h: 2.1, fill: { color: HEX.pale }, line: { color: HEX.pale }, rectRadius: 0.1 });
s.addText([
  { text: "Each class word becomes a learned vector:", options: { bold: true, breakLine: true } },
  ...fx("ℓ′_{q} = ℓ_{q} + δ_{q} + s", { fontFace: "Cambria", fontSize: 26, color: HEX.teal, bold: true }, true),
  { text: "SAM 3 itself stays frozen; only the small correction δ is learned from the labelled tiles", options: { fontSize: 13 } },
], { x: MX + 0.2, y: 1.45, w: 4.2, h: 2.0, fontSize: 15, color: C.text1, valign: "middle", isTextBox: true });
s.addChart(pres.charts.LINE, [
  { name: "LoveDA", labels: nlab, values: [0.63, 1.25, -0.53, 0.50, 0.46] },
  { name: "Potsdam", labels: nlab, values: [-1.04, -1.51, 0.81, 1.34, 2.46] },
  { name: "Vaihingen", labels: nlab, values: [2.19, 1.94, 2.26, 3.08, 3.03] },
  { name: "UAVid", labels: nlab, values: [1.12, 0.51, 1.26, 1.95, 2.26] },
  { name: "DLRSD", labels: nlab, values: [5.62, 1.47, 2.08, 8.03, 10.00] },
], Object.assign(chartBase("Learned class words vs tuned thresholds and weights, same labelled tiles (mIoU)"), {
  x: 5.45, y: 1.3, w: 7.3, h: 4.6, chartColors: [HEX.teal, HEX.amber, HEX.olive, HEX.brick, HEX.plum], lineSize: 2, lineDataSymbolSize: 7,
  showLegend: true, legendPos: "b", valAxisLabelFormatCode: "0", catAxisTitle: "labelled tiles", showCatAxisTitle: true,
  catAxisTitleFontSize: 12, catAxisTitleColor: HEX.muted,
}));
body(s, [
  "Better than tuning on 3 of 5 datasets with 25 tiles",
  "Classes that were never labelled are not harmed",
  "Weak on LoveDA, as a July 2026 paper also found",
  "Running now: the same comparison against the small network (about 1 more day)",
], { box: { x: MX, y: 3.7, w: 4.6, h: 2.7, fontSize: 14 } });

// ================================================================ 16 comparison
s = add("CONTENT", "How our work relates to recent papers");
table(s, [
  ["Paper (year)", "What it does", "What it leaves open, and what we add"],
  ["SegEarth-OV3 (2025)", "SAM 3 for aerial images, no training", "threshold chosen by hand → we measure what it costs and fix it per class"],
  ["ProC-SAM3 (2026)", "better prompts for SAM 3", "its gain disappears once the baseline gets the same labels"],
  ["ConInfer (2026)", "uses context between images", "results depend on batch size and image order"],
  ["TMPA (2026)", "adapts prompts per image", "settings differ per dataset and are not explained"],
  ["Lim et al. (2026)", "context from inside the same image", "we add the real surroundings and show when they mislead"],
  ["Heo & Park (2026)", "learns class words from a few masks on SegEarth-OV3", "no comparison with simple threshold tuning or a small trained network"],
  ["M2C (2026)", "learns SAM 3 class vectors (medical images)", "single class only; no multi-class decision"],
], { y: 1.35, colW: [2.6, 4.4, 5.13], fs: 14, rowH: 0.56 });

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
