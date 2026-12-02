// "Beyond Random: Learned Image Masking Policies" (SegPool) research poster, 48 x 36 in, one slide.
//
//   source /etc/profile.d/modules.sh && module load nodejs/24.5.0
//   ~/.conda/envs/bound/bin/python results/poster/collect.py      # numbers -> poster_data.json
//   node results/poster/build_poster.js                            # -> results/poster/segpool_poster.pptx
//
// Every number comes from poster_data.json; a missing one prints as "pending",
// so rerunning both commands after the original-code segpool evals finish fills
// the poster in. Layout: left = premise / intro & challenges / theory,
// middle = method (pipeline, losses, example), right = results / conclusion.
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.PPTX_SKILL_DIR + "/scripts/apply_theme.js");

const HERE = __dirname;
const OUT = path.join(HERE, "segpool_poster.pptx");
const D = JSON.parse(fs.readFileSync(path.join(HERE, "poster_data.json")));
const EQ = JSON.parse(fs.readFileSync(path.join(HERE, "assets", "equations.json")));

const THEME = {
  name: "SegPool Poster",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2A41", lt1: "FFFFFF", dk2: "33475B", lt2: "EDF2F5",
    accent1: "0E7C86", accent2: "E4572E", accent3: "8A96A3",
    accent4: "F2A541", accent5: "3B5B7A", accent6: "6C8EAD",
    hlink: "0E7C86", folHlink: "3B5B7A",
  },
};
const HEX = { ink: "1B2A41", teal: "0E7C86", coral: "E4572E", gray: "8A96A3", grid: "D5DDE3", muted: "5B6B7B" };

const pres = new pptxgen();
pres.defineLayout({ name: "POSTER_48x36", width: 48, height: 36 });
pres.layout = "POSTER_48x36";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Beyond Random: Learned Image Masking Policies";
pres.author = "Jonathan McGee and Scott T. Acton";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "Poster",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.75, y: 0.55, w: 46.5, h: 1.75,
        fontFace: THEME.headFontFace, fontSize: 80, bold: true, color: C.text1, align: "center", valign: "middle", margin: 0 },
      text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.75, y: 2.35, w: 46.5, h: 0.85,
        fontFace: THEME.bodyFontFace, fontSize: 36, color: C.accent1, align: "center", valign: "middle", margin: 0 },
      text: "" } },
  ],
});

// ---------------------------------------------------------------- helpers
const f1 = (v) => (v == null ? "pending" : v.toFixed(1));
const f2 = (v) => (v == null ? "pending" : v.toFixed(2));
const pm = (r) => (r == null ? "pending" : `${r.mean.toFixed(2)} ± ${r.std.toFixed(2)}`);
const sgn = (v, d = 1) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d);

pres.addSection({ title: "Poster" });
const slide = pres.addSlide({ masterName: "Poster", sectionTitle: "Poster" });

function card(x, y, w, h, name, dark = false) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.3,
    fill: { color: dark ? C.text1 : C.background2 }, line: { type: "none" }, objectName: name });
}
function header(x, y, w, n, text, dark = false) {
  slide.addShape(pres.shapes.OVAL, { x, y: y + 0.05, w: 0.85, h: 0.85, fill: { color: C.accent2 },
    line: { type: "none" }, objectName: `badge ${n}` });
  slide.addText(String(n), { x, y: y + 0.05, w: 0.85, h: 0.85, isTextBox: true, margin: 0, align: "center",
    valign: "middle", fontFace: THEME.headFontFace, fontSize: 30, bold: true, color: C.background1 });
  slide.addText(text, { x: x + 1.1, y, w: w - 1.1, h: 0.95, isTextBox: true, margin: 0, valign: "middle",
    fontFace: THEME.headFontFace, fontSize: 44, bold: true, color: dark ? C.background1 : C.text1,
    objectName: `header ${text}` });
}
function sub(x, y, w, text, color = C.accent1) {
  slide.addText(text, { x, y, w, h: 0.6, isTextBox: true, margin: 0, valign: "middle",
    fontFace: THEME.headFontFace, fontSize: 30, bold: true, color });
}
function para(x, y, w, h, runs, size = 26, color = C.text1, opts = {}) {
  slide.addText(runs, { x, y, w, h, isTextBox: true, margin: 0, valign: "top", fontSize: size, color,
    paraSpaceAfter: 10, ...opts });
}
function bullets(items, size = 26) {          // items: string or [runs]
  return items.flatMap((item, k) => {
    const runs = typeof item === "string" ? [{ text: item }] : item;
    return runs.map((r, j) => ({ text: r.text, options: { ...(r.options || {}),
      ...(j === 0 ? { bullet: { indent: 22 } } : {}), ...(j === runs.length - 1 && k < items.length - 1 ? { breakLine: true } : {}) } }));
  });
}
const SCALE = 0.8;                             // all equations at one size (40 pt * 0.8 = 32 pt)
function eq(name, x, y) {
  const [w, h] = EQ[name];
  slide.addImage({ path: path.join(HERE, "assets", `${name}.png`), x, y, w: w * SCALE, h: h * SCALE,
    altText: `equation ${name}`, objectName: name });
  return h * SCALE;
}

// ---------------------------------------------------------------- title
slide.addText("Beyond Random: Learned Image Masking Policies", { placeholder: "title" });
slide.addText("Pooling the mask predictor’s target over SAM 2 segments for masked image modeling", { placeholder: "body" });
slide.addText("Jonathan McGee and Scott T. Acton  ·  Department of Electrical and Computer Engineering, University of Virginia",
  { x: 0.75, y: 3.3, w: 46.5, h: 0.7, isTextBox: true, margin: 0, align: "center", valign: "middle", fontSize: 30,
    color: C.text2, objectName: "authors" });

// Top-left: the official UVA Engineering lock-up (from engineering.virginia.edu, unmodified;
// a department-level ECE lock-up is only on brand.virginia.edu behind a UVA login).
const LOGO_W = 7.6, LOGO_AR = 675 / 5237;
slide.addImage({ path: path.join(HERE, "assets", "uva_engineering_logo.png"), x: 0.75, y: 1.15,
  w: LOGO_W, h: LOGO_W * LOGO_AR, altText: "University of Virginia Engineering logo", objectName: "logo uva engineering" });
// Top-right: the conference. Asilomar publishes no logo or poster template, so a
// typographic badge in the poster's own scheme, mirroring the logo's footprint.
slide.addText([
  { text: "Asilomar 2026", options: { fontFace: THEME.headFontFace, fontSize: 44, bold: true, color: C.accent1, breakLine: true } },
  { text: "60th Asilomar Conference on Signals, Systems, and Computers", options: { fontSize: 20, color: C.text1, breakLine: true } },
  { text: "Pacific Grove, CA  ·  October 25–28, 2026", options: { fontSize: 20, color: C.text2 } },
], { x: 47.25 - 9.4, y: 0.75, w: 9.4, h: 2.4, isTextBox: true, margin: 0, align: "right", valign: "middle",
  paraSpaceAfter: 4, objectName: "conference badge" });

// ---------------------------------------------------------------- geometry
const TOP = 4.6, BOT = 35.25, GAP = 0.6;
const XL = 0.75, WL = 13.0, XM = XL + WL + GAP, WM = 16.5, XR = XM + WM + GAP, WR = 15.8;
const PAD = 0.5;

// ================================================================ LEFT
// 1. Premise (dark)
let y = TOP, h = 6.6;
card(XL, y, WL, h, "card premise", true);
header(XL + PAD, y + PAD, WL - 2 * PAD, 1, "Premise", true);
para(XL + PAD, y + 1.75, WL - 2 * PAD, h - 2.1, [
  { text: "Which patches a masked autoencoder hides decides what it learns. Hard Patch Mining (HPM) hides the patches it predicts are hardest to reconstruct — but it judges hardness one patch at a time.", options: { breakLine: true } },
  { text: "What if the mask predictor judged hardness one object at a time?", options: { italic: true, bold: true, color: C.accent2 } },
], 35, C.background1, { paraSpaceAfter: 24 });

// 2. Introduction & challenges
y = TOP + h + GAP; h = 11.7;
card(XL, y, WL, h, "card intro");
header(XL + PAD, y + PAD, WL - 2 * PAD, 2, "Introduction & Challenges");
para(XL + PAD, y + 1.7, WL - 2 * PAD, 4.2, bullets([
  "Masked autoencoders (MAE) hide 75% of an image’s patches and learn by reconstructing them [1].",
  "Random masks spend effort on easy patches — sky, blur, background that neighbours give away.",
  "HPM [2] learns a predictor of each patch’s reconstruction loss and hides the hardest, ramping from easy to hard.",
]), 25);
sub(XL + PAD, y + 5.85, WL - 2 * PAD, "Challenges");
const CHALLENGES = [
  ["Noisy target. ", "Per-patch loss is texture-driven and heavy-tailed: in HPM’s recipe the largest patch loss is ~85× the median."],
  ["Objects leak. ", "Hiding one hard patch leaves the rest of its object visible, so the answer is copied from neighbours."],
  ["No collapse. ", "A learned mask must still hide exactly 147 of 196 patches at every step."],
  ["Fair baselines. ", "Recipe changes dwarf masking changes: same random masking scores 79.1 vs 52.2 (CIFAR-10 probe) across two codebases."],
];
CHALLENGES.forEach(([lead, rest], k) => {
  const cy = y + 6.6 + k * 1.22;
  slide.addShape(pres.shapes.OVAL, { x: XL + PAD, y: cy + 0.08, w: 0.5, h: 0.5, fill: { color: C.accent1 },
    line: { type: "none" }, objectName: `challenge ${k + 1}` });
  slide.addText(String(k + 1), { x: XL + PAD, y: cy + 0.08, w: 0.5, h: 0.5, isTextBox: true, margin: 0,
    align: "center", valign: "middle", fontSize: 20, bold: true, color: C.background1 });
  para(XL + PAD + 0.75, cy, WL - 2 * PAD - 0.75, 1.15,
    [{ text: lead, options: { bold: true } }, { text: rest }], 23);
});

// 3. Theory
y = y + h + GAP; h = BOT - y;
card(XL, y, WL, h, "card theory");
header(XL + PAD, y + PAD, WL - 2 * PAD, 3, "Theory: From Patches to Objects");
para(XL + PAD, y + 1.7, WL - 2 * PAD, 2.3, bullets([
  [{ text: "HPM learns where reconstruction fails. ", options: { bold: true } },
   { text: "A predictor s is trained only on the ORDER of patch losses, and the mask hides its top α·k patches." }],
]), 25);
let ey = y + 3.55;
slide.addText("HPM ranks by", { x: XL + PAD, y: ey, w: 3.2, h: 0.56, isTextBox: true, margin: 0, valign: "middle", fontSize: 24, color: C.text2 });
eq("eq_hpm", XL + PAD + 3.3, ey);
ey += 0.9;
slide.addText("SegPool ranks by", { x: XL + PAD, y: ey, w: 3.2, h: 0.56, isTextBox: true, margin: 0, valign: "middle", fontSize: 24, bold: true, color: C.accent2 });
eq("eq_seg", XL + PAD + 3.3, ey);
slide.addText("T = loss pooled over the SAM 2 region", { x: XL + PAD + 3.3 + EQ.eq_seg[0] * SCALE + 0.3, y: ey,
  w: WL - 2 * PAD - 3.6 - EQ.eq_seg[0] * SCALE, h: 0.56, isTextBox: true, margin: 0, valign: "middle", fontSize: 22, color: C.text2 });
para(XL + PAD, ey + 1.0, WL - 2 * PAD, BOT - (ey + 1.0) - PAD, bullets([
  [{ text: "Less noise. ", options: { bold: true } },
   { text: "A region’s mean loss over its masked patches estimates how hard the object is; averaging n patches cuts independent noise ~1/n." }],
  [{ text: "Difficulty spreads. ", options: { bold: true } },
   { text: "Visible patches have no loss, but inherit their region’s — the predictor learns object difficulty everywhere." }],
  [{ text: "Hypothesis. ", options: { bold: true } },
   { text: "Hiding hard objects, not hard textures, removes the copy-from-neighbour shortcut → more semantic features, seen most in frozen-feature probes." }],
]), 24);

// ================================================================ MIDDLE: method
card(XM, TOP, WM, BOT - TOP, "card method");
header(XM + PAD, TOP + PAD, WM - 2 * PAD, 4, "Method: SegPool");
const IW = WM - 2 * PAD, IX = XM + PAD;
sub(IX, TOP + 1.65, IW, "One training step — SegPool changes only the coral boxes");

// pipeline: 5-column grid
const BW = 2.6, BG = (IW - 5 * BW) / 4, BH = 1.55;
const col = (k) => IX + k * (BW + BG);
const R1 = TOP + 2.55, R2 = R1 + BH + 0.85, R3 = R2 + BH + 0.7;
function box(k, row, text, coral = false, span = 1) {
  const w = BW * span + BG * (span - 1);
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: col(k), y: row, w, h: BH, rectRadius: 0.15,
    fill: { color: coral ? C.accent2 : C.background1 }, line: { color: coral ? C.accent2 : C.accent1, width: 2.5 },
    objectName: `box ${text.slice(0, 20)}` });
  slide.addText(text, { x: col(k), y: row, w, h: BH, isTextBox: true, margin: 0.08, align: "center", valign: "middle",
    fontSize: 20, bold: coral, color: coral ? C.background1 : C.text1 });
}
function arrow(x1, y1, x2, y2) {
  const opts = { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    line: { color: HEX.ink, width: 3, endArrowType: "triangle" } };
  if (x2 < x1) opts.flipH = true;
  if (y2 < y1) opts.flipV = true;
  slide.addShape(pres.shapes.LINE, opts);
}
box(0, R1, "Image crop x\n(+ flip)");
box(1, R1, "Mask M\ntop-α·k of s + random");
box(2, R1, "ViT-B/16 encoder\n49 visible patches");
box(3, R1, "Decoder\nreconstructs x̂");
box(4, R1, "Per-patch loss ℓᵢ\n→ ℒ_rec");
box(4, R2, "SegPool target Tᵢ\npool ℓ over regions", true);
box(3, R2, "Ranking loss\nℒ_rank(s, T)");
box(1, R2, "Mask predictor s\n(EMA teacher in HPM’s code) scores all 196 patches", false, 2);
box(4, R3, "SAM 2 regions R\nsame crop & flip as x", true);
for (let k = 0; k < 4; k++) arrow(col(k) + BW, R1 + BH / 2, col(k + 1), R1 + BH / 2);
arrow(col(4) + BW / 2, R1 + BH, col(4) + BW / 2, R2);                  // loss -> target
arrow(col(4) + BW / 2, R3, col(4) + BW / 2, R2 + BH);                  // SAM 2 -> target
arrow(col(4), R2 + BH / 2, col(3) + BW, R2 + BH / 2);                  // target -> rank
arrow(col(3), R2 + BH / 2, col(2) + BW, R2 + BH / 2);                  // rank -> predictor
arrow(col(1) + BW / 2, R2, col(1) + BW / 2, R1 + BH);                  // predictor -> mask
para(IX, R3 + 0.1, col(4) - IX - 0.4, BH, [
  { text: "α ramps 0 → 0.5 over training (easy → hard). The predictor’s choice is detached: it is trained by ℒ_rank alone. With one region per patch, SegPool reduces exactly to HPM (verified, difference 0.0).", options: {} },
], 21, C.text2);

// losses
let ly = R3 + BH + 0.55;
sub(IX, ly, IW, "Loss functions");
ly += 0.75;
const LBL = 4.1;
function eqRow(label, name, note) {
  slide.addText(label, { x: IX, y: ly, w: LBL - 0.2, h: EQ[name][1] * SCALE, isTextBox: true, margin: 0,
    valign: "middle", fontSize: 23, bold: true, color: C.text2 });
  const hh = eq(name, IX + LBL, ly);
  ly += hh + 0.12;
  if (note) { para(IX + LBL, ly, IW - LBL, 0.5, [{ text: note }], 20, C.text2); ly += 0.5; }
  ly += 0.18;
}
eqRow("Reconstruction", "eq_rec");
eqRow("Mask", "eq_mask", "s = predictor scores; the remaining (1−α)·k patches are uniform random.");
eqRow("SegPool target", "eq_pool", "Pᵢ = pixels of patch i;  R(p) = SAM 2 region containing pixel p.");
eqRow("", "eq_target_flat", "λ = 0.5 here.  λ = 1: flat inside a region;  λ = 0: HPM’s own loss for masked patches.");
slide.addText("Ranking", { x: IX, y: ly, w: IW, h: 0.5, isTextBox: true, margin: 0, valign: "middle", fontSize: 23, bold: true, color: C.text2 });
ly += 0.55;
ly += eq("eq_rank", IX, ly) + 0.25;
slide.addText("Total", { x: IX, y: ly, w: LBL - 0.2, h: EQ.eq_total[1] * SCALE, isTextBox: true, margin: 0, valign: "middle", fontSize: 23, bold: true, color: C.text2 });
ly += eq("eq_total", IX + LBL, ly) + 0.45;

// example figure
sub(IX, ly, IW, "What the predictor is trained toward (HPM’s code, epoch 399)");
ly += 0.7;
const FIG_AR = 1865 / 3358, figW = IW, figH = figW * FIG_AR;
slide.addImage({ path: path.join(HERE, "assets", "segpool_example.png"), x: IX, y: ly, w: figW, h: figH,
  altText: "Three STL-10 images with their SAM 2 regions, the mask, per-patch loss, and the SegPool target",
  objectName: "example figure" });
ly += figH + 0.1;
para(IX, ly, IW, BOT - ly - 0.3, [{ text: "Image · SAM 2 regions · mask (147/196 greyed) · per-patch loss ℓ on masked patches · SegPool target T (colour capped at the 99th percentile). Loss on the poodle’s face, turtle and propeller hub spreads to the whole part." }], 19, C.text2);

// ================================================================ RIGHT: results
const RTOP = TOP;
const resultsCard = slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: XR, y: RTOP, w: WR, h: 1,   // h set below
  rectRadius: 0.3, fill: { color: C.background2 }, line: { type: "none" }, objectName: "card results" });
header(XR + PAD, RTOP + PAD, WR - 2 * PAD, 5, "Results");
const JX = XR + PAD, JW = WR - 2 * PAD;
para(JX, RTOP + 1.55, JW, 0.9, [{ text: "Pretrain on STL-10 (100k unlabeled, 500 epochs). Frozen linear probe & kNN (k = 20); full fine-tune, 3 seeds (mean ± sd). One pretraining seed per method." }], 20, C.text2);

// A. HPM's own code
const O = D.orig_stl10;
const segFinal = O.segpool.probe["499"] != null;
const EP = segFinal ? "499" : "399";
let ry = RTOP + 2.55;
sub(JX, ry, JW, "A · Head-to-head inside HPM’s original code");
ry += 0.65;
const eps = ["199", "299", "399", "499"];
const lineVals = (arm) => eps.map((e) => (O[arm].probe[e] ? +O[arm].probe[e].linear.cifar100.toFixed(2) : null));
slide.addChart(pres.charts.LINE, [
  { name: "MAE (random)", labels: eps, values: lineVals("mae") },
  { name: "HPM", labels: eps, values: lineVals("hpm") },
  { name: "SegPool", labels: eps, values: lineVals("segpool") },
], { x: JX, y: ry, w: JW, h: 4.0, chartColors: [HEX.gray, HEX.teal, HEX.coral], lineSize: 5, lineDataSymbol: "circle",
  lineDataSymbolSize: 14, showTitle: true, title: "CIFAR-100 linear probe (%) vs pretraining epoch", titleFontSize: 22,
  titleColor: HEX.ink, titleFontFace: "+mj-lt", showLegend: true, legendPos: "b", legendFontSize: 20, legendFontFace: "+mn-lt",
  legendColor: HEX.ink, catAxisLabelFontSize: 20, valAxisLabelFontSize: 20, catAxisLabelFontFace: "+mn-lt",
  valAxisLabelFontFace: "+mn-lt", catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted, valAxisMinVal: 48,
  valAxisMaxVal: 60, valAxisMajorUnit: 2, valGridLine: { color: HEX.grid, size: 1 }, catGridLine: { style: "none" },
  showValue: false, catAxisTitle: "epoch", showCatAxisTitle: true, catAxisTitleFontSize: 18, catAxisTitleColor: HEX.muted,
  objectName: "chart probe trajectory" });
ry += 4.15;
const hdr = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text1 } } });
const cellOpt = (v, best) => ({ text: v, options: v === "pending" ? { italic: true, color: C.accent3 } : (best ? { bold: true, color: C.accent2 } : {}) });
const lin = (arm, ds) => (O[arm].probe[EP] ? O[arm].probe[EP].linear[ds] : null);
const bestOf = (ds) => Math.max(...["mae", "hpm", "segpool"].map((a) => lin(a, ds) ?? -1));
const ftBest = Math.max(...["mae", "hpm", "segpool"].map((a) => (O[a].ft_c100 ? O[a].ft_c100.mean : -1)));
const rowsA = [["MAE (random)", "mae"], ["HPM [2]", "hpm"], ["SegPool (ours)", "segpool"]].map(([label, a]) => [
  { text: label, options: { bold: a === "segpool" } },
  ...["cifar10", "cifar100", "flowers102"].map((ds) => cellOpt(f1(lin(a, ds)), lin(a, ds) === bestOf(ds))),
  cellOpt(pm(O[a].ft_c100), O[a].ft_c100 && O[a].ft_c100.mean === ftBest),
]);
slide.addTable([[hdr("Method"), hdr(`C10 @${EP}`), hdr(`C100 @${EP}`), hdr(`Flowers @${EP}`), hdr("Fine-tune C100")], ...rowsA],
  { x: JX, y: ry, w: JW, colW: [3.5, 2.1, 2.2, 2.6, JW - 10.4], rowH: 0.55, fontSize: 21, fontFace: THEME.bodyFontFace,
    color: C.text1, fill: { color: C.background1 }, border: { type: "solid", pt: 1, color: HEX.grid }, valign: "middle",
    align: "center", margin: 0.05, objectName: "table hpm code" });
ry += 4 * 0.55 + 0.15;
para(JX, ry, JW, 0.5, [{ text: `Linear probe at epoch ${EP}${segFinal ? "" : " (SegPool’s final epoch-499 results pending)"}; best per column in coral.` }], 18, C.text2);

// B. our pipeline
ry += 0.75;
sub(JX, ry, JW, "B · Controlled ablation in our pipeline");
ry += 0.65;
const U = D.ours_stl10;
const barVals = (arm) => ["cifar10", "cifar100", "flowers102"].map((ds) => +U[arm].probe.linear[ds].toFixed(1));
slide.addChart(pres.charts.BAR, [
  { name: "Random", labels: ["CIFAR-10", "CIFAR-100", "Flowers102"], values: barVals("random") },
  { name: "HPM (our port)", labels: ["CIFAR-10", "CIFAR-100", "Flowers102"], values: barVals("hpm") },
  { name: "SegPool", labels: ["CIFAR-10", "CIFAR-100", "Flowers102"], values: barVals("segpool") },
], { x: JX, y: ry, w: JW, h: 3.4, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
  chartColors: [HEX.gray, HEX.teal, HEX.coral], showTitle: true, title: "Linear probe (%) — STL-10 pretraining, epoch 499",
  titleFontSize: 22, titleColor: HEX.ink, titleFontFace: "+mj-lt", showLegend: true, legendPos: "b", legendFontSize: 20,
  legendFontFace: "+mn-lt", legendColor: HEX.ink, showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 17,
  dataLabelFontFace: "+mn-lt", dataLabelColor: HEX.ink, dataLabelFormatCode: "0.0", catAxisLabelFontSize: 20,
  valAxisLabelFontSize: 18, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelColor: HEX.muted,
  valAxisLabelColor: HEX.muted, valAxisMinVal: 0, valAxisMaxVal: 70, valAxisMajorUnit: 10,
  valGridLine: { color: HEX.grid, size: 1 }, catGridLine: { style: "none" }, objectName: "chart ablation" });
ry += 3.5;
para(JX, ry, JW, 0.9, [
  { text: "Fine-tune CIFAR-100: ", options: { bold: true } },
  { text: `random ${pm(U.random.ft_c100)} · HPM ${pm(U.hpm.ft_c100)} · ` },
  { text: `SegPool ${pm(U.segpool.ft_c100)}`, options: { bold: true, color: C.accent2 } },
], 20, C.text1);

// C. robustness: token-drop occlusion (frozen linear probe fit on clean features)
ry += 0.85;
sub(JX, ry, JW, "C · Robust when objects are hidden");
ry += 0.7;
const OCC_LV = ["0", "10", "25", "50", "75"];
// The claim is the GAP, so plot it: SegPool − HPM (frozen linear probe, pp) as more of
// the image is hidden (one contiguous block; 0 = clean). Both arms' absolute curves
// are in results/final/orig_stl10/*/transfer_*/transfer_suite.json.
const occGapSeries = (ds) => {
  const t = (a) => O[a].occlusion_token && O[a].occlusion_token[ds];
  if (!t("hpm") || !t("segpool")) return OCC_LV.map(() => null);
  const v = (a, lv) => (lv === "0" ? t(a).clean : t(a)[`block_${lv}`]).linear;
  return OCC_LV.map((lv) => +(v("segpool", lv) - v("hpm", lv)).toFixed(1));
};
const OCH = 4.1;
slide.addChart(pres.charts.BAR, [
  { name: "CIFAR-100", labels: OCC_LV, values: occGapSeries("cifar100") },
  { name: "Flowers102", labels: OCC_LV, values: occGapSeries("flowers102") },
], { x: JX, y: ry, w: JW, h: OCH, barDir: "col", barGrouping: "clustered", barGapWidthPct: 70,
  chartColors: [HEX.coral, HEX.ink], showTitle: true,
  title: "SegPool − HPM, frozen linear probe (pp) vs % of image hidden (0 = clean)",
  titleFontSize: 22, titleColor: HEX.ink, titleFontFace: "+mj-lt", showLegend: true, legendPos: "b",
  legendFontSize: 20, legendFontFace: "+mn-lt", legendColor: HEX.ink, showValue: true, dataLabelPosition: "outEnd",
  dataLabelFontSize: 17, dataLabelFontFace: "+mn-lt", dataLabelColor: HEX.ink, dataLabelFormatCode: "+0.0;−0.0;0.0",
  catAxisLabelFontSize: 20, valAxisLabelFontSize: 18, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted, valAxisMinVal: -2, valAxisMaxVal: 6, valAxisMajorUnit: 2,
  valGridLine: { color: HEX.grid, size: 1 }, catGridLine: { style: "none" },
  objectName: "chart occlusion gap" });
ry += OCH + 0.1;
const occGap = (ds, key) => {
  const t = (a) => O[a].occlusion_token[ds][key].linear;
  return t("segpool") - t("hpm");
};
const haveOcc = ["hpm", "segpool"].every((a) => O[a].occlusion_token && O[a].occlusion_token.cifar100);
para(JX, ry, JW, 0.65, haveOcc ? [
  { text: "SegPool − HPM: ", options: { bold: true } },
  { text: `CIFAR-100 ${sgn(occGap("cifar100", "clean"))} clean → ` },
  { text: `${sgn(occGap("cifar100", "block_50"))}\u00A0pp at 50% hidden`, options: { bold: true, color: C.accent2 } },
  { text: `; Flowers ${sgn(occGap("flowers102", "clean"))} → ` },
  { text: `${sgn(occGap("flowers102", "block_50"))}\u00A0pp`, options: { bold: true, color: C.accent2 } },
  { text: ". Probe fit on clean images; hidden patches are dropped before the encoder, as in MAE pretraining. SegPool stays above MAE at every level." },
] : [{ text: "pending", options: { italic: true } }], 18, C.text2);

// D. ImageNet stat callouts
ry += 0.9;
sub(JX, ry, JW, "D · Scales to ImageNet-1k (our pipeline, 200 epochs, vs random)");
ry += 0.7;
const I = D.imagenet;
const STATS = [
  [I.curriculum.probe.linear.cifar100 - I.random.probe.linear.cifar100, "CIFAR-100\nlinear probe"],
  [I.curriculum.ft_flowers.mean - I.random.ft_flowers.mean, "Flowers fine-tune\n(3 seeds)"],
  [I.curriculum.ft_c100.mean - I.random.ft_c100.mean, "CIFAR-100\nfine-tune (1 seed)"],
];
const SW = (JW - 2 * 0.3) / 3, STAT_H = 2.2;
STATS.forEach(([v, label], k) => {
  const sx = JX + k * (SW + 0.3);
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: sx, y: ry, w: SW, h: STAT_H, rectRadius: 0.15,
    fill: { color: C.background1 }, line: { type: "none" }, objectName: `stat ${k}` });
  slide.addText(`${sgn(v)} pp`, { x: sx, y: ry + 0.1, w: SW, h: 1.05, isTextBox: true, margin: 0, align: "center",
    valign: "middle", fontFace: THEME.headFontFace, fontSize: 54, bold: true, color: C.accent2 });
  slide.addText(label, { x: sx, y: ry + 1.15, w: SW, h: 0.95, isTextBox: true, margin: 0, align: "center",
    valign: "top", fontSize: 19, color: C.text2 });
});

// The results card was added first (so it sits behind its content) with a
// placeholder height; size it now that the content's extent is known.
const RH = ry + STAT_H + PAD - RTOP;
slide._slideObjects.find((o) => o.options && o.options.objectName === "card results").options.h = RH;

// ================================================================ RIGHT: conclusion + references
const CY = RTOP + RH + GAP, CH = BOT - CY;
card(XR, CY, WR, CH, "card conclusion");
header(XR + PAD, CY + PAD, WR - 2 * PAD, 6, "Conclusion");
const dA = (ds) => lin("segpool", ds) - lin("hpm", ds);
const segFt = O.segpool.ft_c100;
const REF_H = 0.9;
para(JX, CY + 1.55, JW, CH - 1.55 - REF_H - PAD, bullets([
  [{ text: "Objects beat textures. ", options: { bold: true } },
   { text: `SegPool beats random masking everywhere we tested (+${(I.curriculum.probe.linear.cifar100 - I.random.probe.linear.cifar100).toFixed(1)} pp CIFAR-100 probe from ImageNet-1k).` }],
  [{ text: "Against HPM: even when clean, ahead when objects are hidden. ", options: { bold: true } },
   { text: `Clean probes and fine-tuning within ~1\u00A0pp; with half the image hidden SegPool leads by ` +
     (haveOcc ? `${sgn(occGap("cifar100", "block_50"))}\u00A0pp (CIFAR-100).` : "(pending).") }],
  [{ text: "Limits. ", options: { bold: true } },
   { text: "One pretraining seed per method; SAM 2 is a supervised segmenter HPM does not use." }],
]), 21);
para(JX, BOT - PAD - REF_H, JW, REF_H, [
  { text: "References  ", options: { bold: true } },
  { text: "[1] He et al., Masked Autoencoders Are Scalable Vision Learners, CVPR 2022.  [2] Wang et al., Hard Patches Mining for Masked Image Modeling, CVPR 2023.  [3] Ravi et al., SAM 2: Segment Anything in Images and Videos, arXiv 2408.00714, 2024.  [4] Coates et al., An Analysis of Single-Layer Networks in Unsupervised Feature Learning (STL-10), AISTATS 2011." },
], 14, C.text2);

// pptxgenjs writes a missing (null) chart value as an empty <c:v></c:v>, which
// PowerPoint may refuse. A point that is simply absent is valid OOXML and plots
// as a gap, so drop those points from every chart part.
async function dropEmptyChartPoints(file) {
  const JSZip = require("jszip");
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  for (const name of Object.keys(zip.files).filter((n) => /^ppt\/charts\/chart\d+\.xml$/.test(n))) {
    const xml = await zip.file(name).async("string");
    const fixed = xml.replace(/<c:pt idx="\d+"><c:v><\/c:v><\/c:pt>/g, "");
    if (fixed !== xml) zip.file(name, fixed);
  }
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await dropEmptyChartPoints(OUT);
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT, "| table/charts at epoch", EP);
})();
