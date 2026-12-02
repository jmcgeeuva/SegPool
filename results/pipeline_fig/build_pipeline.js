// SegPool pipeline figure as an editable PowerPoint slide (layout from the authors' sketch, 2026-12-01).
//   node results/pipeline_fig/build_pipeline.js   -> results/pipeline_fig/segpool_pipeline.pptx
// Panels are crops of results/poster/assets/segpool_example.png (make_crops.py).
// Coordinates are in the sketch's pixels (1305 x 463) and scaled to inches by P().
// 2026-12-01: bottom row reordered to match the code (engine_pretrain.py / segpool_hpm.py):
//   per-patch loss l (masked only) -> SegPool pooling over SAM 2 regions -> target T -> L_rank(s, T) -> predictor.
const path = require("path");
const pptxgen = require(path.join(__dirname, "..", "poster", "node_modules", "pptxgenjs"));
const A = (n) => path.join(__dirname, "assets", `${n}.png`);

const SW = 1305, SH = 463, W = 10.6, K = W / SW, H = SH * K;
const P = (v) => v * K;
const pptx = new pptxgen();
pptx.defineLayout({ name: "FIG", width: W, height: H });
pptx.layout = "FIG";
const s = pptx.addSlide();
s.background = { color: "FFFFFF" };
const TEAL = "2E7D7A", ORANGE = "E0612A", INK = "1F2933", FONT = "Calibri";

function img(name, x0, y0, x1, y1) {
  s.addImage({ path: A(name), x: P(x0), y: P(y0), w: P(x1 - x0), h: P(y1 - y0) });
}
function box(x0, y0, x1, y1, text, { vertical = false, fill = null, color = TEAL, size = 11, bold = false } = {}) {
  const x = P(x0), y = P(y0), w = P(x1 - x0), h = P(y1 - y0);
  s.addShape(pptx.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.06, line: { color, width: 1.75 },
    fill: fill ? { color: fill } : { color: "FFFFFF" } });
  const t = { fontFace: FONT, fontSize: size, bold, color: fill ? "FFFFFF" : INK, align: "center", valign: "middle", margin: 1 };
  if (vertical) s.addText(text, { ...t, x: x + w / 2 - h / 2, y: y + h / 2 - w / 2, w: h, h: w, rotate: 270 });
  else s.addText(text, { ...t, x, y, w, h });
}
function line(x0, y0, x1, y1, head = true) {
  s.addShape(pptx.ShapeType.line, { x: P(Math.min(x0, x1)), y: P(Math.min(y0, y1)),
    w: P(Math.abs(x1 - x0)) || 0.0001, h: P(Math.abs(y1 - y0)) || 0.0001, flipH: x1 < x0, flipV: y1 < y0,
    line: { color: INK, width: 1.75, endArrowType: head ? "triangle" : undefined } });
}
function trap(x0, y0, x1, y1, label, narrowRight) {
  const w = P(x1 - x0), h = P(y1 - y0), i = h * 0.2;
  const pts = narrowRight
    ? [{ x: 0, y: 0 }, { x: w, y: i }, { x: w, y: h - i }, { x: 0, y: h }, { close: true }]
    : [{ x: 0, y: i }, { x: w, y: 0 }, { x: w, y: h }, { x: 0, y: h - i }, { close: true }];
  s.addShape(pptx.ShapeType.custGeom, { x: P(x0), y: P(y0), w, h, points: pts, line: { color: TEAL, width: 1.75 }, fill: { color: "FFFFFF" } });
  s.addText(label, { x: P(x0), y: P(y0), w, h, fontFace: FONT, fontSize: 11, color: INK, align: "center", valign: "middle", margin: 0 });
}
const L = (sub, pre = "ℒ", post = "") => [{ text: pre }, { text: sub, options: { subscript: true } }, ...(post ? [{ text: post }] : [])];

// ---------------- top row
img("image", 10, 15, 205, 207);
line(215, 113, 255, 113);
box(262, 25, 322, 197, "Mask predictor s\nscores all patches", { vertical: true });
line(322, 113, 340, 113);                 // predictor -> its score map
img("score", 345, 30, 490, 175);          // predictor output s (score per patch)
line(492, 113, 503, 113);                 // score map -> mask
box(508, 25, 552, 213, [{ text: "M = top" }, { text: "(αk)", options: { subscript: true } }, { text: " (s) + rand" }], { vertical: true });
line(557, 113, 600, 113);
img("masked", 610, 15, 805, 207);
line(810, 113, 835, 113);
trap(838, 30, 920, 192, "ViT-B/16", true);
line(925, 113, 955, 113);
trap(963, 30, 1048, 192, "Decoder", false);
line(1055, 113, 1110, 113);
box(1118, 87, 1175, 140, L("rec"), { size: 12 });
line(1157, 145, 1157, 221);               // L_rec -> per-patch loss map

// ---------------- bottom row (right to left): l and SAM 2 regions (stacked) -> SegPool -> T -> L_rank -> predictor
img("loss_masked", 1105, 226, 1210, 331);  // per-patch loss l, masked patches only (top)
img("sam2", 1105, 345, 1210, 450);         // SAM 2 regions, computed offline (bottom)
line(1100, 278, 1040, 278);                 // l -> SegPool target
line(1100, 397, 1040, 397);                 // SAM 2 -> SegPool target
box(958, 230, 1033, 450, "SegPool target over\nregions", { vertical: true, fill: ORANGE, color: ORANGE, bold: true });
line(948, 340, 885, 340);
img("target", 686, 248, 880, 435);         // pooled target T
line(678, 340, 643, 340);
box(508, 280, 638, 400, [{ text: "Ranking loss\n" }, ...L("rank", "ℒ", "(s, T)")]);
// L_rank -> predictor: up, left, up
line(573, 280, 573, 232, false);
line(573, 232, 292, 232, false);
line(292, 232, 292, 202);

pptx.writeFile({ fileName: path.join(__dirname, "segpool_pipeline.pptx") }).then((f) => console.log("wrote", f));
