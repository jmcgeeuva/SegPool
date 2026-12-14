"""Generate the paper's result tables and number macros from the frozen snapshot in results/final/.

    python3 scripts/tables/make_tables.py        # -> paper/tables/*.tex, paper/tables/macros.tex

Sources (nothing is typed by hand):
  results/final/poster/poster_data.json            probes (main.py eval / HPM-code probe), fine-tunes
  results/final/orig_stl10/<arm>/transfer_*/transfer_suite.json   centre-crop transfer, low-shot, token-drop occlusion
Every number is from ONE pretraining seed per method; +- is over fine-tune seeds only (stated in each caption).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # scripts/tables/ -> repo root
FINAL = ROOT / "results" / "final"
OUT = ROOT / "paper" / "tables"
P = json.load(open(FINAL / "poster" / "poster_data.json"))
DS3 = ("cifar10", "cifar100", "flowers102")
MACROS: list[str] = []


DIGITS = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]))


def signed(v: float) -> str:
    """+1.2 / $-$0.4 for table cells."""
    return f"{v:+.1f}".replace("-", "$-$")


def macro(name: str, value: float, fmt: str = "{:.1f}") -> None:
    name = "".join(DIGITS.get(c, c) for c in name if c.isalnum())   # LaTeX macro names: letters only
    s = fmt.format(value)
    MACROS.append(f"\\newcommand{{\\{name}}}{{{s.replace('-', '$-$') if s.startswith('-') else s}}}")


def mark(vals: list[float | None], higher=True) -> list[str]:
    """Format a column: best bold, second underlined."""
    ok = sorted({v for v in vals if v is not None}, reverse=higher)
    out = []
    for v in vals:
        if v is None:
            out.append("--"); continue
        s = f"{v:.1f}"
        if len(ok) > 1 and v == ok[0]:
            s = f"\\textbf{{{s}}}"
        elif len(ok) > 2 and v == ok[1]:
            s = f"\\underline{{{s}}}"
        out.append(s)
    return out


def ft(entry: dict | None) -> tuple[float | None, str]:
    if not entry or entry.get("mean") is None:
        return None, "--"
    sd = entry.get("std")
    return entry["mean"], (f"{entry['mean']:.2f}" + (f" $\\pm$ {sd:.2f}" if sd is not None and entry["n"] > 1 else "$^\\ast$"))


def probe_table(block: dict, arms: dict, probe_of, label: str, caption: str, fname: str) -> None:
    """Linear (3) | kNN (3) | FT C10 | FT C100 rows for each arm."""
    cols = []
    for kind in ("linear", "knn"):
        for ds in DS3:
            cols.append(mark([probe_of(block[a])[kind][ds] for a in arms]))
    ftc = []
    for key in ("ft_c10", "ft_c100"):
        vals = [ft(block[a].get(key)) for a in arms]
        best = max(v for v, _ in vals if v is not None)
        ftc.append([f"\\textbf{{{s}}}" if v == best else s for v, s in vals])
    lines = [r"\begin{table*}[t]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             r"\begin{tabular}{l ccc ccc cc}", r"\toprule",
             r" & \multicolumn{3}{c}{Linear probe} & \multicolumn{3}{c}{$k$-NN ($k{=}20$)} & \multicolumn{2}{c}{Fine-tune} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}",
             r"Method & C10 & C100 & Flowers & C10 & C100 & Flowers & C10 & C100 \\", r"\midrule"]
    for i, (a, name) in enumerate(arms.items()):
        lines.append(" & ".join([name] + [c[i] for c in cols] + [c[i] for c in ftc]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / fname).write_text("\n".join(lines) + "\n")


def transfer(arm: str) -> dict:
    a = json.load(open(FINAL / "orig_stl10" / arm / "transfer_cifar100_flowers" / "transfer_suite.json"))
    b = json.load(open(FINAL / "orig_stl10" / arm / "transfer_finegrained" / "transfer_suite.json"))
    return {**{k: v for k, v in a.items() if isinstance(v, dict)}, **{k: v for k, v in b.items() if isinstance(v, dict)}}


def main():
    OUT.mkdir(exist_ok=True)
    orig, ours, inet = P["orig_stl10"], P["ours_stl10"], P["imagenet"]
    ARMS_O = {"mae": "MAE (random)~\\cite{he2022mae}", "hpm": "HPM~\\cite{wang2023hpm}", "segpool": "SegPool (ours)"}
    ARMS_P = {"random": "Random", "hpm": "HPM", "segpool": "SegPool (ours)"}

    # ---------------------------------------------------------------- Table: original HPM code
    probe_table(orig, ARMS_O, lambda b: b["probe"]["499"], "tab:orig",
                "Head-to-head inside HPM's original code: ViT-B/16 pre-trained on STL-10 (100k unlabeled images) for 500 "
                "epochs; frozen linear probe and $k$-NN at epoch 500, and full fine-tuning (CIFAR-100: mean $\\pm$ s.d.\\ "
                "over 3 fine-tune seeds; $^\\ast$one seed). One pre-training seed per method. Best in bold, second "
                "underlined.", "orig.tex")
    # ---------------------------------------------------------------- Table: our controlled pipeline
    probe_table(ours, ARMS_P, lambda b: b["probe"], "tab:ours",
                "Controlled comparison in our pipeline, where the masking policy is the only difference (same encoder, "
                "decoder, loss, schedule, data and seed). ViT-B/16, STL-10, 500 epochs. Columns as in "
                "Table~\\ref{tab:orig}.", "ours.tex")
    # ---------------------------------------------------------------- Table: ImageNet-1k
    lines = [r"\begin{table}[t]", r"\centering", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{ImageNet-1k pre-training in our pipeline (ViT-B/16, 200 epochs): random masking vs.\ SegPool. "
             r"Linear probe and fine-tuning (Flowers: 3 fine-tune seeds; CIFAR-100: one seed$^\ast$). One pre-training "
             r"seed per method.}", r"\label{tab:imagenet}", r"\begin{tabular}{l ccc cc}", r"\toprule",
             r" & \multicolumn{3}{c}{Linear probe} & \multicolumn{2}{c}{Fine-tune} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}", r"Masking & C10 & C100 & Flowers & C100 & Flowers \\", r"\midrule"]
    names = {"random": "Random", "curriculum": "SegPool (ours)"}
    for a, nm in names.items():
        lp = inet[a]["probe"]["linear"]
        cells = [f"{lp[d]:.1f}" for d in DS3] + [ft(inet[a]["ft_c100"])[1], ft(inet[a]["ft_flowers"])[1]]
        lines.append(" & ".join([nm] + cells) + r" \\")
    dl = [inet["curriculum"]["probe"]["linear"][d] - inet["random"]["probe"]["linear"][d] for d in DS3]
    df = [inet["curriculum"][k]["mean"] - inet["random"][k]["mean"] for k in ("ft_c100", "ft_flowers")]
    lines += [r"\midrule", " & ".join([r"$\Delta$"] + [signed(v) for v in dl + df]) + r" \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "imagenet.tex").write_text("\n".join(lines) + "\n")
    for d, v in zip(DS3, dl):
        macro("INdLin" + {"cifar10": "Cten", "cifar100": "Chund", "flowers102": "Flw"}[d], v, "{:+.1f}")
    macro("INdFtChund", df[0], "{:+.1f}"); macro("INdFtFlw", df[1], "{:+.1f}")

    # ---------------------------------------------------------------- Table: transfer (centre-crop features)
    T = {a: transfer(a) for a in ARMS_O}
    DSX = [("cifar100", "C100"), ("flowers102", "Flowers"), ("cub200", "CUB"), ("cars", "Cars"),
           ("aircraft", "Aircraft"), ("pets", "Pets")]
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Frozen-feature transfer from the original-code STL-10 encoders (epoch 500), centre-crop features "
             r"for both probe splits. Top: full training sets (linear probe). Bottom: 5-shot linear probe, mean over 5 "
             r"draws of the training subset. One pre-training seed per method.}", r"\label{tab:transfer}",
             r"\begin{tabular}{l " + "c" * (len(DSX) + 1) + "}", r"\toprule",
             "Method & " + " & ".join(n for _, n in DSX) + r" & Mean \\", r"\midrule",
             r"\multicolumn{" + str(len(DSX) + 2) + r"}{l}{\emph{Full}} \\"]
    for key, getter in (("full", lambda t, d: t[d]["full"]["linear"]),
                        ("5-shot", lambda t, d: t[d]["lowshot"]["5"]["linear"]["mean"])):
        if key != "full":
            lines += [r"\midrule", r"\multicolumn{" + str(len(DSX) + 2) + r"}{l}{\emph{5-shot}} \\"]
        vals = {a: [getter(T[a], d) for d, _ in DSX] for a in ARMS_O}
        for a in ARMS_O:
            vals[a].append(sum(vals[a]) / len(vals[a]))
        cols = [mark([vals[a][j] for a in ARMS_O]) for j in range(len(DSX) + 1)]
        for i, (a, nm) in enumerate(ARMS_O.items()):
            lines.append(" & ".join([nm] + [c[i] for c in cols]) + r" \\")
        for j, (d, n) in enumerate(DSX):
            macro(f"TR{key.replace('-', '').replace('5shot', 'five')}{n.replace('C100', 'Chund')}Gap", vals["segpool"][j] - vals["hpm"][j], "{:+.1f}")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / "transfer.tex").write_text("\n".join(lines) + "\n")

    # ---------------------------------------------------------------- Table: token-drop occlusion (block occluder)
    LV = ("clean", "block_25", "block_50", "block_75")
    lines = [r"\begin{table}[t]", r"\centering", r"\setlength{\tabcolsep}{3.5pt}",
             r"\caption{Robustness to hidden regions. A random block covering 25/50/75\% of the image is removed as "
             r"tokens before the encoder (as in MAE pre-training); the linear probe is fit on clean features. "
             r"Original-code STL-10 encoders, one pre-training seed.}", r"\label{tab:occlusion}",
             r"\begin{tabular}{l cccc cccc}", r"\toprule",
             r" & \multicolumn{4}{c}{CIFAR-100} & \multicolumn{4}{c}{Flowers-102} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}", r"Hidden & 0\% & 25\% & 50\% & 75\% & 0\% & 25\% & 50\% & 75\% \\",
             r"\midrule"]
    short = {"mae": "MAE", "hpm": "HPM", "segpool": "SegPool"}
    cols = [mark([T[a][d]["occlusion_token"][lv]["linear"] for a in ARMS_O]) for d in ("cifar100", "flowers102") for lv in LV]
    for i, a in enumerate(ARMS_O):
        lines.append(" & ".join([short[a]] + [c[i] for c in cols]) + r" \\")
    gaps = [T["segpool"][d]["occlusion_token"][lv]["linear"] - T["hpm"][d]["occlusion_token"][lv]["linear"]
            for d in ("cifar100", "flowers102") for lv in LV]
    lines += [r"\midrule", " & ".join([r"$\Delta_{\mathrm{HPM}}$"] + [signed(g) for g in gaps]) + r" \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "occlusion.tex").write_text("\n".join(lines) + "\n")
    for (d, n) in (("cifar100", "Chund"), ("flowers102", "Flw")):
        for lv in LV:
            g = T["segpool"][d]["occlusion_token"][lv]["linear"] - T["hpm"][d]["occlusion_token"][lv]["linear"]
            macro(f"OCC{n}{lv}", g, "{:+.1f}")

    # ---------------------------------------------------------------- headline macros (orig code, epoch 500)
    for d, n in zip(DS3, ("Cten", "Chund", "Flw")):
        for a in ARMS_O:
            macro(f"O{a.upper()}{n}", orig[a]["probe"]["499"]["linear"][d])
    for a in ARMS_O:
        macro(f"O{a.upper()}FtChund", orig[a]["ft_c100"]["mean"], "{:.2f}")
    (OUT / "macros.tex").write_text("% generated by scripts/tables/make_tables.py -- do not edit\n" + "\n".join(MACROS) + "\n")
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
