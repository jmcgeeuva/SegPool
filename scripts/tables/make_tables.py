"""Rebuild Tables I (main), II (ablation) and III (occlusion) of the paper. No GPU needed.

    python scripts/tables/make_tables.py                             # from results/stl10_epoch500
    python scripts/tables/make_tables.py --results $SEGPOOL_RUNS     # from your own runs

Reads {probe,transfer,finetune}/<run>/*.json and writes main.tex, ablation.tex and occlusion.tex to
--out (default: tables/). MAE, HPM, SegPool and SegPool lambda=0 are mean and s.d. over 3
pre-training seeds; every other row is one seed.
"""
import argparse
import json
import statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--results", type=Path, default=REPO / "results" / "stl10_epoch500")
ap.add_argument("--out", type=Path, default=REPO / "tables")
args = ap.parse_args()
O, T = args.results, args.out
T.mkdir(parents=True, exist_ok=True)
SEEDS = {a: [f"{a}500_stl10_s{s}" for s in range(3)] for a in ("mae", "hpm", "segpool")}

def probe(t, k): return json.load(open(O / f"probe/{t}/summary.json"))[k] * 100
def ft(t): return json.load(open(O / f"finetune/{t}_cifar100/summary.json"))["cifar100/finetune/top1"] * 100
def tr(t, path):
    d = json.load(open(O / f"transfer/{t}/transfer_suite.json"))
    for k in path.split("."): d = d[k]
    return d

def stat(tags, f):
    v = [f(t) for t in tags]
    return (st.mean(v), st.stdev(v) if len(v) > 1 else None)

def fmt(m, s, best=None, second=None, sd=True):
    x = f"{m:.1f}"
    if best: x = rf"\textbf{{{x}}}"
    elif second: x = rf"\underline{{{x}}}"
    if s is not None and sd: x += rf"{{\scriptsize$\pm${s:.1f}}}"
    return x

def ranked(cells):
    """cells: list of (mean, sd) -> formatted, best bold, second underlined (by mean)."""
    order = sorted(range(len(cells)), key=lambda i: -cells[i][0])
    return [fmt(*cells[i], best=(i == order[0]), second=(i == order[1])) for i in range(len(cells))]

NAMES = {"mae": r"MAE (random)~\cite{he2022mae}", "hpm": r"HPM~\cite{wang2023hpm}", "segpool": "SegPool (ours)"}
LAM0 = [f"segpool500_lam0_stl10_s{s}" for s in range(3)]
MAIN = {**SEEDS, "segpool_lam0": LAM0}
MAIN_NAMES = {**NAMES, "segpool": r"SegPool, $\lambda{=}0.5$ (ours)", "segpool_lam0": r"SegPool, $\lambda{=}0$ (ours)"}

# ---------------------------------------------------------------- Table: main
cols = [lambda t: probe(t, "cifar10/linear_probe/top1"), lambda t: probe(t, "cifar100/linear_probe/top1"),
        lambda t: probe(t, "flowers102/linear_probe/top1"),
        lambda t: probe(t, "cifar10/knn20/top1"), lambda t: probe(t, "cifar100/knn20/top1"),
        lambda t: probe(t, "flowers102/knn20/top1"),
        lambda t: tr(t, "cifar100.lowshot.10.linear.mean"), ft]
grid = {a: [stat(MAIN[a], f) for f in cols] for a in MAIN}
cells = {a: [] for a in MAIN}
for j in range(len(cols)):
    r = ranked([grid[a][j] for a in MAIN])
    for a, c in zip(MAIN, r): cells[a].append(c)
rows = "\n".join(f"{MAIN_NAMES[a]} & " + " & ".join(cells[a]) + r" \\" for a in MAIN)
(T / "main.tex").write_text(rf"""\begin{{table*}}[t]
\centering
\caption{{STL-10 pre-training in HPM's original code (ViT-B/16, 100k unlabeled images, 500 epochs). Frozen linear probe, $k$-NN ($k{{=}}20$) and 10-shot linear probe (CIFAR-100, mean over 5 draws) on frozen features, and CIFAR-100 full fine-tuning. Mean $\pm$ s.d.\ over 3 pre-training seeds. Best in bold, second underlined.}}
\label{{tab:main}}
\begin{{tabular}}{{l ccc ccc c c}}
\toprule
 & \multicolumn{{3}}{{c}}{{Linear probe}} & \multicolumn{{3}}{{c}}{{$k$-NN}} & 10-shot & Fine-tune \\
\cmidrule(lr){{2-4}}\cmidrule(lr){{5-7}}
Method & C10 & C100 & Flowers & C10 & C100 & Flowers & C100 & C100 \\
\midrule
{rows}
\bottomrule
\end{{tabular}}
\vspace{{-1em}}
\end{{table*}}
""")

# ---------------------------------------------------------------- Table: ablation / controls
acol = [lambda t: probe(t, "cifar10/linear_probe/top1"), lambda t: probe(t, "cifar100/linear_probe/top1"),
        lambda t: probe(t, "flowers102/linear_probe/top1"), ft,
        lambda t: tr(t, "cifar100.occlusion_token.block_50.linear")]
arms = [("MAE (random mask)", SEEDS["mae"]),
        (r"\quad + block mask", ["block500_stl10_s0"]),
        (r"\quad + random whole SAM~2 regions", ["segment_random500_stl10_s0"]),
        ("HPM", SEEDS["hpm"]),
        (r"SegPool, $\lambda{=}0.5$, SAM~2 (ours)", SEEDS["segpool"]),
        (r"\quad $\lambda{=}0$", LAM0),
        (r"\quad $\lambda{=}1$", ["segpool500_lam1_stl10_s0"]),
        (r"\quad SLIC regions", ["segpool500_slic_stl10_s0"])]
arows = []
agrid = [[stat(tags, f) for f in acol] for _, tags in arms]
abest = [max(range(len(arms)), key=lambda i: agrid[i][j][0]) for j in range(len(acol))]
for i, (name, tags) in enumerate(arms):
    if i in (3, 4): arows.append(r"\midrule")
    arows.append(name + " & " + " & ".join(fmt(*agrid[i][j], best=(abest[j] == i), sd=False) for j in range(len(acol))) + r" \\")
(T / "ablation.tex").write_text(r"""\begin{table}[t]
\centering
\setlength{\tabcolsep}{3pt}
\caption{Controls (top: MAE with a non-learned mask) and SegPool ablations (bottom). Linear probe, CIFAR-100 fine-tune (FT) and CIFAR-100 probe with a 100-patch block dropped (Occ.). MAE, HPM, SegPool and $\lambda{=}0$: mean of 3 seeds; others: 1 seed. Best in bold.}
\label{tab:ablation}
\begin{tabular}{l ccc c c}
\toprule
 & C10 & C100 & Flw & FT & Occ. \\
\midrule
""" + "\n".join(arows) + r"""
\bottomrule
\end{tabular}
\vspace{-2em}
\end{table}
""")

# ---------------------------------------------------------------- Table: occlusion (3 seeds)
# Two occluders: one block, and about the same number of random patches.
def occ(ds, lv): return lambda t: tr(t, f"{ds}.occlusion_token.{lv}.linear")
NAME = {"mae": "MAE", "hpm": "HPM", "segpool": "SegPool"}
groups = []
for kind, label in (("block", "One block"), ("patches", "Random patches")):
    levels = ["clean"] + [f"{kind}_{p}" for p in (25, 50, 75)]
    og = {a: [stat(SEEDS[a], occ(ds, lv)) for ds in ("cifar100", "flowers102") for lv in levels] for a in SEEDS}
    oc = {a: [] for a in SEEDS}
    for j in range(8):
        r = ranked([og[a][j] for a in SEEDS])
        for a, c in zip(SEEDS, r): oc[a].append(c)
    delta = [og["segpool"][j][0] - og["hpm"][j][0] for j in range(8)]
    dl = " & ".join((f"+{d:.1f}" if d >= 0 else f"$-${-d:.1f}") for d in delta)
    rows = "\n".join(NAME[a] + " & " + " & ".join(oc[a]) + r" \\" for a in SEEDS)
    groups.append(rf"\multicolumn{{9}}{{l}}{{\emph{{{label}}}}} \\" + "\n" + rows + "\n" + rf"$\Delta$ & {dl} \\")
body = "\n\\midrule\n".join(groups)
(T / "occlusion.tex").write_text(rf"""\begin{{table*}}[t]
\centering
\caption{{Linear probe with one square block (49/100/144 of 196 patches) or 49/98/147 random patches dropped as tokens. The probe is fit on clean center-crop features, so 0\% differs from Table~\ref{{tab:main}}. Mean $\pm$ s.d.\ over 3 seeds; $\Delta$: SegPool $-$ HPM.}}
\label{{tab:occlusion}}
\begin{{tabular}}{{l cccc cccc}}
\toprule
 & \multicolumn{{4}}{{c}}{{CIFAR-100}} & \multicolumn{{4}}{{c}}{{Flowers-102}} \\
\cmidrule(lr){{2-5}}\cmidrule(lr){{6-9}}
Hidden & 0\% & 25\% & 50\% & 75\% & 0\% & 25\% & 50\% & 75\% \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\vspace{{-1em}}
\end{{table*}}
""")
print("wrote", ", ".join(str(T / f"{n}.tex") for n in ("main", "ablation", "occlusion")))
