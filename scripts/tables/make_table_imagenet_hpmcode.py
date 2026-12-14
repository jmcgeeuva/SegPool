"""ImageNet-1k table for the supplement (HPM's original code, ViT-B/16, 200 epochs, seed 0).

    python scripts/tables/make_table_imagenet_hpmcode.py      # writes paper/tables/imagenet_hpmcode.tex

Sources: /scratch/tkg5kq/unimask_runs/segpool_pretrain/{evals,transfer,finetune}/<tag>_epoch0199*,
tags maeorig200_in1k, hpmorig200_in1k, segpoolorig200_in1k (SegPool lambda=0.5).
One pre-training seed per method; Flowers fine-tuning: mean +- s.d. over fine-tune seeds 0-2.
"""
import json, statistics as st
from pathlib import Path

O = Path("/scratch/tkg5kq/unimask_runs/segpool_pretrain")
T = Path(__file__).resolve().parents[2] / "paper" / "tables"
ARMS = [("maeorig200_in1k", r"MAE (random)~\cite{he2022mae}"), ("hpmorig200_in1k", r"HPM~\cite{wang2023hpm}"),
        ("segpoolorig200_in1k", "SegPool (ours)")]


def load(a):
    t = f"{a}_epoch0199"
    e = json.load(open(O / f"evals/{t}/summary.json"))
    x = json.load(open(O / f"transfer/{t}/transfer_suite.json"))
    ftv = lambda d, s: json.load(open(O / f"finetune/{t}_{d}_seed{s}/summary.json"))[f"{d}/finetune/top1"] * 100
    fl = [ftv("flowers102", s) for s in range(3)]
    occ = lambda d, o: x[d]["occlusion_token"][o]["linear"]
    cols = [e[f"{d}/linear_probe/top1"] * 100 for d in ("cifar10", "cifar100", "flowers102")]
    cols += [e[f"{d}/knn20/top1"] * 100 for d in ("cifar10", "cifar100", "flowers102")]
    cols += [x["cifar100"]["lowshot"]["10"]["linear"]["mean"]]
    cols += [occ("cifar100", "patches_75"), occ("cifar100", "block_50"),
             occ("flowers102", "patches_75"), occ("flowers102", "block_50")]
    cols += [ftv("cifar10", 0), ftv("cifar100", 0)]
    return cols, (st.mean(fl), st.stdev(fl))


rows = {a: load(a) for a, _ in ARMS}
n = len(rows[ARMS[0][0]][0])
out = []
for a, name in ARMS:
    cells = []
    for j in range(n):
        v = rows[a][0][j]
        best = v == max(rows[b][0][j] for b, _ in ARMS)
        cells.append(rf"\textbf{{{v:.1f}}}" if best else f"{v:.1f}")
    m, s = rows[a][1]
    fm = f"{m:.1f}"
    if m == max(rows[b][1][0] for b, _ in ARMS):
        fm = rf"\textbf{{{fm}}}"
    cells.append(fm + rf"{{\scriptsize$\pm${s:.1f}}}")
    out.append(" & ".join([name] + cells) + r" \\")
seg, hpm = rows["segpoolorig200_in1k"], rows["hpmorig200_in1k"]
def signed(d):
    d = round(d, 1) + 0.0                    # +0.0 turns -0.0 into 0.0
    return "0.0" if d == 0 else (f"+{d:.1f}" if d > 0 else f"$-${-d:.1f}")
delta = [signed(s - h) for s, h in zip(seg[0], hpm[0])] + [signed(seg[1][0] - hpm[1][0])]

tex = r"""\begin{table*}[t]
\centering
\setlength{\tabcolsep}{3.5pt}
\caption{ImageNet-1k pre-training in HPM's code (ViT-B/16, 200 epochs, HPM's recipe; SegPool with $\lambda=0.5$).
Linear probe and $k$-NN ($k=20$) on frozen features, 10-shot CIFAR-100 linear probe (mean of 5 draws), token-drop
occlusion (linear probe; 75\% random patches, or one block covering 50\%), and fine-tuning. One pre-training seed
per method; Flowers fine-tuning: mean $\pm$ s.d.\ over 3 fine-tune seeds. Best in bold.}
\label{tab:imagenet_hpmcode}
\begin{tabular}{l ccc ccc c cc cc ccc}
\toprule
 & \multicolumn{3}{c}{Linear probe} & \multicolumn{3}{c}{$k$-NN} & 10-shot & \multicolumn{2}{c}{Occl.\ C100} & \multicolumn{2}{c}{Occl.\ Flowers} & \multicolumn{3}{c}{Fine-tune} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}\cmidrule(lr){13-15}
Method & C10 & C100 & Flw & C10 & C100 & Flw & C100 & patch 75 & block 50 & patch 75 & block 50 & C10 & C100 & Flw \\
\midrule
""" + "\n".join(out) + r"""
\midrule
SegPool $-$ HPM & """ + " & ".join(delta) + r""" \\
\bottomrule
\end{tabular}
\end{table*}
"""
(T / "imagenet_hpmcode.tex").write_text(tex)
print(tex)
