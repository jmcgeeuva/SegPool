"""Draw the paper's data figures (evaluation environment, no GPU).

    python scripts/figures/make_figures.py dynamics occlusion                             # from results/
    python scripts/figures/make_figures.py qualitative --analysis $SEGPOOL_RUNS/analysis  # needs the maps

  dynamics     loss and predictor behavior over pre-training (dynamics_row)
  qualitative  predictor maps on three STL-10 images, from predictor_maps_e499.npz
  occlusion    the data of Table III as curves (the plot in the README)

Writes <name>.pdf and <name>.png to --out (default: figures/).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ARMS = {"mae": "MAE (random)", "hpm": "HPM", "segpool": "SegPool (ours)"}
COLORS = {"mae": "#8c8c8c", "hpm": "#3b75af", "segpool": "#d1495b"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def occlusion():
    """Linear probe vs. share of the image hidden: mean over 3 seeds, +-1 s.d. band for the block (README)."""
    import numpy as np
    runs = {a: [json.load(open(args.results / "transfer" / f"{a}500_stl10_s{s}" / "transfer_suite.json"))
                for s in range(3)] for a in ARMS}
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.8), sharey=False)
    lv = [0, 25, 50, 75]
    for axx, (ds, title) in zip(ax, (("cifar100", "CIFAR-100"), ("flowers102", "Flowers-102"))):
        for a in ARMS:
            for kind, ls in (("block", "-"), ("patches", ":")):
                Y = np.array([[r[ds]["occlusion_token"]["clean"]["linear"]] +
                              [r[ds]["occlusion_token"][f"{kind}_{p}"]["linear"] for p in lv[1:]] for r in runs[a]])
                m, sd = Y.mean(0), Y.std(0, ddof=1)
                axx.plot(lv, m, ls, marker="o" if kind == "block" else None, ms=2.5, lw=1.2, color=COLORS[a],
                         label=ARMS[a] if kind == "block" else None)
                if kind == "block":
                    axx.fill_between(lv, m - sd, m + sd, color=COLORS[a], alpha=0.15, lw=0)
        axx.set_title(title); axx.set_xlabel("% of image hidden"); axx.set_xticks(lv)
    ax[0].set_ylabel("linear probe top-1 (%)")
    ax[0].legend(frameon=False, fontsize=6, loc="lower left")
    ax[1].plot([], [], "k-", lw=1, label="block"); ax[1].plot([], [], "k:", lw=1, label="random patches")
    ax[1].legend(frameon=False, fontsize=6, loc="lower left")
    fig.tight_layout(pad=0.3)
    save(fig, "occlusion")


def qualitative(rows=(0, 1, 4)):
    """Fig. 1: image | SAM 2 regions | HPM predictor | SegPool predictor | SegPool mask | SegPool reconstruction (epoch 500)."""
    import numpy as np
    f = args.analysis / "predictor_maps_e499.npz"
    if not f.exists():
        raise SystemExit(f"{f} not found: run scripts/analysis/dump_predictor_maps.py, then pass --analysis")
    z = np.load(f)
    mean, std = np.array([0.485, 0.456, 0.406])[:, None, None], np.array([0.229, 0.224, 0.225])[:, None, None]
    show = lambda t: np.clip(t.astype(np.float32) * std + mean, 0, 1).transpose(1, 2, 0)
    rng = np.random.default_rng(0); pal = matplotlib.colors.ListedColormap(rng.random((4096, 3)))
    cols = ["image", "SAM 2 regions", "HPM predictor", "SegPool predictor", "SegPool mask", "reconstruction"]
    labels = {"image": "image", "SAM 2 regions": "SAM 2\nregions", "HPM predictor": "HPM\npredictor",
              "SegPool predictor": "SegPool\npredictor", "SegPool mask": "SegPool\nmask",
              "reconstruction": "recon-\nstruction"}
    # drawn at its printed size (one IEEE column, 3.5 in) so the 7 pt labels print at 7 pt
    fig, ax = plt.subplots(len(rows), len(cols), figsize=(3.5, 0.6 * len(rows) + 0.32))
    for r, i in enumerate(rows):
        img = show(z["images"][i])
        for c, name in enumerate(cols):
            a = ax[r, c]; a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(labels[name], fontsize=7, linespacing=0.95, pad=2)
            if name == "image":
                a.imshow(img)
            elif name.startswith("SAM"):
                a.imshow(z["labels"][i] % 4096, cmap=pal, interpolation="nearest")
            elif name.endswith("predictor"):
                m = z[("hpm" if name.startswith("HPM") else "segpool") + "_score"][i].reshape(14, 14)
                a.imshow(img); a.imshow(m, cmap="magma", alpha=0.65, extent=(0, 224, 224, 0), interpolation="nearest")
            elif name.endswith("mask"):
                sh = np.kron(z["segpool_mask"][i].reshape(14, 14), np.ones((16, 16)))[..., None]
                a.imshow(img * (1 - 0.75 * sh) + 0.5 * 0.75 * sh)
            else:
                a.imshow(show(z["segpool_recon"][i]))
    fig.tight_layout(pad=0.1, w_pad=0.1, h_pad=0.1)
    save(fig, "qualitative")


def dynamics_row():
    """Training-dynamics figure (seed-0 encoders, 256 fixed STL-10 images, epochs 100..500):
    (a) mean per-patch loss under four shared random masks, (b) loss on the smoothest quarter of patches,
    (c) share of loss variance explained by SAM 2 regions, (d) predictor score vs the DINOv2 object map / vs loss.
    One shared legend above the panels: arm colours, and line styles for (d).
    Data: dynamics_metrics.csv from scripts/analysis/dynamics_analysis.py."""
    import pandas as pd
    from matplotlib.lines import Line2D
    df = pd.read_csv(args.analysis / "dynamics_metrics.csv")
    fig, ax = plt.subplots(1, 4, figsize=(7.16, 1.65))
    panels = [("loss", "(a) loss, shared masks"), ("texture q1", "(b) loss, smoothest 25%"),
              ("region R2", "(c) variance explained by regions")]
    for axx, (col, title) in zip(ax[:3], panels):
        for arm in ARMS:
            d = df[df.arm == arm].sort_values("epoch")
            axx.plot(d.epoch + 1, d[col], "o-", ms=2.5, lw=1.1, color=COLORS[arm])
        axx.set_title(title, fontsize=7)
    a = ax[3]
    for arm in ("hpm", "segpool"):
        d = df[df.arm == arm].sort_values("epoch")
        a.plot(d.epoch + 1, d["pred~object"], "o-", ms=2.5, lw=1.1, color=COLORS[arm])
        a.plot(d.epoch + 1, d["pred~loss"], "s--", ms=2.5, lw=1.1, color=COLORS[arm])
    a.set_title(r"(d) predictor score (Spearman $\rho$)", fontsize=7, loc="right"); a.set_ylim(0, 0.8)
    for axx in ax:
        axx.set_xticks([100, 300, 500]); axx.set_xlabel("epoch", fontsize=7); axx.tick_params(labelsize=6)
    handles = [Line2D([], [], color=COLORS[arm], marker="o", ms=2.5, lw=1.1, label=ARMS[arm]) for arm in ARMS]
    handles += [Line2D([], [], color="k", lw=1.1, marker="o", ms=2.5, label="(d) vs DINOv2"),
                Line2D([], [], color="k", lw=1.1, ls="--", marker="s", ms=2.5, label="(d) vs loss")]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, 1.0), columnspacing=1.6, handlelength=2.0)
    fig.tight_layout(pad=0.2, w_pad=0.6, rect=(0, 0, 1, 0.88))
    save(fig, "dynamics_row")


def save(fig, name):
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / f"{name}.pdf")
    fig.savefig(args.out / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", args.out / f"{name}.pdf")


FIGURES = {"dynamics": dynamics_row, "qualitative": qualitative, "occlusion": occlusion}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figures", nargs="+", choices=FIGURES)
    ap.add_argument("--results", type=Path, default=REPO / "results" / "stl10_epoch500")
    ap.add_argument("--analysis", type=Path, default=REPO / "results" / "analysis")
    ap.add_argument("--out", type=Path, default=REPO / "figures")
    args = ap.parse_args()
    for name in args.figures:
        FIGURES[name]()
