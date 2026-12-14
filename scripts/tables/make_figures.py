"""Paper figures drawn from the frozen snapshot (results/final) and the analysis outputs on /scratch.

    ~/.conda/envs/bound/bin/python scripts/tables/make_figures.py      # -> paper/fig/*.pdf (+ .png previews)

  occlusion.pdf       linear probe vs fraction of the image hidden (token drop; block and random-patch occluders),
                      CIFAR-100 and Flowers-102, MAE / HPM / SegPool (original-code STL-10 encoders, epoch 500)
  probe_epochs.pdf    linear probe vs pre-training epoch (200..500) for the three arms (original code)
  qualitative.pdf     image | SAM 2 | HPM predictor | SegPool predictor | SegPool mask | reconstruction (epoch 500)
  The analysis figures (saliency_figure_*.pdf, dynamics_curves.pdf, dynamics_examples.pdf) are copied from
  /scratch/$USER/unimask_runs/analysis if present (see scripts/analysis/saliency_compare.py, scripts/analysis/dynamics_analysis.py).
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]   # scripts/tables/ -> repo root
FINAL = ROOT / "results" / "final"
FIG = ROOT / "paper" / "fig"
ANALYSIS = Path(f"/scratch/{os.environ.get('USER', 'tkg5kq')}/unimask_runs/analysis")
ARMS = {"mae": "MAE (random)", "hpm": "HPM", "segpool": "SegPool (ours)"}
COLORS = {"mae": "#8c8c8c", "hpm": "#3b75af", "segpool": "#d1495b"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def transfer(arm):
    return json.load(open(FINAL / "orig_stl10" / arm / "transfer_cifar100_flowers" / "transfer_suite.json"))


SEED_TAGS = {"mae": ["maeorig500", "maeorig500_s1", "maeorig500_s2"],
             "hpm": ["hpmorig500", "hpmorig500_s1", "hpmorig500_s2"],
             "segpool": ["segpoolorig500", "segpoolorig500_s1", "segpoolorig500_s2"]}
SEED_DIR = Path(f"/scratch/{os.environ.get('USER', 'tkg5kq')}/unimask_runs/segpool_pretrain/transfer")


def occlusion():
    """3 pre-training seeds per arm (2026-12-01): mean line, +-1 s.d. band for the block occluder."""
    import numpy as np
    runs = {a: [json.load(open(SEED_DIR / f"{t}_epoch0499" / "transfer_suite.json")) for t in tags]
            for a, tags in SEED_TAGS.items()}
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


def occlusion_seed0():
    T = {a: transfer(a) for a in ARMS}
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.8), sharey=False)
    lv = [0, 25, 50, 75]
    for axx, (ds, title) in zip(ax, (("cifar100", "CIFAR-100"), ("flowers102", "Flowers-102"))):
        for a in ARMS:
            occ = T[a][ds]["occlusion_token"]
            for kind, ls in (("block", "-"), ("patches", ":")):
                y = [occ["clean"]["linear"]] + [occ[f"{kind}_{p}"]["linear"] for p in lv[1:]]
                axx.plot(lv, y, ls, marker="o" if kind == "block" else None, ms=2.5, lw=1.2, color=COLORS[a],
                         label=ARMS[a] if kind == "block" else None)
        axx.set_title(title); axx.set_xlabel("% of image hidden"); axx.set_xticks(lv)
    ax[0].set_ylabel("linear probe top-1 (%)")
    ax[0].legend(frameon=False, fontsize=6, loc="lower left")
    ax[1].plot([], [], "k-", lw=1, label="block"); ax[1].plot([], [], "k:", lw=1, label="random patches")
    ax[1].legend(frameon=False, fontsize=6, loc="lower left")
    fig.tight_layout(pad=0.3)
    save(fig, "occlusion")


def probe_epochs():
    P = json.load(open(FINAL / "poster" / "poster_data.json"))["orig_stl10"]
    fig, ax = plt.subplots(1, 3, figsize=(3.5, 1.5))
    for axx, (ds, title) in zip(ax, (("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100"), ("flowers102", "Flowers"))):
        for a in ARMS:
            ep = sorted(P[a]["probe"], key=int)
            axx.plot([int(e) + 1 for e in ep], [P[a]["probe"][e]["linear"][ds] for e in ep], "o-", ms=2.5, lw=1.2,
                     color=COLORS[a], label=ARMS[a])
        axx.set_title(title); axx.set_xticks([200, 300, 400, 500]); axx.tick_params(labelsize=6)
    ax[0].set_ylabel("linear probe (%)"); ax[1].set_xlabel("pre-training epoch")
    ax[0].legend(frameon=False, fontsize=5)
    fig.tight_layout(pad=0.3)
    save(fig, "probe_epochs")


def teaser(rows=(0, 1, 4)):
    """Page-1 figure, one column: image | HPM predictor | SegPool predictor (epoch 500, same images as qualitative)."""
    import numpy as np
    z = np.load(ANALYSIS / "predictor_maps_e499.npz")
    mean, std = np.array([0.485, 0.456, 0.406])[:, None, None], np.array([0.229, 0.224, 0.225])[:, None, None]
    show = lambda t: np.clip(t.astype(np.float32) * std + mean, 0, 1).transpose(1, 2, 0)
    cols = [("image", None), ("HPM predictor", "hpm"), ("SegPool predictor (ours)", "segpool")]
    fig, ax = plt.subplots(len(rows), 3, figsize=(3.45, 1.12 * len(rows) + 0.18))
    for r, i in enumerate(rows):
        img = show(z["images"][i])
        for c, (name, arm) in enumerate(cols):
            a = ax[r, c]; a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(name, fontsize=7.5)
            a.imshow(img)
            if arm:
                m = z[f"{arm}_score"][i].reshape(14, 14)
                a.imshow(m, cmap="magma", alpha=0.65, extent=(0, 224, 224, 0), interpolation="nearest")
    fig.tight_layout(pad=0.15, w_pad=0.2, h_pad=0.2)
    save(fig, "teaser")


def qualitative(rows=(0, 1, 4)):
    """image | SAM 2 regions | HPM predictor | SegPool predictor | SegPool mask | SegPool reconstruction (epoch 500)."""
    import numpy as np
    f = ANALYSIS / "predictor_maps_e499.npz"
    if not f.exists():
        print("missing (run scripts/analysis/dump_predictor_maps.py):", f); return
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


def predictor_alignment():
    """Panel (f) of the dynamics figure on its own (single column): Spearman correlation of each predictor's score
    with the DINOv2 object map (solid) and with the per-patch loss (dashed), epochs 100..500, seed-0 encoders.
    Data: /scratch/$USER/unimask_runs/analysis/dynamics_metrics.csv (scripts/analysis/dynamics_analysis.py)."""
    import pandas as pd
    df = pd.read_csv(ANALYSIS / "dynamics_metrics.csv")
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for arm in ("hpm", "segpool"):
        d = df[df.arm == arm].sort_values("epoch")
        ep = d.epoch + 1
        ax.plot(ep, d["pred~object"], "o-", ms=3, lw=1.2, color=COLORS[arm], label=f"{ARMS[arm]}: vs DINOv2")
        ax.plot(ep, d["pred~loss"], "s--", ms=3, lw=1.2, color=COLORS[arm], label=f"{ARMS[arm]}: vs loss")
    ax.set_xlabel("epoch"); ax.set_ylabel(r"Spearman $\rho$"); ax.set_xticks([100, 200, 300, 400, 500])
    ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(pad=0.3)
    save(fig, "predictor_alignment")


def dynamics_row():
    """Full-width row for the Training Dynamics subsection (seed-0 encoders, 256 fixed STL-10 images, epochs 100..500):
    (a) mean per-patch loss under four shared random masks, (b) loss on the smoothest quarter of patches,
    (c) share of loss variance explained by SAM 2 regions, (d) predictor score vs the DINOv2 object map / vs loss.
    One shared legend above the panels: arm colours, and line styles for (d).
    Data: /scratch/$USER/unimask_runs/analysis/dynamics_metrics.csv (scripts/analysis/dynamics_analysis.py)."""
    import pandas as pd
    from matplotlib.lines import Line2D
    df = pd.read_csv(ANALYSIS / "dynamics_metrics.csv")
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
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png", dpi=200); plt.close(fig)


def copy_analysis():
    for name in ("saliency_figure_dinov2", "dynamics_curves", "dynamics_examples"):
        for ext in (".pdf", ".png"):
            src = ANALYSIS / f"{name}{ext}"
            if src.exists():
                shutil.copy(src, FIG / f"{name}{ext}")
            else:
                print("missing (run the analysis first):", src)


if __name__ == "__main__":
    occlusion(); probe_epochs(); qualitative(); copy_analysis()
    print("wrote", sorted(p.name for p in FIG.iterdir()))
