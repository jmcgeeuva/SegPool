"""Training dynamics, stage 2: how the loss profile, the predictor and the mask change over training.

Input: the .npz from scripts/analysis/dump_dynamics.py. Run with the `bound` env:
    ~/.conda/envs/bound/bin/python scripts/analysis/dynamics_analysis.py --maps /scratch/$USER/unimask_runs/analysis/dynamics.npz

Patch categories (fixed per image, model-independent of the three arms):
  object      top 25% of patches by DINOv2-reg CLS-patch cosine (a strong external objectness proxy)
  background  bottom 50% by the same map
  texture q   quartile of the patch's pixel standard deviation (over all patches of all images)

Per arm and checkpoint (epochs 99..499), loss maps are under 4 COMMON random masks (see dump_dynamics.py):
  loss            mean per-patch MSE
  tail p99/med    per image, 99th percentile / median of the loss map (how spiky the profile is)
  Moran's I       spatial autocorrelation of the loss map, 4-neighbour (1 = smooth blobs, 0 = salt-and-pepper)
  region R2       share of the per-image loss variance explained by SAM 2 regions (patch -> its majority region)
  obj / bg loss   mean loss on object and on background patches, and their ratio
  texture q1..q4  mean loss per texture quartile
Predictor (hpm, segpool), per image Spearman:
  pred~loss       predictor score vs that checkpoint's loss map (does it predict where the loss is?)
  pred~region loss  the same against the loss map averaged within SAM 2 regions (SegPool's training target is
                  region-pooled, HPM's is per patch, so each predictor is judged on both)
  pred~object     predictor score vs the DINO object map
  pred stability  score at epoch e vs the next checkpoint
Mask (the arm's own, curriculum applied):
  mask on object  share of masked patches that are object patches (chance = 25%)
  hard set        the top alpha*147 patches by predictor score (alpha = (e+1)/500*0.5, the predictor-chosen part):
                  share on object, and mean 4-connected component size (1 = scattered patches, larger = blobs)
Also the training curves (train_loss, train_loss_learn) from results/final/orig_stl10/*/pretrain/*_log.txt.

Outputs next to --maps: dynamics_summary.md, dynamics_metrics.csv, dynamics_curves.{png,pdf},
dynamics_examples.{png,pdf}.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import label as cc_label
from scipy.stats import spearmanr

import saliency_compare as sc

REPO = Path(__file__).resolve().parents[2]
ARMS = {"mae": "MAE (random)", "hpm": "HPM", "segpool": "SegPool (ours)"}
COLORS = {"mae": "#8c8c8c", "hpm": "#3b75af", "segpool": "#d1495b"}
G, L, K = 14, 196, 147


def boot(v, n=1000):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    rng = np.random.default_rng(0)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return v.mean(), *np.percentile(bs, [2.5, 97.5])


def fill(m):
    m = m.copy(); bad = ~np.isfinite(m)
    m[bad] = np.nanmean(m); return m


def moran(m):
    x = fill(m).reshape(G, G); z = x - x.mean()
    num = (z[:, 1:] * z[:, :-1]).sum() + (z[1:] * z[:-1]).sum()
    w = 2 * (G * (G - 1))
    return (L / w) * num / max((z ** 2).sum(), 1e-12)


def patch_regions(labels):
    """(N, 224, 224) -> (N, 196) majority SAM 2 region per patch."""
    lab = labels.reshape(len(labels), G, 16, G, 16).transpose(0, 1, 3, 2, 4).reshape(len(labels), L, 256)
    return np.array([[np.bincount(p).argmax() for p in im] for im in lab])


def region_r2(m, reg):
    x = fill(m); s = pd.Series(x).groupby(reg)
    between = (s.transform("mean") - x.mean()) ** 2
    return between.sum() / max(((x - x.mean()) ** 2).sum(), 1e-12)


def mean_component(sel):
    lab, n = cc_label(sel.reshape(G, G))
    return sel.sum() / max(n, 1)


def train_curves():
    out = {}
    for arm in ARMS:
        f = glob.glob(str(REPO / f"results/final/orig_stl10/{arm}/pretrain/*_log.txt"))[0]
        out[arm] = pd.DataFrame([json.loads(l) for l in open(f) if l.strip()])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--maps", type=Path, required=True); a = ap.parse_args()
    z = dict(np.load(a.maps)); epochs = [int(e) for e in z["epochs"]]
    images = torch.from_numpy(z["images"]).float(); n = len(images)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    obj_map = sc.dino_cls(images, "dinov2", dev)                     # (N, 196)
    rank = obj_map.argsort(1).argsort(1)
    obj, bg = rank >= L - 49, rank < L // 2
    px = (images * sc.STD + sc.MEAN).numpy().reshape(n, 3, G, 16, G, 16)
    tex = px.std(axis=(1, 3, 5)).reshape(n, L)
    tq = np.digitize(tex, np.quantile(tex, [0.25, 0.5, 0.75]))       # 0..3
    reg = patch_regions(z["labels"])

    rows, per_img = [], {}
    for arm in ARMS:
        for i, e in enumerate(epochs):
            Lm = z[f"{arm}_e{e}_loss"]; M = z[f"{arm}_e{e}_mask"]
            r = {"arm": arm, "epoch": e, "alpha": (e + 1) / 500 * 0.5}
            r["loss"] = np.nanmean(Lm)
            r["tail p99/med"] = np.nanmean([np.nanpercentile(x, 99) / np.nanmedian(x) for x in Lm])
            mi = np.array([moran(x) for x in Lm]); r["Moran's I"] = mi.mean(); per_img[(arm, e, "moran")] = mi
            rr = np.array([region_r2(x, g) for x, g in zip(Lm, reg)]); r["region R2"] = rr.mean(); per_img[(arm, e, "r2")] = rr
            r["obj loss"], r["bg loss"] = np.nanmean(np.where(obj, Lm, np.nan)), np.nanmean(np.where(bg, Lm, np.nan))
            r["obj/bg"] = r["obj loss"] / r["bg loss"]
            for q in range(4):
                r[f"texture q{q + 1}"] = np.nanmean(np.where(tq == q, Lm, np.nan))
            r["mask on object"] = (M & obj).sum(1).mean() / K
            if arm != "mae":
                S = z[f"{arm}_e{e}_score"]
                pl = np.array([spearmanr(s, fill(x))[0] for s, x in zip(S, Lm)])
                po = np.array([spearmanr(s, o)[0] for s, o in zip(S, obj_map)])
                pooled = [pd.Series(fill(x)).groupby(g).transform("mean").values for x, g in zip(Lm, reg)]
                pr = np.array([spearmanr(s, x)[0] for s, x in zip(S, pooled)])
                r["pred~loss"], r["pred~object"], r["pred~region loss"] = pl.mean(), po.mean(), pr.mean()
                per_img[(arm, e, "pred~region loss")] = pr
                per_img[(arm, e, "pred~loss")], per_img[(arm, e, "pred~object")] = pl, po
                if i + 1 < len(epochs):
                    S2 = z[f"{arm}_e{epochs[i + 1]}_score"]
                    r["pred stability"] = np.mean([spearmanr(s, t)[0] for s, t in zip(S, S2)])
                kh = int(K * r["alpha"])
                hard = np.zeros_like(M); top = np.argsort(-S, 1)[:, :kh]
                np.put_along_axis(hard, top, True, 1)
                r["hard on object"] = (hard & obj).sum(1).mean() / max(kh, 1)
                r["hard blob size"] = np.mean([mean_component(h) for h in hard])
            rows.append(r)
    df = pd.DataFrame(rows)
    out = a.maps.parent
    df.to_csv(out / "dynamics_metrics.csv", index=False)

    # paired SegPool - HPM on per-image metrics at the first and last checkpoint
    paired = []
    for met in ("moran", "r2", "pred~loss", "pred~region loss", "pred~object"):
        for e in (epochs[0], epochs[-1]):
            if (("hpm", e, met) in per_img) and (("segpool", e, met) in per_img):
                m_, lo, hi = boot(per_img[("segpool", e, met)] - per_img[("hpm", e, met)])
                paired.append({"metric": met, "epoch": e, "SegPool - HPM": f"{m_:+.3f} [{lo:+.3f}, {hi:+.3f}]"})
    for arm in ARMS:   # change from first to last checkpoint, per arm
        for met in ("moran", "r2"):
            m_, lo, hi = boot(per_img[(arm, epochs[-1], met)] - per_img[(arm, epochs[0], met)])
            paired.append({"metric": f"{met} change {epochs[0]}->{epochs[-1]}", "epoch": arm,
                           "SegPool - HPM": f"{m_:+.3f} [{lo:+.3f}, {hi:+.3f}]"})
    cols = ["arm", "epoch", "alpha", "loss", "tail p99/med", "Moran's I", "region R2", "obj loss", "bg loss", "obj/bg",
            "texture q1", "texture q4", "mask on object", "pred~loss", "pred~region loss", "pred~object", "pred stability",
            "hard on object", "hard blob size"]
    md = ["# Training dynamics (original HPM code, STL-10, 256 fixed images)\n",
          "Loss maps under 4 common random masks; categories from DINOv2 CLS map, pixel std and SAM 2. "
          "Chance for 'on object' = 0.25.\n", df[cols].round(4).to_markdown(index=False),
          "\n## Paired differences, mean [95% bootstrap CI over images]\n", pd.DataFrame(paired).to_markdown(index=False)]
    (out / "dynamics_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    curves_figure(df, train_curves(), out / "dynamics_curves")
    examples_figure(z, epochs, out / "dynamics_examples")


def curves_figure(df, tc, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 6))
    a0 = ax[0, 0]
    for arm in ARMS:
        a0.plot(tc[arm].epoch, tc[arm].train_loss, color=COLORS[arm], label=ARMS[arm], lw=1)
    t = a0.twinx(); e = np.arange(500); t.plot(e, (e + 1) / 500 * 0.5, "k--", lw=0.8); t.set_ylabel(r"hard fraction $\alpha$")
    a0.set_title("(a) training loss (own masks)"); a0.set_xlabel("epoch"); a0.set_ylim(0, 0.6); a0.legend(fontsize=7)
    panels = [("loss", "(b) loss, common random masks"), ("Moran's I", "(c) spatial smoothness of loss (Moran's I)"),
              ("region R2", "(d) loss variance explained by SAM 2 regions"), ("obj/bg", "(e) object / background loss"),
              (None, "(f) predictor vs object map / vs loss")]
    for (col, title), axx in zip(panels, [ax[0, 1], ax[0, 2], ax[1, 0], ax[1, 1], ax[1, 2]]):
        for arm in ARMS:
            d = df[df.arm == arm]
            if col is not None:
                axx.plot(d.epoch, d[col], "o-", color=COLORS[arm], label=ARMS[arm], ms=3)
            elif arm != "mae":
                axx.plot(d.epoch, d["pred~object"], "o-", color=COLORS[arm], label=f"{ARMS[arm]}: vs object", ms=3)
                axx.plot(d.epoch, d["pred~loss"], "s--", color=COLORS[arm], label=f"{ARMS[arm]}: vs loss", ms=3)
        axx.set_title(title, fontsize=9); axx.set_xlabel("epoch")
        if col is None:
            axx.legend(fontsize=6); axx.set_ylabel("Spearman")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=170); fig.savefig(path.with_suffix(".pdf")); plt.close(fig)


def examples_figure(z, epochs, path, idx=(0, 4)):
    idx = tuple(i for i in idx if i < len(z["images"])) or (0,)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img = (torch.from_numpy(z["images"][list(idx)]).float() * sc.STD + sc.MEAN).clamp(0, 1).permute(0, 2, 3, 1).numpy()
    kinds = [("hpm", "score", "HPM predictor"), ("segpool", "score", "SegPool predictor"),
             ("segpool", "mask", "SegPool mask"), ("hpm", "loss", "HPM loss"), ("segpool", "loss", "SegPool loss")]
    fig, ax = plt.subplots(len(idx) * len(kinds), len(epochs) + 1, figsize=(1.55 * (len(epochs) + 1), 1.55 * len(idx) * len(kinds)))
    for b, i in enumerate(idx):
        for r, (arm, what, name) in enumerate(kinds):
            row = b * len(kinds) + r
            ax[row, 0].imshow(img[b]); ax[row, 0].set_ylabel(name, fontsize=7)
            for c, e in enumerate(epochs):
                a_ = ax[row, c + 1]; m = z[f"{arm}_e{e}_{what}"][i].astype(float)
                if what == "mask":
                    sh = np.kron(m.reshape(G, G), np.ones((16, 16)))[..., None]
                    a_.imshow(img[b] * (1 - 0.7 * sh) + 0.35 * sh)
                else:
                    if what == "loss":
                        m = np.minimum(fill(m), np.nanpercentile(m, 99))
                    a_.imshow(m.reshape(G, G), cmap="magma", interpolation="nearest")
                if row == 0:
                    a_.set_title(f"epoch {e + 1}\n" + r"$\alpha$=" + f"{(e + 1) / 1000:.2f}", fontsize=7)
    for a_ in ax.flat:
        a_.set_xticks([]); a_.set_yticks([])
    fig.tight_layout(pad=0.3)
    fig.savefig(path.with_suffix(".png"), dpi=170); fig.savefig(path.with_suffix(".pdf")); plt.close(fig)


if __name__ == "__main__":
    main()
