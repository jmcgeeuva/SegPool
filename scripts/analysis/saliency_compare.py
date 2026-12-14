"""Stage 2 of the poster-feedback analysis: does the mask predictor look where a classifier or a strong
self-supervised model looks?

Input: the .npz from scripts/analysis/dump_predictor_maps.py (stage 1, hpm_orig env).
Run with the `bound` env (torch 2.5, transformers >= 4.56):
    ~/.conda/envs/bound/bin/python scripts/analysis/saliency_compare.py \
        --maps /scratch/$USER/unimask_runs/analysis/predictor_maps_e499.npz --dino dinov3   # or dinov2

Reference maps, all brought to the 14x14 patch grid of the masked autoencoders:
  gradcam    Grad-CAM (Selvaraju et al. 2017) of an ImageNet-supervised ResNet-50 (torchvision
             IMAGENET1K_V2), layer4, for its top-1 class: where class evidence is.
  dino_cls   cosine similarity between the final CLS token and each patch token of a DINO model
             (dinov3 = facebook/dinov3-vitb16-pretrain-lvd1689m, gated on Hugging Face;
             dinov2 = facebook/dinov2-with-registers-base as a stand-in). Patch tokens only, registers
             dropped; the DINOv2 16x16 grid is area-resampled to 14x14.
  center     negative distance from the image centre: a content-free control. STL-10 objects are
             mostly centred, so any map that just prefers the middle scores well against both references.

Compared maps: the HPM and SegPool predictor outputs (EMA teacher, full image), the per-patch loss is NOT
used (it exists only on masked patches). Also the CLS-patch cosine of our own encoders (MAE, HPM, SegPool),
for the reviewer suggestion "cosine similarity of CLS to the patches". Caveat: MAE-style pre-training puts no
loss on the CLS token, so "GAP-cos" (cosine of the mean patch token to each patch) is reported alongside.

Metrics per image, then mean and 95% bootstrap CI over images (1000 resamples, fixed seed):
  spearman   rank correlation over the 196 patches
  spearman | centre  the same with the centre prior partialled out: what a map shares with the reference
             beyond "the object is in the middle"
  top25 IoU  IoU of the top-49 patch sets (49 = 25% of patches); chance = 49 / (196*2 - 49) ~ 0.143
Paired SegPool - HPM differences with the same bootstrap.

Outputs next to --maps: saliency_summary.md, saliency_per_image.csv, saliency_figure.png/.pdf
(image | SAM 2 regions | HPM predictor | SegPool predictor | Grad-CAM | DINO CLS-cos | SegPool mask | SegPool
reconstruction).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
G = 14
DINO = {"dinov3": "facebook/dinov3-vitb16-pretrain-lvd1689m", "dinov2": "facebook/dinov2-with-registers-base"}


def to_grid(m: torch.Tensor) -> np.ndarray:
    """(B, h, w) map -> (B, 196) on the 14x14 grid by area averaging."""
    m = m.float().unsqueeze(1)
    if m.shape[-1] != G:
        m = F.interpolate(m, size=(224, 224), mode="bilinear", align_corners=False)
        m = F.adaptive_avg_pool2d(m, G)
    return m.flatten(1).numpy()


def gradcam(images: torch.Tensor, device, bs=32) -> np.ndarray:
    from torchvision.models import ResNet50_Weights, resnet50
    net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).eval().to(device)
    feats = {}
    net.layer4.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    out = []
    for s in range(0, len(images), bs):
        x = images[s:s + bs].to(device)
        logits = net(x); a = feats["a"]
        top = logits.argmax(1)
        g, = torch.autograd.grad(logits.gather(1, top[:, None]).sum(), a)
        w = g.mean((2, 3), keepdim=True)
        cam = F.relu((w * a).sum(1)).detach().cpu()                  # (B, 7, 7)
        out.append(to_grid(cam))
    return np.concatenate(out)


@torch.no_grad()
def dino_cls(images: torch.Tensor, which: str, device, bs=32) -> np.ndarray:
    from transformers import AutoModel
    net = AutoModel.from_pretrained(DINO[which]).eval().to(device)
    nreg = getattr(net.config, "num_register_tokens", 0)
    patch = net.config.patch_size; side = 224 // patch
    out = []
    for s in range(0, len(images), bs):
        h = net(pixel_values=images[s:s + bs].to(device)).last_hidden_state
        cls, pt = h[:, :1], h[:, 1 + nreg:]
        assert pt.shape[1] == side * side, (pt.shape, side)
        cos = F.cosine_similarity(cls, pt, dim=-1).reshape(-1, side, side).cpu()
        out.append(to_grid(cos))
    return np.concatenate(out)


def center_map(n: int) -> np.ndarray:
    yy, xx = np.mgrid[0:G, 0:G] + 0.5
    return np.tile(-np.hypot(yy - G / 2, xx - G / 2).reshape(1, -1), (n, 1))


def partial_spearman(x, y, c):
    """Spearman correlation of x and y with the centre prior c partialled out (on ranks)."""
    from scipy.stats import rankdata
    rx, ry, rc = rankdata(x), rankdata(y), rankdata(c)
    r = np.corrcoef([rx, ry, rc]); xy, xc, yc = r[0, 1], r[0, 2], r[1, 2]
    return (xy - xc * yc) / np.sqrt(max((1 - xc ** 2) * (1 - yc ** 2), 1e-12))


def per_image(a: np.ndarray, b: np.ndarray, k=49):
    rho = np.array([spearmanr(x, y)[0] for x, y in zip(a, b)])
    ta, tb = np.argsort(-a, 1)[:, :k], np.argsort(-b, 1)[:, :k]
    inter = np.array([len(np.intersect1d(x, y)) for x, y in zip(ta, tb)])
    return rho, inter / (2 * k - inter)


def boot(v: np.ndarray, n=1000):
    rng = np.random.default_rng(0)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return f"{v.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"


def figure(z, ref, rows, path, dino_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    img = (torch.from_numpy(z["images"][rows]).float() * STD + MEAN).clamp(0, 1).permute(0, 2, 3, 1).numpy()
    rec = (torch.from_numpy(z["segpool_recon"][rows]).float() * STD + MEAN).clamp(0, 1).permute(0, 2, 3, 1).numpy()
    rng = np.random.default_rng(0); pal = ListedColormap(rng.random((4096, 3)))
    cols = [("image", None), ("SAM 2 regions", None), ("HPM predictor", z["hpm_score"]), ("SegPool predictor", z["segpool_score"]),
            ("Grad-CAM (ResNet-50)", ref["gradcam"]), (f"{dino_name} CLS-patch cos", ref["dino_cls"]),
            ("SegPool mask", None), ("SegPool reconstruction", None)]
    fig, ax = plt.subplots(len(rows), len(cols), figsize=(2.0 * len(cols), 2.0 * len(rows)))
    for r, i in enumerate(rows):
        for c, (name, m) in enumerate(cols):
            a = ax[r, c]; a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(name, fontsize=8)
            if name == "image":
                a.imshow(img[r])
            elif name.startswith("SAM"):
                a.imshow(z["labels"][i] % 4096, cmap=pal, interpolation="nearest")
            elif name == "SegPool mask":
                mk = z["segpool_mask"][i].reshape(G, G).astype(float)
                shade = np.kron(mk, np.ones((16, 16)))[..., None]
                a.imshow(img[r] * (1 - 0.7 * shade) + 0.5 * 0.7 * shade)
            elif name.startswith("SegPool recon"):
                a.imshow(rec[r])
            else:
                a.imshow(img[r]); a.imshow(m[i].reshape(G, G), cmap="magma", alpha=0.6,
                                          extent=(0, 224, 224, 0), interpolation="nearest")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight"); fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=Path, required=True)
    ap.add_argument("--dino", choices=list(DINO), default="dinov3")
    ap.add_argument("--rows", type=int, nargs="+", default=[0, 1, 2, 4, 6, 7])
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    z = dict(np.load(a.maps))
    images = torch.from_numpy(z["images"]).float(); n = len(images)
    ref = {"gradcam": gradcam(images, dev), "dino_cls": dino_cls(images, a.dino, dev), "center": center_map(n)}
    maps = {"HPM predictor": z["hpm_score"], "SegPool predictor": z["segpool_score"],
            "MAE CLS-cos (own encoder)": z["mae_clscos"], "HPM CLS-cos (own encoder)": z["hpm_clscos"],
            "SegPool CLS-cos (own encoder)": z["segpool_clscos"],
            "MAE GAP-cos (own encoder)": z["mae_gapcos"], "HPM GAP-cos (own encoder)": z["hpm_gapcos"],
            "SegPool GAP-cos (own encoder)": z["segpool_gapcos"], "center prior": ref["center"],
            f"{a.dino} CLS-cos": ref["dino_cls"]}
    rows, per = [], {}
    for rname in ("gradcam", "dino_cls"):
        for mname, m in maps.items():
            if mname.startswith(a.dino) and rname == "dino_cls":
                continue
            rho, iou = per_image(m, ref[rname])
            prho = (np.full(n, np.nan) if mname == "center prior" else
                    np.array([partial_spearman(x, y, ref["center"][0]) for x, y in zip(m, ref[rname])]))
            per[(mname, rname)] = (rho, iou, prho)
            rows.append({"reference": "Grad-CAM" if rname == "gradcam" else f"{a.dino} CLS-cos", "map": mname,
                         "spearman": boot(rho), "spearman | centre": "" if mname == "center prior" else boot(prho),
                         "top-25% IoU": boot(iou)})
    paired = []
    for rname in ("gradcam", "dino_cls"):
        for metric, k in (("spearman", 0), ("top-25% IoU", 1), ("spearman | centre", 2)):
            d = per[("SegPool predictor", rname)][k] - per[("HPM predictor", rname)][k]
            e = per[("SegPool CLS-cos (own encoder)", rname)][k] - per[("HPM CLS-cos (own encoder)", rname)][k]
            paired.append({"reference": rname, "metric": metric, "SegPool - HPM predictor": boot(d),
                           "SegPool - HPM encoder CLS-cos": boot(e)})
    out = a.maps.parent
    pd.DataFrame({f"{m}|{r}|{s}": v[i] for (m, r), v in per.items() for i, s in enumerate(("rho", "iou", "prho"))}).to_csv(
        out / "saliency_per_image.csv", index_label="image")
    md = [f"# Predictor and CLS maps vs Grad-CAM and {a.dino} CLS-patch similarity\n",
          f"{n} fixed STL-10 images (scripts/analysis/dump_predictor_maps.py), original-HPM-code checkpoints at epoch "
          f"{int(z['segpool_epoch'])}. Mean over images with 95% bootstrap CI. Top-25% IoU chance level ~0.143.\n",
          pd.DataFrame(rows).to_markdown(index=False), "\n## Paired differences (same images)\n",
          pd.DataFrame(paired).to_markdown(index=False)]
    (out / "saliency_summary.md").write_text("\n".join(md) + "\n")
    figure(z, ref, a.rows, out / f"saliency_figure_{a.dino}", a.dino)
    print("\n".join(md))


if __name__ == "__main__":
    main()
