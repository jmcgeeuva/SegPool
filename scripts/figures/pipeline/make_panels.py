"""Image panels of the method figure (assets/*.png), computed from the trained SegPool model.

    python scripts/figures/pipeline/make_panels.py --maps $SEGPOOL_RUNS/analysis/predictor_maps_e499.npz
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from segpool.target import pooled_loss_ground_truth  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--maps", type=Path, required=True, help="predictor_maps_e499.npz")
ap.add_argument("--row", type=int, default=0, help="image index; 0 = first image of the qualitative figure")
ap.add_argument("--shrinkage", type=float, default=0.5)
args = ap.parse_args()

z = np.load(args.maps)
i = args.row
mean, std = np.array([0.485, 0.456, 0.406])[:, None, None], np.array([0.229, 0.224, 0.225])[:, None, None]
img = np.clip(z["images"][i].astype(np.float32) * std + mean, 0, 1).transpose(1, 2, 0)
labels = z["labels"][i]
mask = z["segpool_mask"][i]                       # (196,) True = masked
loss = z["segpool_loss"][i]                       # (196,) per-patch loss on masked patches, 0 elsewhere

T, valid = pooled_loss_ground_truth(torch.from_numpy(loss)[None], torch.from_numpy(labels)[None].long(),
                                    torch.from_numpy(mask)[None], 16, shrinkage=args.shrinkage)
T, valid = T[0].numpy().reshape(14, 14), valid[0].numpy().reshape(14, 14)

out = HERE / "assets"
out.mkdir(exist_ok=True)
GREY = np.array([0.62, 0.64, 0.67])
up = lambda a: np.kron(a, np.ones((16, 16)))


def save(arr, name):
    plt.imsave(out / f"{name}.png", arr)


def grid(a):
    """Thin white patch grid."""
    a = a.copy()
    a[::16, :, :] = a[::16, :, :] * 0.6 + 0.4
    a[:, ::16, :] = a[:, ::16, :] * 0.6 + 0.4
    return a


save(grid(img), "image")
# predictor score s (SegPool, EMA full-image scores), overlaid like Fig. 1
score = z["segpool_score"][i].reshape(14, 14)
sn = (score - score.min()) / (score.max() - score.min() + 1e-9)
heat_s = plt.get_cmap("magma")(np.kron(sn, np.ones((16, 16))))[..., :3]
save(grid(0.35 * img + 0.65 * heat_s), "score")
sh = up(mask.reshape(14, 14))[..., None]
save(grid(img * (1 - 0.75 * sh) + 0.5 * 0.75 * sh), "masked")
rng = np.random.default_rng(0)
pal = rng.random((int(labels.max()) + 1, 3)) * 0.8 + 0.2
save(pal[labels], "sam2")

vmax = float(np.quantile(np.concatenate([T[valid], loss[mask]]), 0.99))    # one colour scale for both maps
cmap = plt.get_cmap("magma")
to_rgb = lambda a, keep: np.stack([up(np.where(keep, cmap(np.clip(a / vmax, 0, 1))[..., c], GREY[c])) for c in range(3)], -1)
save(grid(to_rgb(T, valid)), "target")                                          # pooled profile T (grey = no target)
save(grid(to_rgb(loss.reshape(14, 14), mask.reshape(14, 14))), "loss_masked")   # per-patch loss, masked patches only
print(f"row {i}: masked {mask.sum()}, patches with a target {valid.sum()}/196, vmax {vmax:.3f}")
