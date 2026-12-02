"""Poster images: equations (mathtext) and the SegPool example rows.

    ~/.conda/envs/bound/bin/python results/poster/make_assets.py equations
    /scratch/$USER/.conda/envs/hpm_orig/bin/python results/poster/make_assets.py example

`example` needs the original-HPM-code env (it loads their model); it draws three
of the fixed rendering images from segpool's epoch-399 checkpoint with the same
code as scripts/render_hpm_orig.py, so it matches the run's own figures.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
ASSETS.mkdir(exist_ok=True)
INK = "#1B2A41"

EQUATIONS = {
    "eq_rec": r"$\mathcal{L}_{\mathrm{rec}} = \frac{1}{|M|}\sum_{i \in M}\,\Vert x_i - \hat{x}_i \Vert_2^2$",
    "eq_mask": r"$M_t = \mathrm{top}_{\alpha_t k}\,(s) \;\cup\; \mathrm{rand}_{(1-\alpha_t)k}, \qquad k = 147 \;\mathrm{of}\; N = 196$",
    "eq_pool": r"$G_i = \frac{1}{|P_i|}\sum_{p \in P_i} \bar{\ell}_{R(p)}, \qquad \bar{\ell}_R = \mathrm{mean}\{\ell(q) : q \in R,\ q\ \mathrm{masked}\}$",
    "eq_target_flat": r"$T_i = \lambda\,G_i + (1-\lambda)\,\ell_i \;\;(i \in M), \qquad T_i = G_i \;\;(i \notin M)$",
    "eq_rank": r"$\mathcal{L}_{\mathrm{rank}} = -\sum_{i,j}\,\left[\,y_{ij}\log\sigma(s_i - s_j) + (1-y_{ij})\log\left(1-\sigma(s_i - s_j)\right)\right], \quad y_{ij} = \mathbb{1}[T_i > T_j]$",
    "eq_total": r"$\mathcal{L} = \mathcal{L}_{\mathrm{rec}} + \mathcal{L}_{\mathrm{rank}}$",
    "eq_hpm": r"$y_{ij} = \mathbb{1}[\ell_i > \ell_j]$",
    "eq_seg": r"$y_{ij} = \mathbb{1}[T_i > T_j]$",
}


def equations():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["mathtext.fontset"] = "cm"
    sizes = {}
    for name, tex in EQUATIONS.items():
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, tex, fontsize=40, color=INK)
        path = ASSETS / f"{name}.png"
        fig.savefig(path, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        from PIL import Image
        w, h = Image.open(path).size
        sizes[name] = [w / 300, h / 300]          # inches at 300 dpi; the builder scales
    (ASSETS / "equations.json").write_text(json.dumps(sizes, indent=1))
    print("equations:", {k: [round(x, 2) for x in v] for k, v in sizes.items()})


def example():
    repo = HERE.parents[1]
    sys.path.insert(0, str(repo / "scripts"))
    import render_hpm_orig as r                    # puts baselines/hpm and the repo on sys.path
    import torch
    import matplotlib.pyplot as plt
    from engine.visualize import segpool_figure
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "baselines" / "hpm"))
    from segpool_target import pooled_loss_ground_truth   # moved 2026-11-26, unchanged

    ckpt = r.run_dir("segpool") / "mae_vit_base_patch16_dec512d8b_segpool_stl10_ep500_0399.pth"
    dataset = r.fixed_dataset()
    stride = len(dataset) // 256
    rows = [1, 4, 7]                                # poodle, turtle, propeller in the run's figures
    model, ema, epoch = r.load("segpool", ckpt)
    with torch.no_grad():
        images, fallback, labels = r.fixed_batch(dataset, [k * stride for k in range(8)])
        mask = r.decide_masks("segpool", ema, images, fallback, epoch, 500, seed=0)
        images, mask, labels = images[rows], mask[rows], labels[rows]
        outs = model(images, mask=mask)
        k = int(outs["mask_num"])
        target_px = model.patchify(images)[mask].reshape(len(rows), k, -1)
        loss_masked = ((outs["pix_pred"][:, -k:] - target_px) ** 2).mean(dim=-1)
        loss = torch.zeros(mask.shape)
        loss[mask] = loss_masked.reshape(-1)
        target, valid = pooled_loss_ground_truth(loss, labels, mask, r.PATCH, shrinkage=0.5)
    fig = segpool_figure(images, labels, mask, loss, target, valid, r.PATCH, 0.5,
                         segmenter="SAM 2", max_samples=len(rows), clip_quantile=r.CLIP)
    fig._suptitle.set_visible(False) if fig._suptitle else None
    path = ASSETS / "segpool_example.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("example:", path, "epoch", epoch)


if __name__ == "__main__":
    {"equations": equations, "example": example}[sys.argv[1]]()
