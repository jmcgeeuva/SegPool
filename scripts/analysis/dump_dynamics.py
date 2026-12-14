"""Training dynamics, stage 1: per-checkpoint maps for the ORIGINAL-HPM-code runs.

Question (poster feedback): with an easy-to-hard schedule, how does the loss profile change over training?
Does it smooth out? Does the model learn some areas and not others? What does the predictor pick at each stage?

For each arm (mae, hpm, segpool) and each saved checkpoint (epochs 99, 199, 299, 399, 499), on the same 256 fixed
STL-10 images and crops as scripts/analysis/render_hpm_orig.py / dump_predictor_maps.py:

  <arm>_e<E>_loss   (N, 196) per-patch MSE, averaged over K=4 COMMON random masks (75%, seeded per image, identical
                    for every arm and epoch). A shared mask makes the loss maps comparable: they measure what the
                    model can reconstruct, not which patches its own policy chose. A patch masked in none of the K
                    masks is NaN (P = 0.25^4 ~ 0.4%).
  <arm>_e<E>_score  (N, 196) the mask predictor's output (EMA teacher, full image)            [hpm, segpool]
  <arm>_e<E>_mask   (N, 196) bool, the arm's own mask at that epoch, curriculum applied
                    (HPM code: predicted-hard fraction alpha = (epoch+1)/500 * 0.5 of the 147 masked patches)
  <arm>_e<E>_recon  (16, 3, 224, 224) reconstruction under common mask 0, first 16 images (visible = input)
plus images, labels (SAM 2 regions) and common_masks (K, N, 196).

Run with the hpm_orig env on an Ampere GPU (torch 1.13 / cu117): sbatch scripts/slurm/dynamics.sbatch
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_hpm_orig as R  # noqa: E402

ARMS = ("mae", "hpm", "segpool")
EPOCHS = (99, 199, 299, 399, 499)
K, NREC, L = 4, 16, 196


def common_masks(n: int) -> torch.Tensor:
    out = torch.zeros(K, n, L, dtype=torch.bool)
    for i in range(n):
        for k in range(K):
            g = torch.Generator().manual_seed(10_000 * i + k)
            out[k, i, torch.randperm(L, generator=g)[: int(L * R.RATIO)]] = True
    return out


@torch.no_grad()
def patch_loss(model, x, mask):
    o = model(x, mask=mask); k = int(o["mask_num"])
    tgt = model.patchify(x)[mask].reshape(x.shape[0], k, -1)
    lm = ((o["pix_pred"][:, -k:] - tgt) ** 2).mean(-1)
    loss = torch.zeros(mask.shape, device=x.device); loss[mask] = lm.reshape(-1)
    return loss, o, k


@torch.no_grad()
def run(arm, epoch, images, fallback, cm, dev, bs):
    path = R.run_dir(arm) / f"{R.MODEL}_{arm}_stl10_ep500_{epoch:04d}.pth"
    model, ema, ep = R.load(arm, path)
    assert ep == epoch, (arm, epoch, ep)
    model = model.to(dev); ema = ema.to(dev) if ema is not None else None
    res = {"loss": [], "score": [], "mask": [], "recon": []}
    for s in range(0, len(images), bs):
        x, fb = images[s:s + bs].to(dev), fallback[s:s + bs].to(dev)
        if ema is not None:
            torch.manual_seed(s); np.random.seed(s)
            score = ema(x, mask=torch.zeros_like(fb))["loss_pred"]
            mask = ema.generate_mask(score, mask_ratio=R.RATIO, guide=True, epoch=epoch, total_epoch=500).bool()
            res["score"].append(score.float().cpu())
        else:
            mask = fb
        res["mask"].append(mask.cpu())
        tot, cnt = torch.zeros(len(x), L, device=dev), torch.zeros(len(x), L, device=dev)
        for k in range(K):
            m = cm[k, s:s + bs].to(dev)
            loss, o, nk = patch_loss(model, x, m)
            tot += loss; cnt += m.float()
            if k == 0 and s < NREC:
                pred = torch.empty_like(o["pix_pred"])
                pred[~m] = o["pix_pred"][:, :-nk].reshape(-1, pred.shape[-1])
                pred[m] = o["pix_pred"][:, -nk:].reshape(-1, pred.shape[-1])
                px = model.patchify(x).clone(); px[m] = pred[m]
                res["recon"].append(model.unpatchify(px)[: NREC - s].half().cpu())
        res["loss"].append(torch.where(cnt > 0, tot / cnt.clamp_min(1), torch.full_like(tot, float("nan"))).cpu())
    print(arm, epoch, "done", flush=True)
    return {k: torch.cat(v).numpy() for k, v in res.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = R.fixed_dataset()
    stride = len(dataset) // a.n
    images, fallback, labels = R.fixed_batch(dataset, [k * stride for k in range(a.n)])
    cm = common_masks(a.n)
    out = {"images": images.half().numpy(), "labels": labels.int().numpy(), "common_masks": cm.numpy(),
           "epochs": np.array(EPOCHS)}
    for arm in ARMS:
        for e in EPOCHS:
            out.update({f"{arm}_e{e}_{k}": v for k, v in run(arm, e, images, fallback, cm, dev, a.bs).items()})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
