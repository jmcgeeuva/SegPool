"""Stage 1 of the poster-feedback analysis (see scripts/analysis/saliency_compare.py for stage 2).

For the ORIGINAL-HPM-code runs (MAE, HPM, SegPool; STL-10, epoch 499 by default), on the same fixed
images and crops as scripts/analysis/render_hpm_orig.py, save per image:

  images      (N, 3, 224, 224) float16, ImageNet-normalised, exactly what the models saw
  labels      (N, 224, 224) int32 SAM 2 region ids (same crop and flip)
  <arm>_score (N, 196)  the mask predictor's output: the EMA teacher's loss_pred on the FULL image,
                        i.e. the score HPM/SegPool rank to pick the hard part of the mask (hpm, segpool only)
  <arm>_mask  (N, 196)  bool, the mask the arm would use at that epoch (curriculum applied; MAE = random)
  <arm>_loss  (N, 196)  per-patch MSE under that mask (0 on visible patches)
  <arm>_recon (N, 3, 224, 224) float16, reconstruction: visible patches = input, masked = decoder output
  <arm>_clscos (N, 196) cosine similarity between the encoder's final CLS token and each patch token,
                        full image visible (the "CLS vs patches" map, on our own encoders)
  <arm>_gapcos (N, 196) the same with the mean patch token in place of CLS (MAE puts no loss on CLS)

Run with the hpm_orig env (torch 1.13 / timm 0.3.2); CPU is enough for a few hundred images:
    PY=/scratch/$USER/.conda/envs/hpm_orig/bin/python
    $PY scripts/analysis/dump_predictor_maps.py --n 256 --out /scratch/$USER/unimask_runs/analysis/predictor_maps.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_hpm_orig as R  # noqa: E402  (also puts the repo root on sys.path)

ARMS = ("mae", "hpm", "segpool")


def checkpoint(arm: str, epoch: int) -> Path:
    return R.run_dir(arm) / f"{R.MODEL}_{arm}_stl10_ep500_{epoch:04d}.pth"


@torch.no_grad()
def run_arm(arm, path, images, fallback, total, bs):
    model, ema, epoch = R.load(arm, path)
    out = {k: [] for k in ("score", "mask", "loss", "recon", "clscos", "gapcos")}
    for s in range(0, len(images), bs):
        x, fb = images[s:s + bs], fallback[s:s + bs]
        if ema is not None:
            torch.manual_seed(s); np.random.seed(s)
            score = ema(x, mask=torch.zeros_like(fb))["loss_pred"]
            mask = ema.generate_mask(score, mask_ratio=R.RATIO, guide=True, epoch=epoch, total_epoch=total).bool()
            out["score"].append(score.float())
        else:
            mask = fb
        o = model(x, mask=mask); k = int(o["mask_num"])
        tgt = model.patchify(x)[mask].reshape(x.shape[0], k, -1)
        lm = ((o["pix_pred"][:, -k:] - tgt) ** 2).mean(-1)
        loss = torch.zeros(mask.shape); loss[mask] = lm.reshape(-1)
        pred = torch.empty_like(o["pix_pred"])                     # decoder order -> patch order
        pred[~mask] = o["pix_pred"][:, :-k].reshape(-1, pred.shape[-1])
        pred[mask] = o["pix_pred"][:, -k:].reshape(-1, pred.shape[-1])
        px = model.patchify(x).clone(); px[mask] = pred[mask]          # visible = input, masked = prediction
        out["recon"].append(model.unpatchify(px).half())
        h = model.forward_encoder(x, torch.zeros_like(mask))           # (B, 1 + 196, D), all patches visible
        out["clscos"].append(F.cosine_similarity(h[:, :1], h[:, 1:], dim=-1))
        out["gapcos"].append(F.cosine_similarity(h[:, 1:].mean(1, keepdim=True), h[:, 1:], dim=-1))
        out["mask"].append(mask); out["loss"].append(loss)
        print(arm, "epoch", epoch, f"{s + len(x)}/{len(images)}", flush=True)
    return {k: torch.cat(v).numpy() for k, v in out.items() if v}, epoch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--epoch", type=int, default=499)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dataset = R.fixed_dataset()
    stride = len(dataset) // a.n
    images, fallback, labels = R.fixed_batch(dataset, [k * stride for k in range(a.n)])  # same images as render_hpm_orig
    res = {"images": images.half().numpy(), "labels": labels.int().numpy()}
    for arm in ARMS:
        r, ep = run_arm(arm, checkpoint(arm, a.epoch), images, fallback, 500, a.bs)
        res.update({f"{arm}_{k}": v for k, v in r.items()}); res[f"{arm}_epoch"] = ep
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **res)
    print("wrote", a.out, {k: v.shape for k, v in res.items() if hasattr(v, "shape")})


if __name__ == "__main__":
    main()
