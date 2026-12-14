"""How heavy-tailed is HPM's per-patch reconstruction loss? (the "27 times the median" of Sec. III)

    python scripts/analysis/patch_loss_tail.py --out $SEGPOOL_RUNS/analysis/patch_loss_tail.json

Runs in the pre-training environment on one GPU. For the seed-0 MAE and HPM encoders at epochs 100 and
500, on 1024 fixed STL-10 crops: the per-patch pixel MSE of the 147 masked patches under a random mask
and, for HPM, under its own mask. Reports quartiles over images of max/median and p99/median. The
paper's number is the median of max/median for HPM, epoch 500, own mask.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoints as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    dev = torch.device("cuda")
    ds = R.fixed_dataset()
    N, B = 1024, 64
    stride = len(ds) // N
    idx = [k * stride for k in range(N)]
    res = {}
    for arm in ("mae", "hpm"):
        for e in (99, 499):
            model, ema, epoch = R.load(arm, R.checkpoint(arm, e))
            model.to(dev)
            if ema is not None: ema.to(dev)
            for source in (("random", "own") if arm == "hpm" else ("random",)):
                ratios_max, ratios_p99, allloss = [], [], []
                for s in range(0, N, B):
                    images, fallback, _ = R.fixed_batch(ds, idx[s:s + B])
                    images, fallback = images.to(dev), fallback.to(dev)
                    with torch.no_grad():
                        mask = fallback if source == "random" else R.decide_masks(arm, ema, images, fallback, epoch, 500, seed=s)
                        outs = model(images, mask=mask)
                        k = int(outs["mask_num"])
                        tgt = model.patchify(images)[mask].reshape(images.shape[0], k, -1)
                        l = ((outs["pix_pred"][:, -k:].float() - tgt) ** 2).mean(-1)      # (B, k)
                    med = l.median(1).values
                    ratios_max += (l.max(1).values / med).tolist()
                    ratios_p99 += (torch.quantile(l, 0.99, dim=1) / med).tolist()
                    allloss.append(l.flatten().cpu())
                al = torch.cat(allloss)
                q = lambda v: [float(np.percentile(v, p)) for p in (25, 50, 75)]
                res[f"{arm}_e{e + 1}_{source}"] = {
                    "per_image_max_over_median_q25_50_75": q(ratios_max),
                    "per_image_p99_over_median_q25_50_75": q(ratios_p99),
                    "pooled_max_over_median": float(al.max() / al.median()),
                    "pooled_p99_over_median": float(torch.quantile(al, 0.99) / al.median())}
                print(f"{arm} epoch {e + 1} {source:6s}", json.dumps(res[f'{arm}_e{e + 1}_{source}']))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
