"""How heavy-tailed is the per-patch reconstruction loss in HPM's recipe?

    python scripts/analysis/patch_loss_tail.py      (hpm_orig env, 1 GPU)

For the seed-0 MAE and HPM encoders (HPM's code, STL-10) at epochs 100 and 500, on 1024 fixed STL-10
training crops: per-patch raw-pixel MSE (their loss, norm_pix_loss off) over the 147 masked patches,
under (a) a random 75% mask and (b) for HPM, the mask HPM itself chooses. Per image we take
max / median and p99 / median of the masked-patch losses (p99 over the batch's patches pooled is also
given), and report the median and IQR over images.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_hpm_orig as R  # noqa: E402  (their models, the fixed-crop dataset, load / decide_masks)

OUT = Path("/scratch/tkg5kq/unimask_runs/analysis/patch_loss_tail")
dev = torch.device("cuda")
ds = R.fixed_dataset()
N, B = 1024, 64
stride = len(ds) // N
idx = [k * stride for k in range(N)]
res = {}
for arm in ("mae", "hpm"):
    for e in (99, 499):
        path = R.run_dir(arm) / f"{R.MODEL}_{arm}_stl10_ep500_{e:04d}.pth"
        model, ema, epoch = R.load(arm, path)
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
OUT.mkdir(parents=True, exist_ok=True)
json.dump(res, open(OUT / "patch_loss_tail.json", "w"), indent=1)
