"""Is a hard patch hard because it is not learned yet, or because it cannot be?

    python scripts/analysis/loss_reducibility.py --run <random run dir> --out <prefix>

Every snapshot of one run is evaluated on the SAME images, the SAME view (the
whole image resized, no crop) and the SAME fixed random mask, so the only thing
that changes between columns is the checkpoint. Per masked patch it records the
model's own reconstruction loss (the training loss function, norm_pix and all).

Patches are binned into deciles of difficulty at one checkpoint (--bin-epoch),
and each bin's loss is followed across the others. The headline number is the
change BETWEEN TWO LATER checkpoints (--from-epoch -> --to-epoch): binning on a
noisy measurement and then comparing against that same measurement would show
the hardest bin improving by regression to the mean alone, whatever the truth.

If the hardest deciles barely improve while middle ones drop, the hardest
patches carry loss the model cannot remove -- masking them teaches little. Each
bin also reports its patches' high-frequency energy (mean |Laplacian| of the
greyscale source pixels), to test whether "hard" means "textured".

A random-mask run is the right subject: its checkpoints saw no policy, so no
patch was preferentially masked during training.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from data.datasets import IMAGENET_MEAN, IMAGENET_STD, build_dataset
from data.segcache import identity
from engine.pretrain import build_model, build_schedules
from models.masking.base import apply_mask


def high_frequency_energy(images: torch.Tensor, patch: int) -> torch.Tensor:
    """(B, 3, H, W) normalised -> (B, N) mean |Laplacian| of greyscale, per patch."""
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    grey = ((images * std + mean).clamp(0, 1) * torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    kernel = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3)
    lap = F.conv2d(grey, kernel, padding=1).abs()
    return F.avg_pool2d(lap, patch).flatten(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run directory holding epochNNNN.pt snapshots")
    parser.add_argument("--out", required=True, help="output prefix: writes <out>.json and <out>.png")
    parser.add_argument("--num-images", type=int, default=512)
    parser.add_argument("--split", default="pretrain")
    parser.add_argument("--bin-epoch", type=int, default=149)
    parser.add_argument("--from-epoch", type=int, default=199)
    parser.add_argument("--to-epoch", type=int, default=499)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run = Path(args.run)
    snapshots = sorted((int(re.search(r"epoch(\d+)", p.name).group(1)), p)
                       for p in run.glob("epoch*.pt"))
    epochs = [e for e, _ in snapshots]
    for needed in (args.bin_epoch, args.from_epoch, args.to_epoch):
        if needed not in epochs:
            raise SystemExit(f"epoch {needed} has no snapshot in {run}; have {epochs}")

    first = torch.load(snapshots[0][1], map_location="cpu", weights_only=False)
    cfg = first["config"]
    ratio, learned_fraction = build_schedules(cfg)
    model = build_model(cfg, ratio, learned_fraction).eval()
    img_size, patch = int(cfg["model"]["img_size"]), int(cfg["model"]["patch_size"])
    num_patches = (img_size // patch) ** 2
    k = ratio.num_masked(0, num_patches)
    del first

    base = build_dataset(cfg["data"]["name"], split=args.split, img_size=img_size,
                         root=cfg["data"].get("root"), transform=identity)
    rng = np.random.default_rng(args.seed)
    indices = sorted(rng.choice(len(base), args.num_images, replace=False).tolist())
    to_tensor = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    images = []
    for i in indices:
        item = base[i]
        images.append(to_tensor((item[0] if isinstance(item, (tuple, list)) else item).convert("RGB")))
    images = torch.stack(images)

    generator = torch.Generator().manual_seed(args.seed)
    order = torch.rand(len(indices), num_patches, generator=generator).argsort(dim=1)
    is_masked = torch.zeros(len(indices), num_patches, dtype=torch.bool)
    is_masked.scatter_(1, order[:, :k], True)
    hf = high_frequency_energy(images, patch)

    losses = {}
    for epoch, path in snapshots:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
        del payload
        per_patch = []
        with torch.no_grad():
            for start in range(0, len(indices), args.batch_size):
                x = images[start:start + args.batch_size]
                m = is_masked[start:start + args.batch_size]
                tokens = model.encoder.embed_patches(x)
                encoded = model.encoder.forward_tokens(apply_mask(tokens, m.float(), model.mask_token))
                pred = model.decoder(encoded)
                target, _, _ = model.build_target(x)
                _, loss = model._reconstruction_loss(pred, target, m)
                per_patch.append(loss)
        losses[epoch] = torch.cat(per_patch)
        print(f"epoch {epoch}: mean masked loss {losses[epoch][is_masked].mean():.4f}", flush=True)

    sel = is_masked
    bin_loss = losses[args.bin_epoch][sel]
    edges = torch.quantile(bin_loss, torch.linspace(0, 1, 11))
    decile = torch.bucketize(bin_loss, edges[1:-1])
    rows = []
    for d in range(10):
        inside = decile == d
        row = {"decile": d + 1, "patches": int(inside.sum()),
               "bin_loss_range": [float(edges[d]), float(edges[d + 1])],
               "hf_energy": float(hf[sel][inside].mean()),
               "loss": {e: float(losses[e][sel][inside].mean()) for e in epochs}}
        a, b = row["loss"][args.from_epoch], row["loss"][args.to_epoch]
        row["drop_abs"] = a - b
        row["drop_rel"] = (a - b) / a
        rows.append(row)
    # Irreducibility read directly: does bin difficulty predict improvement?
    diff = bin_loss.numpy()
    improvement = (losses[args.from_epoch][sel] - losses[args.to_epoch][sel]).numpy()
    rel_improvement = improvement / np.maximum(losses[args.from_epoch][sel].numpy(), 1e-8)
    result = {"run": str(run), "epochs": epochs, "images": len(indices), "k": k,
              "bin_epoch": args.bin_epoch, "from_epoch": args.from_epoch, "to_epoch": args.to_epoch,
              "spearman_difficulty_vs_abs_drop": float(_spearman(diff, improvement)),
              "spearman_difficulty_vs_rel_drop": float(_spearman(diff, rel_improvement)),
              "spearman_difficulty_vs_hf": float(_spearman(diff, hf[sel].numpy())),
              "deciles": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out + ".json").write_text(json.dumps(result, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    cmap = plt.get_cmap("viridis")
    for row in rows:
        axes[0].plot(epochs, [row["loss"][e] for e in epochs], marker="o", ms=3,
                     color=cmap(row["decile"] / 10), label=f"D{row['decile']}")
    axes[0].axvline(args.bin_epoch, color="grey", ls=":", lw=1)
    axes[0].set_xlabel("checkpoint epoch"); axes[0].set_ylabel("mean reconstruction loss")
    axes[0].set_title(f"loss by difficulty decile (binned at epoch {args.bin_epoch})", fontsize=10)
    axes[0].legend(fontsize=7, ncol=2)
    d = [r["decile"] for r in rows]
    axes[1].bar(d, [100 * r["drop_rel"] for r in rows], color=[cmap(x / 10) for x in d])
    axes[1].set_xlabel("difficulty decile (1 = easiest)")
    axes[1].set_ylabel(f"% loss drop, epoch {args.from_epoch} -> {args.to_epoch}")
    twin = axes[1].twinx()
    twin.plot(d, [r["hf_energy"] for r in rows], color="crimson", marker="s")
    twin.set_ylabel("high-frequency energy", color="crimson")
    axes[1].set_title("how much each decile still improves", fontsize=10)
    fig.suptitle(f"{run.name}: {len(indices)} images, fixed 75% random mask, same view at every checkpoint",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=120)
    print(json.dumps({k_: v for k_, v in result.items() if k_ != "deciles"}, indent=2))
    for r in rows:
        print(f"D{r['decile']:2d}  loss@{args.bin_epoch} {r['loss'][args.bin_epoch]:.3f}  "
              f"@{args.from_epoch} {r['loss'][args.from_epoch]:.3f}  @{args.to_epoch} {r['loss'][args.to_epoch]:.3f}  "
              f"drop {100 * r['drop_rel']:5.1f}%  hf {r['hf_energy']:.4f}")


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


if __name__ == "__main__":
    main()
