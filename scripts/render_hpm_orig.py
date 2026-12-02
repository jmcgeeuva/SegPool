"""Our end-of-epoch figures for the ORIGINAL-HPM-code runs, drawn from checkpoints.

Run with the hpm_orig env (torch 1.13 / timm 0.3.2), CPU is enough:

    PY=/scratch/$USER/.conda/envs/hpm_orig/bin/python
    $PY scripts/render_hpm_orig.py once  --arm segpool --ckpt <.pth>
    $PY scripts/render_hpm_orig.py watch --arms segpool hpm mae --live segpool --every 20

Per checkpoint, into <run dir>/images/ (same names as our pipeline's):
  masks_epochNNNN.png          image | mask | masked input | target | reconstruction
  segpool_epochNNNN.png        image | SAM2 regions | mask | L_rec | pooled target G  (segpool)
  loss_profile_epochNNNN.png   image | L_rec                                          (hpm, mae)
  mask_frequency_epochNNNN.png how often each patch position is masked

HOW THESE DIFFER FROM OUR IN-TRAINING FIGURES. Ours draw the last training
batch of the epoch. A checkpoint has no batch, so these use a FIXED set of
images and crops (same for every arm and epoch -- comparable across both), and
redo the mask decision the way training does: for hpm/segpool the EMA teacher
scores the full image and `generate_mask` applies the curriculum at that epoch;
for mae a random mask from the same seed. Mask frequency is over
--freq-images fixed images, not a whole epoch. Their loss is MSE on
ImageNet-normalised pixels (no norm_pix_loss), so the reconstruction is shown
as an image.

`watch` renders every permanent checkpoint (*_NNNN.pth, every 100 epochs) of
each arm, and for --live arms the rolling *_temp.pth each time training passes
another multiple of --every. temp.pth is overwritten every epoch, non-atomically;
a load that fails or lands mid-write is retried at the next poll, and the
figure is labelled with the epoch the checkpoint actually holds.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
HPM = REPO / "baselines" / "hpm"
sys.path.insert(0, str(HPM))       # their modules first: models_mae*, util, mask_transform
sys.path.append(str(REPO))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import models_mae  # noqa: E402
import models_mae_learn_loss  # noqa: E402
from segpool_hpm import SegpoolImageList  # noqa: E402
from util.datasets import ImageListFolder  # noqa: E402

from engine.visualize import frequency_figure, mask_figure, segpool_figure  # noqa: E402
from segpool_target import pooled_loss_ground_truth  # noqa: E402  (baselines/hpm; moved 2026-11-26)
from models.patchify import patchify  # noqa: E402

EXT = Path("/scratch/tkg5kq/unimask_runs/external")
DATA = EXT / "hpm_data" / "stl10_unlabeled"
MODEL = "mae_vit_base_patch16_dec512d8b"
PATCH, GRID, RATIO = 16, (14, 14), 0.75
# Their loss is raw-pixel MSE (no norm_pix_loss): heavy-tailed, the max reaches
# ~85x the median. Cap the loss/target colour scale at this quantile.
CLIP = 0.99


def run_dir(arm: str, epochs: int = 500) -> Path:
    return EXT / "hpm_orig" / f"{arm}{epochs}_stl10_s0"


def fixed_dataset():
    args = argparse.Namespace(input_size=224, token_size=14, mask_ratio=RATIO,
                              mask_regular=False, mask_block=False)
    base = ImageListFolder(str(DATA / "train"), transform=None, ann_file=str(DATA / "train.txt"))
    return SegpoolImageList(base, "auto", args)


def fixed_batch(dataset, indices):
    """Seeded per index, so every arm and epoch sees the same crops and fallback masks."""
    images, masks, labels = [], [], []
    for i in indices:
        torch.manual_seed(i); np.random.seed(i)
        (image, mask), ids = dataset[i]
        images.append(image); masks.append(torch.as_tensor(mask)); labels.append(ids)
    return torch.stack(images), torch.stack(masks).bool(), torch.stack(labels)


def load(arm: str, path: Path):
    ckpt = torch.load(path, map_location="cpu")
    factory = (models_mae if arm == "mae" else models_mae_learn_loss).__dict__[MODEL]
    model = factory(norm_pix_loss=False, vis_mask_ratio=0.0)
    model.load_state_dict({k.replace("module.", "", 1): v for k, v in ckpt["state_dict"].items()})
    ema = None
    if arm != "mae":
        ema = factory(norm_pix_loss=False, vis_mask_ratio=0.0)
        ema.load_state_dict(ckpt["ema_state_dict"])
        ema.eval()
    return model.eval(), ema, int(ckpt["epoch"]) - 1      # field = epochs completed


@torch.no_grad()
def decide_masks(arm, ema, images, fallback, epoch, total, seed):
    if arm == "mae":
        return fallback
    torch.manual_seed(seed); np.random.seed(seed)
    loss_pred = ema(images, mask=torch.zeros_like(fallback))["loss_pred"]   # (N, L), patch order
    return ema.generate_mask(loss_pred, mask_ratio=RATIO, guide=True,
                             epoch=epoch, total_epoch=total).bool()


@torch.no_grad()
def render(arm: str, path: Path, out: Path, dataset, n: int = 8, freq_images: int = 256,
           total: int = 500, shrinkage: float = 0.5) -> int:
    model, ema, epoch = load(arm, path)
    out.mkdir(parents=True, exist_ok=True)
    stride = len(dataset) // freq_images
    indices = [k * stride for k in range(freq_images)]
    tag = f"{arm} (original HPM code) | epoch {epoch} | fixed images"

    images, fallback, labels = fixed_batch(dataset, indices[:n])
    mask = decide_masks(arm, ema, images, fallback, epoch, total, seed=0)
    outs = model(images, mask=mask)
    k = int(outs["mask_num"])
    # Their forward_loss per patch (norm_pix_loss off). Computed here because the
    # plain-MAE model's forward_loss returns only the scalar mean.
    target_px = model.patchify(images)[mask].reshape(images.shape[0], k, -1)
    loss_masked = ((outs["pix_pred"][:, -k:] - target_px) ** 2).mean(dim=-1)
    loss = torch.zeros(mask.shape); loss[mask] = loss_masked.reshape(-1)
    pred = torch.empty_like(outs["pix_pred"])                    # decoder order -> patch order
    pred[~mask] = outs["pix_pred"][:, :-k].reshape(-1, pred.shape[-1])
    pred[mask] = outs["pix_pred"][:, -k:].reshape(-1, pred.shape[-1])
    pred = patchify(model.unpatchify(pred), PATCH)               # their (p q c) -> our (c p q)
    rec = float(loss_masked.mean())

    fig = mask_figure(images, mask, pred, PATCH, GRID, max_samples=n,
                      title=f"{tag} | L_rec (MSE) {rec:.4f}")
    fig.savefig(out / f"masks_epoch{epoch:04d}.png", dpi=110, bbox_inches="tight"); plt.close(fig)

    if arm == "segpool":
        target, valid = pooled_loss_ground_truth(loss, labels, mask, PATCH, shrinkage=shrinkage)
        fig = segpool_figure(images, labels, mask, loss, target, valid, PATCH, shrinkage,
                             segmenter="sam2", max_samples=n, title=f"{tag} | L_rec (MSE) {rec:.4f}",
                             clip_quantile=CLIP)
        name = "segpool"
    else:
        fig = segpool_figure(images, None, mask, loss, None, None, PATCH, max_samples=n,
                             title=f"{tag} | L_rec (MSE) {rec:.4f}", clip_quantile=CLIP)
        name = "loss_profile"
    fig.savefig(out / f"{name}_epoch{epoch:04d}.png", dpi=110, bbox_inches="tight"); plt.close(fig)

    counts = torch.zeros(GRID[0] * GRID[1])
    for start in range(0, freq_images, 32):
        imgs, fb, _ = fixed_batch(dataset, indices[start:start + 32])
        counts += decide_masks(arm, ema, imgs, fb, epoch, total, seed=start).float().sum(0)
    fig = frequency_figure(counts / freq_images, GRID, RATIO,
                           title=f"{arm} orig | epoch {epoch} | {freq_images} images")
    fig.savefig(out / f"mask_frequency_epoch{epoch:04d}.png", dpi=110, bbox_inches="tight"); plt.close(fig)
    return epoch


def last_logged_epoch(arm: str) -> int:
    log = run_dir(arm) / f"{MODEL}_{arm}_stl10_ep500_log.txt"
    if not log.exists():
        return -1
    lines = log.read_text().strip().splitlines()
    return json.loads(lines[-1])["epoch"] if lines else -1


def watch(arms, live, every, poll, total=500):
    dataset = fixed_dataset()
    done = {arm: {int(p.stem[-4:]) for p in (run_dir(arm) / "images").glob("masks_epoch*.png")}
            for arm in arms}
    while True:
        for arm in arms:
            out = run_dir(arm) / "images"
            for path in sorted(run_dir(arm).glob(f"{MODEL}_{arm}_stl10_ep{total}_[0-9][0-9][0-9][0-9].pth")):
                epoch = int(path.stem[-4:])
                if epoch not in done[arm]:
                    done[arm].add(render(arm, path, out, dataset, total=total))
                    print(f"[{time.strftime('%F %T')}] {arm} epoch {epoch} (permanent)", flush=True)
            if arm in live:
                last = last_logged_epoch(arm)
                due = [e for e in range(every - 1, total, every) if e <= last and e not in done[arm]]
                if due and max(due) > max([d for d in done[arm]] + [-1]):
                    try:
                        epoch = render(arm, run_dir(arm) / f"{MODEL}_{arm}_stl10_ep{total}_temp.pth",
                                       out, dataset, total=total)
                    except Exception as err:            # mid-write: retry next poll
                        print(f"[{time.strftime('%F %T')}] {arm}: temp load failed ({err}); retry", flush=True)
                        continue
                    done[arm].update(e for e in due if e <= epoch)
                    done[arm].add(epoch)
                    print(f"[{time.strftime('%F %T')}] {arm} epoch {epoch} (temp, due {max(due)})", flush=True)
        finished = all((total - 1) in done[a] for a in arms)
        if finished:
            print("all arms rendered at the final epoch; exiting", flush=True)
            return
        time.sleep(poll)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    once = sub.add_parser("once")
    once.add_argument("--arm", required=True, choices=["hpm", "mae", "segpool"])
    once.add_argument("--ckpt", required=True)
    once.add_argument("--out", default=None)
    w = sub.add_parser("watch")
    w.add_argument("--arms", nargs="+", default=["segpool", "hpm", "mae"])
    w.add_argument("--live", nargs="*", default=["segpool"])
    w.add_argument("--every", type=int, default=20)
    w.add_argument("--poll", type=int, default=180)
    args = parser.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    if args.cmd == "once":
        out = Path(args.out) if args.out else run_dir(args.arm) / "images"
        print("rendered epoch", render(args.arm, Path(args.ckpt), out, fixed_dataset()))
    else:
        watch(args.arms, set(args.live), args.every, args.poll)


if __name__ == "__main__":
    main()
