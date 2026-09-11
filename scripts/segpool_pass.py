#!/usr/bin/env python
"""One training forward of segpool, end to end, with the segmentation shown.

A smoke test, not an experiment: it trains nothing and takes one batch.

    1. patch embed                  z = patch_embed(x)
    2. mask with the learned policy m = top-k( f_theta(z) ), f_theta a U-Net
    3. encode                       h = encoder(z_tilde)
    4. decode                       x_hat = decoder(h)
    5. segment + loss               SAM2 label map of the augmented view,
                                    L_rec on masked patches, the segpool target
                                    G built from both, L_mask = rank(f_theta, G)

It runs the REAL training forward, `MaskedAutoencoder.forward`, rather than a
copy of it, and only listens in: each step's method is wrapped to record its
output and time. A re-implementation here could drift from what training does
and still pass. Note the order inside forward(): the label map is computed
first, before the mask, because it depends only on the image -- step 5 is
where it is CONSUMED.

f_theta is freshly initialised, so the mask in step 2 is the untrained policy's
choice: arbitrary, not random, and not yet meaningful. What this checks is that
every stage runs on SAM2's label maps and that the target comes out defined
where it should.

The figure is engine.visualize.segpool_figure -- the same one training draws
at the end of every segpool epoch (images/segpool_epochNNNN.png in the run).

Output, in a fresh runs/analysis/<timestamp>_segpool_pass_<segmenter>/:
    segpool_pass.png   one row per image: image, regions, the mask, the
                       per-patch loss on masked patches, the segpool target
    segpool_pass.pt    the raw tensors (labels, mask, scores, loss, target)
    meta.json

    sbatch scripts/slurm/segpool_pass.sbatch
    sbatch scripts/slurm/segpool_pass.sbatch --shrinkage 0.5 --batch-size 4
"""

from __future__ import annotations

import argparse
import functools
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.pretrain import build_loader, build_model, build_schedules  # noqa: E402
from engine.utils import analysis_dir, write_run_meta                  # noqa: E402
from engine.visualize import region_sizes, segpool_figure              # noqa: E402
from main import apply_overrides, load_config                          # noqa: E402
from models.masking.segpool import SegmentationPooledMask              # noqa: E402


def record(store: dict, key: str, fn):
    """Wrap `fn` so each call leaves its output and wall time in `store[key]`."""
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = fn(*args, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        store[key] = {"out": out, "seconds": time.perf_counter() - start,
                      "args": args}
        return out
    return wrapped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="pretrain/stl10.yaml")
    parser.add_argument("--segmenter", default="sam2",
                        help="segpool segmenter: sam2 (default), slic, or any "
                             "sam_preview backbone")
    parser.add_argument("--shrinkage", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epoch", type=int, default=0,
                        help="epoch the schedules are read at (mask ratio, learned fraction)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="extra config overrides, as in main.py")
    args = parser.parse_args()

    cfg = load_config(args.config)
    apply_overrides(cfg, [
        "mask.source=segpool",
        "mask.kwargs.arch=unet",
        f"mask.kwargs.segmenter={args.segmenter}",
        f"mask.kwargs.shrinkage={args.shrinkage}",
        f"data.batch_size={args.batch_size}",
        "data.num_workers=2",
        *args.set,
    ])

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("[warn] no CUDA: SAM2 and a ViT-B forward on CPU will be very slow. "
              "Submit scripts/slurm/segpool_pass.sbatch instead.", file=sys.stderr)

    ratio, learned_fraction = build_schedules(cfg)
    model = build_model(cfg, ratio, learned_fraction).to(device)
    model.train()             # segmentation and the mask loss only run in training
    generator = model.mask_generator
    assert isinstance(generator, SegmentationPooledMask), type(generator)

    loader, dataset = build_loader(cfg, rank=0, world=1)
    batch = next(iter(loader))
    images = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(device)
    patch_size = int(cfg["model"]["patch_size"])
    print(f"[setup] data {cfg['data']['name']} ({len(dataset)} images)  batch "
          f"{tuple(images.shape)}  device {device}")
    print(f"[setup] {ratio.describe()} | {learned_fraction.describe()} | epoch {args.epoch}")
    print(f"[setup] segmenter {args.segmenter}  scorer {type(generator.body).__name__}  "
          f"shrinkage {generator.shrinkage:g}")

    # Listen in on the real forward; nothing below changes what it computes.
    seen: dict = {}
    model.encoder.embed_patches = record(seen, "embed", model.encoder.embed_patches)
    model.encoder.forward_tokens = record(seen, "encode", model.encoder.forward_tokens)
    model.decoder.forward = record(seen, "decode", model.decoder.forward)
    generator.segment_batch = record(seen, "segment", generator.segment_batch)
    generator.forward = record(seen, "mask", generator.forward)
    generator.post_reconstruction_loss = record(seen, "mask_loss",
                                                generator.post_reconstruction_loss)

    start = time.perf_counter()
    out = model(images, epoch=args.epoch)
    total = time.perf_counter() - start

    tokens = seen["embed"]["out"]
    mask_out = seen["mask"]["out"]
    labels = seen["segment"]["out"]
    ctx = seen["mask_loss"]["args"][0]
    target, target_valid = ctx["segpool_target"], ctx["segpool_target_valid"]
    is_masked = mask_out.is_masked.bool()
    loss = out["recon_per_patch"]
    num_patches = tokens.shape[1]

    print(f"\n(1) patch embed   {tuple(images.shape)} -> tokens {tuple(tokens.shape)}"
          f"   {seen['embed']['seconds']:.2f}s")
    print(f"(2) learned mask  r(t)={mask_out.ratio_target:.2f}  "
          f"rho(t)={learned_fraction.at(args.epoch):.2f}  masked per image "
          f"{is_masked.sum(1).tolist()} of {num_patches}   {seen['mask']['seconds']:.2f}s")
    scores = mask_out.scores
    print(f"                  scores: mean {scores.mean():+.3f}  std per image "
          f"{scores.std(1).mean():.3f}  (normalised: {generator.normalize_scores})")
    print(f"(3) encode        -> {tuple(seen['encode']['out'].shape)}"
          f"   {seen['encode']['seconds']:.2f}s")
    print(f"(4) decode        -> {tuple(seen['decode']['out'].shape)}"
          f"   {seen['decode']['seconds']:.2f}s")
    print(f"(5) segment       {args.segmenter}: {tuple(labels.shape)} label maps"
          f"   {seen['segment']['seconds']:.1f}s "
          f"({seen['segment']['seconds'] / len(images):.1f}s/image, run before step 2)")
    print(f"    loss          L_rec {float(out['recon_loss']):.4f}   "
          f"L_mask {float(seen['mask_loss']['out']):.4f}   "
          f"target defined on {int(target_valid.sum())}/{target_valid.numel()} patches")
    print(f"    total forward {total:.1f}s")

    print("\nSegmentation maps (areas in patches of "
          f"{patch_size}x{patch_size} px):")
    for b in range(len(images)):
        sizes = region_sizes(labels[b], patch_size)
        band = int(((sizes >= 4) & (sizes <= 48)).sum())
        print(f"  image {b}:  {len(sizes):3d} regions   median {np.median(sizes):5.1f}  "
              f"largest {sizes.max():6.1f}  sub-patch {int((sizes < 1).sum()):3d}  "
              f"in 4-48 band {band:3d}   target defined "
              f"{int(target_valid[b].sum()):3d}/{num_patches}")

    out_dir = analysis_dir(f"segpool_pass_{args.segmenter}")
    write_run_meta(out_dir, config=args.config, segmenter=args.segmenter,
                   shrinkage=args.shrinkage, batch_size=args.batch_size,
                   epoch=args.epoch, seed=args.seed)
    torch.save({k: v.detach().cpu() for k, v in {
        "images": images, "labels": labels, "is_masked": is_masked,
        "scores": scores, "recon_per_patch": loss,
        "target": target, "target_valid": target_valid}.items()},
        out_dir / "segpool_pass.pt")

    import matplotlib.pyplot as plt
    figure = segpool_figure(
        images, labels, is_masked, loss, target, target_valid, patch_size,
        generator.shrinkage, segmenter=args.segmenter, max_samples=len(images),
        title=f"segpool, one training forward (untrained U-Net)  --  {args.segmenter}, "
              f"{cfg['data']['name']}, shrinkage={generator.shrinkage:g}")
    figure.savefig(out_dir / "segpool_pass.png", dpi=110, bbox_inches="tight")
    plt.close(figure)
    print(f"\n[written] {out_dir}/segpool_pass.png")
    print(f"[written] {out_dir}/segpool_pass.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
