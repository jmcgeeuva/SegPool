#!/usr/bin/env python
"""Re-render mask figures from a saved checkpoint.

    python scripts/analysis/regenerate_figures.py runs/stl10_prelim/unet/stl10/seed0

Needed because the reconstruction column of a figure written before the
pixel-space fix is wrong: predictions were rendered without inverting the
norm_pix_loss standardisation, so they came out as flat colour casts. Training
was unaffected -- the loss lives entirely in standardised space -- but any figure
already on disk from an affected run has to be redrawn from a checkpoint.

Only epochs with a checkpoint can be recovered (`train.checkpoint_every`, plus
last.pt). The mask-frequency figures were never affected.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data.datasets import build_dataset
from engine.pretrain import build_model, build_schedules
from engine.visualize import mask_figure


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    checkpoints = sorted(args.run_dir.glob("epoch*.pt")) + \
        ([args.run_dir / "last.pt"] if (args.run_dir / "last.pt").exists() else [])
    if not checkpoints:
        print(f"no checkpoints under {args.run_dir}")
        return 1

    out_dir = args.run_dir / "images"
    out_dir.mkdir(exist_ok=True)
    dataset = None

    for path in checkpoints:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg, epoch = payload["config"], payload["epoch"]
        ratio, fraction = build_schedules(cfg)
        model = build_model(cfg, ratio, fraction)
        model.load_state_dict(payload["model"])
        model.eval()

        if dataset is None:
            dataset = build_dataset(cfg["data"]["name"], "pretrain",
                                    int(cfg["model"]["img_size"]), root=cfg["data"].get("root"))
            generator = torch.Generator().manual_seed(args.seed)
            indices = torch.randperm(len(dataset), generator=generator)[:args.samples].tolist()
            images = torch.stack([dataset[i][0] for i in indices])

        with torch.no_grad():
            out = model(images, epoch=epoch)
        figure = mask_figure(
            images, out["mask_out"].is_masked, out["pred"], model.patch_size,
            model.grid_size, patch_mean=out["patch_mean"], patch_std=out["patch_std"],
            title=f"{cfg['mask']['source']} | epoch {epoch}")
        target = out_dir / f"masks_epoch{epoch:04d}.png"
        figure.savefig(target, dpi=110, bbox_inches="tight")
        print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
