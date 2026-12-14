"""Shared by the analysis scripts: load pre-training checkpoints and a fixed set of STL-10 crops.

Runs in the pre-training environment. Every arm and epoch sees the same images, crops and random
masks. Checkpoints are read from $SEGPOOL_RUNS/pretrain/<arm>500_stl10_s0.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import models_mae  # noqa: E402
import models_mae_learn_loss  # noqa: E402
from segpool.dataset import SegpoolImageList  # noqa: E402
from segpool.paths import DATA_ROOT, RUNS_ROOT  # noqa: E402
from util.datasets import ImageListFolder  # noqa: E402

MODEL = "mae_vit_base_patch16_dec512d8b"
RATIO = 0.75


def checkpoint(arm: str, epoch: int) -> Path:
    """Seed-0 checkpoint of `arm` (mae, hpm or segpool) at a 0-indexed epoch."""
    return RUNS_ROOT / "pretrain" / f"{arm}500_stl10_s0" / f"{MODEL}_{arm}_stl10_ep500_{epoch:04d}.pth"


def fixed_dataset():
    args = argparse.Namespace(input_size=224, token_size=14, mask_ratio=RATIO,
                              mask_regular=False, mask_block=False)
    root = DATA_ROOT / "stl10_png"
    base = ImageListFolder(str(root / "train"), transform=None, ann_file=str(root / "train.txt"))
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
