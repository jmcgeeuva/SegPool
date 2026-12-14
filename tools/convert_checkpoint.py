#!/usr/bin/env python
"""Extract the ViT-B/16 encoder from a pre-training checkpoint (evaluation environment).

    python tools/convert_checkpoint.py runs/pretrain/<run>/..._0499.pth runs/pretrain/<run>/encoder_0499.pt

The pre-training code's ViT and timm's vit_base_patch16_224 name the 150 encoder tensors the same
way. The weights are the online model's, not the EMA teacher's. Output: {"model": {"encoder.vit.*"}}.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.encoder import ViTEncoder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="checkpoint written by main_pretrain.py")
    ap.add_argument("dst", type=Path, help="encoder file to write")
    args = ap.parse_args()

    wanted = {f"encoder.{k}": v for k, v in ViTEncoder().state_dict().items()}
    source = torch.load(args.src, map_location="cpu", weights_only=False)
    weights = {f"encoder.vit.{k.removeprefix('module.')}": v for k, v in source["state_dict"].items()}
    missing = [k for k in wanted if k not in weights]
    if missing or len(wanted) != 150:
        raise KeyError(f"{len(wanted)} encoder tensors, missing from the source: {missing[:6]}")
    for k, v in wanted.items():
        if weights[k].shape != v.shape:
            raise ValueError(f"{k}: {tuple(weights[k].shape)} in the source, expected {tuple(v.shape)}")

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.dst.with_suffix(args.dst.suffix + ".tmp")       # a killed job leaves no partial file
    torch.save({"model": {k: weights[k].clone() for k in wanted}, "epoch": source["epoch"] - 1}, tmp)
    os.replace(tmp, args.dst)
    print(f"wrote {args.dst}: {len(wanted)} encoder tensors, epoch {source['epoch'] - 1} (0-indexed)")


if __name__ == "__main__":
    main()
