"""Convert an original-HPM-repo checkpoint into this repo's checkpoint format.

    python scripts/evaluation/convert_hpm_orig.py <their .pth> <out .pt> [--config <run config.json>]

Only the ENCODER is carried over: their ViT-B and ours are both timm ViT-B/16,
and all 150 encoder tensors match by name and shape after stripping DDP's
`module.` prefix (checked on the epoch-99 checkpoints of both arms). Weights are
the online model's (`state_dict`), not the EMA teacher's.

Their decoder (512d, 8 blocks, plus HPM's loss-prediction branch) has no
counterpart in ours (4 blocks), so the decoder and mask token here are a FRESH
initialisation that exists only to satisfy `_load_encoder`'s completeness
check. Reconstruction metrics on a converted checkpoint are meaningless: always
evaluate with `--set eval.reconstruction=null`.

The written config is the given run config with mask.source=random, so the
model builds with no learned generator.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

DEFAULT_CONFIG = str(Path(__file__).resolve().parents[2] / "configs" / "eval" / "stl10_eval.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()

    from engine.pretrain import build_model, build_schedules
    from engine.utils import atomic_save

    config = json.loads(Path(args.config).read_text())
    config["mask"] = {**copy.deepcopy(config["mask"]), "source": "random", "kwargs": {}}
    model = build_model(config, *build_schedules(config))
    state = model.state_dict()

    theirs = torch.load(args.src, map_location="cpu", weights_only=False)
    src = {k.removeprefix("module."): v for k, v in theirs["state_dict"].items()}
    encoder_keys = [k for k in state if k.startswith("encoder.vit.")]
    missing = [k for k in encoder_keys if k.removeprefix("encoder.vit.") not in src]
    if missing or len(encoder_keys) != 150:
        raise KeyError(f"{len(encoder_keys)} encoder keys, missing from source: {missing[:6]}")
    for k in encoder_keys:
        v = src[k.removeprefix("encoder.vit.")]
        if v.shape != state[k].shape:
            raise ValueError(f"{k}: {tuple(v.shape)} vs ours {tuple(state[k].shape)}")
        state[k] = v.clone()

    config["converted_from"] = {"path": str(Path(args.src).resolve()), "epoch": theirs["epoch"],
                                "weights": "online (state_dict)", "decoder": "fresh init, unusable"}
    atomic_save({"model": state, "config": config, "epoch": theirs["epoch"] - 1}, args.dst)
    print(f"wrote {args.dst}: 150 encoder tensors from {args.src} (their epoch field {theirs['epoch']})")


if __name__ == "__main__":
    main()
