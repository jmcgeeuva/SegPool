#!/usr/bin/env python
"""Evaluate a converted encoder: frozen linear probe + k-NN, or full fine-tuning.

    python tools/evaluate.py probe    --checkpoint encoder.pt --out-dir results/my_run/probe
    python tools/evaluate.py finetune --checkpoint encoder.pt --out-dir results/my_run/finetune --dataset cifar100

Writes <out-dir>/summary.json. The settings are in configs/stl10_eval.json. The paper reports
"top1", the accuracy after the last epoch; "best_top1" selects the epoch on the test set.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from evaluation.encoder import load_encoder  # noqa: E402
from evaluation.finetune import finetune  # noqa: E402
from evaluation.probes import evaluate_dataset  # noqa: E402

DEFAULT_CONFIG = REPO / "configs" / "stl10_eval.json"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=("probe", "finetune"))
    ap.add_argument("--checkpoint", required=True, help="encoder written by tools/convert_checkpoint.py")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--dataset", help="evaluate only this dataset (default: probe all in the config; "
                                      "finetune needs exactly one)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    config = json.loads(args.config.read_text())
    entries = [e for e in config[args.task] if args.dataset in (None, e["name"])]
    if not entries:
        ap.error(f"{args.dataset!r} is not in the {args.task!r} list of {args.config}")
    if args.task == "finetune" and len(entries) > 1:
        # One dataset per process: fine-tuning changes the encoder in place.
        ap.error("finetune needs --dataset (" + ", ".join(e["name"] for e in entries) + ")")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    encoder = load_encoder(config, args.checkpoint, device)
    run = evaluate_dataset if args.task == "probe" else finetune
    results: dict = {}
    for entry in entries:
        results.update(run(encoder, entry, device))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
