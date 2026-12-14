#!/usr/bin/env python
"""Turn an experiment matrix into GPU-hours, from measured throughput.

    python scripts/analysis/budget.py                    # the default tiered plan
    python scripts/analysis/budget.py --epochs 100       # what halving the schedule buys
    python scripts/analysis/budget.py --gpu a40

Throughput is MEASURED, not assumed: `configs/timing.yaml` runs one epoch at
production batch size and resolution, and the numbers below come from that.
Re-measure after any change that touches the forward pass -- a decoder depth, a
resolution, a masking mode -- rather than trusting these.

Measured 2026-09-07, ViT-B/16 @ 224, batch 64, bf16, mask_source=unet,
enforcement=topk, 1 GPU:

    A100   6.18 it/s   396 img/s
    A6000  4.48 it/s   287 img/s
    A40    4.28 it/s   274 img/s

The three agreed on the loss to four decimal places at matched steps (0.7609 /
0.7610 / 0.7610 at step 90), so the arms stay comparable across GPU types --
though a single experiment should still hold one type fixed so wall-clock
differences do not correlate with which arm finished first.

Note this codebase substitutes a mask token rather than dropping masked patches,
so the encoder runs on all 196 tokens. MAE encodes only the visible 25%, so
published MAE timings are roughly 3x optimistic for this model. That cost is
identical across every arm and so affects no comparison -- only the budget.
"""

from __future__ import annotations

import argparse

#: MEASURED img/s, one GPU, from configs/timing.yaml. b200 and rtx_pro_6000 are
#: deliberately absent rather than estimated -- a guessed number in a budgeting
#: tool is worse than no number, because it gets quoted.
THROUGHPUT = {"a100": 396.0, "a6000": 287.0, "a40": 274.0}

DATASET_SIZE = {"imagenet100": 126_689, "stl10": 100_000}

#: Sources that need pretraining. `permuted` and `inverted` transform an
#: already-trained policy at evaluation time and cost nothing to train.
EVAL_ONLY = {"permuted", "inverted"}

DEFAULT_PLAN = [
    # (label, sources, dataset, seeds)
    ("headline", ["random", "unet", "hpm", "random_param_matched", "attmask_high"],
     "imagenet100", 5),
    ("secondary", ["mlp", "self_attn", "block", "grid", "static_learned", "attmask_hint"],
     "imagenet100", 3),
    ("collapse ablations (penalty / soft)", ["unet_penalty", "unet_soft"],
     "imagenet100", 3),
    ("second dataset", ["random", "unet", "hpm", "random_param_matched"], "stl10", 3),
]

FULL_MATRIX = [
    ("full matrix", ["random", "block", "grid", "mlp", "self_attn", "unet",
                     "attmask_high", "attmask_hint", "hpm",
                     "random_param_matched", "static_learned"], "imagenet100", 5),
    ("full matrix", ["random", "block", "grid", "mlp", "self_attn", "unet",
                     "attmask_high", "attmask_hint", "hpm",
                     "random_param_matched", "static_learned"], "stl10", 5),
]


def gpu_hours(dataset: str, epochs: int, img_per_sec: float) -> float:
    return DATASET_SIZE[dataset] * epochs / img_per_sec / 3600.0


def report(plan, epochs: int, gpu: str, gpus_per_run: int,
           concurrent: int = 4) -> float:
    rate = THROUGHPUT[gpu]
    print(f"{'tier':<38} {'n':>4} {'dataset':<12} {'GPU-h/run':>10} {'GPU-h':>9} {'wall/run':>9}")
    print("-" * 88)
    total, runs_total = 0.0, 0
    for label, sources, dataset, seeds in plan:
        per_run = gpu_hours(dataset, epochs, rate)
        runs = len(sources) * seeds
        subtotal = per_run * runs
        total += subtotal
        runs_total += runs
        # DDP at this scale is close to linear; treat wall time as GPU-hours
        # divided by the GPUs per run, which is optimistic by a few percent.
        print(f"{label:<38} {runs:>4} {dataset:<12} {per_run:>10.1f} {subtotal:>9.0f} "
              f"{per_run / gpus_per_run:>8.1f}h")
    print("-" * 88)
    print(f"{'TOTAL':<38} {runs_total:>4} {'':<12} {'':>10} {total:>9.0f}")

    # The number that actually decides when results exist. An sbatch array with
    # --array=...%N runs N tasks at once, so wall time is total GPU-hours divided
    # by the GPUs actually held, not by the GPUs per run.
    held = gpus_per_run * concurrent
    print(f"\nWall clock: {runs_total} runs, {concurrent} concurrent x "
          f"{gpus_per_run} GPU = {held} GPUs held -> "
          f"{total / held:.0f} h ({total / held / 24:.1f} days)")
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--gpu", choices=sorted(THROUGHPUT), default="a100")
    parser.add_argument("--gpus-per-run", type=int, default=4)
    parser.add_argument("--full", action="store_true",
                        help="price the full 11-source x 5-seed x 2-dataset matrix")
    parser.add_argument("--sources", nargs="+", default=None,
                        help="price exactly these mask sources")
    parser.add_argument("--dataset", choices=sorted(DATASET_SIZE), default="imagenet100")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--concurrent", type=int, default=4,
                        help="array tasks running at once (sbatch --array=...%%N)")
    args = parser.parse_args()

    if args.sources:
        train = [s for s in args.sources if s not in EVAL_ONLY]
        skipped = [s for s in args.sources if s in EVAL_ONLY]
        if skipped:
            print(f"\nnote: {', '.join(skipped)} are evaluation-time controls and "
                  f"cost no pretraining -- they reuse a trained checkpoint.")
        plan = [("custom", train, args.dataset, args.seeds)]
    elif args.full:
        plan = FULL_MATRIX
    else:
        plan = DEFAULT_PLAN
    print(f"\n{args.epochs} epochs, {args.gpu.upper()} at {THROUGHPUT[args.gpu]:.0f} img/s, "
          f"{args.gpus_per_run} GPU(s) per run\n")
    total = report(plan, args.epochs, args.gpu, args.gpus_per_run,
                    args.concurrent)

    print(f"\nEvaluation adds roughly {0.05 * total:.0f} GPU-h: linear probe and kNN run on\n"
          f"cached features and are minutes per checkpoint; full fine-tuning is the\n"
          f"expensive part and is third in the evaluation priority order.")
    print("\nExternal baselines (ADIOS, HPM, AttMask, SemMAE) are NOT in this budget.\n"
          "They run from released checkpoints for reference numbers. See baselines/README.md\n"
          "for why those cannot substitute for the matched-conditions ports above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
