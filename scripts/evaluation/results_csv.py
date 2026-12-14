"""Random vs curriculum results tables, one CSV per evaluation type.

    python scripts/evaluation/results_csv.py [--out results]

Writes <out>/<pretrain>/{linear_probe,knn,finetune}.csv with columns
dataset, random pp, curriculum pp, delta, random file path, curr file path.
Accuracies are final-epoch top-1 in percentage points. A fine-tune row with
several seeds reports the mean, and its path cells list every seed's
summary.json separated by ';'.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

ROOT = Path("/scratch/tkg5kq/unimask_runs/segpool_pretrain")

# pretrain name -> (random arm, curriculum arm, eval dir suffix, fine-tune seed dirs)
# Seed 0 of the STL-10 fine-tunes predates the _seedN naming, hence the bare dir.
PRETRAINS = {
    "imagenet1k": dict(
        random="in1k_random200", curriculum="in1k_curriculum200", epoch="epoch0199",
        seeds=["_seed0", "_seed1", "_seed2"],
        finetune=["cifar10", "cifar100", "flowers102"]),
    "stl10": dict(
        random="random500_fix", curriculum="curriculum500_fix", epoch="epoch0499",
        seeds=["", "_seed1", "_seed2"],
        finetune=["cifar10", "cifar100"]),
}
PROBE_DATASETS = ["cifar10", "cifar100", "flowers102"]
HEADER = ["dataset", "random pp", "curriculum pp", "delta", "random file path", "curr file path"]


def read(path: Path, key: str) -> float:
    return 100 * json.loads(path.read_text())[key]


def row(dataset: str, rand: list[Path], curr: list[Path], key: str) -> list:
    r = statistics.mean(read(p, key) for p in rand)
    c = statistics.mean(read(p, key) for p in curr)
    return [dataset, f"{r:.2f}", f"{c:.2f}", f"{c - r:+.2f}",
            ";".join(map(str, rand)), ";".join(map(str, curr))]


def tables(spec: dict) -> dict[str, list[list]]:
    evals = {arm: ROOT / "evals" / f"{spec[arm]}_{spec['epoch']}" / "summary.json"
             for arm in ("random", "curriculum")}
    out = {
        "linear_probe": [row(d, [evals["random"]], [evals["curriculum"]], f"{d}/linear_probe/top1")
                         for d in PROBE_DATASETS],
        "knn": [row(d, [evals["random"]], [evals["curriculum"]], f"{d}/knn20/top1")
                for d in PROBE_DATASETS],
        "finetune": [],
    }
    for d in spec["finetune"]:
        paths = {arm: [p for s in spec["seeds"]
                       if (p := ROOT / "finetune" / f"{spec[arm]}_{spec['epoch']}_{d}{s}"
                           / "summary.json").exists()]
                 for arm in ("random", "curriculum")}
        out["finetune"].append(row(d, paths["random"], paths["curriculum"], f"{d}/finetune/top1"))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    for name, spec in PRETRAINS.items():
        for kind, rows in tables(spec).items():
            path = Path(args.out) / name / f"{kind}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as f:
                csv.writer(f).writerows([HEADER, *rows])
            print(path)


if __name__ == "__main__":
    main()
