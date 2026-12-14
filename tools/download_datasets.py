#!/usr/bin/env python
"""Download the paper's datasets with torchvision. Needs a machine with internet access.

    python tools/download_datasets.py stl10 cifar10 cifar100 flowers102
    python tools/download_datasets.py --list

Everything goes to $SEGPOOL_DATA/<name> (default: storage/datasets).
"""
import argparse
import sys
from pathlib import Path

from torchvision import datasets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from segpool.paths import DATA_ROOT  # noqa: E402

FETCH = {
    "stl10": lambda r: [datasets.STL10(r, split=s, download=True) for s in ("unlabeled", "train", "test")],
    "cifar10": lambda r: [datasets.CIFAR10(r, train=t, download=True) for t in (True, False)],
    "cifar100": lambda r: [datasets.CIFAR100(r, train=t, download=True) for t in (True, False)],
    "flowers102": lambda r: [datasets.Flowers102(r, split=s, download=True) for s in ("train", "val", "test")],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", choices=[[], *FETCH], metavar="name", help=", ".join(FETCH))
    ap.add_argument("--root", type=Path, default=DATA_ROOT)
    ap.add_argument("--list", action="store_true", help="show which datasets are already there")
    args = ap.parse_args()
    if args.list or not args.names:
        print(f"datasets under {args.root}")
        for name in FETCH:
            print(f"  {name:12s} {'present' if (args.root / name).exists() else 'missing'}")
        return
    for name in args.names:
        (args.root / name).mkdir(parents=True, exist_ok=True)
        FETCH[name](str(args.root / name))
        print(f"{name} ready in {args.root / name}")


if __name__ == "__main__":
    main()
