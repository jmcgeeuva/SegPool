"""Explicit dataset staging. Run on a login node; never from a training job.

    python -m data.prepare.fetch stl10 cifar10 cifar100 flowers102
    python -m data.prepare.fetch --list

Everything lands under DATA_ROOT (/standard/eng_vivastorage/unimodal_masking/
datasets by default, overridable with UNIMASK_DATA_ROOT).

Downloads are deliberately separated from the training path. A compute node may
have no outbound network, and two array tasks racing on the same partial
download corrupt the archive for both.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from torchvision import datasets

from data.datasets import DATA_ROOT

CLASS_LIST = Path(__file__).resolve().parents[1] / "imagenet100_classes.txt"


def fetch_stl10(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for split in ("unlabeled", "train", "test"):
        datasets.STL10(str(root), split=split, download=True)


def fetch_cifar10(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for train in (True, False):
        datasets.CIFAR10(str(root), train=train, download=True)


def fetch_cifar100(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for train in (True, False):
        datasets.CIFAR100(str(root), train=train, download=True)


def fetch_flowers102(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        datasets.Flowers102(str(root), split=split, download=True)


def fetch_imagenet100(root: Path, source: Path | None = None) -> None:
    """Build ImageNet-100 by symlinking 100 class directories out of ImageNet-1k.

    ImageNet-100 is a SUBSET, not a separate download: it is the 100 WordNet IDs
    listed in data/imagenet100_classes.txt (the list from Tian et al.'s CMC,
    which ADIOS and everything comparable also use). Symlinks rather than copies
    -- the subset is ~13GB and there is no reason to hold two of it.

    Requires ImageNet-1k already staged as source/train/<wnid>/ and
    source/val/<wnid>/. There is no automatic download: ImageNet requires
    accepting its terms and authenticating.
    """
    if source is None:
        raise SystemExit(
            "imagenet100 needs --imagenet-source pointing at a staged ImageNet-1k\n"
            "with train/<wnid>/ and val/<wnid>/ subdirectories.\n"
            "No ImageNet-1k was found on shared storage, and it cannot be fetched\n"
            "automatically -- it requires accepting the terms and authenticating."
        )
    wnids = [line.strip() for line in CLASS_LIST.read_text().split() if line.strip()]
    if len(wnids) != 100:
        raise RuntimeError(f"expected 100 wnids in {CLASS_LIST}, found {len(wnids)}")

    for split in ("train", "val"):
        src_split, dst_split = source / split, root / split
        if not src_split.is_dir():
            raise SystemExit(f"missing {src_split}")
        dst_split.mkdir(parents=True, exist_ok=True)
        missing = []
        for wnid in wnids:
            src, dst = src_split / wnid, dst_split / wnid
            if not src.is_dir():
                missing.append(wnid)
                continue
            if not dst.exists():
                dst.symlink_to(src, target_is_directory=True)
        if missing:
            raise SystemExit(
                f"{len(missing)} of 100 classes missing from {src_split}: "
                f"{missing[:5]}{'...' if len(missing) > 5 else ''}"
            )
        print(f"  {split}: linked {len(wnids)} classes -> {dst_split}")


def fetch_aircraft(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for split in ("trainval", "test"):
        datasets.FGVCAircraft(str(root), split=split, download=True)


def fetch_pets(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for split in ("trainval", "test"):
        datasets.OxfordIIITPet(str(root), split=split, download=True)


def _fetch_hf(root: Path, repo: str, data_files: dict | None = None) -> None:
    """Save a Hugging Face dataset's train/test splits under root/{train,test}.

    torchvision has no CUB loader and its Stanford Cars download points at a
    host that is gone, so both come from the Hub. Saved with save_to_disk, so
    training reads them with load_from_disk and never touches the network.
    """
    from datasets import load_dataset
    # A subset of data_files leaves the repo's declared splits unmatched, which
    # load_dataset otherwise rejects (ExpectedMoreSplitsError).
    ds = (load_dataset(repo, data_files=data_files, verification_mode="no_checks")
          if data_files else load_dataset(repo))
    for split in ("train", "test"):
        ds[split].save_to_disk(str(root / split))
        print(f"  {split}: {len(ds[split])} images")


def fetch_cub200(root: Path) -> None:
    _fetch_hf(root, "Donghyun99/CUB-200-2011")


def fetch_cars(root: Path) -> None:
    # Only the clean splits: the repo also holds ~3.7GB of corrupted variants.
    _fetch_hf(root, "tanganke/stanford_cars", data_files={
        "train": "data/train-*.parquet", "test": "data/test-*.parquet"})


def fetch_inaturalist(root: Path) -> None:
    raise SystemExit(
        "iNaturalist is not fetched by this script.\n"
        "2021_train_mini is ~42GB and the full 2021 train set is ~220GB. Stage it\n"
        "deliberately, confirm the shared-storage budget first, then set\n"
        "UNIMASK_ALLOW_INAT=1 to allow the dataset to load."
    )


FETCHERS = {
    "stl10": fetch_stl10,
    "cifar10": fetch_cifar10,
    "cifar100": fetch_cifar100,
    "flowers102": fetch_flowers102,
    "imagenet100": fetch_imagenet100,
    "inaturalist": fetch_inaturalist,
    "aircraft": fetch_aircraft,
    "pets": fetch_pets,
    "cub200": fetch_cub200,
    "cars": fetch_cars,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help=f"one or more of {sorted(FETCHERS)}")
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    parser.add_argument("--imagenet-source", type=Path, default=None,
                        help="staged ImageNet-1k root, for imagenet100")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list or not args.names:
        print(f"DATA_ROOT = {args.root}")
        free = shutil.disk_usage(args.root.parent if args.root.exists() else "/").free
        print(f"free      = {free / 2**40:.1f} TiB\n")
        for name in sorted(FETCHERS):
            marker = "present" if (args.root / name).exists() else "MISSING"
            print(f"  {name:14s} {marker}")
        return 0

    for name in args.names:
        if name not in FETCHERS:
            print(f"unknown dataset {name!r}; known: {sorted(FETCHERS)}", file=sys.stderr)
            return 2
        target = args.root / name
        print(f"[fetch] {name} -> {target}")
        if name == "imagenet100":
            target.mkdir(parents=True, exist_ok=True)
            FETCHERS[name](target, args.imagenet_source)
        else:
            FETCHERS[name](target)
        print(f"[fetch] {name} done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
