"""Datasets, by name: stl10 (pre-training), cifar10, cifar100 and flowers102 (transfer).

They live under $SEGPOOL_DATA/<name>. Nothing is downloaded from here; tools/download_datasets.py
does that once, so jobs on nodes without a network or sharing a folder cannot break a download.
"""

from __future__ import annotations

from pathlib import Path

from torch.utils.data import ConcatDataset, Dataset
from torchvision import datasets, transforms

from segpool.paths import DATA_ROOT
from segpool.region_cache import IMAGENET_MEAN, IMAGENET_STD

NUM_CLASSES = {"stl10": 10, "cifar10": 10, "cifar100": 100, "flowers102": 102}
NATIVE_SIZE = {"stl10": 96}          # shorter side of the source images


def num_classes(name: str) -> int:
    return NUM_CLASSES[name]


def eval_transform(img_size: int, crop_pct: float = 0.875):
    resize = int(round(img_size / crop_pct))
    return transforms.Compose([
        transforms.Resize(resize, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def finetune_transform(img_size: int):
    """Training crop of the linear probe and of fine-tuning."""
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.5, 1.0),
                                     interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def _require(path: Path, name: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"dataset {name!r} not found at {path}; "
                                f"run: python tools/download_datasets.py {name}")


def build_dataset(name: str, split: str, img_size: int = 224, transform=None) -> Dataset:
    """`split` is 'pretrain' (stl10; needs a transform), 'train' or 'val'.

    Without a transform, 'train' uses a random crop and flip and 'val' a center crop. 'val' is the
    official test split. Flowers-102 is fit on train + val, as is standard.
    """
    if name not in NUM_CLASSES:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(NUM_CLASSES)}")
    if transform is None:
        transform = {"train": finetune_transform, "val": eval_transform}[split](img_size)
    root = DATA_ROOT / name
    train = split == "train"
    if name == "stl10":
        _require(root / "stl10_binary", name)
        tv_split = {"pretrain": "unlabeled", "train": "train", "val": "test"}[split]
        return datasets.STL10(str(root), split=tv_split, transform=transform)
    if split == "pretrain":
        raise ValueError(f"{name} has no pretrain split")
    if name == "cifar10":
        _require(root / "cifar-10-batches-py", name)
        return datasets.CIFAR10(str(root), train=train, transform=transform)
    if name == "cifar100":
        _require(root / "cifar-100-python", name)
        return datasets.CIFAR100(str(root), train=train, transform=transform)
    _require(root / "flowers-102", name)
    parts = [datasets.Flowers102(str(root), split=s, transform=transform)
             for s in (("train", "val") if train else ("test",))]
    return ConcatDataset(parts) if train else parts[0]
