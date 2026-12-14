"""Datasets, reachable from main.py by config name.

Pretraining     : imagenet100, imagenet1k, stl10
Transfer eval   : cifar10, cifar100, flowers102, inaturalist
Fine-grained    : cub200, cars, aircraft, pets
Segmentation    : voc  -- registered but NOT implemented; see tasks/segmentation.py

The evaluation protocol (ImageNet-100 + STL-10 pretraining, transfer to
CIFAR-10/100, Flowers102 and iNaturalist) mirrors ADIOS, so the numbers are
directly comparable to the closest prior work rather than to a protocol invented
here.

Everything lives under DATA_ROOT on shared storage. Nothing downloads
implicitly: `data/prepare/` holds explicit fetch scripts, and a missing dataset
raises with the command that would create it. An implicit download inside a
dataloader on a compute node is how a job spends its first hour failing to reach
the internet.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict

from torch.utils.data import Dataset
from torchvision import datasets, transforms

DATA_ROOT = Path(os.environ.get(
    "UNIMASK_DATA_ROOT", "/standard/eng_vivastorage/unimodal_masking/datasets"
))

# The full ILSVRC-2012 set, as kagglehub lays it out. Outside DATA_ROOT because
# it was staged separately; override with UNIMASK_IMAGENET1K_ROOT.
IMAGENET1K_ROOT = Path(os.environ.get(
    "UNIMASK_IMAGENET1K_ROOT",
    "/standard/eng_vivastorage/imagenet/.kagglehub/competitions/"
    "imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC"))

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DATASET_REGISTRY: Dict[str, Callable] = {}
DATASET_INFO: Dict[str, dict] = {}


def register_dataset(name: str, *, num_classes: int, native_size: int,
                     splits: tuple[str, ...], notes: str = ""):
    def wrap(fn: Callable) -> Callable:
        DATASET_REGISTRY[name] = fn
        DATASET_INFO[name] = {
            "num_classes": num_classes, "native_size": native_size,
            "splits": splits, "notes": notes,
        }
        return fn
    return wrap


class DatasetNotPrepared(FileNotFoundError):
    """Raised when a dataset is not on disk, naming the script that fetches it."""

    def __init__(self, name: str, path: Path):
        super().__init__(
            f"dataset {name!r} not found at {path}\n"
            f"Fetch it first:  python -m data.prepare.fetch {name}\n"
            f"Datasets are never downloaded implicitly from a training job -- a "
            f"compute node may have no outbound network, and a partial download "
            f"shared between concurrent jobs corrupts every one of them."
        )


# --------------------------------------------------------------------------- #
# Transforms
# --------------------------------------------------------------------------- #

def pretrain_transform(img_size: int, scale: tuple[float, float] = (0.2, 1.0)):
    """MAE's pretraining augmentation: aggressive random-resized crop + flip.

    Nothing colour-based. The reconstruction target is the augmented image
    itself, so a colour jitter would ask the network to reconstruct a
    distortion it cannot observe.
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=scale,
                                     interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform(img_size: int, crop_pct: float = 0.875):
    resize = int(round(img_size / crop_pct))
    return transforms.Compose([
        transforms.Resize(resize, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def finetune_transform(img_size: int):
    """Milder crop than pretraining, plus flip. Used for linear probe and finetune
    training splits."""
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.5, 1.0),
                                     interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# --------------------------------------------------------------------------- #
# Pretraining datasets
# --------------------------------------------------------------------------- #

@register_dataset("imagenet100", num_classes=100, native_size=224,
                  splits=("pretrain", "train", "val"),
                  notes="100-class ImageNet subset (Tian et al., CMC class list)")
def build_imagenet100(split: str, transform, root: Path | None = None) -> Dataset:
    root = Path(root or DATA_ROOT / "imagenet100")
    folder = root / ("train" if split in ("pretrain", "train") else "val")
    if not folder.is_dir():
        raise DatasetNotPrepared("imagenet100", folder)
    return datasets.ImageFolder(folder, transform=transform)


def imagenet1k_manifest() -> Path:
    return DATA_ROOT / "imagenet1k" / "train_manifest.tsv"


def write_imagenet1k_manifest(root: Path | None = None) -> Path:
    """List every ImageNet-1k training image once, in a fixed sorted order.

    Two reasons this is a file rather than an ImageFolder scan:

      * ORDER IS AN INTERFACE. The segmentation cache is indexed by dataset
        position, so the precompute and the training loader must enumerate the
        images identically. A written manifest makes that a fact rather than an
        assumption about two directory walks agreeing.
      * SCALE. The precompute runs as thousands of processes; each scanning
        1.28M files on shared storage would be billions of metadata calls.

    Classes are sorted by WordNet id and files by name within each class, which
    matches torchvision's ImageFolder, so class indices follow the standard
    convention. Run once, on the login node:

        python -c "from data.datasets import write_imagenet1k_manifest as w; w()"
    """
    root = Path(root or IMAGENET1K_ROOT)
    train = root / "train"
    classes = sorted(e.name for e in os.scandir(train) if e.is_dir())
    rows = []
    for index, wnid in enumerate(classes):
        names = sorted(e.name for e in os.scandir(train / wnid)
                       if e.is_file() and e.name.lower().endswith((".jpeg", ".jpg", ".png")))
        rows.extend(f"train/{wnid}/{name}\t{index}" for name in names)
    out = imagenet1k_manifest()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tsv.tmp")
    tmp.write_text("\n".join(rows) + "\n")
    os.replace(tmp, out)
    return out


class ManifestImageDataset(Dataset):
    """Images read in the order a manifest lists them -- see write_imagenet1k_manifest."""

    def __init__(self, root: Path, manifest: Path, transform=None):
        self.root = Path(root)
        self.samples = [(path, int(label)) for path, label in
                        (line.split("\t") for line in manifest.read_text().splitlines())]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        from PIL import Image
        path, label = self.samples[index]
        with open(self.root / path, "rb") as handle:
            image = Image.open(handle).convert("RGB")
        return (self.transform(image) if self.transform else image), label


@register_dataset("imagenet1k", num_classes=1000, native_size=224,
                  splits=("pretrain", "train"),
                  notes="full ILSVRC-2012 train set, manifest-indexed. No 'val': the "
                        "kagglehub validation folder is flat, labelled by a CSV.")
def build_imagenet1k(split: str, transform, root: Path | None = None) -> Dataset:
    manifest = imagenet1k_manifest()
    if not manifest.exists():
        raise FileNotFoundError(
            f"ImageNet-1k manifest not found at {manifest}\n"
            f"Build it once, on the login node:\n"
            f'  python -c "from data.datasets import write_imagenet1k_manifest as w; w()"')
    return ManifestImageDataset(Path(root or IMAGENET1K_ROOT), manifest, transform)


@register_dataset("stl10", num_classes=10, native_size=96,
                  splits=("pretrain", "train", "val"),
                  notes="96x96 native; pretraining uses the 100k unlabeled split")
def build_stl10(split: str, transform, root: Path | None = None) -> Dataset:
    root = Path(root or DATA_ROOT / "stl10")
    if not (root / "stl10_binary").is_dir():
        raise DatasetNotPrepared("stl10", root)
    # The unlabeled split is the whole point of STL-10 for self-supervision:
    # 100k images against 5k labeled training images.
    tv_split = {"pretrain": "unlabeled", "train": "train", "val": "test"}[split]
    return datasets.STL10(str(root), split=tv_split, transform=transform, download=False)


# --------------------------------------------------------------------------- #
# Transfer-evaluation datasets
# --------------------------------------------------------------------------- #

@register_dataset("cifar10", num_classes=10, native_size=32,
                  splits=("train", "val"), notes="")
def build_cifar10(split: str, transform, root: Path | None = None) -> Dataset:
    root = Path(root or DATA_ROOT / "cifar10")
    if not (root / "cifar-10-batches-py").is_dir():
        raise DatasetNotPrepared("cifar10", root)
    return datasets.CIFAR10(str(root), train=(split == "train"),
                            transform=transform, download=False)


@register_dataset("cifar100", num_classes=100, native_size=32,
                  splits=("train", "val"), notes="")
def build_cifar100(split: str, transform, root: Path | None = None) -> Dataset:
    root = Path(root or DATA_ROOT / "cifar100")
    if not (root / "cifar-100-python").is_dir():
        raise DatasetNotPrepared("cifar100", root)
    return datasets.CIFAR100(str(root), train=(split == "train"),
                             transform=transform, download=False)


@register_dataset("flowers102", num_classes=102, native_size=224,
                  splits=("train", "val"),
                  notes="train+val merged for fitting, 'test' split for reporting")
def build_flowers102(split: str, transform, root: Path | None = None) -> Dataset:
    root = Path(root or DATA_ROOT / "flowers102")
    if not (root / "flowers-102").is_dir():
        raise DatasetNotPrepared("flowers102", root)
    # Flowers102's official train and val splits are 10 images per class each.
    # The standard transfer protocol fits on both and reports on 'test'.
    if split == "train":
        from torch.utils.data import ConcatDataset
        return ConcatDataset([
            datasets.Flowers102(str(root), split=s, transform=transform, download=False)
            for s in ("train", "val")
        ])
    return datasets.Flowers102(str(root), split="test", transform=transform, download=False)


@register_dataset("inaturalist", num_classes=1010, native_size=224,
                  splits=("train", "val"),
                  notes="LARGE (~220GB for 2021). Gated behind UNIMASK_ALLOW_INAT=1")
def build_inaturalist(split: str, transform, root: Path | None = None,
                      version: str = "2021_train_mini") -> Dataset:
    root = Path(root or DATA_ROOT / "inaturalist")
    if os.environ.get("UNIMASK_ALLOW_INAT") != "1":
        raise RuntimeError(
            "iNaturalist is gated. The 2021 mini training set is ~42GB and the full "
            "set is ~220GB, so it is not fetched or loaded without an explicit "
            "opt-in. Set UNIMASK_ALLOW_INAT=1 once the data is staged."
        )
    target = version if split == "train" else "2021_valid"
    if not (root / target).is_dir():
        raise DatasetNotPrepared("inaturalist", root / target)
    return datasets.INaturalist(str(root), version=target, target_type="full",
                                transform=transform, download=False)


# --------------------------------------------------------------------------- #
# Fine-grained transfer (frozen-feature probes; see scripts/evaluation/transfer_suite.py)
# --------------------------------------------------------------------------- #

class HFDiskDataset(Dataset):
    """A Hugging Face dataset split saved with save_to_disk, as (image, label).

    Read with load_from_disk, so a job never touches the network or the HF cache;
    data.prepare.fetch writes the split once.
    """

    def __init__(self, path: Path, transform=None):
        from datasets import load_from_disk
        self.data = load_from_disk(str(path))
        self.transform = transform

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int):
        row = self.data[index]
        image = row["image"].convert("RGB")
        return (self.transform(image) if self.transform else image), int(row["label"])


def _hf_split(name: str, split: str, transform, root: Path | None) -> Dataset:
    folder = Path(root or DATA_ROOT / name) / ("train" if split == "train" else "test")
    if not folder.is_dir():
        raise DatasetNotPrepared(name, folder)
    return HFDiskDataset(folder, transform)


@register_dataset("cub200", num_classes=200, native_size=224, splits=("train", "val"),
                  notes="CUB-200-2011, official 5994/5794 split; 'val' is the test split")
def build_cub200(split: str, transform, root: Path | None = None) -> Dataset:
    return _hf_split("cub200", split, transform, root)


@register_dataset("cars", num_classes=196, native_size=224, splits=("train", "val"),
                  notes="Stanford Cars, official 8144/8041 split; 'val' is the test split")
def build_cars(split: str, transform, root: Path | None = None) -> Dataset:
    return _hf_split("cars", split, transform, root)


@register_dataset("aircraft", num_classes=100, native_size=224, splits=("train", "val"),
                  notes="FGVC-Aircraft variants; fit on trainval, report on test")
def build_aircraft(split: str, transform, root: Path | None = None) -> Dataset:
    root = Path(root or DATA_ROOT / "aircraft")
    if not (root / "fgvc-aircraft-2013b").is_dir():
        raise DatasetNotPrepared("aircraft", root)
    return datasets.FGVCAircraft(str(root), split="trainval" if split == "train" else "test",
                                 annotation_level="variant", transform=transform,
                                 download=False)


@register_dataset("pets", num_classes=37, native_size=224, splits=("train", "val"),
                  notes="Oxford-IIIT Pets breeds; fit on trainval, report on test")
def build_pets(split: str, transform, root: Path | None = None) -> Dataset:
    root = Path(root or DATA_ROOT / "pets")
    if not (root / "oxford-iiit-pet").is_dir():
        raise DatasetNotPrepared("pets", root)
    return datasets.OxfordIIITPet(str(root), split="trainval" if split == "train" else "test",
                                  target_types="category", transform=transform,
                                  download=False)


@register_dataset("voc", num_classes=21, native_size=224,
                  splits=("train", "val"),
                  notes="SEGMENTATION TRANSFER -- plumbing only, see tasks/segmentation.py")
def build_voc(split: str, transform, root: Path | None = None) -> Dataset:
    """Pascal VOC semantic segmentation transfer. Deliberately not implemented.

    The registration, the config entry and the eval-task hook all exist so that
    adding this is one file rather than a refactor. See tasks/segmentation.py
    for what it will do and why.
    """
    from tasks.segmentation import build_voc_segmentation
    return build_voc_segmentation(split=split, transform=transform, root=root)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def build_dataset(name: str, split: str, img_size: int,
                  root: Path | None = None, transform=None, **kwargs) -> Dataset:
    """Build a dataset by registry name.

    `split` is one of 'pretrain', 'train', 'val'. When `transform` is None a
    default is chosen from the split: the aggressive pretraining crop for
    'pretrain', the milder finetune crop for 'train', and a deterministic
    resize/centre-crop for 'val'.
    """
    if name not in DATASET_REGISTRY:
        raise KeyError(f"unknown dataset {name!r}. Registered: {sorted(DATASET_REGISTRY)}")
    info = DATASET_INFO[name]
    if split not in info["splits"]:
        raise ValueError(
            f"dataset {name!r} has no {split!r} split; available: {info['splits']}"
        )
    if transform is None:
        transform = {
            "pretrain": pretrain_transform,
            "train": finetune_transform,
            "val": eval_transform,
        }[split](img_size)
    return DATASET_REGISTRY[name](split=split, transform=transform, root=root, **kwargs)


def num_classes(name: str) -> int:
    return DATASET_INFO[name]["num_classes"]
