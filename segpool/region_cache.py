"""Region maps computed offline by tools/precompute_regions.py, read back at training time.

The cache holds one map per FULL source image, resized so its shorter side is meta["size"]:

    <cache>/meta.json                       settings
    <cache>/rows_<start>_<end>.npy          uint16, maps of images start..end-1, flattened, concatenated
    <cache>/rows_<start>_<end>.shapes.npy   int32 (n, 2), the (h, w) of each map

CachedSegmentationDataset draws the random crop and flip once and applies them to the image (as
the standard MAE transform does) and to the map (nearest lookup at each output pixel's centre).
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as F

from segpool.paths import REGION_ROOT

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def cache_dir(dataset: str, split: str, backbone: str, size: int, root: Path = REGION_ROOT) -> Path:
    return root / dataset / f"{split}_{backbone}_{size}"


def chunk_path(directory: Path, start: int, end: int) -> Path:
    return directory / f"rows_{start:07d}_{end:07d}.npy"


def shapes_path(directory: Path, start: int, end: int) -> Path:
    return directory / f"rows_{start:07d}_{end:07d}.shapes.npy"


def resolve_cache(dataset: str, setting: str | Path, split: str = "pretrain",
                  backbone: str = "sam2") -> Path:
    """`auto` -> the one <REGION_ROOT>/<dataset>/<split>_<backbone>_<size> there is."""
    if str(setting) != "auto":
        path = Path(setting)
        if not (path / "meta.json").exists():
            raise FileNotFoundError(f"no segmentation cache at {path} (meta.json missing)")
        return path
    found = sorted((REGION_ROOT / dataset).glob(f"{split}_{backbone}_*/meta.json"))
    if len(found) != 1:
        raise FileNotFoundError(
            f"expected exactly one {split}_{backbone}_* cache under {REGION_ROOT / dataset}, "
            f"found {[str(p.parent) for p in found]}. Pass the cache directory instead of 'auto'.")
    return found[0].parent


class SegmentationCache:
    """Random access to the label maps of one cache directory."""

    def __init__(self, directory: str | Path, max_open_chunks: int = 64):
        self.directory = Path(directory)
        self.meta = json.loads((self.directory / "meta.json").read_text())
        self.chunk = int(self.meta["chunk_size"])
        self.total = int(self.meta["num_images"])
        self.max_open = max_open_chunks
        self._open: OrderedDict = OrderedDict()     # start -> (memmap, offsets, shapes)

    def _bounds(self, index: int) -> tuple[int, int]:
        start = (index // self.chunk) * self.chunk
        return start, min(start + self.chunk, self.total)

    def available_indices(self) -> list[int]:
        """Every image whose chunk is complete on disk (the data file is written last)."""
        indices = []
        for start in range(0, self.total, self.chunk):
            end = min(start + self.chunk, self.total)
            if chunk_path(self.directory, start, end).exists():
                indices.extend(range(start, end))
        return indices

    def _chunk(self, start: int, end: int):
        entry = self._open.get(start)
        if entry is None:
            shapes = np.load(shapes_path(self.directory, start, end))
            offsets = np.concatenate([[0], np.cumsum(shapes[:, 0].astype(np.int64) * shapes[:, 1])])
            flat = np.load(chunk_path(self.directory, start, end), mmap_mode="r")
            entry = (flat, offsets, shapes)
            self._open[start] = entry
            # Bounded, so a DataLoader worker walking a large cache does
            # not hold thousands of mappings open at once.
            while len(self._open) > self.max_open:
                self._open.popitem(last=False)
        else:
            self._open.move_to_end(start)
        return entry

    def label_map(self, index: int) -> np.ndarray:
        start, end = self._bounds(index)
        flat, offsets, shapes = self._chunk(start, end)
        i = index - start
        h, w = shapes[i]
        return np.asarray(flat[offsets[i]:offsets[i + 1]]).reshape(int(h), int(w))

    def __getstate__(self):
        # Memory maps do not cross into DataLoader workers; each reopens its own.
        state = self.__dict__.copy()
        state["_open"] = OrderedDict()
        return state


def crop_label_map(labels: np.ndarray, source_size: tuple[int, int],
                   box: tuple[int, int, int, int], out_size: int) -> np.ndarray:
    """The label map of the crop `box` (top, left, height, width) of the SOURCE image.

    `source_size` is the source image's (width, height); `labels` may be at any
    resolution of that image. Each output pixel takes the id at its own centre,
    mapped into label-map coordinates: output u covers source x = left +
    (u + 0.5) * width / out_size, which lies in label column floor(x * W_l / W).
    """
    top, left, height, width = box
    src_w, src_h = source_size
    lab_h, lab_w = labels.shape
    centres = (np.arange(out_size) + 0.5) / out_size
    rows = np.floor((top + centres * height) * lab_h / src_h).astype(np.int64)
    cols = np.floor((left + centres * width) * lab_w / src_w).astype(np.int64)
    rows = np.clip(rows, 0, lab_h - 1)
    cols = np.clip(cols, 0, lab_w - 1)
    return labels[rows[:, None], cols[None, :]]


class CachedSegmentationDataset(Dataset):
    """(image, class label, region ids) with ONE crop and flip shared by image and ids.

    `base` must return the untransformed PIL image, in the same order the cache
    was computed in (build it with transform=identity). Returns the image
    normalised with the ImageNet statistics, and an int32 (img_size, img_size)
    label map.
    """

    def __init__(self, base: Dataset, cache: SegmentationCache, img_size: int,
                 scale: tuple[float, float] = (0.2, 1.0),
                 ratio: tuple[float, float] = (3 / 4, 4 / 3),
                 indices: list[int] | None = None):
        if len(base) != cache.total:
            raise ValueError(f"dataset has {len(base)} images, cache was built for "
                             f"{cache.total} -- not the same enumeration")
        self.base, self.cache, self.img_size = base, cache, int(img_size)
        self.scale, self.ratio = scale, ratio
        self.indices = cache.available_indices() if indices is None else list(indices)
        self.finish = transforms.Compose([
            transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        self.size = int(cache.meta["size"])

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        index = self.indices[item]
        sample = self.base[index]
        image, target = sample if isinstance(sample, (tuple, list)) else (sample, -1)
        image = image.convert("RGB")
        labels = self.cache.label_map(index)

        # The cache resized the source so its shorter side is `size`, with
        # Python's round(). Any other shape means the map is not of this image.
        width, height = image.size
        factor = self.size / min(width, height)
        expected = (max(1, round(height * factor)), max(1, round(width * factor)))
        if labels.shape != expected:
            raise ValueError(f"image {index}: label map {labels.shape}, expected {expected} "
                             f"for a {width}x{height} source -- cache and dataset disagree")

        box = transforms.RandomResizedCrop.get_params(image, self.scale, self.ratio)
        image = F.resized_crop(image, *box, [self.img_size, self.img_size],
                               interpolation=transforms.InterpolationMode.BICUBIC)
        ids = crop_label_map(labels, (width, height), box, self.img_size)
        if torch.rand(1).item() < 0.5:                  # as RandomHorizontalFlip draws it
            image = F.hflip(image)
            ids = ids[:, ::-1]
        return self.finish(image), target, torch.from_numpy(np.ascontiguousarray(ids, dtype=np.int32))
