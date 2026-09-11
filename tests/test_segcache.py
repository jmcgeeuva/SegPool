"""The segmentation cache, read back and cropped together with the image.

The property that matters is ALIGNMENT: after the random crop and flip, the
region id at every pixel must be the region the image shows there. Checked on
synthetic sources whose colours encode the same block partition as their label
map, at label resolutions both below and above the source's -- ImageNet is
segmented near native size, STL-10's 96 px is segmented at 224.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.datasets import IMAGENET_MEAN, IMAGENET_STD
from data.segcache import CachedSegmentationDataset, SegmentationCache, crop_label_map
from scripts.precompute_segmentations import chunk_path, shapes_path

ROWS, COLS = 3, 4
PALETTE = np.array([[r, g, b] for r in (0, 127, 255) for g in (0, 127, 255)
                    for b in (0, 127, 255)][1:ROWS * COLS + 1], dtype=np.uint8)


def blocks(width: int, height: int) -> np.ndarray:
    """Block id of every pixel of a width x height raster, from its centre."""
    x = (np.arange(width) + 0.5) / width
    y = (np.arange(height) + 0.5) / height
    return (np.floor(y * ROWS)[:, None] * COLS + np.floor(x * COLS)[None, :]).astype(np.int64)


def write_cache(root: Path, sources: list[tuple[int, int]], size: int, chunk: int) -> None:
    """A cache in precompute_segmentations' exact on-disk format."""
    maps = []
    for width, height in sources:
        factor = size / min(width, height)
        maps.append(blocks(round(width * factor), round(height * factor)).astype(np.uint16))
    (root / "meta.json").write_text(json.dumps(
        {"chunk_size": chunk, "num_images": len(sources), "size": size}))
    for start in range(0, len(sources), chunk):
        end = min(start + chunk, len(sources))
        np.save(shapes_path(root, start, end), np.asarray([m.shape for m in maps[start:end]], np.int32))
        np.save(chunk_path(root, start, end), np.concatenate([m.ravel() for m in maps[start:end]]))


class Sources(torch.utils.data.Dataset):
    def __init__(self, sizes):
        self.sizes = sizes

    def __len__(self):
        return len(self.sizes)

    def __getitem__(self, index):
        width, height = self.sizes[index]
        return Image.fromarray(PALETTE[blocks(width, height)]), index


def decode(image: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Block id each pixel's colour shows, and whether the colour is unambiguous."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    rgb = ((image * std + mean) * 255).permute(1, 2, 0).numpy()
    distance = np.linalg.norm(rgb[:, :, None, :] - PALETTE[None, None].astype(float), axis=-1)
    # Bicubic blends colours across a block edge; those pixels show no one block.
    return distance.argmin(-1), distance.min(-1) < 30


class TestAlignment(unittest.TestCase):

    def check(self, sources, size, img_size=32, draws=40):
        with tempfile.TemporaryDirectory() as tmp:
            write_cache(Path(tmp), sources, size, chunk=2)
            data = CachedSegmentationDataset(Sources(sources), SegmentationCache(tmp),
                                             img_size, scale=(0.3, 1.0))
            torch.manual_seed(0)
            agree = against_flip = counted = 0
            for draw in range(draws):
                image, target, ids = data[draw % len(data)]
                self.assertEqual(tuple(ids.shape), (img_size, img_size))
                self.assertEqual(target, draw % len(data))
                shown, clear = decode(image)
                ids = ids.numpy()
                agree += int((shown == ids)[clear].sum())
                against_flip += int((shown == ids[:, ::-1])[clear].sum())
                counted += int(clear.sum())
            return agree / counted, against_flip / counted

    def test_label_map_below_source_resolution(self):
        """ImageNet-like: non-square sources, segmented at a shorter side below theirs."""
        agreement, control = self.check([(150, 100), (100, 160), (120, 120)], size=64)
        self.assertGreater(agreement, 0.97)
        self.assertLess(control, agreement - 0.2, "control should expose a misaligned map")

    def test_label_map_above_source_resolution(self):
        """STL-10-like: a small square source, segmented at an upsampled size."""
        agreement, control = self.check([(40, 40), (40, 40), (40, 40)], size=93)
        self.assertGreater(agreement, 0.97)
        self.assertLess(control, agreement - 0.2)

    def test_full_box_at_native_size_is_the_map_itself(self):
        """The whole source, at the map's own size, samples every label pixel once."""
        labels = blocks(30, 30)
        np.testing.assert_array_equal(crop_label_map(labels, (30, 30), (0, 0, 30, 30), 30),
                                      labels)
        # A map at three times the source's resolution: each output pixel's centre
        # lands on the MIDDLE of its three label pixels. (At 2x it would land on an
        # edge between two, where either is a fair answer.)
        fine = blocks(90, 90)
        np.testing.assert_array_equal(crop_label_map(fine, (30, 30), (0, 0, 30, 30), 30),
                                      fine[1::3, 1::3])


class TestCacheIntegrity(unittest.TestCase):

    def test_wrong_shape_is_refused(self):
        """A map whose shape does not fit its source is not that source's map."""
        with tempfile.TemporaryDirectory() as tmp:
            write_cache(Path(tmp), [(150, 100), (100, 160)], size=64, chunk=2)
            data = CachedSegmentationDataset(Sources([(100, 160), (150, 100)]),
                                             SegmentationCache(tmp), 32)
            with self.assertRaises(ValueError):
                data[0]

    def test_only_complete_chunks_are_served(self):
        with tempfile.TemporaryDirectory() as tmp:
            sources = [(40, 40)] * 5
            write_cache(Path(tmp), sources, size=40, chunk=2)
            chunk_path(Path(tmp), 2, 4).unlink()        # a chunk not written yet
            cache = SegmentationCache(tmp)
            self.assertEqual(cache.available_indices(), [0, 1, 4])
            self.assertEqual(len(CachedSegmentationDataset(Sources(sources), cache, 32)), 3)


class TestModelUsesTheCache(unittest.TestCase):

    def test_given_labels_replace_the_segmenter(self):
        from tests.test_segpool import build
        model = build(1.0).train()

        def refuse(_images):
            raise AssertionError("segmented on the fly despite labels from the cache")
        model.mask_generator.segment_batch = refuse
        images = torch.randn(2, 3, 64, 64)
        labels = torch.as_tensor(np.stack([blocks(64, 64)] * 2), dtype=torch.int32)
        out = model(images, seg_labels=labels)
        self.assertTrue(torch.isfinite(out["loss"]))
        metrics = out["mask_metrics"]
        self.assertIn("segpool_target_defined", metrics)
        self.assertIn("segpool_pair_agreement", metrics)
        self.assertTrue(0.0 <= float(metrics["segpool_pair_agreement"]) <= 1.0)


if __name__ == "__main__":
    unittest.main()
