"""Does this environment and GPU reproduce the segmentation cache, and how fast?

    python scripts/segmentation/segcache_env_check.py --dataset imagenet1k --num-images 30 --out check.json

Re-segments images the cache already holds, through the same code path and
settings scripts/segmentation/precompute_segmentations.py uses -- checked, not assumed: the
settings it would write to meta.json must equal the cache's, or it exits -- and
compares each new label map with the stored one. Every segmentation is timed, so
the same run gives this GPU's throughput.

Region ids are arbitrary labels, so agreement is measured on the partition:
  exact        the id arrays are identical
  pixel_agree  each region mapped to the other map's region it overlaps most;
               the fraction of pixels that land in their own region under that
               mapping, the lower of the two directions (1.0 = same partition)
  regions      region counts, new vs stored

The cache was itself written on a mix of GPUs (A100, A6000, A40, V100), so run
this once in the original environment too: that run is the baseline a new
environment has to match.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def pixel_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of pixels whose region in `a`, mapped to its best-overlapping region in `b`, holds them."""
    m = int(b.max()) + 1
    joint = np.bincount(a.ravel().astype(np.int64) * m + b.ravel(),
                        minlength=(int(a.max()) + 1) * m).reshape(-1, m)
    return float(joint.max(axis=1).sum() / a.size)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="pretrain")
    parser.add_argument("--backbone", default="sam2")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=250)
    parser.add_argument("--num-images", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    import torch
    from PIL import Image
    from data.datasets import build_dataset
    from scripts.segmentation.precompute_segmentations import (CACHE_ROOT, build_meta, cache_dir, chunk_path,
                                                  read_label_map)
    from scripts.segmentation.sam_preview import (DEFAULT_MODEL, build_segmenter, label_map_from_masks,
                                     segment_resolution)

    # The same settings object precompute_segmentations.main builds; the meta
    # comparison below fails if the two ever drift apart.
    seg_args = argparse.Namespace(
        backbone=args.backbone, model=DEFAULT_MODEL.get(args.backbone),
        dataset=args.dataset, split=args.split, img_size=args.img_size,
        patch_size=args.patch_size, points_per_side=16, pred_iou_thresh=0.88,
        stability_score_thresh=0.95, use_fast=False, yolo_conf=0.25,
        min_region_patches=0.0, slic_region_patches=16.0)
    size = segment_resolution(seg_args)
    data = build_dataset(args.dataset, split=args.split, img_size=args.img_size,
                         transform=lambda x: x)
    total = len(data)
    directory = cache_dir(args.dataset, args.split, args.backbone, size, CACHE_ROOT)
    wanted = json.loads(json.dumps(build_meta(args, seg_args, size, total)))
    if json.loads((directory / "meta.json").read_text()) != wanted:
        raise SystemExit(f"{directory}/meta.json differs from this run's settings -- not comparable")

    done = [s for s in range(0, total, args.chunk_size)
            if chunk_path(directory, s, min(s + args.chunk_size, total)).exists()]
    rng = np.random.default_rng(args.seed)
    starts = rng.choice(done, args.num_images, replace=False)
    indices = sorted(int(s + rng.integers(0, min(args.chunk_size, total - s))) for s in starts)

    device = 0 if torch.cuda.is_available() else -1
    segment, description = build_segmenter(seg_args, device)
    gpu = torch.cuda.get_device_name(0) if device == 0 else "cpu"
    print(f"{gpu}  torch {torch.__version__}  numpy {np.__version__}\n{description}", flush=True)

    rows = []
    for index in indices:
        item = data[index]
        image = (item[0] if isinstance(item, (tuple, list)) else item).convert("RGB")
        width, height = image.size
        scale = size / min(width, height)
        image = image.resize((max(1, round(width * scale)), max(1, round(height * scale))),
                             Image.BICUBIC)
        if device == 0:
            torch.cuda.synchronize()
        began = time.time()
        masks, _ = segment(image)
        labels = label_map_from_masks(masks, (image.size[1], image.size[0])).astype(np.uint16)
        if device == 0:
            torch.cuda.synchronize()
        seconds = time.time() - began
        stored = read_label_map(directory, index)
        same_shape = labels.shape == stored.shape
        agree = (min(pixel_agreement(labels, stored), pixel_agreement(stored, labels))
                 if same_shape else 0.0)
        rows.append({"index": index, "seconds": seconds, "same_shape": same_shape,
                     "exact": bool(same_shape and np.array_equal(labels, stored)),
                     "pixel_agree": agree, "regions_new": int(labels.max()) + 1,
                     "regions_stored": int(stored.max()) + 1})
        print(f"image {index:8d}  {seconds:6.1f} s  exact {rows[-1]['exact']!s:5s}  "
              f"agree {agree:.4f}  regions {rows[-1]['regions_new']} vs "
              f"{rows[-1]['regions_stored']}", flush=True)

    timed = [r["seconds"] for r in rows[1:]]            # the first call pays for warm-up
    agree = np.asarray([r["pixel_agree"] for r in rows])
    summary = {"gpu": gpu, "torch": torch.__version__, "numpy": np.__version__,
               "images": len(rows), "exact": sum(r["exact"] for r in rows),
               "pixel_agree_mean": float(agree.mean()), "pixel_agree_min": float(agree.min()),
               "seconds_median": float(np.median(timed)), "img_per_s": 1.0 / float(np.mean(timed)),
               "rows": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=1))
    print(f"\n{gpu}: exact {summary['exact']}/{len(rows)}   pixel agreement mean "
          f"{summary['pixel_agree_mean']:.4f} min {summary['pixel_agree_min']:.4f}   "
          f"{summary['seconds_median']:.1f} s/img median ({summary['img_per_s']:.3f} img/s)\n{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
