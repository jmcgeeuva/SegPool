#!/usr/bin/env python
"""Precompute full-coverage segmentation label maps for a dataset, in parallel.

segpool trains against a target built from a segmentation of each image. SAM2 at
the tuned settings costs ~6.4 s per image, 98% of it GPU inference, so it cannot
run inside the training step (6.9 minutes per batch of 64). It is computed once
here and read back at training time.

WHAT IS STORED
--------------
For every image in the split, the SAME full-coverage partition the figures draw
and segpool trains on (`label_map_from_masks`): SAM2's masks with overlaps
resolved, every group of unclaimed pixels its own region, one int id per pixel.
The FULL image is segmented, not the evaluation crop -- training takes random
crops anywhere in the frame, borders included, so the label map has to cover the
whole source.

Each image is resized so its SHORTER side is `size`, aspect ratio preserved, and
segmented at that shape. Square sources (STL-10: 96x96 -> 224x224) come out
square; ImageNet's 500x375 or 153x202 keep their proportions. Squashing them to
a square would put every region boundary in the wrong place relative to the
random crop the training loader later takes from the original image.

    <cache>/meta.json                   settings, so the cache is self-describing
    <cache>/rows_<start>_<end>.npy      uint16, the label maps of images start..end-1
                                        flattened and concatenated
    <cache>/rows_<start>_<end>.shapes.npy   int32 (n, 2), each map's (h, w)

Flat rather than a (n, h, w) block because shapes vary; uncompressed .npy so a
loader can memory-map it and read one image without touching the rest.

PARALLELISM
-----------
Work is divided into CHUNKS of consecutive images, dealt round-robin across
(array task x worker) slots, one worker per GPU. Round-robin rather than
contiguous blocks, so every slot gets a similar mix of images and none is left
holding the tail.

Shards are by image INDEX, not by class: STL-10 pretrains on its unlabeled
split, which has no classes to shard by.

NO SHARED WRITES
----------------
Every file in the cache has exactly ONE writer. `--prepare` writes meta.json once,
from a single process, before any worker starts; workers never touch it and
refuse to run without it. Each chunk belongs to exactly one worker. A chunk is
written to a temp file named after the writing process and renamed into place,
so it is either absent or complete -- never half-written.

(An earlier version let every worker create meta.json on startup. Two workers
starting together raced on one temp name and one of them crashed. That design
is gone rather than patched.)

RESUMABLE
---------
Chunks already on disk are skipped, so a job killed by the time limit loses at
most the chunk in progress and the next job carries on.

    sbatch --job-name=segcache-stl10 scripts/slurm/download_segmentations.sbatch stl10
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CACHE_ROOT = Path(os.environ.get(
    "UNIMASK_SEGCACHE_ROOT", "/standard/eng_vivastorage/unimodal_masking/segcache"))


def cache_dir(dataset: str, split: str, backbone: str, size: int, root: Path = CACHE_ROOT) -> Path:
    return root / dataset / f"{split}_{backbone}_{size}"


def chunk_path(directory: Path, start: int, end: int) -> Path:
    return directory / f"rows_{start:07d}_{end:07d}.npy"


def shapes_path(directory: Path, start: int, end: int) -> Path:
    return directory / f"rows_{start:07d}_{end:07d}.shapes.npy"


def read_label_map(directory: Path, index: int) -> np.ndarray:
    """Label map of image `index` -- the lookup the training loader will do."""
    meta = json.loads((directory / "meta.json").read_text())
    chunk = meta["chunk_size"]
    start = (index // chunk) * chunk
    end = min(start + chunk, meta["num_images"])
    shapes = np.load(shapes_path(directory, start, end))
    offsets = np.concatenate([[0], np.cumsum(shapes[:, 0].astype(np.int64) * shapes[:, 1])])
    flat = np.load(chunk_path(directory, start, end), mmap_mode="r")
    i = index - start
    h, w = shapes[i]
    return np.asarray(flat[offsets[i]:offsets[i + 1]]).reshape(h, w)


def build_meta(args, seg_args, size: int, total: int) -> dict:
    from scripts.segmentation.sam_preview import PARTITION, SAM2_GENERATE, SAM2_HOLE_FILL
    return {
        "dataset": args.dataset, "split": args.split, "backbone": args.backbone,
        **({"slic_region_patches": args.slic_region_patches} if args.backbone == "slic" else {}),
        "model": seg_args.model, "size": size, "patch_size": args.patch_size,
        "num_images": total, "chunk_size": args.chunk_size, "dtype": "uint16",
        "layout": "rows_<start>_<end>.npy = flat uint16 region ids of images "
                  "start..end-1 concatenated; rows_<start>_<end>.shapes.npy = (n, 2) "
                  "int32 (h, w) of each; ids contiguous from 0 per image; the FULL "
                  "source image resized so its SHORTER side is `size`, aspect kept",
        "sam2_generate": SAM2_GENERATE, "sam2_hole_fill": SAM2_HOLE_FILL,
        "partition": PARTITION,
    }


def prepare(directory: Path, meta: dict) -> int:
    """Create the cache and its meta.json -- the ONE place meta.json is written.

    Runs once, before any worker starts: from download_segmentations.sbatch
    inside its job, or from parallel_download_segmentations.sbatch's submit role
    before the array is queued. It also clears temp files left by writes that
    were killed: both scripts call it only when no other job for this cache is
    queued or running, so any temp file found here belongs to a process that no
    longer exists.
    """
    directory.mkdir(parents=True, exist_ok=True)
    for orphan in directory.glob("*.tmp*"):
        orphan.unlink()
    path = directory / "meta.json"
    if path.exists():
        if json.loads(path.read_text()) != meta:
            raise SystemExit(f"{path} holds different settings. Refusing to mix two "
                             f"configurations in one cache; delete it to start over.")
        print(f"[prepare] {path} present and matching")
        return 0
    tmp = path.with_name("meta.json.tmp")
    tmp.write_text(json.dumps(meta, indent=2))
    os.replace(tmp, path)
    print(f"[prepare] wrote {path}")
    return 0


def remaining(directory: Path, total: int, chunk: int) -> int:
    return sum(1 for s in range(0, total, chunk)
               if not chunk_path(directory, s, min(s + chunk, total)).exists())


def verify(directory: Path, sample: int = 500, seed: int = 0) -> dict:
    """Check a cache end to end. Returns what is wrong; empty lists mean sound.

    Structural checks run on EVERY chunk:
      * meta.json parses
      * every expected chunk exists (a missing one is work that never ran)
      * each data file has its shapes file, and the shapes account for exactly
        the number of values stored -- a torn or mismatched pair shows up here
      * uint16 dtype, one (h, w) per image, shorter side equal to meta's size

    Content checks run on `sample` random images (0 = all): each label map is
    read back and its region ids must be contiguous from 0, which is what
    label_map_from_masks produces and what a corrupted buffer would not.
    """
    import numpy as np
    report = {"problems": [], "missing": [], "stray_tmp": [], "checked_images": 0}
    try:
        meta = json.loads((directory / "meta.json").read_text())
    except Exception as exc:                       # noqa: BLE001
        report["problems"].append(f"meta.json unreadable: {exc}")
        return report
    total, chunk, size = meta["num_images"], meta["chunk_size"], meta["size"]
    done = []
    for start in range(0, total, chunk):
        end = min(start + chunk, total)
        data, shp = chunk_path(directory, start, end), shapes_path(directory, start, end)
        if not data.exists():
            report["missing"].append((start, end))
            continue
        if not shp.exists():
            report["problems"].append(f"{start}-{end}: data file without its shapes file")
            continue
        try:
            shapes = np.load(shp)
            flat = np.load(data, mmap_mode="r")
        except Exception as exc:                   # noqa: BLE001
            report["problems"].append(f"{start}-{end}: unreadable ({exc})")
            continue
        if shapes.shape != (end - start, 2):
            report["problems"].append(f"{start}-{end}: shapes {shapes.shape}, "
                                      f"expected ({end - start}, 2)")
            continue
        if flat.dtype != np.uint16:
            report["problems"].append(f"{start}-{end}: dtype {flat.dtype}, expected uint16")
        expected = int((shapes[:, 0].astype(np.int64) * shapes[:, 1]).sum())
        if flat.size != expected:
            report["problems"].append(f"{start}-{end}: {flat.size} values stored, "
                                      f"shapes account for {expected}")
            continue
        if (shapes.min(axis=1) != size).any():
            bad = int((shapes.min(axis=1) != size).sum())
            report["problems"].append(f"{start}-{end}: {bad} maps with shorter side != {size}")
        done.extend(range(start, end))
    report["stray_tmp"] = sorted(p.name for p in directory.glob("*.tmp*"))

    rng = np.random.default_rng(seed)
    pick = done if sample == 0 or sample >= len(done) else rng.choice(done, sample, replace=False)
    for index in pick:
        ids = np.unique(read_label_map(directory, int(index)))
        if not np.array_equal(ids, np.arange(len(ids))):
            report["problems"].append(f"image {index}: region ids not contiguous from 0")
    report["checked_images"] = len(pick)
    report["done_images"], report["total_images"] = len(done), total
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="pretrain")
    parser.add_argument("--backbone", default="sam2")
    parser.add_argument("--task", type=int, default=0, help="this array task's index")
    parser.add_argument("--num-tasks", type=int, default=1)
    parser.add_argument("--worker", type=int, default=0, help="this worker within the task")
    parser.add_argument("--num-workers", type=int, default=1, help="workers per task (1 per GPU)")
    parser.add_argument("--chunk-size", type=int, default=250)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--slic-region-patches", type=float, default=16.0,
                        help="slic only: target region AREA in patches (recorded in meta.json)")
    parser.add_argument("--limit", type=int, default=None,
                        help="only the first N images -- for testing the pipeline")
    parser.add_argument("--cache-root", default=None)
    parser.add_argument("--prepare", action="store_true",
                        help="create the cache and meta.json, then exit (one process only)")
    parser.add_argument("--remaining", action="store_true",
                        help="print how many chunks are still to do, then exit")
    parser.add_argument("--verify", action="store_true",
                        help="check the cache instead of computing; exit 1 on any problem")
    parser.add_argument("--verify-sample", type=int, default=500,
                        help="images whose content is read back (0 = every image)")
    args = parser.parse_args()

    import torch
    from PIL import Image
    from data.datasets import build_dataset
    from scripts.segmentation.sam_preview import (DEFAULT_MODEL, PARTITION, SAM2_GENERATE, SAM2_HOLE_FILL,
                                     build_segmenter, label_map_from_masks, segment_resolution)

    seg_args = argparse.Namespace(
        backbone=args.backbone, model=DEFAULT_MODEL.get(args.backbone),
        dataset=args.dataset, split=args.split, img_size=args.img_size,
        patch_size=args.patch_size, points_per_side=16, pred_iou_thresh=0.88,
        stability_score_thresh=0.95, use_fast=False, yolo_conf=0.25,
        min_region_patches=0.0, slic_region_patches=args.slic_region_patches)
    size = segment_resolution(seg_args)

    data = build_dataset(args.dataset, split=args.split, img_size=args.img_size,
                         transform=lambda x: x)
    total = len(data) if args.limit is None else min(args.limit, len(data))
    root = Path(args.cache_root) if args.cache_root else CACHE_ROOT
    out = cache_dir(args.dataset, args.split, args.backbone, size, root)
    if args.remaining:
        print(remaining(out, total, args.chunk_size))
        return 0
    if args.verify:
        report = verify(out, sample=args.verify_sample)
        print(f"[verify] {out}")
        print(f"[verify] images done {report.get('done_images', 0):,} / "
              f"{report.get('total_images', '?'):,}   content-checked {report['checked_images']:,}")
        print(f"[verify] missing chunks {len(report['missing'])}   "
              f"problems {len(report['problems'])}   stray temp files {len(report['stray_tmp'])}")
        for start, end in report["missing"][:20]:
            print(f"   missing  rows {start}-{end}")
        for problem in report["problems"][:20]:
            print(f"   PROBLEM  {problem}")
        for name in report["stray_tmp"][:20]:
            print(f"   stray    {name}   (a crashed write; harmless, safe to delete)")
        return 1 if report["problems"] or report["missing"] else 0

    wanted = json.loads(json.dumps(build_meta(args, seg_args, size, total)))
    if args.prepare:
        return prepare(out, wanted)

    meta_path = out / "meta.json"
    if not meta_path.exists():
        raise SystemExit(f"{meta_path} missing -- run with --prepare first. Workers never "
                         f"create it: a single writer is what keeps the cache race-free.")
    if json.loads(meta_path.read_text()) != wanted:
        raise SystemExit(f"{meta_path} was written with different settings. Refusing to "
                         f"mix two configurations in one cache; delete it to start over.")

    starts = list(range(0, total, args.chunk_size))
    slot, slots = args.task * args.num_workers + args.worker, args.num_tasks * args.num_workers
    mine = [s for i, s in enumerate(starts) if i % slots == slot]
    todo = [s for s in mine if not chunk_path(out, s, min(s + args.chunk_size, total)).exists()]
    print(f"[segcache] {out}")
    print(f"[segcache] slot {slot}/{slots}: {len(mine)} chunks assigned, {len(todo)} to do, "
          f"{len(mine) - len(todo)} already on disk", flush=True)
    if not todo:
        return 0

    device = 0 if torch.cuda.is_available() else -1
    segment, description = build_segmenter(seg_args, device)
    print(f"[segcache] {description}   size {size}px", flush=True)

    done, began = 0, time.time()
    for n, start in enumerate(todo, 1):
        end = min(start + args.chunk_size, total)
        maps, shapes = [], []
        for index in range(start, end):
            item = data[index]
            image = (item[0] if isinstance(item, (tuple, list)) else item).convert("RGB")
            width, height = image.size
            scale = size / min(width, height)
            image = image.resize((max(1, round(width * scale)), max(1, round(height * scale))),
                                 Image.BICUBIC)
            masks, _ = segment(image)
            labels = label_map_from_masks(masks, (image.size[1], image.size[0]))
            if labels.max() >= np.iinfo(np.uint16).max:
                raise OverflowError(f"image {index}: {labels.max() + 1} regions exceed uint16")
            maps.append(labels.astype(np.uint16).ravel())
            shapes.append(labels.shape)
        # Shapes first, data last: the DATA file's presence is the completion
        # marker the resume check looks for, so it must be the final rename.
        for final, payload in ((shapes_path(out, start, end), np.asarray(shapes, np.int32)),
                               (chunk_path(out, start, end), np.concatenate(maps))):
            # Per-process temp name too: chunks are disjoint by construction, but
            # a resubmission overlapping a still-running task must not be able to
            # interleave two writers into one temp file.
            tmp = final.with_name(f"{final.name}.tmp.{os.getpid()}.npy")
            np.save(tmp, payload)
            os.replace(tmp, final)
        done += end - start
        rate = done / (time.time() - began)
        left = sum(min(s + args.chunk_size, total) - s for s in todo[n:])
        print(f"[segcache] chunk {start}-{end}  ({n}/{len(todo)})  "
              f"{rate:.3f} img/s  ETA {left / rate / 3600:.1f} h", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
