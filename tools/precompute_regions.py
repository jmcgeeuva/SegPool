#!/usr/bin/env python
"""Precompute the region map of every pre-training image (evaluation environment).

    python tools/precompute_regions.py --prepare       # writes meta.json, once
    python tools/precompute_regions.py                 # computes the missing chunks
    python tools/precompute_regions.py --verify        # checks the finished cache

SAM 2 takes about 6.4 s per image, too slow for the training loop. The full image is segmented, with
its shorter side resized to 224 px for STL-10, and stored in chunks of 250 images under
$SEGPOOL_REGIONS/stl10/pretrain_<backbone>_<size>/ (format: segpool/region_cache.py).

Finished chunks are skipped, so an interrupted run resumes. To use several GPUs, start one process
per GPU with --num-workers N --worker 0..N-1; each chunk belongs to exactly one worker.

SLIC superpixels (ablation): add --backbone slic --slic-region-patches 30.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from segpool.paths import REGION_ROOT  # noqa: E402
from segpool.region_cache import SegmentationCache, cache_dir, chunk_path, shapes_path  # noqa: E402


def build_meta(args, size: int, total: int) -> dict:
    from segpool.regions import DEFAULT_MODEL, PARTITION, SAM2_GENERATE, SAM2_HOLE_FILL
    return {
        "dataset": args.dataset, "split": "pretrain", "backbone": args.backbone,
        **({"slic_region_patches": args.slic_region_patches} if args.backbone == "slic" else {}),
        "model": Path(DEFAULT_MODEL[args.backbone]).name, "size": size, "patch_size": args.patch_size,
        "num_images": total, "chunk_size": args.chunk_size, "dtype": "uint16",
        "layout": "rows_<start>_<end>.npy = flat uint16 region ids of images "
                  "start..end-1 concatenated; rows_<start>_<end>.shapes.npy = (n, 2) "
                  "int32 (h, w) of each; ids contiguous from 0 per image; the FULL "
                  "source image resized so its SHORTER side is `size`, aspect kept",
        "sam2_generate": SAM2_GENERATE, "sam2_hole_fill": SAM2_HOLE_FILL,
        "partition": PARTITION,
    }


def prepare(directory: Path, meta: dict) -> int:
    """Create the cache and its meta.json. Run it once, before any worker starts: it also removes
    the temp files of killed writes."""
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
    """Check every chunk (present, right dtype and size) and read `sample` random maps back (0 = all):
    region ids must be contiguous from 0. Empty lists in the report mean the cache is sound."""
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
    cache = SegmentationCache(directory)
    for index in pick:
        ids = np.unique(cache.label_map(int(index)))
        if not np.array_equal(ids, np.arange(len(ids))):
            report["problems"].append(f"image {index}: region ids not contiguous from 0")
    report["checked_images"] = len(pick)
    report["done_images"], report["total_images"] = len(done), total
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="stl10", choices=("stl10",))
    parser.add_argument("--backbone", default="sam2", choices=("sam2", "slic"))
    parser.add_argument("--worker", type=int, default=0, help="index of this process")
    parser.add_argument("--num-workers", type=int, default=1, help="number of processes, one per GPU")
    parser.add_argument("--chunk-size", type=int, default=250)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--slic-region-patches", type=float, default=16.0,
                        help="slic only: target region AREA in patches (recorded in meta.json)")
    parser.add_argument("--limit", type=int, default=None,
                        help="only the first N images -- for testing the pipeline")
    parser.add_argument("--cache-root", type=Path, default=REGION_ROOT)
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
    from evaluation.datasets import NATIVE_SIZE, build_dataset
    from segpool.regions import (DEFAULT_MODEL, build_segmenter, label_map_from_masks,
                                 segment_resolution)

    size = segment_resolution(args.backbone, NATIVE_SIZE[args.dataset], args.img_size)
    data = build_dataset(args.dataset, split="pretrain", transform=lambda x: x)
    total = len(data) if args.limit is None else min(args.limit, len(data))
    out = cache_dir(args.dataset, "pretrain", args.backbone, size, args.cache_root)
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

    wanted = json.loads(json.dumps(build_meta(args, size, total)))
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
    slot, slots = args.worker, args.num_workers
    mine = [s for i, s in enumerate(starts) if i % slots == slot]
    todo = [s for s in mine if not chunk_path(out, s, min(s + args.chunk_size, total)).exists()]
    print(f"[regions] {out}")
    print(f"[regions] slot {slot}/{slots}: {len(mine)} chunks assigned, {len(todo)} to do, "
          f"{len(mine) - len(todo)} already on disk", flush=True)
    if not todo:
        return 0

    device = 0 if torch.cuda.is_available() else -1
    segment, description = build_segmenter(args.backbone, DEFAULT_MODEL[args.backbone], device,
                                           args.patch_size, args.slic_region_patches)
    print(f"[regions] {description}   size {size}px", flush=True)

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
            masks = segment(image)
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
        print(f"[regions] chunk {start}-{end}  ({n}/{len(todo)})  "
              f"{rate:.3f} img/s  ETA {left / rate / 3600:.1f} h", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
