#!/usr/bin/env python
"""Look at what SAM actually segments on THIS project's data, at THIS resolution.

A preview, not a policy. It runs SAM's automatic mask generator over a few images
from the pretraining set, renders the segments, and prints the statistics that
decide whether segment-pooled difficulty is worth building at all.

WHY THE STATISTICS MATTER MORE THAN THE PICTURE
-----------------------------------------------
The proposal is to average the per-patch reconstruction loss within each segment
and rank segments instead of patches. The reason to do that is variance
reduction: the aleatoric term is patch-local (texture, noise, interpolation),
epistemic ignorance should be coherent across an object, so pooling at object
scale is a low-pass filter that cancels the first and keeps the second.

That argument has a scale precondition. A 224x224 image is a 14x14 grid of
16-pixel patches, so:

  * a segment much SMALLER than one patch pools nothing -- the average is over
    a single patch and the ranking is the per-patch ranking with extra steps
  * a segment covering most of the image pools everything -- there are two or
    three scores per image and the mask is nearly determined before the model
    says anything
  * the useful regime is a handful to a few dozen patches per segment

So the headline output is the distribution of segment size IN PATCHES, not the
number of masks.

SAM'S OUTPUT IS NOT A PARTITION
-------------------------------
The automatic generator emits many overlapping masks at multiple granularities
-- a whole animal, its head, its eye -- with no guarantee of covering the image.
Pooling needs a partition, so a later step will have to choose a granularity and
resolve overlaps. This script does NOT do that: it reports the overlap depth and
the uncovered fraction so the size of that problem is visible before anyone
designs around it.

STL-10 IS THE CASE TO LOOK AT HARDEST
-------------------------------------
It is natively 96x96 and this project upsamples it to 224 (see
configs/pretrain/stl10.yaml). SAM is therefore segmenting a bicubic upsample,
and whether it finds object structure or interpolation artefacts is exactly the
question. ImageNet-100 is native 224 but is not staged on this cluster.

--with-loss-profile: THE POOLING, DRAWN
---------------------------------------
Substitutes a SYNTHETIC per-patch loss -- a Gaussian bump centred on the image,
scaled to [0, 10], plus mild noise -- for the real reconstruction loss, and
shows what segment-averaging does to it. The point is to see the mechanism on a
signal whose right answer is known by construction: the centre is hard, the
corners are easy, and a correct pooling should reproduce that ordering at
segment granularity.

Nothing about it is a claim on real data. It is a wiring diagram.

A patch that straddles two segments is counted in BOTH averages, deliberately
(`--patch-membership overlap`, the default). That is the naive rule, it
double-counts, and the printed "patches counted more than once" line is how much
double-counting is happening -- which is the number that says whether a
partition step is optional or mandatory.

    python scripts/segmentation/sam_preview.py                          # 4 STL-10 images
    python scripts/segmentation/sam_preview.py --num-images 8 --points-per-side 32
    python scripts/segmentation/sam_preview.py --model facebook/sam-vit-huge

First run downloads weights (~375 MB for vit-base, ~2.6 GB for vit-huge) from
the HuggingFace hub. LOGIN NODE ONLY -- compute nodes here may have no outbound
network, which is the same reason data/prepare/fetch.py is login-node only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #

def load_images(dataset: str, split: str, img_size: int, count: int, seed: int):
    """Deterministic images at the resolution the model actually trains on.

    The pipeline transform is `eval_transform` MINUS the normalisation: SAM
    wants RGB in [0, 255], while everything downstream of `build_dataset`
    normalises with the ImageNet statistics. Resize/crop are kept identical
    (bicubic, crop_pct 0.875) so the segments line up with the patches the
    encoder will see, rather than with some other framing of the same photo.
    """
    from torchvision import transforms
    from data.datasets import build_dataset

    resize = int(round(img_size / 0.875))
    transform = transforms.Compose([
        transforms.Resize(resize, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
    ])
    data = build_dataset(dataset, split=split, img_size=img_size, transform=transform)

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(data), generator=generator)[:count].tolist()
    images = []
    for i in indices:
        item = data[i]
        images.append((item[0] if isinstance(item, (tuple, list)) else item).convert("RGB"))
    return images, indices


_NATIVE_CACHE: dict = {}


def native_resolution(dataset: str, split: str, probe: int = 8) -> int:
    """Median shortest side of the actual files, not the registry's figure.

    `DATASET_INFO[...]["native_size"]` is nominal and cannot be used for this:
    it reports 224 for flowers102, whose images are 500-751px on disk. Since the
    whole point is to avoid upsampling past the real resolution, the number has
    to come from the files.
    """
    key = (dataset, split)
    if key in _NATIVE_CACHE:
        return _NATIVE_CACHE[key]
    from data.datasets import build_dataset
    data = build_dataset(dataset, split=split, img_size=224, transform=lambda x: x)
    step = max(1, len(data) // probe)
    sides = []
    for i in range(0, min(len(data), step * probe), step):
        item = data[i]
        image = item[0] if isinstance(item, (tuple, list)) else item
        sides.append(min(image.size))
    _NATIVE_CACHE[key] = int(np.median(sides)) if sides else 224
    return _NATIVE_CACHE[key]


def segment_resolution(args) -> int:
    """Side length to segment at: the model's training size, capped by the data.

        min( model's own size ,  max( patch-grid size , the data's real size ) )

    The cap is the half that was missing. SAM asks for 1024, and STL-10 is
    96x96, so segmenting "at the model's resolution" meant an 11x bicubic
    upsample of a thumbnail -- SAM then found almost nothing in the smooth
    interpolation and its own iou/stability thresholds rejected what it did
    find (6 masks over two images, none in the useful size band). Upsampling
    past the source adds no information to segment, only cost.

    The floor at `img_size` keeps the segmentation from dropping BELOW the grid
    it will be pooled onto, which would throw away real boundary precision.
    """
    model_size = int(SEGMENT_SIZE.get(
        args.model, SEGMENT_SIZE_BY_BACKBONE.get(args.backbone, args.img_size)))
    native = native_resolution(args.dataset, args.split)
    return int(min(model_size, max(args.img_size, native)))


def downsample_masks(masks: list, size: int) -> list:
    """Bring masks from the segmentation resolution onto the patch grid.

    Nearest-neighbour, because these are label indicators: bilinear would invent
    fractional membership at every boundary, and the whole point of a partition
    is that membership is not fractional.
    """
    import cv2
    out = []
    for m in masks:
        if m.shape[0] == size and m.shape[1] == size:
            out.append(m)
            continue
        small = cv2.resize(m.astype(np.uint8), (size, size),
                           interpolation=cv2.INTER_NEAREST)
        if small.any():                       # a region can vanish when shrunk
            out.append(small.astype(bool))
    return out


# --------------------------------------------------------------------------- #
# Segmentation backbones
# --------------------------------------------------------------------------- #

# The resolution each segmenter was actually trained at, keyed by model.
#
# WHY THIS EXISTS. Segmentation here is a PREPROCESSING step -- it defines
# pooling regions, and nothing forces it to run at the patch grid's resolution.
# Feeding it 224 destroyed the answer twice over on a high-resolution dataset:
# our transform threw the detail away, and then the model's own processor
# bicubically upsampled 224 back to 512, so the network saw a 512 image carrying
# 224 pixels of information. Petal and limb boundaries were gone before the
# model ran.
#
# So the image is segmented at the model's own size, and the resulting LABEL MAP
# is downsampled to the patch grid with nearest-neighbour. Label maps survive
# that; images do not.
#
# This cannot help STL-10, which is natively 96x96 -- everything above that is
# interpolation either way. It should help flowers102 substantially, and that
# asymmetry is a reason to stop reading one ranking across both datasets.
SEGMENT_SIZE = {
    "facebook/sam-vit-base": 1024,           # SAM's own processor resizes to 1024
    "facebook/sam-vit-large": 1024,
    "facebook/sam-vit-huge": 1024,
    "openmmlab/upernet-convnext-base": 512,  # size={'height':512,'width':512}
    "openmmlab/upernet-convnext-tiny": 512,
    "nvidia/segformer-b0-finetuned-ade-512-512": 512,
    "facebook/mask2former-swin-large-ade-panoptic": 384,  # size + size_divisor 32
    "facebook/mask2former-swin-tiny-coco-panoptic": 384,
}
# Ultralytics defaults to 640 and letterboxes internally.
SEGMENT_SIZE_BY_BACKBONE = {"yolo": 640, "yoloe": 640, "yolosem": 640,
                            "sam2": 1024}   # SAM2's own image encoder size
# SLIC has no trained resolution, and its region size is defined in PATCHES, so
# it stays on the patch grid rather than acquiring a second scale to reconcile.

# Panoptic post-processing confidence. Left at the library defaults until now,
# which is worth knowing: overlap_mask_area_threshold silently DISCARDS a
# segment covered more than this much by others -- it removes regions rather
# than merging them.
# SAM2 "everything" mode settings, which do NOT survive predict().
#
# `predict()` validates kwargs against the YOLO config schema before
# `inference()` forwards them to `generate()`, so points_stride, conf_thres,
# stability_score_thresh, crop_n_layers and crop_nms_thresh are all rejected as
# "not a valid YOLO argument" -- even though generate() is the function that
# takes them. Subclassing the predictor and binding them inside generate() is
# what gets past that.
#
# The two knobs that DO survive predict() -- conf and iou -- were measured to be
# nearly inert here: conf=0.5 changed nothing (every mask already scores above
# it) and NMS at 0.3 removed two regions out of eighteen. These are the ones
# with real leverage, especially crop_n_layers, which runs a second pass over
# image crops and is why coverage improves rather than just the mask count.
#
# Values are the ones tuned by hand in notebooks/segmentation_backbones.ipynb.
SAM2_GENERATE = {
    "crop_n_layers": 1,              # 0 = single pass over the whole frame
    "points_stride": 32,             # point grid per side
    "conf_thres": 0.6,               # ultralytics default 0.88
    "stability_score_thresh": 0.6,   # ultralytics default 0.95
    "crop_nms_thresh": 0.7,
}

# Hole-filling applied to SAM2's masks, via ultralytics' own
# Predictor.remove_small_regions -- which fills holes AND drops islands smaller
# than min_area, then re-runs NMS. It exists but everything-mode never calls it;
# it is the equivalent of original SAM's min_mask_region_area.
#
# min_area is in PIXELS OF THE SEGMENTATION IMAGE, so a fixed number does not
# mean the same thing across datasets: 400 px was tuned on STL-10 segmented at
# 224 px, where it is ~1.6 patches, but on flowers102 segmented at 500 px the
# same 400 px would be ~0.3 patches and would barely fill anything. It is
# therefore stated at the resolution it was tuned at and scaled by area to
# whatever resolution the image is actually segmented at.
SAM2_HOLE_FILL = {"min_area_px": 400, "at_resolution": 224}

# How every backbone's masks become a full-coverage partition before pooling.
#
# Overlap is resolved first ("smallest": the most specific mask owns a contested
# pixel), and pixels NO mask claims are deliberately left unclaimed here so that
# pool_over_segments(fill_gaps=True) turns them into their own connected
# components. Both halves together give 100% coverage with no double-counting.
#
# fill="nearest" -- growing each mask into the gaps -- was measured and rejected:
#   * the horse's region grew from 90 to 170 patches by swallowing background,
#     so the region being pooled was half horse, half field
#   * on the plane, 4 tiny fragments became 4 arbitrary Voronoi cells splitting
#     a sky SAM2 had found nothing in
#   * on a flower it FRAGMENTED to 141 regions, because the distance transform
#     lets one label claim several disconnected gaps, which components then split
# Gap components gave the same 100% coverage with the horse intact at 89 patches
# and the flower at 40 regions.
#
# For backbones that already partition (semantic, panoptic, slic, yolosem) this
# is a no-op; it matters for the hierarchical ones (sam, sam2, yoloe, yolo).
PARTITION = {"overlap": "smallest", "fill": "none"}

PANOPTIC_THRESHOLDS = {
    "threshold": 0.5,
    "mask_threshold": 0.5,
    "overlap_mask_area_threshold": 0.8,
}

DEFAULT_MODEL = {
    "sam": "facebook/sam-vit-base",
    "yolo": str(Path.home() / ".cache/ultralytics/yolo26m-seg.pt"),
    # The prompt-free YOLOE checkpoint. `yolo26n-sem.pt` (true semantic
    # segmentation) also exists upstream but is pickled against a
    # SemanticSegmentationModel class that ultralytics 8.4.12 does not have --
    # it needs a newer ultralytics, so it is not reachable from this env.
    "yoloe": str(Path.home() / ".cache/ultralytics/yoloe-26m-seg-pf.pt"),
    # SAM 2.1 base, through ultralytics. Preferred over `sam`: on the same
    # flowers102 images it returns 18 and 7 masks where SAM 1 returned 49 and
    # 19, with more of them in the usable size band -- fewer redundant
    # fragments for the same objects.
    "sam2": str(Path.home() / ".cache/ultralytics/sam2.1_b.pt"),
    # Needs ultralytics >= ~8.4.14x for the SemanticSegmentationModel class.
    # CITYSCAPES, 19 driving classes -- see _yolo_semantic_segmenter.
    "yolosem": str(Path.home() / ".cache/ultralytics/yolo26m-sem.pt"),
    # Base rather than tiny. -large is pickle-only and blocked by the torch
    # 2.5.1 CVE refusal, so base is the largest UperNet reachable here.
    "semantic": "openmmlab/upernet-convnext-base",
    # SegFormer is STUCK AT b0, which is a genuine limitation rather than a
    # choice: b1, b2, b3, b4 and b5 all ship pickle-only checkpoints and are
    # refused on torch 2.5.1. b0 is 3.8M parameters against UperNet-base's ~122M,
    # so read it as the cheap end of the comparison, not as a peer.
    "segformer": "nvidia/segformer-b0-finetuned-ade-512-512",
    # Panoptic: a partition like `semantic`, but instances are separated rather
    # than merged by contiguity. OneFormer and the COCO-large Mask2Former are
    # pickle-only and blocked by the torch 2.5.1 CVE refusal.
    "panoptic": "facebook/mask2former-swin-large-ade-panoptic",
    # SLIC needs no weights at all.
    "slic": "cv2.ximgproc.SLICO",
}


def build_segmenter(args, device: int):
    """Return (segment_fn, description). segment_fn(image) -> (masks, names).

    The two backbones are not variants of one thing, and the difference shows up
    directly in the pooling statistics:

    SAM is CLASS-AGNOSTIC. It segments whatever is there, at every granularity
    at once, and returns many overlapping proposals -- on STL-10, 13-21 per
    image with a median area of half a patch. Lots of candidates, mostly too
    small to pool over, and most of the image left unclaimed.

    YOLO-seg is INSTANCE SEGMENTATION OVER COCO'S 80 CLASSES. It returns one
    mask per detected object or nothing at all -- on the same four STL-10 images,
    1, 0, 1, 1 masks at 52, -, 98 and 61 patches. Object-scale, which is the
    regime the pooling argument wants, but a segment count of one means a single
    pooled score for the whole image, and an image with no COCO class in it
    yields no score anywhere.

    So they fail the pooling premise from opposite ends. Worth seeing both
    before concluding anything about the idea.

    A note for datasets: STL-10's classes (airplane, bird, car, cat, dog, horse,
    ship, truck) mostly ARE COCO classes, so YOLO has something to find. COCO
    has no flower class, so on flowers102 it should return nothing -- which is a
    property of the label set, not a failure of the model.
    """
    if args.backbone in ("semantic", "segformer"):
        return _semantic_segmenter(args, device)

    if args.backbone == "yolosem":
        return _yolo_semantic_segmenter(args, device)

    if args.backbone == "panoptic":
        return _panoptic_segmenter(args, device)

    if args.backbone == "sam2":
        return _sam2_segmenter(args, device)

    if args.backbone == "slic":
        return _slic_segmenter(args)

    if args.backbone == "sam":
        from transformers import AutoImageProcessor, pipeline
        processor = AutoImageProcessor.from_pretrained(args.model, use_fast=args.use_fast)
        if args.use_fast:
            _fix_fast_post_process(processor)
        generator = pipeline("mask-generation", model=args.model,
                             image_processor=processor, device=device)

        def segment(image):
            out = generator(image, points_per_batch=64,
                            # points_per_crop is points per SIDE -- it goes
                            # straight into _build_point_grid(n_per_side). It was
                            # being given points_per_side**2, i.e. 256 per side
                            # and 65,536 prompts per image instead of 256, which
                            # is why SAM took minutes and returned a spray of
                            # redundant fragments.
                            points_per_crop=args.points_per_side,
                            pred_iou_thresh=args.pred_iou_thresh,
                            stability_score_thresh=args.stability_score_thresh)
            return [np.asarray(m, dtype=bool) for m in out["masks"]], None

        return segment, (f"{type(processor).__name__}"
                         + ("  (+ pad_size shim)" if args.use_fast else ""))

    if args.backbone == "yoloe":
        return _yoloe_segmenter(args, device)

    from ultralytics import YOLO
    model = YOLO(args.model)

    def segment(image):
        # retina_masks keeps the masks at the ORIGINAL image resolution, so they
        # index the same 224x224 frame the patch grid is defined on and need no
        # resampling of our own.
        result = model.predict(image, conf=args.yolo_conf, retina_masks=True,
                               verbose=False,
                               device=("cuda" if device == 0 else "cpu"))[0]
        if result.masks is None:
            return [], []
        masks = [np.asarray(m, dtype=bool) for m in result.masks.data.cpu().numpy()]
        names = [result.names[int(c)] for c in result.boxes.cls]
        return masks, names

    return segment, f"YOLO {Path(args.model).name}  conf={args.yolo_conf}  (80 COCO classes)"


def masks_to_partition(masks: list, overlap: str = "smallest",
                       fill: str = "nearest") -> list:
    """Turn a set of overlapping, gappy masks into a FULL-COVERAGE partition.

    SAM and SAM2 return a hierarchy: nested masks (a flower and its petals) that
    overlap, plus gaps wherever a region was too featureless to pass the
    stability gate -- sky, flat background. Pooling wants every pixel in exactly
    one region. This does both halves.

    overlap -- which mask owns a pixel several masks claim:
        "smallest"  the most specific mask wins, so petals are carved out of the
                    flower and the flower keeps the rest. Faithful to what SAM2
                    found, but keeps its fine granularity.
        "largest"   the coarsest mask wins; petals vanish into the flower.
                    Fewer, larger regions -- closer to what pooling needs.

    fill -- what happens to pixels NO mask claims:
        "nearest"   each one joins the nearest mask (Euclidean distance
                    transform), so every region is a SAM2 region grown outward
                    and gaps are split along the midline between neighbours.
        "none"      left unclaimed; pool_over_segments(fill_gaps=True) will then
                    turn them into their own connected-component regions, which
                    is the alternative to growing SAM2's masks.

    Every resulting label is then split into connected components, because
    carving a petal out of the middle of a flower can disconnect it, and the
    rest of this pipeline requires regions to be contiguous.
    """
    if not masks:
        return masks
    height, width = masks[0].shape
    labels = np.full((height, width), -1, dtype=np.int32)

    # Paint in order so the winner is painted LAST.
    by_area = sorted(range(len(masks)), key=lambda i: -int(masks[i].sum()))
    order = by_area if overlap == "smallest" else by_area[::-1]
    for i in order:
        labels[masks[i]] = i

    if fill == "nearest" and (labels < 0).any() and (labels >= 0).any():
        from scipy import ndimage
        _, (iy, ix) = ndimage.distance_transform_edt(labels < 0, return_indices=True)
        labels = labels[iy, ix]

    claimed = labels >= 0
    parts, _ = _components_from_label_map(
        np.where(claimed, labels, -1), {}, 0.0, 1)
    return [m & claimed for m in parts if (m & claimed).any()]


def label_map_from_masks(masks: list, shape: tuple[int, int] | None = None) -> np.ndarray:
    """Segmenter masks -> one int64 label map covering every pixel, ANY shape.

    The full-coverage partition the figures draw and segpool trains against:
    overlaps resolved by PARTITION, then every connected group of pixels no mask
    claims becomes its own region. Masks must already be at the target
    resolution; `shape` is only needed when there are none.

    Deliberately free of the patch grid, so it works on non-square images
    (ImageNet) as well as square ones -- pool_over_segments assumes a square
    grid, and the label map is a property of the image, not of the patches.
    """
    import cv2
    if not masks:
        if shape is None:
            raise ValueError("no masks and no shape given")
        return np.zeros(shape, dtype=np.int64)
    if len(masks) > 1:
        masks = masks_to_partition(masks, **PARTITION)
    labels = np.full(masks[0].shape, -1, dtype=np.int64)
    for i, mask in enumerate(masks):
        labels[mask] = i
    unclaimed = labels < 0
    if unclaimed.any():
        count, components = cv2.connectedComponents(unclaimed.astype(np.uint8),
                                                    connectivity=8)
        labels[unclaimed] = len(masks) + components[unclaimed] - 1
    return labels


def partition_label_map(masks: list, size: int, patch_size: int) -> np.ndarray:
    """Square version: masks downsampled to (size, size), then label_map_from_masks.

    Shared by the figures, the segpool training source and the precompute cache,
    so all three carve an image identically. `patch_size` is kept for the
    signature; the label map itself does not depend on the patch grid.
    """
    return label_map_from_masks(downsample_masks(masks, size), (size, size))


def _components_from_label_map(labels: np.ndarray, id2label: dict,
                              min_region_patches: float, patch_size: int):
    """Split a dense class map into contiguous regions.

    Shared by every backbone that emits a per-pixel label map, so `semantic` and
    `yolosem` differ only in the model that produced the labels rather than in
    how those labels become pooling regions.

    A semantic CLASS is not a region: sky on both sides of a tree is one label
    in two places, and pooling a loss across them averages parts of the image
    that have nothing to do with each other. Contiguity is the property the
    variance-reduction argument actually assumes.
    """
    import cv2
    masks, names = [], []
    floor = min_region_patches * patch_size ** 2
    for class_id in np.unique(labels):
        binary = (labels == class_id).astype(np.uint8)
        count, components = cv2.connectedComponents(binary, connectivity=8)
        for c in range(1, count):                       # 0 is background
            region = components == c
            if region.sum() < floor:
                continue
            masks.append(region)
            names.append(id2label.get(int(class_id), str(class_id)))
    return masks, names


def _sam2_segmenter(args, device: int):
    """SAM 2.1 in "everything" mode, via ultralytics.

    Same job as `sam` -- class-agnostic proposals at every granularity, so still
    a hierarchy rather than a partition -- but a cleaner one. On two flowers102
    images SAM 1 returned 49 and 19 masks against SAM 2.1's 18 and 7, for the
    same objects: far fewer redundant near-duplicates of the same petal.

    Routed through ultralytics rather than transformers because there is no
    Sam2ImageProcessor in transformers 4.57.6, so the mask-generation pipeline
    has no SAM2 path. Ultralytics also exposes the point grid directly, which
    the HF pipeline gets wrong-footed on -- see the points_per_crop note in the
    `sam` branch.

    THE HIERARCHY CAVEAT STILL APPLIES. Median region size stays around one
    patch because parts outnumber wholes, which is what a proposal generator is
    supposed to do. Judging SAM2 by median size measures how deep the hierarchy
    goes, not how well it segments; the useful figure is how many masks land in
    the 4-48 patch band.
    """
    from ultralytics import SAM
    from ultralytics.models.sam.predict import SAM2Predictor
    model = SAM(args.model)

    settings = dict(SAM2_GENERATE)
    settings.update(getattr(args, "sam2_generate", None) or {})

    class _TunedSAM2Predictor(SAM2Predictor):
        """Binds the generate() settings that predict() refuses to forward.

        `inference()` calls `generate(im, *args, **kwargs)` with nothing to
        forward, so overriding generate() is the only place these can be
        injected without hand-rolling the preprocessing.
        """

        def generate(self, im, **kwargs):
            return super().generate(im, **{**kwargs, **settings})

    from ultralytics.models.sam.predict import Predictor

    def segment(image):
        # No prompts -> "everything" mode.
        result = model.predict(image, predictor=_TunedSAM2Predictor, verbose=False,
                               device=("cuda" if device == 0 else "cpu"))[0]
        if result.masks is None:
            return [], []
        side = max(image.size)
        min_area = int(round(SAM2_HOLE_FILL["min_area_px"]
                             * (side / SAM2_HOLE_FILL["at_resolution"]) ** 2))
        filled, _ = Predictor.remove_small_regions(result.masks.data, min_area=min_area)
        masks = [np.asarray(m, dtype=bool) for m in filled.cpu().numpy()]
        return [m for m in masks if m.any()], []

    knobs = " ".join(f"{k.replace('_thresh','').replace('_thres','')}={v:g}"
                     for k, v in settings.items())
    fill = (f"hole-fill {SAM2_HOLE_FILL['min_area_px']}px"
            f"@{SAM2_HOLE_FILL['at_resolution']}")
    return segment, f"SAM2 {Path(args.model).name}  everything mode  [{knobs} {fill}]"


def _slic_segmenter(args):
    """SLIC superpixels -- the control that could make every model here pointless.

    Satisfies all three requirements BY CONSTRUCTION rather than by hoping a
    network cooperates: every pixel lands in exactly one region (a partition),
    the regions are contiguous, and the region size is a parameter rather than
    an outcome. No weights, no download, milliseconds.

    What it does not have is semantics. That is the point. The pooling argument
    rests on ignorance being SPATIALLY COHERENT, not on boundaries being
    semantically correct -- and those are different claims. If superpixels pool
    as well as ADE20K regions do, the semantics are not carrying the signal and
    the whole SAM/YOLO/panoptic apparatus is unnecessary for this. If semantic
    regions win, that is evidence object structure matters, which is a stronger
    and more interesting result than "pooling reduces variance".

    Run it as the null hypothesis, not as a fallback.

    `--slic-region-patches` is the target region AREA in patches, converted to
    SLIC's side-length parameter: a region of T patches has side
    patch_size * sqrt(T). Expressed in patches because that is the unit the
    whole comparison is in.
    """
    import cv2

    side = max(4, int(round(args.patch_size * np.sqrt(args.slic_region_patches))))

    def segment(image):
        rgb = np.asarray(image)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        sp = cv2.ximgproc.createSuperpixelSLIC(
            lab, algorithm=cv2.ximgproc.SLICO, region_size=side, ruler=10.0)
        sp.iterate(10)
        # SLICO can leave orphaned pixels; this is what makes each label a
        # single connected region rather than a colour class. The argument is a
        # PERCENTAGE of the average superpixel size (0-100), not a pixel count --
        # OpenCV asserts on the range, and 25 is its own default.
        sp.enforceLabelConnectivity(min_element_size=25)
        labels = sp.getLabels()
        return _components_from_label_map(
            labels, {i: f"sp{i}" for i in np.unique(labels)},
            args.min_region_patches, args.patch_size)

    return segment, (f"SLICO superpixels  region_size={side}px "
                     f"(~{args.slic_region_patches:g} patches)  no weights")


def _panoptic_segmenter(args, device: int):
    """Mask2Former panoptic -- a partition that also separates instances.

    Strictly more than `semantic` for this purpose. Semantic segmentation plus
    connected components cannot split two TOUCHING objects of the same class:
    contiguity merges them, so two adjacent flowers become one `flower` region.
    Panoptic assigns them different segment ids, so they pool separately.

    Connected components still run on top. A panoptic segment can be spatially
    split -- one object occluded by another in front of it -- and a region that
    pools across the gap is exactly what the contiguity argument forbids.

    Note the direction of the trade: a stronger segmenter resolves MORE detail,
    so it tends to produce MORE small regions, not fewer. It improves boundary
    quality, not region scale. Region scale is fixed by --min-region-patches and
    a merge rule, independently of the model.
    """
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

    processor = AutoImageProcessor.from_pretrained(args.model)
    net = Mask2FormerForUniversalSegmentation.from_pretrained(args.model)
    net = net.to("cuda" if device == 0 else "cpu").eval()

    @torch.no_grad()
    def segment(image):
        inputs = processor(image, return_tensors="pt").to(net.device)
        outputs = net(**inputs)
        result = processor.post_process_panoptic_segmentation(
            outputs, target_sizes=[(image.size[1], image.size[0])],
            **PANOPTIC_THRESHOLDS)[0]
        labels = np.asarray(result["segmentation"].cpu())
        id2label = {int(seg["id"]): net.config.id2label.get(int(seg["label_id"]),
                                                            str(seg["label_id"]))
                    for seg in result["segments_info"]}
        return _components_from_label_map(labels, id2label,
                                          args.min_region_patches, args.patch_size)

    return segment, (f"{args.model.split('/')[-1]}  panoptic "
                     f"-> connected components")


def _yolo_semantic_segmenter(args, device: int):
    """YOLO26 semantic segmentation -- a partition, but a CITYSCAPES one.

    Reachable only on ultralytics >= ~8.4.14x: the checkpoint is pickled against
    a SemanticSegmentationModel class that 8.4.12 does not define, so it fails
    to unpickle rather than failing to run.

    Structurally this is the same thing as `--backbone semantic`: a dense class
    map, hence full coverage and no overlap. What differs is the label set, and
    the label set is the problem. Its 19 classes are road, sidewalk, building,
    wall, fence, pole, traffic light, traffic sign, vegetation, terrain, sky,
    person, rider, car, truck, bus, train, motorcycle, bicycle -- a driving
    model. On STL-10 there is no class for an animal at all, and on the first
    test image it explained a dog on snow as road, building, sky, person, car.

    It will still partition, and the pooling arithmetic will still work. The
    regions just will not correspond to anything in the image. Kept as the
    control that shows region QUALITY matters independently of region STRUCTURE.
    """
    from ultralytics import YOLO
    model = YOLO(args.model)

    def segment(image):
        result = model.predict(image, verbose=False,
                               device=("cuda" if device == 0 else "cpu"))[0]
        sem = result.semantic_mask
        if sem is None:
            return [], []
        labels = np.asarray(sem.data.cpu() if hasattr(sem, "data") else sem)
        return _components_from_label_map(labels, result.names,
                                          args.min_region_patches, args.patch_size)

    return segment, (f"YOLO {Path(args.model).name}  "
                     f"Cityscapes {len(model.names)} classes -> connected components")


def _yoloe_segmenter(args, device: int):
    """Prompt-free YOLOE: open-vocabulary region proposals, near-full coverage.

    Sits between the other two. YOLO-seg returns one mask per COCO object and
    leaves the background bare; YOLOE prompt-free returns many regions covering
    almost the whole frame -- measured on four STL-10 images, 5 to 20 masks at
    94-96% coverage, with areas from 7 to 171 patches. That is region-scale and
    nearly complete, which is what the pooling argument wants.

    IT IS STILL NOT A PARTITION. The masks overlap heavily -- on image 44 the
    eight largest alone sum to more than 500 patches against a 196-patch frame
    -- so the double-counting the `overlap` membership rule reports is real
    here, not an artefact. Only `--backbone semantic` partitions.

    THE LABELS ARE NOT USABLE. Open-vocabulary prompt-free mode invents its own
    vocabulary, and on STL-10 it produced 'mammoth' for a dog, 'rock concert'
    for sky, and 'wheat', 'ember', 'bite'. Pooling needs regions rather than
    names, so this does not affect the geometry -- but do not read the class
    labels as meaning anything.
    """
    from ultralytics import YOLOE
    model = YOLOE(args.model)

    def segment(image):
        result = model.predict(image, conf=args.yolo_conf, retina_masks=True,
                               verbose=False,
                               device=("cuda" if device == 0 else "cpu"))[0]
        if result.masks is None:
            return [], []
        masks = [np.asarray(m, dtype=bool) for m in result.masks.data.cpu().numpy()]
        names = [result.names[int(c)] for c in result.boxes.cls]
        return masks, names

    return segment, (f"YOLOE {Path(args.model).name}  conf={args.yolo_conf}  "
                     f"(prompt-free, open vocabulary -- labels unreliable)")


def _semantic_segmenter(args, device: int):
    """Semantic segmentation split into CONNECTED COMPONENTS.

    The first backbone here that yields a real partition, which is what pooling
    actually needs. Semantic segmentation labels every pixel, so coverage is
    complete by construction and no two regions overlap -- the two failures that
    sank SAM (28-79% of patches unclaimed) and YOLO (objects only, background
    never covered).

    WHY CONNECTED COMPONENTS AND NOT RAW CLASSES. A semantic class is not a
    region: sky showing through on both sides of a tree is one label in two
    places, and averaging a loss across them pools two parts of the image that
    have nothing to do with each other. Splitting each class into its contiguous
    pieces makes the unit spatial, which is what the variance-reduction argument
    assumes -- the claim is that ignorance is coherent across an OBJECT, not
    across a category.

    ADE20K's 150 classes include stuff (sky, tree, grass, road, building), which
    is why coverage is complete rather than object-only.

    Membership defaults to `centre` for this backbone: with a genuine partition
    every patch centre falls in exactly one region, so the double-counting the
    `overlap` rule was measuring does not arise.
    """
    import torch.nn.functional as F
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

    processor = AutoImageProcessor.from_pretrained(args.model)
    net = AutoModelForSemanticSegmentation.from_pretrained(args.model)
    net = net.to("cuda" if device == 0 else "cpu").eval()

    @torch.no_grad()
    def segment(image):
        inputs = processor(image, return_tensors="pt").to(net.device)
        logits = net(**inputs).logits    # (1, 150, h, w) at the PROCESSOR's size,
                                         # 512 for UperNet -- not H/4
        size = (image.size[1], image.size[0])              # PIL is (w, h)
        labels = F.interpolate(logits, size=size, mode="bilinear",
                               align_corners=False).argmax(1)[0].cpu().numpy()

        return _components_from_label_map(labels, net.config.id2label,
                                         args.min_region_patches, args.patch_size)

    return segment, (f"{args.model.split('/')[-1]}  "
                     f"ADE20K {len(net.config.id2label)} classes "
                     f"-> connected components")


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #

def patch_membership(mask: np.ndarray, patch_size: int, rule: str) -> np.ndarray:
    """Which patches this segment claims, as a (grid, grid) bool array.

    'overlap' -- the segment touches any pixel of the patch. A patch on a
                 boundary therefore belongs to BOTH neighbours and is counted in
                 both averages. Naive and double-counting, which is the point:
                 it shows how much a partition step would have to fix.
    'centre'  -- the segment contains the patch's centre pixel. Gives at most
                 one membership per nesting level and is closer to what a real
                 partition would do.
    """
    grid = mask.shape[0] // patch_size
    if rule == "centre":
        centres = np.arange(grid) * patch_size + patch_size // 2
        yy, xx = np.meshgrid(centres, centres, indexing="ij")
        return mask[yy, xx]
    tiles = mask.reshape(grid, patch_size, grid, patch_size)
    return tiles.any(axis=(1, 3))


def synthetic_loss_profile(grid: int, seed: int, peak: float = 10.0,
                           sigma_frac: float = 0.32, noise: float = 0.8) -> np.ndarray:
    """A stand-in per-patch loss: Gaussian, hardest in the middle, in [0, peak].

    Deliberately NOT the real reconstruction loss. The pooling arithmetic is
    what is being shown, and it is only legible on a signal whose correct answer
    is known in advance -- here, a centre that must come out hot and corners
    that must come out cold, at whatever granularity the segments impose.

    The noise term exists so that averaging has something to average away; with
    a pure Gaussian, pooling would look lossless and the variance-reduction
    argument would be invisible.
    """
    axis = (np.arange(grid) - (grid - 1) / 2) / (sigma_frac * grid)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    bump = np.exp(-0.5 * (yy ** 2 + xx ** 2))
    rng = np.random.default_rng(seed)
    return np.clip(peak * bump + rng.normal(0.0, noise, (grid, grid)), 0.0, peak)


def pool_over_segments(masks: list[np.ndarray], loss: np.ndarray,
                       patch_size: int, rule: str,
                       fill_gaps: bool = True) -> list[dict]:
    """One pooled loss per region: the mean loss over the PIXELS it covers.

    Each pixel carries the loss of the patch it sits in, so a region's mean is
    the area-weighted average of the patch losses it overlaps. That is defined
    for a region of any size -- including one smaller than a patch, which owns
    no patch centre and therefore had no loss under the older rule (mean over
    the patches whose centre it contained). Those regions used to be DROPPED:
    after partitioning SAM2's nested masks, 198 of 252 regions on one flowers102
    image owned no patch centre, and their pixels showed up as white space.

    `fill_gaps` then turns every group of pixels NO region covers into a region
    of its own -- one per connected component, each with its own mean. Found on
    pixels rather than on the patch grid, because the white space lives INSIDE
    patches that already have an owner: at patch level coverage was already
    complete, and the gaps were only visible at pixel level.

    A single catch-all for the leftovers would average scattered background from
    all over the image, which is what splitting into components prevents. So
    every discontinuous group is its own region: contiguity first, then a mean.

    `member` is still patch membership by `rule`, and is what scoring uses. A
    region smaller than a patch may own no patch centre; it keeps its mean and
    is drawn, but cannot change any patch's score -- the policy ranks patches,
    and such a region owns none. With every pixel in exactly one region, every
    patch centre is owned by exactly one region.
    """
    import cv2
    pixel_loss = np.kron(loss, np.ones((patch_size, patch_size)))

    def region(mask, rid, is_gap):
        member = patch_membership(mask, patch_size, rule)
        return {"id": rid, "mask": mask, "member": member,
                "num_patches": int(member.sum()),
                "mean_loss": float(pixel_loss[mask].mean()),
                "area_patches": float(mask.sum()) / (patch_size ** 2),
                "is_gap": is_gap}

    out = [region(m, i, False) for i, m in enumerate(masks) if m.any()]
    out = sorted(out, key=lambda d: -d["mask"].sum())

    if not fill_gaps:
        return out

    covered = np.zeros(pixel_loss.shape, dtype=bool)
    for seg in out:
        covered |= seg["mask"]
    if covered.all():
        return out

    count, components = cv2.connectedComponents((~covered).astype(np.uint8),
                                                connectivity=8)
    for c in range(1, count):                       # 0 is the covered area
        out.append(region(components == c, -c, True))
    return out


def shrink_scores(loss: np.ndarray, segments: list[dict], lam,
                  patch_size: int) -> tuple[np.ndarray, float, dict]:
    """Per-patch score pulled toward its segment mean, instead of replaced by it.

        score_i = lam * mean(segment containing i) + (1 - lam) * loss_i

    lam = 1 is the hard averaging this script did before -- every patch in a
    segment gets one number, and top-k cannot rank inside a segment at all.
    lam = 0 is no pooling. In between keeps the within-segment range while still
    cancelling part of the patch-local noise, which is the whole point of
    pooling in the first place.

    WHY THIS ALSO FIXES SMALL REGIONS. A one-patch segment has a mean equal to
    its own loss, so lam does nothing there and the patch keeps its raw score.
    Speckle stops being harmful -- it degrades to no pooling rather than to a
    wrong pooled value -- which removes most of the pressure to obtain a perfect
    partition.

    lam='auto' uses the hierarchical-model (James-Stein) estimate

        lam = var_within / (var_within + var_between)

    shrinking hard when within-segment spread is mostly noise and lightly when
    segments genuinely differ. Both terms come from the loss map itself, so this
    is fitted rather than guessed.

    Patches claimed by several overlapping segments take the mean of those
    segments' means; patches claimed by none keep their raw loss, because there
    is nothing to pool them with.
    """
    grid = loss.shape[0]
    total = np.zeros((grid, grid), float)
    count = np.zeros((grid, grid), float)
    for seg in segments:
        member = seg["member"]
        total[member] += seg["mean_loss"]
        count[member] += 1.0

    covered = count > 0
    seg_mean = np.where(covered, total / np.maximum(count, 1.0), loss)

    # var_within: spread of patches around their own segment's mean.
    # var_between: spread of segment means around the global mean, weighted by
    # how many patches each one actually accounts for.
    resid = loss[covered] - seg_mean[covered]
    var_within = float(resid.var()) if resid.size else 0.0
    var_between = float(seg_mean[covered].var()) if covered.any() else 0.0

    if isinstance(lam, str):
        denom = var_within + var_between
        value = float(var_within / denom) if denom > 1e-12 else 1.0
    else:
        value = float(lam)

    stats = {"var_within": var_within, "var_between": var_between,
             "covered_fraction": float(covered.mean())}
    return value * seg_mean + (1.0 - value) * loss, value, stats


def patch_statistics(masks: list[np.ndarray], img_size: int, patch_size: int,
                     rule: str = "overlap") -> dict:
    """Everything measured in PATCHES, because that is the unit pooling happens in.

    `depth` counts, for each patch, how many segments claim it -- 0 means no
    segment would supply it a pooled score, >1 means a later step has to break a
    tie. Membership is decided by the patch CENTRE rather than by any overlap,
    since a patch is atomic to the encoder and has to end up in exactly one
    segment.
    """
    grid = img_size // patch_size
    if not masks:
        return {"num_masks": 0, "sizes_in_patches": np.zeros(0),
                "depth": np.zeros((grid, grid), int), "grid": grid}

    depth = np.zeros((grid, grid), dtype=int)
    sizes = []
    for m in masks:
        sizes.append(float(m.sum()) / (patch_size ** 2))
        depth += patch_membership(m, patch_size, rule).astype(int)
    return {"num_masks": len(masks), "sizes_in_patches": np.array(sizes),
            "depth": depth, "grid": grid}


def describe_pooling(index: int, loss: np.ndarray, segments: list[dict],
                     stats: dict, label_min: float,
                     field: np.ndarray | None = None,
                     lam: float | None = None,
                     shr: dict | None = None) -> str:
    """What the averaging did, in numbers.

    Two lines matter more than the rest. `double-counted patches` is the cost of
    the naive overlap rule -- how many patches feed more than one segment mean.
    `range compression` is what pooling does to the signal: the per-patch loss
    spans 0-10 by construction, and if the segment means span only a fraction of
    that, the segments are too coarse to carry the ordering the policy needs.
    """
    if not segments:
        return f"  image {index:<6} no segments claimed any patch"
    # Stats over regions that own at least one patch centre -- the ones whose
    # mean can reach a score. Sub-patch regions are counted separately; folding
    # them in would make range compression measure region SIZE, not pooling.
    scoring = [s for s in segments if s["num_patches"] > 0] or segments
    means = np.array([s["mean_loss"] for s in scoring])
    sub_patch = len(segments) - len([s for s in segments if s["num_patches"] > 0])
    depth = stats["depth"]
    multi = int((depth > 1).sum())
    labelled = sum(1 for s in segments if s["area_patches"] >= label_min)

    lines = [
        f"  image {index:<6} {len(segments)} segments, {labelled} above "
        f"{label_min:g} patches  ({sub_patch} own no patch centre)",
        f"{'':15}per-patch loss  min {loss.min():5.2f}  max {loss.max():5.2f}  "
        f"spread {loss.max() - loss.min():5.2f}",
        f"{'':15}segment means   min {means.min():5.2f}  max {means.max():5.2f}  "
        f"spread {means.max() - means.min():5.2f}   "
        f"range compression {1 - (means.max() - means.min()) / (loss.max() - loss.min()):.0%}",
        f"{'':15}double-counted patches {multi}/{depth.size} "
        f"({multi / depth.size:.0%}) feed more than one segment mean",
    ]
    top = sorted(segments, key=lambda d: -d["mean_loss"])[:5]
    lines.append(f"{'':15}hardest segments: " + "  ".join(
        f"{s['mean_loss']:.1f}({s['num_patches']}p)" for s in top))

    if field is not None and shr is not None:
        # var_within is the spread pooling DESTROYS at lam=1; var_between is the
        # spread it keeps. Their ratio is what makes the fitted lambda what it
        # is, and it is the decomposition the whole pooling argument rests on.
        lines.append(
            f"{'':15}shrinkage lam={lam:.3f}   var_within={shr['var_within']:.2f}  "
            f"var_between={shr['var_between']:.2f}  "
            f"(within/total={shr['var_within']/max(shr['var_within']+shr['var_between'],1e-9):.0%})")
        lines.append(
            f"{'':15}score spread after shrinkage {field.max()-field.min():5.2f}  "
            f"vs per-patch {loss.max()-loss.min():5.2f}   "
            f"retained {100*(field.max()-field.min())/max(loss.max()-loss.min(),1e-9):.0f}%")
    return "\n".join(lines)


def describe(stats: dict, index: int) -> str:
    sizes, depth = stats["sizes_in_patches"], stats["depth"]
    total = depth.size
    if stats["num_masks"] == 0:
        return f"  image {index:<6} SAM returned no masks"
    q1, med, q3 = np.percentile(sizes, [25, 50, 75])
    return (
        f"  image {index:<6} masks={stats['num_masks']:<4} "
        f"size in patches: min={sizes.min():6.2f} q1={q1:6.2f} med={med:6.2f} "
        f"q3={q3:6.2f} max={sizes.max():7.2f}\n"
        f"{'':15}sub-patch segments={float((sizes < 1).mean()):.0%}  "
        f"uncovered patches={float((depth == 0).sum()) / total:.0%}  "
        f"mean overlap depth={float(depth.mean()):.2f}  "
        f"max={int(depth.max())}"
    )


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #

def render_pooling(images, per_image, out_path: Path, patch_size: int,
                   model_name: str, peak: float, label_min: float, max_labels: int,
                   lam_used: float = 1.0):
    """Four panels: the loss profile, the segments, the mean over the photo, the
    pooled field alone.

    The fourth exists because panel 3 is hard to read as a FIELD -- the photo
    underneath competes with the colour carrying the value. Panel 4 drops the
    photo, so it can be compared directly against panel 1: same colormap, same
    scale, same frame. Panel 1 is the signal going in, panel 4 is the signal
    coming out, and the difference between them is what pooling did.

    Uncovered area is drawn in flat grey rather than as a zero. Those patches
    have NO pooled score -- not a low one -- and colouring them as cold would
    hide the coverage problem in exactly the panel where it should be loudest.

    Panel 3 fills each segment with a colour taken from the SAME scale as panel
    1, so "did pooling preserve the ordering" is answerable by eye: the centre
    segments should come out the colour the centre of panel 1 is.

    Segments are drawn largest-first and labelled only above `label_min` patches,
    capped at `max_labels`. SAM returns nested masks -- an animal, its head, its
    eye -- and printing a number on every one produces an unreadable pile at the
    common centroid rather than a figure.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe

    rows = len(images)
    fig, axes = plt.subplots(rows, 5, figsize=(18.6, 3.7 * rows), squeeze=False)
    cmap = plt.get_cmap("magma")
    cmap_gap = cmap.copy()
    cmap_gap.set_bad("#9aa0a6")          # uncovered: no score, not a low score

    for r, (image, (idx, masks, stats, loss, segments, field)) in enumerate(zip(images, per_image)):
        lam = lam_used
        array = np.asarray(image)
        grid_lines = range(patch_size, array.shape[0], patch_size)

        # 1. the synthetic per-patch loss
        im = axes[r][0].imshow(loss, cmap=cmap, vmin=0, vmax=peak, interpolation="nearest")
        axes[r][0].set_title(f"per-patch loss profile\n{loss.shape[0]}x{loss.shape[1]}, "
                             f"0-{peak:g}, hardest at centre", fontsize=8)
        fig.colorbar(im, ax=axes[r][0], fraction=0.046)

        # 2. the segments as SAM returns them
        axes[r][1].imshow(array)
        rng = np.random.default_rng(0)
        for seg in segments:
            colour = rng.random(3)
            overlay = np.zeros((*seg["mask"].shape, 4))
            overlay[seg["mask"]] = [*colour, 0.55]
            axes[r][1].imshow(overlay)
        for g in grid_lines:
            axes[r][1].axhline(g - 0.5, color="w", lw=0.3, alpha=0.5)
            axes[r][1].axvline(g - 0.5, color="w", lw=0.3, alpha=0.5)
        axes[r][1].set_title(f"image {idx}  --  {len(segments)} SAM segments", fontsize=8)

        # 3. each segment filled with its pooled mean, and labelled
        axes[r][2].imshow(array)
        labelled = 0
        for seg in segments:
            shade = cmap(float(seg["mean_loss"]) / peak)
            overlay = np.zeros((*seg["mask"].shape, 4))
            overlay[seg["mask"]] = [*shade[:3], 0.72]
            axes[r][2].imshow(overlay)
            if seg.get("is_gap"):
                # Labelled with a marker: it is a leftover, not something the
                # segmenter found. Only above label_min -- gap components now
                # come down to single pixels, and labelling each would bury the
                # panel in asterisks.
                if seg["area_patches"] < label_min:
                    continue
                ys, xs = np.nonzero(seg["mask"])
                axes[r][2].text(xs.mean(), ys.mean(), f"*{seg['mean_loss']:.1f}",
                                ha="center", va="center", fontsize=7.5,
                                color="white", fontweight="bold", style="italic",
                                path_effects=[pe.withStroke(linewidth=2., foreground="black")])
                continue
            if seg["area_patches"] >= label_min and labelled < max_labels:
                ys, xs = np.nonzero(seg["mask"])
                axes[r][2].text(xs.mean(), ys.mean(), f"{seg['mean_loss']:.1f}",
                                ha="center", va="center", fontsize=7.5,
                                color="white", fontweight="bold",
                                path_effects=[pe.withStroke(linewidth=2., foreground="black")])
                labelled += 1
        axes[r][2].set_title(f"segment mean loss  ({labelled} labelled "
                             f"of {len(segments)})", fontsize=8)

        # 4. the SHRUNK per-patch score, at patch resolution so it lines up
        # with panel 1 cell for cell. Panel 1 is the signal going in, panel 4 is
        # what the policy would actually rank, and at lam < 1 the within-segment
        # texture survives instead of collapsing to one number per segment.
        #
        # With shrinkage OFF that field is identical to panel 1 and says nothing,
        # so the panel shows the segmentation on its own instead: panel 2 with
        # the photo removed. Same seed and same order as panel 2, so every region
        # keeps its colour across the two and they can be read against each other.
        if lam <= 0.001:
            axes[r][3].imshow(np.ones((*array.shape[:2], 3)))      # blank ground
            rng = np.random.default_rng(0)
            for seg in segments:
                colour = rng.random(3)
                overlay = np.zeros((*seg["mask"].shape, 4))
                overlay[seg["mask"]] = [*colour, 1.0]               # opaque: nothing behind
                axes[r][3].imshow(overlay)
            for g in grid_lines:
                axes[r][3].axhline(g - 0.5, color="w", lw=0.3, alpha=0.7)
                axes[r][3].axvline(g - 0.5, color="w", lw=0.3, alpha=0.7)
            axes[r][3].set_title(f"segmentation only  --  {len(segments)} regions\n"
                                 f"shrinkage off", fontsize=8)
        else:
            im4 = axes[r][3].imshow(field, cmap=cmap, vmin=0, vmax=peak,
                                    interpolation="nearest")
            axes[r][3].set_title(
                f"score after shrinkage  lam={lam:.2f}\n"
                f"{'flat inside each segment' if lam >= 0.999 else 'range preserved inside segments'}",
                fontsize=8)
            fig.colorbar(im4, ax=axes[r][3], fraction=0.046)

        # 5. panel 3's merged segmentation-and-loss map, AVERAGE-POOLED back onto
        # the 16px patch grid. Each patch gets the area-weighted blend of every
        # region overlapping it, rather than the one mean of whichever region
        # happens to hold its centre pixel. That is also the one place the
        # sub-patch regions reach a patch: they own no patch centre, so centre
        # membership ignores them, but they do cover pixels, and pooling counts
        # them by area. Same colormap and scale as panel 1, cell for cell.
        #
        # Computed by pooled_loss_ground_truth (segpool_target.py) -- the
        # SAME function that builds SegPool's training target in HPM's code
        # -- so this panel is the ground truth the learned mask is trained on,
        # not a picture of something like it. With shrinkage on, it is the target
        # at that shrinkage (`mask.kwargs.shrinkage`); off, the plain pooled one.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from segpool_target import pooled_loss_ground_truth
        labels = np.full(array.shape[:2], len(segments), dtype=np.int64)  # uncovered: own id
        for i, seg in enumerate(segments):
            labels[seg["mask"]] = i
        grid = array.shape[0] // patch_size
        target_shrinkage = lam if lam > 0.001 else 1.0
        pooled_t, _ = pooled_loss_ground_truth(
            torch.as_tensor(loss, dtype=torch.float32).reshape(1, -1),
            torch.as_tensor(labels)[None], None, patch_size,
            shrinkage=target_shrinkage)
        pooled = pooled_t.reshape(grid, grid).numpy()
        im5 = axes[r][4].imshow(pooled, cmap=cmap, vmin=0, vmax=peak,
                                interpolation="nearest")
        heading = ("region loss avg-pooled to patches" if target_shrinkage >= 0.999
                   else f"training target, shrinkage={target_shrinkage:.2f}")
        axes[r][4].set_title(f"{heading}\n"
                             f"{grid}x{grid}, spread {pooled.max() - pooled.min():.2f} "
                             f"of {loss.max() - loss.min():.2f}", fontsize=8)
        fig.colorbar(im5, ax=axes[r][4], fraction=0.046)

        for ax in axes[r]:
            ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(f"Segment-pooled loss on a synthetic profile  --  {model_name}",
                 fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def render(images, per_image, out_path: Path, patch_size: int, model_name: str):
    """Two panels per image, matching show() in notebooks/segmentation_backbones.ipynb.

    Left: the image with the 16px patch grid. Right: the FULL-COVERAGE regions --
    overlaps already resolved upstream by masks_to_partition, and every area the
    segmenter left unclaimed turned into its own connected region and drawn in
    grey, so what the model found and what it left behind stay distinguishable.

    This replaces a three-panel figure whose third panel was overlap depth. Once
    every backbone is partitioned, depth is 1 everywhere and that panel carried
    no information.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = len(images)
    fig, axes = plt.subplots(rows, 2, figsize=(9, 4.4 * rows), squeeze=False)

    for r, (image, (idx, masks, stats)) in enumerate(zip(images, per_image)):
        array = np.asarray(image)
        grid = array.shape[0] // patch_size
        segs = pool_over_segments(masks, np.zeros((grid, grid)), patch_size,
                                  "centre", fill_gaps=True)

        axes[r][0].imshow(array)
        axes[r][0].set_title(f"image {idx} + 16px patch grid", fontsize=9)
        axes[r][1].imshow(array)
        rng = np.random.default_rng(0)
        for seg in sorted(segs, key=lambda d: -d["mask"].sum()):
            colour = (0.62, 0.62, 0.62) if seg.get("is_gap") else rng.random(3)
            overlay = np.zeros((*seg["mask"].shape, 4))
            overlay[seg["mask"]] = [*colour, 0.55]
            axes[r][1].imshow(overlay)
        n_gap = sum(1 for d in segs if d.get("is_gap"))
        axes[r][1].set_title(f"{len(segs) - n_gap} regions + {n_gap} gap regions (grey)",
                             fontsize=9)

        for ax in axes[r]:
            for g in range(patch_size, array.shape[0], patch_size):
                ax.axhline(g - 0.5, color="w", lw=0.3, alpha=0.5)
                ax.axvline(g - 0.5, color="w", lw=0.3, alpha=0.5)
            ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(model_name, fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #

def _fix_fast_post_process(processor) -> None:
    """Work around an upstream bug in SamImageProcessorFast.post_process_masks.

    transformers 4.57.6, models/sam/image_processing_sam_fast.py:396:

        pad_size = self.size if pad_size is None else pad_size
        target_image_size = (pad_size["height"], pad_size["width"])

    The fallback reads `self.size`, which for SAM is {"longest_edge": 1024} and
    has no "height" key, so the call raises KeyError: 'height'. The slow
    processor reads `self.pad_size` -- {"height": 1024, "width": 1024} -- which
    is what the line intends. The mask-generation pipeline never passes a
    pad_size, so it always takes the broken branch.

    THIS SHIM IS NOT SUFFICIENT, WHICH IS WHY use_fast DEFAULTS TO FALSE.
    Binding the right pad_size removes the exception but not the fault. Measured
    on the same four STL-10 images with the same settings, slow vs fast:

        image 44    21 masks  ->  2 segments (173 and 16 patches)
        image 6560  13 masks  ->  1 segment  (196 patches, the whole image)
        image 3055  17 masks  ->  2 segments
        image 6056  16 masks  ->  2 segments

    The median segment goes from 0.54 patches to near-whole-image blobs, so the
    fast path is mis-registering masks somewhere beyond this line rather than
    producing the "minor differences" its warning promises. Kept so the flag
    still works for anyone who wants to investigate; not for producing figures.
    """
    import functools
    if not hasattr(processor, "pad_size"):
        return
    processor.post_process_masks = functools.partial(
        type(processor).post_process_masks, processor, pad_size=processor.pad_size)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="stl10")
    parser.add_argument("--split", default="val")
    parser.add_argument("--num-images", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--backbone",
                        choices=("sam", "sam2", "yolo", "yoloe", "semantic",
                                 "segformer", "yolosem", "panoptic", "slic"),
                        default="sam",
                        help="sam: class-agnostic, many overlapping proposals. "
                             "yolo: instance segmentation over 80 COCO classes, "
                             "few object-scale masks or none. yoloe: prompt-free "
                             "open-vocabulary regions, near-full coverage but "
                             "overlapping. semantic: ADE20K split into connected "
                             "components -- a partition. segformer: same, but "
                             "SegFormer-b0, the only reachable size. slic: "
                             "superpixels, no model at all -- the control.")
    parser.add_argument("--fill-gaps", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="collect every unclaimed patch into one catch-all "
                             "region and pool it, so no patch is left without a "
                             "score. --no-fill-gaps restores the grey areas.")
    parser.add_argument("--shrinkage", default="0.0",
                        help="how far to pull each patch toward its segment "
                             "mean. Default 0.0 = OFF: every patch keeps its "
                             "own loss and segments do not alter the score. "
                             "1.0 = hard averaging (one number per segment), "
                             "'auto' = the James-Stein estimate var_within/"
                             "(var_within+var_between). See shrink_scores.")
    parser.add_argument("--slic-region-patches", type=float, default=16.0,
                        help="slic only: target region AREA in patches. The "
                             "useful band for pooling is roughly 4-48.")
    parser.add_argument("--min-region-patches", type=float, default=0.0,
                        help="semantic only: drop connected components smaller "
                             "than this many patches. 0 keeps every speckle, "
                             "which is what you want to SEE first.")
    parser.add_argument("--model", default=None,
                        help="defaults per backbone: facebook/sam-vit-base, or "
                             "~/.cache/ultralytics/yolo26n-seg.pt")
    parser.add_argument("--yolo-conf", type=float, default=0.25,
                        help="YOLO detection confidence; lower finds more objects")
    parser.add_argument("--points-per-side", type=int, default=16,
                        help="SAM only. Grid of point prompts; 32 is the SAM "
                             "default and finds more small segments, at 4x the "
                             "decoder cost")
    parser.add_argument("--pred-iou-thresh", type=float, default=0.88)
    parser.add_argument("--stability-score-thresh", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use-fast", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="torchvision-backed image processor. OFF by default: "
                             "it produces WRONG masks through this pipeline at "
                             "transformers 4.57.6, not merely different ones. "
                             "See _fix_fast_post_process for the measurement.")
    parser.add_argument("--with-loss-profile", action="store_true",
                        help="substitute a synthetic Gaussian per-patch loss and "
                             "show the segment averaging")
    parser.add_argument("--patch-membership", choices=("overlap", "centre"),
                        default="overlap",
                        help="overlap: a boundary patch counts in BOTH segments "
                             "(naive, double-counts). centre: at most one per "
                             "nesting level.")
    parser.add_argument("--loss-peak", type=float, default=10.0)
    parser.add_argument("--loss-noise", type=float, default=0.8)
    parser.add_argument("--label-min-patches", type=float, default=3.0)
    parser.add_argument("--max-labels", type=int, default=14)
    parser.add_argument("--tag", default=None,
                        help="suffix for the default output names, so two datasets "
                             "do not overwrite each other's figures")
    parser.add_argument("--out", default=None,
                        help="explicit output path, bypassing the timestamped "
                             "directory. Only for one-offs -- it reintroduces the "
                             "overwrite this layout exists to prevent.")
    args = parser.parse_args()
    args.patch_membership_explicit = any(
        a.startswith("--patch-membership") for a in sys.argv[1:])
    if args.shrinkage != "auto":
        try:
            args.shrinkage = float(args.shrinkage)
        except ValueError:
            parser.error("--shrinkage must be a number in [0,1] or 'auto'")
        if not 0.0 <= args.shrinkage <= 1.0:
            parser.error("--shrinkage must be in [0,1]")

    from engine.utils import analysis_dir, write_run_meta

    if args.model is None:
        args.model = DEFAULT_MODEL[args.backbone]
    if not args.patch_membership_explicit:
        # Every backbone now goes through masks_to_partition (see PARTITION), so
        # every backbone is a partition and every patch centre lands in exactly
        # one region. `overlap` would manufacture double-counting at the PATCH
        # level out of regions that are disjoint at the PIXEL level: a patch
        # straddling two regions counts in both. That is what made sam2 report
        # 22-55% double-counted patches and 178 regions on a flower right after
        # partitioning -- the partition was correct, the membership rule undid it.
        # --patch-membership overlap still works when asked for explicitly.
        args.patch_membership = "centre"

    seg_size = segment_resolution(args)

    device = 0 if torch.cuda.is_available() else -1
    print(f"[setup] backbone     {args.backbone}")
    print(f"[setup] model        {args.model}")
    print(f"[setup] device       {'cuda' if device == 0 else 'cpu'}")
    print(f"[setup] data         {args.dataset}/{args.split} at {args.img_size}px, "
          f"{args.img_size // args.patch_size}x{args.img_size // args.patch_size} "
          f"patches of {args.patch_size}px")

    grid = args.img_size // args.patch_size
    # Named for the backbone, not for SAM. These were "sam_pooling.png" whatever
    # produced them, which made a yolo or semantic folder look like a SAM one the
    # moment a file was copied out of it.
    stem = f"{args.backbone}_" + ("pooling" if args.with_loss_profile else "preview")

    # The segmenter is built BEFORE the output directory so that a failure to
    # load weights does not leave an orphan folder holding a meta.json and
    # nothing else -- which is exactly what the segformer-b5 CVE failure did.
    segment, description = build_segmenter(args, device)
    print(f"[setup] segmenter    {description}")

    if args.out:
        out_path = Path(args.out)
    else:
        # One directory per run. The two modes of this script are separate
        # processes, so the sbatch exports UNIMASK_ANALYSIS_DIR to land both in
        # the same folder rather than in two timestamps minutes apart.
        slug = f"{args.backbone}_{args.dataset}" + (f"_{args.tag}" if args.tag else "")
        out_dir = analysis_dir(slug)
        write_run_meta(out_dir, backbone=args.backbone, dataset=args.dataset,
                       split=args.split, model=args.model, segment_size=seg_size,
                       points_per_side=args.points_per_side,
                       yolo_conf=args.yolo_conf, use_fast=args.use_fast,
                       num_images=args.num_images,
                       patch_membership=args.patch_membership)
        out_path = out_dir / f"{stem}.png"
    print(f"[setup] membership   {args.patch_membership}"
          + ("  (boundary patches counted in BOTH segments)"
             if args.patch_membership == "overlap" else ""))

    # Two versions of the SAME crop: one at the segmenter's native resolution
    # for it to work on, one on the patch grid for the figures and statistics.
    # The crop geometry is identical (same Resize/CenterCrop ratio), so a mask
    # found at seg_size lands on the right patches once downsampled.
    hires, indices = load_images(args.dataset, args.split, seg_size,
                                 args.num_images, args.seed)
    if seg_size == args.img_size:
        images = hires
    else:
        from PIL import Image
        images = [im.resize((args.img_size, args.img_size), Image.BICUBIC)
                  for im in hires]
    print(f"[setup] segment at   {seg_size}px, pooled on the "
          f"{args.img_size // args.patch_size}x{args.img_size // args.patch_size} "
          f"patch grid" + ("  (same)" if seg_size == args.img_size else ""))

    per_image = []
    print()
    for image, source, idx in zip(images, hires, indices):
        masks, names = segment(source)
        masks = downsample_masks(masks, args.img_size)
        if len(masks) > 1:
            before = len(masks)
            masks = masks_to_partition(masks, **PARTITION)
            names = []    # labels no longer map 1:1 once regions are split
            if len(masks) != before:
                print(f"  image {idx:<6} partition: {before} masks -> {len(masks)} "
                      f"disjoint regions (overlap={PARTITION['overlap']})")
        if names:
            print(f"  image {idx:<6} detected: {', '.join(sorted(set(names)))}")
        stats = patch_statistics(masks, args.img_size, args.patch_size,
                                 args.patch_membership)
        if args.with_loss_profile:
            loss = synthetic_loss_profile(grid, seed=args.seed + idx,
                                          peak=args.loss_peak, noise=args.loss_noise)
            segments = pool_over_segments(masks, loss, args.patch_size,
                                          args.patch_membership,
                                          fill_gaps=args.fill_gaps)
            field, lam, shr = shrink_scores(loss, segments, args.shrinkage,
                                            args.patch_size)
            per_image.append((idx, masks, stats, loss, segments, field))
            print(describe_pooling(idx, loss, segments, stats,
                                   args.label_min_patches, field, lam, shr))
        else:
            per_image.append((idx, masks, stats))
            print(describe(stats, idx))

    if args.with_loss_profile:
        render_pooling(images, per_image, out_path, args.patch_size, args.model,
                       args.loss_peak, args.label_min_patches, args.max_labels,
                       lam_used=lam)
        print(f"\n[written] {out_path}")
        return 0

    all_sizes = np.concatenate([t[2]["sizes_in_patches"] for t in per_image
                                if t[2]["num_masks"]]) if per_image else np.zeros(0)
    print()
    if all_sizes.size:
        total_patches = grid * grid
        print(f"[pooled over {len(images)} images, {all_sizes.size} segments]")
        print(f"  segment size in patches   "
              f"median {np.median(all_sizes):.2f}   "
              f"mean {all_sizes.mean():.2f}   "
              f"iqr {np.percentile(all_sizes, 25):.2f}-{np.percentile(all_sizes, 75):.2f}")
        print(f"  smaller than one patch    {float((all_sizes < 1).mean()):.0%}  "
              f"(pooling these averages a single patch with itself)")
        print(f"  larger than half the image {float((all_sizes > total_patches / 2).mean()):.0%}  "
              f"(pooling these decides the mask before the model speaks)")
        print(f"  in the useful 4-48 patch band  "
              f"{float(((all_sizes >= 4) & (all_sizes <= 48)).mean()):.0%}")

    render(images, per_image, out_path, args.patch_size, description)
    print(f"\n[written] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
