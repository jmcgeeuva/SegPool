"""Image -> full-coverage region map, with SAM 2 (used by SegPool) or SLIC superpixels (ablation)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

# SAM 2 "segment everything" settings, passed to ultralytics' generate().
SAM2_GENERATE = {
    "crop_n_layers": 1,
    "points_stride": 32,
    "conf_thres": 0.6,
    "stability_score_thresh": 0.6,
    "crop_nms_thresh": 0.7,
}
# Holes and islands smaller than this are removed. The area is stated at 224 px and scaled to the
# resolution the image is segmented at.
SAM2_HOLE_FILL = {"min_area_px": 400, "at_resolution": 224}

# Overlaps go to the smallest mask that claims the pixel; pixels no mask claims stay unclaimed here
# and become regions of their own in label_map_from_masks.
PARTITION = {"overlap": "smallest", "fill": "none"}

BACKBONES = ("sam2", "slic")
# ultralytics downloads the SAM 2.1 weights to this path on first use.
DEFAULT_MODEL = {"sam2": str(Path.home() / ".cache/ultralytics/sam2.1_b.pt"),
                 "slic": "cv2.ximgproc.SLICO"}
MODEL_SIZE = {"sam2": 1024}        # SAM 2's own input size


def segment_resolution(backbone: str, native: int, img_size: int = 224) -> int:
    """Shorter side to segment at: the model's input size, capped by the larger of the training
    resolution and the images' native size (upsampling past the source adds nothing)."""
    return int(min(MODEL_SIZE.get(backbone, img_size), max(img_size, native)))


def build_segmenter(backbone: str, model: str, device: int, patch_size: int = 16,
                    slic_region_patches: float = 16.0):
    """Return (segment, description); segment(PIL image) -> list of boolean masks."""
    if backbone == "sam2":
        return _sam2_segmenter(model, device)
    if backbone == "slic":
        return _slic_segmenter(patch_size, slic_region_patches)
    raise ValueError(f"backbone must be one of {BACKBONES}, got {backbone!r}")


def _sam2_segmenter(model_path: str, device: int):
    from ultralytics import SAM
    from ultralytics.models.sam.predict import Predictor, SAM2Predictor
    model = SAM(model_path)

    class _TunedSAM2Predictor(SAM2Predictor):
        """predict() rejects the generate() settings, so they are bound here."""

        def generate(self, im, **kwargs):
            return super().generate(im, **{**kwargs, **SAM2_GENERATE})

    def segment(image):
        result = model.predict(image, predictor=_TunedSAM2Predictor, verbose=False,
                               device=("cuda" if device == 0 else "cpu"))[0]
        if result.masks is None:
            return []
        side = max(image.size)
        min_area = int(round(SAM2_HOLE_FILL["min_area_px"]
                             * (side / SAM2_HOLE_FILL["at_resolution"]) ** 2))
        filled, _ = Predictor.remove_small_regions(result.masks.data, min_area=min_area)
        masks = [np.asarray(m, dtype=bool) for m in filled.cpu().numpy()]
        return [m for m in masks if m.any()]

    return segment, f"SAM 2 ({Path(model_path).name}), everything mode"


def _slic_segmenter(patch_size: int, region_patches: float):
    """SLIC superpixels of a target area of `region_patches` patches."""
    import cv2
    side = max(4, int(round(patch_size * np.sqrt(region_patches))))

    def segment(image):
        lab = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2LAB)
        sp = cv2.ximgproc.createSuperpixelSLIC(
            lab, algorithm=cv2.ximgproc.SLICO, region_size=side, ruler=10.0)
        sp.iterate(10)
        # min_element_size is a percentage of the average superpixel size.
        sp.enforceLabelConnectivity(min_element_size=25)
        return _connected_regions(sp.getLabels())

    return segment, f"SLIC superpixels (SLICO), region size {side} px"


def _connected_regions(labels: np.ndarray) -> list:
    """Split every label into its connected components."""
    import cv2
    masks = []
    for value in np.unique(labels):
        count, components = cv2.connectedComponents((labels == value).astype(np.uint8),
                                                    connectivity=8)
        masks.extend(components == c for c in range(1, count))      # 0 is background
    return masks


def masks_to_partition(masks: list) -> list:
    """Resolve overlaps: each pixel goes to the smallest mask that claims it, and masks that this
    disconnects are split. Pixels no mask claims stay unclaimed."""
    if not masks:
        return masks
    labels = np.full(masks[0].shape, -1, dtype=np.int32)
    for i in sorted(range(len(masks)), key=lambda i: -int(masks[i].sum())):   # smallest painted last
        labels[masks[i]] = i
    claimed = labels >= 0
    return [m & claimed for m in _connected_regions(labels) if (m & claimed).any()]


def label_map_from_masks(masks: list, shape: tuple[int, int] | None = None) -> np.ndarray:
    """Masks -> one int64 region id per pixel, covering the whole image.

    Overlaps are resolved by masks_to_partition; every connected group of unclaimed pixels becomes
    its own region. `shape` (h, w) is needed only when there are no masks.
    """
    import cv2
    if not masks:
        if shape is None:
            raise ValueError("no masks and no shape given")
        return np.zeros(shape, dtype=np.int64)
    if len(masks) > 1:
        masks = masks_to_partition(masks)
    labels = np.full(masks[0].shape, -1, dtype=np.int64)
    for i, mask in enumerate(masks):
        labels[mask] = i
    unclaimed = labels < 0
    if unclaimed.any():
        _, components = cv2.connectedComponents(unclaimed.astype(np.uint8), connectivity=8)
        labels[unclaimed] = len(masks) + components[unclaimed] - 1
    return labels
