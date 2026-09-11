"""Segmentation-pooled loss as the ground truth for a learned mask.

The training step, with this source:

    1. patch embed                       z = patch_embed(x)
    2. mask with the learned policy      m = top-k( f_theta(z) )
    3. encode                            h = encoder(z_tilde)
    4. decode                            x_hat = decoder(h)
    5. two losses, trained apart:
         L_rec  = |x_hat - x|  on masked patches        -> encoder, decoder, z_MASK
         L_mask = rank( f_theta(z) , G )                -> f_theta only

where G, the ground truth, is the per-patch reconstruction loss merged with a
segmentation of the image and average-pooled back onto the patch grid. That is
column 5 of the figure scripts/sam_preview.py draws, and it is computed by the
same function, `pooled_loss_ground_truth`, so the figure and the target cannot
drift apart.

WHY THE TWO LOSSES DO NOT MIX
----------------------------
Three detachments, all inherited or explicit:

  * the target G is built from the reconstruction loss DETACHED, so L_mask sends
    no gradient into the encoder or decoder;
  * the selection path is detached (`detach_scores = True`, from HardPatchMining),
    so L_rec does not reach f_theta through the straight-through estimator;
  * f_theta scores a detached copy of the tokens (`detach_generator_input`, the
    default), so L_mask does not reach the patch embedding either.

So f_theta learns only to predict G, and the autoencoder learns only to
reconstruct. Pinned by tests/test_segpool.py.

THIS IS HPM WITH ONE THING CHANGED
----------------------------------
`SegmentationPooledMask` subclasses the HPM port. Same scorer bodies, same
pairwise ranking loss, same curriculum knob. The only difference is the target:
HPM ranks patches by their own reconstruction loss; this ranks them by the loss
of the segmented regions they overlap. `hpm` vs `segpool` is therefore an
ablation of exactly the segmentation pooling and nothing else -- at the default
`shrinkage = 1`, see below.

THE WITHIN-SEGMENT PROFILE
--------------------------
Replacing every patch's loss with its region's mean keeps the ranking BETWEEN
regions and erases it WITHIN them: top-k cannot tell a horse's head from its
flank. `shrinkage` blends the two back together, per patch,

    target_i = shrinkage * G_i + (1 - shrinkage) * loss_i

the same rule, name and direction as `shrink_scores` in scripts/sam_preview.py,
so the figure's `--shrinkage` and this kwarg mean the same number:

  * shrinkage = 1   flat inside each region -- the pooled target above (default)
  * shrinkage = 0   a masked patch carries its own loss, HPM's target
  * in between      regions still ranked by their mean, and the patches inside
                    a region still ranked by their own loss

Only masked patches have a loss_i to blend in. A visible patch keeps G_i, i.e.
it is fully shrunk whatever the knob: with nothing observed, its region's mean
is the best estimate of it. So shrinkage = 0 is NOT exactly HPM -- visible
patches still inherit their region's difficulty -- and `hpm` vs `segpool` at
shrinkage = 0 isolates that inheritance, while sweeping 0 -> 1 isolates the
within-segment profile.

ONLY MASKED PATCHES CARRY A MEASUREMENT
---------------------------------------
The decoder predicts every patch, but a visible patch was given to the encoder,
so its reconstruction error says nothing about difficulty. G is built from
masked patches only: a region's mean averages over the pixels of its MASKED
patches, and a region with no masked patch has no mean at all.

That has a useful consequence. A visible patch that shares a region with masked
ones inherits their difficulty, so G is defined on patches the policy did NOT
mask -- the scorer gets supervision beyond the biased sample of patches it chose
itself, which is the structural weakness of HPM's target. A patch whose every
overlapping region is entirely unmasked stays undefined and is left out of the
loss.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .base import register_mask_generator
from .prior import HardPatchMining


# --------------------------------------------------------------------------- #
# The ground truth
# --------------------------------------------------------------------------- #

def pooled_loss_ground_truth(loss: torch.Tensor, labels: torch.Tensor,
                             valid: torch.Tensor | None,
                             patch_size: int,
                             shrinkage: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-patch loss merged with a segmentation, average-pooled to patches.

    loss      : (B, N) per-patch loss, N = (H / patch_size) * (W / patch_size)
    labels    : (B, H, W) integer region ids -- a partition, every pixel in one region
    valid     : (B, N) bool, which patches carry a real measurement; None = all
    shrinkage : in [0, 1], how far a measured patch is pulled onto its pooled
                value; 1 = fully (the pooled target), 0 = not at all (its own loss)

    Returns (G, G_valid), both (B, N).

    Three steps, per image:

      region mean   every pixel carries the loss of the patch it sits in, and a
                    region's mean is taken over its VALID pixels -- so it is the
                    area-weighted mean of the measured patch losses it overlaps.
                    Defined for regions of any size, including ones smaller than
                    a patch.
      patch pool    each patch averages the region means over its pixels,
                    skipping pixels whose region had no valid pixel. A patch on
                    a boundary gets the area-weighted blend of its regions.
      shrinkage     a MEASURED patch becomes shrinkage * pooled + (1 - shrinkage)
                    * its own loss. An unmeasured patch keeps the pooled value --
                    it has no loss of its own to blend in. G_valid is unchanged:
                    a measured patch always lies in a region with a mean.

    With `valid` all True this is exactly column 5 of the sam_preview figure.
    """
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError(f"shrinkage must be in [0, 1], got {shrinkage}")
    batch, height, width = labels.shape
    grid_h, grid_w = height // patch_size, width // patch_size
    if loss.shape != (batch, grid_h * grid_w):
        raise ValueError(f"loss {tuple(loss.shape)} does not match a "
                         f"{grid_h}x{grid_w} grid of {patch_size}px patches")
    if valid is None:
        valid = torch.ones_like(loss, dtype=torch.bool)

    def to_pixels(t):
        return (t.reshape(batch, grid_h, grid_w)
                 .repeat_interleave(patch_size, 1)
                 .repeat_interleave(patch_size, 2))

    pixel_loss = to_pixels(loss.float())
    pixel_valid = to_pixels(valid.bool())

    target = torch.zeros(batch, grid_h * grid_w, device=loss.device)
    target_valid = torch.zeros(batch, grid_h * grid_w, dtype=torch.bool, device=loss.device)
    for b in range(batch):
        ids = labels[b].reshape(-1).long()
        keep = pixel_valid[b].reshape(-1)
        count = int(ids.max().item()) + 1
        total = torch.bincount(ids[keep], weights=pixel_loss[b].reshape(-1)[keep],
                               minlength=count)
        n = torch.bincount(ids[keep], minlength=count).float()
        defined = n > 0
        mean = torch.where(defined, total / n.clamp_min(1.0), torch.zeros_like(total))

        region_mean = mean[ids].reshape(height, width)
        has_mean = defined[ids].reshape(height, width).float()
        numerator = (region_mean * has_mean).reshape(grid_h, patch_size, grid_w, patch_size).sum((1, 3))
        denominator = has_mean.reshape(grid_h, patch_size, grid_w, patch_size).sum((1, 3))
        target[b] = (numerator / denominator.clamp_min(1.0)).reshape(-1)
        target_valid[b] = (denominator > 0).reshape(-1)

    if shrinkage < 1.0:
        blended = shrinkage * target + (1.0 - shrinkage) * loss.float()
        target = torch.where(valid.bool(), blended, target)
    return target, target_valid


# --------------------------------------------------------------------------- #
# The mask source
# --------------------------------------------------------------------------- #

@register_mask_generator("segpool")
class SegmentationPooledMask(HardPatchMining):
    """A learned mask supervised by segmentation-pooled reconstruction loss.

    Args (beyond HardPatchMining's):
        arch        : f_theta's body -- 'unet' (default), 'self_attn' or 'mlp'
        segmenter   : 'slic' (default), or any --backbone of scripts/sam_preview.py
                      ('sam2', 'semantic', 'panoptic', ...)
        slic_region_patches : target SLIC region AREA in patches
        shrinkage   : in [0, 1]. 1 (default) = every patch takes its region's
                      pooled loss; lower keeps more of each masked patch's own
                      loss, so patches are also ranked WITHIN their region. See
                      the module docstring.

    ON THE SEGMENTER. The segmentation has to be of the image the model actually
    sees -- the randomly cropped and flipped view -- or the regions would not line
    up with the patches. So it runs here, on the augmented batch, every step.

    SLIC costs milliseconds per image and is parallelised over a thread pool
    (OpenCV releases the GIL), which makes it viable per step. The learned
    segmenters are reached through scripts/sam_preview.py -- a deliberate lazy
    import, so this module does not depend on the script unless one is asked
    for -- and are FAR too slow to run per step: SAM2 at the tuned settings
    costs seconds per image, i.e. minutes per batch. Running one of them for
    real training needs the segmentations precomputed and augmented alongside
    the image; until then they are usable for a smoke test and nothing more.
    """

    requires_segmentation = True

    def __init__(self, *, arch: str = "unet", segmenter: str = "slic",
                 slic_region_patches: float = 16.0, shrinkage: float = 1.0,
                 **kwargs):
        if not 0.0 <= float(shrinkage) <= 1.0:
            raise ValueError(f"segpool shrinkage must be in [0, 1], got {shrinkage!r}")
        super().__init__(arch=arch, **kwargs)
        self.segmenter = segmenter
        self.slic_region_patches = float(slic_region_patches)
        self.shrinkage = float(shrinkage)
        self._learned_segmenter = None       # built lazily, only if asked for

    # -- segmentation ---------------------------------------------------------

    @staticmethod
    def _to_rgb(images: torch.Tensor) -> np.ndarray:
        """Undo the pretraining transform's ImageNet normalisation -> (B,H,W,3) uint8."""
        from data.datasets import IMAGENET_MEAN, IMAGENET_STD
        mean = torch.tensor(IMAGENET_MEAN, device=images.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=images.device).view(1, 3, 1, 1)
        rgb = (images.float() * std + mean).clamp(0, 1) * 255.0
        return rgb.round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()

    def _slic_labels(self, rgb: np.ndarray, patch_size: int) -> np.ndarray:
        import cv2
        side = max(4, int(round(patch_size * np.sqrt(self.slic_region_patches))))
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        sp = cv2.ximgproc.createSuperpixelSLIC(lab, algorithm=cv2.ximgproc.SLICO,
                                               region_size=side, ruler=10.0)
        sp.iterate(10)
        sp.enforceLabelConnectivity(min_element_size=25)   # a PERCENTAGE, 0-100
        labels = sp.getLabels()
        # SLICO labels can skip ids after connectivity enforcement; make them
        # contiguous so the bincount in the ground truth stays small.
        _, dense = np.unique(labels, return_inverse=True)
        return dense.reshape(labels.shape).astype(np.int64)

    def _learned_labels(self, rgb: np.ndarray, patch_size: int, device: int) -> np.ndarray:
        """Any sam_preview backbone -> the same full-coverage partition the figures draw."""
        import argparse
        from PIL import Image
        from scripts.sam_preview import DEFAULT_MODEL, build_segmenter, partition_label_map
        height = rgb.shape[0]
        if self._learned_segmenter is None:
            args = argparse.Namespace(
                backbone=self.segmenter, model=DEFAULT_MODEL.get(self.segmenter),
                img_size=height, patch_size=patch_size, points_per_side=16,
                pred_iou_thresh=0.88, stability_score_thresh=0.95, use_fast=False,
                yolo_conf=0.25, min_region_patches=0.0,
                slic_region_patches=self.slic_region_patches)
            self._learned_segmenter, _ = build_segmenter(args, device)
        masks, _ = self._learned_segmenter(Image.fromarray(rgb))
        return partition_label_map(masks, height, patch_size)

    @torch.no_grad()
    def segment_batch(self, images: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) normalised images -> (B, H, W) region ids, one partition each."""
        patch_size = images.shape[-1] // self.grid_size[1]
        rgb = self._to_rgb(images)
        if self.segmenter == "slic":
            with ThreadPoolExecutor(max_workers=min(16, len(rgb))) as pool:
                labels = list(pool.map(lambda x: self._slic_labels(x, patch_size), rgb))
        else:
            device = 0 if images.is_cuda else -1
            labels = [self._learned_labels(x, patch_size, device) for x in rgb]
        return torch.as_tensor(np.stack(labels), device=images.device)

    # -- supervision ----------------------------------------------------------

    def post_reconstruction_loss(self, ctx: dict):
        """L_mask: rank f_theta's scores against the segmentation-pooled target.

        Same pairwise ranking loss as HPM -- top-k consumes only the ORDER of the
        scores, and the loss scale drifts over training, so the order is what is
        supervised. Only patches with a defined target enter a pair.
        """
        loss = ctx.get("recon_per_patch")
        predicted = ctx.get("_scores_live")
        labels = ctx.get("seg_labels")
        if loss is None or predicted is None or labels is None or not self.training:
            return None
        patch_size = labels.shape[-1] // self.grid_size[1]
        target, target_valid = pooled_loss_ground_truth(
            loss.detach(), labels, ctx.get("recon_per_patch_valid"), patch_size,
            shrinkage=self.shrinkage)
        ctx["segpool_target"] = target                  # for diagnostics
        ctx["segpool_target_valid"] = target_valid
        # "metric/" keys are returned by the model and averaged into the epoch log.
        agreement = pair_agreement(predicted.detach(), target, target_valid)
        if agreement is not None:
            ctx["metric/segpool_pair_agreement"] = agreement
        ctx["metric/segpool_target_defined"] = target_valid.float().mean()
        return self.aux_weight * self._ranking_loss(predicted, target, target_valid)


@torch.no_grad()
def pair_agreement(scores: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
                   num_pairs: int = 1024) -> torch.Tensor | None:
    """Fraction of patch pairs f_theta orders the same way as the target G.

    The quantity the ranking loss trains, read as an accuracy: 0.5 is chance,
    1.0 is f_theta reproducing G's order exactly. Pairs with TIED targets are
    left out -- at shrinkage 1 the target is flat inside each region, and a tie
    has no right order. None when no untied valid pair was drawn.
    """
    batch, num_patches = scores.shape
    first = torch.randint(0, num_patches, (batch, num_pairs), device=scores.device)
    second = torch.randint(0, num_patches, (batch, num_pairs), device=scores.device)
    true_gap = target.gather(1, first) - target.gather(1, second)
    pred_gap = scores.float().gather(1, first) - scores.float().gather(1, second)
    keep = valid.gather(1, first) & valid.gather(1, second) & (true_gap != 0)
    if not bool(keep.any()):
        return None
    return ((pred_gap > 0) == (true_gap > 0))[keep].float().mean()
