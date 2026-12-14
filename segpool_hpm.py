# segpool on the original HPM code: HPM with ONE thing changed, the target of
# the loss predictor. Everything else -- EMA teacher, mask generation, the
# (epoch+1)/T * 0.5 curriculum, the relative all-pairs loss -- is HPM's.
#
# The pooled target is in segpool_target.py (moved from the learnable_masks repo's
# retired models/masking/segpool.py on 2026-11-26, unchanged). The crop-aligned
# label maps come from the learnable_masks repo's data/segcache.py.
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.append(str(REPO))   # appended: HPM's own modules keep priority

from data.segcache import CachedSegmentationDataset, SegmentationCache, resolve_cache  # noqa: E402
from segpool_target import pooled_loss_ground_truth  # noqa: E402  (moved here 2026-11-26, unchanged)

from mask_transform import RandomMaskingGenerator  # noqa: E402


class SegpoolImageList(Dataset):
    """((image, bool_masked_pos), region ids) -- MaskTransform's output plus labels.

    The image path is identical to MaskTransform's train transform:
    RandomResizedCrop(scale=(0.2, 1), default ratio, bicubic) -> hflip(0.5) ->
    ToTensor -> ImageNet Normalize, drawing the same RNG calls in the same order.
    CachedSegmentationDataset draws the crop once and applies it to the label
    map too. The random mask is only HPM's fallback; with --learning_loss the
    engine replaces it with the EMA teacher's.
    """

    def __init__(self, base: Dataset, cache_path: str, args):
        # seg_dataset (default stl10, the only dataset before 2026-11-26) picks the
        # cache that `--seg_cache auto` resolves to; its image order must match the
        # ImageListFolder's (hpm_data/<dataset>/train.txt is written in cache order).
        cache = SegmentationCache(resolve_cache(getattr(args, "seg_dataset", "stl10"), cache_path))
        self.inner = CachedSegmentationDataset(base, cache, img_size=args.input_size)
        self.masks = RandomMaskingGenerator(args.token_size, args.mask_ratio,
                                            args.mask_regular, args.mask_block)

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, item):
        image, _, ids = self.inner[item]
        return (image, self.masks()), ids


def segpool_learning_loss(loss_pred, mask, loss_masked, labels, shrinkage, patch_size=16):
    """HPM's relative loss against the segmentation-pooled target.

    loss_pred   : (N, L) predictor output in DECODER order -- visible patches
                  first, then masked, each in ascending patch index
    mask        : (N, L) bool, True = masked, patch order
    loss_masked : (N, n_masked) reconstruction loss of the masked patches,
                  ascending patch index (forward_loss's 'matrix')
    labels      : (N, H, W) region ids of this crop

    Unlike HPM, a VISIBLE patch also enters the ranking when its region contains
    masked pixels: it inherits that region's pooled loss, as in segpool. A patch
    whose regions are all unmasked has no target and is left out. With one
    region per patch this reduces to HPM's loss exactly.
    """
    N, L = mask.shape
    full = torch.zeros(N, L, device=mask.device, dtype=torch.float32)
    full[mask] = loss_masked.float().reshape(-1)
    target, valid = pooled_loss_ground_truth(full, labels, mask, patch_size, shrinkage=shrinkage)

    def decoder_order(t):
        return torch.cat([t[~mask].reshape(N, -1), t[mask].reshape(N, -1)], dim=1)

    target, valid = decoder_order(target), decoder_order(valid)
    pred = loss_pred.float()
    pair_ok = valid.unsqueeze(1) & valid.unsqueeze(2)
    # HPM's forward_learning_loss(relative=True), restricted to defined pairs.
    labels_positive = (target.unsqueeze(1) > target.unsqueeze(2)) & pair_ok
    labels_negative = (target.unsqueeze(1) < target.unsqueeze(2)) & pair_ok
    labels_valid = labels_positive | labels_negative
    loss_matrix = pred.unsqueeze(1) - pred.unsqueeze(2)
    loss = - labels_positive.int() * torch.log(torch.sigmoid(loss_matrix) + 1e-6) \
           - labels_negative.int() * torch.log(1 - torch.sigmoid(loss_matrix) + 1e-6)
    return loss.sum() / labels_valid.sum().clamp_min(1)
