"""HPM's pairwise ranking loss against the SegPool target."""
import torch

from segpool.target import pooled_loss_ground_truth


def segpool_learning_loss(loss_pred, mask, loss_masked, labels, shrinkage, patch_size=16):
    """HPM's relative loss against the segmentation-pooled target.

    loss_pred   : (N, L) predictor output in DECODER order -- visible patches
                  first, then masked, each in ascending patch index
    mask        : (N, L) bool, True = masked, patch order
    loss_masked : (N, n_masked) reconstruction loss of the masked patches,
                  ascending patch index (forward_loss's 'matrix')
    labels      : (N, H, W) region ids of this crop

    Unlike HPM, a VISIBLE patch also enters the ranking when its region contains
    masked pixels: it inherits that region's pooled loss. A patch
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
