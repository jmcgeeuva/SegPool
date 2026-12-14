# Shape controls on the original HPM code: plain MAE (--no_learning_loss) with the
# random mask replaced by a NON-learned mask of the same budget.
#
#   block           BEiT-style rectangles, trimmed to exactly k patches
#   segment_random  random WHOLE SAM 2 regions until k patches (one region trimmed)
#
# Both generators are imported from the learnable_masks repo
# (models/masking/heuristic.py), not copied, so these arms hide exactly what the
# in-pipeline block / segment_random runs hide. They answer: does SegPool's gain
# come from masking contiguous, object-shaped areas, regardless of the predictor?
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.append(str(REPO))   # appended: HPM's own modules keep priority

from models.masking import build_mask_generator  # noqa: E402
from models.masking.schedule import Schedule  # noqa: E402

CONTROLS = ("block", "segment_random")


class ControlMasks:
    """(B, L) bool, True = masked, exactly int(mask_ratio * L) per row."""

    def __init__(self, source: str, token_size: int, mask_ratio: float, epochs: int):
        assert source in CONTROLS, source
        self.source = source
        self.num_patches = token_size * token_size
        self.generator = build_mask_generator(
            source, num_patches=self.num_patches, embed_dim=1,
            grid_size=(token_size, token_size),
            ratio_schedule=Schedule.constant(mask_ratio, epochs)).train()
        self.k = int(mask_ratio * self.num_patches)

    @torch.no_grad()
    def __call__(self, batch_size: int, device, epoch: int, labels=None) -> torch.Tensor:
        tokens = torch.zeros(batch_size, self.num_patches, 1, device=device)
        ctx = {}
        if self.source == "segment_random":
            assert labels is not None, "segment_random needs the SAM 2 label maps"
            ctx["seg_labels"] = labels.to(device)
        mask = self.generator(tokens, epoch, ctx).is_masked.bool()
        assert bool((mask.sum(1) == self.k).all()), "control mask broke the budget"
        return mask
