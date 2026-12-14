"""Heuristic mask sources: random, block-wise, and grid.

These are not separate reimplementations of the baselines -- they are subclasses
of the same `MaskGenerator` that the learned sources use, so they consume the
same r(t) schedule, run through the same budget enforcement, and produce a mask
that is applied by the same `apply_mask`. A difference in measured performance
between `random` and `mlp` therefore cannot come from anything but the policy.
"""

from __future__ import annotations

import numpy as np
import torch

from .base import MaskGenerator, _exact_topk, register_mask_generator


@register_mask_generator("random")
class RandomMask(MaskGenerator):
    """Uniform random masking at exactly r(t).

    The reference baseline. Its scores are i.i.d. uniform noise, so the shared
    top-k picks a uniformly random subset of exactly k patches -- equivalent to
    sampling k of N without replacement, and matched to every other source's
    ratio because k comes from the shared schedule rather than a local constant.
    """

    is_learned = False

    def score(self, tokens: torch.Tensor, ctx: dict) -> torch.Tensor:
        return torch.rand(tokens.shape[:2], device=tokens.device, dtype=torch.float32)


@register_mask_generator("grid")
class GridMask(MaskGenerator):
    """Spatially uniform masking: equal masked density in every cell.

    Partitions the patch grid into `cell` x `cell` cells and masks the same
    number of patches in each, so the masked area is spread evenly rather than
    clumped. Generalises the fixed "keep 1 of every 4" grid ablation to an
    arbitrary ratio, which is required here because r(t) varies over the run and
    must be matched exactly.

    The remainder k mod n_cells is distributed to randomly chosen cells, and the
    choice within a cell is random, so this is a structural prior on density, not
    a fixed pattern the encoder could memorise by position.
    """

    is_learned = False

    def __init__(self, *, cell: int = 2, **kwargs):
        super().__init__(**kwargs)
        h, w = self.grid_size
        if h % cell or w % cell:
            raise ValueError(
                f"grid mask cell={cell} does not tile a {h}x{w} patch grid"
            )
        self.cell = cell
        self.cells_h, self.cells_w = h // cell, w // cell
        self.num_cells = self.cells_h * self.cells_w
        self.per_cell = cell * cell
        # (num_cells, per_cell) map from a cell slot to a flat patch index, built
        # once so the hot path is a gather rather than a reshape chain.
        idx = torch.arange(h * w).view(h, w)
        idx = idx.view(self.cells_h, cell, self.cells_w, cell)
        idx = idx.permute(0, 2, 1, 3).reshape(self.num_cells, self.per_cell)
        self.register_buffer("cell_index", idx, persistent=False)

    def score(self, tokens: torch.Tensor, ctx: dict) -> torch.Tensor:
        # Selection is structural; scores only break ties inside a cell.
        return torch.rand(tokens.shape[:2], device=tokens.device, dtype=torch.float32)

    def select(self, scores: torch.Tensor, k: int, ctx: dict) -> torch.Tensor:
        batch = scores.shape[0]
        device = scores.device
        base, remainder = divmod(k, self.num_cells)
        base = min(base, self.per_cell)

        # Per-cell budget: `base` everywhere, plus one in `remainder` random cells.
        budget = torch.full((batch, self.num_cells), float(base), device=device)
        if remainder:
            extra = torch.rand(batch, self.num_cells, device=device)
            # Cells already full cannot take the extra patch.
            extra = extra.masked_fill(budget >= self.per_cell, -1.0)
            extra_idx = torch.topk(extra, remainder, dim=-1).indices
            budget.scatter_add_(1, extra_idx, torch.ones_like(extra_idx, dtype=budget.dtype))

        # Rank patches within each cell at random, mask the first `budget` of them.
        cell_scores = scores.gather(
            1, self.cell_index.reshape(1, -1).expand(batch, -1).to(device)
        ).view(batch, self.num_cells, self.per_cell)
        rank = cell_scores.argsort(dim=-1, descending=True).argsort(dim=-1)
        chosen = (rank < budget.unsqueeze(-1)).float()

        hard = torch.zeros_like(scores)
        flat_idx = self.cell_index.reshape(1, -1).expand(batch, -1).to(device)
        hard.scatter_(1, flat_idx, chosen.view(batch, -1))
        return hard


@register_mask_generator("block")
class BlockMask(MaskGenerator):
    """BEiT-style block-wise masking, trimmed to exactly k patches.

    Repeatedly samples axis-aligned rectangles with a random area and aspect
    ratio and marks them, until at least k patches are covered; any excess is
    then dropped at random. The trim is what makes this comparable to the other
    sources -- BEiT's own implementation accepts whatever count the blocks
    happen to produce, which here would let the realized ratio drift away from
    r(t) and reintroduce the confound the schedule exists to remove.

    Generated with numpy on the host: the algorithm is a rejection loop over a
    handful of tiny rectangles per sample, which is far cheaper on CPU than as a
    sequence of small CUDA launches.
    """

    is_learned = False

    def __init__(self, *, min_block: int = 4, max_aspect: float = 3.0,
                 max_attempts: int = 64, **kwargs):
        super().__init__(**kwargs)
        self.min_block = min_block
        self.max_aspect = max_aspect
        self.max_attempts = max_attempts
        self._log_aspect = (np.log(1.0 / max_aspect), np.log(max_aspect))

    def score(self, tokens: torch.Tensor, ctx: dict) -> torch.Tensor:
        return torch.rand(tokens.shape[:2], device=tokens.device, dtype=torch.float32)

    def select(self, scores: torch.Tensor, k: int, ctx: dict) -> torch.Tensor:
        batch = scores.shape[0]
        h, w = self.grid_size
        rng = np.random.default_rng(torch.randint(0, 2 ** 31 - 1, (1,)).item())
        out = np.zeros((batch, h * w), dtype=np.float32)

        for b in range(batch):
            grid = np.zeros((h, w), dtype=bool)
            covered = 0
            for _ in range(self.max_attempts):
                if covered >= k:
                    break
                target = rng.integers(self.min_block, max(self.min_block + 1, k - covered + 1))
                aspect = np.exp(rng.uniform(*self._log_aspect))
                bh = int(round(np.sqrt(target * aspect)))
                bw = int(round(np.sqrt(target / aspect)))
                bh, bw = max(1, min(bh, h)), max(1, min(bw, w))
                top = rng.integers(0, h - bh + 1)
                left = rng.integers(0, w - bw + 1)
                block = grid[top:top + bh, left:left + bw]
                if block.all():
                    continue
                grid[top:top + bh, left:left + bw] = True
                covered = int(grid.sum())

            flat = grid.reshape(-1)
            masked = np.flatnonzero(flat)
            if masked.size > k:
                # Trim the overshoot at random so the budget is exact.
                drop = rng.choice(masked, size=masked.size - k, replace=False)
                flat[drop] = False
            elif masked.size < k:
                # The rejection loop can stall on a nearly full grid; top up from
                # whatever is left. Rare, and only for large r(t).
                free = np.flatnonzero(~flat)
                add = rng.choice(free, size=k - masked.size, replace=False)
                flat[add] = True
            out[b] = flat.astype(np.float32)

        return torch.from_numpy(out).to(device=scores.device, dtype=scores.dtype)


@register_mask_generator("segment_random")
class SegmentRandomMask(MaskGenerator):
    """Random WHOLE-segment masking: the shape control for SegPool.

    Masks whole SAM 2 regions (the same cached label maps SegPool reads) in a
    random order, with no predictor and no loss signal, until exactly k patches
    are masked. It answers whether SegPool's gains come from LEARNED object-level
    selection or merely from hiding segment-shaped, contiguous regions.

    A patch belongs to the region covering most of its pixels. Regions are drawn
    in a uniformly random order and every patch of a drawn region is masked; the
    region that crosses the budget is trimmed at random, so at most one region is
    partially masked and the budget is exact, as for every other source.

    Without label maps (evaluation passes carry none, see models/mae.py) it falls
    back to uniform random masking.
    """

    is_learned = False
    requires_segmentation = True
    #: the cached SAM 2 label maps (data.segmentation_cache), as for segpool
    segmenter = "sam2"

    def score(self, tokens: torch.Tensor, ctx: dict) -> torch.Tensor:
        return torch.rand(tokens.shape[:2], device=tokens.device, dtype=torch.float32)

    def segment_batch(self, images: torch.Tensor) -> torch.Tensor:
        raise ValueError("segment_random needs precomputed SAM 2 label maps: set "
                         "data.segmentation_cache=auto")

    def select(self, scores: torch.Tensor, k: int, ctx: dict) -> torch.Tensor:
        labels = ctx.get("seg_labels")
        if labels is None:
            return _exact_topk(scores, k, gumbel=False)
        h, w = self.grid_size
        batch, height, width = labels.shape
        ph, pw = height // h, width // w
        patches = (labels[:, :h * ph, :w * pw].reshape(batch, h, ph, w, pw)
                   .permute(0, 1, 3, 2, 4).reshape(batch, h * w, ph * pw)).long()
        majority = torch.mode(patches, dim=-1).values.cpu().numpy()      # (B, N)
        rng = np.random.default_rng(torch.randint(0, 2 ** 31 - 1, (1,)).item())
        out = np.zeros((batch, h * w), dtype=np.float32)
        for b in range(batch):
            regions = np.unique(majority[b])
            rng.shuffle(regions)
            chosen = 0
            for region in regions:
                members = np.flatnonzero(majority[b] == region)
                room = k - chosen
                if members.size > room:
                    members = rng.choice(members, size=room, replace=False)
                out[b, members] = 1.0
                chosen += members.size
                if chosen == k:
                    break
        return torch.from_numpy(out).to(device=scores.device, dtype=scores.dtype)
