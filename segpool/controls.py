"""Shape controls: plain MAE (--no_learning_loss) with the random mask replaced by a non-learned one.

  block           BEiT-style rectangles, trimmed to exactly k patches
  segment_random  random whole SAM 2 regions until k patches are hidden (the last region is trimmed)

They test whether SegPool's gain comes merely from hiding contiguous, object-shaped areas.
"""
import numpy as np
import torch

CONTROLS = ("block", "segment_random")


def _numpy_rng():
    """A numpy generator seeded from torch's CPU stream, so masks follow the run's seed."""
    return np.random.default_rng(torch.randint(0, 2 ** 31 - 1, (1,)).item())


def block_masks(batch: int, k: int, grid: int, min_block: int = 4, max_aspect: float = 3.0,
                max_attempts: int = 64) -> np.ndarray:
    """(B, L) bool. Rectangles of random area and aspect ratio are added until at least k patches
    are covered; the excess is then dropped at random, so the budget is exact."""
    rng = _numpy_rng()
    log_aspect = (np.log(1.0 / max_aspect), np.log(max_aspect))
    out = np.zeros((batch, grid * grid), dtype=bool)
    for b in range(batch):
        cover = np.zeros((grid, grid), dtype=bool)
        covered = 0
        for _ in range(max_attempts):
            if covered >= k:
                break
            area = rng.integers(min_block, max(min_block + 1, k - covered + 1))
            aspect = np.exp(rng.uniform(*log_aspect))
            bh = int(round(np.sqrt(area * aspect)))
            bw = int(round(np.sqrt(area / aspect)))
            bh, bw = max(1, min(bh, grid)), max(1, min(bw, grid))
            top = rng.integers(0, grid - bh + 1)
            left = rng.integers(0, grid - bw + 1)
            if cover[top:top + bh, left:left + bw].all():
                continue
            cover[top:top + bh, left:left + bw] = True
            covered = int(cover.sum())

        flat = cover.reshape(-1)
        masked = np.flatnonzero(flat)
        if masked.size > k:
            flat[rng.choice(masked, size=masked.size - k, replace=False)] = False
        elif masked.size < k:        # the loop can stall on a nearly full grid
            flat[rng.choice(np.flatnonzero(~flat), size=k - masked.size, replace=False)] = True
        out[b] = flat
    return out


def region_masks(labels: torch.Tensor, k: int, grid: int) -> np.ndarray:
    """(B, L) bool. Whole regions in random order until k patches are hidden. A patch belongs to
    the region that covers most of its pixels."""
    batch, height, width = labels.shape
    ph, pw = height // grid, width // grid
    patches = (labels[:, :grid * ph, :grid * pw].reshape(batch, grid, ph, grid, pw)
               .permute(0, 1, 3, 2, 4).reshape(batch, grid * grid, ph * pw)).long()
    majority = torch.mode(patches, dim=-1).values.cpu().numpy()      # (B, L)
    rng = _numpy_rng()
    out = np.zeros((batch, grid * grid), dtype=bool)
    for b in range(batch):
        regions = np.unique(majority[b])
        rng.shuffle(regions)
        chosen = 0
        for region in regions:
            members = np.flatnonzero(majority[b] == region)
            room = k - chosen
            if members.size > room:
                members = rng.choice(members, size=room, replace=False)
            out[b, members] = True
            chosen += members.size
            if chosen == k:
                break
    return out


class ControlMasks:
    """(B, L) bool, True = masked, exactly int(mask_ratio * L) per row."""

    def __init__(self, source: str, token_size: int, mask_ratio: float):
        assert source in CONTROLS, source
        self.source = source
        self.grid = token_size
        self.k = int(mask_ratio * token_size * token_size)

    @torch.no_grad()
    def __call__(self, batch_size: int, device, labels=None) -> torch.Tensor:
        # Unused, but the paper's runs drew these scores on the training device; keeping the draw
        # keeps the random stream, and so the runs, the same.
        torch.rand((batch_size, self.grid ** 2), device=device, dtype=torch.float32)
        if self.source == "block":
            mask = block_masks(batch_size, self.k, self.grid)
        else:
            assert labels is not None, "segment_random needs region maps"
            mask = region_masks(labels.to(device), self.k, self.grid)
        assert (mask.sum(1) == self.k).all(), "control mask broke the budget"
        return torch.from_numpy(mask).to(device)
