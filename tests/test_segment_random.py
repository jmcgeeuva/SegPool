"""segment_random: random WHOLE-segment masking, the shape control for SegPool.

Pins the three properties the comparison relies on: the budget is exact, every
region is either fully masked, fully visible, or (at most one of them) trimmed,
and without label maps it degrades to plain random masking instead of failing.
"""
from __future__ import annotations

import unittest

import numpy as np
import torch

from models.masking import build_mask_generator
from models.masking.schedule import Schedule

GRID, PATCH = (6, 6), 4
N = GRID[0] * GRID[1]


def generator(ratio=0.75):
    g = build_mask_generator("segment_random", num_patches=N, embed_dim=8, grid_size=GRID,
                             ratio_schedule=Schedule.constant(ratio, 10))
    return g.train()


def labels_from_patch_regions(region_of_patch: np.ndarray) -> torch.Tensor:
    """(B, N) region id per patch -> (B, H, W) pixel label map (every pixel of a patch in its region)."""
    b = region_of_patch.shape[0]
    grid = torch.as_tensor(region_of_patch).reshape(b, *GRID)
    return grid.repeat_interleave(PATCH, 1).repeat_interleave(PATCH, 2)


class TestSegmentRandom(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        self.regions = rng.integers(0, 7, size=(5, N))          # 7 random regions per image
        self.labels = labels_from_patch_regions(self.regions)

    def run_mask(self, g, labels):
        tokens = torch.randn(len(self.regions), N, 8)
        out = g(tokens, epoch=0, ctx={"seg_labels": labels} if labels is not None else {})
        return out.is_masked.bool().numpy()

    def test_budget_is_exact(self):
        g = generator(0.75)
        m = self.run_mask(g, self.labels)
        self.assertTrue((m.sum(1) == int(0.75 * N)).all(), m.sum(1))

    def test_regions_are_whole_except_at_most_one(self):
        m = self.run_mask(generator(0.75), self.labels)
        for b in range(len(m)):
            partial = 0
            for r in np.unique(self.regions[b]):
                share = m[b, self.regions[b] == r].mean()
                if 0.0 < share < 1.0:
                    partial += 1
            self.assertLessEqual(partial, 1, f"image {b}: {partial} partially masked regions")

    def test_majority_region_decides_a_boundary_patch(self):
        """A patch split 12/4 pixels between two regions belongs to the 12-pixel one."""
        region = np.zeros((1, N), dtype=np.int64); region[0, N // 2:] = 1
        labels = labels_from_patch_regions(region)
        labels[0, 0, :] = 1                                      # 4 of patch 0's 16 pixels -> region 1
        g = generator(0.5)
        for _ in range(20):
            m = g(torch.randn(1, N, 8), epoch=0, ctx={"seg_labels": labels}).is_masked.bool().numpy()[0]
            self.assertTrue(m[: N // 2].all() != m[N // 2:].all() or m.sum() == N // 2)
            self.assertEqual(int(m[: N // 2].sum()) in (0, N // 2), True)

    def test_no_labels_falls_back_to_random(self):
        m = self.run_mask(generator(0.75), None)
        self.assertTrue((m.sum(1) == int(0.75 * N)).all())

    def test_different_draws_differ(self):
        g = generator(0.5)
        a, b = self.run_mask(g, self.labels), self.run_mask(g, self.labels)
        self.assertFalse((a == b).all())


if __name__ == "__main__":
    unittest.main()
