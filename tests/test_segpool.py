"""The SegPool target, its ranking loss and the control masks. Runs on a CPU in seconds."""
import unittest

import torch

from segpool.controls import ControlMasks
from segpool.loss import segpool_learning_loss
from segpool.target import pooled_loss_ground_truth

PATCH, GRID = 4, 2                       # an 8x8 image of 2x2 patches


def split_labels():
    """Left half of the image = region 0 (patches 0 and 2), right half = region 1 (1 and 3)."""
    labels = torch.zeros(1, 8, 8, dtype=torch.long)
    labels[:, :, 4:] = 1
    return labels


class TestTarget(unittest.TestCase):
    loss = torch.tensor([[1.0, 5.0, 3.0, 0.0]])
    masked = torch.tensor([[True, True, True, False]])

    def target(self, lam):
        return pooled_loss_ground_truth(self.loss, split_labels(), self.masked, PATCH, shrinkage=lam)

    def test_region_mean(self):
        target, valid = self.target(1.0)
        self.assertTrue(torch.allclose(target, torch.tensor([[2.0, 5.0, 2.0, 5.0]])))
        self.assertTrue(valid.all())

    def test_lambda_blends_masked_patches_only(self):
        self.assertTrue(torch.allclose(self.target(0.5)[0], torch.tensor([[1.5, 5.0, 2.5, 5.0]])))
        self.assertTrue(torch.allclose(self.target(0.0)[0], torch.tensor([[1.0, 5.0, 3.0, 5.0]])))

    def test_region_without_masked_pixels_has_no_target(self):
        masked = torch.tensor([[True, False, True, False]])
        _, valid = pooled_loss_ground_truth(self.loss, split_labels(), masked, PATCH)
        self.assertEqual(valid.tolist(), [[True, False, True, False]])

    def test_ranking_loss_prefers_the_right_order(self):
        # predictions are in decoder order: visible patches first (3), then masked (0, 1, 2)
        args = (self.masked, torch.tensor([[1.0, 5.0, 3.0]]), split_labels(), 0.0, PATCH)
        good = segpool_learning_loss(torch.tensor([[9.0, 1.0, 9.0, 3.0]]), *args)
        bad = segpool_learning_loss(torch.tensor([[-9.0, -1.0, -9.0, -3.0]]), *args)
        self.assertLess(good.item(), bad.item())


class TestControls(unittest.TestCase):
    def test_exact_budget(self):
        labels = torch.arange(16).repeat_interleave(56).reshape(1, 16, 56)[:, :, :1]
        labels = labels.repeat_interleave(14, 1).expand(4, 224, 224)       # 16 horizontal regions
        for source in ("block", "segment_random"):
            torch.manual_seed(0)
            mask = ControlMasks(source, 14, 0.75)(4, "cpu", labels=labels)
            self.assertEqual(mask.shape, (4, 196))
            self.assertTrue((mask.sum(1) == 147).all(), source)


if __name__ == "__main__":
    unittest.main()
