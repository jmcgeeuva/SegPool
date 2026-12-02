"""The masks figure shows what the model predicted, and nothing it did not.

Under norm_pix_loss the decoder never predicts a patch's mean or std. Drawing its
output with the TARGET's statistics leaked every hidden patch's true colour and
contrast into the figure; these pin that the prediction panel cannot see them.
"""

from __future__ import annotations

import unittest

import matplotlib.pyplot as plt
import numpy as np
import torch

from engine.visualize import mask_figure, segpool_figure
from models.patchify import patchify

P, GRID = 16, (2, 2)                     # 32x32 images, 4 patches


class TestMaskFigure(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(0)
        self.images = torch.randn(2, 3, 32, 32)
        patches = patchify(self.images, P)
        self.mean = patches.mean(-1, keepdim=True)
        self.std = patches.std(-1, keepdim=True, unbiased=False) + 1e-3
        self.pred = torch.randn(2, 4, P * P * 3)
        self.mask = torch.tensor([[1., 1., 0., 1.], [0., 1., 1., 1.]])

    @staticmethod
    def panel(fig, col, row, columns=5):
        return np.asarray(fig.axes[row * columns + col].images[0].get_array())

    def test_prediction_panel_ignores_the_target_statistics(self):
        """Changing the target's mean and std changes the target panel and
        nothing in the prediction panel."""
        a = mask_figure(self.images, self.mask, self.pred, P, GRID, self.mean, self.std)
        b = mask_figure(self.images, self.mask, self.pred, P, GRID, self.mean + 5, self.std * 3)
        for row in range(2):
            np.testing.assert_array_equal(self.panel(a, 4, row), self.panel(b, 4, row))
            self.assertFalse(np.array_equal(self.panel(a, 3, row), self.panel(b, 3, row)))
        plt.close(a); plt.close(b)

    def test_captions_score_against_predicting_nothing(self):
        target = (patchify(self.images, P) - self.mean) / self.std
        perfect = mask_figure(self.images, self.mask, target, P, GRID, self.mean, self.std)
        self.assertTrue(perfect.axes[4].get_xlabel().startswith("L1 0.000"))
        nothing = mask_figure(self.images, self.mask, torch.zeros_like(target), P, GRID,
                              self.mean, self.std)
        l1, reference = [float(s.strip("()")) for s in
                         nothing.axes[4].get_xlabel().split()[1::2]]
        self.assertAlmostEqual(l1, reference, places=3)      # zeros ARE doing nothing
        plt.close(perfect); plt.close(nothing)

    def test_plain_pixel_loss_draws_the_reconstruction(self):
        fig = mask_figure(self.images, self.mask, self.pred, P, GRID)
        self.assertEqual(len(fig.axes), 2 * 4)
        self.assertEqual(fig.axes[3].get_title(), "reconstruction")
        plt.close(fig)



class TestSegpoolFigure(unittest.TestCase):
    """The loss-profile figure, with and without a segmentation."""

    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.images = torch.randn(3, 3, 224, 224, generator=g)
        self.labels = torch.randint(0, 6, (3, 224, 224), generator=g)
        self.is_masked = torch.zeros(3, 196, dtype=torch.bool)
        for b in range(3):
            self.is_masked[b, torch.randperm(196, generator=g)[:147]] = True
        self.loss = torch.rand(3, 196, generator=g)
        self.target = torch.rand(3, 196, generator=g)
        self.valid = torch.ones(3, 196, dtype=torch.bool)

    @staticmethod
    def _panels(fig):
        """Image panels only -- colorbars are axes too."""
        return [ax for ax in fig.axes if ax.get_images() and ax.get_label() != "<colorbar>"]

    def test_segpool_draws_five_panels_per_row(self):
        fig = segpool_figure(self.images, self.labels, self.is_masked, self.loss,
                             self.target, self.valid, 16, 0.5, segmenter="sam2",
                             max_samples=3)
        self.assertEqual(len(self._panels(fig)), 15)
        self.assertIn("L_rec per patch", self._panels(fig)[3].get_title())
        plt.close(fig)

    def test_without_segmentation_draws_image_and_loss_only(self):
        """A random run's figure: no regions, no mask, no target G."""
        fig = segpool_figure(self.images, None, self.is_masked, self.loss, None, None,
                             16, max_samples=3)
        panels = self._panels(fig)
        self.assertEqual(len(panels), 6)
        titles = [ax.get_title() for ax in panels]
        self.assertTrue(all(t.startswith("image") for t in titles[0::2]))
        self.assertTrue(all("L_rec per patch" in t for t in titles[1::2]))
        self.assertFalse(any("regions" in t or "mask\n" in t or "target" in t for t in titles))
        plt.close(fig)

    def test_visible_patches_carry_no_loss_value(self):
        fig = segpool_figure(self.images, None, self.is_masked, self.loss, None, None,
                             16, max_samples=1)
        drawn = self._panels(fig)[1].get_images()[0].get_array()
        self.assertEqual(int(np.ma.getmaskarray(drawn).sum()), 196 - 147)
        plt.close(fig)

    def test_clip_quantile_caps_loss_and_target_scale_at_the_quantile(self):
        """One outlier must not paint every other cell black; default is unchanged."""
        loss = self.loss.clone()
        loss[0, self.is_masked[0].nonzero()[0, 0]] = 100.0
        measured = loss[self.is_masked].numpy()
        default = segpool_figure(self.images, self.labels, self.is_masked, loss,
                                 self.target, self.valid, 16, 0.5, max_samples=3)
        self.assertAlmostEqual(self._panels(default)[3].get_images()[0].get_clim()[1], 100.0)
        plt.close(default)

        fig = segpool_figure(self.images, self.labels, self.is_masked, loss,
                             self.target, self.valid, 16, 0.5, max_samples=3,
                             clip_quantile=0.99)
        cap = float(np.quantile(measured, 0.99))
        for col in (3, 4):                                   # L_rec and target G share it
            self.assertAlmostEqual(self._panels(fig)[col].get_images()[0].get_clim()[1], cap,
                                   places=5)
        self.assertIn("capped at p99", fig._suptitle.get_text())
        plt.close(fig)


if __name__ == "__main__":
    unittest.main()
