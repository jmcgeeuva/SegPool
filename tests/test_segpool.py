"""segpool: a learned mask supervised by segmentation-pooled reconstruction loss.

Three properties carry the method, and each is asserted directly:

  1. The target IS column 5 of the sam_preview figure -- the loss merged with
     the segmentation and average-pooled to patches -- not an approximation.
  2. Only masked patches carry a measurement, and a visible patch inherits the
     difficulty of the region it shares with masked ones.
  3. The two losses train disjoint parameters: the reconstruction loss never
     reaches f_theta, and the mask loss never reaches the autoencoder.
  4. `shrinkage` blends each measured patch's own loss back in, so patches are
     ranked inside their region too; 1 is property 1, 0 is the raw loss.
"""

from __future__ import annotations

import unittest

import numpy as np
import torch

from models.mae import MaskedAutoencoder
from models.masking import MASK_GENERATORS
from models.masking.schedule import LearnedFraction, Schedule
from models.masking.segpool import pooled_loss_ground_truth

P = 4          # patch size for the pure-function tests
G = 3          # 3x3 grid -> 12x12 pixels


def column5_reference(loss: np.ndarray, labels: np.ndarray, patch: int) -> np.ndarray:
    """The figure's original numpy computation, kept as the oracle."""
    grid = labels.shape[0] // patch
    pixel_loss = np.kron(loss.reshape(grid, grid), np.ones((patch, patch)))
    region_map = np.zeros_like(pixel_loss)
    for r in np.unique(labels):
        region_map[labels == r] = pixel_loss[labels == r].mean()
    return region_map.reshape(grid, patch, grid, patch).mean(axis=(1, 3)).reshape(-1)


class TestGroundTruth(unittest.TestCase):

    def test_equals_figure_column_5(self):
        """With every patch measured, the target is exactly the figure's panel."""
        rng = np.random.default_rng(0)
        for _ in range(5):
            loss = rng.random(G * G).astype(np.float32) * 10
            labels = rng.integers(0, 6, size=(G * P, G * P))
            target, valid = pooled_loss_ground_truth(
                torch.as_tensor(loss)[None], torch.as_tensor(labels)[None], None, P)
            np.testing.assert_allclose(target[0].numpy(),
                                       column5_reference(loss, labels, P), rtol=1e-5)
            self.assertTrue(valid.all())

    def test_region_without_a_masked_patch_is_ignored(self):
        """A region lying only on visible patches has no mean and feeds nothing."""
        loss = torch.arange(G * G, dtype=torch.float32)[None]
        labels = torch.zeros(1, G * P, G * P, dtype=torch.long)
        labels[0, :P, :P] = 1                           # region 1 = patch 0 exactly
        valid = torch.ones(1, G * G, dtype=torch.bool)
        valid[0, 0] = False                             # ... and patch 0 is visible
        target, target_valid = pooled_loss_ground_truth(loss, labels, valid, P)
        self.assertFalse(bool(target_valid[0, 0]))
        # Region 0 averages patches 1..8 only -- patch 0's loss is not in it.
        self.assertAlmostEqual(float(target[0, 1]), float(loss[0, 1:].mean()), places=5)

    def test_visible_patch_inherits_its_regions_difficulty(self):
        """The property that goes beyond HPM: supervision reaches unmasked patches."""
        loss = torch.zeros(1, G * G)
        loss[0, 1] = 7.0                                # patch 1 is masked and hard
        labels = torch.arange(G * G).reshape(G, G).repeat_interleave(P, 0) \
                      .repeat_interleave(P, 1)[None].clone()
        labels[labels == 0] = 1                         # patches 0 and 1 share a region
        valid = torch.zeros(1, G * G, dtype=torch.bool)
        valid[0, 1] = True                              # only patch 1 was masked
        target, target_valid = pooled_loss_ground_truth(loss, labels, valid, P)
        self.assertTrue(bool(target_valid[0, 0]))       # visible, yet defined
        self.assertAlmostEqual(float(target[0, 0]), 7.0, places=5)
        self.assertFalse(bool(target_valid[0, 2]))      # its own region, unmasked

    def test_boundary_patch_is_the_area_weighted_blend(self):
        loss = torch.tensor([[2.0, 6.0, 0, 0, 0, 0, 0, 0, 0]])
        labels = torch.full((1, G * P, G * P), 9, dtype=torch.long)
        labels[0, :P, :P] = 0                           # region 0 = patch 0
        labels[0, :P, P:2 * P] = 1                      # region 1 = patch 1
        labels[0, :P, P - 1] = 1                        # ... plus one column of patch 0
        target, _ = pooled_loss_ground_truth(loss, labels, None, P)
        mean0 = 2.0                                     # only patch-0 pixels
        mean1 = (2.0 * P + 6.0 * P * P) / (P + P * P)   # patch-0 column + patch 1
        expected = ((P - 1) * mean0 + 1 * mean1) / P    # patch 0: 3 columns vs 1
        self.assertAlmostEqual(float(target[0, 0]), expected, places=4)


class TestShrinkage(unittest.TestCase):
    """target_i = shrinkage * G_i + (1 - shrinkage) * loss_i, measured patches only."""

    @staticmethod
    def one_region_per_row():
        """3 regions, one per patch row -- patches 0-2, 3-5, 6-8."""
        return torch.arange(G).repeat_interleave(P)[:, None].expand(G * P, G * P)[None].clone()

    def test_one_is_the_pooled_target(self):
        rng = np.random.default_rng(1)
        loss = rng.random(G * G).astype(np.float32) * 10
        labels = rng.integers(0, 6, size=(G * P, G * P))
        target, _ = pooled_loss_ground_truth(
            torch.as_tensor(loss)[None], torch.as_tensor(labels)[None], None, P,
            shrinkage=1.0)
        np.testing.assert_allclose(target[0].numpy(),
                                   column5_reference(loss, labels, P), rtol=1e-5)

    def test_zero_with_every_patch_measured_is_the_raw_loss(self):
        rng = np.random.default_rng(2)
        loss = torch.as_tensor(rng.random(G * G).astype(np.float32) * 10)[None]
        labels = torch.as_tensor(rng.integers(0, 6, size=(G * P, G * P)))[None]
        target, valid = pooled_loss_ground_truth(loss, labels, None, P, shrinkage=0.0)
        torch.testing.assert_close(target, loss)
        self.assertTrue(valid.all())

    def test_visible_patch_keeps_its_regions_mean(self):
        """At shrinkage 0 a masked patch has its own loss, but a visible one has
        none to blend in, so it still inherits the region's mean."""
        loss = torch.tensor([[1.0, 5.0, 0, 0, 0, 0, 0, 0, 0]])
        valid = torch.zeros(1, G * G, dtype=torch.bool)
        valid[0, :2] = True                             # row 0: patches 0, 1 masked, 2 visible
        target, target_valid = pooled_loss_ground_truth(
            loss, self.one_region_per_row(), valid, P, shrinkage=0.0)
        self.assertAlmostEqual(float(target[0, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(target[0, 1]), 5.0, places=5)
        self.assertAlmostEqual(float(target[0, 2]), 3.0, places=5)   # region mean
        self.assertTrue(bool(target_valid[0, 2]))
        self.assertFalse(target_valid[0, 3:].any())     # rows 1, 2: nothing masked

    def test_intermediate_keeps_the_order_inside_a_region(self):
        loss = torch.tensor([[1.0, 5.0, 3.0, 0, 0, 0, 0, 0, 0]])
        valid = torch.zeros(1, G * G, dtype=torch.bool)
        valid[0, :3] = True                             # all of row 0 masked, mean 3
        labels = self.one_region_per_row()
        flat, _ = pooled_loss_ground_truth(loss, labels, valid, P, shrinkage=1.0)
        self.assertTrue(torch.allclose(flat[0, :3], torch.full((3,), 3.0)))   # a tie
        target, _ = pooled_loss_ground_truth(loss, labels, valid, P, shrinkage=0.3)
        torch.testing.assert_close(target[0, :3], 0.3 * 3.0 + 0.7 * loss[0, :3])
        self.assertEqual(target[0, :3].argsort().tolist(), [0, 2, 1])

    def test_out_of_range_is_rejected(self):
        loss = torch.zeros(1, G * G)
        labels = torch.zeros(1, G * P, G * P, dtype=torch.long)
        with self.assertRaises(ValueError):
            pooled_loss_ground_truth(loss, labels, None, P, shrinkage=1.5)
        with self.assertRaises(ValueError):
            build(1.0, shrinkage=-0.1)


def build(aux_weight: float, shrinkage: float = 1.0):
    torch.manual_seed(0)
    return MaskedAutoencoder(
        mask_source="segpool",
        mask_kwargs={"aux_weight": aux_weight, "slic_region_patches": 1.0,
                     "shrinkage": shrinkage},
        ratio_schedule=Schedule.constant(0.75, 10),
        learned_fraction=LearnedFraction.default(10),
        model_name="vit_tiny_patch16_224", img_size=64, patch_size=16,
        decoder_dim=64, decoder_depth=1, decoder_heads=4,
    )


class TestTrainingSeparation(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(1)
        self.images = torch.randn(2, 3, 64, 64)

    def test_registered(self):
        self.assertIn("segpool", MASK_GENERATORS)

    def test_training_step_returns_what_the_epoch_figure_draws(self):
        """A training forward hands back its regions and the target G it trained
        against, and the figure draws five panels per image from them."""
        import matplotlib.pyplot as plt
        from engine.visualize import segpool_figure
        out = build(1.0).train()(self.images)
        labels, target = out["seg_labels"], out["segpool_target"]
        self.assertEqual(tuple(labels.shape), (2, 64, 64))
        self.assertEqual(tuple(target.shape), (2, 16))
        expected, _ = pooled_loss_ground_truth(
            out["recon_per_patch"], labels, out["mask_out"].is_masked, 16)
        torch.testing.assert_close(target, expected)
        figure = segpool_figure(self.images, labels, out["mask_out"].is_masked,
                                out["recon_per_patch"], target, out["segpool_target_valid"],
                                16, 1.0, segmenter="slic")
        self.assertEqual(len(figure.axes), 2 * 5 + 2 * 2)    # panels + 2 colourbars/row
        plt.close(figure)

    def test_other_sources_return_no_target(self):
        torch.manual_seed(0)
        model = MaskedAutoencoder(
            mask_source="random", ratio_schedule=Schedule.constant(0.75, 10),
            model_name="vit_tiny_patch16_224", img_size=64, patch_size=16,
            decoder_dim=64, decoder_depth=1, decoder_heads=4).train()
        out = model(self.images)
        self.assertIsNone(out["segpool_target"])
        self.assertIsNone(out["seg_labels"])

    def test_segmentation_is_a_partition(self):
        model = build(1.0).train()
        labels = model.mask_generator.segment_batch(self.images)
        self.assertEqual(tuple(labels.shape), (2, 64, 64))
        self.assertEqual(labels.dtype, torch.int64)
        for b in range(2):                              # contiguous ids from 0
            ids = labels[b].unique()
            self.assertEqual(ids.tolist(), list(range(len(ids))))

    def _grads(self, model):
        model.train()
        model(self.images)["loss"].backward()
        scorer = {n: p.grad for n, p in model.mask_generator.named_parameters()}
        rest = {n: p.grad for n, p in model.named_parameters()
                if not n.startswith("mask_generator.")}
        return scorer, rest

    def test_reconstruction_never_reaches_the_scorer(self):
        scorer, _ = self._grads(build(aux_weight=0.0))
        for name, grad in scorer.items():
            self.assertTrue(grad is None or float(grad.abs().sum()) == 0.0,
                            f"reconstruction loss reached f_theta via {name}")

    def test_mask_loss_trains_the_scorer(self):
        for shrinkage in (1.0, 0.5):
            scorer, _ = self._grads(build(aux_weight=1.0, shrinkage=shrinkage))
            total = sum(float(g.abs().sum()) for g in scorer.values() if g is not None)
            self.assertGreater(total, 0.0, f"no scorer gradient at shrinkage={shrinkage}")

    def test_mask_loss_never_reaches_the_autoencoder(self):
        """Encoder, decoder and mask token get identical gradients with or without
        the mask loss -- it contributes nothing to them."""
        _, with_mask_loss = self._grads(build(aux_weight=1.0))
        _, without = self._grads(build(aux_weight=0.0))
        for name, grad in with_mask_loss.items():
            if grad is None:
                continue
            self.assertTrue(torch.allclose(grad, without[name], atol=1e-6),
                            f"mask loss leaked into {name}")


if __name__ == "__main__":
    unittest.main()
