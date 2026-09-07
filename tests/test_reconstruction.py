"""The reporting path must return predictions to pixel space correctly.

These exist because a bug here is invisible in training -- the loss is computed
entirely in standardised space and was always correct -- but corrupts every
figure and every reconstruction number. It presented as flat blue and orange
colour casts in the mask visualisations at epoch 80 of a healthy run, which
looks exactly like a broken decoder.
"""

from __future__ import annotations

import unittest

import torch

from engine.eval import reconstruction_metrics, ssim
from models.mae import MaskedAutoencoder
from models.masking.schedule import LearnedFraction, Schedule
from models.patchify import patchify, unpatchify


def build(norm_pix_loss: bool = True, img_size: int = 64, patch: int = 16):
    return MaskedAutoencoder(
        mask_source="random",
        ratio_schedule=Schedule.constant(0.75, 10),
        learned_fraction=LearnedFraction.default(10),
        model_name="vit_tiny_patch16_224", img_size=img_size, patch_size=patch,
        decoder_dim=64, decoder_depth=1, decoder_heads=4,
        norm_pix_loss=norm_pix_loss,
    )


class TestPixelSpaceRoundTrip(unittest.TestCase):
    def test_standardisation_inverts_exactly(self):
        """to_pixel_space(build_target(x)) must recover patchify(x).

        The direct statement of the bug: the statistics needed to invert the
        standardisation cannot be taken from the standardised target, because
        its per-patch mean is 0 and its std is 1 by construction.
        """
        model = build(norm_pix_loss=True)
        images = torch.rand(2, 3, 64, 64) * 2 - 1
        target, mean, std = model.build_target(images)
        recovered = model.to_pixel_space(target, mean, std)
        self.assertTrue(torch.allclose(recovered, patchify(images, 16), atol=1e-4))

    def test_statistics_are_not_recoverable_from_the_target(self):
        """Guards the reason the fix is shaped the way it is."""
        model = build(norm_pix_loss=True)
        target, _, _ = model.build_target(torch.rand(2, 3, 64, 64))
        self.assertLess(float(target.mean(-1).abs().max()), 1e-5)
        self.assertAlmostEqual(float(target.std(-1, unbiased=False).mean()), 1.0, places=3)

    def test_no_op_when_norm_pix_loss_is_off(self):
        model = build(norm_pix_loss=False)
        images = torch.rand(2, 3, 64, 64)
        target, mean, std = model.build_target(images)
        self.assertIsNone(mean)
        self.assertTrue(torch.allclose(model.to_pixel_space(target, mean, std), target))

    def test_forward_carries_the_statistics(self):
        model = build(norm_pix_loss=True)
        out = model(torch.rand(2, 3, 64, 64), epoch=0)
        self.assertIsNotNone(out["patch_mean"])
        self.assertIsNotNone(out["patch_std"])
        self.assertEqual(out["patch_mean"].shape, (2, model.num_patches, 1))


class TestPerfectPredictionScoresPerfectly(unittest.TestCase):
    """A prediction equal to the target must render as the original image and
    score as a perfect reconstruction. Under the old code the rendered image was
    a colour cast even in this case, because the inversion never happened."""

    def test_perfect_prediction_renders_the_original_image(self):
        model = build(norm_pix_loss=True)
        images = torch.rand(2, 3, 64, 64) * 2 - 1
        target, mean, std = model.build_target(images)
        rendered = unpatchify(model.to_pixel_space(target, mean, std), 16, model.grid_size)
        self.assertTrue(torch.allclose(rendered, images, atol=1e-4))

    def test_perfect_prediction_gives_very_high_psnr_and_unit_ssim(self):
        class PerfectModel(torch.nn.Module):
            """Wraps the real model and substitutes the target as the prediction."""

            def __init__(self, inner):
                super().__init__()
                self.inner = inner
                for name in ("patch_size", "grid_size", "norm_pix_loss", "to_pixel_space"):
                    setattr(self, name, getattr(inner, name))

            def forward(self, images, epoch=0):
                out = self.inner(images, epoch=epoch)
                out["pred"] = out["target"].clone()
                return out

        model = PerfectModel(build(norm_pix_loss=True))
        loader = [(torch.rand(2, 3, 64, 64), torch.zeros(2, dtype=torch.long))]
        result = reconstruction_metrics(model, loader, torch.device("cpu"))
        self.assertGreater(result["recon/psnr_masked"], 60.0)
        self.assertGreater(result["recon/ssim"], 0.99)
        self.assertLess(result["recon/mse_masked"], 1e-6)

    def test_ssim_of_identical_images_is_one(self):
        x = torch.rand(2, 3, 64, 64)
        self.assertAlmostEqual(float(ssim(x, x).mean()), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
