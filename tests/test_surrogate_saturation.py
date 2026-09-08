"""The straight-through surrogate must not expire as the scores grow.

Top-k depends only on the RANKING of the scores, so nothing in the
reconstruction loss constrains their magnitude. Left unchecked they grow without
bound: on this project's first full STL-10 run they went from 0.07 at epoch 0 to
2.2e5 at epoch 199, a factor of three million.

That is harmless for the selection and fatal for the gradient. A sigmoid
surrogate measured in RAW units saturates, and by epoch 49 of 200 only the single
patch sitting exactly at the top-k threshold still had a non-zero derivative --
99.5% of patches contributed nothing. The policy froze (overlap IoU reached
1.0000) while the loss, the realized ratio and the mask entropy all looked
perfectly healthy, which is why nothing caught it.

The fix measures the gap in units of the score spread, making the surrogate as
scale-invariant as the selection it approximates.
"""

from __future__ import annotations

import unittest

import torch

from models.masking import build_mask_generator
from models.masking.schedule import Schedule

NUM_PATCHES, GRID, EMBED_DIM = 196, (14, 14), 64


def generator(**extra):
    return build_mask_generator(
        "unet", num_patches=NUM_PATCHES, embed_dim=EMBED_DIM, grid_size=GRID,
        ratio_schedule=Schedule.constant(0.75, 10), **extra,
    )


def inflate(gen, factor: float):
    """Scale the scorer's output head, as unconstrained training does over time."""
    with torch.no_grad():
        gen.head[-1].weight.mul_(factor)
        gen.head[-1].bias.mul_(factor)
    return gen


class TestSurrogateSurvivesScoreGrowth(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.tokens = torch.randn(4, NUM_PATCHES, EMBED_DIM)

    def test_active_fraction_is_scale_invariant(self):
        """The regression test proper: the observed run reached |score| ~ 2e5."""
        for factor in (1.0, 1e2, 1e4, 1e6):
            gen = inflate(generator(), factor)
            gen.train()
            out = gen(self.tokens, 0, {})
            with self.subTest(factor=factor):
                self.assertGreater(
                    out.surrogate_active, 0.9,
                    f"surrogate saturated at score scale {factor:g}; the policy "
                    f"would stop learning while every other metric looked healthy")

    def test_gradient_still_reaches_the_scorer_at_huge_scores(self):
        gen = inflate(generator(), 1e5)
        gen.train()
        from models.masking import apply_mask
        out = gen(self.tokens, 0, {})
        apply_mask(self.tokens, out.mask_value,
                   torch.zeros(1, 1, EMBED_DIM)).pow(2).mean().backward()
        grad = gen.head[-1].weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_legacy_sigmoid_estimator_still_saturates(self):
        """`ste='sigmoid'` reproduces the predecessor's estimator and is NOT
        protected. Asserted so the difference stays visible rather than being
        quietly assumed fixed everywhere."""
        gen = inflate(generator(ste="sigmoid", normalize_scores=False), 1e5)
        gen.train()
        self.assertLess(gen(self.tokens, 0, {}).surrogate_active, 0.05)

    def test_score_normalisation_also_protects_the_legacy_estimator(self):
        """With the scale pinned, even the raw-unit sigmoid stays in range --
        the two fixes are independent and compose."""
        gen = inflate(generator(ste="sigmoid", normalize_scores=True), 1e5)
        gen.train()
        self.assertGreater(gen(self.tokens, 0, {}).surrogate_active, 0.9)

    def test_selection_is_unaffected_by_the_rescaling(self):
        """The surrogate change must not alter which patches are chosen."""
        torch.manual_seed(0)
        gen = generator()
        gen.eval()
        first = gen(self.tokens, 0, {})
        inflate(gen, 1000.0)
        second = gen(self.tokens, 0, {})
        self.assertTrue(torch.equal(first.is_masked, second.is_masked),
                        "top-k should depend only on the ranking, which scaling "
                        "the head preserves")


class TestSaturationIsDetected(unittest.TestCase):
    def test_collapse_detector_fires_on_a_saturated_surrogate(self):
        from engine.diagnostics import MaskDiagnostics
        torch.manual_seed(0)
        gen = inflate(generator(ste="sigmoid", normalize_scores=False), 1e5)
        gen.train()
        diagnostics = MaskDiagnostics(NUM_PATCHES, torch.device("cpu"))
        tokens = torch.randn(4, NUM_PATCHES, EMBED_DIM)
        for _ in range(4):
            diagnostics.update(gen(tokens, 0, {}))
        summary = diagnostics.summary()
        summary.pop("_frequency_map")
        warnings = diagnostics.check_collapse(summary)
        self.assertTrue(any("surrogate" in w for w in warnings),
                        f"detector missed a saturated surrogate: {warnings}")


if __name__ == "__main__":
    unittest.main()
