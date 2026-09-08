"""The score scale must stay bounded under training.

Top-k depends only on the RANKING, so the overall magnitude of the scores is a
direction no term in the loss opposes. Left free it runs away: across three
200-epoch STL-10 runs the scores grew from ~0.1 to ~1.4e6.

That is not harmless. The straight-through surrogate's gradient with respect to
the raw scores carries a 1/std factor, so as the scale grows the RELATIVE step on
the ranking shrinks as 1/std^2 and the policy freezes -- all three runs reached
epoch-overlap IoU 1.0000 while the loss, the ratio, the entropy and the active
surrogate fraction all looked healthy. Making the surrogate scale-invariant
(tests/test_surrogate_saturation.py) fixed saturation but not this.
"""

from __future__ import annotations

import unittest

import torch

from models.masking import apply_mask, build_mask_generator
from models.masking.schedule import Schedule

NUM_PATCHES, GRID, EMBED_DIM = 196, (14, 14), 64


def generator(**extra):
    return build_mask_generator(
        "unet", num_patches=NUM_PATCHES, embed_dim=EMBED_DIM, grid_size=GRID,
        ratio_schedule=Schedule.constant(0.75, 10), **extra,
    )


def train_briefly(normalize: bool, steps: int = 300):
    """Returns (initial, final) norm of the scorer's output-head weights.

    The WEIGHT NORM, not the score standard deviation. A scorer that is learning
    legitimately becomes more discriminative, so its raw score spread grows for
    good reasons; what distinguishes runaway is the parameters themselves
    inflating in a direction the loss is indifferent to.
    """
    torch.manual_seed(0)
    gen = generator(normalize_scores=normalize)
    gen.train()
    optimizer = torch.optim.AdamW(gen.parameters(), lr=1.5e-4,
                                  weight_decay=0.05, betas=(0.9, 0.95))
    mask_token = torch.zeros(1, 1, EMBED_DIM, requires_grad=True)

    start = float(gen.head[-1].weight.norm())
    for _ in range(steps):
        tokens = torch.randn(8, NUM_PATCHES, EMBED_DIM)
        out = gen(tokens, 0, {})
        loss = apply_mask(tokens, out.mask_value, mask_token).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return start, float(gen.head[-1].weight.norm())


class TestScoreScaleStaysBounded(unittest.TestCase):
    def test_normalised_head_weights_stay_put(self):
        start, end = train_briefly(normalize=True)
        self.assertLess(end / start, 1.3,
                        f"head weights grew {end / start:.2f}x under normalisation; "
                        f"the runaway direction is not being removed")

    def test_unnormalised_head_weights_run_away(self):
        """Asserts the failure still exists when the fix is switched off, so the
        test cannot pass for the wrong reason. Measured over 300 steps; the real
        runs took 78,000 and reached a score scale of 1.4e6."""
        start, end = train_briefly(normalize=False)
        self.assertGreater(end / start, 2.0)

    def test_normalisation_makes_the_difference(self):
        _, normalised = train_briefly(normalize=True)
        _, raw = train_briefly(normalize=False)
        self.assertGreater(raw / normalised, 2.0)

    def test_normalisation_leaves_the_selection_unchanged(self):
        """Standardising is affine and monotonic, so every mask and every
        realized ratio is identical with it on or off."""
        torch.manual_seed(0)
        tokens = torch.randn(4, NUM_PATCHES, EMBED_DIM)
        masks = []
        for normalize in (True, False):
            torch.manual_seed(0)
            gen = generator(normalize_scores=normalize)
            gen.eval()
            masks.append(gen(tokens, 0, {}).is_masked)
        self.assertTrue(torch.equal(masks[0], masks[1]))

    def test_output_scale_is_invariant_to_the_head_magnitude(self):
        torch.manual_seed(0)
        tokens = torch.randn(4, NUM_PATCHES, EMBED_DIM)
        spreads = []
        for factor in (1.0, 1e3, 1e6):
            torch.manual_seed(0)
            gen = generator()
            with torch.no_grad():
                gen.head[-1].weight.mul_(factor)
                gen.head[-1].bias.mul_(factor)
            gen.eval()
            spreads.append(float(gen(tokens, 0, {}).scores.std()))
        for value in spreads[1:]:
            self.assertAlmostEqual(value, spreads[0], places=3)

    def test_on_by_default(self):
        self.assertTrue(generator().normalize_scores)


if __name__ == "__main__":
    unittest.main()
