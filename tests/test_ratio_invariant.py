"""The invariant the whole study rests on.

The predecessor work was criticised because a learned arm and its random
baseline could have differed in the masking ratio, which alone might explain the
reported gap. The fix is structural -- one Schedule object, handed to every mask
source, enforced by shared code -- and this file is what turns that from a
promise into something checkable.

Run:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

import torch

from models.masking import MASK_GENERATORS, build_mask_generator
from models.masking.schedule import LearnedFraction, Schedule

NUM_PATCHES = 196
GRID = (14, 14)
EMBED_DIM = 64          # small: these tests are about counts, not capacity
EPOCHS = 12
EVAL_ONLY = {"permuted", "inverted"}


def make_generator(name: str, ratio: Schedule, fraction: LearnedFraction, **extra):
    kwargs = dict(num_patches=NUM_PATCHES, embed_dim=EMBED_DIM, grid_size=GRID,
                  ratio_schedule=ratio, learned_fraction=fraction, **extra)
    if name in EVAL_ONLY:
        kwargs["wrapped"] = "mlp"
    return build_mask_generator(name, **kwargs)


def make_ctx(generator, batch: int) -> dict:
    ctx = {}
    if getattr(generator, "requires_cls_attention", False):
        ctx["cls_attention"] = torch.rand(batch, NUM_PATCHES)
    return ctx


class TestRatioInvariant(unittest.TestCase):
    """Every mask source masks exactly r(t) * N patches, at every epoch."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.ratio = Schedule(start=0.9, final=0.4, warmup_epochs=3, total_epochs=EPOCHS)
        self.fraction = LearnedFraction.maskvlm_curriculum(EPOCHS, warmup_epochs=2)
        self.tokens = torch.randn(4, NUM_PATCHES, EMBED_DIM)

    def test_every_source_hits_the_exact_budget(self):
        for name in sorted(MASK_GENERATORS):
            generator = make_generator(name, self.ratio, self.fraction)
            generator.train(name not in EVAL_ONLY)
            for epoch in range(EPOCHS):
                expected = self.ratio.num_masked(epoch, NUM_PATCHES)
                out = generator(self.tokens, epoch, make_ctx(generator, 4))
                counts = out.is_masked.sum(dim=-1)
                with self.subTest(source=name, epoch=epoch):
                    self.assertTrue(
                        bool((counts == expected).all()),
                        f"{name} at epoch {epoch}: masked {counts.tolist()}, "
                        f"expected exactly {expected}",
                    )

    def test_all_sources_agree_with_each_other(self):
        """Not just 'each matches its own target' -- every source masks the same
        count as every other, which is the property a cross-arm comparison needs."""
        for epoch in range(EPOCHS):
            counts = {}
            for name in sorted(MASK_GENERATORS):
                generator = make_generator(name, self.ratio, self.fraction)
                generator.train(name not in EVAL_ONLY)
                out = generator(self.tokens, epoch, make_ctx(generator, 4))
                counts[name] = int(out.is_masked.sum(dim=-1)[0])
            self.assertEqual(len(set(counts.values())), 1,
                             f"epoch {epoch}: sources disagree on the budget: {counts}")

    def test_learned_fraction_cannot_change_the_ratio(self):
        """rho(t) redistributes the budget between the scorer and random fill; it
        must never change how many patches end up masked."""
        for rho in (0.0, 0.25, 0.5, 1.0):
            fraction = LearnedFraction.constant(rho, EPOCHS, name="learned_fraction")
            generator = make_generator("unet", self.ratio, fraction)
            generator.train()
            for epoch in range(EPOCHS):
                expected = self.ratio.num_masked(epoch, NUM_PATCHES)
                out = generator(self.tokens, epoch, {})
                with self.subTest(rho=rho, epoch=epoch):
                    self.assertTrue(bool((out.is_masked.sum(-1) == expected).all()))

    def test_schedule_object_is_shared_not_copied(self):
        """The model must hand every source THE schedule, not a copy of it.

        A copy would let the two drift apart under any future change that mutates
        schedule state, which is precisely the confound this design removes.
        """
        for name in sorted(MASK_GENERATORS):
            generator = make_generator(name, self.ratio, self.fraction)
            self.assertIs(generator.ratio_schedule, self.ratio, name)

    def test_eval_mode_also_respects_the_budget(self):
        """Gumbel noise is training-only; the budget must not depend on it."""
        for name in sorted(MASK_GENERATORS):
            generator = make_generator(name, self.ratio, self.fraction)
            generator.eval()
            expected = self.ratio.num_masked(5, NUM_PATCHES)
            out = generator(self.tokens, 5, make_ctx(generator, 4))
            self.assertTrue(bool((out.is_masked.sum(-1) == expected).all()), name)


class TestPenaltyEnforcementCanDrift(unittest.TestCase):
    """The counterpart: under `penalty` the ratio is NOT guaranteed.

    This is not a defect being tolerated -- it is the ablation that demonstrates
    what the topk constraint buys. A test that asserts the drift is possible
    guards against someone quietly making `penalty` exact and erasing the
    contrast the collapse figure depends on.
    """

    def test_penalty_ratio_is_not_pinned_to_the_target(self):
        torch.manual_seed(0)
        ratio = Schedule.constant(0.75, EPOCHS)
        generator = build_mask_generator(
            "unet", num_patches=NUM_PATCHES, embed_dim=EMBED_DIM, grid_size=GRID,
            ratio_schedule=ratio, enforcement="penalty",
        )
        generator.train()
        out = generator(torch.randn(8, NUM_PATCHES, EMBED_DIM), 0, {})
        counts = out.is_masked.sum(dim=-1)
        self.assertFalse(bool((counts == ratio.num_masked(0, NUM_PATCHES)).all()),
                         "penalty enforcement produced an exact budget; it must not, "
                         "or the topk-vs-penalty contrast has no content")
        self.assertGreater(float(out.aux_loss), 0.0)


if __name__ == "__main__":
    unittest.main()
