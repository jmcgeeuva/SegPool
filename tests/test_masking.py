"""Masking semantics: the substitution convention, hardness, and gradient flow.

The convention is the thing most likely to be silently inverted, and inverting
it would flip every result in the study while leaving the loss curves looking
entirely normal. So it is asserted directly rather than trusted to review.
"""

from __future__ import annotations

import unittest

import torch

from models.masking import apply_mask, build_mask_generator
from models.masking.schedule import Schedule

NUM_PATCHES, GRID, EMBED_DIM = 36, (6, 6), 32


def generator(name: str, **extra):
    return build_mask_generator(
        name, num_patches=NUM_PATCHES, embed_dim=EMBED_DIM, grid_size=GRID,
        ratio_schedule=Schedule.constant(0.5, 10), **extra,
    )


class TestSubstitutionConvention(unittest.TestCase):
    """z_tilde = z - m * (z - z_MASK):  m = 0 keeps, m = 1 replaces.

    The project's abstract states this backwards in prose; the equation is
    correct and the code follows the equation.
    """

    def test_zero_keeps_the_original_token(self):
        tokens = torch.randn(2, NUM_PATCHES, EMBED_DIM)
        mask_token = torch.full((1, 1, EMBED_DIM), 7.0)
        out = apply_mask(tokens, torch.zeros(2, NUM_PATCHES), mask_token)
        self.assertTrue(torch.allclose(out, tokens))

    def test_one_replaces_with_the_mask_token(self):
        tokens = torch.randn(2, NUM_PATCHES, EMBED_DIM)
        mask_token = torch.full((1, 1, EMBED_DIM), 7.0)
        out = apply_mask(tokens, torch.ones(2, NUM_PATCHES), mask_token)
        self.assertTrue(torch.allclose(out, mask_token.expand_as(out)))

    def test_masked_positions_only(self):
        torch.manual_seed(0)
        tokens = torch.randn(2, NUM_PATCHES, EMBED_DIM)
        mask_token = torch.zeros(1, 1, EMBED_DIM)
        is_masked = (torch.rand(2, NUM_PATCHES) > 0.5).float()
        out = apply_mask(tokens, is_masked, mask_token)
        kept = is_masked == 0
        self.assertTrue(torch.allclose(out[kept], tokens[kept]))
        self.assertTrue(torch.allclose(out[~kept], torch.zeros_like(out[~kept])))


class TestSubstitutionIsExact(unittest.TestCase):
    """A masked token must equal z_MASK BIT FOR BIT, in the precision training uses.

    `allclose` is not enough. Written as z - m * (z - z_MASK), the subtraction
    does not cancel in bf16 (7 fraction bits): every masked position kept a
    rounding residue of its original token -- ~1e-4 against |z| ~ 0.1, from
    which a linear read-out recovered R^2 = 0.34 of the token. Trained under
    bf16 autocast, the model learned to read it: an epoch-249 checkpoint
    reconstructed at L1 0.21 with the residue and 0.93 without, worse than
    predicting zeros. Every assertion here is exact equality for that reason.
    """

    def _tokens(self, dtype):
        torch.manual_seed(0)
        # Patch-embedding scale, with a spread of magnitudes so rounding bites.
        return (torch.randn(4, NUM_PATCHES, EMBED_DIM) * 0.1).to(dtype)

    def test_masked_positions_equal_the_mask_token_exactly_in_bf16(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                tokens = self._tokens(dtype)
                mask_token = torch.randn(1, 1, EMBED_DIM) * 0.02
                is_masked = (torch.rand(4, NUM_PATCHES) > 0.25).to(dtype)
                out = apply_mask(tokens, is_masked, mask_token)
                masked = is_masked.bool()
                self.assertTrue(torch.equal(out[masked],
                                            mask_token.to(dtype).expand_as(out)[masked]))
                self.assertTrue(torch.equal(out[~masked], tokens[~masked]))

    def test_exact_under_autocast_as_in_training(self):
        """The training path: fp32 parameters, bf16 activations from autocast."""
        embed = torch.nn.Linear(EMBED_DIM, EMBED_DIM)
        mask_token = torch.nn.Parameter(torch.randn(1, 1, EMBED_DIM) * 0.02)
        x = torch.randn(4, NUM_PATCHES, EMBED_DIM)
        is_masked = torch.rand(4, NUM_PATCHES) > 0.25
        with torch.autocast("cpu", dtype=torch.bfloat16):
            tokens = embed(x)
            out = apply_mask(tokens, is_masked.float(), mask_token)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(out[is_masked],
                                    mask_token.to(out.dtype).expand_as(out)[is_masked]))

    def test_value_and_gradient_match_the_equation_for_soft_masks(self):
        """Same function, not just the same endpoints: (1 - m) z + m z_MASK is
        z - m (z - z_MASK) rearranged, so a soft mask and the straight-through
        estimator see exactly what they did before."""
        torch.manual_seed(1)
        tokens = torch.randn(2, NUM_PATCHES, EMBED_DIM, dtype=torch.float64, requires_grad=True)
        mask_token = torch.randn(1, 1, EMBED_DIM, dtype=torch.float64, requires_grad=True)
        m = torch.rand(2, NUM_PATCHES, dtype=torch.float64, requires_grad=True)
        out = apply_mask(tokens, m, mask_token)
        reference = tokens - m.unsqueeze(-1) * (tokens - mask_token)
        self.assertTrue(torch.allclose(out, reference, atol=1e-12))
        weights = torch.randn_like(out)
        grads = torch.autograd.grad((out * weights).sum(), (tokens, mask_token, m))
        ref_grads = torch.autograd.grad((reference * weights).sum(), (tokens, mask_token, m))
        for got, want in zip(grads, ref_grads):
            self.assertTrue(torch.allclose(got, want, atol=1e-12))


class TestHardVersusSoft(unittest.TestCase):
    def test_hard_mode_is_exactly_binary(self):
        """The point of the hard path: no fraction of the original token survives.

        With a soft m = 0.9, ten percent of z_i reaches the decoder, and the
        model can lower the loss by shrinking m uniformly rather than choosing
        better patches. A binary forward pass makes that impossible.
        """
        torch.manual_seed(0)
        gen = generator("unet", mask_mode="hard")
        gen.train()
        out = gen(torch.randn(4, NUM_PATCHES, EMBED_DIM), 0, {})
        unique = out.mask_value.unique()
        self.assertTrue(bool(((unique == 0) | (unique == 1)).all()), unique.tolist())

    def test_soft_mode_leaks(self):
        torch.manual_seed(0)
        gen = generator("unet", mask_mode="soft")
        gen.train()
        out = gen(torch.randn(4, NUM_PATCHES, EMBED_DIM), 0, {})
        strictly_between = ((out.mask_value > 1e-4) & (out.mask_value < 1 - 1e-4))
        self.assertTrue(bool(strictly_between.any()),
                        "soft mode produced a binary mask; the leak ablation is empty")

    def test_is_masked_is_detached_in_both_modes(self):
        """Omega must not be differentiable through the mask, or the model can
        lower the loss by masking fewer patches instead of reconstructing better."""
        for mode in ("hard", "soft"):
            gen = generator("unet", mask_mode=mode)
            gen.train()
            out = gen(torch.randn(2, NUM_PATCHES, EMBED_DIM), 0, {})
            self.assertFalse(out.is_masked.requires_grad, mode)


class TestGradientFlow(unittest.TestCase):
    def test_straight_through_reaches_the_scorer(self):
        torch.manual_seed(0)
        gen = generator("unet")
        gen.train()
        tokens = torch.randn(4, NUM_PATCHES, EMBED_DIM)
        out = gen(tokens, 0, {})
        apply_mask(tokens, out.mask_value, torch.zeros(1, 1, EMBED_DIM)).pow(2).mean().backward()
        grad = gen.head[-1].weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_threshold_ste_concentrates_gradient_near_the_boundary(self):
        """The 'threshold' surrogate is a relaxation of the actual selection, so
        patches near the k-th score get the largest gradient. The predecessor's
        'sigmoid' surrogate gives every patch the same gradient shape whether or
        not it was selected, which is why it is not the default."""
        torch.manual_seed(0)
        scores = torch.randn(1, NUM_PATCHES, requires_grad=True)
        gen = generator("unet")
        surrogate = gen._surrogate(scores, k=NUM_PATCHES // 2)
        surrogate.sum().backward()
        grads = scores.grad.abs()[0]
        order = scores.detach()[0].argsort(descending=True)
        near_boundary = grads[order[NUM_PATCHES // 2 - 2:NUM_PATCHES // 2 + 2]].mean()
        far = grads[order[:2]].mean()
        self.assertGreater(float(near_boundary), float(far))


class TestControls(unittest.TestCase):
    def test_param_matched_has_the_same_parameter_count_as_the_arm_it_matches(self):
        matched = generator("random_param_matched", arch="unet")
        learned = generator("unet")
        self.assertEqual(sum(p.numel() for p in matched.matched.parameters()),
                         sum(p.numel() for p in learned.parameters()))

    def test_param_matched_mask_is_random_not_the_generator_output(self):
        """The whole control: same parameters, same compute, no learned policy.

        Two forwards on identical input must disagree, which a deterministic
        learned policy in eval mode would not.
        """
        torch.manual_seed(0)
        gen = generator("random_param_matched", arch="mlp")
        gen.eval()
        tokens = torch.randn(4, NUM_PATCHES, EMBED_DIM)
        first = gen(tokens, 0, {}).is_masked
        second = gen(tokens, 0, {}).is_masked
        self.assertFalse(torch.equal(first, second))

    def test_aux_grad_path_actually_trains_the_matched_generator(self):
        gen = generator("random_param_matched", arch="mlp", grad_path="aux")
        gen.train()
        gen(torch.randn(4, NUM_PATCHES, EMBED_DIM), 0, {}).aux_loss.backward()
        grad = gen.matched.head[-1].weight.grad
        self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_dead_grad_path_keeps_parameters_in_the_graph_at_zero_gradient(self):
        """Zero gradients, but gradients: DDP needs every parameter to produce
        one, or the wrap has to fall back to find_unused_parameters."""
        gen = generator("random_param_matched", arch="mlp", grad_path="dead")
        gen.train()
        gen(torch.randn(4, NUM_PATCHES, EMBED_DIM), 0, {}).aux_loss.backward()
        grad = gen.matched.head[-1].weight.grad
        self.assertIsNotNone(grad)
        self.assertEqual(float(grad.abs().sum()), 0.0)

    def test_static_learned_is_not_conditioned_on_the_input(self):
        gen = generator("static_learned")
        gen.eval()
        first = gen(torch.randn(1, NUM_PATCHES, EMBED_DIM), 0, {}).is_masked
        second = gen(torch.randn(1, NUM_PATCHES, EMBED_DIM) * 100, 0, {}).is_masked
        self.assertTrue(torch.equal(first, second))

    def test_inverted_masks_the_complement_of_the_learned_choice(self):
        torch.manual_seed(0)
        tokens = torch.randn(2, NUM_PATCHES, EMBED_DIM)
        learned = generator("mlp")
        learned.eval()
        inverted = generator("inverted", wrapped="mlp")
        inverted.inner.load_state_dict(learned.state_dict())
        inverted.eval()
        # gumbel off so the comparison is between two deterministic selections
        learned.gumbel = inverted.gumbel = False
        chosen = learned(tokens, 0, {}).is_masked.bool()
        flipped = inverted(tokens, 0, {}).is_masked.bool()
        overlap = (chosen & flipped).float().sum()
        self.assertEqual(float(overlap), 0.0,
                         "inverted overlapped the learned mask; at r = 0.5 the "
                         "complement of the top half is exactly the bottom half")

    def test_permuted_preserves_the_ratio_and_moves_the_patches(self):
        torch.manual_seed(0)
        tokens = torch.randn(4, NUM_PATCHES, EMBED_DIM)
        gen = generator("permuted", wrapped="mlp")
        gen.eval()
        first = gen(tokens, 0, {})
        second = gen(tokens, 0, {})
        self.assertTrue(bool((first.is_masked.sum(-1) == second.is_masked.sum(-1)).all()))
        self.assertFalse(torch.equal(first.is_masked, second.is_masked))

    def test_eval_only_controls_refuse_to_train(self):
        for name in ("permuted", "inverted"):
            gen = generator(name, wrapped="mlp")
            gen.train()
            with self.assertRaises(RuntimeError, msg=name):
                gen(torch.randn(2, NUM_PATCHES, EMBED_DIM), 0, {})


if __name__ == "__main__":
    unittest.main()


class TestGumbelTemperature(unittest.TestCase):
    """The Gumbel perturbation's scale is fixed; the scores' is not.

    Perturb-and-top-k adds noise with std pi/sqrt(6) ~ 1.28. A freshly
    initialised scorer produces scores with std around 0.05, so without a
    temperature the selection is almost entirely noise and a learned arm behaves
    like `random` while the loss, the ratio and the mask entropy all look
    healthy. These tests exist because that failure is invisible to every other
    diagnostic in the project.
    """

    def _snr(self, tau: float, normalize: bool = False) -> float:
        torch.manual_seed(0)
        gen = generator("unet", gumbel=True, tau=tau, normalize_scores=normalize)
        gen.train()
        return gen(torch.randn(8, NUM_PATCHES, EMBED_DIM), 0, {}).policy_snr

    def test_lowering_tau_raises_the_policy_signal_to_noise(self):
        self.assertGreater(self._snr(0.05), 5 * self._snr(1.0))

    def test_unnormalised_scores_are_noise_dominated_at_default_tau(self):
        """The original failure: raw scores start around 0.05 against a Gumbel
        spread of 1.28, so the sampler decides the mask, not the policy."""
        self.assertLess(self._snr(1.0, normalize=False), 0.25)

    def test_normalisation_restores_a_usable_signal_to_noise_ratio(self):
        """Standardised scores have unit spread, so at tau = 1 the policy and the
        Gumbel noise are comparable -- which is what makes Gumbel sampling
        usable again rather than something that has to be switched off."""
        self.assertGreater(self._snr(1.0, normalize=True), 0.25)

    def test_snr_is_not_applicable_without_gumbel(self):
        gen = generator("unet", gumbel=False)
        gen.train()
        self.assertEqual(gen(torch.randn(4, NUM_PATCHES, EMBED_DIM), 0, {}).policy_snr, -1.0)

    def test_deterministic_topk_follows_the_scorer_exactly(self):
        """With gumbel off, the mask is exactly the top-k of the scores -- which
        is the property that makes the policy, rather than the sampler, the thing
        being measured."""
        torch.manual_seed(0)
        gen = generator("unet", gumbel=False)
        gen.eval()
        tokens = torch.randn(4, NUM_PATCHES, EMBED_DIM)
        out = gen(tokens, 0, {})
        k = int(out.is_masked.sum(-1)[0])
        expected = torch.zeros_like(out.is_masked)
        expected.scatter_(1, out.scores.topk(k, dim=-1).indices, 1.0)
        self.assertTrue(torch.equal(out.is_masked, expected))


class TestAdversarialObjective(unittest.TestCase):
    """Gradient reversal must invert the mask generator's objective and NOTHING else.

    Trained to minimise reconstruction loss, a learned policy masks whatever is
    cheapest to reconstruct. `adversarial` flips the sign on the path into
    f_theta so it maximises instead, while the encoder, decoder and mask token
    keep minimising -- one loss, one optimiser, no alternating updates.
    """

    def _generator_grad(self, adversarial: float) -> torch.Tensor:
        torch.manual_seed(0)
        gen = generator("unet", adversarial=adversarial)
        gen.train()
        tokens = torch.randn(4, NUM_PATCHES, EMBED_DIM)
        out = gen(tokens, 0, {})
        apply_mask(tokens, out.mask_value, torch.zeros(1, 1, EMBED_DIM)).pow(2).mean().backward()
        return gen.head[-1].weight.grad.clone()

    def test_generator_gradient_is_exactly_negated(self):
        self.assertTrue(torch.allclose(self._generator_grad(0.0),
                                       -self._generator_grad(1.0)))

    def test_scale_multiplies_the_reversed_gradient(self):
        # lambda scales the ALREADY-reversed gradient, so grad(2) == 2 * grad(1)
        # -- not -2 * grad(1). The sign flip happens once, at lambda > 0.
        self.assertTrue(torch.allclose(self._generator_grad(2.0),
                                       2.0 * self._generator_grad(1.0), atol=1e-6))

    def test_encoder_and_mask_token_still_minimise(self):
        """The property the whole design rests on: reversal is applied to the mask
        VALUE only, so gradients reaching the tokens and the mask token through
        the same expression are untouched."""
        grads = {}
        for adversarial in (0.0, 1.0):
            torch.manual_seed(0)
            gen = generator("unet", adversarial=adversarial)
            gen.train()
            tokens = torch.randn(4, NUM_PATCHES, EMBED_DIM, requires_grad=True)
            mask_token = torch.zeros(1, 1, EMBED_DIM, requires_grad=True)
            out = gen(tokens, 0, {})
            apply_mask(tokens, out.mask_value, mask_token).pow(2).mean().backward()
            grads[adversarial] = (tokens.grad.clone(), mask_token.grad.clone())
        self.assertTrue(torch.allclose(grads[0.0][0], grads[1.0][0], atol=1e-6),
                        "token gradients changed sign; reversal leaked past f_theta")
        self.assertTrue(torch.allclose(grads[0.0][1], grads[1.0][1], atol=1e-6),
                        "mask-token gradients changed sign; reversal leaked past f_theta")

    def test_forward_pass_is_unchanged(self):
        """Reversal is identity in the forward direction, so the mask itself --
        and therefore the realized ratio -- is untouched."""
        masks = []
        for adversarial in (0.0, 1.0):
            torch.manual_seed(0)
            gen = generator("unet", adversarial=adversarial)
            gen.eval()
            masks.append(gen(torch.randn(4, NUM_PATCHES, EMBED_DIM), 0, {}).is_masked)
        self.assertTrue(torch.equal(masks[0], masks[1]))

    def test_off_by_default(self):
        self.assertEqual(generator("unet").adversarial, 0.0)

    def test_detached_input_is_the_default(self):
        self.assertTrue(generator("unet").detach_generator_input)

    def test_joint_mode_lets_the_generator_reshape_the_encoder(self):
        """Without detaching, f_theta's gradient reaches the tokens -- measured at
        ~7% of their total gradient. That is a legitimate configuration (joint
        encoder/policy training) but it must be opted into, because under
        gradient reversal it also sign-flips that component and sets the encoder
        against the masker."""
        grads = {}
        for detach in (True, False):
            torch.manual_seed(0)
            gen = generator("unet", detach_generator_input=detach)
            gen.train()
            tokens = torch.randn(4, NUM_PATCHES, EMBED_DIM, requires_grad=True)
            out = gen(tokens, 0, {})
            apply_mask(tokens, out.mask_value, torch.zeros(1, 1, EMBED_DIM)).pow(2).mean().backward()
            grads[detach] = tokens.grad.clone()
        self.assertFalse(torch.allclose(grads[True], grads[False], atol=1e-8))


class TestSelectionPathDetachment(unittest.TestCase):
    """Which sources may be trained by the straight-through estimator.

    `detach_scores` was declared on MaskGenerator and never read, so L_MAE
    reached HPM's scorer through the estimator and fought its ranking loss --
    an objective the reference implementation does not have, since its mask
    comes from a no-grad EMA forward. These tests pin the gradient topology so
    `hpm` vs `self_attn` compares two objectives rather than one objective
    against two.

    (It was introduced on the hypothesis that the estimator was inverting the
    arm's ranking. It was not -- see the flag's docstring. The topology is
    still worth pinning; the causal story was wrong.)

    The rule these tests pin down:
      mlp / self_attn / unet  -- the estimator is their only signal, so it must
                                 reach them
      hpm                     -- has its own supervised objective, so it must
                                 NOT, matching the reference implementation
                                 whose mask comes from a no-grad EMA forward
    """

    def _scorer_grad_norm(self, name: str, **extra) -> float:
        torch.manual_seed(0)
        gen = generator(name, **extra)
        gen.train()
        tokens = torch.randn(2, NUM_PATCHES, EMBED_DIM)
        mask_token = torch.zeros(1, 1, EMBED_DIM, requires_grad=True)
        out = gen(tokens, epoch=0)
        # Stand-in for L_MAE: any scalar that depends on the masked tokens.
        apply_mask(tokens, out.mask_value, mask_token).pow(2).mean().backward()
        return sum(float(p.grad.abs().sum()) for p in gen.parameters()
                   if p.grad is not None)

    def test_learned_sources_receive_the_estimator_gradient(self):
        for name in ("mlp", "self_attn", "unet"):
            with self.subTest(source=name):
                self.assertGreater(self._scorer_grad_norm(name), 0.0)

    # The hpm tests moved with our HPM port to "workdir/Old SegPool Code" (2026-11-26).
