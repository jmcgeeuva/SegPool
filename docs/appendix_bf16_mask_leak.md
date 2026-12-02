# Appendix: Numerical leakage through mask-token substitution under mixed precision

## Summary

Our encoder masks a patch by **substituting** its token with a learned mask token rather than dropping it, because a learned masking policy needs a gradient through the mask value. We originally computed the substitution as

$$\tilde z_i = z_i - m_i\,(z_i - z_{\text{MASK}}).$$

For a binary mask ($m_i = 1$) this equals $z_{\text{MASK}}$ exactly in real arithmetic, but not in `bfloat16`. Under bf16 automatic mixed precision, every masked position retained a small rounding residue of its original token. A model trained this way learned to read that residue: it reconstructed "masked" patches from information that should have been removed. Rewriting the substitution as

$$\tilde z_i = (1 - m_i)\,z_i + m_i\,z_{\text{MASK}},$$

the same function with the same gradients, makes it bit-exact for binary masks in any floating-point format and removes the leak.

## Setting

- ViT-B/16 at 224 px (196 patches), mask ratio 0.75 (147 masked patches per image).
- Masked tokens are substituted at the encoder input, so the encoder processes all 196 positions.
- Reconstruction loss: L1 on per-patch standardized pixels (norm-pix targets), averaged over masked patches.
- Training under bf16 autocast: parameters in fp32, activations (including patch embeddings) in bf16.
- Pretraining data: STL-10 (100k unlabeled images, upsampled to 224 px), 500 epochs.

## Mechanism

`bfloat16` has 1 sign bit, 8 exponent bits and 7 fraction bits, so each operation is exact only to about one part in $2^7$ of its operands' scale. Evaluating $z - m\,(z - z_{\text{MASK}})$ with $m = 1$ performs two rounded operations:

$$d = \mathrm{round}(z - z_{\text{MASK}}), \qquad \tilde z = \mathrm{round}(z - d) = z_{\text{MASK}} + \varepsilon(z).$$

The error $\varepsilon(z)$ is not noise. It is a deterministic function of the bits of $z$, so it forms a low-amplitude side channel carrying the original token into the encoder at exactly the positions the objective asks the model to predict.

The rearranged form has no such channel when $m \in \{0, 1\}$:
- $1 - m$ is exact;
- $0 \cdot z$ is $\pm 0$, and $1 \cdot z_{\text{MASK}}$ is $z_{\text{MASK}}$;
- $z_{\text{MASK}} + (\pm 0) = z_{\text{MASK}}$ exactly, and symmetrically $\tilde z = z$ exactly when $m = 0$.

## Evidence

### 1. The residue exists and encodes the token

Masked positions were evaluated on 16 images with a fixed 75% random mask, using patch embeddings from a trained checkpoint. The "residue" is $\tilde z - z_{\text{MASK}}$ at masked positions, which should be zero.

| Precision | Mean \|residue\| | Max \|residue\| | Mean \|z\| | Linear read-out of $z$ from residue (held-out $R^2$) |
|---|---|---|---|---|
| fp32 | $2.2 \times 10^{-9}$ | $1.6 \times 10^{-7}$ | 0.104 | −45 (no signal) |
| **bf16** | $\mathbf{1.3 \times 10^{-4}}$ | $\mathbf{3.9 \times 10^{-3}}$ | 0.104 | **0.34** |

The read-out is ordinary least squares from the 768-dimensional residue (plus bias) to the original token, fit on 1,500 masked tokens and scored on the remaining 852. That a linear map recovers a third of the variance is a lower bound on what a deep network can extract.

### 2. Trained models depend on it

We evaluated epoch-249 checkpoints of two pretraining runs, one with random masking and one with a learned policy, on the same 32 images with identical masks, varying only the substitution formula and the precision.

| Substitution | Precision | Random masking | Learned policy |
|---|---|---|---|
| $z - m(z - z_{\text{MASK}})$ (as trained) | bf16 | **0.210** | **0.234** |
| $z - m(z - z_{\text{MASK}})$ | fp32 | 0.927 | 0.865 |
| $(1-m)z + m\,z_{\text{MASK}}$ (exact) | bf16 | 0.926 | 0.863 |
| $(1-m)z + m\,z_{\text{MASK}}$ (exact) | fp32 | 0.927 | 0.865 |

Removing the residue, either by computing in fp32 or by making the bf16 substitution exact, raises the reconstruction loss about fourfold. It ends above the ≈0.80 L1 error of predicting zero for unit-variance targets. The low training loss was therefore produced almost entirely by reading masked content through the residue, not by predicting it from visible context. On the final (epoch-499) random-masking checkpoint, the loss is 0.181 in bf16 against 0.173 logged during training, but 0.914 in fp32.

### 3. Localization

Tracing activations in fp32 and bf16 on identical inputs and masks, the patch embedding agreed across precisions. The first large divergence appeared at the first normalization layer of the first encoder block, directly after the substitution step.

## Consequences for pre-fix runs

- **Reconstruction loss** no longer measures prediction from context; loss curves and loss gaps between masking policies describe how well each model decodes the residue.
- **Loss-derived policy signals are contaminated.** A difficulty scorer trained on per-patch reconstruction loss learns which patches are hard to decode from rounding residue, which need not coincide with patches that are hard to predict.
- **Encoders** are trained on a partially trivial task. In the affected runs, STL-10 linear-probe accuracy stayed flat (~53%) and kNN accuracy fell (38.6% → 33.1%) between epochs 49 and 149 while training loss decreased. This is consistent with the leak, though we do not claim it is fully explained by it.

## Why common MIM implementations are not affected

The leak requires two conditions together:
1. masked tokens are **substituted** and passed through the encoder, rather than dropped;
2. the substitution is computed **arithmetically** in a low-precision format.

MAE-style methods (including SemMAE) drop masked tokens before the encoder and insert mask tokens only in the decoder. AttMask, following iBOT, writes its mask embedding by index assignment, which involves no arithmetic on the masked positions. Our formulation needs condition 1 for gradient flow through $m$, so it is exposed wherever condition 2 holds.

## Fix and verification

We compute the substitution as $(1 - m)\,z + m\,z_{\text{MASK}}$. It is the same polynomial as the original, so values agree for soft masks, and the gradients are unchanged:

$$\frac{\partial \tilde z}{\partial m} = z_{\text{MASK}} - z, \qquad \frac{\partial \tilde z}{\partial z} = 1 - m, \qquad \frac{\partial \tilde z}{\partial z_{\text{MASK}}} = m.$$

Straight-through estimation and the soft-mask ablation therefore behave exactly as before.

Two alternatives were rejected:
- **`torch.where`** is exact but gives no gradient with respect to $m$, which breaks policy learning.
- **Performing only the substitution in fp32** shrinks the residue to ~$10^{-9}$, which we could not decode, but it is still nonzero and relies on a precision margin rather than exactness.

Verification:
- **Regression tests** assert bit-exact equality of masked positions with the mask token (and of visible positions with the original tokens) in bf16, fp16 and fp32, and under bf16 autocast with fp32 parameters. The original expression fails these tests in all three formats; the rewritten one passes. A further test checks that values and gradients of both expressions agree in float64 for soft masks (tolerance $10^{-12}$).
- **Precision invariance:** with the fix, the epoch-249 random-masking checkpoint gives 0.9153 in bf16 and 0.9152 in fp32 on the same 32 images.

## Detection

The existing unit tests of the substitution convention compared tensors with `allclose` and passed throughout. The leak surfaced only when a checkpoint was evaluated at a different precision from the one it was trained in, and its loss changed fivefold. We recommend two inexpensive checks for any method that substitutes, rather than drops, masked tokens:
1. **Exact-equality tests** of masked positions at the training precision.
2. **A precision-swap evaluation:** a checkpoint's loss should be essentially unchanged between bf16 and fp32. A large change means the model depends on information below the precision of the format.
