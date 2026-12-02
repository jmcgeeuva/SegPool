# Stratified visible sampling: an easy/hard/random schedule for the visible set

Status: **proposal, not implemented.** Nothing here has been run yet. The numbers in the tables are
the per-patch visibility each schedule gives *by construction*, not measurements. The existing
results they are compared against are marked as measured.

## 1. Motivation

On the ImageNet curriculum run (`in1k_curriculum200_imagenet1k_s0`), the mask visualizations around
epoch 90 often show the whole object masked. That comes from how the current segpool mask is
built, in `_enforce_topk` ([models/masking/base.py](../models/masking/base.py)):

1. `k_learned = round(alpha(t) * k)` patches are the scorer's **deterministic top-k**. They are
   **masked**. With `shrinkage = 0.5` the scores are close to flat inside each SAM2 segment, so the
   top-k takes whole high-loss segments, which is usually the object.
2. The other `k - k_learned` masked patches are drawn uniformly from the patches the scorer did not
   pick.
3. Whatever is left is visible.

Nothing ever chooses the visible patches directly. Hard patches are either masked at the random
rate (alpha = 0) or masked every time (inside the top-k). With 196 patches and 147 masked:

| epoch (ImageNet run) | alpha | top-k (always masked) | other patches visible |
|---|---|---|---|
| 0 | 0 | 0 | 25% (random) |
| 50 | 0.25 | 37 | 31% |
| 90 | 0.45 | 66 | 38% |
| 99+ | 0.5 | 74 | 40% |

At epoch 90, any object of 66 patches or fewer is masked completely on every view. The current
schedule runs from random to object-masked. It has no phase that is easier than random.

## 2. The proposal

Choose the **visible** set directly, from three sources whose sizes follow a schedule:

- **N**: visible patches drawn at random from the **hard** set;
- **M**: visible patches drawn at random from the **easy** set;
- **K**: visible patches drawn at random from all patches not yet picked;
- **N + M + K = V**, the visible budget. Every other patch is masked.

The hard and easy sets come from the scorer's ranking of the current view: the top **H** patches
are hard and the rest are easy. The draws are random *within* each set, so masks still vary from
epoch to epoch at every point of the schedule.

This sampler contains the existing baselines as special cases:

- **K = V** is plain random masking.
- **K = 0** is purely stratified sampling.

### 2.1 Visibility, in closed form

With P patches in total, H of them hard, and draws without replacement:

```
remaining      = P - N - M
p(hard visible) = (N + K * (H - N)     / remaining) / H
p(easy visible) = (M + K * (P - H - M) / remaining) / (P - H)
```

Two consequences shape the schedule:

- **N = M is the same as random masking, patch by patch.** The K draws then split evenly between
  the two sets, so every patch is visible with probability V / P. The only effect is that exactly N
  visible patches come from each set, which slightly reduces variance.
- **With N = 0, hard visibility is K / (P - M), whatever H is.** K is the knob that sets how much of
  the object survives at the hard end.

### 2.2 The size of the hard set, H

H must be **larger than V**. If H ≤ V, the step with N = V shows every hard patch every time. That
step is then deterministic: the same mask on every epoch for a given view. The hard patches then
get no loss of their own. They only get a target through SAM2 segment pooling (section 4.0), and a
segment that is entirely hard, with no masked patch in it, gets no target at all. A half/half split
(H = P / 2) is the default here. It is also the split at which N = M reproduces random masking
exactly.

## 3. The schedule

### 3.1 As proposed (worked example: P = 400, V = 100, H = 200)

| epochs | N / M / K | hard visible | easy visible | compared to random |
|---|---|---|---|---|
| 0 | 0 / 0 / 100 | 25% | 25% | same |
| (ramp) | 5 / 5 / 90 | 25% | 25% | same |
| (ramp) | 25 / 25 / 50 | 25% | 25% | same |
| T/2 | 50 / 50 / 0 | 25% | 25% | same |
| (ramp) | 40 / 60 / 0 | 20% | 30% | harder |
| (ramp) | 30 / 70 / 0 | 15% | 35% | harder |
| (ramp) | 20 / 80 / 0 | 10% | 40% | harder |
| (ramp) | 10 / 90 / 0 | 5% | 45% | much harder |
| T | 0 / 100 / 0 | 0% | 50% | hardest: object fully masked |

### 3.2 For the real image (P = 196, V = 49, H = 98)

- **First half:** N = M, rising 0 → 24, K = 49 − 2N (ending at 24 / 25 / 0).
- **Second half:** N falls 24 → 0 and M rises 25 → 49, with K = 0.

### 3.3 What to know about this shape

- **The first half is random masking in effect.** Every patch is visible 25% of the time
  throughout, because N = M. It does not introduce anything the scorer or encoder could not get
  from random masking. Random masking already trains the scorer, and a few epochs would suffice
  for that.
- **The hardest state comes only at the last epoch.** The current curriculum reaches its end state
  at T/2 and **holds** it through the whole second half. On STL-10 the curriculum's probe lead
  over random grew during that held second half (measured, section 5). With cosine decay, the
  hardest epochs here also get the smallest learning rate.
- **The end state is close to the best STL-10 arm.** At 0 / 49 / 0 with H = 98, the hardest 50% of
  patches are always masked and easy patches are visible 50% of the time. The alpha 0.75 branch
  (measured best on probes) always masks the top 56% and shows the rest 57% of the time.
- **The schedule is never easier than random.** An easy phase needs N > M at some point, for
  example 35 / 14 / 0 at P = 196 (hard visible 36%, easy 14%).

### 3.4 Variants to run alongside it

| name | shape | question it answers |
|---|---|---|
| `strat_asproposed` | 3.2 as written | the proposed schedule |
| `strat_early` | N = M ramp over the first 10% of T, then 24/25/0 → 0/49/0 by T/2, then hold | same end state, held as long as in the current curriculum |
| `strat_easyfirst` | K ramp over the first 5%, then N > M (e.g. 35/14/0), then → 0/49/0 by T/2, then hold | does a phase easier than random help? |

To end without removing the whole object, stop at a nonzero K instead of 0/49/0:

| end state (P = 196) | hard visible |
|---|---|
| 0 / 24 / 25 | 14.5% |
| 0 / 37 / 12 | 7.5% |
| 0 / 44 / 5 | 3% |

## 4. Implementation plan

### 4.0 Gradients (checked 2026-09-28)

The stratified sampler needs **no gradient estimator**. The selection does not have to be
differentiable, because in segpool nothing is trained through it.

**What the current code does.** From reading the code, plus a CPU check on the real `segpool`
class (toy 6×6 grid):

| path | gradient? | why |
|---|---|---|
| reconstruction loss → scorer, through the mask | **none** (scorer grad = 0) | `detach_scores = True` (inherited from `HardPatchMining`, models/masking/prior.py). The straight-through term `soft - soft.detach()` is built from detached scores, so `mask_value` has `requires_grad = False` |
| ranking loss → scorer | yes | pairwise BCE between `_scores_live` and the SAM2-pooled target G |
| ranking loss → encoder | **none** (token grad = None) | `detach_generator_input = True`: the scorer reads a detached copy of the patch embeddings |
| reconstruction loss → encoder/decoder | yes, masked patches only | the mask is a constant; the loss is averaged over the k masked patches, and k is exact |

**Which patches supervise the scorer.** In the check, the ranking loss sent comparable gradient to
masked scores (0.41) and visible scores (0.41). Every visible patch had a defined target
(`target_valid` = 1.0), because `pooled_loss_ground_truth` gives a visible patch its segment's
mean over the segment's *masked* patches:

- a masked patch's target is 0.5 × its own loss + 0.5 × its segment's pooled loss
  (`shrinkage = 0.5`);
- a visible patch's target is the segment's pooled loss;
- a patch has no target only if no patch in its segment is masked.

The ImageNet run logs `segpool_target_defined` ≈ 0.99999, so in practice almost every patch
supervises the scorer.

**What this means for the stratified sampler:**

1. **Selection can be any sampler.** Replacing top-k plus random fill with N/M/K sampling changes
   no gradient path. Drop the `_surrogate` call and set `mask_value = hard` (a constant). The only
   thing lost is the `surrogate_active` diagnostic, which is meaningless for this source.
2. **Scorer supervision survives every phase,** as long as each stratum is partly masked. At every
   row of 3.1 and 3.2, some patches in every segment are masked, so every patch keeps a target.
3. **The one real coupling is a sampling bias in the target, not a gradient.** A segment's pooled
   value is the mean over whichever of its patches were masked, and the scorer's own ranking
   decides which those are:
   - easy-heavy phases measure the easy part of mixed segments, which understates them;
   - hard-heavy phases measure the hard part, which overstates them.

   The errors get corrected only if both strata stay partly masked, so every patch is sometimes
   measured directly. That is the same condition as H > V. The current curriculum has the same
   property: its random fill masks non-top patches 60% of the time.
4. **The encoder's gradient scale does not change with the schedule.** The loss is L1 on per-patch
   standardized pixels. L1's gradient per pixel has constant magnitude, so easy-heavy and hard-heavy
   phases differ in *what* the encoder must predict, not in how large its update is.

### 4.1 Code

1. **Schedules.** `Schedule` in [models/masking/schedule.py](../models/masking/schedule.py) is a
   single hold-then-ramp, which cannot express 3.2 (N rises, then falls). Add a
   piecewise-linear schedule defined by knots, `[(epoch, value), ...]`. Use it for the fractions
   `n_hard` and `n_easy` of V. `n_random` is the remainder, and construction must check that
   `n_hard + n_easy <= 1` at every knot.
   Name them `visible_hard_schedule` and `visible_easy_schedule`: **not alpha or beta**, which
   already mean the learned fraction and the SAM2 segment blend.
2. **Selection.** Add a source `stratified` that subclasses `SegPoolSource`, so it reuses the
   scorer, the SAM2-pooled target, `shrinkage` and the auxiliary ranking loss unchanged. It
   overrides the budget step, per image:
   1. rank the scores;
   2. split at H into hard and easy;
   3. draw N from hard and M from easy, uniformly;
   4. draw K from the rest;
   5. mask the complement.

   Keep `_check_budget`, so the masked count stays exactly `k` (the invariant every arm relies on).
3. **Gradients:** resolved in 4.0. Keep `detach_scores = True` and `detach_generator_input = True`,
   drop the surrogate, and use `mask_value = hard`. Add a test, next to
   `test_hpm_scorer_is_isolated_from_the_reconstruction_loss`, that the new source's scorer gets
   zero gradient from the reconstruction loss and a nonzero gradient from its ranking loss.
4. **Metrics** (the current `hardness_gain` assumes a learned-vs-random split):
   - `mask/visible_hard_frac`, `mask/visible_easy_frac`: realized visibility, to check against
     section 2.1;
   - `train/hard_easy_gain`: mean loss on masked hard patches / mean loss on masked easy patches;
   - the scheduled N, M, K.
5. **Tests** (`tests/test_masking.py`):
   - the exact budget at every schedule step;
   - N = M gives visibility V/P per set, within sampling error, over many draws;
   - the draw is deterministic under a fixed seed;
   - schedules with N + M > V are rejected;
   - H ≤ V is rejected, or at least warned about.
6. **Launch knobs.** Add the new schedules to `scripts/slurm/segpool_pretrain.sbatch` as
   environment variables, following the existing `ALPHA_*` and `BETA_*` pattern, so a run is one
   `bash` command and the relaunch fingerprint check covers them.

### 4.2 Offline check (before any training run)

A script `scripts/stratified_masks.py`, modelled on `scripts/beta_selection_stats.py`. It uses the
trained scorer of STL-10 `curriculum500_fix` at `epoch0249.pt`, about 3,200 training crops, and
fixed random seeds. For every schedule row in 3.2–3.4, plus plain random masking, it reports:

- realized hard and easy visibility, which should match section 2.1;
- reconstruction loss on the masked patches, with the same checkpoint's encoder and decoder;
- the visible share of the object (the highest-scoring SAM2 segment), and how often it is 0%;
- mask overlap between two random crops of the same image, which shows how random the masks stay.

**Questions this answers:**
- Is N > M actually easier than random?
- Is the end state harder than random?
- Is it comparable to alpha 0.75?
- Does the H = 98 split fall near the object boundary?

About one GPU-hour, with no change to the training path.

### 4.3 Training runs (STL-10 first)

- **Setup:** ViT-B/16, 500 epochs, seed 0, one GPU, `shrinkage = 0.5`, same as the `_fix` arms.
  Launch the arms in 3.4 that the offline check supports.
- **Comparison:** against the existing arms, on the same evaluations:
  - linear probe and kNN on CIFAR-10, CIFAR-100 and Flowers-102, via `scripts/slurm/eval.sbatch`;
  - CIFAR-100 fine-tune with 3 seeds, via `scripts/slurm/finetune.sbatch`, one dataset per job;
  - STL-10 reconstruction.
- **ImageNet:** only after an STL-10 arm beats `curriculum500_fix`.

## 5. What it is compared against (measured, STL-10, epoch 499, one pretraining seed each)

| | random500_fix | curriculum500_fix (alpha 0.5) | alpha 0.75 branch |
|---|---|---|---|
| CIFAR-100 linear probe | 27.28 | 32.45 | 33.01 |
| CIFAR-10 linear probe | 52.16 | 57.97 | 58.57 |
| Flowers-102 linear probe | 27.68 | 34.41 | 35.57 |
| CIFAR-100 fine-tune, 3 seeds | 76.53 | 77.53 | 77.69 |
| Reconstruction PSNR (masked) | 23.39 | 22.87 | 21.12 |

**Fine-tune noise is known; pretraining noise is not.** Fine-tune seed-to-seed spread is about
±0.2 pp. Pretraining seed variance has not been measured: every arm above is one pretraining seed.
A new arm that beats `curriculum500_fix` by less than a point or so on probes is not a result until
pretraining seeds 1 and 2 exist for the arms being compared.

## 6. Open decisions

1. **Which shape to run:** `strat_asproposed`, `strat_early`, `strat_easyfirst`, or several.
2. **End state:** 0 / 49 / 0 (object fully masked), or a nonzero K from the table in 3.4.
3. **H:** half/half (default), or a smaller hard set closer to object size (must stay > V).
