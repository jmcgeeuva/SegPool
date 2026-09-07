# AttMask — Attention-Guided Masking

Kakogeorgiou, Gidaris, Psomas, Avrithis, Bursuc, Karantzalos, Komodakis.
*What to Hide from Your Students: Attention-Guided Masked Image Modeling*,
ECCV 2022. <https://github.com/gkakogeorgiou/attmask> @ `9f62061`

**Most tractable of the baselines.** No requirements pin, modern torch, a DINO
fork with a small self-contained masking module (`attmask.py`, ~70 lines).

## What it is

Ranks patches by the attention the `[CLS]` token pays to them in the teacher's
last block, then masks the highest-attended ones. Three variants:

- `attmask_high` — mask the most-attended tokens
- `attmask_hint` — as above, but randomly reveal a few of the most-attended
  tokens so the task stays solvable
- `attmask_low` — mask the least-attended tokens (the ablation)

Defaults: `show_max = 0.1`, and the number revealed is
`show_ratio = show_max * pred_ratio`, i.e. 10% of the mask budget drawn from a
pool that is the top 10% of tokens by attention.

## How it differs from this project

**The mask is not learned.** AttMask is a *policy over a signal the encoder
already produces*, with no parameters of its own and no gradient path into the
masking decision. That makes it the cleanest possible test of the "it is just
extra parameters" objection from the opposite direction to
`random_param_matched`: if AttMask matches a learned generator, the parameters
were not what mattered.

It is also a self-distillation method (DINO/iBOT), so attention comes from a
momentum teacher. This project has no teacher, so the port takes attention from
an extra no-grad forward of the encoder over the unmasked image — the closest
available analogue, and documented as a deviation in `models/masking/prior.py`.

## Port fidelity

`models/masking/prior.py` reproduces `attmask_high` and `attmask_hint`,
including the detail that hints are drawn from a `show_max` pool of the most
attended tokens rather than uniformly from the masked set. One required
deviation: the reference simply unmasks the hints, so its realized ratio drops
below the nominal one; the port pulls in the next most-attended patches so the
budget stays exactly `k` and the arm remains ratio-matched with every other.

`attmask_low` is not ported. It is subsumed by the `inverted` control, which
does the same thing to any learned policy.

## What it needs

DINO's dependencies: torch, torchvision, timm. No pins, so the existing `bound`
environment is worth trying first. ImageNet-scale pretraining as written.
