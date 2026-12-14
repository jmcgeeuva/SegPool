# External baseline repositories

Reference implementations, cloned and pinned. They are **not** vendored into the
training code and nothing here is imported by `models/` or `engine/`.

The distinction matters:

- **These repos** produce *reference numbers* under their authors' own recipes.
  They answer "does my implementation reproduce what the paper reports".
- **The ports in `models/masking/prior.py`** produce *comparison numbers* under
  matched conditions -- same encoder, same decoder, same r(t) schedule, same
  data, same seeds. They answer "is my policy better than theirs", which is the
  question the study is actually about.

A number from column one cannot be compared with a number from column two, and
the paper should not put them in the same table.

`notes/` has one file per repo recording what the method is, what it
needs, how it differs from this project, and whether it actually stands up.

## Status

| repo | commit | usable? |
|---|---|---|
| [adios](notes/adios.md)     | `21c6f23` | Needs its own env (torch 1.9.1 / PL 1.4.7). Highest priority. |
| [attmask](notes/attmask.md) | `9f62061` | Most tractable. DINO-based, modern torch. |
| [hpm](notes/hpm.md)         | `c15ae90` | Standard MAE codebase; should run with light pinning. |
| [semmae](notes/semmae.md)   | `95b39ff` | Blocked on a part-segmentation preprocessing stage. |
| [cl-mae](notes/cl-mae.md)   | `2a72773` | MAE codebase; runnable. |
| AutoMAE                       | —         | **No official repository found.** See below. |

## AutoMAE

Chen et al., *Improving Masked Autoencoders by Learning Where to Mask*
(arXiv:2303.06583). A GitHub API search over names, descriptions and READMEs
returned no repository from the authors; the only hits were third-party
aggregations that re-host other methods' code. Per the project brief, this is
noted and not pursued further.

It remains the closest published method to this project on the mechanism:
Gumbel-Softmax linking an adversarially trained mask generator to mask-guided
image modelling. The relevant comparison can still be made in the write-up
against the paper's reported numbers, with the usual caveat that they come from
a different recipe.

## Re-cloning

Clones are gitignored (`baselines/*/`, with the READMEs kept). To restore:

```bash
cd baselines
git clone https://github.com/YugeTen/adios          adios   && git -C adios   checkout 21c6f23
git clone https://github.com/gkakogeorgiou/attmask  attmask && git -C attmask checkout 9f62061
git clone https://github.com/Haochen-Wang409/HPM    hpm     && git -C hpm     checkout c15ae90
git clone https://github.com/ucasligang/SemMAE      semmae  && git -C semmae  checkout 95b39ff
git clone https://github.com/ristea/cl-mae          cl-mae  && git -C cl-mae  checkout 2a72773
```

The HPM clone carries our changes (SegPool, shape controls, evaluation fixes). They are saved as patches on
upstream `c15ae90`; from `baselines/`:

```bash
git -C hpm checkout -b segpool-tip && git -C hpm am ../patches/hpm/*.patch
```

After changing the clone, commit there and re-export from the repo root:
`git -C baselines/hpm format-patch --zero-commit -o "$PWD/baselines/patches/hpm" c15ae90..HEAD`.

ADE20K uses an unmodified mmsegmentation; the converter and config in `seg/` are ours:

```bash
git clone https://github.com/open-mmlab/mmsegmentation seg/mmsegmentation && git -C seg/mmsegmentation checkout v0.30.0
```
