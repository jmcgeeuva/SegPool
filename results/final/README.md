# Final results (Asilomar poster)

A frozen snapshot of every result the SegPool poster
(`results/poster/segpool_poster.pptx`) uses, plus the transfer study behind its
robustness panel. Copied from `/scratch` (which is purged) by `snapshot.py`;
`results/poster/collect.py` reads only from here.

```bash
~/.conda/envs/bound/bin/python results/final/snapshot.py   # refresh from /scratch (re-copies, rewrites MANIFEST.tsv)
~/.conda/envs/bound/bin/python results/poster/collect.py   # -> results/poster/poster_data.json
node results/poster/build_poster.js                        # -> results/poster/segpool_poster.pptx (env: see build_poster.js)
```

`MANIFEST.tsv` lists every copied file with its original path and sha256, and
every large artefact left on `/scratch` (checkpoints, cached features) with its
path, size and mtime.

## Layout

| Folder | What | Poster panel |
|---|---|---|
| `orig_stl10/{mae,hpm,segpool}/` | Inside HPM's **original code**: ViT-B/16, STL-10 unlabeled, 500 epochs, one pretraining seed. Encoders converted by `scripts/convert_hpm_orig.py`. | A, C, Conclusion |
| `ours_stl10/{random,hpm,segpool}/` | Same comparison in **this repo's pipeline** (`segpool` = `curriculum500_fix`). | B |
| `imagenet1k/{random,curriculum}/` | This pipeline on ImageNet-1k, 200 epochs. | D |
| `poster/` | The finished poster (`.pptx`), a PDF preview rendered with LibreOffice, and the `poster_data.json` it was built from. Copied by hand after each build. | — |

Inside each arm:

| Subfolder | Contents |
|---|---|
| `pretrain/` | pretraining config / launch args / metrics, or the original code's `*_log.txt` |
| `probe_epochNNNN/` | `main.py eval`: frozen linear probe + kNN (k=20) on CIFAR-10/100, Flowers102 (`summary.json`; final-epoch `top1` is what the poster reports) |
| `finetune_<ds>_seed<k>/` | full fine-tune, one folder per seed |
| `transfer_cifar100_flowers/` | `scripts/transfer_suite.py`: full / low-shot / occlusion (pixel + token-drop) on CIFAR-100, Flowers102 |
| `transfer_finegrained/` | the same suite on CUB-200, Stanford Cars, FGVC-Aircraft, Oxford Pets (occlusion on CUB and Cars) |

## Headline numbers

Original code, epoch 499, frozen linear probe (top-1 %):

| | C10 | C100 | Flowers | Fine-tune C100 (3 seeds) |
|---|---|---|---|---|
| MAE | 79.1 | 54.5 | 60.7 | 78.88 ± 0.06 |
| HPM | 81.6 | 57.0 | 65.9 | 81.39 ± 0.20 |
| SegPool | 81.2 | 58.3 | 67.2 | 81.12 ± 0.10 |

Token-drop occlusion (occluded patch tokens removed before the encoder, as in
MAE pretraining; probe fit on clean features), SegPool − HPM linear probe:
CIFAR-100 −0.2 clean → +4.9 with a 50% block hidden; Flowers +1.8 clean → +4.1 (4.15).

## Caveats

- One pretraining seed per method; fine-tune spreads are over fine-tune seeds only.
- `transfer_suite` uses centre-crop features for BOTH probe splits, so its "full"
  numbers differ slightly from `probe_epochNNNN` (which augments the probe's
  training split).
- Pixel (mean-colour) occlusion is kept for completeness but is out of
  distribution for MAE-style encoders; report token-drop.
