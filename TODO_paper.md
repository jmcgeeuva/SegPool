# Asilomar 2026 paper: to-do when resuming

Status at pause (2026-10-10): the poster is done
(`results/final/poster/segpool_poster.pptx`, title "Beyond Random: Learned Image
Masking Policies"). The full paper is due in **December 2026**; confirm the exact
date and page limit in the Asilomar author kit. Everything the poster uses is
frozen in `results/final/` (see its README); the raw runs are on `/scratch`,
which is purged.

**Where things stand (one pretraining seed per method):**
- SegPool and HPM both clearly beat MAE and random masking.
- SegPool vs HPM is a tie on clean evaluation (fine-tune, low-shot, most frozen
  probes), mixed on fine-grained (ahead on Flowers/CUB, behind on Aircraft/Pets),
  and **ahead when large parts of the image are hidden**: token-drop occlusion,
  +4.9 pp CIFAR-100 and +4.1 pp Flowers at 50% hidden.
- That occlusion result is the paper's best claim and the one most in need of
  seeds and controls.

Cost reference: one original-code STL-10 500-epoch run is about 60 single-GPU
hours (five chained 12 h links of `scripts/slurm/hpm_orig_pretrain.sbatch`). One
ImageNet-1k 200-epoch arm took about 3 days on 4 GPUs.

---

## 0. Before anything else (housekeeping)

- [ ] **Commit `learnable_masks`.** Nothing has been committed since Sep 11: the
      poster, `results/final/`, `scripts/transfer_suite.py`, the fine-grained
      datasets and SAM2/segpool changes are all only in the working tree.
- [ ] **Copy checkpoints off `/scratch`.** `results/final/MANIFEST.tsv` lists every
      checkpoint the results came from (`on_scratch` rows). At minimum keep the
      epoch-499 original-code encoders (`/scratch/tkg5kq/unimask_runs/external/hpm_orig/*/converted_epoch0499.pt`)
      and the ImageNet epoch-199 checkpoints.
- [ ] Re-run `results/final/snapshot.py` after any new result lands, so the
      snapshot stays the single source of truth.

## 1. More pretraining seeds (highest priority)

Every comparison rests on one pretraining seed. Spreads reported so far come
only from fine-tune seeds or probe subsets.

- [ ] Original code, STL-10, 500 epochs: **MAE, HPM, SegPool × seeds 1, 2**
      (6 runs ≈ 360 GPU-h). Convert with `scripts/convert_hpm_orig.py`, then
      rerun the probe evals, the CIFAR fine-tunes and `transfer_suite.py`
      (`--lowshot --occlusion --occlusion-mode both`) per seed.
- [ ] Report mean ± sd **over pretraining seeds**, and a paired test on the
      SegPool − HPM gap (same seeds, same occluders); `scripts/aggregate.py`
      already refuses single-seed numbers.
- [ ] Decide whether "ours" pipeline (`ours_stl10`) and ImageNet-1k also get seeds,
      or are presented explicitly as single-seed supporting evidence. ImageNet seeds
      are expensive (~3 days × 4 GPUs each).

## 2. More baselines

Matched-condition ports already exist in this repo (`python main.py --list-sources`);
external repos are cloned under `baselines/` (see `baselines/README.md`).

- [ ] **Shape controls**, needed to explain the occlusion result. Is SegPool's
      robustness from *learned object-level* selection, or just from masking
      contiguous regions?
  - [ ] `block` (BEiT-style blockwise) masking: same budget, contiguous, no learning.
  - [ ] **Random whole-SAM-segment masking** with no predictor. Not implemented yet;
        a small mask source over the cached segmentations.
  - [ ] SegPool with **non-SAM regions** (SLIC superpixels or a fixed grid) in
        place of SAM 2: does the gain need SAM 2's semantics?
- [ ] **Prior work under matched conditions:** `attmask_high` / `attmask_hint`
      (ported), plus ADIOS and SemMAE. Both reference repos are cloned; ADIOS
      needs its own env, SemMAE is blocked on part-segmentation preprocessing
      (`baselines/notes/`).
- [ ] **Controls already implemented, never run on the final setup:**
      `random_param_matched`, `permuted`, `inverted`.
- [ ] AutoMAE has no official code: compare against its reported numbers in the
      text only, labelled as a different recipe.

## 3. Strengthen the robustness claim

- [ ] **Object-aligned occlusion.** CUB-200 ships ground-truth bird segmentations:
      hide the object vs an equal area of background. This tests "robust when
      objects are hidden" literally; the centre-block occluder is only a proxy.
- [ ] **More occlusion draws** (seeds) per level, and occlusion on the **STL-10
      test set** (the pretraining domain, so no resolution confound) and on
      **ImageNet-val for the ImageNet models** (needs §4's val loader).
- [ ] **Token-drop for the in-house pipeline.** `ours_stl10` encoders were trained
      with a mask *token*, not token dropping, so their in-distribution occlusion
      is mask-token replacement. Add an `--occlusion-mode masktoken` to
      `transfer_suite.py` before evaluating those checkpoints.
- [ ] Report pixel (mean-colour) occlusion only as a caveat: it is out of
      distribution for MAE-style encoders and gave contradictory results
      (SegPool far better on Flowers, far worse on CIFAR-100).

## 4. Evaluation gaps

- [ ] **Probe protocol sensitivity.** With an augmented probe-training split
      (`main.py eval`, the poster's numbers) SegPool leads HPM on CIFAR-100
      (+1.3 linear, +2.5 kNN). With centre crops (`transfer_suite.py`) HPM is
      slightly ahead (−0.2, −0.8). Pick one protocol for the paper, or report both
      and test crop invariance directly: fit on centre crops, score on
      random-resized crops at several scales.
- [ ] **ImageNet-1k validation split.** `data/datasets.py` has no `imagenet1k`
      `val` (kagglehub's val folder is flat and labelled by a CSV). The standard
      IN-1k linear probe needs it.
- [ ] **Dense transfer.** `tasks/segmentation.py` is a stub. A frozen linear
      segmentation probe on VOC is the natural test of object-level features. Note
      that SAM 2 supervision makes a segmentation win partly expected; say so.
- [ ] **Fine-grained follow-up.** HPM wins Aircraft (−3.3) and Pets (−2.5).
      Hypothesis to check: large uniform SAM regions (sky, plain backgrounds) get
      a flat pooled target and are mis-ranked. Look at region-size statistics per
      dataset, or try `shrinkage` < 1.

## 5. Ablations for the paper

- [ ] `shrinkage` λ (0 = HPM's per-patch target, 0.5 = poster, 1 = flat inside a region).
- [ ] `segment_blend` β schedule (how segment-shaped the selected mask is).
- [ ] α ramp (easy → hard curriculum) and the masking ratio.
- [ ] Cost: SAM 2 precompute is ~6.4 s/image (ImageNet-1k cache 464 GB at 375 px).
      Report it, and the unsupervised-region alternative from §2 if it works.

## 5b. Poster feedback (Asilomar, Oct 2026)

Suggestions from people at the poster, 2026-11-24. Scripts: `scripts/dump_predictor_maps.py` (stage 1,
hpm_orig env) -> `scripts/saliency_compare.py` (stage 2, bound env). Outputs in
`/scratch/tkg5kq/unimask_runs/analysis/` (scratch is purged: snapshot into `results/final/` when final).

- [~] **Compare the predictor output to Grad-CAM.** Grad-CAM of an ImageNet ResNet-50 (top-1 class) vs the
      HPM and SegPool predictor maps on 256 fixed STL-10 images; Spearman, top-25% IoU, and Spearman with
      the centre prior partialled out (a plain centre map beats every learned map against Grad-CAM, so
      the centre control is required).
- [~] **Cosine similarity of CLS to the patches with DINOv3.** Done as a reference map with DINOv2-reg as
      a stand-in. **DINOv3 is gated on Hugging Face:** accept the licence for
      `facebook/dinov3-vitb16-pretrain-lvd1689m` and `huggingface-cli login`, then rerun stage 2 with
      `--dino dinov3`. The same CLS-patch cosine on our own encoders is also reported, but MAE puts no loss
      on CLS, so mean-patch-token cosine ("GAP-cos") is reported alongside.
- [~] **Add the reconstructed image.** The poster's SegPool figure had no reconstruction (and no predictor
      map). `saliency_figure_*.png` has image | SAM 2 | HPM predictor | SegPool predictor | Grad-CAM |
      DINO CLS-cos | mask | reconstruction. Use it (or a trimmed version) as the paper's qualitative figure.

## 6. Writing

- [ ] Related work: MAE, HPM, AttMask, ADIOS, SemMAE, AutoMAE, CL-MAE, SAM 2.
- [ ] State the SAM 2 supervision caveat up front (it is on the poster's Limits line).
- [ ] Reconcile the title "Beyond Random: Learned Image Masking Policies" with the
      method name (the poster's subtitle and Method panel still say SegPool).
- [ ] Figures: reuse `results/poster/assets/` and the transfer-suite JSONs.

---

### Tooling notes for future me

- Poster build: `python results/final/snapshot.py` → `python results/poster/collect.py`
  → `node results/poster/build_poster.js`, with
  `PATH=/apps/software/standard/core/nodejs/24.5.0/bin:$PATH`,
  `PPTX_SKILL_DIR=<synced pptx skill>`, `NODE_PATH=results/poster/node_modules`.
- Rendering: the system LibreOffice cannot open .pptx. A working copy is the
  Apptainer sandbox `/scratch/tkg5kq/envs/lo_sandbox` (on scratch, so it may be
  purged): `PROOT_NO_SECCOMP=1 apptainer exec --bind <dir> /scratch/tkg5kq/envs/lo_sandbox soffice --headless --convert-to pdf ...`
  with `apptainer` from `/apps/software/standard/core/apptainer/1.5.0/bin`.
- Datasets live under `/standard/eng_vivastorage/unimodal_masking/datasets`;
  stage new ones with `python -m data.prepare.fetch <name>`.
