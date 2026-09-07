# SemMAE — Semantic-Guided Masking

Li, Wang, Xie, Ma, Li, Zhang, Ye, Chen, Wang. *SemMAE: Semantic-Guided Masking
for Learning Masked Autoencoders*, NeurIPS 2022.
<https://github.com/ucasligang/SemMAE> @ `95b39ff`

## What it is

Two stages. First, learn *part* segmentations of objects without labels (via a
StyleGAN-based part-learning stage). Second, mask patches guided by those part
maps under an easy-to-hard schedule — masking within parts first, then across
parts.

## How it differs from this project

The masking signal comes from a **separate, previously trained model**, not from
the encoder being pretrained. That places it in a different family: it is closer
to `attmask` (a policy over an externally supplied signal) than to the learned
generators here, except that the external signal is a whole extra training
pipeline rather than a readout of the encoder's own attention.

It is the strongest available version of the "learned masks find objects" claim
that this project's Pascal VOC segmentation transfer is meant to test — SemMAE
gets object extent by construction, and this project would have to discover it.

## What it needs — and why it is blocked

The pretraining entry point is `main_pretrain_setting3.py`, which expects
ImageNet **already processed into part masks plus pixel values** (see "Process
ImageNet dataset (including part mask and pixel values)" in the upstream README).
That preprocessing is the first stage of the method and is not a quick step: it
requires running the part-learning pipeline over ImageNet before any masked
autoencoder training can start.

No requirements.txt.

**Assessment: not worth fighting for this project.** The preprocessing stage is
a project in itself, and SemMAE is not the closest competitor — HPM and ADIOS
are. Recorded here so the decision is on the record rather than an omission.
