"""Pascal VOC semantic segmentation transfer -- plumbing only.

This is registered in the dataset registry and in the evaluation task registry,
and it raises. That is deliberate: the hooks exist so that implementing it later
is one file rather than a refactor, and a stub that raises loudly is honest in a
way that a silently missing entry is not.

WHAT IT WILL DO

Semantic segmentation transfer is the evaluation that most directly tests the
claim that a learned mask finds objects. Linear probe and kNN measure whether the
representation is linearly separable by CLASS; they say nothing about whether it
carries OBJECT EXTENT. If the learned policy really concentrates on objects, the
representation should localise them, and dense prediction is where that shows up.

Sketch of the implementation:

  1. Data: torchvision.datasets.VOCSegmentation, VOC2012 trainaug (the 10582-image
     SBD-augmented train split, not the 1464-image base train split -- every
     comparable number in the literature uses trainaug), evaluated on val (1449).
  2. Head: a linear or light FPN head on the frozen ViT's patch tokens, upsampled
     to input resolution. Frozen backbone first, since a finetuned backbone
     measures the finetuning recipe as much as the pretrained features.
  3. Metric: mean IoU over the 21 classes, ignore_index=255 for the void border.
  4. Protocol: same n_seeds as everything else, reported as mean +/- std.

WHY IT IS NOT IMPLEMENTED NOW

Dense prediction adds a head, a loss, a resize policy for the label map, and a
metric, none of which are shared with the classification path -- and none of
which affect the pretraining comparison this project is about. It is additive.
"""

from __future__ import annotations

from pathlib import Path

#: Consumed by engine/eval.py's task registry. Flipping this to True requires
#: implementing the two functions below and nothing else.
IMPLEMENTED = False


def build_voc_segmentation(split: str, transform, root: Path | None = None):
    raise NotImplementedError(
        "Pascal VOC segmentation transfer is not implemented -- this is an "
        "intentional stub with the plumbing already wired.\n"
        "To implement: torchvision.datasets.VOCSegmentation on the VOC2012 "
        "trainaug split (10582 images) evaluated on val (1449), with a linear "
        "or light FPN head over the frozen ViT's patch tokens and mean IoU over "
        "21 classes at ignore_index=255. See the module docstring in "
        "tasks/segmentation.py for the full sketch and the rationale."
    )


def evaluate_segmentation(model, cfg, **kwargs):
    raise NotImplementedError(
        "Segmentation evaluation is not implemented. The task is registered in "
        "engine/eval.py so that adding it requires implementing this function "
        "and setting tasks.segmentation.IMPLEMENTED = True, with no change to "
        "the evaluation driver, the config schema, or the aggregation script."
    )
