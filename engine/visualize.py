"""Mask and reconstruction visualisation.

The figure this produces -- image, mask overlay, masked input, reconstruction,
in a row per sample -- is what makes a masking policy legible. A table of
numbers cannot show that a learned mask lands on the object and a random one
does not.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # headless: these run on compute nodes with no display
import matplotlib.pyplot as plt
import numpy as np
import torch

from data.datasets import IMAGENET_MEAN, IMAGENET_STD
from models.patchify import patchify, unpatchify, unpatchify_scalar


def denormalize(images: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images.device).view(1, 3, 1, 1)
    return (images * std + mean).clamp(0, 1)


#: Standardised patches are drawn on one fixed scale, +-STANDARDISED_RANGE sigma
#: -> [0, 1], identical for target and prediction so they compare pixel for
#: pixel. 0 (the patch's own mean) is mid-grey.
STANDARDISED_RANGE = 2.5
#: Visible patches in the prediction panel: the model predicted nothing there.
VISIBLE_SHADE = 0.12


def _standardised_rgb(patches: torch.Tensor, patch_size: int,
                      grid_size: tuple[int, int]) -> torch.Tensor:
    image = unpatchify(patches.float(), patch_size, grid_size)
    return (0.5 + image / (2 * STANDARDISED_RANGE)).clamp(0, 1).cpu()


@torch.no_grad()
def mask_figure(images: torch.Tensor, is_masked: torch.Tensor,
                prediction: torch.Tensor | None, patch_size: int,
                grid_size: tuple[int, int],
                patch_mean: torch.Tensor | None = None,
                patch_std: torch.Tensor | None = None,
                max_samples: int = 6, title: str = ""):
    """Build the image / mask / masked-input / target / prediction figure.

    Under norm_pix_loss the decoder predicts each patch STANDARDISED by that
    patch's own mean and std, (x - mu) / sigma, and never predicts mu or sigma.
    Its output is therefore not an image. The old column turned it into one with
    the TARGET's mu and sigma -- `patch_mean`/`patch_std` from the forward --
    which hands every hidden patch its true average colour and contrast. That
    leak alone renders a recognisable 14x14 thumbnail: predicting all zeros
    scored 18.2 dB masked PSNR on STL-10, against 18.7 for a model three epochs
    in, so the column showed the leak, not the decoder.

    So under norm_pix_loss the prediction is shown in the space the loss judges
    it in, next to the target standardised the same way (`patch_mean`/
    `patch_std` are used for the TARGET only), on one fixed scale. Visible
    patches are blanked in the prediction panel -- the model was given them.
    Each row's caption is the masked-patch L1 against what predicting nothing
    (all zeros) would score. Without norm_pix_loss the prediction IS an image
    and is composited with the visible patches as before; nothing is borrowed.
    """
    num = min(max_samples, images.shape[0])
    images = images[:num].float()
    is_masked = is_masked[:num].float()
    rgb = denormalize(images).cpu()

    pixel_mask = unpatchify_scalar(is_masked, patch_size, grid_size).cpu()
    masked_input = rgb * (1 - pixel_mask)
    # Grey rather than black for the hidden region: black reads as image content.
    masked_input = masked_input + pixel_mask * 0.5

    columns = [("image", rgb), ("mask", pixel_mask.repeat(1, 3, 1, 1)),
               ("masked input", masked_input)]

    captions: dict[int, str] = {}                # row -> caption under the last panel
    if prediction is not None:
        pred = prediction[:num].float()
        if patch_mean is not None and patch_std is not None:
            # The target exactly as build_target standardises it. The statistics
            # touch the TARGET only; the prediction is drawn untouched.
            target = ((patchify(images, patch_size) - patch_mean[:num].float())
                      / patch_std[:num].float())
            columns.append(("target, standardised",
                            _standardised_rgb(target, patch_size, grid_size)))
            predicted = _standardised_rgb(pred, patch_size, grid_size)
            columns.append(("prediction, masked only",
                            predicted * pixel_mask + VISIBLE_SHADE * (1 - pixel_mask)))

            hidden = is_masked.to(pred.device)
            count = hidden.sum(1).clamp_min(1)
            l1 = ((pred - target).abs().mean(-1) * hidden).sum(1) / count
            nothing = (target.abs().mean(-1) * hidden).sum(1) / count
            for row in range(num):
                captions[row] = f"L1 {float(l1[row]):.3f}  (predict-nothing {float(nothing[row]):.3f})"
        else:
            # Plain pixel loss: the prediction is already an image. Visible
            # patches come from the original, as at evaluation time.
            pred_img = denormalize(unpatchify(pred, patch_size, grid_size)).cpu()
            columns.append(("reconstruction", rgb * (1 - pixel_mask) + pred_img * pixel_mask))

    fig, axes = plt.subplots(num, len(columns),
                             figsize=(2.1 * len(columns), 2.2 * num), squeeze=False)
    for row in range(num):
        for col, (name, tensor) in enumerate(columns):
            ax = axes[row][col]
            ax.imshow(tensor[row].permute(1, 2, 0).numpy().clip(0, 1))
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(name, fontsize=9)
        if row in captions:
            axes[row][-1].set_xlabel(captions[row], fontsize=6.5)
    if title:
        fig.suptitle(title, fontsize=10)
    # Half an inch for the suptitle, or it lands on the first row's headings.
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    return fig


def region_sizes(labels: torch.Tensor, patch_size: int) -> np.ndarray:
    """Area of every region of one (H, W) label map, in patches."""
    counts = torch.bincount(labels.reshape(-1).long()).cpu().numpy()
    return counts[counts > 0] / patch_size ** 2


def _region_boundaries(labels: np.ndarray) -> np.ndarray:
    """Pixels whose right or lower neighbour lies in another region."""
    edge = np.zeros(labels.shape, dtype=bool)
    edge[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    edge[:-1, :] |= labels[:-1, :] != labels[1:, :]
    return edge


@torch.no_grad()
def segpool_figure(images: torch.Tensor, labels: torch.Tensor | None, is_masked: torch.Tensor,
                   loss: torch.Tensor, target: torch.Tensor | None,
                   target_valid: torch.Tensor | None,
                   patch_size: int, shrinkage: float = 1.0, segmenter: str = "",
                   max_samples: int = 8, title: str = "", clip_quantile: float | None = None):
    """What segpool trains against, one row per image, five panels:

        image | regions | mask | L_rec on masked patches | target G

    Without a segmentation (`labels` and `target` None -- every source but
    segpool) only the panels that exist without one are drawn:

        image | L_rec on masked patches

    so a random run's loss profile can be set beside a segpool run's.

    Panel 4 greys out visible patches: the encoder saw them, so their error is
    not a measurement. Panel 5 is panel 2's regions merged with panel 4's
    losses -- each region's mean over its masked pixels, average-pooled back to
    patches, then blended with each masked patch's own loss by `shrinkage`.
    Panels 4 and 5 share one colour scale, the measured range rather than zero
    up: early in training every loss sits in a narrow band, and a 0-based scale
    would paint both flat.

    `clip_quantile` (e.g. 0.99) caps that scale at the quantile of the masked
    losses instead of their max, for losses with a heavy tail -- raw-pixel MSE
    (no norm_pix_loss), where a few patches would otherwise paint every other
    panel black. Clipped cells take the top colour; the colour bars are drawn
    with an arrow and the suptitle states the cap. None (default) = min..max.

    Drawn by scripts/segpool_pass.py, and at the end of every segpool epoch for
    that epoch's last training batch (engine/pretrain._log_segpool).
    """
    num = min(max_samples, images.shape[0])
    rgb = denormalize(images[:num].float()).permute(0, 2, 3, 1).cpu().numpy()
    segmented = labels is not None and target is not None and target_valid is not None
    is_masked = is_masked[:num].bool().cpu().numpy()
    loss = loss[:num].float().cpu().numpy()
    if segmented:
        labels = labels[:num].cpu().numpy()
        target = target[:num].float().cpu().numpy()
        target_valid = target_valid[:num].bool().cpu().numpy()

    grid = rgb.shape[1] // patch_size
    lines = range(patch_size, rgb.shape[1], patch_size)
    measured_all = loss[is_masked]
    low, peak = ((float(measured_all.min()), float(measured_all.max()))
                 if measured_all.size else (0.0, 1.0))
    extend = "neither"
    if clip_quantile is not None and measured_all.size:
        capped = float(np.quantile(measured_all, clip_quantile))
        if capped < peak:
            title = (f"{title}\n" if title else "") + (
                f"L_rec / G colour capped at p{100 * clip_quantile:g} of masked L_rec = "
                f"{capped:.3g} (max {peak:.3g}); brighter cells are clipped")
            peak, extend = capped, "max"
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("#9aa0a6")                      # no value, not a low value
    name = segmenter or "segmentation"

    # Column of the loss panel, and how many leading columns get the patch grid.
    loss_col, gridded = (3, 3) if segmented else (1, 1)
    fig, axes = plt.subplots(num, 5 if segmented else 2,
                             figsize=(17 if segmented else 7.2, 3.4 * num), squeeze=False)
    for r in range(num):
        axes[r][0].imshow(rgb[r])
        axes[r][0].set_title(f"image {r}", fontsize=8)

        measured = np.where(is_masked[r], loss[r], np.nan).reshape(grid, grid)
        im3 = axes[r][loss_col].imshow(np.ma.masked_invalid(measured), cmap=cmap,
                                       vmin=low, vmax=peak, interpolation="nearest")
        axes[r][loss_col].set_title("L_rec per patch\nmasked only; visible = grey", fontsize=8)
        fig.colorbar(im3, ax=axes[r][loss_col], fraction=0.046, extend=extend)

        if not segmented:
            _grid_and_ticks(axes[r], lines, gridded)
            continue

        ids = labels[r]
        colours = np.random.default_rng(0).random((int(ids.max()) + 1, 3))
        mask_px = np.kron(is_masked[r].reshape(grid, grid),
                          np.ones((patch_size, patch_size))).astype(bool)

        regions = colours[ids]
        regions[_region_boundaries(ids)] = 1.0
        axes[r][1].imshow(regions)
        sizes = region_sizes(torch.as_tensor(ids), patch_size)
        axes[r][1].set_title(f"{name} regions: {len(sizes)} ({int((sizes >= 1).sum())} >= 1 patch)\n"
                             f"median {np.median(sizes):.1f}p, largest {sizes.max():.0f}p",
                             fontsize=8)

        shown = rgb[r].copy()
        shown[mask_px] = 0.5 * shown[mask_px] + 0.25
        axes[r][2].imshow(shown)
        axes[r][2].set_title(f"learned mask\n{int(is_masked[r].sum())}/{grid * grid} "
                             f"masked (greyed)", fontsize=8)

        pooled = np.where(target_valid[r], target[r], np.nan).reshape(grid, grid)
        im4 = axes[r][4].imshow(np.ma.masked_invalid(pooled), cmap=cmap,
                                vmin=low, vmax=peak, interpolation="nearest")
        axes[r][4].set_title(f"segpool target G, shrinkage={shrinkage:g}\n"
                             f"defined on {int(target_valid[r].sum())}/{grid * grid} patches",
                             fontsize=8)
        fig.colorbar(im4, ax=axes[r][4], fraction=0.046, extend=extend)

        _grid_and_ticks(axes[r], lines, gridded)

    if title:
        fig.suptitle(title, fontsize=10)
    # Reserve a fixed half inch for the suptitle; tight_layout alone lets it
    # land on the first row's panel titles. A second title line needs more.
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.7 if "\n" in title else 0.5) / fig.get_figheight()))
    return fig


def _grid_and_ticks(row, lines, gridded: int) -> None:
    """Patch-grid lines over the first `gridded` panels of a row; no ticks on any."""
    for c, ax in enumerate(row):
        if c < gridded:
            for g in lines:
                ax.axhline(g - 0.5, color="w", lw=0.3, alpha=0.5)
                ax.axvline(g - 0.5, color="w", lw=0.3, alpha=0.5)
        ax.set_xticks([]); ax.set_yticks([])


@torch.no_grad()
def frequency_figure(frequency_map: torch.Tensor, grid_size: tuple[int, int],
                     ratio_target: float, title: str = ""):
    """Per-patch masking frequency as a heatmap over the patch grid.

    A uniform map at r(t) is what random masking gives. Structure in this map is
    the policy expressing a spatial preference; a near-binary map means it has
    fixated on a fixed set of positions regardless of content.
    """
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    grid = frequency_map.reshape(*grid_size).cpu().numpy()
    image = ax.imshow(grid, cmap="magma", vmin=0.0, vmax=1.0)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{title}\nper-patch mask freq (r(t)={ratio_target:.2f})", fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig
