"""Evaluation: linear probe, kNN, reconstruction fidelity, and the task registry.

Priority order, deliberately:

  1. linear probe   -- the headline. What the representation makes linearly
                       separable is the standard measure of MIM quality.
  2. kNN            -- no fitted parameters, so it cannot be rescued by a probe
                       recipe. A useful check that the probe result is real.
  3. finetune       -- see engine/finetune.py
  4. PSNR / SSIM    -- SUPPORTING ONLY. Reconstruction fidelity is a poor proxy
                       for representation quality in masked image modelling: a
                       model can reconstruct pixels well and transfer badly, and
                       the metric is directly sensitive to the mask ratio, which
                       varies over training here by design. Computed and
                       plotted; never led with.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.datasets import build_dataset, num_classes
from models.patchify import unpatchify

EVAL_TASKS: Dict[str, Callable] = {}


def register_eval_task(name: str):
    def wrap(fn: Callable) -> Callable:
        EVAL_TASKS[name] = fn
        return fn
    return wrap


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #

@torch.no_grad()
def extract_features(encoder, loader: DataLoader, device: torch.device,
                     pool: str = "cls", amp_dtype=torch.bfloat16):
    """Frozen features for a whole split. Returns (features, labels) on CPU.

    No masking anywhere in this path: the mask is a pretraining-time device, and
    evaluating through it would measure the policy twice.
    """
    encoder.eval()
    features, labels = [], []
    for batch in loader:
        images, target = batch[0].to(device, non_blocking=True), batch[1]
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None
                            and device.type == "cuda"):
            encoded = encoder(images)
            pooled = encoder.pool(encoded, mode=pool)
        features.append(pooled.float().cpu())
        labels.append(torch.as_tensor(target).cpu())
    return torch.cat(features), torch.cat(labels)


# --------------------------------------------------------------------------- #
# Probes
# --------------------------------------------------------------------------- #

def linear_probe(train_features: torch.Tensor, train_labels: torch.Tensor,
                 val_features: torch.Tensor, val_labels: torch.Tensor,
                 n_classes: int, epochs: int = 100, lr: float = 1e-3,
                 weight_decay: float = 0.0, batch_size: int = 1024,
                 device: torch.device | None = None, probe_seed: int = 0) -> dict:
    """Linear classifier on frozen, pre-extracted features.

    Features are standardised with the TRAINING split's statistics only. Using
    the pooled statistics of both splits leaks the evaluation set into the
    normalisation, which inflates probe accuracy by a small but very
    reproducible amount -- exactly the size of the effect this project is trying
    to measure.

    `probe_seed` reseeds immediately before the classifier is built, so the
    probe's initialisation and batch order do not depend on how much RNG the
    model construction happened to consume first. Without it, evaluating the SAME
    checkpoint under two mask sources gave 0.3751 and 0.3759 -- the generators
    differ in parameter count, so they leave the global RNG in different states.
    That is noise of the same order as the effect being measured, injected by the
    measuring instrument.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(probe_seed)
    torch.cuda.manual_seed_all(probe_seed)
    mean, std = train_features.mean(0, keepdim=True), train_features.std(0, keepdim=True)
    std = std.clamp_min(1e-6)
    train_x = ((train_features - mean) / std).to(device)
    val_x = ((val_features - mean) / std).to(device)
    train_y, val_y = train_labels.to(device), val_labels.to(device)

    classifier = torch.nn.Linear(train_x.shape[1], n_classes).to(device)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best = 0.0
    for _ in range(epochs):
        classifier.train()
        perm = torch.randperm(train_x.shape[0], device=device)
        for start in range(0, perm.numel(), batch_size):
            idx = perm[start:start + batch_size]
            loss = F.cross_entropy(classifier(train_x[idx]), train_y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
        classifier.eval()
        with torch.no_grad():
            accuracy = (classifier(val_x).argmax(-1) == val_y).float().mean().item()
        best = max(best, accuracy)
    return {"linear_probe/top1": accuracy, "linear_probe/best_top1": best}


@torch.no_grad()
def knn_classify(train_features: torch.Tensor, train_labels: torch.Tensor,
                 val_features: torch.Tensor, val_labels: torch.Tensor,
                 n_classes: int, k: int = 20, temperature: float = 0.07,
                 device: torch.device | None = None, chunk: int = 512) -> dict:
    """Cosine-similarity weighted kNN, following the DINO evaluation protocol.

    Chunked over the query split: the full similarity matrix for ImageNet-100 is
    130k x 5k floats, which is fine, but iNaturalist's is not.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_x = F.normalize(train_features.to(device), dim=-1)
    train_y = train_labels.to(device)
    val_x = F.normalize(val_features.to(device), dim=-1)
    val_y = val_labels.to(device)
    k = min(k, train_x.shape[0])

    correct = 0
    for start in range(0, val_x.shape[0], chunk):
        block = val_x[start:start + chunk]
        similarity = block @ train_x.T
        top_sim, top_idx = similarity.topk(k, dim=-1)
        weights = (top_sim / temperature).exp()
        neighbor_labels = train_y[top_idx]
        votes = torch.zeros(block.shape[0], n_classes, device=device)
        votes.scatter_add_(1, neighbor_labels, weights)
        correct += (votes.argmax(-1) == val_y[start:start + chunk]).sum().item()
    return {f"knn{k}/top1": correct / val_x.shape[0]}


# --------------------------------------------------------------------------- #
# Reconstruction fidelity (supporting metric only)
# --------------------------------------------------------------------------- #

def _gaussian_window(window_size: int, sigma: float, channels: int, device, dtype):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(0)
    window = (g.T @ g).expand(channels, 1, window_size, window_size).contiguous()
    return window


def ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11,
         sigma: float = 1.5, data_range: float = 1.0) -> torch.Tensor:
    """Per-image SSIM. Inputs (B, C, H, W) in [0, data_range]."""
    channels = pred.shape[1]
    window = _gaussian_window(window_size, sigma, channels, pred.device, pred.dtype)
    pad = window_size // 2
    mu_p = F.conv2d(pred, window, padding=pad, groups=channels)
    mu_t = F.conv2d(target, window, padding=pad, groups=channels)
    mu_p2, mu_t2, mu_pt = mu_p ** 2, mu_t ** 2, mu_p * mu_t
    sigma_p = F.conv2d(pred * pred, window, padding=pad, groups=channels) - mu_p2
    sigma_t = F.conv2d(target * target, window, padding=pad, groups=channels) - mu_t2
    sigma_pt = F.conv2d(pred * target, window, padding=pad, groups=channels) - mu_pt
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    numerator = (2 * mu_pt + c1) * (2 * sigma_pt + c2)
    denominator = (mu_p2 + mu_t2 + c1) * (sigma_p + sigma_t + c2)
    return (numerator / denominator).flatten(1).mean(-1)


@torch.no_grad()
def reconstruction_metrics(model, loader: DataLoader, device: torch.device,
                           epoch: int = 0, max_batches: int = 0) -> dict:
    """PSNR and SSIM of the reconstruction. PSNR over MASKED pixels only.

    Both are computed in [0, 1] RGB space: the prediction is returned from
    per-patch standardised space using the RAW patch statistics the model
    carries out of its forward pass, then the ImageNet normalisation is undone.

    An earlier version took those statistics from the model's `target`, which is
    itself already standardised -- so the inversion was a no-op and PSNR was
    measured on standardised values scaled by a stray constant. Every
    reconstruction number produced before this fix is wrong.

    Two caveats keep these as supporting metrics rather than headline ones:

    - Un-standardising the prediction hands it the target's own per-patch mean
      and standard deviation, which the model never predicted. The numbers are
      therefore optimistic by construction; `psnr_gain_over_leak` subtracts what
      predicting all zeros scores under the same leak, and is the one to report.
    - PSNR is measured over the masked region only, so it moves with the mask
      ratio. r(t) is shared across arms at a given epoch, which keeps an
      arm-to-arm comparison valid, but an epoch-to-epoch curve mixes fidelity
      with ratio.
    """
    from data.datasets import IMAGENET_MEAN, IMAGENET_STD
    from models.patchify import unpatchify_scalar

    model.eval()
    core = model.module if hasattr(model, "module") else model
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    total_psnr = total_ssim = total_mse = 0.0
    total_floor = 0.0
    count = 0
    for index, batch in enumerate(loader):
        if max_batches and index >= max_batches:
            break
        images = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(device)
        out = core(images, epoch=epoch)
        is_masked = out["mask_out"].is_masked.float()

        # Standardised patches -> normalised-image patches -> [0, 1] RGB images.
        pred = core.to_pixel_space(out["pred"].float(),
                                   out["patch_mean"], out["patch_std"])
        target = core.to_pixel_space(out["target"].float(),
                                     out["patch_mean"], out["patch_std"])
        pred_image = (unpatchify(pred, core.patch_size, core.grid_size) * std + mean).clamp(0, 1)
        target_image = (unpatchify(target, core.patch_size, core.grid_size) * std + mean).clamp(0, 1)

        # Per-image MSE over masked pixels only, in [0, 1] space, so PSNR against
        # a data range of 1.0 is the standard quantity rather than a rescaled one.
        pixel_mask = unpatchify_scalar(is_masked, core.patch_size, core.grid_size)
        squared_error = ((pred_image - target_image) ** 2 * pixel_mask).sum(dim=(1, 2, 3))
        counted = (pixel_mask.sum(dim=(1, 2, 3)) * pred_image.shape[1]).clamp_min(1.0)
        per_image_mse = squared_error / counted

        total_mse += float(per_image_mse.sum())
        total_psnr += float((10.0 * torch.log10(1.0 / per_image_mse.clamp_min(1e-10))).sum())
        total_ssim += float(ssim(pred_image, target_image).sum())

        # LEAK FLOOR. Under norm_pix_loss the un-standardisation hands the
        # prediction the TARGET's own per-patch mean and standard deviation, so
        # every patch gets the right average colour and contrast whatever the
        # decoder produced. The floor is what that leak scores on its own: an
        # all-zero prediction, every masked patch drawn as its true flat mean
        # colour. (Without norm_pix_loss zeros are the dataset-mean colour -- the
        # same "predict nothing" baseline, with no leak in it.)
        #
        # This used to substitute N(0, 1) noise, which is WORSE than predicting
        # nothing: it adds texture at the patch's own contrast on top of the
        # leak. That floor sat ~3 dB below the zero one and inflated the gain by
        # as much -- on STL-10, +3.3 dB reported where the model had earned +0.5.
        zeros = torch.zeros_like(out["pred"], dtype=torch.float32)
        floor_patches = core.to_pixel_space(zeros, out["patch_mean"], out["patch_std"])
        floor_image = (unpatchify(floor_patches, core.patch_size, core.grid_size)
                       * std + mean).clamp(0, 1)
        floor_se = ((floor_image - target_image) ** 2 * pixel_mask).sum(dim=(1, 2, 3))
        floor_mse = floor_se / counted
        total_floor += float((10.0 * torch.log10(1.0 / floor_mse.clamp_min(1e-10))).sum())
        count += images.shape[0]

    count = max(count, 1)
    psnr = total_psnr / count
    floor = total_floor / count
    return {
        "recon/psnr_masked": psnr,
        # What the decoder actually contributes, above the target-statistics leak.
        # Report THIS, not psnr_masked, whenever norm_pix_loss is on. Renamed
        # from psnr_noise_floor / psnr_gain when the floor changed, so numbers
        # logged against the old (too weak) floor cannot be mixed with these.
        "recon/psnr_leak_floor": floor,
        "recon/psnr_gain_over_leak": psnr - floor,
        "recon/ssim": total_ssim / count,
        "recon/mse_masked": total_mse / count,
    }


# --------------------------------------------------------------------------- #
# Task registry
# --------------------------------------------------------------------------- #

@register_eval_task("linear_probe")
def _task_linear_probe(encoder, cfg: dict, device: torch.device, **kwargs) -> dict:
    dataset_name = cfg["name"]
    loaders = _build_eval_loaders(cfg, device)
    train_features, train_labels = extract_features(encoder, loaders["train"], device,
                                                    pool=cfg.get("pool", "cls"))
    val_features, val_labels = extract_features(encoder, loaders["val"], device,
                                                pool=cfg.get("pool", "cls"))
    result = linear_probe(train_features, train_labels, val_features, val_labels,
                          n_classes=num_classes(dataset_name),
                          epochs=int(cfg.get("probe_epochs", 100)), device=device,
                          probe_seed=int(cfg.get("probe_seed", 0)))
    result.update(knn_classify(train_features, train_labels, val_features, val_labels,
                               n_classes=num_classes(dataset_name),
                               k=int(cfg.get("knn_k", 20)), device=device))
    return {f"{dataset_name}/{k}": v for k, v in result.items()}


@register_eval_task("segmentation")
def _task_segmentation(encoder, cfg: dict, device: torch.device, **kwargs) -> dict:
    """Pascal VOC semantic segmentation transfer. Registered, not implemented.

    The registration is the point: adding segmentation means implementing
    tasks/segmentation.py and nothing else -- no change to this driver, the
    config schema, or scripts/evaluation/aggregate.py.
    """
    from tasks import segmentation
    return segmentation.evaluate_segmentation(encoder, cfg, device=device, **kwargs)


def _build_eval_loaders(cfg: dict, device: torch.device) -> dict:
    img_size = int(cfg.get("img_size", 224))
    batch_size = int(cfg.get("batch_size", 256))
    workers = int(cfg.get("num_workers", 8))
    loaders = {}
    for split in ("train", "val"):
        dataset = build_dataset(cfg["name"], split=split, img_size=img_size,
                                root=cfg.get("root"))
        loaders[split] = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                    num_workers=workers, pin_memory=True)
    return loaders


def run_eval_tasks(encoder, tasks: list[dict], device: torch.device) -> dict:
    """Run every configured evaluation task, collecting results into one dict."""
    results: dict = {}
    for task_cfg in tasks:
        task = task_cfg.get("task", "linear_probe")
        if task not in EVAL_TASKS:
            raise KeyError(f"unknown eval task {task!r}. Registered: {sorted(EVAL_TASKS)}")
        results.update(EVAL_TASKS[task](encoder, task_cfg, device))
    return results
