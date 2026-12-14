"""Masked image modelling pretraining loop.

One loop for every arm. The mask source is a config string; nothing else in this
file knows or cares which one is active, which is what makes the arms
comparable. The diagnostics are not optional instrumentation bolted on -- the
per-epoch mask statistics and the collapse check run for every run, because the
question the project has to answer is about what the mask did over training, not
about the final loss.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset

from data.datasets import build_dataset
from engine.diagnostics import CollapseThresholds, MaskDiagnostics, MaskStability
from engine.logging import RunLogger
from engine.utils import (
    CosineWithWarmup, all_reduce_mean, configure_dataloader_sharing, is_main_process,
    load_checkpoint, save_checkpoint,
)
from engine.visualize import frequency_figure, mask_figure, segpool_figure
from models.mae import MaskedAutoencoder
from models.masking.schedule import LearnedFraction, Schedule, end_epoch_from_config
from models.patchify import patchify


def build_schedules(cfg: dict) -> tuple[Schedule, LearnedFraction]:
    """Construct r(t) and rho(t) ONCE, from one place.

    Both are handed to the model, which hands them to the mask generator
    whatever the generator turns out to be. That is the mechanism that keeps a
    learned arm and its random baseline on the same ratio: there is no code path
    in which they could receive different schedules.
    """
    epochs = int(cfg["train"]["epochs"])
    mask_cfg = cfg["mask"]
    ratio = Schedule.from_config(mask_cfg.get("ratio_schedule", {}), epochs, name="ratio")
    fraction_cfg = mask_cfg.get("learned_fraction_schedule")
    if fraction_cfg is None:
        learned_fraction = LearnedFraction.default(epochs)
    else:
        learned_fraction = LearnedFraction(
            start=float(fraction_cfg.get("start", 1.0)),
            final=float(fraction_cfg.get("final", 1.0)),
            warmup_epochs=int(fraction_cfg.get("warmup_epochs", 0)),
            total_epochs=epochs,
            name="learned_fraction",
            end_epoch=end_epoch_from_config(fraction_cfg),
        )
    return ratio, learned_fraction


def build_model(cfg: dict, ratio: Schedule, learned_fraction: LearnedFraction) -> MaskedAutoencoder:
    model_cfg, mask_cfg = cfg["model"], cfg["mask"]
    mask_kwargs = dict(mask_cfg.get("kwargs", {}))
    blend_cfg = mask_cfg.get("segment_blend_schedule")
    if blend_cfg is not None:
        # beta(t), segpool only: how segment-shaped the scorer's top-k picks are.
        # A Schedule like r(t) and rho(t) -- hold `start`, then linear to `final`.
        start = float(blend_cfg.get("start", 0.0))
        mask_kwargs["segment_blend"] = Schedule(
            start=start, final=float(blend_cfg.get("final", start)),
            warmup_epochs=int(blend_cfg.get("warmup_epochs", 0)),
            total_epochs=int(cfg["train"]["epochs"]), name="segment_blend",
            end_epoch=end_epoch_from_config(blend_cfg))
    return MaskedAutoencoder(
        mask_source=mask_cfg["source"],
        mask_kwargs=mask_kwargs,
        ratio_schedule=ratio,
        learned_fraction=learned_fraction,
        model_name=model_cfg.get("name", "vit_base_patch16_224"),
        img_size=int(model_cfg.get("img_size", 224)),
        patch_size=int(model_cfg.get("patch_size", 16)),
        pretrained=bool(model_cfg.get("pretrained", False)),
        decoder_dim=int(model_cfg.get("decoder_dim", 512)),
        decoder_depth=int(model_cfg.get("decoder_depth", 4)),
        decoder_heads=int(model_cfg.get("decoder_heads", 16)),
        loss_type=cfg["train"].get("loss_type", "l1"),
        norm_pix_loss=bool(cfg["train"].get("norm_pix_loss", True)),
        mask_token_per_position=bool(mask_cfg.get("mask_token_per_position", False)),
    )


def build_loader(cfg: dict, rank: int, world: int) -> tuple[DataLoader, torch.utils.data.Dataset]:
    data_cfg = cfg["data"]
    img_size = int(cfg["model"].get("img_size", 224))
    cache_setting = data_cfg.get("segmentation_cache")
    if cache_setting:
        # Precomputed label maps (segpool). The crop and flip are drawn once and
        # applied to image AND label map, so the regions line up with the patches
        # the model sees -- see data/segcache.py. Only already-segmented images.
        from data.segcache import (CachedSegmentationDataset, SegmentationCache, identity,
                                   resolve_cache)
        base = build_dataset(data_cfg["name"], split="pretrain", img_size=img_size,
                             root=data_cfg.get("root"), transform=identity)
        cache = SegmentationCache(resolve_cache(data_cfg["name"], cache_setting))
        dataset = CachedSegmentationDataset(base, cache, img_size)
        if is_main_process():
            print(f"[data] segmentation cache {cache.directory}: "
                  f"{len(dataset)} of {cache.total} images segmented")
    else:
        dataset = build_dataset(data_cfg["name"], split="pretrain", img_size=img_size,
                                root=data_cfg.get("root"))
    subset = data_cfg.get("subset")
    if subset:
        # Deterministic subset for smoke tests: a fixed generator so every rank
        # and every rerun sees the same images and a failure is reproducible.
        count = int(subset * len(dataset)) if subset <= 1 else int(subset)
        generator = torch.Generator().manual_seed(0)
        indices = torch.randperm(len(dataset), generator=generator)[:count].tolist()
        dataset = Subset(dataset, indices)

    workers = int(data_cfg.get("num_workers", 8))
    configure_dataloader_sharing(workers)

    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True) \
        if world > 1 else None
    loader = DataLoader(
        dataset, batch_size=int(data_cfg["batch_size"]), sampler=sampler,
        shuffle=sampler is None, num_workers=workers,
        pin_memory=True, drop_last=True,
        persistent_workers=workers > 0,
    )
    return loader, dataset


def pretrain(cfg: dict, out_dir: Path, rank: int = 0, world: int = 1,
             device: torch.device | None = None) -> dict:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_cfg = cfg["train"]
    epochs = int(train_cfg["epochs"])

    ratio, learned_fraction = build_schedules(cfg)
    model = build_model(cfg, ratio, learned_fraction).to(device)
    generator = model.mask_generator
    if (getattr(generator, "requires_segmentation", False)
            and getattr(generator, "segmenter", "slic") != "slic"
            and not cfg["data"].get("segmentation_cache")):
        # Without a cache the segmenter would run inside every training step --
        # for SAM2 that is minutes per batch, a run that looks alive and is not.
        raise ValueError(
            f"segmenter {generator.segmenter!r} needs precomputed label maps: set "
            f"data.segmentation_cache=auto (see scripts/segmentation/precompute_segmentations.py)")
    if (getattr(generator, "requires_segmentation", False)
            and getattr(generator, "segmenter", None) == "slic"
            and cfg["data"].get("segmentation_cache")):
        # The only cache on disk is SAM 2's; with it set, mae.forward would hand
        # SAM 2 labels to a generator configured for SLIC -- a silent mislabel.
        raise ValueError("segmenter 'slic' runs online: set data.segmentation_cache=null")
    loader, dataset = build_loader(cfg, rank, world)

    logger = RunLogger(
        out_dir, config=cfg, rank=rank,
        use_wandb=bool(cfg.get("logging", {}).get("wandb", True)),
        wandb_mode=cfg.get("logging", {}).get("wandb_mode", "offline"),
        project=cfg.get("logging", {}).get("project", "unimodal-learned-masking"),
        run_name=cfg.get("run_name"), group=cfg.get("group"),
    )
    if is_main_process():
        params = sum(p.numel() for p in model.parameters())
        gen_params = sum(p.numel() for p in model.mask_generator.parameters())
        print(f"[pretrain] source={cfg['mask']['source']} "
              f"dataset={cfg['data']['name']} images={len(dataset)} "
              f"params={params / 1e6:.1f}M (generator {gen_params / 1e6:.2f}M)")
        print(f"[pretrain] {ratio.describe()} | {learned_fraction.describe()} | "
              f"enforcement={cfg['mask'].get('kwargs', {}).get('enforcement', 'topk')}")

    # Effective batch scaling, following MAE: lr = base_lr * total_batch / 256.
    total_batch = int(cfg["data"]["batch_size"]) * world * int(train_cfg.get("accum_steps", 1))
    lr = float(train_cfg["base_lr"]) * total_batch / 256
    optimizer = torch.optim.AdamW(
        model.param_groups(
            weight_decay=float(train_cfg.get("weight_decay", 0.05)),
            mask_generator_lr_scale=float(cfg["mask"].get("lr_scale", 1.0)),
        ),
        lr=lr, betas=(0.9, float(train_cfg.get("beta2", 0.95))),
    )

    start_epoch = 0
    resume = train_cfg.get("resume")
    if resume and Path(resume).exists():
        payload = load_checkpoint(resume, model, optimizer, map_location="cpu")
        start_epoch = int(payload.get("epoch", -1)) + 1
        if is_main_process():
            print(f"[pretrain] resumed from {resume} at epoch {start_epoch}")

    if world > 1:
        model = DistributedDataParallel(model, device_ids=[device.index])
    core = model.module if hasattr(model, "module") else model

    iters_per_epoch = len(loader)
    scheduler = CosineWithWarmup(
        optimizer, base_lr=lr,
        warmup_iters=int(train_cfg.get("warmup_epochs", 5)) * iters_per_epoch,
        total_iters=epochs * iters_per_epoch,
        min_lr=float(train_cfg.get("min_lr", 0.0)),
    )

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
                 "none": None}[train_cfg.get("amp", "bf16")]
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype is torch.float16)

    thresholds = CollapseThresholds(**cfg.get("diagnostics", {}).get("thresholds", {}))
    diagnostics = MaskDiagnostics(core.num_patches, device, thresholds)
    stability = MaskStability()
    probe_batch = _make_probe_batch(loader, device)
    viz_every = int(cfg.get("diagnostics", {}).get("visualize_every", 10))

    history: list[dict] = []
    for epoch in range(start_epoch, epochs):
        if isinstance(getattr(loader, "sampler", None), DistributedSampler):
            loader.sampler.set_epoch(epoch)
        metrics, last_batch = _train_one_epoch(
            model, core, loader, optimizer, scheduler, scaler, amp_dtype,
            diagnostics, epoch, iters_per_epoch, device, train_cfg, logger,
        )

        diagnostics.all_reduce()
        mask_summary = diagnostics.summary()
        frequency_map = mask_summary.pop("_frequency_map")
        warnings = diagnostics.check_collapse(mask_summary)

        probe = _run_probe(core, probe_batch, epoch, stability)
        epoch_metrics = {**metrics, **mask_summary, **probe, "lr": scheduler.last_lr}
        logger.log(epoch_metrics, epoch=epoch, step=(epoch + 1) * iters_per_epoch,
                   console=True)
        logger.log_array("mask_frequency", frequency_map, epoch=epoch)
        history.append({"epoch": epoch, **epoch_metrics})

        for warning in warnings:
            logger.warn(warning, epoch=epoch)
        if warnings:
            logger.flag_run(f"epoch {epoch}: " + "; ".join(warnings))

        # Every figure on one schedule: every viz_every epochs, and the last.
        if is_main_process() and (epoch % viz_every == 0 or epoch == epochs - 1):
            _log_visualizations(last_batch, core, frequency_map, mask_summary,
                                epoch, iters_per_epoch, cfg, logger)
            if last_batch is not None:
                _log_segpool(last_batch, core, epoch, iters_per_epoch, cfg, logger)

        diagnostics.reset()

        if is_main_process():
            save_checkpoint(
                Path(out_dir) / "last.pt", model=model, optimizer=optimizer,
                scheduler_state={"last_lr": scheduler.last_lr}, epoch=epoch, config=cfg,
            )
            every = int(train_cfg.get("checkpoint_every", 0))
            if every and (epoch + 1) % every == 0:
                save_checkpoint(
                    Path(out_dir) / f"epoch{epoch:04d}.pt", model=model,
                    optimizer=optimizer, scheduler_state={"last_lr": scheduler.last_lr},
                    epoch=epoch, config=cfg,
                )

    summary = {"epochs_completed": epochs, "final": history[-1] if history else {}}
    logger.summarize(summary)
    logger.close()
    return summary


def _train_one_epoch(model, core, loader, optimizer, scheduler, scaler, amp_dtype,
                     diagnostics, epoch, iters_per_epoch, device, train_cfg, logger):
    model.train()
    accum = int(train_cfg.get("accum_steps", 1))
    log_every = int(train_cfg.get("log_every", 50))
    totals = {"loss": 0.0, "recon_loss": 0.0, "aux_loss": 0.0}
    count = 0
    # Mask-source metrics, each averaged over the steps that reported it.
    metric_sums: dict[str, float] = {}
    metric_counts: dict[str, int] = {}
    # The last step's tensors, overwritten every step, for the end-of-epoch
    # figures: masks for every source, and segpool's own.
    last_batch = None
    start = time.time()

    for step, batch in enumerate(loader):
        images = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(
            device, non_blocking=True)
        # A third element is the region ids of this very crop, from a
        # segmentation cache (data/segcache.py).
        seg_labels = (batch[2].to(device, non_blocking=True)
                      if isinstance(batch, (list, tuple)) and len(batch) > 2 else None)
        iteration = epoch * iters_per_epoch + step
        if step % accum == 0:
            scheduler.step(iteration)

        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(images, epoch=epoch, seg_labels=seg_labels)
            loss = out["loss"] / accum

        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % accum == 0:
            clip = float(train_cfg.get("grad_clip", 0.0))
            if clip > 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        diagnostics.update(out["mask_out"])
        # Per-patch pixel variance as a cheap proxy for how much detail a patch
        # carries; one variance over the patchified batch, negligible next to the
        # forward pass. Answers "what is the policy actually selecting".
        diagnostics.update_content(out["mask_out"], patchify(images, core.patch_size).var(dim=-1))
        last_batch = _last_batch(images, out, step)
        totals["loss"] += float(out["loss"])
        totals["recon_loss"] += float(out["recon_loss"])
        totals["aux_loss"] += float(out["aux_loss"])
        count += 1
        for key, value in out.get("mask_metrics", {}).items():
            metric_sums[key] = metric_sums.get(key, 0.0) + float(value)
            metric_counts[key] = metric_counts.get(key, 0) + 1

        if is_main_process() and log_every and step % log_every == 0:
            rate = (step + 1) / max(time.time() - start, 1e-6)
            reported = "".join(f" {k}={float(v):.3f}"
                               for k, v in out.get("mask_metrics", {}).items())
            print(f"  e{epoch} [{step}/{iters_per_epoch}] "
                  f"loss={float(out['loss']):.4f} "
                  f"recon={float(out['recon_loss']):.4f} aux={float(out['aux_loss']):.4f} "
                  f"ratio={float(out['mask_out'].realized_ratio):.3f}{reported} "
                  f"lr={scheduler.last_lr:.2e} {rate:.2f} it/s", flush=True)

    count = max(count, 1)
    epoch_metrics = {f"train/{k}": all_reduce_mean(v / count, device) for k, v in totals.items()}
    # Sorted, so every rank reduces the same keys in the same order.
    for key in sorted(metric_sums):
        epoch_metrics[f"train/{key}"] = all_reduce_mean(
            metric_sums[key] / metric_counts[key], device)
    return epoch_metrics, last_batch


def _last_batch(images: torch.Tensor, out: dict, step: int) -> dict:
    """What the end-of-epoch figures draw: this training step's own tensors.

    Detached references, not copies. Overwritten by the next step, so only the
    epoch's last batch survives to be drawn. The segpool entries (labels,
    target, target_valid) are None for every other mask source.
    """
    def detached(t):
        return t.detach() if torch.is_tensor(t) else t
    return {
        "images": images.detach(), "is_masked": out["mask_out"].is_masked,
        "pred": detached(out["pred"]), "patch_mean": detached(out["patch_mean"]),
        "patch_std": detached(out["patch_std"]), "loss": out["recon_per_patch"],
        "labels": out.get("seg_labels"), "target": out.get("segpool_target"),
        "target_valid": out.get("segpool_target_valid"),
        "recon_loss": float(out["recon_loss"]), "step": step,
    }


def _make_probe_batch(loader, device, size: int = 8) -> torch.Tensor:
    """A fixed batch, held for the life of the run.

    Mask stability must be measured on the SAME images every epoch. Measured on
    fresh batches, a change in the mask would confound a change in the policy
    with a change in the input, and the stability metric would be meaningless.
    The masks figure is NOT drawn from this batch: it shows the epoch's last
    training batch instead (see _log_visualizations).
    """
    batch = next(iter(loader))
    images = batch[0] if isinstance(batch, (list, tuple)) else batch
    return images[:size].clone().to(device)


@torch.no_grad()
def _run_probe(core, probe_batch: torch.Tensor, epoch: int, stability: MaskStability) -> dict:
    was_training = core.training
    core.eval()
    try:
        out = core(probe_batch, epoch=epoch)
    except RuntimeError:
        # Evaluation-time-only controls refuse to run against a training loop.
        return {}
    finally:
        core.train(was_training)
    return stability.update(out["mask_out"].is_masked)


@torch.no_grad()
def _log_visualizations(last_batch, core, frequency_map, mask_summary, epoch,
                        iters_per_epoch, cfg, logger):
    """The masks figure for the epoch's LAST training batch, and the frequency map.

    The masks figure draws what that training step actually did -- its crops,
    the mask, and the reconstruction its loss was computed on -- rather than a
    separate eval-mode forward. The frequency map covers the whole epoch.
    """
    import matplotlib.pyplot as plt
    if last_batch is not None:
        figure = mask_figure(
            last_batch["images"], last_batch["is_masked"], last_batch["pred"],
            core.patch_size, core.grid_size, patch_mean=last_batch["patch_mean"],
            patch_std=last_batch["patch_std"],
            max_samples=int(cfg.get("diagnostics", {}).get("visualize_samples", 8)),
            title=f"{cfg['mask']['source']} | epoch {epoch} | last training batch "
                  f"(step {last_batch['step'] + 1}/{iters_per_epoch}) | "
                  f"L_rec {last_batch['recon_loss']:.4f}")
        logger.log_image("masks", figure, epoch=epoch)
        plt.close(figure)
    logger.log_image("mask_frequency", frequency_figure(
        frequency_map, core.grid_size, mask_summary["mask/ratio_target"],
        title=cfg["mask"]["source"]), epoch=epoch)


@torch.no_grad()
def _log_segpool(last_batch, core, epoch, iters_per_epoch, cfg, logger):
    """scripts/segpool_pass.py's figure, for the LAST training batch of the epoch.

    Everything drawn is what that training step actually used -- its crops, their
    regions, the mask f_theta chose, the loss, and the target G the ranking loss
    was trained against -- so nothing is recomputed here. Only the first
    `diagnostics.visualize_samples` images (default 8) are drawn -- the same
    ones as the masks figure, row for row; a 64-row figure would be unreadable.

    Every other source has no regions or target, and gets the same figure cut
    to image | L_rec per patch, saved as loss_profile_epochNNNN.png -- the loss
    profile to set beside a segpool run's.
    """
    import matplotlib.pyplot as plt
    generator = core.mask_generator
    samples = int(cfg.get("diagnostics", {}).get("visualize_samples", 8))
    name = "segpool" if last_batch["target"] is not None else "loss_profile"
    figure = segpool_figure(
        last_batch["images"], last_batch["labels"], last_batch["is_masked"],
        last_batch["loss"], last_batch["target"], last_batch["target_valid"],
        core.patch_size, getattr(generator, "shrinkage", 1.0),
        segmenter=getattr(generator, "segmenter", ""),
        max_samples=samples,
        title=f"{cfg['mask']['source']} | epoch {epoch} | last training batch "
              f"(step {last_batch['step'] + 1}/{iters_per_epoch}) | "
              f"L_rec {last_batch['recon_loss']:.4f}")
    logger.log_image(name, figure, epoch=epoch)
    plt.close(figure)
    print(f"[{name}] epoch {epoch}: {logger.out_dir / 'images' / f'{name}_epoch{epoch:04d}.png'}",
          flush=True)
