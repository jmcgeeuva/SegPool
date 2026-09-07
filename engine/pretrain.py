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
from engine.visualize import frequency_figure, mask_figure
from models.mae import MaskedAutoencoder
from models.masking.schedule import LearnedFraction, Schedule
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
        )
    return ratio, learned_fraction


def build_model(cfg: dict, ratio: Schedule, learned_fraction: LearnedFraction) -> MaskedAutoencoder:
    model_cfg, mask_cfg = cfg["model"], cfg["mask"]
    return MaskedAutoencoder(
        mask_source=mask_cfg["source"],
        mask_kwargs=dict(mask_cfg.get("kwargs", {})),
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
    dataset = build_dataset(
        data_cfg["name"], split="pretrain",
        img_size=int(cfg["model"].get("img_size", 224)),
        root=data_cfg.get("root"),
    )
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
        metrics = _train_one_epoch(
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

        if is_main_process() and (epoch % viz_every == 0 or epoch == epochs - 1):
            _log_visualizations(core, probe_batch, frequency_map, mask_summary,
                                epoch, cfg, logger)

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
    start = time.time()

    for step, batch in enumerate(loader):
        images = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(
            device, non_blocking=True)
        iteration = epoch * iters_per_epoch + step
        if step % accum == 0:
            scheduler.step(iteration)

        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(images, epoch=epoch)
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
        totals["loss"] += float(out["loss"])
        totals["recon_loss"] += float(out["recon_loss"])
        totals["aux_loss"] += float(out["aux_loss"])
        count += 1

        if is_main_process() and log_every and step % log_every == 0:
            rate = (step + 1) / max(time.time() - start, 1e-6)
            print(f"  e{epoch} [{step}/{iters_per_epoch}] "
                  f"loss={float(out['loss']):.4f} "
                  f"ratio={float(out['mask_out'].realized_ratio):.3f} "
                  f"lr={scheduler.last_lr:.2e} {rate:.2f} it/s", flush=True)

    count = max(count, 1)
    return {f"train/{k}": all_reduce_mean(v / count, device) for k, v in totals.items()}


def _make_probe_batch(loader, device, size: int = 8) -> torch.Tensor:
    """A fixed batch, held for the life of the run.

    Mask stability and the visualisations must be measured on the SAME images
    every epoch. Measured on fresh batches, a change in the mask would confound
    a change in the policy with a change in the input, and the stability metric
    would be meaningless.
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
def _log_visualizations(core, probe_batch, frequency_map, mask_summary, epoch, cfg, logger):
    was_training = core.training
    core.eval()
    try:
        out = core(probe_batch, epoch=epoch)
    finally:
        core.train(was_training)
    title = f"{cfg['mask']['source']} | epoch {epoch}"
    logger.log_image("masks", mask_figure(
        probe_batch, out["mask_out"].is_masked, out["pred"], core.patch_size,
        core.grid_size, patch_mean=out["patch_mean"], patch_std=out["patch_std"],
        title=title), epoch=epoch)
    logger.log_image("mask_frequency", frequency_figure(
        frequency_map, core.grid_size, mask_summary["mask/ratio_target"],
        title=cfg["mask"]["source"]), epoch=epoch)
