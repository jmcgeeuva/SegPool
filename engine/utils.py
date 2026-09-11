"""Shared training utilities: distributed setup, seeding, LR schedule, checkpoints."""

from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import Optional

import json
import socket
import subprocess
import sys
from datetime import datetime

import numpy as np
import torch
import torch.distributed as dist


# --------------------------------------------------------------------------- #
# Distributed
# --------------------------------------------------------------------------- #

def init_distributed() -> tuple[int, int, int]:
    """Initialise DDP from torchrun's environment. Returns (rank, world, local)."""
    if "RANK" not in os.environ:
        return 0, 1, 0
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local}")
    torch.cuda.set_device(device)
    # Bind the process group to this rank's device. Without it NCCL warns that
    # the device mapping is unknown and guesses at barrier time, which it says
    # can hang if the guess is wrong -- not a risk worth carrying on a job that
    # holds four GPUs for hours.
    dist.init_process_group(backend="nccl", init_method="env://", device_id=device)
    dist.barrier(device_ids=[local])
    return rank, world, local


def cleanup_distributed() -> None:
    """Tear the process group down explicitly.

    Letting the interpreter collect it warns and, per the PyTorch note, can in
    rare cases let one rank exit while another is still waiting on a collective.
    Synchronise first so any in-flight NCCL work has landed.
    """
    if dist.is_available() and dist.is_initialized():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dist.barrier()
        dist.destroy_process_group()


def is_main_process() -> bool:
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def all_reduce_mean(value: float, device: torch.device) -> float:
    if not (dist.is_available() and dist.is_initialized()):
        return value
    tensor = torch.tensor([value], device=device, dtype=torch.float64)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item() / dist.get_world_size())


def configure_dataloader_sharing(num_workers: int) -> None:
    """Move inter-process tensor sharing off /dev/shm.

    PyTorch's default 'file_descriptor' strategy passes batches between
    DataLoader workers and the main process through POSIX shared memory. Under
    SLURM, /dev/shm is sized against the job's --mem allocation, and with four
    ranks x four workers each plus pin_memory it can run out mid-epoch. The
    failure is a SIGBUS in a worker, surfacing as

        RuntimeError: DataLoader worker (pid ...) is killed by signal: Bus error

    which killed the `random` arm at epoch 2 of 200 while the `unet` arm survived
    the identical request on a node with more free memory -- i.e. it is marginal
    and node-dependent, which is the worst kind of failure to leave in place on a
    five-hour job.

    'file_system' shares through named files instead and is the standard remedy.
    The tradeoff is that file handles can leak if a worker is killed uncleanly;
    that is preferable to losing the run.

    This changes only HOW batches move between processes, never what they
    contain, so a run started before this fix stays comparable to one after it.
    """
    if num_workers > 0:
        torch.multiprocessing.set_sharing_strategy("file_system")


# --------------------------------------------------------------------------- #
# Seeding
# --------------------------------------------------------------------------- #

def set_seed(seed: int, rank: int = 0, deterministic: bool = False) -> None:
    """Seed every RNG. Each rank gets seed + rank.

    Ranks must NOT share a seed: the mask for `random` is drawn on-device per
    rank, and identical seeds would make every rank mask the same patch indices,
    quietly reducing the effective diversity of the batch.

    `deterministic` trades throughput for exact reproducibility. Off by default:
    the study reports mean +/- std over seeds, so what has to be reproducible is
    the DISTRIBUTION over seeds, not one bitwise-identical run.
    """
    seed = seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


# --------------------------------------------------------------------------- #
# Learning rate
# --------------------------------------------------------------------------- #

class CosineWithWarmup:
    """Per-iteration cosine decay with linear warmup, respecting per-group lr_scale.

    Stepped per iteration rather than per epoch so short runs (the smoke test)
    still see a meaningful schedule.
    """

    def __init__(self, optimizer, base_lr: float, warmup_iters: int,
                 total_iters: int, min_lr: float = 0.0):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.warmup_iters = max(warmup_iters, 0)
        self.total_iters = max(total_iters, self.warmup_iters + 1)
        self.min_lr = min_lr
        self.last_lr = base_lr

    def lr_at(self, iteration: int) -> float:
        if iteration < self.warmup_iters:
            return self.base_lr * (iteration + 1) / self.warmup_iters
        progress = (iteration - self.warmup_iters) / (self.total_iters - self.warmup_iters)
        progress = min(max(progress, 0.0), 1.0)
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))

    def step(self, iteration: int) -> float:
        lr = self.lr_at(iteration)
        for group in self.optimizer.param_groups:
            group["lr"] = lr * group.get("lr_scale", 1.0)
        self.last_lr = lr
        return lr


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #

def analysis_dir(slug: str, root: str | Path = "runs/analysis") -> Path:
    """A fresh directory for one analysis run: runs/analysis/<timestamp>_<slug>/.

    Analysis scripts used to write fixed filenames straight into runs/analysis/,
    so a second run of the same script overwrote the first, and two scripts
    sharing a default name overwrote each other across datasets. Nothing in this
    repository deletes run outputs -- the loss was always a same-name overwrite,
    which is invisible until someone looks for a figure and finds a different
    one wearing its name.

    UNIMASK_ANALYSIS_DIR pins the directory when set. A batch job running
    several analyses that belong together -- the two sam_preview modes, say --
    exports it once so they land in ONE folder instead of two timestamps a few
    minutes apart.

    The timestamp leads the name so the directory listing sorts chronologically.
    """
    pinned = os.environ.get("UNIMASK_ANALYSIS_DIR")
    path = Path(pinned) if pinned else (
        Path(root) / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{slug}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_run_meta(directory: str | Path, **extra) -> Path:
    """Record what produced this folder, so it stays self-describing.

    A timestamped directory answers "which run is this" only while someone
    remembers what they typed. The command line, the host and the commit are
    what make a figure re-derivable a month later, and they cost one small file.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    meta = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        **extra,
    }
    try:
        meta["git_commit"] = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True,
            text=True, timeout=5).stdout.strip() or None
    except Exception:
        meta["git_commit"] = None
    path = directory / "meta.json"
    path.write_text(json.dumps(meta, indent=2))
    return path


def atomic_save(payload: dict, path: str | Path) -> None:
    """Write to a temporary file and rename.

    A job killed mid-`torch.save` leaves a truncated checkpoint that fails to
    load, which on a 3-day queue means losing the run rather than resuming it.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save_checkpoint(path: str | Path, *, model, optimizer, scheduler_state: dict,
                    epoch: int, config: dict, extra: Optional[dict] = None) -> None:
    module = model.module if hasattr(model, "module") else model
    atomic_save({
        "model": module.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler_state,
        "epoch": epoch,
        "config": config,
        **(extra or {}),
    }, path)


def load_checkpoint(path: str | Path, model, optimizer=None,
                    map_location: str = "cpu", strict: bool = True) -> dict:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    module = model.module if hasattr(model, "module") else model
    missing, unexpected = module.load_state_dict(payload["model"], strict=strict)
    if missing or unexpected:
        print(f"[checkpoint] missing={sorted(missing)} unexpected={sorted(unexpected)}")
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    return payload
