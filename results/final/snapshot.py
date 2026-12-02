"""Copy every result the poster (and its supporting transfer study) uses into results/final.

    ~/.conda/envs/bound/bin/python results/final/snapshot.py

/scratch is purged, and the poster's numbers were scattered across ~70 run
folders there. This copies the small files that hold them -- summary.json,
config.json, metrics.jsonl, transfer_suite.json, pretraining logs/configs --
into one tree under results/final, and writes MANIFEST.tsv recording, for every
copied file, its source path and sha256. results/poster/collect.py reads from
this tree, so the poster is rebuilt from the snapshot, not from scratch.

NOT copied (too large; recorded in MANIFEST.tsv with size and mtime instead):
pretrained checkpoints (~1 GB each) and the transfer suite's cached features.
The originals on /scratch are left in place.
"""
from __future__ import annotations

import hashlib
import shutil
import time
from pathlib import Path

RUNS = Path("/scratch/tkg5kq/unimask_runs/segpool_pretrain")
ORIG = Path("/scratch/tkg5kq/unimask_runs/external/hpm_orig")
FINAL = Path(__file__).resolve().parent
SMALL = ("summary.json", "config.json", "metrics.jsonl", "launch_args.txt",
         "finetune_flowers102.yaml", "transfer_suite.json")

copied, external = [], []


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def take(src_dir: Path, dst_dir: Path, names=SMALL, required=True):
    """Copy the small result files of one run folder."""
    if not src_dir.is_dir():
        if required:
            raise FileNotFoundError(src_dir)
        print(f"  skip (missing) {src_dir}")
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        src = src_dir / name
        if src.is_file():
            shutil.copy2(src, dst_dir / name)
            copied.append((dst_dir / name, src))


def record(path: Path, what: str):
    """Large artefact kept on /scratch: note where it is, its size and mtime."""
    if path.exists():
        st = path.stat()
        external.append((what, path, st.st_size, time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))))


# -- A. original HPM code: MAE / HPM / SegPool, STL-10, 500 epochs -------------
for arm in ("mae", "hpm", "segpool"):
    base = FINAL / "orig_stl10" / arm
    run = ORIG / f"{arm}500_stl10_s0"
    take(run, base / "pretrain", names=[p.name for p in run.glob("*_log.txt")])
    for ep in (199, 299, 399, 499):
        take(RUNS / "evals" / f"{arm}orig500_epoch{ep:04d}", base / f"probe_epoch{ep:04d}")
        record(run / f"converted_epoch{ep:04d}.pt", f"{arm} orig checkpoint epoch {ep}")
    for ds, seeds in (("cifar100", (0, 1, 2)), ("cifar10", (0,))):
        for s in seeds:
            take(RUNS / "finetune" / f"{arm}orig500_epoch0499_{ds}_seed{s}",
                 base / f"finetune_{ds}_seed{s}")
    take(RUNS / "transfer" / f"{arm}orig500_epoch0499", base / "transfer_cifar100_flowers")
    take(RUNS / "transfer_fg" / f"{arm}orig500_epoch0499", base / "transfer_finegrained")
    for sub in ("transfer", "transfer_fg"):
        record(RUNS / sub / f"{arm}orig500_epoch0499" / "features", f"{arm} cached features ({sub})")

# -- B. our pipeline: random / HPM port / SegPool curriculum, STL-10 ----------
OURS = (("random", "random500_fix", ("", "_seed1", "_seed2")),
        ("hpm", "hpm500_fix", ("_seed0", "_seed1", "_seed2")),
        ("segpool", "curriculum500_fix", ("", "_seed1", "_seed2")))
for arm, tag, seeds in OURS:
    base = FINAL / "ours_stl10" / arm
    take(RUNS / f"{tag}_stl10_s0", base / "pretrain", names=SMALL + ("mask_frequency.jsonl",))
    take(RUNS / "evals" / f"{tag}_epoch0499", base / "probe_epoch0499")
    record(RUNS / f"{tag}_stl10_s0" / "epoch0499.pt", f"ours {arm} checkpoint epoch 499")
    for k, suffix in enumerate(seeds):
        take(RUNS / "finetune" / f"{tag}_epoch0499_cifar100{suffix}", base / f"finetune_cifar100_seed{k}")
    take(RUNS / "finetune" / f"{tag}_epoch0499_cifar10{seeds[0]}", base / "finetune_cifar10_seed0")

# -- C. ImageNet-1k, 200 epochs: random vs SegPool curriculum -----------------
for arm in ("random", "curriculum"):
    base = FINAL / "imagenet1k" / arm
    tag = f"in1k_{arm}200"
    take(RUNS / f"{tag}_imagenet1k_s0", base / "pretrain", names=SMALL + ("mask_frequency.jsonl",))
    take(RUNS / "evals" / f"{tag}_epoch0199", base / "probe_epoch0199")
    record(RUNS / f"{tag}_imagenet1k_s0" / "epoch0199.pt", f"imagenet {arm} checkpoint epoch 199")
    take(RUNS / "finetune" / f"{tag}_epoch0199_cifar100_seed0", base / "finetune_cifar100_seed0")
    for s in (0, 1, 2):
        take(RUNS / "finetune" / f"{tag}_epoch0199_flowers102_seed{s}", base / f"finetune_flowers102_seed{s}")

# -- manifest -----------------------------------------------------------------
lines = ["kind\tpath (relative to results/final)\tsource\tsha256_or_size\tmtime"]
for dst, src in sorted(copied):
    lines.append(f"copied\t{dst.relative_to(FINAL)}\t{src}\t{sha(dst)}\t")
for what, path, size, mtime in external:
    lines.append(f"on_scratch\t{what}\t{path}\t{size} bytes\t{mtime}")
(FINAL / "MANIFEST.tsv").write_text("\n".join(lines) + "\n")
print(f"copied {len(copied)} files, recorded {len(external)} large artefacts -> {FINAL / 'MANIFEST.tsv'}")
