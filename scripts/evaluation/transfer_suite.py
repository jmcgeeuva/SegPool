#!/usr/bin/env python
"""Frozen-feature transfer suite: full-data, low-shot and occlusion probes.

    python scripts/evaluation/transfer_suite.py --config <run config.json> --checkpoint <ckpt> \
        --out-dir <dir> --datasets cifar100,flowers102 --lowshot --occlusion

Where SegPool and HPM differ is the FROZEN encoder (linear/kNN), not full
fine-tuning, which washes pretraining differences out. This asks the questions a
frozen, object-level representation should answer better:

  full      linear probe + kNN on all labels -- the reference row, computed on
            the same features as everything below
  lowshot   the same probes on class-balanced k-shot subsets of the training
            split (several draws each). Frozen-feature gaps usually WIDEN as
            labels shrink.
  occlusion probes fit on CLEAN features, scored on occluded test images:
              patches  scattered 16x16 patches (the shape HPM masks)
              block    one random square
              center   one centred square -- a stand-in for the object on these
                       object-centred datasets (no test-set segmentations exist)
            at 10/25/50/75% of the image, in two modes (--occlusion-mode):
              pixel  occluded pixels set to 0 in normalised space (mean colour)
              token  occluded patch tokens DROPPED before the encoder -- how an
                     MAE-style encoder (the original-code arms) saw masked images
                     in pretraining, so no gray-patch distribution shift
              masktoken  occluded patch embeddings REPLACED by the checkpoint's
                     pretraining mask token -- how this repo's pipeline (which
                     keeps all tokens) saw masked images
            Both modes hide the same patches under the same seed.

Every model sees IDENTICAL subsets and occluders: they are drawn from seeds that
depend only on the dataset, never on the model, so two checkpoints evaluated in
separate jobs are compared on exactly the same data.

Features use the deterministic eval transform (resize + centre crop) for BOTH
splits, so the 'full' row here is on the same footing as the low-shot rows; it
differs slightly from `main.py eval`, which augments the training split. They
are cached under --out-dir, so a rerun (or new probes) skips extraction.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.datasets import build_dataset, eval_transform, num_classes  # noqa: E402
from engine.eval import knn_classify, linear_probe                     # noqa: E402

SHOTS = {  # per-class shots; None = every training image
    "cifar10": [1, 5, 10, 50, None], "cifar100": [1, 5, 10, 50, None],
    "flowers102": [1, 2, 5, 10, None], "cub200": [1, 2, 5, 10, None],
    "cars": [1, 2, 5, 10, None], "aircraft": [1, 2, 5, 10, None],
    "pets": [1, 2, 5, 10, None],
}
OCCLUDERS = ("patches", "block", "center")
LEVELS = (0.10, 0.25, 0.50, 0.75)
PATCH = 16


# --------------------------------------------------------------------------- #
# Model and features
# --------------------------------------------------------------------------- #

def load_encoder(config_path: str, checkpoint: str, overrides: list[str], device):
    import main as entry
    config = entry.apply_overrides(entry.load_config(config_path), overrides, quiet=True)
    model, _ = entry._load_encoder(config, checkpoint, device)
    encoder = model.encoder.eval()
    # The pretraining mask token, for --occlusion-mode masktoken. Taken from the
    # CHECKPOINT, never from the freshly built model: a converted original-code
    # encoder has none, and a randomly initialised token would be meaningless.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = state.get("model", state) if isinstance(state, dict) else {}
    token = state.get("mask_token") if isinstance(state, dict) else None
    encoder.pretrain_mask_token = token.to(device) if token is not None else None
    return encoder


def occlusion_grid(b: int, gh: int, gw: int, kind: str, level: float,
                   gen: torch.Generator) -> torch.Tensor:
    """(B, gh, gw) bool, True = occluded. Both occlusion modes draw from this, so
    under one seed the pixel and token versions hide exactly the same patches."""
    n = gh * gw
    mask = torch.zeros(b, gh, gw, dtype=torch.bool)
    if kind == "patches":
        k = round(level * n)
        for i in range(b):
            idx = torch.randperm(n, generator=gen)[:k]
            mask[i].view(-1)[idx] = True
    else:
        side = max(1, round(math.sqrt(level * n)))
        for i in range(b):
            if kind == "center":
                y = (gh - side) // 2
                x = (gw - side) // 2
            else:
                y = int(torch.randint(0, gh - side + 1, (1,), generator=gen))
                x = int(torch.randint(0, gw - side + 1, (1,), generator=gen))
            mask[i, y:y + side, x:x + side] = True
    return mask


def occlude(images: torch.Tensor, kind: str, level: float, gen: torch.Generator):
    """Zero (= dataset-mean colour) a `level` fraction of each image, on the patch grid."""
    b, _, h, w = images.shape
    mask = occlusion_grid(b, h // PATCH, w // PATCH, kind, level, gen)
    pixel = mask.repeat_interleave(PATCH, 1).repeat_interleave(PATCH, 2)
    return images.masked_fill(pixel.unsqueeze(1).to(images.device), 0.0)


def encode_visible(encoder, images: torch.Tensor, occluded: torch.Tensor) -> torch.Tensor:
    """Encode with the occluded patches DROPPED, as an MAE encoder saw masked images
    in pretraining: position embeddings are added to every token, then only [CLS]
    and the visible ones enter the blocks. Gray pixels are a distribution the
    encoder never saw; this is the occlusion it was trained under. Every row
    keeps the same number of tokens (the occluder size is fixed per level)."""
    vit = encoder.vit
    assert encoder.num_prefix_tokens == 1, "expects exactly one [CLS] prefix token"
    x = vit._pos_embed(encoder.embed_patches(images))            # (B, 1+N, D)
    keep = (~occluded.flatten(1)).to(images.device)              # (B, N)
    n_keep = int(keep[0].sum())
    assert bool((keep.sum(1) == n_keep).all()), "ragged visible-token counts"
    idx = keep.nonzero()[:, 1].view(len(keep), n_keep)
    patches = torch.gather(x[:, 1:], 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
    x = torch.cat([x[:, :1], patches], dim=1)
    x = vit.norm_pre(vit.patch_drop(x))
    return vit.norm(vit.blocks(x))


def encode_masktoken(encoder, images: torch.Tensor, occluded: torch.Tensor) -> torch.Tensor:
    """Encode with the occluded patch embeddings REPLACED by the pretraining mask
    token, exactly as models/mae.py applies a mask (apply_mask, before position
    embeddings) -- how an encoder from this repo's pipeline saw masked images."""
    token = getattr(encoder, "pretrain_mask_token", None)
    if token is None:
        raise ValueError("--occlusion-mode masktoken needs a checkpoint with a mask_token "
                         "(this repo's pipeline); converted original-code encoders use 'token'")
    from models.masking import apply_mask
    tokens = encoder.embed_patches(images)
    m = occluded.flatten(1).to(images.device, tokens.dtype)
    return encoder.forward_tokens(apply_mask(tokens, m, token.to(tokens.dtype)))


@torch.no_grad()
def features(encoder, dataset, device, batch_size=256, workers=8,
             occluder: tuple[str, float] | None = None, seed: int = 0, mode: str = "pixel"):
    """(features, labels) for a split. Occluder seeds depend on the data only.
    mode: 'pixel' fills occluded patches with the mean colour, 'token' drops them."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=True)
    gen = torch.Generator().manual_seed(seed)
    out, labels = [], []
    for images, target in loader:
        grid = None
        if occluder is not None and mode in ("token", "masktoken"):
            b, _, h, w = images.shape
            grid = occlusion_grid(b, h // PATCH, w // PATCH, *occluder, gen)
        elif occluder is not None:
            images = occlude(images, *occluder, gen)
        images = images.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if grid is None:
                encoded = encoder(images)
            elif mode == "masktoken":
                encoded = encode_masktoken(encoder, images, grid)
            else:
                encoded = encode_visible(encoder, images, grid)
            pooled = encoder.pool(encoded, mode="cls")
        out.append(pooled.float().cpu())
        labels.append(torch.as_tensor(target))
    return torch.cat(out), torch.cat(labels)


def cached(path: Path, fn):
    if path.exists():
        return torch.load(path)
    value = fn()
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)
    return value


# --------------------------------------------------------------------------- #
# Probes
# --------------------------------------------------------------------------- #

def stable_seed(*parts) -> int:
    """Same value in every process. Python's hash() of a str is salted per
    process, so seeding from it would give each model's job different subsets."""
    return zlib.crc32(repr(parts).encode())


def kshot_indices(labels: torch.Tensor, shots: int, draw: int, dataset: str):
    """Class-balanced subset; the seed depends on dataset, shots and draw only."""
    gen = torch.Generator().manual_seed(stable_seed(dataset, shots, draw))
    picks = []
    for c in labels.unique():
        idx = (labels == c).nonzero().squeeze(1)
        picks.append(idx[torch.randperm(len(idx), generator=gen)[:shots]])
    return torch.cat(picks)


def probe(train_x, train_y, test_x, test_y, n_classes, device, min_steps=2000):
    """Linear probe + kNN. Small subsets get more epochs so every probe takes at
    least `min_steps` optimiser steps -- 100 epochs of a 100-image 1-shot set is
    100 steps, which leaves the classifier undertrained rather than measuring
    the features."""
    steps_per_epoch = math.ceil(len(train_x) / 1024)
    epochs = max(100, math.ceil(min_steps / steps_per_epoch))
    lin = linear_probe(train_x, train_y, test_x, test_y, n_classes=n_classes,
                       epochs=epochs, device=device)
    knn = knn_classify(train_x, train_y, test_x, test_y, n_classes=n_classes,
                       k=min(20, len(train_x)), device=device)
    # Final-epoch accuracy only: best_top1 selects on the test split.
    return {"linear": 100 * lin["linear_probe/top1"],
            "knn": 100 * next(v for k, v in knn.items() if k.startswith("knn"))}


def fit_linear(train_x, train_y, n_classes, device, epochs=100, seed=0):
    """engine.eval.linear_probe's recipe (train-split standardisation, AdamW 1e-3,
    cosine, batch 1024), returning the classifier so ONE fit can score the clean
    test set and every occluded copy of it."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    mean, std = train_x.mean(0, keepdim=True), train_x.std(0, keepdim=True).clamp_min(1e-6)
    x, y = ((train_x - mean) / std).to(device), train_y.to(device)
    clf = torch.nn.Linear(x.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        perm = torch.randperm(len(x), device=device)
        for i in range(0, len(perm), 1024):
            idx = perm[i:i + 1024]
            loss = F.cross_entropy(clf(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    clf.eval()

    @torch.no_grad()
    def score(test_x, test_y):
        pred = clf(((test_x - mean) / std).to(device)).argmax(-1)
        return 100 * (pred == test_y.to(device)).float().mean().item()
    return score


def summarize(runs: list[dict]) -> dict:
    out = {}
    for key in runs[0]:
        vals = torch.tensor([r[key] for r in runs])
        out[key] = {"mean": vals.mean().item(),
                    "std": vals.std().item() if len(vals) > 1 else 0.0, "n": len(vals)}
    return out


# --------------------------------------------------------------------------- #

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--datasets", default="cifar100,flowers102")
    p.add_argument("--lowshot", action="store_true")
    p.add_argument("--occlusion", action="store_true")
    p.add_argument("--occlusion-mode", default="pixel", choices=("pixel", "token", "masktoken", "both"),
                   help="pixel: mean-colour fill; token: drop the tokens (MAE-native); "
                        "masktoken: replace with the pretraining mask token (this repo's pipeline)")
    p.add_argument("--draws", type=int, default=5, help="subsets per k-shot setting")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--set", action="append", default=["eval.reconstruction=null"])
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir)
    (out / "features").mkdir(parents=True, exist_ok=True)
    result_path = out / "transfer_suite.json"
    results = json.loads(result_path.read_text()) if result_path.exists() else {}
    results["checkpoint"] = args.checkpoint
    encoder = load_encoder(args.config, args.checkpoint, args.set, device)
    tf = eval_transform(args.img_size)

    def save():
        result_path.write_text(json.dumps(results, indent=1))

    for name in args.datasets.split(","):
        t0 = time.time()
        nc = num_classes(name)
        train = build_dataset(name, "train", args.img_size, transform=tf)
        test = build_dataset(name, "val", args.img_size, transform=tf)
        kw = dict(batch_size=args.batch_size, workers=args.workers)
        tr_x, tr_y = cached(out / "features" / f"{name}_train.pt",
                            lambda: features(encoder, train, device, **kw))
        te_x, te_y = cached(out / "features" / f"{name}_test.pt",
                            lambda: features(encoder, test, device, **kw))
        res = results.setdefault(name, {})
        res["full"] = probe(tr_x, tr_y, te_x, te_y, nc, device)
        print(f"[{name}] full  linear {res['full']['linear']:.2f}  knn {res['full']['knn']:.2f}",
              flush=True)

        if args.lowshot:
            res["lowshot"] = {}
            for shots in SHOTS[name]:
                if shots is None:
                    continue
                runs = [probe(tr_x[i], tr_y[i], te_x, te_y, nc, device)
                        for i in (kshot_indices(tr_y, shots, d, name) for d in range(args.draws))]
                res["lowshot"][str(shots)] = summarize(runs)
                s = res["lowshot"][str(shots)]
                print(f"[{name}] {shots:>3}-shot  linear {s['linear']['mean']:.2f}"
                      f"±{s['linear']['std']:.2f}  knn {s['knn']['mean']:.2f}"
                      f"±{s['knn']['std']:.2f}", flush=True)
            save()

        if args.occlusion:
            # ONE linear probe fit on clean features scores the clean test set and
            # every occluded copy, so each drop is the same classifier's.
            score = fit_linear(tr_x, tr_y, nc, device)

            def knn(x, y):
                r = knn_classify(tr_x, tr_y, x, y, n_classes=nc, k=20, device=device)
                return 100 * next(iter(r.values()))
            clean = {"linear": score(te_x, te_y), "knn": knn(te_x, te_y)}
            print(f"[{name}] clean       linear {clean['linear']:.2f}  knn {clean['knn']:.2f}",
                  flush=True)
            modes = ("pixel", "token") if args.occlusion_mode == "both" else (args.occlusion_mode,)
            for mode in modes:
                # Pixel results keep their original key so earlier runs stay readable.
                key, tag = {"pixel": ("occlusion", ""), "token": ("occlusion_token", "_tok"),
                            "masktoken": ("occlusion_masktoken", "_mtok")}[mode]
                res[key] = {"clean": clean}
                for kind in OCCLUDERS:
                    for level in LEVELS:
                        seed = stable_seed(name, kind, level)   # same occluders in both modes
                        oc_x, oc_y = cached(
                            out / "features" / f"{name}_test_{kind}{int(level * 100)}{tag}.pt",
                            lambda: features(encoder, test, device, occluder=(kind, level),
                                             seed=seed, mode=mode, **kw))
                        r = {"linear": score(oc_x, oc_y), "knn": knn(oc_x, oc_y)}
                        res[key][f"{kind}_{int(level * 100)}"] = r
                        print(f"[{name}] {mode:5s} {kind:7s} {int(level * 100):>2}%  linear "
                              f"{r['linear']:.2f}  knn {r['knn']:.2f}", flush=True)
            save()
        save()
        print(f"[{name}] done in {time.time() - t0:.0f}s", flush=True)
    print(f"wrote {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
