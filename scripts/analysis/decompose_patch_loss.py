#!/usr/bin/env python
"""Is per-patch reconstruction loss a property of the IMAGE or of the MODEL?

The go/no-go experiment for ignorance-based masking. It is offline: it reads
checkpoints that already exist and trains nothing.

WHY THIS IS THE FIRST EXPERIMENT
--------------------------------
Decompose the per-patch loss of the current model against the best achievable
predictor in the model class:

    l_i(theta_t)  =  a_i        +  e_i(t)
                     aleatoric      epistemic
                     Var(x_i|x_V)   excess risk
                     STATIONARY     DECAYS TO ZERO

HPM -- and any policy that ranks patches by a single model's loss at a single
moment, including the adversarial one -- ranks `a_i + e_i(t)`. If Var_i(a) is
large relative to Var_i(e), that ranking is a fixed image-statistics detector
with a transient on top, and no amount of scorer capacity changes it.

The proposed alternative ranks a DIFFERENCE of two models on the same patch
under the same conditioning set, which cancels a_i exactly:

    u_i = l_i(theta_lagged) - l_i(theta_t)  =  e_i(t-tau) - e_i(t)

That is only worth building if (a) the stationary component really does
dominate, and (b) ranking by the difference actually selects different patches
than ranking by the raw loss. Both are measurable right now, from checkpoints,
in minutes. This script measures them.

WHAT IT DOES
------------
For a fixed batch of images and a FIXED random mask held constant across every
checkpoint, record the per-patch L1 reconstruction loss l_i(t) at each
checkpoint t, then report:

  1. stationary_fraction   how much of the cross-patch loss structure is
                           time-invariant, after removing the global decay
  2. rank_stability        Spearman(l(t1), l(t2)) across patches
  3. texture_corr          Spearman(l(t), fixed image statistics of the patch)
  4. loss_vs_lp            Spearman(l(t), l(t-1) - l(t)) and the top-k overlap,
                           reported against the chance floor
  5. lp_stationary         whether learning progress is ITSELF a fixed map

THREE THINGS THAT WOULD SILENTLY INVALIDATE THIS, AND HOW THEY ARE HANDLED
--------------------------------------------------------------------------
* The pretraining transform is a RandomResizedCrop, so the same dataset index
  gives different pixels on every call and l_i(t1) and l_i(t2) would be measured
  on different images. This uses the deterministic `val` transform.
* The conditioning set determines a_i, so the mask must be identical at every
  checkpoint. One mask is drawn per image from a fixed seed and reused. Several
  independent draws are used as replicates and reported as a spread.
* The overall loss level falls over training. That global decay is neither a_i
  nor a patch-specific signal, and left in it inflates every correlation. The
  per-checkpoint mean over patches is removed before the decomposition.

Everything runs in fp32: the quantity of interest is a difference between
checkpoints, and bf16 carries about three decimal digits.

    python scripts/analysis/decompose_patch_loss.py \
        --run-dir runs/stl10_prelim/random/stl10/seed0 \
        --num-images 256 --mask-draws 3 --out runs/analysis/decompose_random.json

Use the `random` arm. Its masks were not chosen by a policy, so its per-patch
losses are not conditioned on a selection rule -- which is what makes it the
clean measurement of the data's own structure.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.datasets import build_dataset                      # noqa: E402
from engine.pretrain import build_model, build_schedules     # noqa: E402
from engine.utils import analysis_dir, write_run_meta       # noqa: E402
from models.masking import apply_mask                        # noqa: E402
from models.patchify import patchify                         # noqa: E402


# --------------------------------------------------------------------------- #
# Rank statistics
# --------------------------------------------------------------------------- #

def _rank(x: torch.Tensor) -> torch.Tensor:
    """Ordinal ranks along the last axis.

    Ties are broken arbitrarily rather than averaged. The values ranked here are
    continuous reconstruction losses, so exact ties are measure-zero; this would
    be wrong for a discrete score.
    """
    order = x.argsort(dim=-1)
    ranks = torch.empty_like(order)
    positions = torch.arange(x.shape[-1], device=x.device).expand_as(order)
    ranks.scatter_(-1, order, positions)
    return ranks.to(torch.float64)


def _pearson(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a - a.mean(dim=-1, keepdim=True)
    b = b - b.mean(dim=-1, keepdim=True)
    denom = (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)
    return (a * b).sum(dim=-1) / denom


def spearman(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-row Spearman correlation across the last axis."""
    return _pearson(_rank(a), _rank(b))


def topk_overlap(a: torch.Tensor, b: torch.Tensor, k: int) -> dict:
    """Agreement between TopK(a) and TopK(b), against the chance floor.

    At a 75% mask ratio k is 147 of 196, so two UNRELATED selections already
    share about 110 patches and score IoU 0.60. Reporting a raw IoU without the
    floor makes an uninformative policy look like a decisive one, so the
    chance-corrected figure is the one to read: 0 is chance, 1 is identical.
    """
    n = a.shape[-1]
    sel_a = torch.zeros_like(a, dtype=torch.bool).scatter_(-1, a.topk(k, dim=-1).indices, True)
    sel_b = torch.zeros_like(b, dtype=torch.bool).scatter_(-1, b.topk(k, dim=-1).indices, True)
    inter = (sel_a & sel_b).sum(-1).to(torch.float64)
    union = (sel_a | sel_b).sum(-1).to(torch.float64)
    expected = k * k / n
    return {
        "k": k,
        "iou": float((inter / union.clamp_min(1)).mean()),
        "iou_chance": float(expected / (2 * k - expected)),
        "adjusted": float(((inter - expected) / max(k - expected, 1e-9)).mean()),
    }


# --------------------------------------------------------------------------- #
# Fixed image statistics -- the "is this just a texture detector" reference
# --------------------------------------------------------------------------- #

def patch_statistics(images: torch.Tensor, patch_size: int) -> dict:
    """Per-patch image statistics that do not depend on the model at all.

    variance   raw pixel variance within the patch. The obvious difficulty
               correlate, but `norm_pix_loss` standardises each target patch by
               its own mean and std, so a good chunk of it is already divided
               out of the loss.
    roughness  mean absolute adjacent-pixel difference, divided by the patch's
               own std. Scale-free by construction, so it SURVIVES the
               norm_pix_loss standardisation -- which makes it the statistic
               that matters here. High for texture and noise, low for smooth
               gradients whatever their contrast.
    """
    b, c, _, _ = images.shape
    p = patch_size
    flat = patchify(images, p)                                  # (B, N, C*P*P)
    n = flat.shape[1]
    grid = flat.reshape(b, n, c, p, p).to(torch.float64)

    var = grid.reshape(b, n, -1).var(dim=-1, unbiased=False)
    std = var.sqrt().clamp_min(1e-6)
    dh = (grid[..., 1:, :] - grid[..., :-1, :]).abs().mean(dim=(-3, -2, -1))
    dw = (grid[..., :, 1:] - grid[..., :, :-1]).abs().mean(dim=(-3, -2, -1))
    return {"variance": var, "roughness": (dh + dw) / (2 * std)}


def trivial_loss_floor(model, images: torch.Tensor) -> float:
    """Loss of the do-nothing predictor: output zeros for every patch.

    Under `norm_pix_loss` each target patch is standardised to zero mean and
    unit variance, so predicting a constant zero scores mean|z| -- about 0.8 for
    image patches. A model at that number has learned nothing that survives to
    this distribution, and every per-patch quantity computed from its loss is a
    ranking of noise.

    This is the same class of error as the target-statistics leak in the PSNR
    figures: a number that looks like performance until the floor is put next to
    it. It is reported first for exactly that reason.
    """
    target, _, _ = model.build_target(images)
    error = target.abs() if model.loss_type == "l1" else target ** 2
    return float(error.mean())


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #

@torch.no_grad()
def per_patch_loss(model, images: torch.Tensor, mask_value: torch.Tensor) -> torch.Tensor:
    """l_i for EVERY patch under an externally supplied mask.

    Deliberately not `model.forward`: that would let the checkpoint's own mask
    generator choose the patches, and the whole measurement depends on the
    conditioning set being identical across checkpoints. The steps below are
    otherwise the same code path as `MaskedAutoencoder.forward`.
    """
    tokens = model.encoder.embed_patches(images)
    masked = apply_mask(tokens, mask_value, model.mask_token)
    pred = model.decoder(model.encoder.forward_tokens(masked))
    target, _, _ = model.build_target(images)
    error = (pred - target).abs() if model.loss_type == "l1" else (pred - target) ** 2
    return error.mean(dim=-1).to(torch.float64)                 # (B, N)


def find_checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    found = []
    for path in sorted(run_dir.glob("epoch*.pt")):
        match = re.search(r"epoch(\d+)", path.name)
        if match:
            found.append((int(match.group(1)), path))
    if len(found) < 2:
        raise SystemExit(
            f"need at least two epoch*.pt checkpoints in {run_dir}, found {len(found)}. "
            f"The measurement is a comparison across training time; one checkpoint "
            f"cannot separate a stationary component from a decaying one."
        )
    return sorted(found)


def fixed_batch(cfg: dict, num_images: int, seed: int) -> torch.Tensor:
    """A deterministic set of images under the deterministic transform.

    `split='val'` rather than `'pretrain'`: the pretraining transform is a
    RandomResizedCrop, so index j yields different pixels on every access and
    l_i(t1), l_i(t2) would not be measured on the same image.
    """
    dataset = build_dataset(cfg["data"]["name"], split="val",
                            img_size=int(cfg["model"].get("img_size", 224)),
                            root=cfg["data"].get("root"))
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:num_images].tolist()
    items = []
    for j in indices:
        item = dataset[j]
        items.append(item[0] if isinstance(item, (tuple, list)) else item)
    return torch.stack(items)


def fixed_masks(num_images: int, num_patches: int, ratio: float,
                draws: int, seed: int) -> torch.Tensor:
    """(draws, B, N) binary masks with exactly k ones per row, fixed for the run.

    Held constant across checkpoints so the conditioning set -- and therefore
    a_i -- is the same everywhere. Several independent draws are replicates:
    they say how much of the answer is a property of the data rather than of one
    lucky mask.
    """
    k = round(ratio * num_patches)
    generator = torch.Generator().manual_seed(seed)
    noise = torch.rand(draws, num_images, num_patches, generator=generator)
    masks = torch.zeros_like(noise)
    masks.scatter_(-1, noise.topk(k, dim=-1).indices, 1.0)
    return masks


# --------------------------------------------------------------------------- #
# Decomposition
# --------------------------------------------------------------------------- #

def variance_decomposition(loss: torch.Tensor) -> dict:
    """Two-way decomposition of l_i(t) over (checkpoint, patch), per image.

        l_i(t) = mu(t) + a_i + e_i(t)

    mu(t) -- the global loss level, which falls over training -- is removed
    first. It is neither aleatoric nor patch-specific, and leaving it in makes
    every patch look correlated with every other simply because they all
    improve together.

    Returns the fraction of the remaining sum of squares carried by the
    time-invariant patch effect a_i. The reconstruction is deterministic given
    (image, mask, checkpoint), so there is no measurement noise to correct for;
    the figure describes the observed checkpoint grid exactly.
    """
    centred = loss - loss.mean(dim=-1, keepdim=True)            # remove mu(t)
    patch_effect = centred.mean(dim=0)                          # (B, N)  = a_i
    ss_total = (centred ** 2).sum(dim=(0, -1))
    ss_patch = centred.shape[0] * (patch_effect ** 2).sum(dim=-1)
    return {
        "stationary_fraction": float((ss_patch / ss_total.clamp_min(1e-12)).mean()),
        "patch_effect": patch_effect,
    }


def analyse(loss: torch.Tensor, stats: dict, epochs: list[int], k: int) -> dict:
    """loss: (T, B, N) float64, one fixed mask draw."""
    out: dict = {"mean_loss_by_epoch": {str(e): float(loss[i].mean())
                                        for i, e in enumerate(epochs)}}

    decomp = variance_decomposition(loss)
    out["stationary_fraction"] = decomp["stationary_fraction"]

    # (2) rank stability across checkpoints
    out["rank_stability"] = {
        f"{epochs[i]}->{epochs[j]}": float(spearman(loss[i], loss[j]).mean())
        for i in range(len(epochs)) for j in range(i + 1, len(epochs))
    }

    # (3) is the ranking a fixed image statistic?
    out["texture_corr"] = {
        name: {str(e): float(spearman(loss[i], value).mean())
               for i, e in enumerate(epochs)}
        for name, value in stats.items()
    }

    # (4) does learning progress select different patches than raw loss?
    #     progress_i = l_i(t-1) - l_i(t), both under the SAME mask, so a_i cancels.
    progress = loss[:-1] - loss[1:]                             # (T-1, B, N)
    out["loss_vs_progress"] = {}
    for i in range(progress.shape[0]):
        tag = f"{epochs[i]}->{epochs[i + 1]}"
        current = loss[i + 1]
        out["loss_vs_progress"][tag] = {
            "spearman": float(spearman(current, progress[i]).mean()),
            "topk_mask_ratio": topk_overlap(current, progress[i], k),
            "topk_quarter": topk_overlap(current, progress[i], max(1, loss.shape[-1] // 4)),
        }

    # (5) is learning progress itself just another fixed map?
    if progress.shape[0] >= 2:
        out["progress_stationary_fraction"] = \
            variance_decomposition(progress)["stationary_fraction"]
        out["progress_texture_corr"] = {
            name: float(spearman(progress[-1], value).mean())
            for name, value in stats.items()
        }
        out["progress_rank_stability"] = {
            f"{epochs[i + 1]}->{epochs[j + 1]}":
                float(spearman(progress[i], progress[j]).mean())
            for i in range(progress.shape[0]) for j in range(i + 1, progress.shape[0])
        }
    return out


# --------------------------------------------------------------------------- #
# Verdict
# --------------------------------------------------------------------------- #

def verdict(summary: dict) -> list[str]:
    """The go/no-go read. Thresholds are the ones the analysis was designed
    around; they are judgement calls, not derived quantities, and the printed
    numbers matter more than the labels."""
    lines = []
    over_floor = summary.get("loss_over_floor_by_epoch", {})
    worst = max(over_floor.values()) if over_floor else 0.0
    if worst >= 0.98:
        at = [e for e, v in over_floor.items() if v >= 0.98]
        lines.append(
            f"STOP  epochs {at} sit at or above the trivial-predictor floor "
            f"(worst {worst:.3f} x). On this distribution those checkpoints do not "
            f"reconstruct anything, so their per-patch losses rank noise and every "
            f"figure below is measured on top of that. Resolve this before reading "
            f"any of it: it invalidates HPM's signal as much as the proposed one.")
    stationary = summary["stationary_fraction"]["mean"]
    stability = max(summary["rank_stability"]["mean"].values())
    adjusted = max(v["topk_mask_ratio"]["adjusted"]
                   for v in summary["loss_vs_progress"].values())
    texture = max(abs(v) for stat in summary["texture_corr"].values()
                  for v in stat.values())

    if stationary > 0.7:
        lines.append(
            f"GO  stationary fraction {stationary:.3f} > 0.70: most of what a raw-loss "
            f"policy ranks is time-invariant, so there is a real aleatoric component "
            f"to cancel.")
    elif stationary < 0.4:
        lines.append(
            f"NO-GO  stationary fraction {stationary:.3f} < 0.40: the patch loss "
            f"ranking is already mostly model state, so HPM is not the fixed detector "
            f"the premise assumes and cancelling a_i buys little.")
    else:
        lines.append(
            f"WEAK  stationary fraction {stationary:.3f} is between 0.40 and 0.70: a "
            f"real but not dominant aleatoric component. Expect a small effect.")

    if adjusted > 0.8:
        lines.append(
            f"NO-GO  chance-adjusted top-k overlap {adjusted:.3f} > 0.80: ranking by "
            f"learning progress selects nearly the same patches as ranking by raw "
            f"loss. The method would be a reparameterisation of HPM.")
    else:
        lines.append(
            f"GO  chance-adjusted top-k overlap {adjusted:.3f} <= 0.80: progress and "
            f"raw loss select materially different patches, so the two policies are "
            f"distinguishable in principle.")

    lines.append(
        f"{'NOTE ' if texture > 0.5 else '     '}peak |Spearman(loss, fixed image "
        f"statistic)| = {texture:.3f}"
        + ("  -- raw-loss ranking is substantially a texture detector; this is the "
           "figure for the aleatoric-attractor argument." if texture > 0.5 else ""))
    lines.append(f"     peak cross-checkpoint rank stability = {stability:.3f}")

    if "progress_stationary_fraction" in summary:
        lp_stat = summary["progress_stationary_fraction"]["mean"]
        if lp_stat > 0.7:
            lines.append(
                f"CAUTION  learning progress is itself {lp_stat:.3f} stationary: the "
                f"proposed signal is also largely a fixed map, just a different one.")
        else:
            lines.append(
                f"     learning progress stationary fraction = {lp_stat:.3f} "
                f"(lower is better: it means the signal tracks the model, not the image).")
    return lines


def merge_draws(per_draw: list[dict]) -> dict:
    """Mean and spread across independent mask draws.

    The spread is the honest error bar here: it says how much of the answer is a
    property of the data and how much is a property of one mask.
    """
    def stack(get):
        return [get(d) for d in per_draw]

    def stat(values):
        t = torch.tensor(values, dtype=torch.float64)
        return {"mean": float(t.mean()), "std": float(t.std(unbiased=False)),
                "draws": [float(v) for v in values]}

    merged: dict = {
        "stationary_fraction": stat(stack(lambda d: d["stationary_fraction"])),
        "mean_loss_by_epoch": {
            key: stat(stack(lambda d, key=key: d["mean_loss_by_epoch"][key]))["mean"]
            for key in per_draw[0]["mean_loss_by_epoch"]},
        "rank_stability": {
            "mean": {key: stat(stack(lambda d, key=key: d["rank_stability"][key]))["mean"]
                     for key in per_draw[0]["rank_stability"]}},
        "texture_corr": {
            name: {key: stat(stack(lambda d, n=name, key=key: d["texture_corr"][n][key]))["mean"]
                   for key in per_draw[0]["texture_corr"][name]}
            for name in per_draw[0]["texture_corr"]},
        "loss_vs_progress": {
            key: {
                "spearman": stat(stack(lambda d, key=key: d["loss_vs_progress"][key]["spearman"])),
                "topk_mask_ratio": {
                    field: stat(stack(lambda d, key=key, f=field:
                                      d["loss_vs_progress"][key]["topk_mask_ratio"][f]))["mean"]
                    for field in ("k", "iou", "iou_chance", "adjusted")},
                "topk_quarter": {
                    field: stat(stack(lambda d, key=key, f=field:
                                      d["loss_vs_progress"][key]["topk_quarter"][f]))["mean"]
                    for field in ("k", "iou", "iou_chance", "adjusted")},
            }
            for key in per_draw[0]["loss_vs_progress"]},
    }
    if "progress_stationary_fraction" in per_draw[0]:
        merged["progress_stationary_fraction"] = \
            stat(stack(lambda d: d["progress_stationary_fraction"]))
        merged["progress_texture_corr"] = {
            name: stat(stack(lambda d, n=name: d["progress_texture_corr"][n]))["mean"]
            for name in per_draw[0]["progress_texture_corr"]}
        merged["progress_rank_stability"] = {
            key: stat(stack(lambda d, key=key: d["progress_rank_stability"][key]))["mean"]
            for key in per_draw[0]["progress_rank_stability"]}
    return merged


# --------------------------------------------------------------------------- #

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True,
                        help="directory holding epoch*.pt from ONE pretraining run")
    parser.add_argument("--num-images", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--mask-draws", type=int, default=3,
                        help="independent fixed masks, used as replicates")
    parser.add_argument("--mask-ratio", type=float, default=None,
                        help="default: the checkpoint's own r(t) at its final epoch")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None,
                        help="explicit JSON path, bypassing the timestamped "
                             "directory. Only for one-offs.")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    checkpoints = find_checkpoints(run_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("[warn] no CUDA: a ViT-B forward over every checkpoint will be slow. "
              "Submit scripts/slurm/decompose.sbatch instead.", file=sys.stderr)

    payload = torch.load(checkpoints[-1][1], map_location="cpu", weights_only=False)
    cfg = payload["config"]
    ratio_schedule, learned_fraction = build_schedules(cfg)
    model = build_model(cfg, ratio_schedule, learned_fraction).to(device).eval()
    mask_ratio = args.mask_ratio if args.mask_ratio is not None else \
        ratio_schedule.at(int(cfg["train"]["epochs"]) - 1)

    print(f"[setup] run          {run_dir}")
    print(f"[setup] checkpoints  {[e for e, _ in checkpoints]}")
    print(f"[setup] arm          mask.source={cfg['mask']['source']}  "
          f"dataset={cfg['data']['name']}  norm_pix_loss={cfg['train'].get('norm_pix_loss')}")
    print(f"[setup] mask ratio   {mask_ratio}  ({round(mask_ratio * model.num_patches)} "
          f"of {model.num_patches} patches)")

    images = fixed_batch(cfg, args.num_images, args.seed)
    stats_cpu = patch_statistics(images, model.patch_size)
    floor = trivial_loss_floor(model, images.to(torch.float32))
    print(f"[setup] trivial floor {floor:.5f}  (loss of predicting zero for every "
          f"patch; a checkpoint at or above this has learned nothing that reaches "
          f"this distribution)")
    masks = fixed_masks(images.shape[0], model.num_patches, mask_ratio,
                        args.mask_draws, args.seed + 1)

    # (draws, T, B, N)
    losses = torch.zeros(args.mask_draws, len(checkpoints), images.shape[0],
                         model.num_patches, dtype=torch.float64)

    for t, (epoch, path) in enumerate(checkpoints):
        state = torch.load(path, map_location="cpu", weights_only=False)["model"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        core = [k for k in list(missing) + list(unexpected)
                if k.startswith(("encoder.", "decoder.", "mask_token"))]
        if core:
            raise RuntimeError(f"{path} does not match the model being measured: {core[:6]}")
        model.eval()
        for start in range(0, images.shape[0], args.batch_size):
            chunk = images[start:start + args.batch_size].to(device, torch.float32)
            for d in range(args.mask_draws):
                mask = masks[d, start:start + args.batch_size].to(device, torch.float32)
                losses[d, t, start:start + chunk.shape[0]] = \
                    per_patch_loss(model, chunk, mask).cpu()
        level = float(losses[:, t].mean())
        print(f"[measure] epoch {epoch:>4}  mean loss {level:.5f}"
              f"  ({level / floor:.3f} x floor{'  <-- AT OR ABOVE THE FLOOR' if level >= floor else ''})")

    epochs = [e for e, _ in checkpoints]
    k = round(mask_ratio * model.num_patches)
    per_draw = [analyse(losses[d], stats_cpu, epochs, k) for d in range(args.mask_draws)]
    summary = merge_draws(per_draw)
    summary["trivial_loss_floor"] = floor
    summary["loss_over_floor_by_epoch"] = {
        str(e): float(losses[:, i].mean()) / floor for i, e in enumerate(epochs)}
    summary["_setup"] = {
        "run_dir": str(run_dir), "epochs": epochs, "mask_source": cfg["mask"]["source"],
        "dataset": cfg["data"]["name"], "num_images": int(images.shape[0]),
        "mask_ratio": float(mask_ratio), "mask_draws": args.mask_draws,
        "num_patches": int(model.num_patches), "seed": args.seed,
        "norm_pix_loss": bool(cfg["train"].get("norm_pix_loss", True)),
    }

    print()
    print(json.dumps({k_: v for k_, v in summary.items() if not k_.startswith("_")},
                     indent=2, default=float))
    print()
    print("=" * 78)
    for line in verdict(summary):
        print(line)
    print("=" * 78)

    # Always written now, and always somewhere new: this is a handful of
    # correlations that cost GPU time, and the old default discarded them unless
    # someone remembered to pass --out.
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = analysis_dir(f"decompose_{run_dir.name}")
        write_run_meta(out_dir, run_dir=str(run_dir), epochs=epochs,
                       num_images=int(images.shape[0]), mask_draws=args.mask_draws,
                       mask_ratio=float(mask_ratio))
        out = out_dir / "decomposition.json"
    out.write_text(json.dumps(summary, indent=2, default=float))
    print(f"\n[written] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
