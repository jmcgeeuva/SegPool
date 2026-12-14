#!/usr/bin/env python
"""Entry point.

    python main.py pretrain --config configs/pretrain/unet_stl10.yaml
    python main.py pretrain --config ... --set mask.source=random seed=1
    python main.py eval     --config ... --checkpoint runs/.../last.pt
    python main.py finetune --config ... --checkpoint runs/.../last.pt

Config resolution, in increasing precedence:

    configs/base.yaml  ->  the file's `_base_` chain  ->  the file itself
                       ->  --set key.path=value  ->  a handful of named flags

Every override is echoed on rank 0. A silent override is how two runs that were
supposed to differ in one variable end up differing in two.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent
CONFIG_ROOT = REPO_ROOT / "configs"


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

def _deep_update(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path, _seen: set | None = None) -> dict:
    """Load a YAML config, resolving its `_base_` chain first.

    `_base_` may be a string or a list; later entries win over earlier ones, and
    the file's own keys win over all of them.
    """
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = CONFIG_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")

    _seen = _seen or set()
    resolved = path.resolve()
    if resolved in _seen:
        raise ValueError(f"circular _base_ chain through {resolved}")
    _seen.add(resolved)

    raw = yaml.safe_load(path.read_text()) or {}
    bases = raw.pop("_base_", [])
    if isinstance(bases, str):
        bases = [bases]

    config: dict = {}
    for base in bases:
        base_path = (path.parent / base) if not str(base).startswith("/") else Path(base)
        if not base_path.exists():
            base_path = CONFIG_ROOT / base
        config = _deep_update(config, load_config(base_path, _seen))
    return _deep_update(config, raw)


def _coerce(text: str):
    """Parse a --set value as YAML so types survive: 0.5 is a float, true is a
    bool, [1,2] is a list, and a bare word stays a string."""
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def apply_overrides(config: dict, assignments: list[str], quiet: bool = False) -> dict:
    for assignment in assignments or []:
        if "=" not in assignment:
            raise ValueError(f"--set expects key.path=value, got {assignment!r}")
        key, raw = assignment.split("=", 1)
        value = _coerce(raw)
        node = config
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        old = node.get(parts[-1], "<not set>")
        node[parts[-1]] = value
        if not quiet:
            print(f"[override] {key} = {value!r}  (was {old!r})")
    return config


def resolve_run_dir(config: dict, args) -> Path:
    """runs/<experiment>/<mask source>/<dataset>/seed<N>.

    Seed last so every seed of one configuration is a sibling directory, which
    is what scripts/evaluation/aggregate.py globs over.
    """
    if args.out_dir:
        return Path(args.out_dir)
    root = Path(config.get("output_root", REPO_ROOT / "runs"))
    return (root / config.get("experiment", "default") / config["mask"]["source"]
            / config["data"]["name"] / f"seed{int(config['seed'])}")


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #

def cmd_pretrain(config: dict, args) -> int:
    from engine.pretrain import pretrain
    from engine.utils import cleanup_distributed, init_distributed, set_seed

    rank, world, local = init_distributed()
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    set_seed(int(config["seed"]), rank=rank,
             deterministic=bool(config.get("deterministic", False)))

    out_dir = resolve_run_dir(config, args)
    config.setdefault("run_name", f"{config['mask']['source']}-{config['data']['name']}"
                                  f"-s{config['seed']}")
    # Every seed of one configuration shares a W&B group, so mean +/- std over
    # seeds is the default view rather than something assembled by hand.
    config.setdefault("group", f"{config.get('experiment', 'default')}/"
                               f"{config['mask']['source']}/{config['data']['name']}")
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[run] {out_dir}")

    try:
        summary = pretrain(config, out_dir, rank=rank, world=world, device=device)
    finally:
        cleanup_distributed()
    if rank == 0:
        print(json.dumps(summary.get("final", {}), indent=2, default=float))
    return 0


def _load_encoder(config: dict, checkpoint: str, device: torch.device,
                  source_overridden: bool = False):
    """Rebuild a pretrained model and load its weights.

    The mask configuration comes from the CHECKPOINT, not from the evaluation
    config, unless the caller explicitly asked for a different source. An
    evaluation config inherits `mask.source` from base.yaml, which is `random`;
    building from that silently produced a model with no learned generator, so
    the checkpoint's generator weights landed in `unexpected` and every
    reconstruction metric was measured under a RANDOM mask. Linear probe and kNN
    never touch the mask and were unaffected, which is exactly what made it easy
    to miss.

    When the caller DOES override the source -- the `permuted` and `inverted`
    controls wrap a trained policy -- the checkpoint's `mask_generator.*` weights
    belong under `mask_generator.inner.*`, and the prefix is rewritten here.
    """
    from engine.pretrain import build_model, build_schedules
    from engine.utils import atomic_save  # noqa: F401  (kept for symmetry)
    from models.masking.controls import _WrappedControl

    if not checkpoint:
        print("[eval] WARNING: no --checkpoint given; evaluating a randomly "
              "initialised encoder. This is only meaningful as a floor.",
              file=sys.stderr)
        ratio, learned_fraction = build_schedules(config)
        model = build_model(config, ratio, learned_fraction)
        return model.to(device).eval(), model

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    trained_cfg = payload.get("config", {})
    trained_mask = trained_cfg.get("mask", {})
    trained_source = trained_mask.get("source")

    if trained_source and not source_overridden:
        if config["mask"].get("source") != trained_source:
            print(f"[eval] mask source {config['mask'].get('source')!r} in the config "
                  f"does not match the checkpoint's {trained_source!r}; using the "
                  f"checkpoint's. Pass --set mask.source=... to override deliberately.")
        config["mask"] = copy.deepcopy(trained_mask)
    # Schedules are defined over the TRAINING run's epoch count, so r(t) at a
    # given epoch means what it meant during pretraining.
    if "train" in trained_cfg:
        config.setdefault("train", {})["epochs"] = trained_cfg["train"].get(
            "epochs", config["train"]["epochs"])

    ratio, learned_fraction = build_schedules(config)
    model = build_model(config, ratio, learned_fraction)

    state = payload["model"]
    if isinstance(model.mask_generator, _WrappedControl):
        prefix = "mask_generator."
        inner = {f"{prefix}inner.{k[len(prefix):]}": v
                 for k, v in state.items() if k.startswith(prefix)}
        if not inner:
            raise KeyError(
                f"{config['mask']['source']!r} wraps a trained policy but the "
                f"checkpoint has no {prefix}* weights to wrap."
            )
        state = {k: v for k, v in state.items() if not k.startswith(prefix)}
        state.update(inner)
        print(f"[eval] remapped {len(inner)} generator tensors into "
              f"mask_generator.inner.* for the {config['mask']['source']!r} control")

    missing, unexpected = model.load_state_dict(state, strict=False)
    # The encoder and decoder must load completely -- they ARE the thing being
    # evaluated. Generator mismatches are tolerated only when the source was
    # deliberately changed.
    core_missing = [k for k in missing if k.startswith(("encoder.", "decoder.", "mask_token"))]
    core_unexpected = [k for k in unexpected if k.startswith(("encoder.", "decoder.", "mask_token"))]
    if core_missing or core_unexpected:
        raise RuntimeError(
            f"checkpoint does not match the model being evaluated.\n"
            f"  missing:    {sorted(core_missing)[:6]}\n"
            f"  unexpected: {sorted(core_unexpected)[:6]}"
        )
    if missing or unexpected:
        print(f"[eval] generator keys missing={len(missing)} unexpected={len(unexpected)} "
              f"(expected when the mask source was deliberately changed)")
    return model.to(device).eval(), model


def _source_overridden(args) -> bool:
    """Did the caller explicitly ask for a mask source on the command line?

    Distinguishes "the config just inherited base.yaml's default" from "I want
    the `inverted` control", which need opposite handling when loading weights.
    """
    return any(a.split("=", 1)[0].strip() == "mask.source" for a in (args.set or []))


def cmd_eval(config: dict, args) -> int:
    from engine.eval import reconstruction_metrics, run_eval_tasks
    from engine.logging import RunLogger
    from engine.utils import set_seed
    from torch.utils.data import DataLoader
    from data.datasets import build_dataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(int(config["seed"]))
    model, full = _load_encoder(config, args.checkpoint, device,
                                source_overridden=_source_overridden(args))

    out_dir = resolve_run_dir(config, args)
    logger = RunLogger(out_dir, config=config, use_wandb=False)

    results = run_eval_tasks(model.encoder, config.get("eval", {}).get("tasks", []), device)

    # Reconstruction fidelity last and labelled as supporting: it is the metric
    # most likely to be over-read, so it is not the first thing in the output.
    recon_cfg = config.get("eval", {}).get("reconstruction")
    if recon_cfg:
        dataset = build_dataset(recon_cfg["name"], split="val",
                                img_size=int(config["model"].get("img_size", 224)),
                                root=recon_cfg.get("root"))
        loader = DataLoader(dataset, batch_size=int(recon_cfg.get("batch_size", 64)),
                            shuffle=False, num_workers=int(recon_cfg.get("num_workers", 8)))
        results.update(reconstruction_metrics(
            full, loader, device, epoch=int(recon_cfg.get("epoch", 0)),
            max_batches=int(recon_cfg.get("max_batches", 0))))

    logger.summarize(results)
    logger.log(results, epoch=-1, console=True)
    print(json.dumps(results, indent=2, default=float))
    return 0


def cmd_finetune(config: dict, args) -> int:
    from engine.finetune import finetune
    from engine.logging import RunLogger
    from engine.utils import set_seed

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(int(config["seed"]))
    model, _ = _load_encoder(config, args.checkpoint, device,
                             source_overridden=_source_overridden(args))
    out_dir = resolve_run_dir(config, args)
    logger = RunLogger(out_dir, config=config, use_wandb=False)

    results: dict = {}
    for task_cfg in config.get("finetune", {}).get("datasets", []):
        results.update(finetune(model.encoder, task_cfg, out_dir, device, logger))
    logger.summarize(results)
    print(json.dumps(results, indent=2, default=float))
    return 0


COMMANDS = {"pretrain": cmd_pretrain, "eval": cmd_eval, "finetune": cmd_finetune}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Both optional so `--list-sources` works on its own; validated below.
    parser.add_argument("command", nargs="?", choices=sorted(COMMANDS))
    parser.add_argument("--config", "-c")
    parser.add_argument("--set", "-s", action="append", default=[], metavar="key.path=value",
                        help="override any config key; repeatable")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--list-sources", action="store_true",
                        help="print every registered mask source and exit")
    args = parser.parse_args()

    if args.list_sources:
        from models.masking import MASK_GENERATORS
        for name, cls in sorted(MASK_GENERATORS.items()):
            print(f"{name:24s} {cls.__doc__.strip().splitlines()[0] if cls.__doc__ else ''}")
        return 0

    if args.command is None or args.config is None:
        parser.error("a command and --config are required")

    quiet = int(os.environ.get("RANK", 0)) != 0
    config = load_config(args.config)
    config = apply_overrides(config, args.set, quiet=quiet)
    if args.seed is not None:
        config["seed"] = args.seed
    config.setdefault("seed", 0)
    config["_command"] = args.command
    config["_config_path"] = str(args.config)

    return COMMANDS[args.command](config, args)


if __name__ == "__main__":
    raise SystemExit(main())
