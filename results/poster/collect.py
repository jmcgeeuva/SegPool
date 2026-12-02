"""Gather every number the poster shows into poster_data.json.

    ~/.conda/envs/bound/bin/python results/final/snapshot.py   # scratch -> results/final
    ~/.conda/envs/bound/bin/python results/poster/collect.py   # results/final -> poster_data.json

Reads ONLY the frozen snapshot in results/final (see its README), never /scratch,
so the poster can be rebuilt after scratch is purged. A value whose file is
missing is null, and the poster prints it as "pending".
"""
import json
import statistics as st
from pathlib import Path

FINAL = Path(__file__).resolve().parents[1] / "final"
DATASETS = ["cifar10", "cifar100", "flowers102"]


def summary(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def probe(run: Path):
    s = summary(run / "summary.json")
    if s is None:
        return None
    return {
        "linear": {d: 100 * s[f"{d}/linear_probe/top1"] for d in DATASETS},
        "knn": {d: 100 * s[f"{d}/knn20/top1"] for d in DATASETS},
    }


def finetune(arm_dir: Path, ds: str, seeds):
    vals = []
    for seed in seeds:
        s = summary(arm_dir / f"finetune_{ds}_seed{seed}" / "summary.json")
        if s is not None:
            vals.append(100 * s[f"{ds}/finetune/top1"])
    if not vals:
        return None
    return {"mean": st.mean(vals), "std": st.stdev(vals) if len(vals) > 1 else None, "n": len(vals)}


def transfer(arm_dir: Path):
    """Token-drop occlusion (frozen linear probe + kNN, probe fit on clean features)."""
    out = {}
    for sub in ("transfer_cifar100_flowers", "transfer_finegrained"):
        s = summary(arm_dir / sub / "transfer_suite.json")
        for ds, r in (s or {}).items():
            if isinstance(r, dict) and "occlusion_token" in r:
                out[ds] = r["occlusion_token"]
    return out or None


O, U, I = FINAL / "orig_stl10", FINAL / "ours_stl10", FINAL / "imagenet1k"
data = {
    "ours_stl10": {
        arm: {"probe": probe(U / arm / "probe_epoch0499"),
              "ft_c100": finetune(U / arm, "cifar100", (0, 1, 2)),
              "ft_c10": finetune(U / arm, "cifar10", (0,))}
        for arm in ("random", "hpm", "segpool")
    },
    "orig_stl10": {
        arm: {"probe": {ep: probe(O / arm / f"probe_epoch{ep:04d}") for ep in (199, 299, 399, 499)},
              "ft_c100": finetune(O / arm, "cifar100", (0, 1, 2)),
              "ft_c10": finetune(O / arm, "cifar10", (0,)),
              "occlusion_token": transfer(O / arm)}
        for arm in ("mae", "hpm", "segpool")
    },
    "imagenet": {
        arm: {"probe": probe(I / arm / "probe_epoch0199"),
              "ft_c100": finetune(I / arm, "cifar100", (0,)),
              "ft_flowers": finetune(I / arm, "flowers102", (0, 1, 2))}
        for arm in ("random", "curriculum")
    },
}
out = Path(__file__).with_name("poster_data.json")
out.write_text(json.dumps(data, indent=1))
missing = [f"orig {a} probe {ep}" for a, v in data["orig_stl10"].items()
           for ep, p in v["probe"].items() if p is None]
missing += [f"orig {a} ft_c100" for a, v in data["orig_stl10"].items() if v["ft_c100"] is None]
missing += [f"orig {a} occlusion" for a, v in data["orig_stl10"].items() if v["occlusion_token"] is None]
print("wrote", out, "| pending:", missing or "none")
