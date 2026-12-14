"""Compare the parity runs of the assembled SegPool repo against the paper code.

    ~/.conda/envs/bound/bin/python release/compare_parity.py

Pretraining (release/parity_pretrain.sbatch): for each arm, the per-epoch log and the final weights
of new vs old, with old vs old2 as the run-to-run noise floor on the same GPU.
Evaluation: new-repo outputs for SegPool seed 0 vs the stored outputs behind the paper's tables, with
the old tree's re-run (evals_old) as the noise floor where available.
"""
import json
from pathlib import Path

import torch

CHK = Path("/scratch/tkg5kq/segpool_release_check")
STORED = Path("/scratch/tkg5kq/unimask_runs/segpool_pretrain")
TAG = "segpoolorig500_epoch0499"


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{p}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"{p}{k}"] = float(v)
    return out


def max_dev(a, b, scale=100.0):
    keys = sorted(set(a) & set(b))
    devs = {k: abs(a[k] - b[k]) * scale for k in keys}
    k = max(devs, key=devs.get) if devs else None
    return (devs[k] if k else 0.0), k, len(keys), sorted(set(a) ^ set(b))


def weights(run):
    pths = sorted(run.glob("*_0001.pth"))           # final (epoch-2) checkpoint of the short run
    if not pths:
        return None
    sd = torch.load(pths[-1], map_location="cpu", weights_only=False)
    # online weights and the EMA copy (which scores the mask) must both match
    return {**{f"online.{k}": v for k, v in sd["state_dict"].items()},
            **{f"ema.{k}": v for k, v in sd["ema_state_dict"].items()}}


print("== pretraining parity (2 epochs, smoke subset)")
for arm in ("segpool", "hpm"):
    runs = {t: CHK / "pretrain" / f"{arm}_{t}" for t in ("old", "new", "old2", "fresh")}
    logs = {}
    for t, r in runs.items():
        f = next(iter(r.glob("*_log.txt")), None)
        logs[t] = [json.loads(l) for l in f.read_text().splitlines()] if f else None
    if not all(logs[t] for t in ("old", "new", "old2")):
        print(f"  {arm}: missing logs {[t for t, v in logs.items() if not v]}")
        continue
    w = {t: weights(r) for t, r in runs.items()}
    for a, b in (("new", "old"), ("old2", "old"), ("fresh", "old")):
        if not logs.get(a):
            print(f"  {arm:8s} {a}: no log"); continue
        same_log = logs[a] == logs[b]
        diffs = [float((w[a][k].float() - w[b][k].float()).abs().max()) for k in w[b] if torch.is_tensor(w[b][k])]
        print(f"  {arm:8s} {a:4s} vs {b}: logs identical={same_log}  "
              f"weights bit-identical={max(diffs) == 0.0}  max|dw|={max(diffs):.3g}")
    print(f"  {arm:8s} final-epoch log  old={logs['old'][-1]}\n{'':11s}new={logs['new'][-1]}")

print("\n== evaluation parity (SegPool seed 0, epoch 500 checkpoint; deviations in accuracy points)")
E = CHK / "eval"
checks = [("probe", f"evals/{TAG}/summary.json", {"new": E / "evals", "old": E / "evals_old", "fresh-env(v1)": E / "evals_fresh", "fresh-env": E / "evals_fresh2"}),
          ("transfer", f"transfer/{TAG}/transfer_suite.json", {"new": E / "transfer", "fresh-env(v1)": E / "transfer_fresh", "fresh-env": E / "transfer_fresh2"}),
          ("fine-tune", f"finetune/{TAG}_cifar100_seed0/summary.json", {"new": E / "finetune"})]
for name, rel, trees in checks:
    stored = flat(json.loads((STORED / rel).read_text()))
    tail = Path(rel).relative_to(Path(rel).parts[0])
    for tree, root in trees.items():
        f = root / tail
        if not f.exists():
            print(f"  {name:9s} {tree}: not finished"); continue
        a = flat(json.loads(f.read_text()))
        dev, key, n, only = max_dev(a, stored, 100.0 if name != "transfer" else 1.0)
        print(f"  {name:9s} {tree:13s} vs stored: {n} shared metrics, max deviation {dev:.3f} pt ({key})"
              + (f"; {len(only)} metrics only in one" if only else ""))
