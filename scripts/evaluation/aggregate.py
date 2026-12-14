#!/usr/bin/env python
"""Multi-seed results aggregation.

    python scripts/evaluation/aggregate.py runs/imagenet100
    python scripts/evaluation/aggregate.py runs/ --metric cifar10/linear_probe/top1 --csv out.csv

Refuses to emit a single-seed number without --allow-single-seed. That is the
whole point of this script. The predecessor work reported ~1% retrieval and
<1 dB PSNR improvements from single runs, and a reviewer's objection -- that
this is within run-to-run variance -- could not be answered because the variance
was never measured. A single-seed number is not a result, and the tool that
produces the tables should say so rather than leaving it to discipline.

Runs flagged by the collapse detector are excluded unless --include-flagged.
A collapsed run must not quietly become part of a headline mean.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

SEED_PATTERN = re.compile(r"seed(\d+)$")


def discover_runs(root: Path) -> list[Path]:
    """A run directory is one containing summary.json or metrics.jsonl."""
    return sorted({
        path.parent for path in root.rglob("*")
        if path.name in ("summary.json", "metrics.jsonl")
    })


def load_run(run_dir: Path) -> dict | None:
    """Read a run's final metrics, preferring summary.json, falling back to the
    last line of metrics.jsonl for a run that is still going or died late."""
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        payload = json.loads(summary_path.read_text())
        metrics = payload.get("final", payload)
        if isinstance(metrics, dict) and metrics:
            return {k: v for k, v in metrics.items() if isinstance(v, (int, float))}

    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.exists():
        lines = [line for line in metrics_path.read_text().splitlines() if line.strip()]
        if lines:
            record = json.loads(lines[-1])
            return {k: v for k, v in record.items() if isinstance(v, (int, float))}
    return None


def run_identity(run_dir: Path, root: Path) -> tuple[str, int | None]:
    """(configuration, seed) from the path.

    main.py lays runs out as <experiment>/<source>/<dataset>/seed<N>, so the
    configuration is everything above the seed component.
    """
    relative = run_dir.relative_to(root)
    match = SEED_PATTERN.match(relative.name)
    if match:
        return str(relative.parent), int(match.group(1))
    config = json.loads((run_dir / "config.json").read_text()) \
        if (run_dir / "config.json").exists() else {}
    return str(relative), config.get("seed")


def mean_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, float("nan")
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)   # sample std
    return mean, math.sqrt(variance)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--metric", action="append", default=[],
                        help="metric key to report; repeatable. Default: all shared keys")
    parser.add_argument("--min-seeds", type=int, default=3,
                        help="configurations with fewer seeds are reported as incomplete")
    parser.add_argument("--allow-single-seed", action="store_true",
                        help="emit numbers from a single seed anyway (they are not results)")
    parser.add_argument("--include-flagged", action="store_true",
                        help="include runs the collapse detector flagged")
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()

    if not args.root.exists():
        print(f"no such directory: {args.root}", file=sys.stderr)
        return 2

    grouped: dict[str, dict[int, dict]] = defaultdict(dict)
    flagged: list[str] = []
    for run_dir in discover_runs(args.root):
        if (run_dir / "FLAGGED").exists():
            flagged.append(str(run_dir.relative_to(args.root)))
            if not args.include_flagged:
                continue
        metrics = load_run(run_dir)
        if not metrics:
            continue
        configuration, seed = run_identity(run_dir, args.root)
        grouped[configuration][seed if seed is not None else len(grouped[configuration])] = metrics

    if not grouped:
        print(f"no runs found under {args.root}", file=sys.stderr)
        return 1

    if flagged:
        verb = "INCLUDED" if args.include_flagged else "EXCLUDED"
        print(f"[collapse detector] {len(flagged)} flagged run(s) {verb}:", file=sys.stderr)
        for name in flagged:
            print(f"  {name}", file=sys.stderr)
        print(file=sys.stderr)

    metric_keys = args.metric or sorted(
        set.intersection(*(set(m) for seeds in grouped.values() for m in seeds.values()))
    )

    rows, refused = [], []
    for configuration in sorted(grouped):
        seeds = grouped[configuration]
        for key in metric_keys:
            values = [m[key] for m in seeds.values() if key in m]
            if not values:
                continue
            if len(values) < 2 and not args.allow_single_seed:
                refused.append((configuration, key, len(values)))
                continue
            mean, std = mean_std(values)
            rows.append({
                "config": configuration, "metric": key, "n_seeds": len(values),
                "mean": mean, "std": std, "seeds": sorted(seeds),
                "incomplete": len(values) < args.min_seeds,
            })

    width = max((len(r["config"]) for r in rows), default=20)
    print(f"{'configuration':<{width}}  {'metric':<34} {'n':>3}  mean +/- std")
    print("-" * (width + 58))
    for row in rows:
        flag = "  (INCOMPLETE)" if row["incomplete"] else ""
        std = "   n/a" if math.isnan(row["std"]) else f"{row['std']:.4f}"
        print(f"{row['config']:<{width}}  {row['metric']:<34} {row['n_seeds']:>3}  "
              f"{row['mean']:.4f} +/- {std}{flag}")

    if refused:
        print(f"\n[refused] {len(refused)} single-seed metric(s) not reported.",
              file=sys.stderr)
        print("A single-seed number cannot be distinguished from run-to-run "
              "variance, which is the objection this project exists to answer.\n"
              "Run more seeds, or pass --allow-single-seed to print them anyway.",
              file=sys.stderr)
        for configuration, key, count in refused[:10]:
            print(f"  {configuration}  {key}  (n={count})", file=sys.stderr)

    incomplete = [r for r in rows if r["incomplete"]]
    if incomplete:
        print(f"\n[warning] {len(incomplete)} configuration/metric pair(s) have "
              f"fewer than --min-seeds={args.min_seeds} seeds.", file=sys.stderr)

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["config", "metric", "n_seeds", "mean", "std",
                                    "seeds", "incomplete"])
            writer.writeheader()
            for row in rows:
                writer.writerow({**row, "seeds": ",".join(map(str, row["seeds"]))})
        print(f"\nwrote {args.csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
