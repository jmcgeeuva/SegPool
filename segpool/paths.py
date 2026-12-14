"""Storage locations. Each one is an environment variable with a default inside the repository.

    SEGPOOL_DATA      datasets (STL-10, CIFAR, Flowers-102)         storage/datasets
    SEGPOOL_REGIONS   precomputed SAM 2 / SLIC region maps          storage/regions
    SEGPOOL_RUNS      checkpoints, evaluation and analysis outputs  runs

`source paths.sh` sets the same variables for shell scripts and Slurm jobs.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("SEGPOOL_DATA") or REPO / "storage" / "datasets")
REGION_ROOT = Path(os.environ.get("SEGPOOL_REGIONS") or REPO / "storage" / "regions")
RUNS_ROOT = Path(os.environ.get("SEGPOOL_RUNS") or REPO / "runs")
