"""Run logging.

Two sinks, deliberately:

  metrics.jsonl  -- the SOURCE OF TRUTH. One JSON object per log call, appended.
                    scripts/evaluation/aggregate.py reads this and nothing else.
  Weights&Biases -- a mirror, for looking at curves while a run is going.

Aggregation must never depend on a dashboard being reachable. Compute nodes here
may have no outbound network, so W&B defaults to offline mode and is synced
afterwards; if it is unavailable or disabled the run is unaffected and every
reported number is still reproducible from the JSONL.

W&B rather than TensorBoard because it is already installed in the environment,
TensorBoard is not, and W&B's run grouping is exactly the multi-seed primitive
this project needs -- every seed of one configuration shares a `group`, so
mean +/- std is the default view rather than something assembled by hand.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


class RunLogger:
    """Args:
        out_dir : run directory; created if absent
        config  : the resolved config, written to config.json for provenance
        rank    : only rank 0 writes anything
        wandb_mode : 'offline' (default), 'online', or 'disabled'
        group   : W&B run group. Set this to the experiment name so all seeds of
                  one configuration land together.
    """

    def __init__(
        self,
        out_dir: str | Path,
        config: Optional[dict] = None,
        rank: int = 0,
        use_wandb: bool = True,
        wandb_mode: str = "offline",
        project: str = "unimodal-learned-masking",
        run_name: Optional[str] = None,
        group: Optional[str] = None,
    ):
        self.rank = rank
        self.out_dir = Path(out_dir)
        self.is_main = rank == 0
        self._wandb = None
        self._warnings: list[str] = []

        if not self.is_main:
            return

        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.out_dir / "metrics.jsonl"
        self.warnings_path = self.out_dir / "warnings.log"
        if config is not None:
            (self.out_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))

        if use_wandb and wandb_mode != "disabled":
            try:
                import wandb
                os.environ.setdefault("WANDB_MODE", wandb_mode)
                self._wandb = wandb
                wandb.init(project=project, name=run_name, group=group,
                           config=config, dir=str(self.out_dir), mode=wandb_mode,
                           reinit=True)
            except Exception as exc:  # noqa: BLE001
                # A logging backend must never take a training run down with it.
                self.warn(f"W&B unavailable ({exc.__class__.__name__}: {exc}); "
                          f"continuing with metrics.jsonl only")
                self._wandb = None

    # -- metrics --------------------------------------------------------------

    def log(self, metrics: dict[str, Any], *, epoch: int,
            step: Optional[int] = None, console: bool = False) -> None:
        if not self.is_main:
            return
        # Keys prefixed with '_' are large payloads (frequency maps, tensors)
        # kept out of the metric stream; they go to their own files instead.
        scalars = {k: v for k, v in metrics.items() if not k.startswith("_")}
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "epoch": epoch, "step": step, **scalars,
        }
        with self.metrics_path.open("a") as handle:
            handle.write(json.dumps(record, default=float) + "\n")
        if self._wandb is not None:
            self._wandb.log(scalars, step=step if step is not None else epoch)
        if console:
            body = "  ".join(f"{k.split('/')[-1]}={v:.4f}" if isinstance(v, float)
                             else f"{k.split('/')[-1]}={v}" for k, v in scalars.items())
            print(f"[epoch {epoch}] {body}", flush=True)

    def log_array(self, name: str, array, *, epoch: int) -> None:
        """Persist a per-epoch vector (e.g. the per-patch mask frequency map).

        Written as its own JSONL so the metric stream stays scannable -- a 196-
        element array on every line makes metrics.jsonl unreadable by eye and
        slow to parse.
        """
        if not self.is_main:
            return
        path = self.out_dir / f"{name.replace('/', '_')}.jsonl"
        values = array.tolist() if hasattr(array, "tolist") else list(array)
        with path.open("a") as handle:
            handle.write(json.dumps({"epoch": epoch, "values": values}) + "\n")

    def log_image(self, name: str, figure, *, epoch: int) -> None:
        if not self.is_main:
            return
        image_dir = self.out_dir / "images"
        image_dir.mkdir(exist_ok=True)
        path = image_dir / f"{name}_epoch{epoch:04d}.png"
        figure.savefig(path, dpi=110, bbox_inches="tight")
        if self._wandb is not None:
            self._wandb.log({f"images/{name}": self._wandb.Image(str(path))}, step=epoch)

    # -- warnings -------------------------------------------------------------

    def warn(self, message: str, *, epoch: Optional[int] = None) -> None:
        """Loud, persistent warning. Used by the collapse detector.

        Written to warnings.log as well as stderr: a run that collapsed at epoch
        30 of 400 has its warning scrolled off the job log by the time anyone
        looks, and a file that exists is the flag that the run is suspect.
        """
        prefix = f"[epoch {epoch}] " if epoch is not None else ""
        line = f"{prefix}{message}"
        self._warnings.append(line)
        if not self.is_main:
            return
        print(f"[WARNING] {line}", file=sys.stderr, flush=True)
        with self.warnings_path.open("a") as handle:
            handle.write(line + "\n")

    def flag_run(self, reason: str) -> None:
        """Mark the whole run as suspect with a file the aggregation script reads.

        scripts/evaluation/aggregate.py refuses to fold a flagged run into a reported mean
        without an explicit override, so a collapsed run cannot quietly become
        part of a headline number.
        """
        if not self.is_main:
            return
        flag = self.out_dir / "FLAGGED"
        with flag.open("a") as handle:
            handle.write(f"{datetime.now(timezone.utc).isoformat()}  {reason}\n")
        print(f"[FLAGGED] {self.out_dir.name}: {reason}", file=sys.stderr, flush=True)

    # -- finalisation ---------------------------------------------------------

    def summarize(self, summary: dict) -> None:
        if not self.is_main:
            return
        (self.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
        if self._wandb is not None:
            self._wandb.summary.update({k: v for k, v in summary.items()
                                        if not k.startswith("_")})

    def close(self) -> None:
        if self.is_main and self._wandb is not None:
            self._wandb.finish()
