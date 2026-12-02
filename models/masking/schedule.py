"""Masking-ratio schedules.

The scheduled masking ratio r(t) is the anti-collapse mechanism of this project,
not a hyperparameter. It therefore lives in its own module, is constructed once
per run, and is handed to EVERY mask source -- learned, heuristic, prior and
control alike -- through the same constructor argument.

Why that matters: in the predecessor multimodal work the learned arm ramped a
schedule while the random baseline sat at a fixed ratio, which on its own could
explain a reconstruction gap. Making the schedule a shared object that all
sources receive means the ratio cannot silently differ between arms; see
tests/test_ratio_invariant.py, which asserts it for every registered source.

Two independent schedules are defined here:

  Schedule            -- r(t), the fraction of patches that are MASKED. Shared by
                         every source. Enforced exactly under `topk` enforcement.

  LearnedFraction     -- rho(t), the fraction of the k = r(t)*N mask budget that
                         is chosen by the learned scorer rather than drawn at
                         random. Applies only to learned sources; heuristic
                         sources ignore it. This is the quantity the predecessor
                         repo actually ramped (its `random_ratio` was 1 - rho).
                         Because it redistributes a budget that r(t) already
                         fixed, it CANNOT change the realized ratio.

Keeping these separate is deliberate. Collapsing them -- ramping the mask ratio
itself from 1.0 -- means the encoder sees zero visible tokens for the whole hold
period and the scorer receives no gradient that distinguishes patches (top-k with
k = N selects everything regardless of score). That configuration is still
expressible (see `Schedule.maskvlm_literal`) but it is not the default.
"""

from __future__ import annotations

from dataclasses import dataclass


def end_epoch_from_config(cfg: dict) -> int | None:
    """A config's optional `end_epoch`: None (ramp to the last epoch) when absent."""
    value = cfg.get("end_epoch")
    return None if value is None else int(value)


@dataclass
class Schedule:
    """Piecewise schedule: hold at `start` for `warmup_epochs`, then linearly
    interpolate to `final` by `end_epoch`, then hold at `final`.

    `end_epoch` is the 0-indexed epoch at which `final` is reached. Unset, it is
    the last epoch of the run, so the ramp spans everything after the hold. Set
    it earlier to ramp and then hold, e.g. over the first half of a run:
    Schedule(start=0.0, final=0.5, warmup_epochs=0, end_epoch=249, total_epochs=500).

    A constant schedule is `start == final` (the `constant` classmethod).
    """

    start: float
    final: float
    warmup_epochs: int
    total_epochs: int
    name: str = "ratio"
    end_epoch: int | None = None

    def __post_init__(self) -> None:
        for field in ("start", "final"):
            value = getattr(self, field)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{self.name}.{field} must be in [0, 1], got {value}")
        if self.warmup_epochs < 0:
            raise ValueError(f"{self.name}.warmup_epochs must be >= 0")
        if self.total_epochs <= 0:
            raise ValueError(f"{self.name}.total_epochs must be > 0")
        if self.warmup_epochs >= self.total_epochs and self.start != self.final:
            raise ValueError(
                f"{self.name}: warmup_epochs={self.warmup_epochs} covers the whole "
                f"run of {self.total_epochs} epochs, so the decay from {self.start} "
                f"to {self.final} would never happen. Either shorten the warmup or "
                f"set start == final to make the constant schedule explicit."
            )
        if self.end_epoch is not None and not (
                self.warmup_epochs < self.end_epoch <= self.total_epochs - 1):
            raise ValueError(
                f"{self.name}.end_epoch={self.end_epoch} must be after warmup_epochs="
                f"{self.warmup_epochs} and no later than the last epoch "
                f"({self.total_epochs - 1}), or the ramp would be empty or never finish."
            )

    # -- constructors ---------------------------------------------------------

    @classmethod
    def constant(cls, value: float, total_epochs: int, name: str = "ratio") -> "Schedule":
        return cls(start=value, final=value, warmup_epochs=0,
                   total_epochs=total_epochs, name=name)

    @classmethod
    def maskvlm_literal(cls, total_epochs: int = 50, warmup_epochs: int = 25) -> "Schedule":
        """The ratio schedule exactly as written in the project brief: 1.0, held
        25 epochs, linear decay to 0.5.

        Provided for reproducibility, NOT recommended as a mask-ratio schedule.
        At r = 1.0 every patch is masked, so the encoder sees no visible tokens
        and the scorer's ranking is irrelevant to the selection. Use it as a
        LearnedFraction schedule (as `1 - rho`) or accept 25 inert epochs.
        """
        return cls(start=1.0, final=0.5, warmup_epochs=warmup_epochs,
                   total_epochs=total_epochs, name="ratio")

    @classmethod
    def from_config(cls, cfg: dict, total_epochs: int, name: str = "ratio") -> "Schedule":
        return cls(
            start=float(cfg.get("start", 0.75)),
            final=float(cfg.get("final", cfg.get("start", 0.75))),
            warmup_epochs=int(cfg.get("warmup_epochs", 0)),
            total_epochs=total_epochs,
            name=name,
            end_epoch=end_epoch_from_config(cfg),
        )

    # -- evaluation -----------------------------------------------------------

    def at(self, epoch: int) -> float:
        """r(t) for a 0-indexed epoch. Clamped outside [0, total_epochs)."""
        if epoch <= self.warmup_epochs:
            return self.start
        # Reach `final` at the LAST epoch (total_epochs - 1), not one past the
        # end, so a run that trains for exactly total_epochs actually arrives at
        # the final value rather than stopping short of it.
        last = (self.end_epoch if self.end_epoch is not None
                else max(self.total_epochs - 1, self.warmup_epochs + 1))
        if epoch >= last:
            return self.final
        progress = (epoch - self.warmup_epochs) / (last - self.warmup_epochs)
        return self.start + progress * (self.final - self.start)

    def num_masked(self, epoch: int, num_patches: int) -> int:
        """k = round(r(t) * N), clamped to [1, N - 1] under a decay schedule.

        The clamp keeps at least one visible and one masked patch so the
        reconstruction objective stays defined. It is skipped when the schedule
        explicitly asks for 0.0 or 1.0 at BOTH ends, so a deliberate degenerate
        configuration is still reachable and observable.
        """
        k = int(round(self.at(epoch) * num_patches))
        degenerate_by_request = self.start in (0.0, 1.0) and self.final == self.start
        if degenerate_by_request:
            return max(0, min(num_patches, k))
        return max(1, min(num_patches - 1, k))

    def describe(self) -> str:
        if self.start == self.final:
            return f"{self.name}=const({self.start:g})"
        end = "" if self.end_epoch is None else f", final at epoch {self.end_epoch}"
        return (f"{self.name}={self.start:g} -> {self.final:g} "
                f"(hold {self.warmup_epochs}{end}, over {self.total_epochs} epochs)")


@dataclass
class LearnedFraction(Schedule):
    """rho(t): fraction of the k-patch budget chosen by the learned scorer.

    The remainder, k - round(rho * k), is drawn uniformly from the patches the
    scorer did NOT select, so the total stays exactly k. rho = 1.0 means a fully
    learned mask; rho = 0.0 makes a learned source behave identically to
    `random` at the same ratio, which is what the curriculum's hold period does.
    """

    name: str = "learned_fraction"

    @classmethod
    def default(cls, total_epochs: int) -> "LearnedFraction":
        """Fully learned from epoch 0. The curriculum is opt-in, not implicit."""
        return cls(start=1.0, final=1.0, warmup_epochs=0,
                   total_epochs=total_epochs, name="learned_fraction")

    @classmethod
    def maskvlm_curriculum(cls, total_epochs: int = 50, warmup_epochs: int = 25,
                           final: float = 0.5) -> "LearnedFraction":
        """The predecessor repo's actual curriculum, expressed as rho.

        Its config set random_ratio 1.0 -> 0.5 with a 25-epoch hold, i.e. the
        learned scorer was fully bypassed for 25 epochs and then took over up to
        half the budget.
        """
        return cls(start=0.0, final=final, warmup_epochs=warmup_epochs,
                   total_epochs=total_epochs, name="learned_fraction")

    def num_learned(self, epoch: int, k: int) -> int:
        return max(0, min(k, int(round(self.at(epoch) * k))))
