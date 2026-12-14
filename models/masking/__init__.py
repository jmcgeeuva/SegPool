"""Mask sources. Importing this package populates the registry.

Every mask source in the project is reachable by config string through
`build_mask_generator(name, ...)`. The submodule imports below are what register
them, so they are load-bearing and not merely re-exports.
"""

from .base import (
    MASK_GENERATORS,
    MaskGenerator,
    MaskOutput,
    apply_mask,
    build_mask_generator,
    register_mask_generator,
    reverse_gradient,
)
from .schedule import LearnedFraction, Schedule

from . import controls, heuristic, learned, prior  # noqa: F401  (registration)
# Our own ports of HPM and SegPool were retired on 2026-11-26 to
# "workdir/Old SegPool Code" -- use HPM's original code (main_pretrain.py) instead.

__all__ = [
    "MASK_GENERATORS",
    "MaskGenerator",
    "MaskOutput",
    "Schedule",
    "LearnedFraction",
    "apply_mask",
    "build_mask_generator",
    "register_mask_generator",
    "reverse_gradient",
]
