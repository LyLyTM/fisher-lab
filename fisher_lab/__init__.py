"""fisher-lab: kiểm chứng số học abstract arXiv:2612.44069."""

from .core import (
    mild_tradeoff,
    implied_accuracy_ladder,
    harmful_gap,
    excess_ratio,
    seed_sign_evidence,
    wilson,
    kl_drift,
    ifeval_recovery,
    rounding_intervals,
)

__all__ = [
    "mild_tradeoff",
    "implied_accuracy_ladder",
    "harmful_gap",
    "excess_ratio",
    "seed_sign_evidence",
    "wilson",
    "kl_drift",
    "ifeval_recovery",
    "rounding_intervals",
]

__version__ = "0.1.0"
