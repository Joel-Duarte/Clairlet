"""Safe deterministic computation over explicitly supplied typed values."""

from .evaluator import (
    COMPUTE_CONTRACT_VERSION,
    ComputeContractError,
    ComputeResult,
    evaluate,
)

__all__ = [
    "COMPUTE_CONTRACT_VERSION",
    "ComputeContractError",
    "ComputeResult",
    "evaluate",
]
