"""Clairlet local inference runtime exports (Nano, Flash, Cascade, and legacy Adaptive)."""

from __future__ import annotations

from typing import Any

from clairlet.runtime.adaptive import (
    AdaptiveRoutingPolicy,
    CorrectnessPlattParams,
    RouteCalibration,
    phase5_static_policy,
)
from clairlet.runtime.flash import FlashConfig, FlashWork
from clairlet.runtime.query import (
    ComputeFieldSpec,
    FlashQueryAdapter,
    QueryContractError,
    QueryRequest,
    run_query,
)

__all__ = [
    "AdaptiveRoutingPolicy",
    "CascadePolicy",
    "CorrectnessPlattParams",
    "Extractor",
    "FlashConfig",
    "FlashExtractor",
    "FlashWork",
    "FlashQueryAdapter",
    "ComputeFieldSpec",
    "NanoFlashCascade",
    "RouteCalibration",
    "QueryContractError",
    "QueryRequest",
    "phase5_static_policy",
    "run_query",
]


def __getattr__(name: str) -> Any:
    if name == "Extractor":
        from clairlet.runtime.extractor import Extractor

        return Extractor
    if name == "FlashExtractor":
        from clairlet.runtime.flash import FlashExtractor

        return FlashExtractor
    if name in {"CascadePolicy", "NanoFlashCascade"}:
        from clairlet.runtime import cascade

        return getattr(cascade, name)
    raise AttributeError(f"module 'clairlet.runtime' has no attribute {name!r}")
