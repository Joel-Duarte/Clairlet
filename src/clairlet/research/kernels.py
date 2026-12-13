"""Transformers Qwen3.5 linear-attention / causal-conv1d kernel dispatch inspection.

Ported from Clairlet-Surgery (`research/surgery/kernel_probe.py`, commit `0a44005`).
"""

from __future__ import annotations

import inspect
from typing import Any

QWEN35_KERNEL_NAMES = (
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "chunk_gated_delta_rule",
    "fused_recurrent_gated_delta_rule",
)


def inspect_qwen35_kernel_dispatch() -> dict[str, Any]:
    """Inspect active runtime dispatch modules for Qwen3.5 conv1d & gated delta rule ops."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    dispatch: dict[str, str] = {}
    lookup = {
        "chunk_gated_delta_rule": "torch_chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule": "torch_recurrent_gated_delta_rule",
    }
    for key in QWEN35_KERNEL_NAMES:
        fn = getattr(qwen, lookup.get(key, key), None)
        while fn is not None:
            try:
                closure_nonlocals = inspect.getclosurevars(fn).nonlocals
            except TypeError:
                closure_nonlocals = {}
            impl = closure_nonlocals.get("implementation")
            if impl is not None:
                dispatch[key] = getattr(impl, "__module__", str(type(impl)))
                break
            fn = getattr(fn, "__wrapped__", None)
        if key not in dispatch:
            dispatch[key] = f"{qwen.__name__} (direct/fallback)"

    is_optimized = all(not mod.startswith(qwen.__name__) for mod in dispatch.values())
    return {
        "backend": "optimized" if is_optimized else "reference",
        "dispatch": dispatch,
    }
