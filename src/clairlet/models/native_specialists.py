"""Lightweight native specialist heads on frozen Clairlet backbones (Phase 7)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from pydantic import BaseModel
from torch import nn

from clairlet.preparation.formatters import CLAIRIC_SYSTEM_PREAMBLE, _field_line
from clairlet.schemas.canonical import CanonicalRecord

BOOL_CLASS_FALSE = 0
BOOL_CLASS_TRUE = 1
BOOL_CLASS_NULL = 2


class NativeSpecialistConfig(BaseModel):
    """Configuration for lightweight linear native specialist heads."""

    hidden_size: int = 1024
    enable_null: bool = True
    enable_boolean: bool = True


class NativeSpecialistBundle(nn.Module):
    """Lightweight LayerNorm+Linear specialist heads operating on final query hidden states."""

    def __init__(self, cfg: NativeSpecialistConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.null_head: nn.Module | None = (
            nn.Sequential(nn.LayerNorm(cfg.hidden_size), nn.Linear(cfg.hidden_size, 1)) if cfg.enable_null else None
        )
        self.boolean_head: nn.Module | None = (
            nn.Sequential(nn.LayerNorm(cfg.hidden_size), nn.Linear(cfg.hidden_size, 3)) if cfg.enable_boolean else None
        )

    def forward_null(self, query_states: torch.Tensor) -> torch.Tensor:
        """Predict missingness logits `(N,)` from query hidden states `(N, H)`."""
        if self.null_head is None:
            raise RuntimeError("null_head is disabled in NativeSpecialistConfig")
        return self.null_head(query_states.float()).squeeze(-1)

    def forward_boolean(self, query_states: torch.Tensor) -> torch.Tensor:
        """Predict 3-class boolean logits `(N, 3)` `[false, true, null]` from `(N, H)`."""
        if self.boolean_head is None:
            raise RuntimeError("boolean_head is disabled in NativeSpecialistConfig")
        return self.boolean_head(query_states.float())

    def param_count(self) -> dict[str, int]:
        n_null = sum(p.numel() for p in self.null_head.parameters()) if self.null_head is not None else 0
        n_bool = sum(p.numel() for p in self.boolean_head.parameters()) if self.boolean_head is not None else 0
        return {"null": n_null, "boolean": n_bool, "total": n_null + n_bool}


@dataclass
class EncodedSpecialistQueries:
    """Encoded single-pass sequence with per-field query token positions."""

    input_ids: list[int]
    query_positions: dict[str, int]
    field_types: dict[str, str]


def encode_specialist_queries(
    tokenizer: Any,
    record: CanonicalRecord,
    field_names: list[str] | None = None,
    *,
    max_length: int = 2048,
) -> EncodedSpecialistQueries | None:
    """Encode document + selected field queries into one causal prefill sequence."""
    ordered = [fn for fn in (field_names or list(record.fields.keys())) if fn in record.fields]
    if not ordered:
        return None

    def _tok(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))

    prefix_lines = "".join(f"- {_field_line(fn, record.fields[fn])}\n" for fn in ordered)
    ref_line = f"Reference date: {record.reference_date}\n" if record.reference_date else ""
    prefix_text = (
        "<|im_start|>system\n"
        f"{CLAIRIC_SYSTEM_PREAMBLE}\nFields:\n{prefix_lines}{ref_line}"
        "<|im_end|>\n<|im_start|>user\n"
    )
    prefix_ids = _tok(prefix_text)
    suffix_ids = _tok("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n")
    q_blocks = [(fn, _tok(f"\n{_field_line(fn, record.fields[fn])}\nAnswer:")) for fn in ordered]

    budget = max_length - len(prefix_ids) - len(suffix_ids) - sum(len(q) for _, q in q_blocks)
    if budget < 16:
        return None

    doc_ids = _tok(record.document_text)[:budget]
    if not doc_ids:
        return None

    input_ids = prefix_ids + doc_ids + suffix_ids
    q_positions: dict[str, int] = {}
    f_types: dict[str, str] = {}
    for fn, q_ids in q_blocks:
        input_ids.extend(q_ids)
        q_positions[fn] = len(input_ids) - 1
        f_types[fn] = record.fields[fn].type.value

    return EncodedSpecialistQueries(input_ids=input_ids, query_positions=q_positions, field_types=f_types)
