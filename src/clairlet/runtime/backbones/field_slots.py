"""Backbone-neutral batching for independent field prompts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence, TypeVar, runtime_checkable

SlotT = TypeVar("SlotT", bound="FieldSlotLike")


@runtime_checkable
class FieldSlotLike(Protocol):
    """Minimum lane data needed to pack independent prompts by token budget."""

    name: str
    ids: Sequence[int]
    grammar: Any
    cap: int


@dataclass(frozen=True)
class FieldBatchLimits:
    max_lanes: int
    max_padded_tokens: int
    equal_length_only: bool = False

    def __post_init__(self) -> None:
        if self.max_lanes < 1:
            raise ValueError("max_lanes must be positive")
        if self.max_padded_tokens < 1:
            raise ValueError("max_padded_tokens must be positive")


class IndependentFieldBatcher:
    """Stable-order, token-budget batching shared across model architectures."""

    def __init__(self, limits: FieldBatchLimits) -> None:
        self.limits = limits

    def batches(self, slots: Sequence[SlotT]) -> list[list[SlotT]]:
        groups: list[list[SlotT]] = []
        pending: list[SlotT] = []
        width = 0
        for slot in slots:
            length = len(slot.ids)
            if length > self.limits.max_padded_tokens:
                raise ValueError(
                    f"Field {slot.name!r} has {length} prompt tokens, exceeding the "
                    f"{self.limits.max_padded_tokens}-token batch budget"
                )
            if pending and (
                len(pending) >= self.limits.max_lanes
                or (self.limits.equal_length_only and length != width)
                or max(width, length) * (len(pending) + 1) > self.limits.max_padded_tokens
            ):
                groups.append(pending)
                pending = []
                width = 0
            pending.append(slot)
            width = max(width, length)
        if pending:
            groups.append(pending)
        return groups
