"""Opt-in JSON generation telemetry and bounded whitespace-stall control.

The monitor never completes, repairs, or terminates a generation. Its optional
intervention only masks redundant whitespace outside JSON strings after a
configured stall; grammar constraints and the existing token cap remain in force.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

_STRUCTURAL = frozenset("{}[]:,")


@dataclass
class JsonPrefixTracker:
    """Track structural progress without interpreting field meaning."""

    in_string: bool = False
    escaped: bool = False
    bracket_stack: list[str] | None = None
    last_non_whitespace: str | None = None
    structural_progress_tokens: int = 0
    non_whitespace_tokens: int = 0
    external_whitespace_tokens: int = 0
    string_content_chars: int = 0
    external_whitespace_streak: int = 0
    max_external_whitespace_streak: int = 0
    repeated_token_streak: int = 0
    max_repeated_token_streak: int = 0
    last_token_id: int | None = None
    token_count: int = 0
    grammar_allowed_whitespace_candidates_masked: int = 0
    suppression_fallbacks: int = 0
    mismatched_closers: int = 0

    def __post_init__(self) -> None:
        if self.bracket_stack is None:
            self.bracket_stack = []

    def would_suppress(self, piece: str, *, threshold: int) -> bool:
        """Return true only for redundant whitespace outside a JSON string."""
        return (
            threshold > 0
            and not self.in_string
            and bool(piece)
            and piece.isspace()
            and self.external_whitespace_streak >= threshold
        )

    def feed(self, token_id: int, piece: str) -> None:
        """Record one accepted token's decoded text."""
        token_id = int(token_id)
        self.token_count += 1
        if token_id == self.last_token_id:
            self.repeated_token_streak += 1
        else:
            self.repeated_token_streak = 1
            self.last_token_id = token_id
        self.max_repeated_token_streak = max(
            self.max_repeated_token_streak, self.repeated_token_streak
        )

        if piece and piece.isspace() and not self.in_string:
            self.external_whitespace_tokens += 1
            self.external_whitespace_streak += 1
            self.max_external_whitespace_streak = max(
                self.max_external_whitespace_streak, self.external_whitespace_streak
            )
            return

        self.external_whitespace_streak = 0
        if piece and piece.strip():
            self.non_whitespace_tokens += 1

        structural = False
        for char in piece:
            if self.in_string:
                self.string_content_chars += 1
                if self.escaped:
                    self.escaped = False
                elif char == "\\":
                    self.escaped = True
                elif char == '"':
                    self.in_string = False
                continue

            if char.isspace():
                continue
            self.last_non_whitespace = char
            if char == '"':
                self.in_string = True
            elif char in "[{":
                self.bracket_stack.append(char)
                structural = True
            elif char in "]}":
                opener = "[" if char == "]" else "{"
                if self.bracket_stack and self.bracket_stack[-1] == opener:
                    self.bracket_stack.pop()
                else:
                    self.mismatched_closers += 1
                structural = True
            elif char in _STRUCTURAL:
                structural = True
        if structural:
            self.structural_progress_tokens += 1

    def summary(self, *, finish: str, cap: int) -> dict[str, Any]:
        used = self.token_count
        return {
            "finish_reason": finish,
            "generated_tokens": used,
            "token_cap": int(cap),
            "remaining_tokens": max(0, int(cap) - used),
            "cap_hit": finish == "cap",
            "incomplete": finish == "cap" or bool(self.bracket_stack) or self.in_string,
            "in_string_at_end": self.in_string,
            "open_brackets_at_end": list(self.bracket_stack or []),
            "last_non_whitespace": self.last_non_whitespace,
            "awaiting_value_after_colon": (
                not self.in_string and self.last_non_whitespace == ":"
            ),
            "structural_progress_tokens": self.structural_progress_tokens,
            "non_whitespace_tokens": self.non_whitespace_tokens,
            "external_whitespace_tokens": self.external_whitespace_tokens,
            "string_content_chars": self.string_content_chars,
            "max_external_whitespace_streak": self.max_external_whitespace_streak,
            "max_repeated_token_streak": self.max_repeated_token_streak,
            "grammar_allowed_whitespace_candidates_masked": (
                self.grammar_allowed_whitespace_candidates_masked
            ),
            "suppression_fallbacks": self.suppression_fallbacks,
            "mismatched_closers": self.mismatched_closers,
        }


def completed_json_diagnostics(raw: str) -> dict[str, Any]:
    """Count duplicate object properties/list members when full JSON is available."""
    duplicate_properties = 0

    def pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        nonlocal duplicate_properties
        keys = [key for key, _ in pairs]
        duplicate_properties += len(keys) - len(set(keys))
        return dict(pairs)

    try:
        value = json.loads(raw, object_pairs_hook=pairs_hook)
    except (json.JSONDecodeError, TypeError, ValueError):
        return {
            "complete_json_observable": False,
            "duplicate_property_count": None,
            "duplicate_member_count": None,
            "member_count": None,
        }

    duplicate_members = 0
    member_count: int | None = None
    if isinstance(value, list):
        member_count = len(value)
        signatures = [json.dumps(item, sort_keys=True, ensure_ascii=False) for item in value]
        duplicate_members = len(signatures) - len(set(signatures))
    return {
        "complete_json_observable": True,
        "duplicate_property_count": duplicate_properties,
        "duplicate_member_count": duplicate_members,
        "member_count": member_count,
    }


def install_generation_reliability_hook(
    extractor: Any,
    *,
    external_whitespace_stall_limit: int = 0,
    telemetry: bool = True,
    top_candidates: int = 64,
) -> Any:
    """Temporarily wrap one extractor's existing generator without editing it.

    The wrapper observes tokens through the backbone's `forward` method. When
    enabled, it wraps the constraint engine's mask method and masks pure-whitespace
    candidates only after XGrammar has applied its mask and the configured
    outside-string stall has occurred. The extractor must be exclusively owned
    while the hook is active.

    Returns a zero-argument restore function.
    """
    if external_whitespace_stall_limit < 0:
        raise ValueError("external_whitespace_stall_limit must be nonnegative")
    if top_candidates < 1:
        raise ValueError("top_candidates must be positive")
    original_generate = extractor.generate
    extractor_had_instance_generate = "generate" in getattr(extractor, "__dict__", {})
    original_instance_generate = getattr(extractor, "__dict__", {}).get("generate")

    def wrapped_generate(
        lanes: list[Any],
        work: Any,
        *,
        cache: Any = None,
        prefix: int = 0,
        request_started: float | None = None,
    ) -> dict[str, dict[str, Any]]:
        trackers = [JsonPrefixTracker() for _ in lanes]
        active_indices = list(range(len(lanes)))
        decoding_started = False
        token_piece_cache: dict[int, str] = {}
        backend = extractor.backend
        original_forward = backend.forward
        original_reorder_cache = backend.reorder_cache
        constraint_engine = extractor.constraint_engine
        original_apply_token_bitmask = constraint_engine.apply_token_bitmask
        backend_instance_methods = {
            name: name in getattr(backend, "__dict__", {})
            for name in ("forward", "reorder_cache")
        }
        constraint_had_instance_method = "apply_token_bitmask" in getattr(
            constraint_engine, "__dict__", {}
        )

        def decode_piece(token: int) -> str:
            if token not in token_piece_cache:
                token_piece_cache[token] = extractor.tokenizer.decode(
                    [token],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
            return token_piece_cache[token]

        def apply_token_bitmask(scores: Any, bitmask: Any, rows: list[int]) -> None:
            nonlocal decoding_started
            original_apply_token_bitmask(scores, bitmask, rows)
            decoding_started = True
            if external_whitespace_stall_limit <= 0:
                return
            k = min(int(top_candidates), int(scores.shape[-1]))
            for row in rows:
                lane_index = active_indices[row]
                tracker = trackers[lane_index]
                if tracker.external_whitespace_streak < external_whitespace_stall_limit:
                    continue
                saved = scores[row].clone()
                candidates = scores[row].topk(k).indices.tolist()
                masked = 0
                for token in candidates:
                    token = int(token)
                    if (
                        math.isfinite(float(scores[row, token].item()))
                        and tracker.would_suppress(
                        decode_piece(int(token)),
                        threshold=external_whitespace_stall_limit,
                        )
                    ):
                        scores[row, int(token)] = -math.inf
                        masked += 1
                if masked and not bool(scores[row].isfinite().any().item()):
                    scores[row].copy_(saved)
                    tracker.suppression_fallbacks += 1
                else:
                    tracker.grammar_allowed_whitespace_candidates_masked += masked

        def forward(input_ids: Any, *args: Any, **kwargs: Any) -> Any:
            if decoding_started:
                ids = input_ids[:, 0].tolist()
                for row, token in enumerate(ids):
                    lane_index = active_indices[row]
                    if int(token) not in extractor.eos_ids:
                        trackers[lane_index].feed(int(token), decode_piece(int(token)))
            return original_forward(input_ids, *args, **kwargs)

        def reorder_cache(cache_value: Any, indices: Any) -> Any:
            nonlocal active_indices
            keep = indices.tolist()
            active_indices = [active_indices[index] for index in keep]
            return original_reorder_cache(cache_value, indices)

        try:
            with (
                patch.object(backend, "forward", forward),
                patch.object(backend, "reorder_cache", reorder_cache),
                patch.object(constraint_engine, "apply_token_bitmask", apply_token_bitmask),
            ):
                generated = original_generate(
                    lanes,
                    work,
                    cache=cache,
                    prefix=prefix,
                    request_started=request_started,
                )
        finally:
            for name, had_instance_method in backend_instance_methods.items():
                if not had_instance_method:
                    getattr(backend, "__dict__", {}).pop(name, None)
            if not constraint_had_instance_method:
                getattr(constraint_engine, "__dict__", {}).pop("apply_token_bitmask", None)

        if telemetry or external_whitespace_stall_limit:
            for lane_index, lane in enumerate(lanes):
                row = generated[lane.name]
                online_tracker = trackers[lane_index]
                final_tracker = JsonPrefixTracker()
                for token in row.get("ids", []):
                    token = int(token)
                    if token not in extractor.eos_ids:
                        final_tracker.feed(token, decode_piece(token))
                final_tracker.grammar_allowed_whitespace_candidates_masked = (
                    online_tracker.grammar_allowed_whitespace_candidates_masked
                )
                final_tracker.suppression_fallbacks = online_tracker.suppression_fallbacks
                row["reliability"] = {
                    **final_tracker.summary(
                        finish=str(row["finish"]), cap=int(lane.cap)
                    ),
                    **completed_json_diagnostics(str(row.get("raw", ""))),
                    "intervention": "postgrammar_outside_whitespace_stall_mask"
                    if external_whitespace_stall_limit
                    else "observe_only",
                    "external_whitespace_stall_limit": int(external_whitespace_stall_limit),
                    "top_candidates_after_grammar": int(top_candidates),
                }
        return generated

    extractor.generate = wrapped_generate

    def restore() -> None:
        if getattr(extractor, "generate", None) is wrapped_generate:
            if extractor_had_instance_generate:
                extractor.generate = original_instance_generate
            else:
                getattr(extractor, "__dict__", {}).pop("generate", None)

    return restore
