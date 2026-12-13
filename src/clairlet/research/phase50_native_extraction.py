"""Joint query-conditioned span extraction primitives for Phase 50.

This module deliberately contains no checkpoint loading or training loop.  A
caller supplies a trainable backbone and already-tokenized inputs.  The
document is encoded once and shared across field requests; query sequences are
encoded in a batch, then condition the span heads.  Character/token boundaries
are strict: this code never repairs or snaps an annotation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, Sequence

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ImportError:  # pragma: no cover - optional ML dependency
    torch = None
    Tensor = Any
    nn = None
    F = None

_ModuleBase = nn.Module if nn is not None else object


def _require_torch() -> None:
    if nn is None:
        raise ImportError("native extraction requires Clairlet's optional 'ml' dependencies")


@dataclass(frozen=True)
class FieldRequest:
    field_id: str
    query: str
    value_type: str = "text"
    is_list: bool = False
    candidate_spans: tuple[tuple[int, int], ...] | None = None


@dataclass(frozen=True)
class GoldField:
    """Strictly mapped training targets. Span indices are half-open token ranges."""

    field_id: str
    spans: tuple[tuple[int, int], ...] = ()
    cardinality: int | None = None
    answerable: bool | None = None
    negative_spans: tuple[tuple[int, int], ...] = ()
    negative_provenance: str | None = None


@dataclass(frozen=True)
class NativeBatch:
    requests: tuple[FieldRequest, ...]
    query_input_ids: Tensor
    query_attention_mask: Tensor
    gold: tuple[GoldField, ...] = ()


@dataclass(frozen=True)
class CharacterSpan:
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class FieldPrediction:
    field_id: str
    status: str
    spans: tuple[CharacterSpan, ...] = ()
    value: Any = None
    cardinality: int = 0
    complete: bool = True
    reason: str | None = None


@dataclass
class ForwardCounters:
    document_encoding_calls: int = 0
    document_tokens: int = 0
    query_encoding_calls: int = 0
    query_sequences: int = 0
    query_tokens: int = 0

    def reset(self) -> None:
        self.document_encoding_calls = 0
        self.document_tokens = 0
        self.query_encoding_calls = 0
        self.query_sequences = 0
        self.query_tokens = 0


@dataclass(frozen=True)
class EncodedDocument:
    token_states: Tensor
    attention_mask: Tensor
    source_text: str | None = None
    offset_mapping: tuple[tuple[int, int], ...] | None = None


@dataclass(frozen=True)
class FieldLogits:
    field_id: str
    span_scores: Tensor
    cardinality_logits: Tensor
    answerability_logits: Tensor | None


@dataclass(frozen=True)
class LossBreakdown:
    total: Tensor
    span_set: Tensor
    cardinality: Tensor
    answerability: Tensor | None
    span_positive: Tensor
    span_negative: Tensor
    span_relative: Tensor
    eligible_hard_negatives: int


@dataclass(frozen=True)
class SupervisionPreflight:
    positive_span_count: int
    qualified_hard_negative_count: int
    fields_with_qualified_hard_negatives: int
    fields_without_qualified_hard_negatives: int
    ranking_calibrated: bool


def supervision_preflight(batch: NativeBatch) -> SupervisionPreflight:
    """Report whether training has explicit contrastive span supervision.

    Unannotated candidates are unknown, not negative. A field contributes hard
    negatives only when spans carry an explicit provenance string.
    """
    positive_count = 0
    negative_count = 0
    with_negatives = 0
    without_negatives = 0
    for target in batch.gold:
        positive_count += len(target.spans)
        if target.negative_spans and target.negative_provenance:
            negative_count += len(target.negative_spans)
            with_negatives += 1
        else:
            without_negatives += 1
    return SupervisionPreflight(
        positive_span_count=positive_count,
        qualified_hard_negative_count=negative_count,
        fields_with_qualified_hard_negatives=with_negatives,
        fields_without_qualified_hard_negatives=without_negatives,
        ranking_calibrated=negative_count > 0 and positive_count > 0,
    )


def character_span_to_token_span(
    char_start: int,
    char_end: int,
    offset_mapping: Sequence[tuple[int, int]],
    source: str,
) -> tuple[int, int]:
    """Map an exact source span to ``[token_start, token_end)`` or reject it."""
    if char_start < 0 or char_end <= char_start or char_end > len(source):
        raise ValueError("character span is outside source bounds")
    if source[char_start:char_end] == "":
        raise ValueError("empty evidence span")
    nonempty = [(i, s, e) for i, (s, e) in enumerate(offset_mapping) if e > s]
    starts = [i for i, s, _ in nonempty if s == char_start]
    ends = [i for i, _, e in nonempty if e == char_end]
    if not starts or not ends:
        raise ValueError("evidence boundary is not exactly representable by tokenizer")
    for first in starts:
        for last in ends:
            if first <= last and source[offset_mapping[first][0] : offset_mapping[last][1]] == source[
                char_start:char_end
            ]:
                return first, last + 1
    raise ValueError("evidence span does not map to a contiguous exact token interval")


def parameters_section_identifier_char_spans(source: str) -> tuple[tuple[int, int], ...]:
    """Enumerate identifiers inside a NumPy-style Parameters section.

    This candidate generator is input-only: it does not inspect labels or
    signatures. Training annotations can mark declaration heads and
    incompatible identifiers among these candidates; inference gets the same
    enumerated domain.
    """
    lines: list[tuple[int, int, str]] = []
    offset = 0
    for line in source.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        lines.append((offset, offset + len(content), content))
        offset += len(line)
    section_start = None
    section_end = len(source)
    for index in range(len(lines) - 1):
        _, _, heading = lines[index]
        underline = lines[index + 1][2].strip()
        if heading.strip() == "Parameters" and re.fullmatch(r"[-=~]{3,}", underline):
            section_start = index + 2
            continue
        if section_start is not None and heading.strip() and re.fullmatch(r"[-=~]{3,}", underline):
            section_end = lines[index][0]
            break
    if section_start is None:
        return ()
    begin = lines[section_start][0] if section_start < len(lines) else len(source)
    section = source[begin:section_end]
    identifier = r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*(?![A-Za-z0-9_])"
    return tuple((begin + match.start(), begin + match.end()) for match in re.finditer(identifier, section))


def parameters_section_identifier_token_spans(
    source: str, offset_mapping: Sequence[tuple[int, int]]
) -> tuple[tuple[int, int], ...] | None:
    """Return the input-derived, exactly representable Parameters mask.

    ``None`` means the document has no candidate domain; an empty tuple means
    a Parameters section exists but contains no token-exact identifiers.
    """
    char_spans = parameters_section_identifier_char_spans(source)
    has_parameters_heading = re.search(
        r"(?m)^\s*Parameters\s*\r?\n\s*[-=~]{3,}\s*$", source
    )
    if not has_parameters_heading:
        return None
    token_spans = []
    for start, end in char_spans:
        try:
            token_spans.append(character_span_to_token_span(start, end, offset_mapping, source))
        except ValueError:
            # Unrepresentable identifiers cannot participate in this decoder.
            continue
    return tuple(token_spans)


def _last_hidden(output: Any) -> Tensor:
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if isinstance(output, (tuple, list)):
        return output[0]
    if torch is not None and isinstance(output, torch.Tensor):
        return output
    raise TypeError("backbone must return last_hidden_state, a tensor, or a tuple")


def _backbone_forward(backbone: Any, input_ids: Tensor, attention_mask: Tensor) -> Any:
    """Disable KV caching for training/inference; retain tiny-backbone compatibility."""
    try:
        return backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    except TypeError as exc:
        if "use_cache" not in str(exc):
            raise
        return backbone(input_ids=input_ids, attention_mask=attention_mask)


class QueryConditionedSpanHead(_ModuleBase):
    """Independent start/end pointers with query-conditioned token states."""

    def __init__(
        self,
        hidden_size: int,
        max_cardinality: int = 32,
        max_span_tokens: int = 64,
        answerability_enabled: bool = False,
    ):
        _require_torch()
        super().__init__()
        if max_cardinality < 1:
            raise ValueError("max_cardinality must be positive")
        if max_span_tokens < 1:
            raise ValueError("max_span_tokens must be positive")
        self.query_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.token_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.start = nn.Linear(hidden_size, 1)
        self.end = nn.Linear(hidden_size, 1)
        self.cardinality = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size), nn.GELU(), nn.Linear(hidden_size, max_cardinality + 1)
        )
        self.max_span_tokens = max_span_tokens
        self.answerability_enabled = answerability_enabled
        self.answerability = (
            nn.Sequential(nn.Linear(hidden_size * 2, hidden_size), nn.GELU(), nn.Linear(hidden_size, 2))
            if answerability_enabled
            else None
        )

    def forward(self, token_states: Tensor, query_state: Tensor, attention_mask: Tensor) -> FieldLogits:
        # token_states [L,D], query_state [D], mask [L]
        q = self.query_projection(query_state)
        conditioned = torch.tanh(self.token_projection(token_states) + q.unsqueeze(0))
        start_logits = self.start(conditioned).squeeze(-1)
        end_logits = self.end(conditioned).squeeze(-1)
        span_scores = start_logits[:, None] + end_logits[None, :]
        token_mask = attention_mask.to(dtype=torch.bool)
        legal = token_mask[:, None] & token_mask[None, :]
        indices = torch.arange(token_states.shape[0], device=token_states.device)
        legal &= indices[:, None] <= indices[None, :]
        legal &= indices[None, :] - indices[:, None] < self.max_span_tokens
        span_scores = span_scores.masked_fill(~legal, torch.finfo(span_scores.dtype).min)
        pooled = token_states[token_mask].mean(dim=0) if token_mask.any() else token_states.mean(dim=0)
        joint = torch.cat((q, pooled), dim=-1)
        answerability_logits = self.answerability(joint) if self.answerability is not None else None
        return FieldLogits("", span_scores, self.cardinality(joint), answerability_logits)


class LowRankAdapter(_ModuleBase):
    """LoRA wrapper for one linear layer, preserving the original operation."""

    def __init__(self, base: Any, rank: int, alpha: float):
        _require_torch()
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.lora_A = nn.Parameter(
            torch.empty(
                rank,
                base.in_features,
                device=base.weight.device,
                dtype=base.weight.dtype,
            )
        )
        self.lora_B = nn.Parameter(
            torch.zeros(
                base.out_features,
                rank,
                device=base.weight.device,
                dtype=base.weight.dtype,
            )
        )
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        self.scale = alpha / rank

    def forward(self, inputs: Tensor) -> Tensor:
        return self.base(inputs) + F.linear(F.linear(inputs, self.lora_A), self.lora_B) * self.scale


def install_lora(
    backbone: Any,
    *,
    target_suffixes: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    rank: int = 8,
    alpha: float = 16.0,
) -> tuple[str, ...]:
    """Freeze backbone weights and add trainable LoRA to matching linear layers."""
    _require_torch()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    replacements: list[tuple[Any, str, Any, str]] = []
    for full_name, module in backbone.named_modules():
        if isinstance(module, nn.Linear) and any(full_name.endswith(suffix) for suffix in target_suffixes):
            parent_name, _, child_name = full_name.rpartition(".")
            parent = backbone.get_submodule(parent_name) if parent_name else backbone
            replacements.append((parent, child_name, module, full_name))
    for parent, child_name, module, _ in replacements:
        setattr(parent, child_name, LowRankAdapter(module, rank, alpha))
    if not replacements:
        raise ValueError(f"no linear layers matched LoRA suffixes {tuple(target_suffixes)}")
    return tuple(name for _, _, _, name in replacements)


class JointNativeExtractor(_ModuleBase):
    """Shared document encoding plus jointly trainable query-conditioned heads."""

    def __init__(
        self,
        backbone: Any,
        hidden_size: int,
        max_cardinality: int = 32,
        max_span_tokens: int = 64,
        answerability_enabled: bool = False,
    ):
        _require_torch()
        super().__init__()
        self.backbone = backbone
        self.head = QueryConditionedSpanHead(
            hidden_size,
            max_cardinality,
            max_span_tokens,
            answerability_enabled,
        )
        backbone_parameter = next(backbone.parameters(), None)
        if backbone_parameter is not None:
            self.head.to(device=backbone_parameter.device, dtype=backbone_parameter.dtype)
        self.max_cardinality = max_cardinality
        self.max_span_tokens = max_span_tokens
        self.counters = ForwardCounters()

    def reset_counters(self) -> None:
        self.counters.reset()

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def encode_document(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        *,
        source_text: str | None = None,
        offset_mapping: Sequence[tuple[int, int]] | None = None,
    ) -> EncodedDocument:
        if input_ids.shape[0] != 1 or attention_mask.shape != input_ids.shape:
            raise ValueError("one document with a matching attention mask is required")
        hidden = _last_hidden(_backbone_forward(self.backbone, input_ids, attention_mask))[0]
        self.counters.document_encoding_calls += 1
        self.counters.document_tokens += int(attention_mask.sum().item())
        offsets = None if offset_mapping is None else tuple((int(a), int(b)) for a, b in offset_mapping)
        return EncodedDocument(hidden, attention_mask[0], source_text, offsets)

    def predict_fields(self, encoded: EncodedDocument, batch: NativeBatch) -> tuple[FieldLogits, ...]:
        if batch.query_input_ids.shape[0] != len(batch.requests):
            raise ValueError("one query sequence is required per field request")
        query_hidden = _last_hidden(
            _backbone_forward(self.backbone, batch.query_input_ids, batch.query_attention_mask)
        )
        self.counters.query_encoding_calls += 1
        self.counters.query_sequences += int(batch.query_attention_mask.shape[0])
        self.counters.query_tokens += int(batch.query_attention_mask.sum().item())
        results = []
        for index, request in enumerate(batch.requests):
            mask = batch.query_attention_mask[index].to(dtype=torch.bool)
            query_state = query_hidden[index, mask].mean(dim=0)
            logits = self.head(encoded.token_states, query_state, encoded.attention_mask)
            results.append(FieldLogits(request.field_id, logits.span_scores, logits.cardinality_logits, logits.answerability_logits))
        return tuple(results)

    def compute_loss(self, encoded: EncodedDocument, batch: NativeBatch) -> LossBreakdown:
        if len(batch.gold) != len(batch.requests):
            raise ValueError("training requires one explicit GoldField per request")
        logits = self.predict_fields(encoded, batch)
        span_positive_losses: list[Tensor] = []
        span_negative_losses: list[Tensor] = []
        span_relative_losses: list[Tensor] = []
        cardinality_losses: list[Tensor] = []
        answerability_losses: list[Tensor] = []
        eligible_hard_negatives = 0
        for field_logits, target, request in zip(logits, batch.gold, batch.requests):
            if target.field_id != field_logits.field_id:
                raise ValueError("gold target field_id does not match request order")
            if target.answerable is True and not target.spans:
                raise ValueError("answerable target requires at least one evidence span")
            if target.answerable is False and target.spans:
                raise ValueError("unanswerable target cannot contain evidence spans")
            if target.negative_spans and not target.negative_provenance:
                raise ValueError("hard-negative spans require explicit provenance")
            positive_spans = set(target.spans)
            negative_spans = set(target.negative_spans)
            if request.candidate_spans is not None:
                # Candidate masks are input-only and must cover every explicit
                # positive/negative label used by the masked decoder.
                allowed_candidates = set(request.candidate_spans or ())
                if not positive_spans <= allowed_candidates or not negative_spans <= allowed_candidates:
                    raise ValueError("supervision span falls outside the deterministic inference candidate mask")
            if positive_spans & negative_spans:
                raise ValueError("a span cannot be both positive and negative")
            legal = torch.isfinite(field_logits.span_scores) & (
                field_logits.span_scores != torch.finfo(field_logits.span_scores.dtype).min
            )
            positive_scores: list[Tensor] = []
            negative_scores: list[Tensor] = []
            for start, end in target.spans:
                if start < 0 or end <= start or end > field_logits.span_scores.shape[0]:
                    raise ValueError("gold token span is invalid")
                if end - start > self.max_span_tokens:
                    raise ValueError("gold span exceeds configured maximum span length")
                if not bool(legal[start, end - 1]):
                    raise ValueError("gold span crosses masked tokens or is invalid")
                positive_scores.append(field_logits.span_scores[start, end - 1])
            for start, end in target.negative_spans:
                if start < 0 or end <= start or end > field_logits.span_scores.shape[0]:
                    raise ValueError("hard-negative token span is invalid")
                if end - start > self.max_span_tokens:
                    raise ValueError("hard-negative span exceeds configured maximum span length")
                if not bool(legal[start, end - 1]):
                    raise ValueError("hard-negative span crosses masked tokens or is invalid")
                negative_scores.append(field_logits.span_scores[start, end - 1])
            if target.spans:
                span_positive_losses.append(F.softplus(-torch.stack(positive_scores)).mean())
            if negative_scores:
                span_negative_losses.append(F.softplus(torch.stack(negative_scores)).mean())
                eligible_hard_negatives += len(negative_scores)
                # Rank only explicit, provenance-backed role distractors against
                # this field's gold spans. Unknown candidates remain unlabeled.
                if positive_scores:
                    pairwise = torch.stack(
                        [F.softplus(1.0 + negative - positive)
                         for positive in positive_scores for negative in negative_scores]
                    )
                    span_relative_losses.append(pairwise.mean())
            if target.cardinality is not None:
                if target.cardinality < 0 or target.cardinality > self.max_cardinality:
                    raise ValueError("cardinality exceeds configured classes")
                cardinality_losses.append(
                    F.cross_entropy(field_logits.cardinality_logits.unsqueeze(0), torch.tensor([target.cardinality], device=field_logits.cardinality_logits.device))
                )
            if target.answerable is not None:
                if field_logits.answerability_logits is None:
                    raise ValueError("answerability labels supplied while answerability head is disabled")
                label = torch.tensor([int(target.answerable)], device=field_logits.answerability_logits.device)
                answerability_losses.append(F.cross_entropy(field_logits.answerability_logits.unsqueeze(0), label))
        # Do not derive a neutral loss from span scores: legal-mask sentinels
        # can overflow their sum even though each supervised logit is finite.
        zero = next(self.parameters()).sum() * 0.0
        span_positive = torch.stack(span_positive_losses).mean() if span_positive_losses else zero
        span_negative = torch.stack(span_negative_losses).mean() if span_negative_losses else zero
        span_relative = torch.stack(span_relative_losses).mean() if span_relative_losses else zero
        span_loss = span_positive + span_negative + span_relative
        cardinality_loss = torch.stack(cardinality_losses).mean() if cardinality_losses else zero
        answerability_loss = torch.stack(answerability_losses).mean() if answerability_losses else None
        total = span_loss + cardinality_loss + (answerability_loss if answerability_loss is not None else zero)
        return LossBreakdown(
            total,
            span_loss,
            cardinality_loss,
            answerability_loss,
            span_positive,
            span_negative,
            span_relative,
            eligible_hard_negatives,
        )


def strict_character_spans(
    source: str, token_spans: Sequence[tuple[int, int]], offsets: Sequence[tuple[int, int]]
) -> tuple[CharacterSpan, ...]:
    result = []
    for start, end in token_spans:
        if start < 0 or end <= start or end > len(offsets):
            raise ValueError("predicted token span is invalid")
        char_start, char_end = offsets[start][0], offsets[end - 1][1]
        if char_end <= char_start or source[char_start:char_end] == "":
            raise ValueError("predicted token span has invalid character offsets")
        result.append(CharacterSpan(char_start, char_end, source[char_start:char_end]))
    return tuple(result)


def assemble_typed_value(request: FieldRequest, spans: Sequence[CharacterSpan]) -> FieldPrediction:
    """Assemble supported scalar/list values without semantic repair."""
    ordered = tuple(sorted(spans, key=lambda span: (span.start, span.end)))
    if request.value_type not in {"text", "string", "integer", "number", "date"}:
        return FieldPrediction(
            request.field_id, "unsupported", ordered, complete=False, reason="typed composition is unsupported"
        )
    if not request.is_list and len(ordered) > 1:
        return FieldPrediction(request.field_id, "ambiguous", ordered, complete=False, reason="multiple spans for scalar field")
    if not ordered:
        return FieldPrediction(request.field_id, "missing", (), None, 0)
    raw_values = [span.text for span in ordered]
    try:
        if request.value_type in {"text", "string"}:
            values: list[Any] = raw_values
        elif request.value_type == "integer":
            values = [int(value) for value in raw_values]
        elif request.value_type == "number":
            values = [Decimal(value) for value in raw_values]
        else:
            values = [date.fromisoformat(value).isoformat() for value in raw_values]
    except (ValueError, InvalidOperation):
        return FieldPrediction(request.field_id, "invalid", ordered, reason="source span does not match declared type")
    value: Any = values if request.is_list else values[0]
    return FieldPrediction(request.field_id, "present", ordered, value, len(ordered))


def select_non_overlapping_spans(
    span_scores: Tensor,
    cardinality_logits: Tensor,
    *,
    max_span_tokens: int = 64,
    allowed_spans: Sequence[tuple[int, int]] | None = None,
) -> tuple[tuple[int, int], ...]:
    """Choose the predicted count of highest-scoring non-overlapping spans."""
    if max_span_tokens < 1:
        raise ValueError("max_span_tokens must be positive")
    count = int(cardinality_logits.argmax(dim=-1).item())
    if count == 0:
        return ()
    length = span_scores.shape[0]
    allowed = None if allowed_spans is None else set(allowed_spans)
    candidates = []
    for start in range(length):
        for end_index in range(start, min(length, start + max_span_tokens)):
            score = float(span_scores[start, end_index].item())
            if allowed is not None and (start, end_index + 1) not in allowed:
                continue
            if score > torch.finfo(span_scores.dtype).min:
                candidates.append((score, start, end_index + 1))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    selected: list[tuple[int, int]] = []
    for _, start, end in candidates:
        if all(end <= other_start or start >= other_end for other_start, other_end in selected):
            selected.append((start, end))
            if len(selected) == count:
                break
    return tuple(sorted(selected))
