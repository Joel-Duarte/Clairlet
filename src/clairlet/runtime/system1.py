"""End-to-end native System 1 extraction runtime (Architecture A — zero autoregressive generation).

Implements the exact interfaces from SYSTEM1_IMPLEMENTATION_HANDOFF.md:
- score_and_normalize(...) -> FieldResult
- assemble(compiled_schema, field_results, dependencies) -> System1Result
- extract(model, tokenizer, document, field_specs, reference_date=None, ...) -> System1Result

No fallback to autoregressive JSON generation exists anywhere in this module.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Protocol

from clairlet.preparation.system1_candidates import (
    normalize_target_date,
    normalize_target_number,
)
from clairlet.preparation.system1_targets import (
    AlignedCandidate,
    CompiledField,
    CompiledSchema,
    ObservabilityClass,
    SchemaCompilePolicy,
    TargetAdmissionPolicy,
    TypedExample,
    collate_typed,
    compile_schema,
    compile_targets,
)
from clairlet.schemas.canonical import (
    CanonicalRecord,
    FieldSpec,
    FieldType,
    SourceSpan,
    ValueStatus,
)


@dataclass(frozen=True)
class ScoredFieldOutputs:
    """Per-field raw logits/probabilities produced by Architecture A heads."""

    obs_probs: tuple[float, float, float]  # (p_observed, p_absent, p_ambiguous)
    obs_pred: int  # 0=observed, 1=absent, 2=ambiguous
    span_best_pair: tuple[int, int] | None = None
    span_best_prob: float = 0.0
    cand_best_idx: int | None = None
    cand_best_prob: float = 0.0
    cand_margin: float = 0.0
    bool_prob_true: float = 0.5
    enum_best_idx: int | None = None
    enum_best_prob: float = 0.0
    enum_margin: float = 0.0
    candidates: tuple[AlignedCandidate, ...] = ()
    option_labels: tuple[str, ...] = ()


@dataclass
class FieldResult:
    """Normalized, provenance-bearing output for one requested field."""

    field_name: str
    field_id: str
    field_type: FieldType
    value: Any
    status: ValueStatus
    abstained: bool = False
    p_null: float = 0.0
    p_ambiguous: float = 0.0
    p_correct: float = 0.0
    route: str = "unsupported"
    evidence_spans: list[SourceSpan] = field(default_factory=list)
    normalization_provenance: str = "none"
    failure_reason: str | None = None
    schema_valid: bool = True


@dataclass
class ExecutionTrace:
    """Explicit instrumentation of the actually executed System 1 graph."""

    document_encoder_passes: int = 0
    document_windows: int = 0
    doc_tokens: int = 0
    doc_truncated: bool = False
    field_queries_processed: int = 0
    candidates_scored: int = 0
    native_fields_resolved: int = 0
    generated_tokens: int = 0
    supported_fields: int = 0
    unsupported_fields: int = 0
    failed_fields: int = 0
    abstained_fields: int = 0
    residual_slots_used: int = 0
    refinement_steps: int = 0
    latency_ms: float = 0.0
    route_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class System1Result:
    """Complete deterministic assembled response with route accounting and typed validity."""

    schema_id: str
    fields: dict[str, FieldResult]
    values: dict[str, Any]
    assembly_valid: bool
    requested_fields: int
    supported_fields: int
    trace: ExecutionTrace
    assembly_errors: list[str] = field(default_factory=list)


class ResidualSlotHook(Protocol):
    """Future Architecture B interface boundary (~3.2M shared cross-attention slot decoder).

    Not enabled in Architecture A; defined here so future hybrid extensions plug into
    assemble() cleanly without altering Architecture A contracts.
    """

    def decode_residual_slots(
        self,
        doc_memory: Any,
        unresolved_fields: list[CompiledField],
    ) -> dict[str, FieldResult]: ...


class ConditionalRefinementHook(Protocol):
    """Future Architecture D interface boundary (conditional denoising / iterative refinement).

    Not enabled in Architecture A; reserved for comparing single-pass native extraction
    against 1/2/4-step refinement on cached DocumentMemory.
    """

    def refine(
        self,
        doc_memory: Any,
        initial_scores: Any,
        num_steps: int,
    ) -> Any: ...


def _validate_normalized_value(cf: CompiledField, value: Any, status: ValueStatus) -> tuple[bool, str | None]:
    """Validate typed schema constraints (nullable, integer, bounds, enum membership)."""
    if status in {ValueStatus.UNSUPPORTED, ValueStatus.FAILED_EXTRACTION}:
        return False, f"status:{status.value}"
    if status == ValueStatus.AMBIGUOUS:
        return True, None
    if status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL}:
        if value is not None:
            return False, "null_status_with_non_null_value"
        if not cf.nullable and status == ValueStatus.EXPLICIT_NULL:
            return False, "non_nullable_field_null"
        return True, None
    if value is None:
        return False, "present_status_with_null_value"

    if cf.field_type == FieldType.TEXT:
        if not isinstance(value, str) or not value.strip():
            return False, "empty_text"
    elif cf.field_type == FieldType.NUMBER:
        if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
            return False, "non_numeric_value"
        dec = Decimal(str(value))
        if cf.integer and dec != dec.to_integral_value():
            return False, "expected_integer"
        if cf.minimum is not None and dec < Decimal(str(cf.minimum)):
            return False, "below_minimum"
        if cf.maximum is not None and dec > Decimal(str(cf.maximum)):
            return False, "above_maximum"
    elif cf.field_type == FieldType.DATE:
        if not isinstance(value, str):
            return False, "non_string_date"
        _, err = normalize_target_date(value)
        if err:
            return False, err
    elif cf.field_type == FieldType.BOOLEAN:
        if not isinstance(value, bool):
            return False, "non_boolean_value"
    elif cf.field_type == FieldType.ENUM:
        valid_labels = {o.label for o in cf.enum_options} | {o.option_id for o in cf.enum_options}
        if valid_labels and str(value) not in valid_labels:
            return False, f"enum_out_of_set:{value!r}"
    return True, None


def score_and_normalize(
    scored: ScoredFieldOutputs | None,
    compiled_field: CompiledField,
    source_text: str,
    doc_offsets: list[tuple[int, int]],
    reference_date: str | None = None,
    *,
    absent_threshold: float | None = None,
    ambiguous_threshold: float | None = None,
) -> FieldResult:
    """Convert raw native head scores into a strictly normalized, evidence-grounded FieldResult."""
    if not compiled_field.supported or scored is None:
        return FieldResult(
            field_name=compiled_field.name,
            field_id=compiled_field.field_id,
            field_type=compiled_field.field_type,
            value=None,
            status=ValueStatus.UNSUPPORTED,
            abstained=False,
            p_null=0.0,
            p_ambiguous=0.0,
            p_correct=0.0,
            route="unsupported",
            normalization_provenance="unsupported_type",
            failure_reason=f"unsupported_field_type:{compiled_field.field_type.value}",
            schema_valid=True,
        )

    p_obs, p_abs, p_amb = scored.obs_probs
    # Determine observability status
    pred_obs = scored.obs_pred
    if absent_threshold is not None and p_abs >= absent_threshold and p_abs >= p_amb:
        pred_obs = int(ObservabilityClass.ABSENT)
    elif ambiguous_threshold is not None and p_amb >= ambiguous_threshold and p_amb > p_abs:
        pred_obs = int(ObservabilityClass.AMBIGUOUS)

    if pred_obs == int(ObservabilityClass.AMBIGUOUS):
        return FieldResult(
            field_name=compiled_field.name,
            field_id=compiled_field.field_id,
            field_type=compiled_field.field_type,
            value=None,
            status=ValueStatus.AMBIGUOUS,
            abstained=False,
            p_null=p_abs,
            p_ambiguous=p_amb,
            p_correct=p_amb,
            route=compiled_field.supported_route,
            normalization_provenance="observability_ambiguous",
            schema_valid=True,
        )

    if pred_obs == int(ObservabilityClass.ABSENT):
        return FieldResult(
            field_name=compiled_field.name,
            field_id=compiled_field.field_id,
            field_type=compiled_field.field_type,
            value=None,
            status=ValueStatus.EXPLICIT_NULL,
            abstained=False,
            p_null=p_abs,
            p_ambiguous=p_amb,
            p_correct=p_abs,
            route=compiled_field.supported_route,
            normalization_provenance="observability_absent",
            schema_valid=compiled_field.nullable,
        )

    # Observed branch: decode according to native field type
    ftype = compiled_field.field_type
    if ftype == FieldType.TEXT:
        if scored.span_best_pair is None:
            return FieldResult(
                field_name=compiled_field.name,
                field_id=compiled_field.field_id,
                field_type=ftype,
                value=None,
                status=ValueStatus.FAILED_EXTRACTION,
                p_null=p_abs,
                p_ambiguous=p_amb,
                p_correct=0.0,
                route=compiled_field.supported_route,
                normalization_provenance="no_valid_span",
                failure_reason="no_valid_document_tokens",
                schema_valid=False,
            )
        ts, te = scored.span_best_pair
        if ts < 0 or te >= len(doc_offsets) or ts > te:
            return FieldResult(
                field_name=compiled_field.name,
                field_id=compiled_field.field_id,
                field_type=ftype,
                value=None,
                status=ValueStatus.FAILED_EXTRACTION,
                p_null=p_abs,
                p_ambiguous=p_amb,
                p_correct=0.0,
                route=compiled_field.supported_route,
                normalization_provenance="invalid_span_bounds",
                failure_reason="span_out_of_bounds",
                schema_valid=False,
            )
        c0 = doc_offsets[ts][0]
        c1 = doc_offsets[te][1]
        raw_text = source_text[c0:c1]
        trimmed = raw_text.strip()
        # Adjust offsets to trimmed text
        lead = len(raw_text) - len(raw_text.lstrip())
        trail = len(raw_text) - len(raw_text.rstrip())
        adj_c0 = c0 + lead
        adj_c1 = max(adj_c0, c1 - trail)
        # Clean SentencePiece merged double-period boundary (e.g., "Ltd.." -> "Ltd.")
        if trimmed.endswith("..") and not trimmed.endswith("..."):
            trimmed = trimmed[:-1]
            adj_c1 = max(adj_c0, adj_c1 - 1)
        if not trimmed:
            return FieldResult(
                field_name=compiled_field.name,
                field_id=compiled_field.field_id,
                field_type=ftype,
                value=None,
                status=ValueStatus.FAILED_EXTRACTION,
                p_null=p_abs,
                p_ambiguous=p_amb,
                p_correct=0.0,
                route=compiled_field.supported_route,
                normalization_provenance="empty_span",
                failure_reason="empty_span_text",
                schema_valid=False,
            )
        span = SourceSpan(start=adj_c0, end=adj_c1, text=source_text[adj_c0:adj_c1])
        ok, err = _validate_normalized_value(compiled_field, trimmed, ValueStatus.PRESENT)
        return FieldResult(
            field_name=compiled_field.name,
            field_id=compiled_field.field_id,
            field_type=ftype,
            value=trimmed,
            status=ValueStatus.PRESENT if ok else ValueStatus.FAILED_EXTRACTION,
            p_null=p_abs,
            p_ambiguous=p_amb,
            p_correct=round(p_obs * scored.span_best_prob, 6),
            route=compiled_field.supported_route,
            evidence_spans=[span],
            normalization_provenance="native_span_slice",
            failure_reason=err,
            schema_valid=ok,
        )

    if ftype in {FieldType.NUMBER, FieldType.DATE}:
        if scored.cand_best_idx is None or scored.cand_best_idx >= len(scored.candidates):
            return FieldResult(
                field_name=compiled_field.name,
                field_id=compiled_field.field_id,
                field_type=ftype,
                value=None,
                status=ValueStatus.FAILED_EXTRACTION,
                p_null=p_abs,
                p_ambiguous=p_amb,
                p_correct=0.0,
                route=compiled_field.supported_route,
                normalization_provenance="no_candidates",
                failure_reason="no_typed_candidates_detected",
                schema_valid=False,
            )
        ac = scored.candidates[scored.cand_best_idx]
        cand = ac.candidate
        span = SourceSpan(start=cand.char_start, end=cand.char_end, text=cand.surface)
        if ftype == FieldType.NUMBER:
            norm_s, err = normalize_target_number(cand.normalized_value, decimals=compiled_field.decimals)
            if err or norm_s is None:
                return FieldResult(
                    field_name=compiled_field.name,
                    field_id=compiled_field.field_id,
                    field_type=ftype,
                    value=None,
                    status=ValueStatus.FAILED_EXTRACTION,
                    p_null=p_abs,
                    p_ambiguous=p_amb,
                    p_correct=0.0,
                    route=compiled_field.supported_route,
                    evidence_spans=[span],
                    normalization_provenance=f"decimal_error:{err}",
                    failure_reason=err,
                    schema_valid=False,
                )
            dec = Decimal(norm_s)
            val_out: Any = int(dec) if (compiled_field.integer or dec == dec.to_integral_value()) else float(dec)
            ok, val_err = _validate_normalized_value(compiled_field, val_out, ValueStatus.PRESENT)
            return FieldResult(
                field_name=compiled_field.name,
                field_id=compiled_field.field_id,
                field_type=ftype,
                value=val_out,
                status=ValueStatus.PRESENT if ok else ValueStatus.FAILED_EXTRACTION,
                p_null=p_abs,
                p_ambiguous=p_amb,
                p_correct=round(p_obs * scored.cand_best_prob, 6),
                route=compiled_field.supported_route,
                evidence_spans=[span],
                normalization_provenance=f"candidate_decimal:{cand.transform}",
                failure_reason=val_err,
                schema_valid=ok,
            )
        else:
            iso, err = normalize_target_date(cand.normalized_value, reference_date=reference_date)
            if err or iso is None:
                return FieldResult(
                    field_name=compiled_field.name,
                    field_id=compiled_field.field_id,
                    field_type=ftype,
                    value=None,
                    status=ValueStatus.FAILED_EXTRACTION,
                    p_null=p_abs,
                    p_ambiguous=p_amb,
                    p_correct=0.0,
                    route=compiled_field.supported_route,
                    evidence_spans=[span],
                    normalization_provenance=f"date_error:{err}",
                    failure_reason=err,
                    schema_valid=False,
                )
            ok, val_err = _validate_normalized_value(compiled_field, iso, ValueStatus.PRESENT)
            return FieldResult(
                field_name=compiled_field.name,
                field_id=compiled_field.field_id,
                field_type=ftype,
                value=iso,
                status=ValueStatus.PRESENT if ok else ValueStatus.FAILED_EXTRACTION,
                p_null=p_abs,
                p_ambiguous=p_amb,
                p_correct=round(p_obs * scored.cand_best_prob, 6),
                route=compiled_field.supported_route,
                evidence_spans=[span],
                normalization_provenance=f"candidate_iso:{cand.transform}",
                failure_reason=val_err,
                schema_valid=ok,
            )

    if ftype == FieldType.BOOLEAN:
        bval = bool(scored.bool_prob_true >= 0.5)
        bconf = scored.bool_prob_true if bval else (1.0 - scored.bool_prob_true)
        ok, val_err = _validate_normalized_value(compiled_field, bval, ValueStatus.PRESENT)
        return FieldResult(
            field_name=compiled_field.name,
            field_id=compiled_field.field_id,
            field_type=ftype,
            value=bval,
            status=ValueStatus.PRESENT if ok else ValueStatus.FAILED_EXTRACTION,
            p_null=p_abs,
            p_ambiguous=p_amb,
            p_correct=round(p_obs * bconf, 6),
            route=compiled_field.supported_route,
            normalization_provenance="native_boolean",
            failure_reason=val_err,
            schema_valid=ok,
        )

    if ftype == FieldType.ENUM:
        if scored.enum_best_idx is None or scored.enum_best_idx >= len(scored.option_labels):
            return FieldResult(
                field_name=compiled_field.name,
                field_id=compiled_field.field_id,
                field_type=ftype,
                value=None,
                status=ValueStatus.FAILED_EXTRACTION,
                p_null=p_abs,
                p_ambiguous=p_amb,
                p_correct=0.0,
                route=compiled_field.supported_route,
                normalization_provenance="no_enum_options",
                failure_reason="no_valid_enum_options",
                schema_valid=False,
            )
        chosen = scored.option_labels[scored.enum_best_idx]
        ok, val_err = _validate_normalized_value(compiled_field, chosen, ValueStatus.PRESENT)
        return FieldResult(
            field_name=compiled_field.name,
            field_id=compiled_field.field_id,
            field_type=ftype,
            value=chosen,
            status=ValueStatus.PRESENT if ok else ValueStatus.FAILED_EXTRACTION,
            p_null=p_abs,
            p_ambiguous=p_amb,
            p_correct=round(p_obs * scored.enum_best_prob, 6),
            route=compiled_field.supported_route,
            normalization_provenance="native_enum_dynamic",
            failure_reason=val_err,
            schema_valid=ok,
        )

    return FieldResult(
        field_name=compiled_field.name,
        field_id=compiled_field.field_id,
        field_type=ftype,
        value=None,
        status=ValueStatus.UNSUPPORTED,
        route="unsupported",
        failure_reason="unhandled_type",
        schema_valid=True,
    )


def assemble(
    compiled_schema: CompiledSchema,
    field_results: dict[str, FieldResult],
    dependencies: dict[str, str] | None = None,
    *,
    trace: ExecutionTrace | None = None,
) -> System1Result:
    """Deterministically assemble requested fields in schema order, verifying dependencies and typed validity."""
    dep_errors = dict(compiled_schema.dependency_errors)
    if dependencies:
        dep_errors.update(dependencies)

    ordered_results: dict[str, FieldResult] = {}
    values: dict[str, Any] = {}
    assembly_errors: list[str] = []
    route_counts: dict[str, int] = {}

    supported_n = 0
    unsupported_n = 0
    failed_n = 0
    abstained_n = 0
    native_resolved_n = 0

    for cf in compiled_schema.fields:
        fr = field_results.get(cf.name)
        if fr is None:
            fr = FieldResult(
                field_name=cf.name,
                field_id=cf.field_id,
                field_type=cf.field_type,
                value=None,
                status=ValueStatus.FAILED_EXTRACTION,
                route=cf.supported_route,
                failure_reason="missing_field_result",
                schema_valid=False,
            )
        if cf.name in dep_errors:
            fr = FieldResult(
                field_name=cf.name,
                field_id=cf.field_id,
                field_type=cf.field_type,
                value=None,
                status=ValueStatus.FAILED_EXTRACTION,
                route=fr.route,
                failure_reason=dep_errors[cf.name],
                schema_valid=False,
            )
            assembly_errors.append(f"{cf.name}:{dep_errors[cf.name]}")

        ordered_results[cf.name] = fr
        values[cf.name] = fr.value
        route_counts[fr.route] = route_counts.get(fr.route, 0) + 1

        if cf.supported:
            supported_n += 1
            if fr.status in {ValueStatus.PRESENT, ValueStatus.EXPLICIT_NULL, ValueStatus.MISSING, ValueStatus.AMBIGUOUS}:
                native_resolved_n += 1
        else:
            unsupported_n += 1
        if fr.status == ValueStatus.FAILED_EXTRACTION:
            failed_n += 1
        if fr.abstained:
            abstained_n += 1
        if cf.supported and not fr.schema_valid:
            assembly_errors.append(f"{cf.name}:{fr.failure_reason or 'schema_invalid'}")

    tr = trace or ExecutionTrace()
    tr.supported_fields = supported_n
    tr.unsupported_fields = unsupported_n
    tr.failed_fields = failed_n
    tr.abstained_fields = abstained_n
    tr.native_fields_resolved = native_resolved_n
    tr.route_counts = route_counts
    if tr.generated_tokens != 0:
        raise RuntimeError(f"Architecture A invariant violated: generated_tokens={tr.generated_tokens} != 0")

    # Assembly is valid when every requested field is accounted for with valid typed representation
    # (unsupported fields explicitly carry ValueStatus.UNSUPPORTED and do not silently corrupt types).
    all_keys_match = set(ordered_results.keys()) == {f.name for f in compiled_schema.fields}
    assembly_valid = all_keys_match and len(assembly_errors) == 0

    return System1Result(
        schema_id=compiled_schema.schema_id,
        fields=ordered_results,
        values=values,
        assembly_valid=assembly_valid,
        requested_fields=compiled_schema.requested_count,
        supported_fields=supported_n,
        trace=tr,
        assembly_errors=assembly_errors,
    )


def _decode_scores_for_example(
    scores: Any,
    ex: TypedExample,
    batch_idx: int = 0,
) -> dict[str, ScoredFieldOutputs]:
    """Decode raw TypedScores tensors for one example into per-field ScoredFieldOutputs."""
    import torch

    out: dict[str, ScoredFieldOutputs] = {}
    max_w = int(scores.span_band_logits.shape[-1])
    seq_len = int(scores.span_band_logits.shape[2])

    for f_idx, ft in enumerate(ex.field_targets):
        if not ft.supported:
            continue
        obs_p = torch.softmax(scores.obs_logits[batch_idx, f_idx].float(), dim=-1).tolist()
        obs_pred = int(max(range(3), key=lambda i: obs_p[i]))

        span_pair: tuple[int, int] | None = None
        span_prob = 0.0
        cand_idx: int | None = None
        cand_prob = 0.0
        cand_margin = 0.0
        bool_p_true = 0.5
        enum_idx: int | None = None
        enum_prob = 0.0
        enum_margin = 0.0

        if ft.field_type == FieldType.TEXT:
            valid_band = scores.span_band_valid[batch_idx, f_idx].reshape(seq_len * max_w)
            if bool(valid_band.any().item()):
                flat_logits = scores.span_band_logits[batch_idx, f_idx].float().reshape(seq_len * max_w)
                flat_logits = flat_logits.masked_fill(~valid_band, -1e9)
                probs = torch.softmax(flat_logits, dim=0)
                best_flat = int(torch.argmax(probs).item())
                span_prob = float(probs[best_flat].item())
                s_tok = best_flat // max_w
                w_off = best_flat % max_w
                span_pair = (s_tok, s_tok + w_off)
        elif ft.field_type in {FieldType.NUMBER, FieldType.DATE}:
            c_valid = scores.cand_valid[batch_idx, f_idx]
            if bool(c_valid.any().item()):
                raw_c = (
                    scores.number_cand_logits[batch_idx, f_idx].float()
                    if ft.field_type == FieldType.NUMBER
                    else scores.date_cand_logits[batch_idx, f_idx].float()
                )
                raw_c = raw_c.masked_fill(~c_valid, -1e9)
                probs = torch.softmax(raw_c, dim=0)
                n_val = int(c_valid.sum().item())
                top_k = min(2, n_val)
                top_vals, top_idxs = torch.topk(probs, k=top_k)
                cand_idx = int(top_idxs[0].item())
                cand_prob = float(top_vals[0].item())
                cand_margin = float((top_vals[0] - top_vals[1]).item()) if top_k == 2 else cand_prob
        elif ft.field_type == FieldType.BOOLEAN:
            b_probs = torch.softmax(scores.bool_logits[batch_idx, f_idx].float(), dim=-1)
            bool_p_true = float(b_probs[1].item())
        elif ft.field_type == FieldType.ENUM:
            o_valid = scores.option_valid[batch_idx, f_idx]
            if bool(o_valid.any().item()):
                raw_o = scores.enum_logits[batch_idx, f_idx].float().masked_fill(~o_valid, -1e9)
                probs = torch.softmax(raw_o, dim=0)
                n_val = int(o_valid.sum().item())
                top_k = min(2, n_val)
                top_vals, top_idxs = torch.topk(probs, k=top_k)
                enum_idx = int(top_idxs[0].item())
                enum_prob = float(top_vals[0].item())
                enum_margin = float((top_vals[0] - top_vals[1]).item()) if top_k == 2 else enum_prob

        out[ft.field_name] = ScoredFieldOutputs(
            obs_probs=(float(obs_p[0]), float(obs_p[1]), float(obs_p[2])),
            obs_pred=obs_pred,
            span_best_pair=span_pair,
            span_best_prob=span_prob,
            cand_best_idx=cand_idx,
            cand_best_prob=cand_prob,
            cand_margin=cand_margin,
            bool_prob_true=bool_p_true,
            enum_best_idx=enum_idx,
            enum_best_prob=enum_prob,
            enum_margin=enum_margin,
            candidates=tuple(ft.candidates),
            option_labels=tuple(ft.option_labels),
        )
    return out


def extract(
    model: Any,
    tokenizer: Any,
    document: str,
    field_specs: dict[str, FieldSpec],
    *,
    reference_date: str | None = None,
    language: str = "en",
    policy: SchemaCompilePolicy | None = None,
    admission: TargetAdmissionPolicy | None = None,
    device: Any = None,
    use_amp_bf16: bool = True,
    absent_threshold: float | None = None,
    ambiguous_threshold: float | None = None,
) -> System1Result:
    """Complete end-to-end native System 1 extraction with full wall-clock timing and zero generation."""
    import torch

    t0 = time.perf_counter()
    compiled = compile_schema(field_specs, policy=policy)
    adm = admission or TargetAdmissionPolicy(max_doc_tokens=1024, allow_train_positive_injection=False)

    # Construct lightweight ephemeral record (never carries labels at inference time)
    dummy_rec = CanonicalRecord(
        record_id="inference::live",
        document_id="inference::doc",
        source_dataset="runtime",
        source_record_id="live",
        source_revision="runtime",
        source_license="internal",
        document_text=document,
        reference_date=reference_date,
        language=language,
        fields=field_specs,
    )
    ex = compile_targets(dummy_rec, tokenizer, compiled, admission=adm)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    batch = collate_typed([ex], pad_token_id=pad_id, max_span_width=adm.max_span_width)

    dev = device or model.head_parameters()[0].device
    with torch.inference_mode():
        doc_mem, scores = model(batch, device=dev, use_amp_bf16=use_amp_bf16)
        if str(dev).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    decoded = _decode_scores_for_example(scores, ex, batch_idx=0)
    field_results: dict[str, FieldResult] = {}
    candidates_scored = 0
    for cf in compiled.fields:
        sc = decoded.get(cf.name)
        if sc is not None:
            candidates_scored += len(sc.candidates)
        field_results[cf.name] = score_and_normalize(
            sc,
            cf,
            document,
            ex.doc_offsets,
            reference_date=reference_date,
            absent_threshold=absent_threshold,
            ambiguous_threshold=ambiguous_threshold,
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    trace = ExecutionTrace(
        document_encoder_passes=doc_mem.encoder_passes,
        document_windows=doc_mem.doc_windows,
        doc_tokens=len(ex.doc_ids),
        doc_truncated=ex.doc_truncated,
        field_queries_processed=compiled.supported_count,
        candidates_scored=candidates_scored,
        generated_tokens=0,
        latency_ms=round(elapsed_ms, 3),
    )
    return assemble(compiled, field_results, trace=trace)


def extract_deterministic_candidate_control(
    document: str,
    field_specs: dict[str, FieldSpec],
    *,
    tokenizer: Any = None,
    reference_date: str | None = None,
    language: str = "en",
    policy: SchemaCompilePolicy | None = None,
    admission: TargetAdmissionPolicy | None = None,
) -> System1Result:
    """Deterministic candidate-selection baseline (zero neural scoring): separates scanner reach from learned selection."""
    t0 = time.perf_counter()
    compiled = compile_schema(field_specs, policy=policy)
    adm = admission or TargetAdmissionPolicy(max_doc_tokens=1024, allow_train_positive_injection=False)
    dummy_rec = CanonicalRecord(
        record_id="control::live",
        document_id="control::doc",
        source_dataset="control",
        source_record_id="live",
        source_revision="control",
        source_license="internal",
        document_text=document,
        reference_date=reference_date,
        language=language,
        fields=field_specs,
    )
    ex = compile_targets(dummy_rec, tokenizer, compiled, admission=adm)

    field_results: dict[str, FieldResult] = {}
    candidates_scored = 0
    low_doc = document.casefold()

    for cf, ft in zip(compiled.fields, ex.field_targets, strict=True):
        if not cf.supported:
            field_results[cf.name] = score_and_normalize(None, cf, document, ex.doc_offsets, reference_date)
            continue
        candidates_scored += len(ft.candidates)
        if cf.field_type in {FieldType.NUMBER, FieldType.DATE}:
            if ft.candidates:
                # Deterministic heuristic: prefer first non-ambiguous candidate (or first candidate)
                chosen_idx = 0
                for idx, ac in enumerate(ft.candidates):
                    if not ac.candidate.is_ambiguous:
                        chosen_idx = idx
                        break
                sc = ScoredFieldOutputs(
                    obs_probs=(1.0, 0.0, 0.0),
                    obs_pred=int(ObservabilityClass.OBSERVED),
                    cand_best_idx=chosen_idx,
                    cand_best_prob=1.0 / len(ft.candidates),
                    candidates=tuple(ft.candidates),
                )
            else:
                sc = ScoredFieldOutputs(
                    obs_probs=(0.0, 1.0, 0.0),
                    obs_pred=int(ObservabilityClass.ABSENT),
                    candidates=(),
                )
        elif cf.field_type == FieldType.ENUM:
            # Literal option match in document, else first option
            best_o = 0
            for idx, opt in enumerate(cf.enum_options):
                if opt.label.casefold() in low_doc or opt.option_id.casefold() in low_doc:
                    best_o = idx
                    break
            sc = ScoredFieldOutputs(
                obs_probs=(1.0, 0.0, 0.0),
                obs_pred=int(ObservabilityClass.OBSERVED),
                enum_best_idx=best_o,
                enum_best_prob=1.0 / max(1, len(cf.enum_options)),
                option_labels=tuple(ft.option_labels),
            )
        elif cf.field_type == FieldType.BOOLEAN:
            sc = ScoredFieldOutputs(
                obs_probs=(1.0, 0.0, 0.0),
                obs_pred=int(ObservabilityClass.OBSERVED),
                bool_prob_true=0.0,  # majority class False in dev train
            )
        else:
            # Text: naive first non-special token span
            valid_idx = [i for i, (s, e) in enumerate(ex.doc_offsets) if e > s]
            pair = (valid_idx[0], valid_idx[0]) if valid_idx else None
            sc = ScoredFieldOutputs(
                obs_probs=(1.0, 0.0, 0.0),
                obs_pred=int(ObservabilityClass.OBSERVED),
                span_best_pair=pair,
                span_best_prob=0.1,
            )
        fr = score_and_normalize(sc, cf, document, ex.doc_offsets, reference_date)
        fr.route = f"det_control_{cf.field_type.value}"
        field_results[cf.name] = fr

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    trace = ExecutionTrace(
        document_encoder_passes=0,
        document_windows=1,
        doc_tokens=len(ex.doc_ids),
        doc_truncated=ex.doc_truncated,
        field_queries_processed=compiled.supported_count,
        candidates_scored=candidates_scored,
        generated_tokens=0,
        latency_ms=round(elapsed_ms, 3),
    )
    return assemble(compiled, field_results, trace=trace)
