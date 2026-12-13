"""Deterministic structural and semantic field verifiers using Decimal, date parsing, and span checks."""

from __future__ import annotations

import re
from datetime import date, time
from decimal import Decimal, InvalidOperation
from typing import Any

from dateutil import parser as date_parser
from pydantic import BaseModel, Field

from clairlet.schemas.canonical import (
    CanonicalRecord,
    FieldLabel,
    FieldSpec,
    FieldType,
    ValidationOutcome,
    ValueStatus,
    VerificationTier,
)

_AMBIGUOUS_SLASH_DATE = re.compile(r"^\s*(\d{1,2})/(\d{1,2})/(\d{2,4})\s*$")
_CURRENCY_SYMBOLS = re.compile(r"[$€£¥]|(?:USD|EUR|GBP|BRL|R\$)\s*", re.IGNORECASE)
_CURRENCY_TOKENS = {"USD", "EUR", "GBP", "BRL"}


class FieldVerificationResult(BaseModel):
    field_name: str
    is_valid: bool
    structural_valid: bool = True
    semantic_valid: bool = True
    normalized_value: Any = None
    tier: VerificationTier
    errors: list[str] = Field(default_factory=list)
    semantic_warnings: list[str] = Field(default_factory=list)


def normalize_number(raw: Any, decimals: int | None = None) -> tuple[Decimal | None, str | None]:
    """Parse US (1,234.56) or EU (1.234,56) numeric strings cleanly into Decimal."""
    if isinstance(raw, bool):
        return None, "boolean_not_number"
    if isinstance(raw, (int, Decimal)):
        d = Decimal(raw)
        return (d.quantize(Decimal(10) ** -decimals) if decimals is not None else d), None
    if isinstance(raw, float):
        d = Decimal(str(raw))
        return (d.quantize(Decimal(10) ** -decimals) if decimals is not None else d), None
    if not isinstance(raw, str):
        return None, "unsupported_number_type"

    s = _CURRENCY_SYMBOLS.sub("", raw).strip().replace("\u00a0", "").replace(" ", "")
    if not s:
        return None, "empty_number_string"

    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) in {1, 2, 4, 5, 6}:
            s = s.replace(",", ".")
        elif all(len(p) == 3 for p in parts[1:]):
            s = s.replace(",", "")
        else:
            s = s.replace(",", ".")

    try:
        d = Decimal(s)
    except InvalidOperation:
        return None, f"invalid_decimal:{raw!r}"
    if decimals is not None:
        d = d.quantize(Decimal(10) ** -decimals)
    return d, None


def normalize_date(raw: Any, reference_date: str | None = None) -> tuple[str | None, str | None]:
    """Parse dates deterministically and flag genuinely ambiguous DD/MM vs MM/DD dates."""
    if isinstance(raw, date):
        return raw.isoformat(), None
    if not isinstance(raw, str) or not raw.strip():
        return None, "empty_date"
    text = raw.strip()
    m = _AMBIGUOUS_SLASH_DATE.match(text)
    if m:
        p1, p2 = int(m.group(1)), int(m.group(2))
        if p1 <= 12 and p2 <= 12 and p1 != p2:
            return None, f"ambiguous_date:{text}"
        dayfirst = p1 > 12
        try:
            dt = date_parser.parse(text, dayfirst=dayfirst)
            return dt.date().isoformat(), None
        except Exception:
            return None, f"unparseable_date:{text}"
    try:
        if re.match(r"^\d{4}-\d{2}-\d{2}$", text):
            return date.fromisoformat(text).isoformat(), None
        default_dt = date_parser.parse(reference_date) if reference_date else None
        dt = date_parser.parse(text, default=default_dt)
        return dt.date().isoformat(), None
    except Exception:
        return None, f"unparseable_date:{text}"


def normalize_time(raw: Any) -> tuple[str | None, str | None]:
    if isinstance(raw, time):
        return raw.strftime("%H:%M:%S" if raw.second else "%H:%M"), None
    if not isinstance(raw, str) or not raw.strip():
        return None, "empty_time"
    try:
        dt = date_parser.parse(raw.strip())
        return dt.strftime("%H:%M:%S" if dt.second else "%H:%M"), None
    except Exception:
        return None, f"unparseable_time:{raw!r}"


def normalize_boolean(raw: Any) -> tuple[bool | None, str | None]:
    if isinstance(raw, bool):
        return raw, None
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in {"true", "yes", "sim", "1", "paid", "approved"}:
            return True, None
        if low in {"false", "no", "não", "nao", "0", "unpaid"}:
            return False, None
    return None, f"invalid_boolean:{raw!r}"


def _norm_ws(val: Any) -> str:
    return " ".join(str(val).split()).casefold()


def verify_field_label(
    spec: FieldSpec,
    label: FieldLabel,
    doc_text: str,
    reference_date: str | None = None,
) -> FieldVerificationResult:
    structural_errors: list[str] = []
    semantic_errors: list[str] = []
    warnings: list[str] = []

    if spec.type in {FieldType.ESTIMATE, FieldType.FORECAST}:
        return FieldVerificationResult(
            field_name=spec.name,
            is_valid=(label.status == ValueStatus.UNSUPPORTED or label.value is not None),
            tier=label.verification_tier,
        )

    # Instruction ambiguity check (semantic warning / flag for underspecified compute/temporal fields)
    if spec.type in {FieldType.COMPUTE, FieldType.DURATION} and len(spec.instructions.strip()) < 8:
        warnings.append("ambiguous_field_instruction:underspecified_computation")
    elif not spec.instructions.strip() and spec.type in {FieldType.DATE, FieldType.ENUM}:
        warnings.append("ambiguous_field_instruction:empty_instruction")

    # 1. Structural span check + 2. Semantic span-vs-value consistency check
    for sp in label.evidence_spans:
        if sp.end > len(doc_text) or doc_text[sp.start : sp.end] != sp.text:
            structural_errors.append(f"span_offset_mismatch:[{sp.start}:{sp.end}]")

    if label.status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL, ValueStatus.AMBIGUOUS}:
        if label.value is not None:
            structural_errors.append("null_status_has_non_null_value")
        is_struct = not structural_errors
        return FieldVerificationResult(
            field_name=spec.name,
            is_valid=is_struct,
            structural_valid=is_struct,
            semantic_valid=True,
            normalized_value=None,
            tier=VerificationTier.REJECTED if not is_struct else label.verification_tier,
            errors=structural_errors,
            semantic_warnings=warnings,
        )

    if label.status == ValueStatus.EMPTY:
        if label.value not in ("", [], {}):
            structural_errors.append("empty_status_has_non_empty_value")
        is_struct = not structural_errors
        return FieldVerificationResult(
            field_name=spec.name,
            is_valid=is_struct,
            structural_valid=is_struct,
            semantic_valid=True,
            normalized_value=label.value,
            tier=VerificationTier.REJECTED if not is_struct else label.verification_tier,
            errors=structural_errors,
            semantic_warnings=warnings,
        )

    # PRESENT status must never carry None
    val = label.value
    if val is None:
        structural_errors.append("present_status_has_null_value")

    norm: Any = val

    if val is not None and spec.type == FieldType.TEXT:
        if not isinstance(val, str) or not val.strip():
            structural_errors.append("empty_text_value")
        elif spec.enum and val not in spec.enum:
            structural_errors.append("text_not_in_enum")
        elif label.evidence_spans and not structural_errors:
            candidates = [_norm_ws(val), *(_norm_ws(a) for a in label.accepted_alternatives)]
            if not any(_norm_ws(sp.text) in candidates for sp in label.evidence_spans):
                semantic_errors.append("span_value_mismatch")
    elif val is not None and spec.type in {FieldType.NUMBER, FieldType.DURATION, FieldType.COMPUTE}:
        dec, err = normalize_number(val, decimals=spec.decimals)
        if err or dec is None:
            structural_errors.append(err or "invalid_number")
        else:
            if spec.integer and dec != dec.to_integral_value():
                structural_errors.append("expected_integer")
            if spec.minimum is not None and dec < Decimal(str(spec.minimum)):
                structural_errors.append("below_minimum")
            if spec.maximum is not None and dec > Decimal(str(spec.maximum)):
                structural_errors.append("above_maximum")
            norm = str(dec)
        # Unit / currency semantic check
        if spec.unit:
            if label.unit and label.unit.upper() != spec.unit.upper():
                semantic_errors.append(f"unit_mismatch:{label.unit}!={spec.unit}")
            elif spec.unit.upper() in _CURRENCY_TOKENS and spec.unit.upper() not in doc_text.upper():
                # Check if document explicitly states a different currency code
                other_cur = [c for c in _CURRENCY_TOKENS if c != spec.unit.upper() and c in doc_text.upper()]
                if other_cur:
                    semantic_errors.append(f"currency_mismatch:doc_has_{other_cur[0]}_expected_{spec.unit}")
    elif val is not None and spec.type == FieldType.DATE:
        iso, err = normalize_date(val, reference_date=reference_date)
        if err:
            structural_errors.append(err)
        norm = iso
    elif val is not None and spec.type == FieldType.TIME:
        t_iso, err = normalize_time(val)
        if err:
            structural_errors.append(err)
        norm = t_iso
    elif val is not None and spec.type == FieldType.BOOLEAN:
        b, err = normalize_boolean(val)
        if err:
            structural_errors.append(err)
        norm = b
    elif val is not None and spec.type == FieldType.ENUM:
        if spec.enum and val not in spec.enum:
            structural_errors.append(f"invalid_enum:{val!r}")
        elif label.evidence_spans and not structural_errors:
            if not any(_norm_ws(sp.text) == _norm_ws(val) for sp in label.evidence_spans):
                semantic_errors.append("span_value_mismatch")
    elif val is not None and spec.type == FieldType.LIST:
        if not isinstance(val, list):
            structural_errors.append("expected_list")
        else:
            if spec.max_items is not None and len(val) > spec.max_items:
                structural_errors.append("list_exceeds_max_items")
            if label.evidence_spans and len(label.evidence_spans) == len(val) and not structural_errors:
                val_norm = {_norm_ws(x) for x in val}
                sp_norm = {_norm_ws(sp.text) for sp in label.evidence_spans}
                if val_norm != sp_norm:
                    semantic_errors.append("list_span_value_mismatch")
    elif val is not None and spec.type == FieldType.OBJECT:
        if not isinstance(val, dict):
            structural_errors.append("expected_object")
        elif spec.properties:
            for pk, pspec in spec.properties.items():
                if pk in val:
                    sub_res = verify_field_label(
                        pspec,
                        FieldLabel(
                            value=val[pk],
                            status=ValueStatus.PRESENT if val[pk] is not None else ValueStatus.EXPLICIT_NULL,
                        ),
                        doc_text,
                        reference_date=reference_date,
                    )
                    structural_errors.extend(f"{pk}.{e}" for e in sub_res.errors)

    all_errors = structural_errors + semantic_errors
    is_struct = not structural_errors
    is_sem = not semantic_errors
    tier = VerificationTier.REJECTED if all_errors else label.verification_tier
    return FieldVerificationResult(
        field_name=spec.name,
        is_valid=not all_errors,
        structural_valid=is_struct,
        semantic_valid=is_sem,
        normalized_value=norm,
        tier=tier,
        errors=all_errors,
        semantic_warnings=warnings,
    )


def values_match(
    spec: FieldSpec,
    expected: FieldLabel,
    predicted: Any,
    pred_status: ValueStatus,
    *,
    numeric_tolerance: Decimal = Decimal("0.01"),
    reference_date: str | None = None,
) -> bool:
    """Compare predicted value against expected label using type-appropriate normalization."""
    if pred_status in {ValueStatus.FAILED_EXTRACTION, ValueStatus.UNSUPPORTED}:
        return False
    exp_is_null = (
        expected.status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL, ValueStatus.AMBIGUOUS}
        or expected.value is None
    )
    pred_is_null = pred_status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} or predicted is None
    if exp_is_null and pred_is_null:
        return True
    if exp_is_null != pred_is_null:
        return False

    if spec.type in {FieldType.NUMBER, FieldType.DURATION, FieldType.COMPUTE}:
        e_dec, e_err = normalize_number(expected.value)
        p_dec, p_err = normalize_number(predicted)
        if e_err or p_err or e_dec is None or p_dec is None:
            return False
        return abs(e_dec - p_dec) <= numeric_tolerance

    if spec.type == FieldType.DATE:
        e_iso, e_err = normalize_date(expected.value, reference_date)
        p_iso, p_err = normalize_date(predicted, reference_date)
        return not e_err and not p_err and e_iso == p_iso

    if spec.type == FieldType.TIME:
        e_t, e_err = normalize_time(expected.value)
        p_t, p_err = normalize_time(predicted)
        return not e_err and not p_err and e_t == p_t

    if spec.type == FieldType.BOOLEAN:
        e_b, e_err = normalize_boolean(expected.value)
        p_b, p_err = normalize_boolean(predicted)
        return not e_err and not p_err and e_b == p_b

    if spec.type == FieldType.LIST:
        if not isinstance(expected.value, list) or not isinstance(predicted, list):
            return False
        e_norm = [str(x).strip().lower() for x in expected.value]
        p_norm = [str(x).strip().lower() for x in predicted]
        return e_norm == p_norm if spec.ordered else sorted(e_norm) == sorted(p_norm)

    if spec.type == FieldType.OBJECT:
        if not isinstance(expected.value, dict) or not isinstance(predicted, dict):
            return False
        return expected.value == predicted

    exp_candidates = [expected.value, *expected.accepted_alternatives]
    pred_s = _norm_ws(predicted)
    return any(_norm_ws(c) == pred_s for c in exp_candidates if c is not None)


def classify_prediction_error(
    spec: FieldSpec,
    expected: FieldLabel,
    predicted: Any,
    pred_status: ValueStatus,
    doc_text: str,
) -> str:
    exp_null = expected.status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} or expected.value is None
    pred_null = pred_status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} or predicted is None
    if exp_null and not pred_null:
        return "missed_null"
    if not exp_null and pred_null:
        return "false_null"
    if spec.type == FieldType.COMPUTE:
        return "arithmetic_error"
    if isinstance(predicted, str) and predicted in doc_text and str(expected.value) != predicted:
        return "distractor_confusion"
    if spec.type == FieldType.NUMBER:
        return "numeric_mismatch"
    if spec.type in {FieldType.DATE, FieldType.TIME, FieldType.DATETIME}:
        return "temporal_mismatch"
    return "wrong_value"


def verify_record(record: CanonicalRecord) -> ValidationOutcome:
    """Validate structural and deterministic semantic consistency of a CanonicalRecord."""
    labels = record.effective_labels()
    field_correctness: dict[str, bool] = {}
    field_tiers: dict[str, VerificationTier] = {}
    field_errors: dict[str, list[str]] = {}
    semantic_warnings: dict[str, list[str]] = {}
    all_struct = True
    all_sem = True

    for fname, spec in record.fields.items():
        lbl = labels.get(fname)
        if lbl is None:
            field_correctness[fname] = False
            field_tiers[fname] = VerificationTier.REJECTED
            field_errors[fname] = ["missing_label"]
            all_struct = False
            continue
        res = verify_field_label(spec, lbl, record.document_text, reference_date=record.reference_date)
        field_correctness[fname] = res.is_valid
        field_tiers[fname] = res.tier
        if not res.structural_valid:
            all_struct = False
        if not res.semantic_valid:
            all_sem = False
        if res.errors:
            field_errors[fname] = res.errors
        if res.semantic_warnings:
            semantic_warnings[fname] = res.semantic_warnings

    all_ok = all(field_correctness.values()) if field_correctness else False
    return ValidationOutcome(
        is_valid=all_ok,
        structural_valid=all_struct,
        semantic_valid=all_sem,
        field_correctness=field_correctness,
        field_tiers=field_tiers,
        field_errors=field_errors,
        semantic_warnings=semantic_warnings,
    )
