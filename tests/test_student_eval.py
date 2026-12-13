"""Tests for fixed-validation student evaluator, JSON parser, and error taxonomy."""

from __future__ import annotations

from pathlib import Path

from clairlet.evaluation.student_eval import (
    build_teacher_run_from_json,
    parse_generated_json,
    score_student_predictions,
    select_stratified_val_records,
)
from clairlet.schemas.canonical import (
    CanonicalRecord,
    Difficulty,
    FieldLabel,
    FieldSpec,
    FieldType,
    SplitName,
    ValueStatus,
    VerificationTier,
)


def _make_val_record(rid: str, tier: VerificationTier = VerificationTier.GOLD) -> CanonicalRecord:
    return CanonicalRecord(
        record_id=rid,
        document_id=f"doc_{rid}",
        split=SplitName.VALIDATION,
        source_dataset="clairlet/clairlet-forge",
        source_record_id=rid,
        source_revision="v1",
        source_license="Apache-2.0",
        verification_tier=tier,
        difficulty=Difficulty.MEDIUM,
        document_text="Invoice #INV-10 total $50.00 date 2026-01-05.",
        fields={
            "invoice_no": FieldSpec(name="invoice_no", type=FieldType.TEXT, instructions="Invoice number"),
            "total": FieldSpec(name="total", type=FieldType.NUMBER, instructions="Total"),
            "notes": FieldSpec(name="notes", type=FieldType.TEXT, instructions="Optional notes"),
        },
        original_labels={
            "invoice_no": FieldLabel(value="INV-10", normalized_value="INV-10", status=ValueStatus.PRESENT, verification_tier=tier),
            "total": FieldLabel(value=50.0, normalized_value="50", status=ValueStatus.PRESENT, verification_tier=tier),
            "notes": FieldLabel(value=None, normalized_value=None, status=ValueStatus.MISSING, verification_tier=tier),
        },
    )


def test_parse_generated_json_strict_and_fallback() -> None:
    parsed, strict, fallback = parse_generated_json('{"a": 1}<|im_end|>')
    assert parsed == {"a": 1}
    assert strict is True and fallback is True

    parsed2, strict2, fallback2 = parse_generated_json('Here it is:\n```json\n{"a": 2}\n```')
    assert parsed2 == {"a": 2}
    assert strict2 is False and fallback2 is True

    parsed3, strict3, fallback3 = parse_generated_json("not json")
    assert parsed3 is None and strict3 is False and fallback3 is False


def test_select_stratified_and_score_taxonomy(tmp_path: Path) -> None:
    recs = [_make_val_record(f"r{i}") for i in range(6)]
    ids_path = tmp_path / "ids.json"
    chosen1 = select_stratified_val_records(recs, limit=3, fixed_ids_path=ids_path)
    chosen2 = select_stratified_val_records(recs, limit=3, fixed_ids_path=ids_path)
    assert [r.record_id for r in chosen1] == [r.record_id for r in chosen2]
    assert len(chosen1) == 3

    runs = {}
    strict = {}
    fallback = {}
    # r0: perfect; r1: hallucinates notes + numeric mismatch; r2: invalid json
    p0, s0, f0 = parse_generated_json('{"invoice_no": "INV-10", "total": 50.0, "notes": null}')
    p1, s1, f1 = parse_generated_json('{"invoice_no": "INV-10", "total": 99.0, "notes": "hallucinated"}')
    p2, s2, f2 = parse_generated_json("{bad")
    for rec, p, s, f in zip(chosen1, (p0, p1, p2), (s0, s1, s2), (f0, f1, f2)):
        strict[rec.record_id] = s
        fallback[rec.record_id] = f
        runs[rec.record_id] = build_teacher_run_from_json(
            rec, p, model_name="test_student", model_id="m", latency_ms=10.0, peak_vram_mb=100.0
        )

    rep = score_student_predictions(chosen1, runs, strict, fallback, model_name="test_student")
    assert rep["records_evaluated"] == 3
    assert rep["fields_evaluated"] == 9
    assert rep["schema_validity_rate"] == round(2 / 3, 4)
    assert rep["error_taxonomy"]["hallucinated_non_null"] == 1
    assert rep["error_taxonomy"]["numeric_mismatch"] == 1
    assert rep["error_taxonomy"]["invalid_json_total"] == 1
    # r0: 3/3 ok; r1: 1/3 ok; r2 (invalid json): 0/3 ok even on null field -> 4/9 total
    assert rep["normalized_accuracy"] == round(4 / 9, 4)
