"""Tests for deterministic field verifiers and adjudication."""

from decimal import Decimal

from clairlet.schemas import (
    CanonicalRecord,
    FieldLabel,
    FieldSpec,
    FieldType,
    SourceSpan,
    TeacherFieldPrediction,
    TeacherRun,
    ValueStatus,
    VerificationTier,
)
from clairlet.verification import (
    adjudicate_record,
    normalize_boolean,
    normalize_date,
    normalize_number,
    sample_for_audit,
    values_match,
    verify_record,
)


def test_number_date_boolean_normalization() -> None:
    assert normalize_number("$1,234.56") == (Decimal("1234.56"), None)
    assert normalize_number("1.234,56 EUR") == (Decimal("1234.56"), None)
    assert normalize_date("2026-09-02") == ("2026-09-02", None)
    iso, err = normalize_date("04/05/2026")
    assert iso is None and err and err.startswith("ambiguous_date")
    assert normalize_date("25/05/2026") == ("2026-05-25", None)
    assert normalize_boolean("sim") == (True, None)
    assert normalize_boolean("não") == (False, None)


def test_adjudication_preserves_verified_truth_on_teacher_disagreement() -> None:
    doc = "Vendor: Northwind Co. Total: $100.00."
    rec = CanonicalRecord(
        record_id="r1",
        document_id="d1",
        source_dataset="test",
        source_record_id="1",
        source_revision="v1",
        source_license="Apache-2.0",
        document_text=doc,
        fields={
            "vendor": FieldSpec(name="vendor", type=FieldType.TEXT),
            "total": FieldSpec(name="total", type=FieldType.NUMBER, decimals=2),
        },
        verified_labels={
            "vendor": FieldLabel(
                value="Northwind Co.",
                status=ValueStatus.PRESENT,
                evidence_spans=[SourceSpan(start=8, end=21, text="Northwind Co.")],
                verification_tier=VerificationTier.GOLD,
            ),
            "total": FieldLabel(
                value=100.00,
                status=ValueStatus.PRESENT,
                verification_tier=VerificationTier.GOLD,
            ),
        },
    )
    rec.append_teacher_run(
        TeacherRun(
            run_id="t1",
            teacher_name="mock",
            teacher_model_id="m",
            teacher_revision="1",
            backend="mock",
            request_hash="h1",
            predictions={
                "vendor": TeacherFieldPrediction(value="Northwind Co.", confidence=0.92),
                "total": TeacherFieldPrediction(value=250.00, confidence=0.81),
            },
        )
    )
    out = adjudicate_record(rec)
    assert out.validation is not None and out.validation.is_valid
    assert out.verified_labels["total"].value == 100.00
    assert out.validation.error_categories["mock:total"] == "numeric_mismatch"
    assert values_match(out.fields["vendor"], out.verified_labels["vendor"], "Northwind Co.", ValueStatus.PRESENT)

    audit = sample_for_audit([out], sample_size=10)
    assert len(audit) == 1
    assert audit[0]["error_categories"]["mock:total"] == "numeric_mismatch"


def test_bad_span_quarantines_record() -> None:
    rec = CanonicalRecord(
        record_id="bad1",
        document_id="d2",
        source_dataset="test",
        source_record_id="2",
        source_revision="v1",
        source_license="MIT",
        document_text="Hello world",
        fields={"x": FieldSpec(name="x", type=FieldType.TEXT)},
        original_labels={
            "x": FieldLabel(
                value="Hello",
                evidence_spans=[SourceSpan(start=0, end=5, text="Wrong")],
            )
        },
    )
    res = verify_record(rec)
    assert not res.is_valid
    adj = adjudicate_record(rec)
    assert adj.quarantined
    assert adj.verification_tier == VerificationTier.REJECTED
