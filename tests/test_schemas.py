"""Tests for CanonicalRecord schema, ValueStatus semantics, append-only teacher runs, and atomic storage."""

from pathlib import Path

from clairlet.schemas import (
    CanonicalRecord,
    FieldLabel,
    FieldSpec,
    FieldType,
    TeacherFieldPrediction,
    TeacherRun,
    ValueStatus,
    read_jsonl,
    read_parquet,
    write_jsonl_atomic,
    write_parquet_atomic,
)


def _sample_record() -> CanonicalRecord:
    return CanonicalRecord(
        record_id="rec_1",
        document_id="doc_1",
        source_dataset="clairlet/test",
        source_record_id="1",
        source_revision="v1",
        source_license="Apache-2.0",
        document_text="Invoice INV-100 total $42.50.",
        fields={
            "invoice_id": FieldSpec(name="invoice_id", type=FieldType.TEXT),
            "po": FieldSpec(name="po", type=FieldType.TEXT, nullable=True),
            "notes": FieldSpec(name="notes", type=FieldType.TEXT, nullable=True),
            "tags": FieldSpec(name="tags", type=FieldType.LIST, items="text"),
        },
        original_labels={
            "invoice_id": FieldLabel(value="INV-100", status=ValueStatus.PRESENT),
            "po": FieldLabel(value=None, status=ValueStatus.EXPLICIT_NULL),
            "notes": FieldLabel(value=None, status=ValueStatus.MISSING),
            "tags": FieldLabel(value=[], status=ValueStatus.EMPTY),
        },
    )


def test_value_status_distinction_and_append_only_teacher_runs() -> None:
    rec = _sample_record()
    assert rec.original_labels["po"].status == ValueStatus.EXPLICIT_NULL
    assert rec.original_labels["notes"].status == ValueStatus.MISSING
    assert rec.original_labels["tags"].status == ValueStatus.EMPTY

    r1 = TeacherRun(
        run_id="run_1",
        teacher_name="mock",
        teacher_model_id="clairlet/mock",
        teacher_revision="local",
        backend="mock",
        request_hash="abc123",
        predictions={"invoice_id": TeacherFieldPrediction(value="INV-100", confidence=0.95)},
    )
    r2 = TeacherRun(
        run_id="run_2",
        teacher_name="cloudflare-27b",
        teacher_model_id="@cf/cloudflare/clairic",
        teacher_revision="2c161be5",
        backend="cloudflare_workers_ai",
        request_hash="def456",
        predictions={"invoice_id": TeacherFieldPrediction(value="INV-100", confidence=0.99)},
    )
    assert rec.append_teacher_run(r1) is True
    assert rec.append_teacher_run(r1) is False  # idempotent
    assert rec.append_teacher_run(r2) is True
    assert len(rec.teacher_runs) == 2


def test_atomic_jsonl_and_parquet_round_trip(tmp_path: Path) -> None:
    rec = _sample_record()
    jsonl_path = tmp_path / "records.jsonl"
    pq_path = tmp_path / "records.parquet"

    assert write_jsonl_atomic(jsonl_path, [rec]) == 1
    assert write_parquet_atomic(pq_path, [rec]) == 1

    loaded_j = read_jsonl(jsonl_path)
    loaded_p = read_parquet(pq_path)
    assert loaded_j == [rec]
    assert loaded_p == [rec]
