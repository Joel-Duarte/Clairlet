from clairlet.research.phase17_eval import score_field_prediction, summarize_scored_rows
from clairlet.runtime.list_member_evidence import (
    attach_member_evidence,
    build_predicted_member_contract,
)
from clairlet.schemas.canonical import (
    CanonicalRecord,
    FieldLabel,
    FieldSpec,
    FieldType,
    SourceSpan,
    ValueStatus,
)


def _record(document: str, values: list[str], ordered: bool = True) -> tuple[CanonicalRecord, FieldSpec, FieldLabel]:
    spec = FieldSpec(name="items", type=FieldType.LIST, items="text", ordered=ordered)
    spans = []
    cursor = 0
    for value in values:
        start = document.index(value, cursor)
        spans.append(SourceSpan(start=start, end=start + len(value), text=value))
        cursor = start + len(value)
    label = FieldLabel(value=values, status=ValueStatus.PRESENT, evidence_spans=spans)
    record = CanonicalRecord(
        record_id="row-1",
        document_id="doc-1",
        source_dataset="test/unit",
        source_record_id="source-1",
        source_revision="1",
        source_license="MIT",
        source_split="dev",
        document_text=document,
        language="en",
        schema_family="unit",
        split_group_id="family-1",
        fields={"items": spec},
        original_labels={"items": label},
    )
    return record, spec, label


def test_flash_list_surface_alignment_emits_distinct_occurrence_citations() -> None:
    record, spec, label = _record("key; key", ["key", "key"])
    pred = {"value": ["key", "key"], "state": "present", "spans": [], "valid": True}

    attach_member_evidence(record, spec, pred)
    row = score_field_prediction(record, "items", spec, label, pred)
    summary = summarize_scored_rows([row])

    contract = pred["member_evidence_contract"]
    assert pred["member_evidence_status"] == "surface_aligned_unverified"
    assert len({m["support"]["citation"]["occurrence_id"] for m in contract["members"]}) == 2
    assert pred["spans"] == [(0, 3), (5, 8)]
    assert row["legacy_flat_offset_coverage"] is True
    assert row["member_evidence_score"]["support_complete"] is True
    assert summary["member_evidence"]["joint_correct_and_complete_rate_all_list_fields"] == 1.0


def test_duplicate_surface_with_extra_occurrence_remains_unresolved() -> None:
    contract, status = build_predicted_member_contract(
        "row-2", "Key appears, then Key again.", ["Key"], ordered=True
    )

    assert contract is None
    assert status == "ambiguous_occurrence"


def test_ordered_lists_require_unique_source_order_alignment() -> None:
    contract, status = build_predicted_member_contract(
        "row-3", "Red and blue.", ["blue", "Red"], ordered=True
    )

    assert contract is None
    assert status == "no_ordered_alignment"
