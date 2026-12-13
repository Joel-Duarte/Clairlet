"""Unit, support, and corruption-mutation tests for Clairlet Forge v2 generators."""

from __future__ import annotations

from clairlet.generators.v2 import V2_REGISTRY, generate_v2_batch
from clairlet.schemas.canonical import FieldType, ValueStatus
from clairlet.verification.verifiers import verify_record


def test_forge_v2_six_families_determinism_and_verification() -> None:
    assert len(V2_REGISTRY.names()) == 6
    b1 = generate_v2_batch(count=60, seed=55555)
    b2 = generate_v2_batch(count=60, seed=55555)
    assert len(b1) == 60
    assert [r.record_id for r in b1] == [r.record_id for r in b2]
    assert all(r.source_revision == "forge-2.0.0" for r in b1)

    for rec in b1:
        outcome = verify_record(rec)
        assert outcome.is_valid, f"{rec.record_id} failed verify_record: {outcome.field_errors}"
        assert outcome.structural_valid and outcome.semantic_valid


def test_forge_v2_mutation_corruptions_caught_by_verifier() -> None:
    """Intentionally corrupt answers across Forge v2 records and prove verifier detects corruption."""
    batch = generate_v2_batch(count=24, seed=77777)
    corrupted_caught = 0
    tested_cases = 0

    for rec in batch:
        for fname, spec in rec.fields.items():
            lbl = rec.verified_labels[fname]
            if lbl.status != ValueStatus.PRESENT:
                continue
            bad = rec.model_copy(deep=True)
            bad_lbl = bad.verified_labels[fname]
            if spec.type == FieldType.DATE:
                bad_lbl.value = "not-a-valid-date-99-99"
                tested_cases += 1
                if not verify_record(bad).is_valid:
                    corrupted_caught += 1
            elif spec.type in {FieldType.NUMBER, FieldType.COMPUTE, FieldType.DURATION}:
                bad_lbl.value = "corrupt_NaN_value"
                tested_cases += 1
                if not verify_record(bad).is_valid:
                    corrupted_caught += 1
            elif spec.type == FieldType.TEXT and bad_lbl.evidence_spans:
                bad_lbl.evidence_spans[0].start = 0
                bad_lbl.evidence_spans[0].end = 5
                bad_lbl.evidence_spans[0].text = "__CORRUPT__"
                tested_cases += 1
                if not verify_record(bad).is_valid:
                    corrupted_caught += 1
            elif spec.type == FieldType.BOOLEAN:
                bad_lbl.value = "maybe_corrupt"
                tested_cases += 1
                if not verify_record(bad).is_valid:
                    corrupted_caught += 1

    assert tested_cases >= 20
    assert corrupted_caught == tested_cases
