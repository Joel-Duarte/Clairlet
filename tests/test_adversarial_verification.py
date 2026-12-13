"""Adversarial mutation tests for deterministic structural vs semantic verification."""

from clairlet.generators import DEFAULT_REGISTRY, GeneratorConfig
from clairlet.schemas import (
    FieldLabel,
    SourceSpan,
    ValueStatus,
    VerificationTier,
)
from clairlet.verification import values_match, verify_record


def test_adversarial_mutations_detection_matrix() -> None:
    """Test all 8 adversarial mutations against verify_record and solver ground truth."""
    inv_gen = DEFAULT_REGISTRY.get("invoices_and_pos")
    base_inv = inv_gen.generate_one(GeneratorConfig(seed=4200, language="en"))

    # 1. Incorrect answer with no span -> structurally valid, caught by solver comparison
    m1 = base_inv.model_copy(deep=True)
    m1.verified_labels["grand_total"].value = 999999.99
    assert verify_record(m1).structural_valid is True
    assert not values_match(
        base_inv.fields["grand_total"],
        base_inv.verified_labels["grand_total"],
        m1.verified_labels["grand_total"].value,
        ValueStatus.PRESENT,
    )

    # 2. Wrong-but-valid source span (span points to real substring in doc_text, yet differs from value)
    m2 = base_inv.model_copy(deep=True)
    orig_span = m2.verified_labels["vendor_name"].evidence_spans[0]
    m2.verified_labels["vendor_name"].value = "Completely Different Vendor"
    m2.verified_labels["vendor_name"].evidence_spans = [
        SourceSpan(start=orig_span.start, end=orig_span.end, text=orig_span.text)
    ]
    r2 = verify_record(m2)
    assert r2.structural_valid is True
    assert r2.semantic_valid is False
    assert "span_value_mismatch" in r2.field_errors["vendor_name"]

    # 3. Wrong current value when older/superseded value appears in document
    # Difficulty=HARD includes superseded invoice number in document_text
    from clairlet.schemas import Difficulty
    hard_inv = inv_gen.generate_one(GeneratorConfig(seed=4202, difficulty=Difficulty.HARD, language="en"))
    assert "Supersedes voided draft:" in hard_inv.document_text
    assert not values_match(
        hard_inv.fields["invoice_number"],
        hard_inv.verified_labels["invoice_number"],
        "INV-VOIDED-OLD",
        ValueStatus.PRESENT,
    )

    # 4. Incorrect unit / currency
    m4 = base_inv.model_copy(deep=True)
    m4.verified_labels["grand_total"].unit = "JPY"
    r4 = verify_record(m4)
    assert r4.semantic_valid is False
    assert any("unit_mismatch" in e for e in r4.field_errors["grand_total"])

    # 5. Missing list element when spans cover full list
    m5 = base_inv.model_copy(deep=True)
    if len(m5.verified_labels["item_names"].value) >= 2:
        m5.verified_labels["item_names"].value = m5.verified_labels["item_names"].value[:-1]
        assert not values_match(
            base_inv.fields["item_names"],
            base_inv.verified_labels["item_names"],
            m5.verified_labels["item_names"].value,
            ValueStatus.PRESENT,
        )

    # 6. False vs missing/null confusion
    m6 = base_inv.model_copy(deep=True)
    m6.verified_labels["is_paid"].status = ValueStatus.MISSING
    # status=MISSING with non-null False value must be rejected!
    r6 = verify_record(m6)
    assert not r6.is_valid
    assert "null_status_has_non_null_value" in r6.field_errors["is_paid"]
    # And False != None in values_match
    assert not values_match(
        base_inv.fields["is_paid"],
        FieldLabel(value=None, status=ValueStatus.MISSING),
        False,
        ValueStatus.PRESENT,
    )

    # 7. Date arithmetic error (travel duration)
    travel_gen = DEFAULT_REGISTRY.get("travel_reservations")
    tr = travel_gen.generate_one(GeneratorConfig(seed=4201, language="en"))
    assert not values_match(
        tr.fields["trip_duration_days"],
        tr.verified_labels["trip_duration_days"],
        int(tr.verified_labels["trip_duration_days"].value) + 3,
        ValueStatus.PRESENT,
    )

    # 8. Ambiguous field instruction warning
    m8 = base_inv.model_copy(deep=True)
    m8.fields["grand_total"].instructions = ""
    r8 = verify_record(m8)
    assert "grand_total" in r8.semantic_warnings
    assert any("ambiguous_field_instruction" in w for w in r8.semantic_warnings["grand_total"])
    assert r8.field_tiers["grand_total"] == VerificationTier.GOLD
