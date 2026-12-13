"""Unit tests for Phase 8 per-field confidence alignment and paired bootstrap comparisons."""

from __future__ import annotations

import math

import pytest

from clairlet.research.p8_eval import compare_arms_paired_bootstrap, extract_field_token_confidences
from clairlet.schemas.canonical import (
    CanonicalRecord,
    FieldLabel,
    FieldSpec,
    FieldType,
    ValueStatus,
)


def test_extract_field_token_confidences_alignment_and_fallback():
    pieces = ['{"vendor": ', '"Acme', ' Corp"', ', "amount": ', "125", ".50", ', "flag": ', "true", "}"]
    joined = "".join(pieces)
    lps = [
        math.log(0.99),  # {"vendor":
        math.log(0.95),  # "Acme
        math.log(0.90),  #  Corp"
        math.log(0.98),  # , "amount":
        math.log(0.40),  # 125
        math.log(0.50),  # .50
        math.log(0.97),  # , "flag":
        math.log(0.85),  # true
        math.log(0.99),  # }
    ]
    out = extract_field_token_confidences(joined, pieces, lps, ["vendor", "amount", "flag", "missing_key"])

    assert out["vendor"]["conf_matched"] is True
    assert out["amount"]["conf_matched"] is True
    assert out["flag"]["conf_matched"] is True
    assert out["missing_key"]["conf_matched"] is False

    # High-confidence text vs low-confidence number
    assert out["vendor"]["field_mean_prob"] > 0.90
    assert abs(out["amount"]["field_min_prob"] - 0.40) < 1e-4
    assert out["amount"]["field_mean_prob"] < 0.50
    assert abs(out["flag"]["field_mean_prob"] - 0.85) < 1e-4
    # Fallback matches doc mean & doc min
    assert out["missing_key"]["field_mean_prob"] == out["vendor"]["doc_mean_prob"]
    assert out["missing_key"]["field_min_prob"] == out["vendor"]["doc_min_prob"]


def test_compare_arms_paired_bootstrap_by_slice():
    recs = []
    rows_a = []
    rows_b = []
    for i in range(10):
        src = "clairlet/p8-unseen-nl" if i < 5 else "clairlet/p8-counterfactual"
        rec = CanonicalRecord(
            record_id=f"r{i}",
            document_id=f"d{i}",
            source_dataset=src,
            source_record_id=f"r{i}",
            source_revision="v1",
            source_license="Apache-2.0",
            document_text="sample doc",
            fields={
                "name": FieldSpec(name="name", type=FieldType.TEXT),
                "total": FieldSpec(name="total", type=FieldType.NUMBER),
            },
            original_labels={
                "name": FieldLabel(value="Acme", status=ValueStatus.PRESENT),
                "total": FieldLabel(value=10.0, status=ValueStatus.PRESENT),
            },
        )
        recs.append(rec)
        for fn, ft in (("name", "text"), ("total", "number")):
            rows_a.append(
                {
                    "record_id": f"r{i}",
                    "document_id": f"d{i}",
                    "source_dataset": src,
                    "field_name": fn,
                    "field_type": ft,
                    "correct": True,
                }
            )
            rows_b.append(
                {
                    "record_id": f"r{i}",
                    "document_id": f"d{i}",
                    "source_dataset": src,
                    "field_name": fn,
                    "field_type": ft,
                    "correct": False if fn == "total" else True,
                }
            )

    comp = compare_arms_paired_bootstrap(recs, rows_a, rows_b, n_boot=400, seed=11)
    assert comp["overall"]["delta"] == 0.5
    assert comp["by_field_type"]["text"]["delta"] == 0.0
    assert comp["by_field_type"]["number"]["delta"] == 1.0
    assert comp["unseen_nl"]["documents"] == 5
    assert comp["counterfactual"]["documents"] == 5

    with pytest.raises(ValueError, match="mismatch"):
        compare_arms_paired_bootstrap(recs, rows_a, rows_b[:-1], n_boot=50)
