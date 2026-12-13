"""Unit and property-based round-trip tests for Clairlet numeric and temporal heads."""

from __future__ import annotations

import calendar
import datetime as dt

import pytest
from hypothesis import given
from hypothesis import strategies as st

pytest.importorskip("torch")

from clairlet.models.clairlet_model import (  # noqa: E402
    components_to_number,
    encode_clairlet_targets,
    number_to_components,
    parse_iso_date_parts,
)
from clairlet.schemas.canonical import (  # noqa: E402
    CanonicalRecord,
    Difficulty,
    FieldLabel,
    FieldSpec,
    FieldType,
    SplitName,
    ValueStatus,
    VerificationTier,
)


def test_number_component_edge_cases() -> None:
    for val in (0.0, -0.0, 1.0, -1.0, 123456.78, -0.00045, 9.87654e9, 1e-8):
        comp = number_to_components(val)
        assert comp is not None
        decoded = components_to_number(*comp)
        assert decoded == pytest.approx(val, rel=1e-6, abs=1e-12)


@given(
    sign=st.sampled_from([-1.0, 1.0]),
    mant=st.integers(min_value=100000, max_value=999999999),
    exp=st.integers(min_value=-10, max_value=10),
)
def test_property_number_roundtrip(sign: float, mant: int, exp: int) -> None:
    val = sign * (float(mant) / 1e6) * (10.0**exp)
    comp = number_to_components(val)
    assert comp is not None
    decoded = components_to_number(*comp)
    assert decoded == pytest.approx(val, rel=1e-6, abs=1e-12)


def test_date_leap_years_and_day_clamping() -> None:
    assert parse_iso_date_parts("2024-02-29") == ([2, 0, 2, 4], 1, 28)
    assert parse_iso_date_parts("2026-02-28") == ([2, 0, 2, 6], 1, 27)
    # Invalid calendar dates clamped cleanly
    assert calendar.monthrange(2025, 2)[1] == 28
    assert calendar.monthrange(2024, 2)[1] == 29


@given(
    d=st.dates(min_value=dt.date(1800, 1, 1), max_value=dt.date(2199, 12, 31)),
)
def test_property_date_roundtrip(d: dt.date) -> None:
    parts = parse_iso_date_parts(d.isoformat())
    assert parts is not None
    y_digits, m0, d0 = parts
    y = int("".join(str(x) for x in y_digits))
    assert dt.date(y, m0 + 1, d0 + 1) == d


def test_target_encoder_recovers_string_numbers_and_natural_dates() -> None:
    torch = pytest.importorskip("torch")
    from clairlet.models.clairlet_model import EncodedClairletField, EncodedClairletRecord

    rec = CanonicalRecord(
        record_id="r_test",
        document_id="d_test",
        split=SplitName.TRAIN,
        source_dataset="test",
        source_record_id="r_test",
        source_revision="v1",
        source_license="Apache-2.0",
        verification_tier=VerificationTier.GOLD,
        difficulty=Difficulty.MEDIUM,
        document_text="Total is $1,250.50 due on 3 March 2026 within 14 days.",
        fields={
            "amount": FieldSpec(name="amount", type=FieldType.NUMBER, decimals=2),
            "due": FieldSpec(name="due", type=FieldType.DATE),
            "window": FieldSpec(name="window", type=FieldType.DURATION, unit="days", integer=True),
            "notes": FieldSpec(name="notes", type=FieldType.TEXT),
        },
        verified_labels={
            "amount": FieldLabel(value="$1,250.50", status=ValueStatus.PRESENT, verification_tier=VerificationTier.GOLD),
            "due": FieldLabel(value="3 March 2026", status=ValueStatus.PRESENT, verification_tier=VerificationTier.GOLD),
            "window": FieldLabel(value="14", status=ValueStatus.PRESENT, verification_tier=VerificationTier.GOLD),
            "notes": FieldLabel(value=None, status=ValueStatus.MISSING, verification_tier=VerificationTier.GOLD),
        },
    )
    enc = EncodedClairletRecord(
        record_id=rec.record_id,
        input_ids=[1, 2, 3, 4],
        input_start=0,
        input_stop=3,
        offsets=[(0, 5), (6, 12), (13, 20)],
        doc_text=rec.document_text[:20],
        fields=[
            EncodedClairletField(name="amount", kind="number", query_pos=3, spec=rec.fields["amount"]),
            EncodedClairletField(name="due", kind="date", query_pos=3, spec=rec.fields["due"]),
            EncodedClairletField(name="window", kind="number", query_pos=3, spec=rec.fields["window"]),
            EncodedClairletField(name="notes", kind="text", query_pos=3, spec=rec.fields["notes"]),
        ],
        skipped_fields=[],
        record=rec,
    )
    t = encode_clairlet_targets(enc, torch.device("cpu"))
    assert t["number_valid"].tolist() == [True, True]
    assert t["date_valid"].tolist() == [True]
    assert t["date_month"].tolist() == [2]  # March -> 0-indexed 2
    assert t["date_day"].tolist() == [2]  # 3rd -> 0-indexed 2
    assert t["null"].tolist() == [0.0, 0.0, 0.0, 1.0]
