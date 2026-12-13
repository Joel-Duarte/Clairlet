"""Unit tests for Phase 13 deterministic explicit-pattern list and scoped duration routes."""

from __future__ import annotations

import re

import pytest

from clairlet.preparation.system1_candidates import select_explicit_date_for_field
from clairlet.runtime.duration_extractor import (
    ISO_DURATION_PATTERN,
    derive_duration_from_timestamps,
    durations_equal,
    extract_duration_candidates,
    extract_duration_finite_candidates,
    extract_scoped_duration,
    normalize_surface_duration_for_spec,
    parse_iso8601_duration,
)
from clairlet.runtime.flash import (
    build_field_json_schema,
    match_flash_prediction,
    resolve_slot_token_cap,
)
from clairlet.runtime.list_extractor import (
    UnsafeRegexError,
    extract_explicit_pattern_list,
    is_exhaustive_explicit_pattern_list,
    validate_safe_regex_pattern,
)
from clairlet.runtime.time_extractor import (
    extract_time_candidates,
    normalize_time_value,
    select_time_candidate,
)
from clairlet.schemas.canonical import (
    CanonicalRecord,
    FieldLabel,
    FieldSpec,
    FieldType,
    SplitName,
    ValueStatus,
)

VALID_ISO_DURATIONS = (
    "PT0S",
    "P14D",
    "P3W",
    "P6M",
    "P1Y6M",
    "P3Y6M4DT12H30M5S",
    "PT2H30M",
    "PT45M",
    "PT15S",
    "P1.5D",
    "PT0.25S",
)
INVALID_ISO_DURATIONS = ("P", "PT", "P1YT", "P-5D", "", "P1W2D", "PT2S3H")


def test_iso_duration_pattern_matches_valid_and_rejects_empty_or_malformed_durations() -> None:
    for value in VALID_ISO_DURATIONS:
        assert re.fullmatch(ISO_DURATION_PATTERN, value), value
    for value in INVALID_ISO_DURATIONS:
        assert not re.fullmatch(ISO_DURATION_PATTERN, value), value


def test_iso_duration_pattern_compiles_in_xgrammar_without_lookahead_warning(
    capfd: pytest.CaptureFixture[str],
) -> None:
    xgr = pytest.importorskip("xgrammar")
    capfd.readouterr()
    grammar = xgr.Grammar.from_regex(ISO_DURATION_PATTERN)
    tokenizer_info = xgr.TokenizerInfo(list("PYMWDTHS0123456789.-"))
    compiled = xgr.GrammarCompiler(tokenizer_info).compile_grammar(grammar)
    for value in VALID_ISO_DURATIONS:
        matcher = xgr.GrammarMatcher(compiled)
        assert matcher.accept_string(value) and matcher.is_completed(), value
    for value in INVALID_ISO_DURATIONS:
        matcher = xgr.GrammarMatcher(compiled)
        assert not (matcher.accept_string(value) and matcher.is_completed()), value
    assert "Lookahead assertion is not supported" not in capfd.readouterr().err


def test_strict_duration_schema_distinguishes_empty_string_from_null() -> None:
    spec = FieldSpec(name="duration", type=FieldType.DURATION, nullable=True)
    schema = build_field_json_schema(spec, allow_duration=True, strict_duration_iso=True)
    assert normalize_surface_duration_for_spec("", spec) == ("missing", None)
    assert not re.fullmatch(schema["pattern"], "")
    assert schema["type"] == ["string", "null"]


def _rec(text: str, fields: dict[str, FieldSpec]) -> CanonicalRecord:
    return CanonicalRecord(
        record_id="unit_typed_1",
        document_id="unit_typed_doc_1",
        source_dataset="clairlet/unit",
        source_record_id="1",
        source_revision="v1",
        source_license="Apache-2.0",
        document_text=text,
        schema_family="unit_family",
        fields=fields,
        split=SplitName.VALIDATION,
    )


# ---------------------------------------------------------------------------
# Explicit-Pattern List Route Tests
# ---------------------------------------------------------------------------


def test_regex_safety_guardrails_reject_redos_and_backreferences() -> None:
    validate_safe_regex_pattern(r"CVE-[0-9]{4}-[0-9]{4,5}")
    validate_safe_regex_pattern(r"v[0-9]+\.[0-9]+\.[0-9]+")

    with pytest.raises(UnsafeRegexError, match="Nested quantifier"):
        validate_safe_regex_pattern(r"([a-z]+)+")
    with pytest.raises(UnsafeRegexError, match="Nested quantifier"):
        validate_safe_regex_pattern(r"(a+)*b")
    with pytest.raises(UnsafeRegexError, match="Backreferences"):
        validate_safe_regex_pattern(r"([A-Z]+)-\1")
    with pytest.raises(UnsafeRegexError, match="exceeds safety limit"):
        validate_safe_regex_pattern("a" * 300)


def test_explicit_pattern_list_version_boundaries_duplicates_unicode_and_offsets() -> None:
    spec = FieldSpec(
        name="versions",
        type=FieldType.LIST,
        items="text",
        constraints={
            "explicit_pattern_list": {
                "version": "1.0",
                "exhaustive": True,
                "pattern": r"v[0-9]+\.[0-9]+\.[0-9]+",
                "case_sensitive": True,
                "boundary": "unicode_word",
                "forbid_following": r"\.[0-9]",
                "deduplicate": False,
                "ordered": True,
                "empty_behavior": "null",
            }
        },
    )
    doc = "Upgraded (v1.2.3) -> «v1.2.4» and v1.2.3; skip v1.2.4.9, V1.2.3, and üv1.2.5."
    rec = _rec(doc, {"versions": spec})
    out = extract_explicit_pattern_list(rec, spec)
    assert out is not None
    assert out["state"] == "present"
    assert out["value"] == ["v1.2.3", "v1.2.4", "v1.2.3"]
    assert [doc[a:b] for a, b in out["spans"]] == ["v1.2.3", "v1.2.4", "v1.2.3"]


def test_explicit_pattern_list_scoped_table_unordered_dedup_and_empty_behavior() -> None:
    spec = FieldSpec(
        name="active_ids",
        type=FieldType.LIST,
        items="text",
        ordered=False,
        constraints={
            "explicit_pattern_list": {
                "version": "1.0",
                "exhaustive": True,
                "pattern": r"SIG-[0-9]{3}[A-Z]",
                "case_sensitive": True,
                "boundary": "unicode_word",
                "scope": {
                    "type": "table_column",
                    "header": "SignalID",
                    "filter_column": "State",
                    "filter_equals": "ACTIVE",
                },
                "deduplicate": True,
                "ordered": False,
                "empty_behavior": "empty_list",
            }
        },
    )
    doc = (
        "| SignalID | State | Notes |\n"
        "| SIG-101A | ACTIVE | Ref SIG-999Z |\n"
        "| SIG-102B | FAULT | Broken |\n"
        "| SIG-101A | ACTIVE | Repeat |\n"
        "| SIG-103C | ACTIVE | OK |\n"
    )
    rec = _rec(doc, {"active_ids": spec})
    out = extract_explicit_pattern_list(rec, spec)
    assert out is not None
    assert out["value"] == ["SIG-101A", "SIG-103C"]
    assert [doc[a:b] for a, b in out["spans"]] == ["SIG-101A", "SIG-103C"]

    # Zero matching ACTIVE rows -> explicit empty list (NOT null)
    doc_empty = "| SignalID | State | Notes |\n| SIG-102B | FAULT | Broken |\n"
    out_empty = extract_explicit_pattern_list(_rec(doc_empty, {"active_ids": spec}), spec)
    assert out_empty is not None
    assert out_empty["state"] == "present"
    assert out_empty["value"] == []


def test_semantic_list_without_exhaustive_contract_is_not_routed_deterministically() -> None:
    semantic_spec = FieldSpec(
        name="affected_components",
        type=FieldType.LIST,
        items="text",
        instructions="List vulnerable services.",
    )
    assert not is_exhaustive_explicit_pattern_list(semantic_spec)
    assert extract_explicit_pattern_list(_rec("Auth Gateway is vulnerable.", {"affected_components": semantic_spec}), semantic_spec) is None

    # Non-exhaustive pattern hint also must NOT route deterministically
    non_exhaustive = FieldSpec(
        name="refs",
        type=FieldType.LIST,
        items="text",
        constraints={"explicit_pattern_list": {"exhaustive": False, "pattern": r"REF-\d+"}},
    )
    assert not is_exhaustive_explicit_pattern_list(non_exhaustive)
    assert extract_explicit_pattern_list(_rec("REF-123", {"refs": non_exhaustive}), non_exhaustive) is None


# ---------------------------------------------------------------------------
# Scoped Duration Route, Normalizer & Comparator Tests
# ---------------------------------------------------------------------------


def test_duration_calendar_vs_elapsed_distinction_and_comparator() -> None:
    iso_spec = FieldSpec(
        name="term",
        type=FieldType.DURATION,
        constraints={"duration_contract": {"version": "1.0", "representation": "iso8601"}},
    )
    # Exact elapsed equivalence
    assert durations_equal(iso_spec, "PT90M", "PT1H30M")
    assert durations_equal(iso_spec, "PT1.5H", "PT5400S")
    assert durations_equal(iso_spec, "P2W", "P14D")
    assert durations_equal(iso_spec, "PT0S", "P0D")

    # Strict calendar vs elapsed distinction (P1M = 1 month != PT1M = 1 minute; P1M != P30D!)
    assert not durations_equal(iso_spec, "P1M", "PT1M")
    assert not durations_equal(iso_spec, "P1M", "P30D")
    assert not durations_equal(iso_spec, "P1Y", "P365D")
    assert parse_iso8601_duration("P") is None
    assert parse_iso8601_duration("PT") is None


def test_duration_multilingual_decimal_commas_floor_rounding_and_calendar_ambiguity() -> None:
    # Exact decimal comma multilingual hours -> ISO 8601
    iso_spec = FieldSpec(
        name="infusion",
        type=FieldType.DURATION,
        constraints={
            "duration_contract": {
                "version": "1.0",
                "representation": "iso8601",
                "exhaustive": True,
                "scope": {"type": "line_prefix", "prefixes": ["Durata:"]},
            }
        },
    )
    rec = _rec("Durata: 2,5 ore.\nWashout: 14 giorni.", {"infusion": iso_spec})
    out = extract_scoped_duration(rec, iso_spec)
    assert out is not None and out["state"] == "present" and out["value"] == "PT2.5H"

    # Integer days with explicit floor rounding: 54 hours -> 2 days
    floor_days = FieldSpec(
        name="open_days",
        type=FieldType.DURATION,
        unit="days",
        integer=True,
        constraints={
            "duration_contract": {
                "version": "1.0",
                "representation": "numeric",
                "unit": "days",
                "integer": True,
                "rounding": "floor",
                "exhaustive": True,
                "scope": {"type": "line_prefix", "prefixes": ["Spillway:"]},
            }
        },
    )
    out_floor = extract_scoped_duration(_rec("Spillway: 54 hours.", {"open_days": floor_days}), floor_days)
    assert out_floor is not None and out_floor["state"] == "present" and out_floor["value"] == 2

    # Calendar month requested as integer days WITHOUT anchor -> MUST return ambiguous (never 30!)
    out_ambig = extract_scoped_duration(_rec("Spillway: 1 month.", {"open_days": floor_days}), floor_days)
    assert out_ambig is not None and out_ambig["state"] == "ambiguous" and out_ambig["value"] is None

    # Approximate range -> ambiguous
    out_approx = extract_scoped_duration(
        _rec("Durata: approximately 30 to 60 minutes.", {"infusion": iso_spec}), iso_spec
    )
    assert out_approx is not None and out_approx["state"] == "ambiguous"


def test_derived_timestamp_duration_handles_dst_and_rejects_invalid_operands() -> None:
    spec = FieldSpec(
        name="outage",
        type=FieldType.DURATION,
        constraints={
            "duration_contract": {
                "version": "1.0",
                "representation": "iso8601",
                "exhaustive": True,
                "derived_interval": {
                    "start_label": "Start:",
                    "end_label": "End:",
                    "convention": "elapsed_instants",
                },
            }
        },
    )
    # US Spring-forward DST (2026-03-08 02:00 jumps to 03:00): 01:30 -> 04:30 = 2 hours elapsed!
    spring = "Start: 2026-03-08T01:30:00 America/New_York\nEnd: 2026-03-08T04:30:00 America/New_York"
    res_spring = derive_duration_from_timestamps(spring, spec, spec.constraints["duration_contract"]["derived_interval"])
    assert res_spring["state"] == "present" and res_spring["value"] == "PT2H"

    # US Fall-back DST (2026-11-01): 00:30 EDT -> 02:30 EST = 3 hours elapsed!
    fall = "Start: 2026-11-01T00:30:00 America/New_York\nEnd: 2026-11-01T02:30:00 America/New_York"
    res_fall = derive_duration_from_timestamps(fall, spec, spec.constraints["duration_contract"]["derived_interval"])
    assert res_fall["state"] == "present" and res_fall["value"] == "PT3H"

    # End before start -> ambiguous
    neg = "Start: 2026-07-01T12:00:00Z\nEnd: 2026-07-01T11:30:00Z"
    res_neg = derive_duration_from_timestamps(neg, spec, spec.constraints["duration_contract"]["derived_interval"])
    assert res_neg["state"] == "ambiguous" and res_neg["reason"] == "end_before_start"

    # Missing timezone on one operand -> ambiguous
    no_tz = "Start: 2026-09-14T22:00:00\nEnd: 2026-09-15T01:00:00 America/Chicago"
    res_notz = derive_duration_from_timestamps(no_tz, spec, spec.constraints["duration_contract"]["derived_interval"])
    assert res_notz["state"] == "ambiguous" and res_notz["reason"] == "missing_timezone_operand"


def test_duration_surface_normalization_schema_and_finite_candidates() -> None:
    spec = FieldSpec(
        name="window",
        type=FieldType.DURATION,
        constraints={"duration_contract": {"version": "1.0", "representation": "iso8601"}},
    )
    assert normalize_surface_duration_for_spec("in three weeks", spec) == ("present", "P3W")
    assert normalize_surface_duration_for_spec("2 hours and 15 minutes", spec) == ("present", "PT2H15M")
    assert normalize_surface_duration_for_spec("0 seconds", spec) == ("present", "PT0S")
    assert normalize_surface_duration_for_spec("5 business days", spec) == ("unsupported", None)

    cands = extract_duration_candidates("Arrives in 3 weeks; turnaround 18 hours; 2 hours and 15 minutes.")
    assert [c.duration.to_iso8601() for c in cands] == ["P3W", "PT18H", "PT2H15M"]

    finite_cands = extract_duration_finite_candidates(
        _rec("Arrives in 3 weeks; turnaround 18 hours.", {"window": spec}), spec
    )
    assert finite_cands == ["P3W", "PT18H", None]

    # Schema compilation with allow_duration + strict_duration_iso
    schema_iso = build_field_json_schema(spec, allow_duration=True, strict_duration_iso=True)
    assert "pattern" in schema_iso and schema_iso["type"] == ["string", "null"]

    # Ambiguous prediction matches AMBIGUOUS gold label strictly (and does not match MISSING!)
    assert match_flash_prediction(spec, FieldLabel(value=None, status=ValueStatus.AMBIGUOUS), {"state": "ambiguous", "value": None})
    assert not match_flash_prediction(spec, FieldLabel(value=None, status=ValueStatus.MISSING), {"state": "ambiguous", "value": None})

    # Bounded schema-dependent list cap policy (never depends on gold)
    obj_list = FieldSpec(
        name="parts",
        type=FieldType.LIST,
        items={"type": "object", "properties": {"a": {"type": "string"}}},
    )
    assert resolve_slot_token_cap(obj_list, list_cap_policy="fixed") == 104
    assert resolve_slot_token_cap(obj_list, list_cap_policy="schema_bounded") == 256


def test_typed_time_normalization_and_scoped_selection() -> None:
    text = "Departure: 7:05 PM EDT; arrival at 21:40:08.125+05:30."
    candidates = extract_time_candidates(text)
    assert [candidate.value for candidate in candidates] == ["19:05", "21:40:08.125+05:30"]
    assert text[candidates[0].start : candidates[0].end] == "7:05 PM"
    dotted_date_times = extract_time_candidates("Departure: 11.11.2026 at 06:30")
    assert [candidate.value for candidate in dotted_date_times] == ["06:30"]
    assert normalize_time_value("12:00 noon") == ("present", "12:00")
    assert normalize_time_value("midnight") == ("present", "00:00")
    assert normalize_time_value("08:15:00.500") == ("present", "08:15:00.5")
    assert normalize_time_value("11:30 p.m.") == ("present", "23:30")
    assert normalize_time_value("13:30 PM")[0] == "invalid"

    scoped = select_time_candidate(text, "departure_time")
    assert scoped is not None
    assert scoped["value"] == "19:05"
    assert scoped["state"] == "present"
    assert select_time_candidate(text, "time", timezone_required=True)["state"] == "ambiguous"

    assert select_time_candidate("Call at 09:30", "appointment_time") is not None
    assert select_time_candidate("Gate 12; boarding 09:30", "boarding_time")["value"] == "09:30"


def test_scoped_date_route_preserves_locale_ambiguity() -> None:
    clear = select_explicit_date_for_field(
        "PORT LOG\nDeparture: 18/06/2026 at 06:30\n",
        "departure_date",
        language="en",
    )
    assert clear is not None and clear.normalized_value == "2026-06-18"
    assert clear.surface == "18/06/2026"

    # Both interpretations are valid; the route refuses to choose a locale by guess.
    ambiguous = select_explicit_date_for_field(
        "COMMERCIAL LEASE\nCommencement: 09/06/2026\n",
        "commencement_date",
        language="en",
    )
    assert ambiguous is None
