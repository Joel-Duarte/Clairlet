"""Tests for Clairlet Adaptive routing policies, per-type calibration, fallback, and null veto."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from clairlet.runtime.adaptive import (
    AdaptiveRoutingPolicy,
    CorrectnessPlattParams,
    RouteCalibration,
    coerce_batch_field_value,
    phase5_static_policy,
)
from clairlet.schemas.canonical import FieldSpec, FieldType, ValueStatus


def test_adaptive_policy_and_per_type_calibration() -> None:
    policy = AdaptiveRoutingPolicy()
    assert policy.primary_route("date") == "head"
    assert policy.primary_route("text") == "gen_batch"
    assert policy.primary_route("number") == "gen_batch"
    assert policy.primary_route("list") == "gen_batch"
    assert policy.primary_route("estimate") == "unsupported"
    assert policy.primary_route("forecast") == "unsupported"

    static = phase5_static_policy()
    assert static.primary_route("text") == "head"
    assert static.primary_route("boolean") == "gen_field"

    cal = RouteCalibration(
        null_threshold=0.5,
        null_temperature=1.4,
        per_type_null_threshold={"date": 0.42, "text": 0.58},
        per_type_null_temperature={"date": 1.1},
        correctness_calibrators={
            "clairlet_head:date": CorrectnessPlattParams(w_null_comp=1.2, w_signal=2.0, bias=-1.5, temperature=1.0),
        },
    )
    assert cal.threshold_for("date") == 0.42
    assert cal.threshold_for("number") == 0.5
    assert cal.temp_for("date") == 1.1
    assert cal.temp_for("text") == 1.4

    high_sig = cal.calibrate_correctness("clairlet_head:date", p_null=0.05, slot_signal=0.95, predicted_null=False)
    low_sig = cal.calibrate_correctness("clairlet_head:date", p_null=0.05, slot_signal=0.20, predicted_null=False)
    assert high_sig is not None and low_sig is not None
    assert high_sig > low_sig
    assert abs(high_sig - 0.95) > 0.01  # decoupled from naive 1 - p_null


def test_coerce_batch_field_value_all_types() -> None:
    assert coerce_batch_field_value(None, FieldSpec(name="a", type=FieldType.TEXT), None) == (None, ValueStatus.EXPLICIT_NULL)
    assert coerce_batch_field_value("25", FieldSpec(name="n", type=FieldType.NUMBER, integer=True), None) == (25, ValueStatus.PRESENT)
    assert coerce_batch_field_value("yes", FieldSpec(name="b", type=FieldType.BOOLEAN), None) == (True, ValueStatus.PRESENT)
    assert coerce_batch_field_value("2026-05-01", FieldSpec(name="d", type=FieldType.DATE), None) == ("2026-05-01", ValueStatus.PRESENT)
    assert coerce_batch_field_value("HIGH", FieldSpec(name="e", type=FieldType.ENUM, enum=["low", "high"]), None) == ("high", ValueStatus.PRESENT)
    assert coerce_batch_field_value(["x"], FieldSpec(name="l", type=FieldType.LIST, items="string"), None) == (["x"], ValueStatus.PRESENT)
    assert coerce_batch_field_value("bad", FieldSpec(name="o", type=FieldType.OBJECT), None) == (None, ValueStatus.FAILED_EXTRACTION)


def test_extractor_adaptive_fallback_and_null_veto_cpu(monkeypatch: Any) -> None:
    import pytest

    torch = pytest.importorskip("torch")
    from clairlet.runtime.extractor import Extractor

    class _DummyModel:
        tokenizer = None
        head = SimpleNamespace(parameters=lambda: iter([torch.zeros(1)]))

        def eval(self) -> None:
            return None

    ext = Extractor(
        _DummyModel(),  # type: ignore[arg-type]
        model_id="dummy",
        revision=None,
        calibration={"null_threshold": 0.5, "null_temperature": 1.0},
        routing_policy=AdaptiveRoutingPolicy(
            route_map={"date": "head", "number": "gen_batch", "text": "gen_batch", "list": "gen_batch"},
            fallback_map={"date": "gen_batch"},
            fallback_conf_threshold={"date": 0.65},
            null_veto_types=["text"],
        ),
    )

    monkeypatch.setattr(
        ext,
        "_run_head_route",
        lambda rec, fields, allow_compute_head, include_raw_signals: {
            fn: (
                {
                    "value": "2026-01-01",
                    "status": ValueStatus.PRESENT.value,
                    "p_null": 0.02,
                    "confidence": 0.40,
                    "route_used": "clairlet_head:date",
                }
                if sp.type == FieldType.DATE
                else {
                    "value": None,
                    "status": ValueStatus.EXPLICIT_NULL.value,
                    "p_null": 0.91,
                    "confidence": 0.91,
                    "route_used": "clairlet_head:text",
                }
            )
            for fn, sp in fields.items()
        },
    )
    monkeypatch.setattr(
        ext,
        "_run_gen_batch_route",
        lambda rec, fields, max_new_tokens, collect_scores: {
            fn: (
                {
                    "value": "2026-05-14",
                    "status": ValueStatus.PRESENT.value,
                    "p_null": None,
                    "confidence": 0.88,
                    "route_used": "gen_batch",
                }
                if sp.type == FieldType.DATE
                else {
                    "value": "Hallucinated Co",
                    "status": ValueStatus.PRESENT.value,
                    "p_null": None,
                    "confidence": 0.80,
                    "route_used": "gen_batch",
                }
                if sp.type == FieldType.TEXT
                else {
                    "value": 25.0,
                    "status": ValueStatus.PRESENT.value,
                    "p_null": None,
                    "confidence": 0.92,
                    "route_used": "gen_batch",
                }
            )
            for fn, sp in fields.items()
        },
    )

    out = ext.extract(
        state="Sample doc text",
        fields={
            "due_date": {"type": "date"},
            "vendor": {"type": "text"},
            "price": {"type": "number"},
            "forecast": {"type": "estimate"},
        },
    )
    assert out["due_date"]["fallback_invoked"] is True
    assert out["due_date"]["route_used"] == "clairlet_head:date->gen_batch"
    assert out["due_date"]["value"] == "2026-05-14"
    assert out["vendor"]["null_veto_applied"] is True
    assert out["vendor"]["status"] == ValueStatus.EXPLICIT_NULL.value
    assert out["vendor"]["value"] is None
    assert out["price"]["value"] == 25.0
    assert out["price"]["route_used"] == "gen_batch"
    assert out["forecast"]["status"] == ValueStatus.UNSUPPORTED.value


def test_native_specialists_and_selective_routing_cpu(monkeypatch: Any) -> None:
    import pytest

    torch = pytest.importorskip("torch")
    from clairlet.models.native_specialists import NativeSpecialistBundle, NativeSpecialistConfig
    from clairlet.runtime.extractor import Extractor

    bundle = NativeSpecialistBundle(NativeSpecialistConfig(hidden_size=1024, enable_null=True, enable_boolean=True))
    counts = bundle.param_count()
    assert counts["null"] == 3073
    assert counts["boolean"] == 5123
    assert counts["total"] == 8196
    x = torch.randn(2, 1024)
    assert bundle.forward_null(x).shape == (2,)
    assert bundle.forward_boolean(x).shape == (2, 3)

    # Backward-compatible policy deserialization (Phase 5/6 JSON omits selective flags)
    legacy = AdaptiveRoutingPolicy(route_map={"date": "gen_batch", "text": "gen_batch"})
    assert legacy.selective_null_prefilter is False
    assert legacy.selective_boolean_specialist is False

    class _DummyModel:
        tokenizer = None
        head = SimpleNamespace(parameters=lambda: iter([torch.zeros(1)]))

        def eval(self) -> None:
            return None

    policy = AdaptiveRoutingPolicy(
        route_map={
            "text": "gen_batch",
            "number": "gen_batch",
            "date": "gen_batch",
            "boolean": "gen_batch",
            "list": "gen_batch",
        },
        selective_null_prefilter=True,
        selective_null_accept_threshold=0.85,
        selective_boolean_specialist=True,
        selective_boolean_accept_threshold=0.85,
    )
    ext = Extractor(
        _DummyModel(),  # type: ignore[arg-type]
        model_id="dummy",
        revision=None,
        native_specialists=bundle,
        routing_policy=policy,
    )

    seen_gen_fields: list[list[str]] = []
    monkeypatch.setattr(
        ext,
        "_run_native_specialists",
        lambda rec, null_fields, bool_fields: {
            "missing_note": {"kind": "null", "p_null": 0.94, "confidence": 0.94},
            "present_amt": {"kind": "null", "p_null": 0.12, "confidence": 0.12},
            "is_paid": {
                "kind": "boolean",
                "value": True,
                "status": ValueStatus.PRESENT.value,
                "p_null": 0.01,
                "confidence": 0.96,
            },
            "is_urgent": {
                "kind": "boolean",
                "value": False,
                "status": ValueStatus.PRESENT.value,
                "p_null": 0.15,
                "confidence": 0.62,
            },
        },
    )

    def _mock_gen_batch(rec: Any, fields: dict[str, FieldSpec], max_new_tokens: int, collect_scores: bool) -> dict[str, Any]:
        seen_gen_fields.append(sorted(fields.keys()))
        return {
            fn: {
                "value": 42.0 if fn == "present_amt" else False,
                "status": ValueStatus.PRESENT.value,
                "route_used": "gen_batch",
                "confidence": 0.91,
                "p_null": None,
            }
            for fn in fields
        }

    monkeypatch.setattr(ext, "_run_gen_batch_route", _mock_gen_batch)
    out = ext.extract(
        state="Invoice for 42 USD marked paid.",
        fields={
            "missing_note": {"type": "text"},
            "present_amt": {"type": "number"},
            "is_paid": {"type": "boolean"},
            "is_urgent": {"type": "boolean"},
        },
    )
    assert out["missing_note"]["route_used"] == "native_null_specialist"
    assert out["missing_note"]["status"] == ValueStatus.EXPLICIT_NULL.value
    assert out["is_paid"]["route_used"] == "native_boolean_specialist"
    assert out["is_paid"]["value"] is True
    assert out["present_amt"]["route_used"] == "gen_batch"
    assert out["present_amt"]["p_null"] == 0.12
    assert out["is_urgent"]["route_used"] == "gen_batch"
    # Accepted high-confidence fields are excluded from gen_batch
    assert seen_gen_fields == [["is_urgent", "present_amt"]]

    # When ALL fields are resolved by native specialists, gen_batch must be skipped completely
    seen_gen_fields.clear()
    out_all_spec = ext.extract(
        state="Paid.",
        fields={"missing_note": {"type": "text"}, "is_paid": {"type": "boolean"}},
    )
    assert seen_gen_fields == []
    assert out_all_spec["missing_note"]["route_used"] == "native_null_specialist"
    assert out_all_spec["is_paid"]["route_used"] == "native_boolean_specialist"
