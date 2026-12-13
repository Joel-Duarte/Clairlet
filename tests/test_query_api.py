from __future__ import annotations

import pytest

from clairlet.runtime.query import FlashQueryAdapter, QueryContractError, QueryRequest, run_query
from clairlet.schemas.canonical import CanonicalRecord


class StubEngine:
    supported_field_types = frozenset({"text", "number", "boolean", "enum", "object", "list"})

    def extract(self, record: CanonicalRecord, **options):
        assert options == {}
        assert record.document_text == "Invoice AC-17 totals EUR 42.50; status pending."
        return {
            "fields": {
                "q_91": {
                    "value": None,
                    "state": "missing",
                    "valid": True,
                    "confidence": 0.81,
                    "p_null": 0.81,
                    "spans": [],
                },
                "bucket": {
                    "value": "pending",
                    "state": "present",
                    "valid": True,
                    "confidence": 0.93,
                    "spans": [[39, 46]],
                },
            }
        }


def test_query_api_accepts_arbitrary_names_typed_specs_and_preserves_metadata():
    response = run_query(
        StubEngine(),
        QueryRequest(
            state="Invoice AC-17 totals EUR 42.50; status pending.",
            fields={
                "q_91": {
                    "type": "boolean",
                    "instructions": "Is the invoice overdue? Return unknown when no due date is given.",
                    "nullable": True,
                },
                "bucket": {"type": "enum", "instructions": "Invoice status", "enum": ["pending", "paid"]},
            },
        ),
    )
    assert response["answers"]["q_91"]["value"] is None
    assert response["answers"]["q_91"]["status"] == "unknown"
    assert response["answers"]["q_91"]["status_detail"] == "missing"
    assert response["answers"]["bucket"]["evidence"] == [
        {"source": "state", "start": 39, "end": 46, "text": "pending"}
    ]


def test_query_api_rejects_unsupported_and_malformed_nested_contracts():
    engine = StubEngine()
    with pytest.raises(QueryContractError, match="unsupported type 'duration'"):
        run_query(engine, QueryRequest(state="x", fields={"period": {"type": "duration"}}))
    with pytest.raises(QueryContractError, match="requires a properties schema"):
        run_query(engine, QueryRequest(state="x", fields={"details": {"type": "object"}}))
    with pytest.raises(QueryContractError, match="requires an item schema"):
        run_query(engine, QueryRequest(state="x", fields={"lines": {"type": "list"}}))


def test_boolean_unknown_requires_nullable_and_enum_requires_choices():
    engine = StubEngine()
    with pytest.raises(QueryContractError, match="must be nullable"):
        run_query(engine, QueryRequest(state="x", fields={"flag": {"type": "boolean", "nullable": False}}))
    with pytest.raises(QueryContractError, match="non-empty enum"):
        run_query(engine, QueryRequest(state="x", fields={"state": {"type": "enum"}}))


def test_flash_adapter_does_not_advertise_unimplemented_field_types():
    default = FlashQueryAdapter(object())
    assert default.supported_field_types == frozenset({"text", "number", "date", "boolean", "enum", "object", "list", "time", "duration"})
    no_duration = FlashQueryAdapter(object(), duration_route="unsupported")
    assert "time" not in no_duration.supported_field_types
    assert "duration" not in no_duration.supported_field_types
    assert not {"datetime", "compute", "estimate", "forecast"} & default.supported_field_types


def test_query_api_rejects_unimplemented_semantic_flags_and_item_schema_keywords():
    engine = StubEngine()
    with pytest.raises(QueryContractError, match="does not implement"):
        run_query(engine, QueryRequest(state="x", fields={"receipt": {"type": "text", "source_only": True}}))
    with pytest.raises(QueryContractError, match="unsupported constraint keys"):
        run_query(engine, QueryRequest(state="x", fields={"amount": {"type": "number", "constraints": {"custom": True}}}))
    with pytest.raises(QueryContractError, match="unsupported item schema type"):
        run_query(engine, QueryRequest(state="x", fields={"rows": {"type": "list", "items": {"type": "text"}}}))


def test_query_api_accepts_nested_objects_lists_and_units():
    class NestedEngine(StubEngine):
        def extract(self, record, **options):
            return {
                "fields": {
                    "nested": {"value": {"amount": 42.5}, "state": "present", "valid": True, "spans": []},
                    "lines": {"value": [{"sku": "A1"}], "state": "present", "valid": True, "spans": []},
                    "price": {"value": 42.5, "state": "present", "valid": True, "spans": []},
                }
            }

    nested = run_query(
        NestedEngine(),
        QueryRequest(
            state="x",
            fields={
                "nested": {
                    "type": "object",
                    "properties": {"amount": {"type": "number", "unit": "EUR", "decimals": 2}},
                },
                "lines": {"type": "list", "items": {"type": "object", "properties": {"sku": {"type": "string"}}}},
                "price": {"type": "number", "unit": "EUR", "decimals": 2},
            },
        ),
    )
    assert nested["answers"]["nested"]["value"] == {"amount": 42.5}
    assert nested["answers"]["lines"]["value"] == [{"sku": "A1"}]
    assert nested["answers"]["price"]["unit"] == "EUR"


def test_query_api_accepts_nullable_json_schema_item_type_unions():
    class NullableItemEngine:
        supported_field_types = frozenset({"list"})

        def extract(self, record, **options):
            return {"fields": {"lines": {"value": [{"memo": None}], "state": "present", "valid": True}}}

    result = run_query(
        NullableItemEngine(),
        QueryRequest(
            state="Invoice AC-17 has no line memo.",
            fields={
                "lines": {
                    "type": "list",
                    "items": {
                        "type": "object",
                        "properties": {"memo": {"type": ["string", "null"]}},
                    },
                }
            },
        ),
    )
    assert result["answers"]["lines"]["value"] == [{"memo": None}]


def test_query_api_rejects_ambiguous_item_type_unions():
    engine = StubEngine()
    with pytest.raises(QueryContractError, match="unsupported union item schema type"):
        run_query(
            engine,
            QueryRequest(
                state="x",
                fields={"rows": {"type": "list", "items": {"type": ["string", "number"]}}},
            ),
        )


def test_query_api_runs_explicit_calendar_computation_on_typed_extractions():
    class DateEngine:
        supported_field_types = frozenset({"date", "number"})

        def extract(self, record, **options):
            assert list(record.fields) == ["issued", "net_days"]
            assert record.document_text.startswith("Issued")
            return {
                "fields": {
                    "issued": {
                        "value": "2026-07-02",
                        "state": "present",
                        "valid": True,
                        "spans": [[7, 17]],
                    },
                    "net_days": {
                        "value": 45,
                        "state": "present",
                        "valid": True,
                        "spans": [[37, 39]],
                    },
                },
                "latency_ms": 4.0,
                "prefill_tokens": 30,
                "generated_tokens": 3,
            }

    result = run_query(
        DateEngine(),
        QueryRequest(
            state="Issued 2026-07-02; payment is due in 45 calendar days.",
            fields={
                "issued": {"type": "date", "instructions": "Extract the issue date."},
                "net_days": {"type": "number", "instructions": "Extract the calendar day count."},
                "due_date": {
                    "type": "compute",
                    "result_type": "date",
                    "instructions": "Calculate the due date from the extracted values.",
                    "program": {
                        "version": "1.0.0",
                        "expr": {
                            "op": "date_add_days",
                            "args": [{"ref": "issued"}, {"ref": "net_days"}],
                        },
                    },
                },
            },
        ),
    )
    due = result["answers"]["due_date"]
    assert due["value"] == "2026-08-16"
    assert due["type"] == "date"
    assert due["status"] == "present"
    assert due["valid"] is True
    assert due["evidence"] == [
        {"source": "state", "start": 7, "end": 17, "text": "2026-07-02"},
        {"source": "state", "start": 37, "end": 39, "text": "45"},
    ]
    assert due["provenance"][-1] == {"op": "date_add_days"}
    assert result["usage"]["latency_ms"] >= 4.0
    assert result["usage"]["processed_prompt_tokens"] == 30


def test_query_api_supports_compute_only_literal_program_without_model_call():
    class NeverCallEngine:
        supported_field_types = frozenset({"number"})

        def extract(self, record, **options):
            raise AssertionError("literal-only computation must not invoke the model")

    result = run_query(
        NeverCallEngine(),
        QueryRequest(
            state="caller supplied exact operands",
            fields={
                "total": {
                    "type": "compute",
                    "result_type": "number",
                    "unit": "EUR",
                    "program": {
                        "version": "1.0.0",
                        "expr": {
                            "op": "round",
                            "args": [
                                {
                                    "op": "mul",
                                    "args": [
                                            {
                                                "op": "mul",
                                                "args": [
                                                    {
                                                        "op": "mul",
                                                        "args": [
                                                            {"value": 12},
                                                            {"value": "24.50", "type": "number", "unit": "EUR"},
                                                        ],
                                                    },
                                                    {"value": "0.90"},
                                                ],
                                            },
                                            {"value": "1.23"},
                                    ],
                                },
                                {"value": 2},
                            ],
                        },
                    },
                }
            },
        ),
    )
    total = result["answers"]["total"]
    assert total["value"] == "325.46"
    assert total["unit"] == "EUR"
    assert total["valid"] is True
    assert result["usage"]["processed_prompt_tokens"] is None


def test_query_api_rejects_unqualified_automatic_compute_plan_requests():
    with pytest.raises(QueryContractError, match="automatic plan inference is experimental"):
        run_query(
            StubEngine(),
            QueryRequest(
                state="Issue date 2026-07-02; due in 45 days.",
                fields={"due": {"type": "compute", "result_type": "date", "instructions": "Calculate due date."}},
            ),
        )


def test_query_api_validates_compute_result_type_and_direct_dependencies():
    engine = StubEngine()
    with pytest.raises(QueryContractError, match="not direct extraction inputs"):
        run_query(
            engine,
            QueryRequest(
                state="x",
                fields={
                    "total": {
                        "type": "compute",
                        "result_type": "number",
                        "program": {
                            "version": "1.0.0",
                            "expr": {"op": "add", "args": [{"ref": "missing"}, {"value": 1}]},
                        },
                    }
                },
            ),
        )
