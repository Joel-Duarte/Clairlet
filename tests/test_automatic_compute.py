from __future__ import annotations

from clairlet.runtime.automatic_compute import run_automatic_compute_query


def test_automatic_compute_is_one_call_and_returns_grounded_date_result():
    state = "Issued 2026-07-02; payment is due in 45 calendar days."
    date_start = state.index("2026-07-02")
    days_start = state.index("45")

    class PlanEngine:
        supported_field_types = frozenset({"object", "enum", "text", "number", "date"})
        calls = 0

        def extract(self, record, **options):
            self.calls += 1
            assert len(record.fields) == 1
            key = next(iter(record.fields))
            return {
                "fields": {
                    key: {
                        "value": {
                            "mode": "compute",
                            "value": None,
                            "op": "date_add_days",
                            "operand1": "2026-07-02",
                            "operand2": "45",
                            "unit1": None,
                            "unit2": None,
                            "direct_start": None,
                            "direct_end": None,
                            "operand1_start": date_start,
                            "operand1_end": date_start + 10,
                            "operand2_start": days_start,
                            "operand2_end": days_start + 2,
                        },
                        "state": "present",
                        "valid": True,
                        "confidence": 0.9,
                    }
                },
                "latency_ms": 12,
                "prefill_tokens": 60,
                "generated_tokens": 17,
            }

    engine = PlanEngine()
    result = run_automatic_compute_query(
        engine,
        state=state,
        instructions="Calculate the due date from the issue date and stated payment period.",
        result_type="date",
    )
    assert engine.calls == 1
    assert result["answers"]["result"]["value"] == "2026-08-16"
    assert result["answers"]["result"]["evidence"][1]["text"] == "45"
    assert result["usage"]["model_invocations"] == 1
    assert result["usage"]["processed_prompt_tokens"] == 60
    assert result["usage"]["generated_tokens"] == 17


def test_automatic_compute_invalid_plan_fails_closed():
    state = "Subtotal EUR 24.50; tax EUR 3.00."
    tax_start = state.index("3.00")

    class InvalidEngine:
        supported_field_types = frozenset({"object", "enum", "text", "number"})

        def extract(self, record, **options):
            key = next(iter(record.fields))
            return {
                "fields": {
                    key: {
                        "value": {
                            "mode": "compute",
                            "op": "add",
                            "operand1": "24.50",
                            "operand2": "300",
                            "unit1": "EUR",
                            "unit2": "EUR",
                            "operand1_start": state.index("24.50"),
                            "operand1_end": state.index("24.50") + 5,
                            "operand2_start": tax_start,
                            "operand2_end": tax_start + 4,
                        },
                        "valid": True,
                    }
                }
            }

    result = run_automatic_compute_query(
        InvalidEngine(),
        state=state,
        instructions="Calculate subtotal plus tax.",
        result_type="number",
        result_unit="EUR",
    )
    assert result["answers"]["result"]["status_detail"] == "invalid_plan"
    assert result["answers"]["result"]["value"] is None
    assert not result["valid"]
