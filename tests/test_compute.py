from decimal import Decimal

import pytest

from clairlet.compute import (
    COMPUTE_CONTRACT_VERSION,
    ComputeContractError,
    evaluate,
)


def program(expr, **extras):
    return {"version": COMPUTE_CONTRACT_VERSION, "expr": expr, **extras}


def op(name, *args):
    return {"op": name, "args": list(args)}


def ref(name):
    return {"ref": name}


def lit(value, kind="number", unit=None):
    node = {"value": value, "type": kind}
    if unit:
        node["unit"] = unit
    return node


def test_decimal_arithmetic_and_evidence_provenance_are_preserved():
    result = evaluate(
        program(op("add", ref("subtotal"), ref("tax"))),
        {
            "subtotal": {
                "type": "number", "value": "10.10", "unit": "EUR",
                "evidence": [{"source": "invoice", "start": 2, "end": 7, "text": "10.10"}],
            },
            "tax": {
                "type": "number", "value": "0.20", "unit": "EUR",
                "evidence": [{"source": "invoice", "start": 14, "end": 18, "text": "0.20"}],
            },
        },
    )
    assert result.value == Decimal("10.30")
    assert result.as_dict()["value"] == "10.30"
    assert [span["text"] for span in result.evidence] == ["10.10", "0.20"]
    assert result.provenance[-1] == {"op": "add"}


def test_unit_conversion_requires_allowlisted_compatible_dimensions():
    result = evaluate(
        program(op("convert", ref("distance"), lit("m", "text"))),
        {"distance": {"value": "1.25", "unit": "km"}},
    )
    assert result.value == Decimal("1250")
    assert result.unit == "m"
    with pytest.raises(ComputeContractError, match="incompatible units"):
        evaluate(program(op("convert", ref("distance"), lit("kg", "text"))),
                 {"distance": {"value": "1.25", "unit": "km"}})


def test_calendar_month_addition_clamps_and_date_diff_is_calendar_days():
    plus_month = evaluate(
        program(op("date_add_months", ref("start"), lit(1))),
        {"start": {"type": "date", "value": "2024-01-31"}},
    )
    assert plus_month.value.isoformat() == "2024-02-29"
    delta = evaluate(
        program(op("date_diff", ref("end"), ref("start"))),
        {
            "start": {"type": "date", "value": "2024-02-29"},
            "end": {"type": "date", "value": "2024-03-02"},
        },
    )
    assert delta.value == Decimal(2)
    assert delta.unit == "day"
    historical = evaluate(
        program(op("date_add_days", ref("start"), lit(45))),
        {"start": {"type": "date", "value": "2024-01-31"}},
    )
    assert historical.value.isoformat() == "2024-03-16"


def test_datetime_duration_uses_offsets_and_missing_timezone_is_ambiguous():
    elapsed = evaluate(
        program(op("duration_between", ref("start"), ref("end"))),
        {
            "start": {"type": "datetime", "value": "2024-03-31T01:30:00+01:00"},
            "end": {"type": "datetime", "value": "2024-03-31T03:30:00+02:00"},
        },
    )
    assert elapsed.value == Decimal(3600)
    assert elapsed.unit == "s"
    naive = evaluate(
        program(op("duration_between", ref("start"), ref("end"))),
        {
            "start": {"type": "datetime", "value": "2024-03-31T01:30:00"},
            "end": {"type": "datetime", "value": "2024-03-31T03:30:00"},
        },
    )
    assert naive.status == "ambiguous"
    assert not naive.valid
    with pytest.raises(ComputeContractError, match="ambiguous local datetime"):
        evaluate(
            program(ref("local")),
            {"local": {"type": "datetime", "value": "2024-11-03T01:30:00", "timezone": "America/New_York"}},
        )


def test_missing_and_ambiguous_states_propagate_without_inventing_values():
    result = evaluate(
        program(op("add", ref("missing"), ref("ambiguous"))),
        {
            "missing": {"type": "number", "status": "missing"},
            "ambiguous": {"type": "number", "status": "ambiguous"},
        },
    )
    assert result.status == "ambiguous"
    assert result.value is None


def test_comparison_and_bounds_are_explicit():
    comparison = evaluate(
        program(op("gte", ref("amount"), lit("10.00"))),
        {"amount": {"value": "10.25"}},
    )
    assert comparison.value is True
    bounded = evaluate(
        program(op("add", ref("amount"), lit(2)), bounds={"max": "11"}),
        {"amount": {"value": "10"}},
    )
    assert bounded.value == Decimal(12)
    assert bounded.status == "out_of_bounds"
    assert not bounded.valid


def test_rounding_aggregates_and_percentage_operations_are_deterministic():
    amount = lit("24.50", unit="EUR")
    discounted_and_taxed = op(
        "round",
        op("mul", lit(12), op("mul", amount, op("mul", lit("0.90"), lit("1.23")))),
        lit(2),
    )
    total = evaluate(program(discounted_and_taxed), {})
    assert total.value == Decimal("325.46")
    assert total.unit == "EUR"

    assert evaluate(
        program(op("round", lit("2.345"), lit(2), lit("half_even", "text"))), {}
    ).value == Decimal("2.34")
    assert evaluate(
        program(op("sum", lit("1.2", unit="kg"), lit("2.3", unit="kg"), lit("0.5", unit="kg"))), {}
    ).value == Decimal("4.0")
    assert evaluate(
        program(op("average", lit(1), lit(2), lit(3), lit(4))), {}
    ).value == Decimal("2.5")
    assert evaluate(
        program(op("min", lit(4), lit(2), lit(9))), {}
    ).value == Decimal(2)
    assert evaluate(
        program(op("max", lit(4), lit(2), lit(9))), {}
    ).value == Decimal(9)
    assert evaluate(
        program(op("count", lit("x", "text"), lit(True, "boolean"), lit(4))), {}
    ).value == Decimal(3)

    change = evaluate(
        program(op("percent_change", ref("old"), ref("new"))),
        {"old": {"value": "80"}, "new": {"value": "100"}},
    )
    assert change.value == Decimal(25)
    assert change.unit == "%"
    ratio = evaluate(program(op("ratio", lit(3, unit="m"), lit(2, unit="m"))), {})
    assert ratio.value == Decimal("1.5")
    assert ratio.unit is None


def test_aggregates_and_rounding_reject_mismatched_contracts():
    with pytest.raises(ComputeContractError, match="matching types and identical units"):
        evaluate(program(op("sum", lit(1, unit="m"), lit(2, unit="km"))), {})
    with pytest.raises(ComputeContractError, match="unsupported rounding mode"):
        evaluate(program(op("round", lit("1.23"), lit(1), lit("bankers", "text"))), {})
    with pytest.raises(ComputeContractError, match="unitless integer"):
        evaluate(program(op("date_add_days", lit("2024-01-01", "date"), lit("1.5"))), {})
    assert evaluate(program(op("sum", *(lit(1) for _ in range(256)))), {}).value == Decimal(256)
    with pytest.raises(ComputeContractError, match="1 to 256 arguments"):
        evaluate(program(op("sum", *(lit(1) for _ in range(257)))), {})


def test_datetime_shift_uses_elapsed_time_and_signed_values_for_subtraction():
    shifted = evaluate(
        program(op("datetime_add_duration", ref("start"), ref("elapsed"))),
        {
            "start": {"type": "datetime", "value": "2024-03-10T01:30:00", "timezone": "America/New_York"},
            "elapsed": {"type": "duration", "value": "3600", "unit": "s"},
        },
    )
    assert shifted.value.isoformat() == "2024-03-10T03:30:00-04:00"
    earlier = evaluate(
        program(op("datetime_add_duration", ref("start"), ref("elapsed"))),
        {
            "start": {"type": "datetime", "value": "2024-03-10T03:30:00", "timezone": "America/New_York"},
            "elapsed": {"type": "duration", "value": "-3600", "unit": "s"},
        },
    )
    assert earlier.value.isoformat() == "2024-03-10T01:30:00-05:00"


def test_contract_rejects_code_strings_unknown_ops_bad_shapes_and_oversize_ast():
    with pytest.raises(ComputeContractError, match="unsupported operation"):
        evaluate(program({"op": "__import__", "args": []}), {})
    with pytest.raises(ComputeContractError, match="unknown input reference"):
        evaluate(program(ref("nope")), {})
    with pytest.raises(ComputeContractError, match="unsupported compute version"):
        evaluate({"version": "2.0", "expr": lit(1)}, {})
    with pytest.raises(ComputeContractError, match="depth or node limit"):
        expr = lit(1)
        for _ in range(40):
            expr = op("add", expr, lit(1))
        evaluate(program(expr), {})
