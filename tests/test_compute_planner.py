from __future__ import annotations

import pytest

from clairlet.compute import ComputeContractError, evaluate
from clairlet.compute.planner import compile_neural_plan, read_neural_plan, supported_plan_ops


def test_plan_compiles_to_versioned_safe_ast_and_validates_evidence():
    state = "Invoice date 2026-07-02; payment is due in 45 calendar days."
    date_start = state.index("2026-07-02")
    days_start = state.index("45")
    compiled = compile_neural_plan(
        {
            "mode": "compute",
            "op": "date_add_days",
            "operand1": "2026-07-02",
            "operand1_start": date_start,
            "operand1_end": date_start + 10,
            "operand2": "45",
            "operand2_start": days_start,
            "operand2_end": days_start + 2,
        },
        state=state,
        result_type="date",
    )
    assert compiled is not None
    assert evaluate(compiled["program"], {}).as_dict()["value"] == "2026-08-16"
    assert [item["text"] for item in compiled["evidence"]] == ["2026-07-02", "45"]


def test_plan_rejects_unreferenced_or_forged_operands_and_unsupported_ops():
    state = "Subtotal 24.50; tax 3.00."
    first = state.index("24.50")
    second = state.index("3.00")
    plan = {
        "mode": "compute",
        "op": "add",
        "operand1": "24.50",
        "operand1_start": first,
        "operand1_end": first + 5,
        "operand2": "300",
        "operand2_start": second,
        "operand2_end": second + 4,
    }
    with pytest.raises(ComputeContractError, match="not present in its cited source span"):
        compile_neural_plan(plan, state=state, result_type="number")
    with pytest.raises(ComputeContractError, match="unsupported"):
        compile_neural_plan({**plan, "op": "__import__"}, state=state, result_type="number")
    with pytest.raises(ComputeContractError, match="do not support"):
        supported_plan_ops("object")


def test_direct_answer_requires_source_evidence_and_typed_value():
    state = "The total is 325.46 EUR."
    start = state.index("325.46")
    direct = read_neural_plan(
        {"mode": "direct", "value": "325.46", "direct_start": start, "direct_end": start + 6},
        state=state,
        result_type="number",
    )
    assert direct["value"] == "325.46"
    assert direct["evidence"][0]["text"] == "325.46"
    with pytest.raises(ComputeContractError, match="not present"):
        read_neural_plan(
            {"mode": "direct", "value": "999", "direct_start": start, "direct_end": start + 6},
            state=state,
            result_type="number",
        )


def test_date_subtraction_uses_cited_positive_duration_and_safe_negative_ast():
    state = "Notice deadline 2026-10-01; send it at least 31 days before that date."
    date_start = state.index("2026-10-01")
    days_start = state.index("31")
    compiled = compile_neural_plan(
        {
            "mode": "compute",
            "op": "date_sub_days",
            "operand1": "2026-10-01",
            "operand1_start": date_start,
            "operand1_end": date_start + 10,
            "operand2": "31",
            "operand2_start": days_start,
            "operand2_end": days_start + 2,
        },
        state=state,
        result_type="date",
    )
    assert compiled is not None
    assert compiled["operation"] == "date_sub_days"
    assert evaluate(compiled["program"], {}).as_dict()["value"] == "2026-08-31"


def test_missing_and_ambiguous_are_explicit_terminal_modes():
    assert read_neural_plan({"mode": "missing"}, state="x", result_type="date") == {
        "mode": "missing", "value": None, "evidence": []
    }
    assert read_neural_plan({"mode": "ambiguous"}, state="x", result_type="number")["mode"] == "ambiguous"
