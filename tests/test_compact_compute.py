from __future__ import annotations

import pytest

from clairlet.compute.compact import compile_compact_instruction, parse_compact_instruction
from clairlet.compute.evaluator import ComputeContractError
from clairlet.runtime.compact_compute import run_compact_compute_query


def test_compact_add_is_source_grounded_and_compiles_to_versioned_compute() -> None:
    result = compile_compact_instruction(
        "ADD(517.00,21.00)",
        state="Subtotal EUR 517.00; discount EUR 21.00.",
        result_type="number",
        result_unit="EUR",
    )

    assert result["value"] == "538.00"
    assert result["program"]["version"] == "1.0.0"
    assert result["operation"] == "add"
    assert len(result["evidence"]) == 2


@pytest.mark.parametrize(
    ("instruction", "state", "result_type", "unit", "expected"),
    [
        ("ADD_DAYS(2026-07-02,45)", "Issued 2026-07-02; due in 45 days.", "date", None, "2026-08-16"),
        ("SUB_DAYS(2026-08-16,45)", "Deadline 2026-08-16; notice is 45 days.", "date", None, "2026-07-02"),
        ("PCT_CHANGE(100,125)", "Old amount 100; new amount 125.", "number", "%", "25.00"),
        ("CONVERT(1500,g,kg)", "The package mass is 1500 g.", "number", "kg", "1.500"),
        ("GT(150,100)", "Limit 150; previous value 100.", "boolean", None, True),
        ("SUM(12,18,24)", "Parts weigh 12, 18, and 24.", "number", None, "54"),
        ("ADD(SUM(12,18),24)", "Parts weigh 12, 18, and 24.", "number", None, "54"),
    ],
)
def test_compact_operations_execute_through_the_existing_compute_contract(
    instruction: str, state: str, result_type: str, unit: str | None, expected: object
) -> None:
    result = compile_compact_instruction(
        instruction, state=state, result_type=result_type, result_unit=unit
    )
    assert result["value"] == expected


def test_date_difference_has_a_typed_duration_result() -> None:
    result = compile_compact_instruction(
        "DATE_DIFF(2026-07-02,2026-06-27)",
        state="Start 2026-06-27; finish 2026-07-02.",
        result_type="duration",
        result_unit="day",
    )
    assert result["value"] == "5"
    assert result["unit"] == "day"


@pytest.mark.parametrize("instruction", ["MISSING", "AMBIGUOUS"])
def test_compact_missing_and_ambiguity_states_are_explicit(instruction: str) -> None:
    result = compile_compact_instruction(
        instruction, state="The document contains no amount.", result_type="number"
    )
    assert result["mode"] == instruction.lower()
    assert result["value"] is None
    assert result["valid"] is False


def test_direct_boolean_requires_a_literal_true_or_false_in_source() -> None:
    result = compile_compact_instruction(
        "DIRECT(true)", state="The legacy field is marked true.", result_type="boolean"
    )
    assert result["value"] is True
    assert result["evidence"][0]["text"] == "true"
    with pytest.raises(ComputeContractError, match="not grounded"):
        compile_compact_instruction(
            "DIRECT(true)", state="Approval was granted.", result_type="boolean"
        )


def test_compact_parser_and_grounding_reject_untrusted_or_unseen_operations() -> None:
    with pytest.raises(ComputeContractError, match="unsupported compact-language"):
        parse_compact_instruction("__import__('os')")
    with pytest.raises(ComputeContractError, match="not grounded"):
        compile_compact_instruction(
            "ADD(120,45)", state="The stated values are 120 and 46.", result_type="number"
        )


def test_unit_conversion_requires_source_grounded_unit_and_requested_target() -> None:
    with pytest.raises(ComputeContractError, match="grounded"):
        compile_compact_instruction(
            "CONVERT(1500,g,kg)", state="The package mass is 1500 lb.",
            result_type="number", result_unit="kg"
        )


def test_query_adapter_uses_one_compact_slot_without_literal_few_shot_values() -> None:
    class Engine:
        supported_field_types = frozenset({"text"})

        def extract(self, record):
            spec = record.fields["__clairlet_compact_compute_instruction"]
            assert "ADD(120,45)" not in spec.instructions
            assert "exact numbers and ISO dates present in the source" in spec.instructions
            return {
                "fields": {"__clairlet_compact_compute_instruction": {"value": "ADD(12,5)"}},
                "prefill_tokens": 33,
                "generated_tokens": 6,
            }

    result = run_compact_compute_query(
        Engine(),
        state="The report lists 12 and 5.",
        instructions="What is their total?",
        result_type="number",
    )
    answer = result["answers"]["answer"]
    assert answer["value"] == "17"
    assert answer["valid"] is True
    assert result["usage"]["model_invocations"] == 1
    assert result["usage"]["processed_prompt_tokens"] == 33
    assert result["usage"]["generated_tokens"] == 6
