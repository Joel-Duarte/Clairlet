"""Deterministic Phase 14 slot sampling and exposure summaries."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any


def sample_phase14_indices(
    rows: list[dict[str, Any]],
    *,
    steps: int,
    seed: int,
    examples_per_step: int = 8,
    boolean_examples_per_step: int = 2,
) -> list[list[int]]:
    """Draw balanced Boolean supervision while cycling other rows without loss.

    The Boolean strata are true, false, and null (missing plus explicit null).
    No verified ambiguous Boolean examples exist in the current training pool, so
    this function reports no such invented stratum. Ambiguous non-Boolean rows stay
    in the ordinary pool and are exposed by the same without-replacement shuffle.
    """
    if steps < 1 or examples_per_step < 1:
        raise ValueError("steps and examples_per_step must be positive")
    if not 0 <= boolean_examples_per_step < examples_per_step:
        raise ValueError("boolean_examples_per_step must be in [0, examples_per_step)")
    bool_pools: dict[str, list[int]] = defaultdict(list)
    cf_values: dict[tuple[str, str], dict[bool, list[int]]] = defaultdict(lambda: defaultdict(list))
    other_pool: list[int] = []
    for index, row in enumerate(rows):
        if row.get("field_type") != "boolean":
            other_pool.append(index)
        elif row.get("expected_status") == "present" and row.get("expected_value") is True:
            bool_pools["true"].append(index)
        elif row.get("expected_status") == "present" and row.get("expected_value") is False:
            bool_pools["false"].append(index)
        elif row.get("expected_status") in {"missing", "explicit_null"}:
            bool_pools["null"].append(index)
        elif row.get("expected_status") == "ambiguous":
            bool_pools["ambiguous"].append(index)
        else:
            other_pool.append(index)
        if row.get("field_type") == "boolean" and row.get("counterfactual_group"):
            value = row.get("expected_value")
            if row.get("expected_status") == "present" and isinstance(value, bool):
                cf_values[(str(row["counterfactual_group"]), str(row.get("field_name", "")))][value].append(index)

    if any(not bool_pools[name] for name in ("true", "false", "null")):
        raise ValueError("The training set must contain true, false, and null Boolean rows")
    if not other_pool and boolean_examples_per_step < examples_per_step:
        raise ValueError("Non-Boolean rows are required for matched slot training")

    rng = random.Random(seed)
    for pool in bool_pools.values():
        rng.shuffle(pool)
    rng.shuffle(other_pool)
    bool_cursors = Counter()
    other_cursor = 0
    schedule = ("true", "false", "null", *(('ambiguous',) if bool_pools["ambiguous"] else ()))
    cf_pairs = [
        (group_key, values[True][0], values[False][0])
        for group_key, values in sorted(cf_values.items())
        if values.get(True) and values.get(False)
    ]
    schedule_cursor = 0
    sampled: list[list[int]] = []
    for step_index in range(steps):
        batch: list[int] = []
        pair_step = boolean_examples_per_step == 2 and cf_pairs and step_index % 3 == 0
        if pair_step:
            _group_key, true_index, false_index = cf_pairs[(step_index // 3) % len(cf_pairs)]
            batch.extend((true_index, false_index))
        else:
            for _ in range(boolean_examples_per_step):
                group = schedule[schedule_cursor % len(schedule)]
                schedule_cursor += 1
                pool = bool_pools[group]
                cursor = bool_cursors[group]
                if cursor >= len(pool):
                    rng.shuffle(pool)
                    cursor = 0
                batch.append(pool[cursor])
                bool_cursors[group] = cursor + 1
        for _ in range(examples_per_step - boolean_examples_per_step):
            if other_cursor >= len(other_pool):
                rng.shuffle(other_pool)
                other_cursor = 0
            batch.append(other_pool[other_cursor])
            other_cursor += 1
        rng.shuffle(batch)
        sampled.append(batch)
    return sampled


def summarize_phase14_exposure(
    rows: list[dict[str, Any]],
    sampled_indices: list[list[int]],
) -> dict[str, Any]:
    """Summarize sampled rows by type, label state, value-token exposure, and CF group."""
    counts: Counter[str] = Counter()
    groups: set[str] = set()
    cf_boolean_values: dict[tuple[str, str], set[bool]] = defaultdict(set)
    for batch in sampled_indices:
        for index in batch:
            row = rows[index]
            counts[f"type:{row['field_type']}"] += 1
            status = row.get("expected_status")
            value = row.get("expected_value")
            if row["field_type"] == "boolean":
                category = (
                    "ambiguous"
                    if status == "ambiguous"
                    else "true"
                    if value is True
                    else "false"
                    if value is False
                    else "null"
                )
                counts[f"boolean:{category}"] += 1
            counts[f"status:{row['field_type']}:{status}"] += 1
            group = row.get("counterfactual_group")
            if group:
                groups.add(str(group))
                if row.get("field_type") == "boolean" and status == "present" and isinstance(value, bool):
                    cf_boolean_values[(str(group), str(row.get("field_name", "")))].add(value)
    return {
        "draws": sum(len(batch) for batch in sampled_indices),
        "counts": dict(counts),
        "counterfactual_groups_seen": len(groups),
        "complete_boolean_counterfactual_groups_seen": sum(
            values == {True, False} for values in cf_boolean_values.values()
        ),
    }
